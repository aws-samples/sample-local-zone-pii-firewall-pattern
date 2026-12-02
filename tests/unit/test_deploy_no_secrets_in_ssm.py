# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""No secret value ever reaches an SSM command parameter or the template.

SSM keeps Run Command parameters in its command history, so anything placed in one
is effectively logged. This test runs EVERY deploy.py function that calls
``ssm_run`` / ``ssm_put_file`` against a recording stub, after planting known random
values everywhere a secret could come from on the deploy machine:

* ``secrets.token_hex / token_urlsafe / token_bytes`` (how a DB password or key
  would have been generated locally),
* ``describe_user_pool_client`` returning a known ClientSecret (in case anything on
  the deploy machine reads it),
* the Cognito test user's password,
* a known access-token string served by any HTTPS token request.

It then asserts none of those values occurs in any captured command or uploaded
file. The one value that is allowed to travel is the Vault host's PUBLIC CA
certificate. An AST pass makes sure no SSM-calling function was left out of the run,
so a new step that talks to SSM is covered automatically or fails here.
"""
from __future__ import annotations

import ast
import inspect
import io
import json
import re
import secrets
import urllib.request

import pytest

from deploy_test_support import (
    DEPLOY_PATH, FAKE_CA_PEM, KEYCLOAK_OUTPUTS, OUTPUTS, REPO_ROOT, FakeSession, SsmRecorder,
    keycloak_tls_response, load_deploy, load_template, make_args,
)

_TEMPLATE = REPO_ROOT / "infra" / "pii-firewall-stack.yaml"
_SSM_FUNCS = {"ssm_run", "ssm_put_file"}


@pytest.fixture
def planted(monkeypatch):
    deploy = load_deploy("pii_fw_deploy_no_secrets")
    values = {
        "hex": secrets.token_hex(24),
        "urlsafe": secrets.token_urlsafe(32),
        "client_secret": secrets.token_urlsafe(40),
        "access_token": "eyJ" + secrets.token_urlsafe(60),
        "test_user_pw": "Aa1!" + secrets.token_urlsafe(16),
    }
    raw = secrets.token_bytes(32)
    values["bytes_b64"] = __import__("base64").b64encode(raw).decode()
    monkeypatch.setattr(deploy.secrets, "token_hex", lambda n=32: values["hex"])
    monkeypatch.setattr(deploy.secrets, "token_urlsafe", lambda n=32: values["urlsafe"])
    monkeypatch.setattr(deploy.secrets, "token_bytes", lambda n=32: raw)
    monkeypatch.setattr(deploy, "TEST_USER_PASSWORD", values["test_user_pw"])

    class _TokenResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _TokenResponse(
        json.dumps({"access_token": values["access_token"], "expires_in": 3600}).encode()))

    rec = SsmRecorder(deploy, monkeypatch)
    # Record which deploy.py functions were on the stack for every SSM call.
    covered: set[str] = set()
    run, put = deploy.ssm_run, deploy.ssm_put_file

    def tracking(fn):
        def wrapper(*a, **k):
            covered.update(f.function for f in inspect.stack()[1:12])
            return fn(*a, **k)
        return wrapper

    monkeypatch.setattr(deploy, "ssm_run", tracking(run))
    monkeypatch.setattr(deploy, "ssm_put_file", tracking(put))
    session = FakeSession(client_secret=values["client_secret"])
    return deploy, rec, session, values, covered


def _run_every_ssm_step(deploy, session):
    args = make_args(deploy)
    outputs = dict(OUTPUTS)
    tls = deploy.deploy_vault(session, args, "i-vault", "i-backend", outputs)
    deploy.setup_luks_volume(session, "i-vault", outputs, "vault")
    deploy.deploy_app(session, args, "i-backend")
    deploy.verify_backend_vault(session, "i-backend")
    deploy.setup_luks_volume(session, "i-backend", outputs, "backend")
    for iid, label, app_dir, unit in (
        ("i-gliner", "GLiNER", deploy.GLINER_APP_DIR, deploy.GLINER_MODEL_SERVICE),
        ("i-vl", "Gemma-VL", deploy.GEMMA_APP_DIR, ""),
    ):
        deploy.install_auth_middleware(session, args, iid, app_dir=app_dir,
                                       inference_unit=unit, outputs=outputs,
                                       m2m_client_id=outputs["CognitoM2MClientId"],
                                       label=label)
    deploy.set_backend_cognito_config(session, "i-backend", outputs["CognitoM2MClientId"],
                                      outputs["AdminAlertTopicArn"])
    db = deploy.deploy_database_credentials(session, args, "i-vault", "i-backend", outputs,
                                            tls=tls)
    # ...and the --skip-vault path, which issues the TLS material in step 6g itself.
    deploy.deploy_database_credentials(session, args, "i-vault", "i-backend", outputs)
    deploy.deploy_database_schema(session, args, "i-vault", "i-backend", db[0])
    deploy.deploy_gliner_model(session, args, "i-gliner", "i-backend")
    identity = deploy.read_pii_detect_identity(session, "i-gliner", args.gliner_model_id)
    deploy.set_backend_detect_endpoint(session, "i-backend", "i-gliner", identity)
    deploy.verify_backend_detection(session, "i-backend")
    deploy.verify_backend_ocr(session, "i-backend", "i-gliner")
    deploy.deploy_gemma_model(session, "i-vl", "i-backend")
    deploy.set_backend_vision_endpoint(session, "i-backend", "i-vl",
                                       deploy.DEFAULT_VISION_MODEL_ID)
    # The no-Backend fallback (anonymous probe on the inference host itself).
    deploy.verify_through_middleware(session, "i-gliner", "GLiNER", backend_id=None)
    deploy.health_check(session, args, "i-backend")
    deploy.ship_e2e_host_checks(session, "i-backend")
    deploy.create_test_user(session, args, outputs)
    deploy.set_backend_idp_config(session, "i-backend", args, outputs, None)
    closed = deploy.close_legacy_data_volumes(session, "pii-firewall")
    deploy.reopen_legacy_data_volumes(session, closed)


def _run_every_keycloak_step(deploy, session, rec):
    """The same, with --identity-provider keycloak (steps 6a-6g, 8, 10, 13)."""
    rec.responses["tls.sh' tls"] = keycloak_tls_response()
    args = make_args(deploy, identity_provider="keycloak")
    outputs = dict(KEYCLOAK_OUTPUTS)
    kc = deploy.keycloak_endpoints(session, outputs)
    csrs = deploy.request_keycloak_mode_certificates(session, "i-keycloak", "i-backend")
    tls = deploy.deploy_vault(session, args, "i-vault", "i-backend", outputs,
                              keycloak=kc, csrs=csrs)
    deploy.deploy_keycloak(session, args, outputs, kc, tls[0])
    deploy.configure_vault_jwt_for_keycloak(session, args, "i-vault", "i-backend", outputs, kc)
    deploy.set_backend_idp_config(session, "i-backend", args, outputs, kc)
    deploy.install_auth_middleware(session, args, "i-gliner", app_dir=deploy.GLINER_APP_DIR,
                                   inference_unit=deploy.GLINER_MODEL_SERVICE, outputs=outputs,
                                   m2m_client_id=deploy.KEYCLOAK_M2M_CLIENT_ID, label="GLiNER",
                                   keycloak=kc, oidc_ca=tls[1])
    db = deploy.deploy_database_credentials(session, args, "i-vault", "i-backend", outputs,
                                            tls=tls, keycloak=kc)
    deploy.deploy_database_schema(session, args, "i-vault", "i-backend", db[0])
    rec.responses["openssl x509 -in"] = (
        "Success", f"PIIFW_CA_CERT_BEGIN\n{FAKE_CA_PEM}\nPIIFW_CA_CERT_END\n", "")
    assert deploy.read_deploy_ca(session, "i-vault").startswith(b"-----BEGIN CERTIFICATE")
    deploy.create_test_user(session, args, outputs)


def test_no_planted_secret_reaches_any_ssm_parameter_or_file(planted):
    deploy, rec, session, values, _ = planted
    _run_every_ssm_step(deploy, session)
    assert rec.runs and rec.puts
    blobs = rec.everything()
    for label, value in values.items():
        for blob in blobs:
            assert value not in blob, f"the planted {label} reached an SSM parameter"
    for blob in blobs:
        assert "PRIVATE KEY" not in blob
    for run in rec.runs:
        assert "TOK=" not in run.text and "Bearer" not in run.text
    # The deploy machine never even asks for a client secret any more.
    assert "describe_user_pool_client" not in session.cognito.calls


def _artifact_guard():
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import artifacts

    return artifacts


def test_no_artifact_carries_a_planted_secret_or_secret_shaped_content(planted):
    """The artifact list = every file a step delivers (to the artifacts bucket, or
    inline in the SSM command). None carries a planted value; none that goes through
    S3 looks like a secret; only the Keycloak test user's hash file is inline."""
    deploy, rec, session, values, _ = planted
    _run_every_ssm_step(deploy, session)
    rec.responses["client-cert.sh' csr"] = (
        "Success", "PIIFW_CSR_BEGIN\n-----BEGIN CERTIFICATE REQUEST-----\nMIIB\n"
        "-----END CERTIFICATE REQUEST-----\nPIIFW_CSR_END\n", "")
    _run_every_keycloak_step(deploy, session, rec)
    artifacts = _artifact_guard()
    assert rec.puts
    for put in rec.puts:
        for label, value in values.items():
            assert value.encode() not in put.data, f"the planted {label} is in {put.path}"
        if not put.inline:
            assert artifacts.find_secret_content(put.data) == [], put.path
    assert sorted(p.path.rsplit("/", 1)[-1] for p in rec.puts if p.inline) == ["test-user.json"]


def test_keycloak_mode_sends_no_planted_secret_and_no_test_password(planted):
    """Keycloak mode keeps the rule. The test user's password
    travels only as a salted PBKDF2 hash; the client secrets and the bootstrap admin
    never reach this machine at all (they are generated on the Keycloak host)."""
    deploy, rec, session, values, _ = planted
    rec.responses["client-cert.sh' csr"] = (
        "Success", "PIIFW_CSR_BEGIN\n-----BEGIN CERTIFICATE REQUEST-----\nMIIB\n"
        "-----END CERTIFICATE REQUEST-----\nPIIFW_CSR_END\n", "")
    _run_every_keycloak_step(deploy, session, rec)
    blobs = rec.everything()
    for label, value in values.items():
        for blob in blobs:
            assert value not in blob, f"the planted {label} reached an SSM parameter"
    for blob in blobs:
        assert "PRIVATE KEY" not in blob
        # The host script names these, but no VALUE of either ever travels.
        assert not re.search(r"KC_BOOTSTRAP_ADMIN_PASSWORD=[0-9a-f]{48}", blob)
        assert not re.search(r'"(m2m|user)_client_secret"\s*:\s*"', blob)
    (user_file,) = [p for p in rec.puts if p.path.endswith("/keycloak/test-user.json")]
    assert user_file.mode == "0600"
    user = json.loads(user_file.data)
    (cred,) = user["credentials"]
    assert "value" not in cred
    assert json.loads(cred["credentialData"])["algorithm"] == "pbkdf2-sha512"
    assert user["groups"] == ["/pii-firewall-admins"]
    # Never a Cognito call in keycloak mode.
    assert session.cognito.calls == []


def test_every_function_that_talks_to_ssm_was_exercised(planted):
    deploy, rec, session, _, covered = planted
    _run_every_ssm_step(deploy, session)
    _run_every_keycloak_step(deploy, session, rec)
    tree = ast.parse(DEPLOY_PATH.read_text(encoding="utf-8"))
    callers = set()
    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        if fn.name in _SSM_FUNCS:
            continue
        for node in ast.walk(fn):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in _SSM_FUNCS):
                callers.add(fn.name)
    missing = sorted(callers - covered)
    assert not missing, f"SSM-calling functions not exercised by this test: {missing}"


def test_only_the_public_ca_certificate_crosses_from_the_vault_host(planted):
    deploy, rec, session, _, _ = planted
    _run_every_ssm_step(deploy, session)
    backend_tls = [p for p in rec.puts
                   if p.instance == "i-backend" and p.path.startswith(deploy.DB_TLS_DIR)]
    assert {p.path for p in backend_tls} == {deploy.BACKEND_DB_CA}
    assert all(p.data.startswith(b"-----BEGIN CERTIFICATE-----") for p in backend_tls)


def test_the_template_carries_no_tokenization_key_or_placeholder():
    text = _TEMPLATE.read_text(encoding="utf-8")
    assert "HMAC_SECRET" not in text
    assert "CHANGE_ME" not in text
    for gone in ("COGNITO_M2M_CLIENT_SECRET=", "COGNITO_CLIENT_SECRET="):
        assert gone not in text


def test_the_backend_role_may_read_only_its_own_pool_clients():
    tpl = load_template()
    policies = tpl["Resources"]["BackendRole"]["Properties"]["Policies"]
    # The Cognito read exists only in cognito mode: Fn::If [UseCognito, policy, NoValue].
    (wrapped,) = [p for p in policies if "If" in p]
    assert wrapped["If"][0] == "UseCognito" and wrapped["If"][2] == {"Ref": "AWS::NoValue"}
    expanded = [p for item in policies for p in (item["If"][1:2] if "If" in item else [item])]
    # Statements may themselves be Fn::If (the Bedrock aws:SourceVpce switch):
    # check both branches.
    statements = [st for p in expanded for item in p["PolicyDocument"]["Statement"]
                  for st in (item["If"][1:] if "If" in item else [item])
                  if st != {"Ref": "AWS::NoValue"}]
    cognito = [st for st in statements if "cognito-idp" in str(st["Action"])]
    assert cognito == [{
        "Sid": "ReadOwnAppClientSecrets", "Effect": "Allow",
        "Action": "cognito-idp:DescribeUserPoolClient",
        "Resource": {"GetAtt": "CognitoUserPool.Arn"},
    }]


# --------------------------------------------------------------------------- #
# scripts/e2e.sh: every SSM command the E2E run sends (built by scripts/e2e_host.py)
# --------------------------------------------------------------------------- #
def _e2e_host():
    import importlib
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    return importlib.import_module("e2e_host")


def _every_e2e_command(e2e_host, password: str) -> dict:
    commands = {}
    for check in e2e_host.CHECKS:
        arg = "1767225600" if check.name == "journal_times" else None
        commands[check.id] = e2e_host.check_params(check.id, arg)
    for host in e2e_host.HOST_FILES:
        commands[f"verify:{host}"] = e2e_host.verify_params(host)
        commands[f"install:{host}"] = e2e_host.install_plan(
            host, "pii-firewall-art-111122223333--euc1-az1--x-s3", "eu-central-1",
            "pii-firewall/20261101T120000Z-abc123/")[0]
    user = "e2e-0123abcd@pii-firewall.local"
    commands["kc-user"] = e2e_host.kc_user_params(user, password)
    commands["kc-delete"] = e2e_host.kc_delete_params(user)
    return commands


def test_no_e2e_ssm_command_carries_the_password_or_a_secret():
    e2e_host = _e2e_host()
    password = "Aa1-" + secrets.token_hex(16)
    commands = _every_e2e_command(e2e_host, password)
    import artifacts

    for name, payload in commands.items():
        text = json.dumps(payload)
        assert password not in text, name
        assert "TEST_USER_PASSWORD" not in text and "E2E_NONADMIN_PASSWORD" not in text, name
        assert not re.search(r"\beyJ[A-Za-z0-9_-]{10,}\.", text), name
        assert not re.search(r"(?i)authorization:\s*bearer\s+\S", text), name
        # Secret-shaped content in what is sent (the embedded host installer included).
        assert not artifacts.find_secret_content(text.encode()), name


def test_the_keycloak_user_command_carries_only_a_pbkdf2_hash():
    import base64

    e2e_host = _e2e_host()
    password = "Aa1-" + secrets.token_hex(16)
    payload = e2e_host.kc_user_params("e2e-0123abcd@pii-firewall.local", password)
    inline = [ln for ln in payload["commands"] if "base64 -d" in ln]
    assert len(inline) == 1
    user = json.loads(base64.b64decode(re.search(r"printf '%s' '?([A-Za-z0-9+/=]+)'?",
                                                 inline[0]).group(1)))
    (cred,) = user["credentials"]
    assert "value" not in cred and password not in json.dumps(user)
    assert json.loads(cred["credentialData"])["algorithm"] == "pbkdf2-sha512"
    assert "groups" not in user


def test_no_e2e_check_file_is_secret_shaped():
    import artifacts

    e2e_host = _e2e_host()
    for files in e2e_host.HOST_FILES.values():
        for item in files:
            assert not artifacts.find_secret_content((REPO_ROOT / item.src).read_bytes()), \
                item.src
