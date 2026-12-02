# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The Keycloak host script, Vault's Keycloak-mode configuration,
and the deploy steps that drive them.

The shell scripts are not executed here (the unit tests create no processes);
``shellcheck`` covers them by hand and the live deploy exercises them. What can be
pinned offline is pinned: the release and its digest, the network shape, the realm
contents, how Vault binds Keycloak tokens, the step ORDER (Keycloak before Vault's
JWT config, both before the app), the mode-switch guard, and that the test user's
password leaves this machine only as a Keycloak-compatible PBKDF2 hash.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import re
import secrets
from types import SimpleNamespace

import pytest

from deploy_test_support import (
    KEYCLOAK_OUTPUTS, OUTPUTS, REPO_ROOT, FakeSession, SsmRecorder, load_deploy, make_args,
)


_KC = (REPO_ROOT / "scripts" / "keycloak" / "keycloak-setup.sh").read_text(encoding="utf-8")
_VAULT = (REPO_ROOT / "scripts" / "vault" / "vault-setup.sh").read_text(encoding="utf-8")
_DEPLOY_SRC = (REPO_ROOT / "scripts" / "deploy.py").read_text(encoding="utf-8")


@pytest.fixture
def deploy():
    return load_deploy("pii_fw_deploy_keycloak")


# --------------------------------------------------------------------------- #
# scripts/keycloak/keycloak-setup.sh
# --------------------------------------------------------------------------- #
def test_the_official_release_is_pinned_and_checked(deploy):
    assert f'KEYCLOAK_VERSION="${{KEYCLOAK_VERSION:-{deploy.KEYCLOAK_VERSION}}}"' in _KC
    assert f'KEYCLOAK_SHA256="${{KEYCLOAK_SHA256:-{deploy.KEYCLOAK_SHA256}}}"' in _KC
    assert re.fullmatch(r"[0-9a-f]{64}", deploy.KEYCLOAK_SHA256)
    assert ("https://github.com/keycloak/keycloak/releases/download/$KEYCLOAK_VERSION/"
            "keycloak-$KEYCLOAK_VERSION.tar.gz") in _KC
    # Verified BEFORE unpacking; a mismatch deletes the download and stops.
    body = _KC[_KC.index("cmd_install()"):_KC.index("# db (PostgreSQL")]
    assert body.index('sha256sum "$dl"') < body.index("tar -xzf")
    assert '[[ "$got" != "$KEYCLOAK_SHA256" ]]' in body
    assert "java-21-amazon-corretto-headless" in body
    code = "\n".join(ln for ln in _KC.splitlines() if not ln.lstrip().startswith("#"))
    assert "bitnami" not in code.lower() and "marketplace" not in code.lower()


def test_keycloak_network_shape():
    for line in ("http-enabled=false", "https-port=8443", "http-relative-path=/auth",
                 "hostname=$PUBLIC_URL", "hostname-backchannel-dynamic=true",
                 "proxy-headers=xforwarded", "proxy-trusted-addresses=$TRUSTED_PROXY_CIDR",
                 "https-certificate-file=$CERT", "https-certificate-key-file=$KEY",
                 "db-url=jdbc:postgresql://127.0.0.1:$PG_PORT/keycloak"):
        assert line in _KC, line
    assert "listen_addresses = '127.0.0.1'" in _KC
    assert "host    keycloak  keycloak  127.0.0.1/32   scram-sha-256" in _KC
    # Runs unprivileged; secrets reach it only through root-only EnvironmentFiles.
    assert "User=keycloak" in _KC and "EnvironmentFile=$DB_ENV" in _KC
    assert "EnvironmentFile=$ADMIN_ENV" in _KC


def test_the_realm_has_the_two_scopes_with_their_audiences():
    for scope, aud in (("pii-firewall/inference", "pii-firewall-inference"),
                       ("pii-firewall/vault", "pii-firewall-vault")):
        assert f'"{scope}:{aud}"' in _KC
    assert "pii-firewall/db" not in _KC
    assert '"oidc-audience-mapper"' in _KC and '"included.custom.audience": $a' in _KC
    assert '"include.in.token.scope": "true"' in _KC


def test_the_clients_group_and_groups_mapper():
    assert 'standardFlowEnabled: true' in _KC and 'serviceAccountsEnabled: true' in _KC
    assert _KC.count("directAccessGrantsEnabled: false") == 2  # no password grant
    assert 'publicClient: false' in _KC
    assert '"oidc-group-membership-mapper"' in _KC
    assert '"claim.name": "groups"' in _KC and '"full.path": "false"' in _KC
    assert 'kc create groups -r "$REALM" -s name="$ADMIN_GROUP"' in _KC
    # The M2M token carries only the scope asked for.
    assert 'keep_default=" basic service_account "' in _KC
    assert "optional-client-scopes" in _KC


def test_client_secrets_go_to_vault_and_the_admin_credential_too():
    assert "vault_write \"$token\" pii-firewall/idp/clients" in _KC
    assert "vault_write \"$token\" pii-firewall/idp/keycloak-admin" in _KC
    assert "auth/cert/login" in _KC and 'VAULT_CERT_ROLE="${VAULT_CERT_ROLE:-keycloak-host}"' in _KC
    # Secrets generated on the host, root 0600.
    assert "openssl rand -hex 24" in _KC
    assert 'chmod 0600 "$DB_ENV" "$ADMIN_ENV"' in _KC


def test_the_check_covers_issuer_jwks_traversal_loopback_and_vault():
    body = _KC[_KC.index("cmd_check()"):]
    for needle in ('"$PUBLIC_URL/realms/$REALM"', "openid-connect/certs", "--path-as-is",
                   "%2e%2e/master", "127\\.0\\.0\\.1:$PG_PORT", ":8080$",
                   "kv/metadata/pii-firewall/idp/clients", "KEYCLOAK_CHECK_OK"):
        assert needle in body, needle


def test_the_test_user_import_refuses_a_plain_password():
    body = _KC[_KC.index("import_user()"):_KC.index("# check\n")]
    assert "select(has(\"value\"))" in body and 'ifResourceExists: "OVERWRITE"' in body
    assert body.count('rm -f "$file"') >= 3


def test_e2e_users_are_non_admin_and_the_only_ones_that_can_be_deleted():
    body = _KC[_KC.index("E2E_USER_RE="):_KC.index("# check\n")]
    assert "E2E_USER_RE='^e2e-[a-z0-9-]{1,40}@pii-firewall\\.local$'" in body
    e2e = body[body.index("cmd_e2e_user()"):body.index("cmd_delete_user()")]
    assert "ADMIN_GROUP" not in e2e and "import_user \"${1:-}\" plain" in e2e
    assert "a non-admin user must not carry groups" in body
    delete = body[body.index("cmd_delete_user()"):]
    assert '[[ "$username" =~ $E2E_USER_RE ]] || die' in delete


# --------------------------------------------------------------------------- #
# scripts/vault/vault-setup.sh in keycloak mode
# --------------------------------------------------------------------------- #
def test_vault_binds_keycloak_tokens_by_audience_azp_and_typ():
    role = _VAULT[_VAULT.index('if [[ "$IDP_PROVIDER" == keycloak ]]; then\n    # Keycloak access'):]
    role = role[:role.index("  else")]
    assert 'user_claim: "azp"' in role
    assert "bound_audiences: [$aud]" in role
    assert 'bound_claims: {azp: $cid, typ: "Bearer"}' in role
    assert "token_bound_cidrs: [$cidr]" in role
    assert 'VAULT_AUDIENCE="${VAULT_AUDIENCE:-pii-firewall-vault}"' in _VAULT
    # The JWKS is the private address, trusted through the deploy CA.
    assert 'jwks_ca_pem=@"$OIDC_JWKS_CA_FILE"' in _VAULT


def test_the_cognito_role_is_unchanged():
    assert ("bound_claims: {client_id: $cid, token_use: \"access\", scope: $scope}"
            in _VAULT)
    assert "bound_subject: $cid" in _VAULT


def test_certificate_logins_are_narrow():
    body = _VAULT[_VAULT.index("configure_cert_auth() {"):_VAULT.index("remove_cert_auth() {")]
    assert 'allowed_common_names=pii-firewall-keycloak' in body
    assert 'allowed_common_names=pii-firewall-backend' in body
    assert 'token_bound_cidrs="$KEYCLOAK_IP/32"' in body
    assert 'token_bound_cidrs="$BACKEND_IP/32"' in body
    assert body.count('certificate=@"$TLS_DIR/ca.crt"') == 2
    assert body.count("token_no_default_policy=true") == 2
    # The bootstrap policy reads the client secrets and nothing else.
    bootstrap = body[body.index("$BOOTSTRAP_POLICY\" - >/dev/null <<'HCL'"):]
    bootstrap = bootstrap[:bootstrap.index("HCL\n", 40)]
    assert re.findall(r'path "([^"]+)"', bootstrap) == ["kv/data/pii-firewall/idp/clients"]
    assert 'capabilities = ["read"]' in bootstrap
    # The Keycloak host can write the secrets but never read a value back.
    keycloak = body[body.index("$KEYCLOAK_POLICY\" - >/dev/null <<'HCL'"):]
    keycloak = keycloak[:keycloak.index("HCL\n", 40)]
    paths = dict(re.findall(r'path "([^"]+)" \{\n  capabilities = (\[[^\]]+\])', keycloak))
    assert paths == {
        "kv/data/pii-firewall/idp/clients": '["create", "update"]',
        "kv/data/pii-firewall/idp/keycloak-admin": '["create", "update"]',
        "kv/metadata/pii-firewall/idp/clients": '["read"]',
        "kv/data/pii-firewall/luks/keycloak": '["read"]',
    }
    assert "ensure_random_key pii-firewall/luks/keycloak 64" in body


def test_configure_jwt_is_its_own_subcommand_and_revokes_root():
    body = _VAULT[_VAULT.index("cmd_configure_jwt() {"):_VAULT.index("cmd_configure() {")]
    assert body.index("acquire_root") < body.index("configure_jwt_auth") < body.index("release_root")
    assert "configure-jwt) cmd_configure_jwt ;;" in _VAULT


# --------------------------------------------------------------------------- #
# deploy.py: order, switch guard, parameters, the test user's hash
# --------------------------------------------------------------------------- #
def test_the_step_order_in_main():
    main = _DEPLOY_SRC[_DEPLOY_SRC.index("def main("):]
    order = [main.index(f'Step("{s}"') for s in ("6a", "6b", "6c", "6d", "6e", "6f")]
    assert order == sorted(order)
    assert main.index('Step("6f"') < main.index("Step(7, ")
    # In keycloak mode the JWT config follows Keycloak (it fetches the JWKS).
    assert main.index("deploy_keycloak(") < main.index("configure_vault_jwt_for_keycloak(")


def test_identity_provider_is_always_sent_as_a_parameter(deploy):
    deploy.state["certificate_arn"] = "arn:aws:acm:eu-central-1:111122223333:certificate/x"
    for wanted in ("cognito", "keycloak"):
        args = SimpleNamespace(environment="dev", identity_provider=wanted)
        params = {p["ParameterKey"]: p.get("ParameterValue")
                  for p in deploy._stack_parameters(args)}
        assert params["IdentityProvider"] == wanted
    args = deploy.build_parser().parse_args([])
    assert args.identity_provider == "cognito" and args.allow_identity_provider_switch is False


class _Cfn:
    def __init__(self, value):
        self.value = value

    def describe_stacks(self, StackName):
        params = [] if self.value is None else [
            {"ParameterKey": "IdentityProvider", "ParameterValue": self.value}]
        return {"Stacks": [{"Parameters": params}]}


@pytest.mark.parametrize("current, wanted, allow, refused", [
    (None, "cognito", False, False),        # pre-parameter stacks are Cognito stacks
    ("cognito", "cognito", False, False),
    (None, "keycloak", False, True),
    ("cognito", "keycloak", False, True),
    ("keycloak", "cognito", False, True),
    ("cognito", "keycloak", True, False),
])
def test_switching_the_provider_needs_an_explicit_flag(deploy, current, wanted, allow, refused):
    args = SimpleNamespace(stack_name="s", identity_provider=wanted,
                           allow_identity_provider_switch=allow)
    if refused:
        with pytest.raises(deploy.StepError, match="Switching deletes") as exc:
            deploy.check_identity_provider_switch(_Cfn(current), args)
        assert "--allow-identity-provider-switch" in exc.value.suggestion
    else:
        deploy.check_identity_provider_switch(_Cfn(current), args)


def test_the_test_user_hash_matches_keycloaks_pbkdf2_sha512(deploy):
    password = "Aa1!" + secrets.token_urlsafe(12)
    cred = deploy._keycloak_password_credential(password)
    secret = json.loads(cred["secretData"])
    data = json.loads(cred["credentialData"])
    assert data == {"hashIterations": 210000, "algorithm": "pbkdf2-sha512",
                    "additionalParameters": {}}
    salt = base64.b64decode(secret["salt"])
    expected = hashlib.pbkdf2_hmac("sha512", password.encode(), salt, 210000, dklen=64)
    assert base64.b64decode(secret["value"]) == expected
    assert password not in json.dumps(cred)
    assert cred["type"] == "password" and cred["temporary"] is False


def test_cognito_mode_leaves_the_backend_env_alone(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    deploy.set_backend_idp_config(FakeSession(), "i-backend", make_args(deploy), dict(OUTPUTS),
                                  None)
    (run,) = rec.runs
    # Every edit sits inside "if the file says keycloak": a Cognito env is untouched.
    lines = run.commands
    start = lines.index("if grep -q '^IDP_PROVIDER=keycloak' \"$ENVF\"; then")
    end = lines.index("fi")
    edits = [ln for ln in lines if "sed -i" in ln or ">> \"$ENVF\"" in ln]
    assert edits and all(start < lines.index(ln) < end for ln in edits)


def test_keycloak_mode_writes_only_public_oidc_settings(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    session = FakeSession()
    kc = deploy.keycloak_endpoints(session, dict(KEYCLOAK_OUTPUTS))
    assert kc["issuer"] == "https://app.example.test/auth/realms/pii-firewall"
    assert kc["backchannel"] == "https://10.0.2.50:8443/auth/realms/pii-firewall"
    deploy.set_backend_idp_config(session, "i-backend", make_args(deploy, identity_provider="keycloak"),
                                  dict(KEYCLOAK_OUTPUTS), kc)
    text = rec.runs[0].text
    assert "COGNITO_USER_POOL_ID|COGNITO_CLIENT_ID|COGNITO_DOMAIN|COGNITO_M2M_CLIENT_ID" in text
    for key, value in (("IDP_PROVIDER", "keycloak"), ("OIDC_ISSUER", kc["issuer"]),
                       ("OIDC_BACKCHANNEL_URL", kc["backchannel"]),
                       ("OIDC_GROUPS_CLAIM", "groups"), ("OIDC_CLIENT_ID_CLAIM", "azp"),
                       ("VAULT_CERT_ROLE", "backend-bootstrap")):
        assert f"printf '%s=%s\\n' {deploy._shq(key)} {deploy._shq(value)}" in text, key
    assert not re.search(r"(?i)secret=|password=", text)


def test_the_middleware_and_gate_get_the_keycloak_issuer(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    session = FakeSession()
    outputs = dict(KEYCLOAK_OUTPUTS)
    kc = deploy.keycloak_endpoints(session, outputs)
    args = make_args(deploy, identity_provider="keycloak")
    deploy.install_auth_middleware(session, args, "i-gliner", app_dir="/opt/pii-detect",
                                   inference_unit="pii-detect.service", outputs=outputs,
                                   m2m_client_id=deploy.KEYCLOAK_M2M_CLIENT_ID, label="GLiNER",
                                   keycloak=kc, oidc_ca=b"-----BEGIN CERTIFICATE-----\nx\n")
    install = next(r for r in rec.runs if "inference-auth/install.sh" in r.text)
    q = deploy._shq
    assert f"export OIDC_ISSUER={q(kc['issuer'])}" in install.text
    assert f"export OIDC_JWKS_URL={q(kc['jwks_url'])}" in install.text
    assert f"export OIDC_CA_FILE={q(deploy.INFERENCE_OIDC_CA)}" in install.text
    assert "COGNITO_USER_POOL_ID" not in install.text
    assert deploy.INFERENCE_OIDC_CA in rec.puts_to("i-gliner")


def test_the_luks_volume_on_the_keycloak_host(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    deploy.setup_luks_volume(FakeSession(), "i-keycloak", dict(KEYCLOAK_OUTPUTS), "keycloak",
                             extra_conf={"VAULT_URL": "https://10.0.2.200:8200"})
    conf = rec.puts_to("i-keycloak")["/etc/pii-firewall/luks/pgsql.conf"].data.decode()
    for line in ("VOLUME_ID=vol-0ccccccccccccccc3", "MOUNTPOINT=/var/lib/pgsql",
                 "KEY_SOURCE=vault-cert", "VAULT_KEY_PATH=pii-firewall/luks/keycloak",
                 "CERT_NAME=keycloak", "CERT_ROLE=keycloak-host",
                 "VAULT_URL=https://10.0.2.200:8200", "SERVICE=postgresql.service"):
        assert line in conf, line


def test_no_keycloak_function_is_left_out_of_the_ssm_secret_test():
    """test_deploy_no_secrets_in_ssm.py runs every SSM-calling function; make sure
    the Keycloak ones are SSM callers it can see (an AST pass, like that test)."""
    tree = ast.parse(_DEPLOY_SRC)
    names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for fn in ("request_keycloak_mode_certificates", "install_signed_certificates",
               "deploy_keycloak", "configure_vault_jwt_for_keycloak",
               "set_backend_idp_config", "create_keycloak_test_user", "read_deploy_ca"):
        assert fn in names, fn
