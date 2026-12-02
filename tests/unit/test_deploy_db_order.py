# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The database the Backend needs is configured before step 7 switches the app.

The app's startup reads ``database/creds/piifw-app``, so PostgreSQL (TLS, pg_hba),
the group role, Vault's database engine and the Backend's policy are step 6g, and
only pgvector, the RulesDB schema and the Backend -> DB check stay in step 10. The
step-7 check reads one database credential and runs SELECT 1 over TLS.

``main()`` runs here with every step function replaced by a recorder, in both
identity-provider modes; nothing reaches AWS.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from deploy_test_support import (
    FAKE_CA_PEM, IPS, OUTPUTS, REPO_ROOT, FakeSession, SsmRecorder, load_deploy, make_args,
)


STEPS_COGNITO_AND_KEYCLOAK = [
    "1", "2", "3", "4", "5", "6", "6a", "6b", "6c", "6d", "6e", "6f", "6g",
    "7", "7b", "8", "9", "10", "11", "11b", "11c", "12", "13", "14", "15",
]


@pytest.fixture
def deploy():
    return load_deploy("pii_fw_deploy_db_order")


class _Sts:
    def get_caller_identity(self):
        return {"Arn": "arn:aws:sts::111122223333:assumed-role/test/session"}


class _Session:
    def client(self, name, **_):
        # Only STS is called directly; every other client goes to a recorded step.
        return _Sts() if name == "sts" else SimpleNamespace(name=name)


def _run_main(deploy, monkeypatch, tmp_path, *extra):
    """main() with every step function recorded; returns (calls, step indexes)."""
    monkeypatch.setenv("PII_FW_STATE_FILE", str(tmp_path / "state.json"))
    monkeypatch.setattr(deploy, "boto3", SimpleNamespace(Session=lambda **_: object()))
    monkeypatch.setattr(deploy.deadlines, "BoundedSession", lambda _s: _Session())
    monkeypatch.setattr(deploy, "save_state", lambda: None)
    calls: list = []
    outputs = {"BackendInstanceId": "i-backend", "PIIDetectionInstanceId": "i-gliner",
               "VaultInstanceId": "i-vault", "CognitoM2MClientId": "m2m-client-id",
               "AdminAlertTopicArn": "arn:aws:sns:eu-central-1:111122223333:t",
               "AppUrl": "https://app.example.test"}
    returns = {
        "ensure_template_bucket": "bucket",
        "upload_template": "https://bucket.example.test/template.yaml",
        "stack_status": "UPDATE_COMPLETE",
        "fetch_outputs": outputs,
        "resolve_allowed_cidr": "18.153.0.10/32",
        "keycloak_endpoints": {"instance_id": "i-keycloak"},
        "request_keycloak_mode_certificates": {},
        "deploy_vault": (IPS["i-vault"], b"ca"),
        "deploy_database_credentials": (IPS["i-vault"], b"ca"),
        "read_pii_detect_identity": {},
        "discover_vl_instance": None,
    }
    for name in ("ensure_certificate", "ensure_template_bucket", "upload_template",
                 "resolve_allowed_cidr", "deploy_stack", "stack_status", "fetch_outputs",
                 "prepare_artifacts", "check_alb_reachable",
                 "keycloak_endpoints", "request_keycloak_mode_certificates",
                 "deploy_vault", "setup_luks_volume", "deploy_keycloak",
                 "configure_vault_jwt_for_keycloak", "set_backend_idp_config",
                 "deploy_database_credentials", "deploy_app", "verify_backend_vault",
                 "install_auth_middleware", "discover_vl_instance",
                 "set_backend_cognito_config", "deploy_database_schema",
                 "deploy_gliner_model", "read_pii_detect_identity",
                 "set_backend_detect_endpoint", "verify_backend_detection",
                 "verify_backend_ocr", "create_test_user",
                 "health_check", "ship_e2e_host_checks", "print_summary", "confirm"):
        def recorder(*args, _name=name, **kwargs):
            calls.append((_name, args, kwargs))
            return returns.get(_name)
        monkeypatch.setattr(deploy, name, recorder)
    code = deploy.main(["--yes", "--skip-gemma", *extra])
    assert code == 0
    steps = [rec.index for rec in deploy.STEP_CLOCK.records]
    return calls, steps


def _names(calls):
    return [c[0] for c in calls]


@pytest.mark.parametrize("idp", ["cognito", "keycloak"])
def test_database_credentials_are_configured_before_the_app_switch(
        deploy, monkeypatch, tmp_path, idp):
    calls, steps = _run_main(deploy, monkeypatch, tmp_path, "--identity-provider", idp)
    assert steps == STEPS_COGNITO_AND_KEYCLOAK
    names = _names(calls)
    db = names.index("deploy_database_credentials")
    app = names.index("deploy_app")
    # After Vault, its LUKS volume and the identity provider; before the release switch.
    assert names.index("deploy_vault") < db
    assert names.index("setup_luks_volume") < db
    assert names.index("set_backend_idp_config") < db < app
    if idp == "keycloak":
        assert names.index("configure_vault_jwt_for_keycloak") < db
    # The step-7 check includes the database; the schema and pgvector come after it.
    assert app < names.index("verify_backend_vault") < names.index("deploy_database_schema")
    (_, _, kwargs), = [c for c in calls if c[0] == "verify_backend_vault"]
    assert kwargs == {"database": True}
    # Step 6g reuses this deploy's TLS material from 6b; step 10 gets the Vault IP.
    (_, args6g, kw6g), = [c for c in calls if c[0] == "deploy_database_credentials"]
    assert kw6g["tls"] == (IPS["i-vault"], b"ca")
    (_, args10, _), = [c for c in calls if c[0] == "deploy_database_schema"]
    assert args10[-1] == IPS["i-vault"]


def test_skip_postgres_skips_both_database_steps_and_the_database_check(
        deploy, monkeypatch, tmp_path):
    calls, steps = _run_main(deploy, monkeypatch, tmp_path, "--skip-postgres")
    assert steps == STEPS_COGNITO_AND_KEYCLOAK
    names = _names(calls)
    assert "deploy_database_credentials" not in names
    assert "deploy_database_schema" not in names
    (_, _, kwargs), = [c for c in calls if c[0] == "verify_backend_vault"]
    assert kwargs == {"database": False}
    titles = {rec.index: rec.title for rec in deploy.STEP_CLOCK.records}
    assert titles["6g"].endswith("(skipped)") and titles["10"].endswith("(skipped)")


# --------------------------------------------------------------------------- #
# Step 6g on the hosts
# --------------------------------------------------------------------------- #
@pytest.fixture
def step_6g(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    result = deploy.deploy_database_credentials(FakeSession(), make_args(deploy),
                                                "i-vault", "i-backend", dict(OUTPUTS))
    return rec, result


def test_6g_removes_the_database_gate_before_postgresql_restarts_on_5432(deploy, step_6g):
    rec, _ = step_6g
    vault = [r.text for r in rec.runs if r.instance == "i-vault"]
    gate = next(i for i, t in enumerate(vault)
                if f"disable --now {deploy.DB_GATE_SERVICE}" in t)
    restart = next(i for i, t in enumerate(vault)
                   if f"systemctl restart {deploy.PG_SERVICE}" in t)
    assert gate < restart
    assert f"rm -f /etc/systemd/system/{deploy.DB_GATE_SERVICE}" in vault[gate]


def test_6g_configures_the_engine_and_the_backend_settings_without_a_restart(
        deploy, step_6g):
    rec, result = step_6g
    assert result == (IPS["i-vault"], f"{FAKE_CA_PEM}\n".encode())
    vault = [r.text for r in rec.runs if r.instance == "i-vault"]
    assert any("configure-database" in t for t in vault)
    # No pgvector and no schema here: those need the app's code (step 10).
    assert not any("pgvector" in t for t in vault)
    assert not any("rulesdb-schema.sql" in t for t in vault)
    backend = [r.text for r in rec.runs if r.instance == "i-backend"]
    env = next(t for t in backend if "RULESDB_URL" in t)
    assert "sslmode=verify-full" in env and "DB_CREDS_ROLE" in env
    assert not any("systemctl restart" in t for t in backend)
    assert rec.puts_to("i-backend")[deploy.BACKEND_DB_CA].data.startswith(b"-----BEGIN")



def test_6g_and_10_have_named_timeouts(deploy):
    six_g = inspect.getsource(deploy.deploy_database_credentials)
    ten = inspect.getsource(deploy.deploy_database_schema)
    assert 'TIMEOUTS["postgres_install"]' in six_g and 'TIMEOUTS["db_command"]' in six_g
    assert 'TIMEOUTS["postgres_install"]' in ten and 'TIMEOUTS["db_command"]' in ten


def test_configure_database_also_writes_the_backend_policy():
    script = (REPO_ROOT / "scripts" / "vault" / "vault-setup.sh").read_text(encoding="utf-8")
    body = script[script.index("\ncmd_configure_database() {"):]
    body = body[:body.index("\n}\n")]
    assert body.index("acquire_root") < body.index("write_backend_policy") \
        < body.index("vault secrets enable")
    configure = script[script.index("\ncmd_configure() {"):]
    assert "write_backend_policy" in configure[:configure.index("\n}\n")]


# --------------------------------------------------------------------------- #
# The step-7 check
# --------------------------------------------------------------------------- #
def test_the_step_7_check_asks_for_the_database_part(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    deploy.verify_backend_vault(FakeSession(), "i-backend")
    run = next(r for r in rec.runs if "vault_e2e_check.py" in r.text)
    assert run.commands[-1].endswith("vault_e2e_check.py' '--database'")
    rec.runs.clear()
    deploy.verify_backend_vault(FakeSession(), "i-backend", database=False)
    run = next(r for r in rec.runs if "vault_e2e_check.py" in r.text)
    assert "--database" not in run.text


def test_an_unconfigured_database_engine_is_reported_as_such(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    rec.responses["vault_e2e_check.py"] = (
        "Failed",
        "HMAC_KEY_OK\nTOKEN_MAP_OK\nPOLICY_DENY_OK\nVAULT_E2E=FAIL reason=database "
        "credential: Vault did not issue database/creds/piifw-app (Vault did not issue a "
        "database credential (VaultError: Vault database credential request refused "
        "(HTTP 404: no handler for route \"database/creds/piifw-app\").)).\n", "")
    with pytest.raises(deploy.StepError) as raised:
        deploy.verify_backend_vault(FakeSession(), "i-backend")
    assert "Vault database credential" in str(raised.value)
    assert "HTTP 404" in str(raised.value)
    assert "6g" in raised.value.suggestion


def test_a_pass_without_the_database_markers_fails(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    rec.responses["vault_e2e_check.py"] = (
        "Success", "HMAC_KEY_OK\nTOKEN_MAP_OK\nPOLICY_DENY_OK\nVAULT_E2E=PASS\n", "")
    with pytest.raises(deploy.StepError, match="DB_SELECT1_TLS_OK"):
        deploy.verify_backend_vault(FakeSession(), "i-backend")
    # Without the database part the same output passes.
    deploy.verify_backend_vault(FakeSession(), "i-backend", database=False)


# --------------------------------------------------------------------------- #
# Step 10
# --------------------------------------------------------------------------- #
def test_step_10_restarts_the_backend_and_checks_it_against_the_database(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    deploy.deploy_database_schema(FakeSession(), make_args(deploy), "i-vault", "i-backend",
                                  IPS["i-vault"])
    vault = [r.text for r in rec.runs if r.instance == "i-vault"]
    pgvector = next(i for i, t in enumerate(vault) if "pgvector.sh' install" in t)
    schema = next(i for i, t in enumerate(vault) if "rulesdb-schema.sql" in t)
    assert pgvector < schema
    backend = [r.text for r in rec.runs if r.instance == "i-backend"]
    restart = next(i for i, t in enumerate(backend)
                   if f"systemctl restart {deploy.BACKEND_SERVICE}" in t)
    check = next(i for i, t in enumerate(backend) if "db_e2e_check.py" in t)
    assert restart < check
    # The venv comes from step 7 (requirements + psycopg); step 10 installs nothing.
    assert not any("pip install" in t for t in backend)
