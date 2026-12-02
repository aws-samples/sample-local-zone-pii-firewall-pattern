# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Tests for backend/db_connection.py and the PostgreSQL wiring scripts/deploy.py writes.

The Backend logs in to PostgreSQL with a short-lived credential from Vault's database
secrets engine. A connection URL is read once at start-up and ``psycopg_pool`` opens
new connections for the life of the process, so:

* every NEW connection gets the current credential (never one baked into the URL);
* the credential is re-read once two thirds of its lease has passed;
* a refused login re-reads the credential and retries once;
* the lease is revoked at shutdown;
* the URL carries no user and no password, and requires verify-full TLS;
* pg_hba.conf has TLS-only lines for the Backend's IP and Vault's role.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

import db_connection
from db_connection import CredentialsUnavailable, VaultCredentials
from throwaway import _throwaway_secret

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEPLOY = _REPO_ROOT / "scripts" / "deploy.py"
_CLIENTS = {
    "rules": _REPO_ROOT / "backend" / "rulesdb" / "client.py",
    "vector": _REPO_ROOT / "backend" / "vectordb" / "client.py",
    "sessions": _REPO_ROOT / "backend" / "sessionsdb" / "client.py",
}


_ISSUED = {}


def _issued_secret(tag: str) -> str:
    """The test-only credential handed out as number ``tag`` (generated at run time)."""
    return _ISSUED.setdefault(tag, _throwaway_secret())


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class _Vault:
    """Hands out numbered credentials and records revocations."""

    def __init__(self, lease=3600):
        self.issued = 0
        self.revoked = []
        self.lease = lease
        self.fail = False

    def read(self):
        if self.fail:
            raise RuntimeError("Vault unreachable")
        self.issued += 1
        return {"username": f"v-app-{self.issued}",
                "password": _issued_secret(str(self.issued)),
                "lease_id": f"database/creds/piifw-app/{self.issued}",
                "lease_duration": self.lease}

    def revoke(self, lease_id):
        self.revoked.append(lease_id)


class _FakePsycopg:
    """Stands in for the psycopg module; records every connect() call."""

    class OperationalError(Exception):
        pass

    def __init__(self, refuse_first=0):
        calls = self.calls = []
        state = {"refuse": refuse_first}
        error = self.OperationalError

        class Connection:
            @classmethod
            def connect(cls, conninfo="", **kwargs):
                calls.append({"conninfo": conninfo, "kwargs": kwargs})
                if state["refuse"]:
                    state["refuse"] -= 1
                    raise error(f'password authentication failed for user "{kwargs["user"]}"')
                return f"conn-{len(calls)}"

        self.Connection = Connection


@pytest.fixture()
def vault():
    clock = _Clock()
    fake = _Vault()
    creds = VaultCredentials(fake.read, fake.revoke, clock=clock)
    db_connection.set_credentials(creds)
    yield fake, creds, clock
    db_connection.set_credentials(None)


def test_every_new_connection_gets_the_current_vault_credential(vault):
    fake, _creds, _clock = vault
    driver = _FakePsycopg()
    cls = db_connection.connection_class(driver)
    cls.connect("postgresql://10.0.2.200:5432/piifw")
    cls.connect("postgresql://10.0.2.200:5432/piifw")
    users = [c["kwargs"]["user"] for c in driver.calls]
    assert users == ["v-app-1", "v-app-1"] and fake.issued == 1
    assert driver.calls[0]["kwargs"]["password"] == _issued_secret("1")
    assert driver.calls[0]["conninfo"] == "postgresql://10.0.2.200:5432/piifw"


def test_the_credential_is_reread_after_two_thirds_of_its_lease(vault):
    fake, creds, clock = vault
    assert creds.get()[0] == "v-app-1"
    clock.now += 3600 * 2 / 3 - 1
    assert creds.get()[0] == "v-app-1"
    clock.now += 2
    assert creds.get()[0] == "v-app-2" and fake.issued == 2


def test_a_refused_login_reads_a_new_credential_and_retries_once(vault):
    fake, _creds, _clock = vault
    driver = _FakePsycopg(refuse_first=1)
    assert db_connection.connection_class(driver).connect("u") == "conn-2"
    assert [c["kwargs"]["user"] for c in driver.calls] == ["v-app-1", "v-app-2"]


def test_a_second_refusal_is_raised(vault):
    driver = _FakePsycopg(refuse_first=2)
    with pytest.raises(driver.OperationalError):
        db_connection.connection_class(driver).connect("u")


def test_other_connect_kwargs_survive(vault):
    driver = _FakePsycopg()
    db_connection.connection_class(driver).connect("u", autocommit=True)
    assert driver.calls[0]["kwargs"]["autocommit"] is True


def test_no_vault_client_means_no_connection():
    db_connection.set_credentials(None)
    driver = _FakePsycopg()
    with pytest.raises(CredentialsUnavailable):
        db_connection.connection_class(driver).connect("u")
    assert driver.calls == []


def test_a_vault_failure_is_reported_without_a_value(vault):
    fake, creds, _clock = vault
    fake.fail = True
    with pytest.raises(CredentialsUnavailable, match="RuntimeError"):
        creds.get()


def test_the_lease_is_revoked_at_shutdown(vault):
    fake, creds, _clock = vault
    creds.get()
    db_connection.revoke()
    assert fake.revoked == ["database/creds/piifw-app/1"]
    db_connection.revoke()
    assert fake.revoked == ["database/creds/piifw-app/1"], "revoked once"


def test_credentials_are_never_logged(vault, caplog):
    _fake, creds, _clock = vault
    with caplog.at_level("DEBUG"):
        creds.get()
        creds.revoke()
    text = " ".join(r.getMessage() for r in caplog.records)
    assert _issued_secret("1") not in text and "v-app-1" not in text


def test_configure_reads_the_role_from_the_environment():
    class Client:
        def __init__(self):
            self.asked = []

        def read_database_credentials(self, mount, role):
            self.asked.append((mount, role))
            return {"username": "u", "password": _throwaway_secret(),
                    "lease_id": "l", "lease_duration": 600}

        def revoke_lease(self, lease_id):
            pass

    client = Client()
    try:
        creds = db_connection.configure(client, environ={"DB_CREDS_ROLE": "other-role"})
        creds.get()
        assert client.asked == [("database", "other-role")]
        assert db_connection.configure(None) is None
    finally:
        db_connection.set_credentials(None)


def test_the_connection_class_is_stable_per_driver():
    driver = _FakePsycopg()
    assert db_connection.connection_class(driver) is db_connection.connection_class(driver)
    assert db_connection.connection_class(_FakePsycopg()) is not \
        db_connection.connection_class(driver)


def test_pool_kwargs_hands_the_class_and_a_max_lifetime_to_psycopg_pool():
    driver = _FakePsycopg()
    kwargs = db_connection.pool_kwargs(driver)
    assert kwargs["connection_class"] is db_connection.connection_class(driver)
    assert 0 < kwargs["max_lifetime"] <= 3600 * 2 / 3


# --------------------------------------------------------------------------- #
# The three DB clients are wired to it
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", sorted(_CLIENTS))
def test_each_db_client_builds_its_pool_with_the_vault_connection_class(name):
    source = _CLIENTS[name].read_text(encoding="utf-8")
    assert "import db_connection" in source, f"{name} does not import db_connection"
    assert "db_connection.pool_kwargs(self._psycopg)" in source
    assert "db_connection.connect(self._driver(), self.url)" in source
    assert "self._driver().connect(self.url)" not in source


@pytest.mark.parametrize("name", sorted(_CLIENTS))
def test_the_driver_is_resolved_before_the_pool_is_built(name):
    """``pool_kwargs(self._psycopg)`` needs ``_driver()`` to have run first."""
    tree = ast.parse(_CLIENTS[name].read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_ensure_pool":
            body = ast.dump(node)
            assert body.index("'_driver'") < body.index("'pool_kwargs'"), name
            break
    else:
        raise AssertionError(f"{name} has no _ensure_pool to check")


def test_the_app_configures_vault_credentials_and_revokes_at_shutdown():
    source = (_REPO_ROOT / "backend" / "orchestrator" / "app.py").read_text(encoding="utf-8")
    assert "db_connection.configure(vault_client)" in source
    assert "db_connection.revoke()" in source


# --------------------------------------------------------------------------- #
# What scripts/deploy.py writes
# --------------------------------------------------------------------------- #
def _function_source(name: str) -> str:
    source = _DEPLOY.read_text(encoding="utf-8")
    match = re.search(rf"def {name}\(.*?\n(?=\ndef |\n# ---|\n[A-Z_]+ = )", source, re.S)
    assert match, f"{name} is gone from deploy.py; update this test with it"
    return match.group(0)


def _deploy():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("_pf_deploy_db", _DEPLOY)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _rendered_db_url() -> str:
    deploy = _deploy()
    assert deploy.BACKEND_DB_CA == "/etc/pii-firewall/tls/db-ca.crt"
    return deploy._db_url("10.0.2.200")


def test_the_backend_url_requires_full_certificate_verification():
    query = parse_qs(urlparse(_rendered_db_url()).query)
    assert query["sslmode"] == ["verify-full"]
    assert query["sslrootcert"] == ["/etc/pii-firewall/tls/db-ca.crt"]


def test_the_backend_url_carries_no_user_and_no_password():
    parsed = urlparse(_rendered_db_url())
    assert parsed.username is None and parsed.password is None
    assert (parsed.hostname, parsed.port, parsed.path) == ("10.0.2.200", 5432, "/piifw")


def test_sslmode_disable_is_not_in_deploy():
    assert "sslmode=disable" not in _DEPLOY.read_text(encoding="utf-8")


def test_deploy_ships_only_the_ca_certificate_to_the_backend():
    source = _DEPLOY.read_text(encoding="utf-8")
    assert "ssm_put_file(ssm, backend_id, BACKEND_DB_CA, ca_cert," in source
    assert "ca_cert = _extract_ca_certificate(out)" in source
    assert "ssm_put_file(ssm, backend_id, DB_TLS_PG_KEY" not in source


def test_pg_hba_is_tls_only_for_the_backend_ip_and_vaults_role():
    deploy = _deploy()
    lines = deploy._pg_hba("10.0.2.15")
    tcp = [ln for ln in lines if not ln.startswith(("#", "local"))]
    assert tcp and all(ln.startswith("hostssl ") and ln.endswith("scram-sha-256")
                       for ln in tcp)
    assert any("10.0.2.15/32" in ln and ln.split()[1] == "piifw" for ln in tcp)
    assert any("127.0.0.1/32" in ln and ln.split()[2] == "piifw_vault" for ln in tcp)
    assert not any(ln.split()[0] == "host" for ln in lines)
    with pytest.raises(deploy.StepError):
        deploy._pg_hba("10.0.2.15/0 trust\nhost all all 0.0.0.0")


def test_postgres_listens_on_the_private_ip_and_loopback_with_tls():
    source = _function_source("deploy_database_credentials")
    assert "listen_addresses = '{vault_ip},127.0.0.1'" in source
    assert '"ssl = on",' in source and "ssl_min_protocol_version = 'TLSv1.2'" in source
    assert "configure-database" in source
