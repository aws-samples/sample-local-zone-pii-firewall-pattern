# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The database part of the step-7 check (scripts/backend-checks/vault_e2e_check.py).

It reads one credential from Vault with the app's own ``db_connection`` module,
connects to RULESDB_URL with it (sslmode=verify-full, a TLS session required), runs
SELECT 1 and revokes the lease. A database engine that Vault does not have is
reported with Vault's answer, not as a timeout. The driver is a fake; no network.
"""
from __future__ import annotations

import importlib.util
import secrets
import types
from pathlib import Path

import pytest

import db_connection

_CHECK = Path(__file__).resolve().parents[2] / "scripts" / "backend-checks" / "vault_e2e_check.py"
URL = ("postgresql://10.0.2.200:5432/piifw?sslmode=verify-full"
       "&sslrootcert=/etc/pii-firewall/tls/db-ca.crt")


@pytest.fixture(scope="module")
def check():
    spec = importlib.util.spec_from_file_location("pii_fw_vault_e2e_check", _CHECK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def _clean():
    db_connection.set_credentials(None)
    yield
    db_connection.set_credentials(None)


class _Vault:
    def __init__(self, refuse: str | None = None):
        self.refuse = refuse
        self.reads, self.revoked = [], []

    def read_database_credentials(self, mount, role):
        self.reads.append((mount, role))
        if self.refuse:
            raise RuntimeError(self.refuse)
        return {"username": "v-jwt-piifw-app-x", "password": secrets.token_urlsafe(24),
                "lease_id": f"{mount}/creds/{role}/1", "lease_duration": 3600}

    def revoke_lease(self, lease_id):
        self.revoked.append(lease_id)


def _driver(ssl: bool = True, row=(1,)):
    driver = types.ModuleType("fake_psycopg")
    driver.connects = []

    class OperationalError(Exception):
        pass

    class _Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql):
            driver.sql = sql

        def fetchone(self):
            return row

    class Connection:
        pgconn = types.SimpleNamespace(ssl_in_use=ssl)

        @classmethod
        def connect(cls, conninfo="", **kwargs):
            driver.connects.append((conninfo, sorted(kwargs)))
            return cls()

        def cursor(self):
            return _Cursor()

        def close(self):
            driver.closed = True

    driver.OperationalError = OperationalError
    driver.Connection = Connection
    return driver


def _env(**extra):
    return {"RULESDB_URL": URL, "DB_CREDS_ROLE": "piifw-app", **extra}


def test_a_credential_and_select_1_over_tls_pass(check, capsys):
    vault, driver = _Vault(), _driver()
    assert check.check_database(vault, environ=_env(), psycopg=driver,
                                db_connection=db_connection) is None
    out = capsys.readouterr().out
    assert "DB_CREDS_OK" in out and "DB_SELECT1_TLS_OK" in out
    assert vault.reads == [("database", "piifw-app")]
    # The URL as configured (verify-full); user and password supplied by db_connection.
    assert driver.connects == [(URL, ["password", "user"])]
    assert driver.sql == "SELECT 1" and driver.closed
    assert vault.revoked == ["database/creds/piifw-app/1"]
    # No credential value is printed.
    assert "v-jwt" not in out


def test_an_unconfigured_database_engine_is_named_by_class_only(check, capsys):
    vault = _Vault(refuse='Vault database credential request refused (HTTP 404: no '
                          'handler for route "database/creds/piifw-app").')
    driver = _driver()
    reason = check.check_database(vault, environ=_env(), psycopg=driver,
                                  db_connection=db_connection)
    assert reason == ("database credential: Vault did not issue database/creds/piifw-app "
                      "(CredentialsUnavailable). Run the database step (6g) of deploy.py.")
    assert "HTTP 404" not in reason, "Vault's message stays out of the SSM output"
    assert "\n" not in reason
    assert driver.connects == []
    assert "DB_CREDS_OK" not in capsys.readouterr().out


@pytest.mark.parametrize("url, needle", [
    ("", "RULESDB_URL is not set"),
    ("postgresql://10.0.2.200:5432/piifw?sslmode=require&sslrootcert=/x", "verify-full"),
    ("postgresql://10.0.2.200:5432/piifw?sslmode=verify-full", "verify-full"),
    ("postgresql://app@10.0.2.200:5432/piifw?sslmode=verify-full&sslrootcert=/x",
     "user or password"),
])
def test_the_url_must_be_verify_full_without_a_credential(check, url, needle):
    vault = _Vault()
    reason = check.check_database(vault, environ={"RULESDB_URL": url}, psycopg=_driver(),
                                  db_connection=db_connection)
    assert needle in reason
    assert vault.reads == []


def test_a_connection_without_tls_fails(check):
    vault = _Vault()
    reason = check.check_database(vault, environ=_env(), psycopg=_driver(ssl=False),
                                  db_connection=db_connection)
    assert reason == "database: the connection is not using TLS"
    assert vault.revoked == ["database/creds/piifw-app/1"]

