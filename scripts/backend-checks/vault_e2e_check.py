#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Prove the Backend's whole Vault path works, run ON THE BACKEND.

Uses the deployed modules exactly as the app does: Cognito M2M secret fetched with
the instance role -> access token for scope ``pii-firewall/vault`` -> Vault JWT
login over TLS (deploy CA) -> then:

* reads ``kv/pii-firewall/hmac`` and validates it with the app's own rules (the
  value is never printed);
* writes a random canary mapping under a random session id in
  ``kv/pii-firewall/tokens/``, reads it back, and purges it;
* checks DENIAL: reading the Vault host's LUKS key (``kv/pii-firewall/luks/vault``)
  must be refused by the Backend's policy;
* with ``--database``: reads one credential from ``database/creds/<DB_CREDS_ROLE>``
  (``backend/db_connection.py``, as the app does), connects to ``RULESDB_URL`` with
  it, requires ``sslmode=verify-full`` with a CA file and a TLS session, runs
  ``SELECT 1``, and revokes the lease. A credential Vault does not issue (for
  example, its database engine is not configured) is reported as such, not as a
  timeout.

Output: ``HMAC_KEY_OK``, ``TOKEN_MAP_OK``, ``POLICY_DENY_OK``, with ``--database``
also ``DB_CREDS_OK`` and ``DB_SELECT1_TLS_OK``, then ``VAULT_E2E=PASS``; or
``VAULT_E2E=FAIL reason=...`` (the step and the exception CLASS name only: this
output travels through SSM command output). Exit status 0 only on PASS.
"""
from __future__ import annotations

import importlib
import os
import secrets
import sys
import uuid
from typing import Optional
from urllib.parse import parse_qs, urlsplit

from check_common import prepare_backend, run_check


def _fail(reason: str) -> int:
    print(f"VAULT_E2E=FAIL reason={reason}")
    return 1


def check_database(client, environ=None, psycopg=None,
                   db_connection=None) -> Optional[str]:
    """Vault database credential -> TLS verify-full -> SELECT 1. A FAIL reason or None.

    ``psycopg`` and ``db_connection`` can be passed in (tests); by default the
    deployed modules are imported.
    """
    env = os.environ if environ is None else environ
    url = (env.get("RULESDB_URL") or env.get("VECTORDB_URL") or "").strip()
    if not url:
        return "database: RULESDB_URL is not set in the Backend env file"
    try:
        if psycopg is None:
            psycopg = importlib.import_module("psycopg")
        if db_connection is None:
            db_connection = importlib.import_module("db_connection")
    except ImportError as exc:
        return f"database: cannot import psycopg / db_connection ({type(exc).__name__})"
    try:
        parts = urlsplit(url)
        query = parse_qs(parts.query)
    except ValueError as exc:
        return f"database: RULESDB_URL does not parse ({type(exc).__name__})"
    if (parts.scheme not in ("postgresql", "postgres")
            or query.get("sslmode") != ["verify-full"] or not query.get("sslrootcert")):
        return "database: RULESDB_URL must set sslmode=verify-full and sslrootcert"
    if parts.username or parts.password or "user" in query or "password" in query:
        return "database: RULESDB_URL must not carry a user or password"

    role = (env.get("DB_CREDS_ROLE") or "").strip() or db_connection.DEFAULT_ROLE
    credentials = db_connection.configure(client, environ=env)
    try:
        try:
            credentials.get()
        except db_connection.CredentialsUnavailable as exc:
            return (f"database credential: Vault did not issue database/creds/{role} "
                    f"({type(exc).__name__}). Run the database step (6g) of deploy.py.")
        print("DB_CREDS_OK")
        try:
            conn = db_connection.connect(psycopg, url)
        except db_connection.DB_ERRORS as exc:
            return f"database: TLS connection refused ({type(exc).__name__})"
        try:
            if not getattr(getattr(conn, "pgconn", None), "ssl_in_use", False):
                return "database: the connection is not using TLS"
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                row = cur.fetchone()
        except db_connection.DB_ERRORS as exc:
            return f"database: SELECT 1 failed ({type(exc).__name__})"
        finally:
            conn.close()
        if not row or row[0] != 1:
            return "database: SELECT 1 returned an unexpected row"
        print("DB_SELECT1_TLS_OK")
        return None
    finally:
        db_connection.revoke()


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    want_database = "--database" in args
    problem = prepare_backend()
    if problem:
        return _fail(problem)
    try:
        from orchestrator.hmac_key import HmacKeyError, load_hmac_key
        from orchestrator.token_vault import TokenVaultError, VaultTokenVault
        from orchestrator.tokenizer import PIITokenizer
        from orchestrator.vault_client import VaultClient, VaultError
    except ImportError as exc:
        return _fail(f"cannot import the Backend modules ({type(exc).__name__})")

    try:
        client = VaultClient.from_env()
    except VaultError as exc:
        return _fail(f"bad Vault config ({type(exc).__name__})")
    if client is None:
        return _fail("VAULT_ADDR is not set in the Backend env file")

    try:
        load_hmac_key(dev_mode=False, vault=client)
    except HmacKeyError as exc:
        return _fail(f"HMAC key ({type(exc).__name__})")
    print("HMAC_KEY_OK")

    store = VaultTokenVault(client)
    sid = str(uuid.uuid4())
    canary = secrets.token_urlsafe(16)
    token = PIITokenizer(secret_key=secrets.token_bytes(32)).token_for("DEPLOY_CHECK", canary)
    try:
        store.put_mappings(sid, [(token, "DEPLOY_CHECK", canary)])
        found = store.lookup(sid, [token])
        store.purge_session(sid)
    except TokenVaultError as exc:
        return _fail(f"token map ({type(exc).__name__})")
    if found.get(token) != canary:
        return _fail("token map round trip returned a different value")
    if store.lookup(sid, [token]):
        return _fail("token map purge left the mapping behind")
    print("TOKEN_MAP_OK")

    try:
        client.kv_read("pii-firewall/luks/vault")
    except VaultError:
        print("POLICY_DENY_OK")
    else:
        return _fail("the Backend policy can read the Vault host's LUKS key")

    if want_database:
        problem = check_database(client)
        if problem:
            return _fail(problem)
    print("VAULT_E2E=PASS")
    return 0


if __name__ == "__main__":
    sys.exit(run_check(main, _fail))
