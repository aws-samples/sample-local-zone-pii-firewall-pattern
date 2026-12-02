#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Prove the Backend reaches PostgreSQL with a Vault-issued credential, run ON THE BACKEND.

Loads the Backend's environment and IdP client secrets the way the app does at
startup, logs in to Vault (JWT login with the M2M token, scope pii-firewall/vault),
reads ``database/creds/piifw-app``, then builds the deployed ``RulesDBClient``, runs
``ensure_schema()`` and a real ``SELECT 1`` over TLS (``sslmode=verify-full`` with
the deploy CA). The credential lease is revoked at the end.

Output lines: ``RULESDB_ENABLED True|False``, ``DB_CREDS=vault`` when Vault issued a
credential, and ``RULESDB_CONN_OK`` / ``RULESDB_CONN_FAIL reason=...``. Exit status
0 only when the connection works. No credential is printed.
"""
from __future__ import annotations

import sys

from check_common import prepare_backend, run_check


def fail(reason: str) -> int:
    print(f"RULESDB_CONN_FAIL reason={reason}")
    return 1


def main() -> int:
    problem = prepare_backend()
    if problem:
        print(f"RULESDB_CONN_FAIL reason={problem}")
        return 1
    try:
        import db_connection
        from orchestrator.vault_client import VaultClient, VaultError
        from rulesdb.client import RulesDBClient
    except ImportError as exc:  # reported as a type, never a value
        print(f"RULESDB_CONN_FAIL reason=cannot import the Backend modules "
              f"({type(exc).__name__})")
        return 1
    try:
        vault = VaultClient.from_env()
    except VaultError as exc:  # reported as a type, never a value
        print(f"RULESDB_CONN_FAIL reason=vault client ({type(exc).__name__})")
        return 1
    if vault is None:
        print("RULESDB_CONN_FAIL reason=VAULT_ADDR is not set")
        return 1
    credentials = db_connection.configure(vault)
    try:
        credentials.get()
        print("DB_CREDS=vault")
        client = RulesDBClient()
        print("RULESDB_ENABLED", client.enabled)
        client.ensure_schema()
        connected = client.verify_connection()
    except db_connection.DB_ERRORS as exc:  # reported as a type, never a value
        print(f"RULESDB_CONN_FAIL reason={type(exc).__name__}")
        return 1
    finally:
        db_connection.revoke()
    if not (client.enabled and connected):
        print("RULESDB_CONN_FAIL reason=SELECT 1 did not round-trip")
        return 1
    print("RULESDB_CONN_OK")
    return 0


if __name__ == "__main__":
    sys.exit(run_check(main, fail))
