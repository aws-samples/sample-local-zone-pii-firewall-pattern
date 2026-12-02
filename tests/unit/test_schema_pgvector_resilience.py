# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Schema-init resilience when pgvector is missing.

Covers the two critical failure modes:
  * The Rules DB's basic policy tables must be created even when the pgvector step
    (``CREATE EXTENSION vector`` + the ``semantic_rules`` vector table) fails.
  * The Vector DB's ``ensure_schema``/``ensure_rules_schema`` must swallow a
    "pgvector not installed" error (log + return False) instead of crashing.

No real PostgreSQL is used: a tiny fake connection simulates a server where the
``vector`` extension / type is unavailable but the ordinary DDL succeeds.
"""
from __future__ import annotations

from contextlib import contextmanager

import pytest

from rulesdb import models
from rulesdb.client import RulesDBClient, _PostgresRulesBackend
from rulesdb.models import (
    CREATE_EXTENSION_VECTOR,
    basic_ddl_statements,
    create_all_sql,
    create_semantic_rules_sql,
    vector_ddl_statements,
)
from vectordb.client import VectorDBClient, _is_pgvector_missing_error


# ==========================================================================
# Fake PostgreSQL connection: no pgvector (extension + vector type missing)
# ==========================================================================
class _FakeCursor:
    def __init__(self, conn: "_FakeConn") -> None:
        self.conn = conn

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *_a) -> bool:
        return False

    def execute(self, sql: str, params=None) -> None:
        self.conn.executed.append(sql)
        low = sql.lower()
        # Simulate a server WITHOUT pgvector: any extension/type reference fails.
        if "create extension" in low and "vector" in low:
            raise RuntimeError(
                'could not open extension control file '
                '"/usr/share/pgsql/extension/vector.control": No such file or directory'
            )
        if "vector(" in low:
            raise RuntimeError('type "vector" does not exist')
        self.conn.succeeded.append(sql)

    def fetchone(self):
        return (1,)

    def fetchall(self):
        # A real cursor raises psycopg.ProgrammingError when the last statement
        # returned no rows; this fake returns none.
        raise RuntimeError("the last operation did not produce a result")


class _FakeConn:
    def __init__(self) -> None:
        self.executed: list[str] = []
        self.succeeded: list[str] = []
        self.commits = 0
        self.rollbacks = 0

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1


class _FakePgRulesBackend(_PostgresRulesBackend):
    """_PostgresRulesBackend whose ``_connection`` yields a fake, pgvector-less conn."""

    def __init__(self, conn: _FakeConn) -> None:
        # Bypass the real __init__ (which would try to configure psycopg pooling).
        self._conn = conn
        self.rules_dim = models.DEFAULT_SEMANTIC_RULES_DIM

    @contextmanager
    def _connection(self):
        yield self._conn


# ==========================================================================
# models.py: the basic tables and the pgvector step are separate
# ==========================================================================
def test_create_all_sql_is_pgvector_free():
    sql = create_all_sql().lower()
    assert "create extension" not in sql
    assert "vector(" not in sql
    assert "semantic_rules" not in sql


def test_basic_ddl_statements_are_individual_and_pgvector_free():
    stmts = basic_ddl_statements()
    assert len(stmts) >= 5  # at least one CREATE TABLE per basic table
    for stmt in stmts:
        assert stmt.strip().endswith(";")
        low = stmt.lower()
        assert "create extension" not in low
        assert "vector(" not in low
    joined = " ".join(stmts).lower()
    for table in models.TABLES:
        assert f"create table if not exists {table} " in joined


def test_vector_ddl_has_extension_then_dimmed_table():
    stmts = vector_ddl_statements(768)
    assert stmts[0] == CREATE_EXTENSION_VECTOR
    assert "vector(768)" in stmts[1]
    assert "semantic_rules" in stmts[1]


def test_create_semantic_rules_sql_rejects_nonpositive_dim():
    assert "vector(384)" in create_semantic_rules_sql(384)
    with pytest.raises(ValueError):
        create_semantic_rules_sql(0)
    with pytest.raises(ValueError):
        create_semantic_rules_sql(-5)


# ==========================================================================
# Rules DB: the basic tables survive a pgvector failure
# ==========================================================================
def test_basic_tables_created_even_when_pgvector_fails():
    conn = _FakeConn()
    backend = _FakePgRulesBackend(conn)

    backend.ensure_schema()  # must NOT raise

    succeeded = " ".join(conn.succeeded).lower()
    # All five basic tables were created and committed.
    for table in models.TABLES:
        assert f"create table if not exists {table} " in succeeded
    # The pgvector step was attempted...
    attempted = " ".join(conn.executed).lower()
    assert "create extension if not exists vector" in attempted
    # ...but the pgvector-dependent table never succeeded.
    assert "semantic_rules" not in succeeded


def test_ensure_basic_schema_isolates_a_failed_statement():
    conn = _FakeConn()
    backend = _FakePgRulesBackend(conn)

    backend.ensure_basic_schema()
    # Every basic statement committed independently (one commit per statement), plus
    # the added-types migration's own transaction (the other migrations read rows with
    # fetchall, which this fake refuses, so they stop before their commit).
    assert conn.commits == len(basic_ddl_statements()) + 1
    assert conn.rollbacks == 0


def test_ensure_vector_schema_is_best_effort_and_silent_on_missing_pgvector():
    conn = _FakeConn()
    backend = _FakePgRulesBackend(conn)
    # Should log a warning internally but never raise.
    backend.ensure_vector_schema()
    assert "semantic_rules" not in " ".join(conn.succeeded).lower()


def test_verify_connection_roundtrips_select_1():
    conn = _FakeConn()
    backend = _FakePgRulesBackend(conn)
    backend.verify_connection()
    assert any(sql.strip().upper().startswith("SELECT 1") for sql in conn.executed)


# ==========================================================================
# Rules DB public client: verify_connection fail-soft semantics
# ==========================================================================
def test_memory_client_verify_connection_true(monkeypatch):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    assert RulesDBClient().verify_connection() is True


def test_public_verify_connection_fails_soft_to_false():
    class _Boom:
        persistent = True

        def verify_connection(self):
            raise RuntimeError("db down")

    client = RulesDBClient(backend=_Boom())
    assert client.verify_connection() is False


def test_public_ensure_schema_runs_both_phases_without_raising():
    conn = _FakeConn()
    client = RulesDBClient(backend=_FakePgRulesBackend(conn))
    client.ensure_schema()  # must not raise even though pgvector is missing
    assert "semantic_rules" not in " ".join(conn.succeeded).lower()


# ==========================================================================
# Vector DB: ensure_schema / ensure_rules_schema swallow pgvector-missing
# ==========================================================================
class _PgVectorMissingBackend:
    persistent = True

    def ensure_schema(self):
        raise RuntimeError(
            'could not open extension control file "vector.control": '
            "No such file or directory"
        )

    def ensure_rules_schema(self, _dim):
        raise RuntimeError('type "vector" does not exist')


class _OtherErrorBackend:
    persistent = True

    def ensure_schema(self):
        raise RuntimeError("disk full")

    def ensure_rules_schema(self, _dim):
        raise RuntimeError("disk full")


def test_vectordb_schema_returns_false_on_missing_pgvector():
    client = VectorDBClient(dim=3, backend=_PgVectorMissingBackend())
    assert client.ensure_schema() is False
    assert client.ensure_rules_schema() is False


def test_vectordb_schema_returns_false_on_other_errors_without_raising():
    client = VectorDBClient(dim=3, backend=_OtherErrorBackend())
    assert client.ensure_schema() is False
    assert client.ensure_rules_schema() is False


def test_vectordb_schema_true_on_success(monkeypatch):
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    monkeypatch.delenv("SEMANTIC_RULES_DIM", raising=False)
    client = VectorDBClient(dim=3)  # in-memory backend
    assert client.ensure_schema() is True
    assert client.ensure_rules_schema() is True


# ==========================================================================
# The pgvector-missing error classifier
# ==========================================================================
def test_is_pgvector_missing_error_matches_known_shapes():
    assert _is_pgvector_missing_error(RuntimeError('type "vector" does not exist'))
    assert _is_pgvector_missing_error(
        RuntimeError('could not open extension control file "vector.control"')
    )


def test_is_pgvector_missing_error_uses_sqlstate():
    exc = RuntimeError("boom")
    exc.sqlstate = "58P01"  # undefined_file
    assert _is_pgvector_missing_error(exc)


def test_is_pgvector_missing_error_ignores_unrelated():
    assert not _is_pgvector_missing_error(RuntimeError("disk full"))
    assert not _is_pgvector_missing_error(RuntimeError("connection refused"))
