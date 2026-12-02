# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""
Guards the "every statement is a literal string" property of the PostgreSQL backends.

WHY THIS FILE EXISTS
--------------------
The three DB clients used to build statements with ``psycopg.sql.SQL(...).format(
sql.Identifier(table))`` so the table names could be reconfigured at runtime. That
composition was injection-safe, but it meant the SQL text was assembled at call
time, and static analysis cannot tell such composition apart from real string
concatenation. Table/index names are now compile-time constants and every
statement handed to ``cursor.execute()`` is a plain ``str`` with ``%s`` bound
parameters.

These tests pin that property down (a future ``sql.SQL(...)`` or f-string would
fail them) and cover the two queries whose *shape* changed as a result:

  * ``_PostgresRulesBackend.get_audit_log`` -- optional filters are now NULL bound
    parameters inside one fixed statement instead of a composed WHERE clause.
  * ``_PostgresSessionsBackend.get_messages`` -- one pre-baked statement per sort
    direction, with ``LIMIT NULL`` (PostgreSQL's "no limit") for the unlimited case.

No real PostgreSQL is used: a recording fake connection captures every statement
and its parameters. That means these tests verify the statements and bindings the
backends *emit*, not that PostgreSQL accepts them.
"""
from __future__ import annotations

from contextlib import contextmanager

import pytest

from rulesdb.client import _PostgresRulesBackend
from sessionsdb.client import (
    _SELECT_MESSAGES_ASC_SQL,
    _SELECT_MESSAGES_DESC_SQL,
    _PostgresSessionsBackend,
)
from vectordb.client import _PostgresVectorBackend


# ==========================================================================
# Recording fake connection
# ==========================================================================
class _RecordingCursor:
    def __init__(self, conn: "_RecordingConn") -> None:
        self.conn = conn
        self.rowcount = 1
        self._last = ""

    def __enter__(self) -> "_RecordingCursor":
        return self

    def __exit__(self, *_a) -> bool:
        return False

    def execute(self, sql, params=None) -> None:
        self._last = sql if isinstance(sql, str) else ""
        self.conn.calls.append((sql, params))

    def fetchone(self):
        # count(*) callers coerce row[0] to int; everything else wants the row.
        if self._last.startswith("SELECT count("):
            return (0,)
        return self.conn.row

    def fetchall(self):
        return self.conn.rows


class _RecordingConn:
    def __init__(self, row=(0,), rows=()) -> None:
        self.calls: list[tuple] = []
        self.row = row
        self.rows = list(rows)
        self.commits = 0
        self.rollbacks = 0

    def cursor(self) -> _RecordingCursor:
        return _RecordingCursor(self)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1


def _bind(backend, conn: _RecordingConn):
    """Point a backend's ``_connection()`` at the recording fake."""

    @contextmanager
    def _connection():
        yield conn

    backend._connection = _connection
    return backend


def _vector_backend(conn: _RecordingConn) -> _PostgresVectorBackend:
    backend = _PostgresVectorBackend("postgres:///unused", dim=4)
    backend.rules_dim = 4
    return _bind(backend, conn)


def _rules_backend(conn: _RecordingConn) -> _PostgresRulesBackend:
    return _bind(_PostgresRulesBackend("postgres:///unused", rules_dim=4), conn)


def _sessions_backend(conn: _RecordingConn) -> _PostgresSessionsBackend:
    return _bind(_PostgresSessionsBackend("postgres:///unused"), conn)


# ==========================================================================
# Every statement is a plain string literal
# ==========================================================================
def _exercise_vector_backend(conn: _RecordingConn) -> None:
    backend = _vector_backend(conn)
    backend.ensure_schema()
    backend.ensure_rules_schema(4)
    backend.store_document("d1", "tok", ["c0", "c1"], [[0.1] * 4, [0.2] * 4], {"k": "v"})
    backend.search_similar([0.1] * 4, 5)
    backend.get_document("d1")
    backend.store_rule("r1", [0.1] * 4, "example", "block", "desc", {"k": "v"})
    backend.search_rules([0.1] * 4, 5)
    backend.list_rules()
    backend.delete_rule("r1")
    backend.count_rules()


def test_vector_backend_emits_only_string_statements():
    conn = _RecordingConn(row=("d1", "tok", {}), rows=[])
    _exercise_vector_backend(conn)
    assert conn.calls, "no statements recorded"
    for sql, _params in conn.calls:
        assert type(sql) is str, f"non-literal statement: {sql!r}"


def test_vector_backend_uses_the_fixed_table_names():
    conn = _RecordingConn(row=("d1", "tok", {}), rows=[])
    _exercise_vector_backend(conn)
    text = " ".join(sql for sql, _ in conn.calls)
    for table in ("rag_documents", "rag_chunks", "rag_semantic_rules"):
        assert table in text
    # No identifier placeholders left over from the psycopg.sql composition.
    # ('{}' on its own would match the "DEFAULT '{}'::jsonb" column defaults.)
    for placeholder in ("FROM {", "INTO {", "{tbl}", "{docs}", "{chunks}", "{idx}", "{dim}"):
        assert placeholder not in text


def test_vector_backend_binds_values_never_inlines_them():
    conn = _RecordingConn(row=("d1", "tok", {}), rows=[])
    backend = _vector_backend(conn)
    backend.store_document("d1", "tok", ["c0"], [[0.5] * 4], {"k": "v"})
    inserts = [
        (sql, params) for sql, params in conn.calls if sql.startswith("INSERT INTO")
    ]
    assert inserts, "no INSERT recorded"
    for sql, params in inserts:
        assert "%s" in sql and params, f"values not bound in {sql!r}"
        assert "d1" not in sql


def test_chunks_and_rules_ddl_carry_their_own_vector_width():
    conn = _RecordingConn()
    backend = _vector_backend(conn)
    backend.dim = 1024
    backend.ensure_schema()
    backend.ensure_rules_schema(768)
    ddl = [sql for sql, _ in conn.calls if "CREATE TABLE" in sql]
    assert any("rag_chunks" in sql and "vector(1024)" in sql for sql in ddl)
    assert any("rag_semantic_rules" in sql and "vector(768)" in sql for sql in ddl)


def test_ann_index_falls_back_from_hnsw_to_ivfflat():
    """The HNSW -> IVFFlat -> sequential-scan fallback survived the rewrite."""

    class _NoHnswConn(_RecordingConn):
        def cursor(self):
            cursor = _RecordingCursor(self)
            original = cursor.execute

            def execute(sql, params=None):
                original(sql, params)
                if "hnsw" in sql:
                    raise RuntimeError('access method "hnsw" does not exist')

            cursor.execute = execute
            return cursor

    conn = _NoHnswConn()
    backend = _vector_backend(conn)
    backend._create_vector_index(conn, "rag_chunks")
    attempted = [sql for sql, _ in conn.calls if "CREATE INDEX" in sql]
    assert len(attempted) == 2
    assert "hnsw" in attempted[0] and "ivfflat" in attempted[1]
    assert conn.rollbacks == 1 and conn.commits == 1


# ==========================================================================
# rulesdb: optional audit filters as NULL parameters
# ==========================================================================
def test_audit_log_statement_is_constant_across_filter_combinations():
    statements = set()
    for kwargs in (
        {"layers": None, "action": None, "entity_type": None},
        {"layers": [1, 2], "action": None, "entity_type": None},
        {"layers": None, "action": "block", "entity_type": None},
        {"layers": [1], "action": "mask", "entity_type": "EMAIL"},
    ):
        conn = _RecordingConn(row=(0,), rows=[])
        _rules_backend(conn).get_audit_log(limit=10, offset=0, **kwargs)
        for sql, _params in conn.calls:
            assert type(sql) is str
        statements.add(tuple(sql for sql, _ in conn.calls))
    assert len(statements) == 1, "audit_log SQL text varies with the filters"


def test_audit_log_unfiltered_binds_all_nulls():
    conn = _RecordingConn(row=(0,), rows=[])
    _rules_backend(conn).get_audit_log(
        limit=10, offset=5, layers=None, action=None, entity_type=None
    )
    count_sql, count_params = conn.calls[0]
    assert count_sql.startswith("SELECT count(*) FROM audit_log WHERE ")
    assert list(count_params) == [None] * 6
    _rows_sql, rows_params = conn.calls[1]
    # Each filter is bound twice (IS NULL test + predicate), then LIMIT/OFFSET.
    assert list(rows_params) == [None] * 6 + [10, 5]


def test_audit_log_filters_are_bound_twice_each():
    conn = _RecordingConn(row=(0,), rows=[])
    _rules_backend(conn).get_audit_log(
        limit=7, offset=0, layers=[1, 2], action="block", entity_type="EMAIL"
    )
    _sql, params = conn.calls[1]
    assert list(params) == [
        [1, 2],
        [1, 2],
        "block",
        "block",
        '[{"type": "EMAIL"}]',
        '[{"type": "EMAIL"}]',
        7,
        0,
    ]


def test_audit_log_empty_layer_list_is_treated_as_no_filter():
    conn = _RecordingConn(row=(0,), rows=[])
    _rules_backend(conn).get_audit_log(
        limit=10, offset=0, layers=[], action="", entity_type=""
    )
    _sql, params = conn.calls[0]
    assert list(params) == [None] * 6


# ==========================================================================
# sessionsdb: pre-baked statement per sort direction, LIMIT NULL for "all"
# ==========================================================================
@pytest.mark.parametrize(
    "newest_first,expected",
    [(True, _SELECT_MESSAGES_DESC_SQL), (False, _SELECT_MESSAGES_ASC_SQL)],
)
def test_get_messages_picks_the_prebaked_statement(newest_first, expected):
    conn = _RecordingConn(rows=[])
    _sessions_backend(conn).get_messages(
        "11111111-1111-1111-1111-111111111111", limit=None, newest_first=newest_first
    )
    sql, _params = conn.calls[0]
    assert sql == expected
    assert type(sql) is str


def test_get_messages_without_a_limit_binds_null():
    conn = _RecordingConn(rows=[])
    _sessions_backend(conn).get_messages(
        "11111111-1111-1111-1111-111111111111", limit=None, newest_first=False
    )
    _sql, params = conn.calls[0]
    assert params[1] is None


def test_get_messages_with_a_limit_binds_the_int():
    conn = _RecordingConn(rows=[])
    _sessions_backend(conn).get_messages(
        "11111111-1111-1111-1111-111111111111", limit=25, newest_first=True
    )
    _sql, params = conn.calls[0]
    assert params[1] == 25


def test_message_statements_differ_only_in_sort_direction():
    assert _SELECT_MESSAGES_ASC_SQL.replace("ORDER BY id ASC", "ORDER BY id DESC") == (
        _SELECT_MESSAGES_DESC_SQL
    )
    for sql in (_SELECT_MESSAGES_ASC_SQL, _SELECT_MESSAGES_DESC_SQL):
        assert sql.endswith("LIMIT %s;")
