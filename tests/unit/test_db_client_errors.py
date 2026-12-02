# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The database clients catch the errors a store call can raise, and only those.

* ``db_connection.DB_ERRORS`` holds ``psycopg.Error`` whenever psycopg is importable, plus the
  stdlib errors of the network, the Vault credential and row decoding.
* Reads that decide protection keep their protective result on each of those
  errors: not allowlisted, the caller's default action (BLOCK for a national id),
  BOX on the page image, no Gemma second opinion, built-in detection only.
* An error type outside the tuple is not swallowed: it reaches the caller.
* A per-call connection is rolled back and closed on a failure of ANY type.
"""
from __future__ import annotations

import sys
import types

import pytest

import db_connection
from rulesdb import client as rules_client
from rulesdb.client import RulesDBClient
from rulesdb.models import Action
from sessionsdb import client as sessions_client
from sessionsdb.client import SessionStore
from vectordb import client as vector_client
from vectordb.client import VectorDBClient

_MODULES = (rules_client, sessions_client, vector_client)

_CONCRETE = [
    OSError("connection reset"),
    db_connection.CredentialsUnavailable("Vault did not issue a database credential"),
    ValueError("bad row"),
    TypeError("bad row"),
    KeyError("column"),
]


class _FakeDriverError(Exception):
    """Stands in for ``psycopg.Error``."""


def test_the_driver_error_is_caught_when_psycopg_is_installed(monkeypatch):
    fake = types.ModuleType("psycopg")
    fake.Error = _FakeDriverError
    monkeypatch.setitem(sys.modules, "psycopg", fake)
    assert db_connection.driver_errors() == (_FakeDriverError,)


def test_without_psycopg_only_stdlib_errors_are_listed(monkeypatch):
    monkeypatch.setitem(sys.modules, "psycopg", None)  # import raises ImportError
    assert db_connection.driver_errors() == ()
    for error in (OSError, RuntimeError, ValueError, TypeError, KeyError):
        assert error in db_connection.DB_ERRORS


@pytest.mark.parametrize("module", _MODULES, ids=lambda m: m.__name__)
def test_every_store_client_uses_the_shared_tuple(module):
    assert module.DB_ERRORS is db_connection.DB_ERRORS


# --------------------------------------------------------------------------
# Rules DB: protective reads
# --------------------------------------------------------------------------
class _FailingRulesBackend:
    persistent = True

    def __init__(self, error: BaseException) -> None:
        self.error = error

    def _raise(self, *_args, **_kwargs):
        raise self.error

    check_whitelist = get_action = get_image_action = _raise
    get_custom_patterns = get_verify_with_gemma = get_threshold = _raise


@pytest.mark.parametrize("error", _CONCRETE, ids=lambda e: type(e).__name__)
def test_a_store_error_keeps_every_protective_read_closed(error):
    client = RulesDBClient(backend=_FailingRulesBackend(error))
    assert client.check_whitelist("12345678901", "TC_KIMLIK") is False
    assert client.get_action("TC_KIMLIK", default=Action.BLOCK) == Action.BLOCK
    assert client.get_action("EMAIL") == Action.TOKENIZE
    assert client.get_image_action("FACE") == Action.BOX
    assert client.get_custom_patterns() == []
    assert client.get_verify_with_gemma("NAME") is False


def test_an_unlisted_error_type_reaches_the_caller():
    client = RulesDBClient(backend=_FailingRulesBackend(ZeroDivisionError()))
    with pytest.raises(ZeroDivisionError):
        client.get_action("TC_KIMLIK", default=Action.BLOCK)


# --------------------------------------------------------------------------
# Sessions DB and Vector DB: fail-soft reads
# --------------------------------------------------------------------------
class _FailingBackend:
    persistent = True

    def __init__(self, error: BaseException) -> None:
        self.error = error

    def __getattr__(self, name):
        def fail(*_args, **_kwargs):
            raise self.error
        return fail


@pytest.mark.parametrize("error", _CONCRETE, ids=lambda e: type(e).__name__)
def test_a_store_error_makes_session_and_vector_reads_fail_soft(error):
    sessions = SessionStore(backend=_FailingBackend(error))
    assert sessions.create_session("user-1") is None
    assert sessions.get_messages("00000000-0000-4000-8000-000000000000") == []
    vectors = VectorDBClient(backend=_FailingBackend(error), dim=4, rules_dim=4)
    assert vectors.search_rules([0.1, 0.2, 0.3, 0.4]) == []
    assert vectors.count_rules() == 0


# --------------------------------------------------------------------------
# Per-call connections: rolled back on any failure
# --------------------------------------------------------------------------
class _Conn:
    def __init__(self) -> None:
        self.events: list = []

    def commit(self) -> None:
        self.events.append("commit")

    def rollback(self) -> None:
        self.events.append("rollback")

    def close(self) -> None:
        self.events.append("close")


def _backends():
    return [
        rules_client._PostgresRulesBackend("postgresql://db.invalid/rules"),
        sessions_client._PostgresSessionsBackend("postgresql://db.invalid/sessions"),
        vector_client._PostgresVectorBackend("postgresql://db.invalid/vectors", 4),
    ]


@pytest.fixture
def per_call(monkeypatch):
    conn = _Conn()
    monkeypatch.setattr(db_connection, "connect", lambda _driver, _url: conn)
    return conn


@pytest.mark.parametrize("index", range(3), ids=["rules", "sessions", "vectors"])
@pytest.mark.parametrize("error", [ZeroDivisionError(), OSError("reset")],
                         ids=["unlisted", "listed"])
def test_a_per_call_connection_rolls_back_on_any_error(per_call, monkeypatch, index, error):
    backend = _backends()[index]
    monkeypatch.setattr(backend, "_ensure_pool", lambda: None)
    monkeypatch.setattr(backend, "_driver", lambda: object())
    with pytest.raises(type(error)):
        with backend._connection():
            raise error
    assert per_call.events == ["rollback", "close"]


@pytest.mark.parametrize("index", range(3), ids=["rules", "sessions", "vectors"])
def test_a_per_call_connection_commits_on_success(per_call, monkeypatch, index):
    backend = _backends()[index]
    monkeypatch.setattr(backend, "_ensure_pool", lambda: None)
    monkeypatch.setattr(backend, "_driver", lambda: object())
    with backend._connection():
        pass
    assert per_call.events == ["commit", "close"]

