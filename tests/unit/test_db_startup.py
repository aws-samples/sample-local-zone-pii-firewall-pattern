# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The Backend's startup waits a bounded time for the database.

When the database is not reachable, startup ends after DB_STARTUP_WAIT_S with the
database marked unavailable, /health reports it, the attempt is retried in the
background, and /health reports ``ok`` once the database answers.
"""
from __future__ import annotations

import threading
import time

import pytest

from orchestrator import db_startup
from orchestrator.db_startup import DatabaseStartup


def _until(predicate, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return False


# --------------------------------------------------------------------------- #
# DatabaseStartup
# --------------------------------------------------------------------------- #
def test_wait_returns_within_the_bound_when_the_database_never_answers():
    release = threading.Event()
    startup = DatabaseStartup(lambda: release.wait(30), enabled=True, wait_s=0.3,
                              retry_s=0.01)
    startup.start()
    started = time.monotonic()
    assert startup.wait() == db_startup.UNAVAILABLE
    assert time.monotonic() - started < 1.5
    release.set()  # the attempt in progress now succeeds
    assert _until(lambda: startup.status() == db_startup.OK)
    startup.stop()


def test_a_failed_attempt_is_retried_in_the_background():
    results = iter([False, RuntimeError("refused"), True])

    def init():
        value = next(results)
        if isinstance(value, Exception):
            raise value
        return value

    startup = DatabaseStartup(init, enabled=True, wait_s=2, retry_s=0.01)
    startup.start()
    assert startup.wait() == db_startup.UNAVAILABLE  # the first attempt ended: False
    assert _until(lambda: startup.status() == db_startup.OK)
    assert startup.attempts == 3


def test_a_reachable_database_is_ok_at_once():
    startup = DatabaseStartup(lambda: True, enabled=True, wait_s=5)
    startup.start()
    started = time.monotonic()
    assert startup.wait() == db_startup.OK
    assert time.monotonic() - started < 1.0


def test_stop_ends_the_retries():
    calls = []
    startup = DatabaseStartup(lambda: calls.append(1) and False, enabled=True,
                              wait_s=1, retry_s=0.05)
    startup.start()
    startup.wait()
    startup.stop()
    time.sleep(0.2)
    seen = len(calls)
    time.sleep(0.2)
    assert len(calls) == seen


def test_without_a_database_nothing_runs():
    startup = DatabaseStartup(lambda: pytest.fail("must not run"), enabled=False)
    startup.start()
    assert startup.wait() == db_startup.DISABLED
    assert startup.status() == db_startup.DISABLED


@pytest.mark.parametrize("raw, expected", [
    (None, 20.0), ("", 20.0), ("7.5", 7.5), ("abc", 20.0), ("0", 20.0), ("-3", 20.0),
])
def test_the_bound_comes_from_db_startup_wait_s(raw, expected):
    env = {} if raw is None else {"DB_STARTUP_WAIT_S": raw}
    assert db_startup.wait_from_env(env) == expected


# --------------------------------------------------------------------------- #
# The app: startup with an unreachable database
# --------------------------------------------------------------------------- #
class _UnreachableRulesBackend:
    """A PostgreSQL-backed store whose connection blocks until ``reachable`` is set."""

    persistent = True

    def __init__(self):
        self.reachable = threading.Event()
        self.schema_runs = 0

    def verify_connection(self):
        if not self.reachable.wait(30):
            raise ConnectionError("database unreachable")

    def ensure_schema(self):
        self.schema_runs += 1

    def purge_review_items(self, older_than_days):
        return 0


@pytest.fixture
def app_module():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    import orchestrator.app as module

    return module


def test_startup_with_an_unreachable_database_ends_within_the_bound(app_module, monkeypatch):
    from fastapi.testclient import TestClient
    from rulesdb.client import RulesDBClient

    backend = _UnreachableRulesBackend()
    monkeypatch.setattr(app_module, "rulesdb", RulesDBClient(backend=backend))
    bound = 0.5
    startup = DatabaseStartup(app_module._init_databases, enabled=True, wait_s=bound,
                              retry_s=0.01)
    monkeypatch.setattr(app_module, "db_startup", startup)

    started = time.monotonic()
    with TestClient(app_module.app) as client:
        assert time.monotonic() - started < bound + 2.0
        body = client.get("/health").json()
        assert body == {"status": "ok", "database": "unavailable"}
        assert backend.schema_runs == 0  # the schema waits for a reachable database
        backend.reachable.set()
        assert _until(lambda: client.get("/health").json()["database"] == "ok")
        assert backend.schema_runs == 1


def test_health_reports_disabled_without_a_database(app_module, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(app_module, "db_startup",
                        DatabaseStartup(lambda: True, enabled=False))
    with TestClient(app_module.app) as client:
        assert client.get("/health").json() == {"status": "ok", "database": "disabled"}
