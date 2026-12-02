"""Pooled database connections are checked before they are lent out."""
import pytest

import db_connection


def test_the_pool_checks_a_connection_before_lending_it():
    pool_module = pytest.importorskip("psycopg_pool")
    psycopg = pytest.importorskip("psycopg")
    kwargs = db_connection.pool_kwargs(psycopg)
    assert kwargs["check"] is pool_module.ConnectionPool.check_connection
    assert kwargs["max_lifetime"] == db_connection.POOL_MAX_LIFETIME
