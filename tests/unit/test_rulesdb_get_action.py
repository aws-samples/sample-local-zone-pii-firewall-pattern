# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Unit tests for RulesDBClient.get_action (per-request policy resolution)."""
from __future__ import annotations

from rulesdb.client import RulesDBClient
from rulesdb.models import Action


def _client(monkeypatch, **kw):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    return RulesDBClient(**kw)


# --------------------------------------------------------------------------
# defaults
# --------------------------------------------------------------------------
def test_no_rule_returns_tokenize_by_default(monkeypatch):
    assert _client(monkeypatch).get_action("EMAIL") == Action.TOKENIZE


def test_no_rule_returns_supplied_default(monkeypatch):
    # /chat passes the taxonomy default so enforcement matches the console.
    assert _client(monkeypatch).get_action("TC_KIMLIK", default=Action.BLOCK) == Action.BLOCK


# --------------------------------------------------------------------------
# stored rules
# --------------------------------------------------------------------------
def test_enabled_rule_returns_its_action(monkeypatch):
    client = _client(monkeypatch)
    client.add_rule("EMAIL", action=Action.MASK)
    assert client.get_action("EMAIL") == Action.MASK


def test_disabled_rule_resolves_to_allow(monkeypatch):
    # Turning a policy off means "do not enforce this type" -> pass through.
    client = _client(monkeypatch)
    client.add_rule("EMAIL", action=Action.BLOCK, enabled=False)
    assert client.get_action("EMAIL", default=Action.BLOCK) == Action.ALLOW


def test_action_is_upper_cased(monkeypatch):
    client = _client(monkeypatch)
    client.add_rule("EMAIL", action="tokenize")  # lower-case stored value
    assert client.get_action("EMAIL") == Action.TOKENIZE


# --------------------------------------------------------------------------
# real-time update (the whole point: next call sees the change)
# --------------------------------------------------------------------------
def test_upsert_is_reflected_on_next_call(monkeypatch):
    client = _client(monkeypatch)
    client.add_rule("EMAIL", action=Action.TOKENIZE)
    assert client.get_action("EMAIL") == Action.TOKENIZE
    client.add_rule("EMAIL", action=Action.BLOCK)  # admin flips it to BLOCK
    assert client.get_action("EMAIL") == Action.BLOCK  # no restart, no cache


# --------------------------------------------------------------------------
# department precedence (mirrors get_threshold)
# --------------------------------------------------------------------------
def test_department_rule_wins_over_global(monkeypatch):
    client = _client(monkeypatch)
    client.add_rule("TC_KIMLIK", action=Action.MASK)                      # global
    client.add_rule("TC_KIMLIK", action=Action.BLOCK, department="legal")  # specific
    assert client.get_action("TC_KIMLIK", "legal") == Action.BLOCK
    assert client.get_action("TC_KIMLIK") == Action.MASK
    assert client.get_action("TC_KIMLIK", "hr") == Action.MASK  # falls to global


# --------------------------------------------------------------------------
# fail-safe posture: a backend error degrades toward the intended default
# --------------------------------------------------------------------------
class _BoomBackend:
    persistent = False

    def get_action(self, entity_type, department):
        raise RuntimeError("db down")


def test_backend_error_fails_safe_to_default():
    client = RulesDBClient(backend=_BoomBackend())
    # With no default, fail safe to TOKENIZE (protect, don't leak raw PII)...
    assert client.get_action("EMAIL") == Action.TOKENIZE
    # ...and with the taxonomy default, honor the intended (stronger) policy.
    assert client.get_action("TC_KIMLIK", default=Action.BLOCK) == Action.BLOCK
