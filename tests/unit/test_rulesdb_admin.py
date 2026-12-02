# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Unit tests for the admin read API added to rulesdb.client (in-memory backend).

Covers ``list_rules`` (backs GET /admin/policies) and ``get_audit_log``
(backs GET /admin/audit and /admin/alerts): filtering, pagination, newest-first
ordering, epoch-millisecond timestamps, and the PII-safe entity summary.
"""
from __future__ import annotations

import time

from rulesdb.client import RulesDBClient
from rulesdb.models import Action


def _client(monkeypatch, **kw):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    monkeypatch.delenv("RULESDB_AUDIT_RAW", raising=False)
    kw.setdefault("default_threshold", 0.5)
    return RulesDBClient(**kw)


# --------------------------------------------------------------------------
# list_rules
# --------------------------------------------------------------------------
def test_list_rules_empty_by_default(monkeypatch):
    assert _client(monkeypatch).list_rules() == []


def test_list_rules_returns_added_rows(monkeypatch):
    client = _client(monkeypatch)
    client.add_rule("EMAIL", threshold=0.4, action=Action.TOKENIZE)
    client.add_rule("TC_KIMLIK", action=Action.BLOCK, enabled=False)

    rules = {r["entity_type"]: r for r in client.list_rules()}
    assert set(rules) == {"EMAIL", "TC_KIMLIK"}
    assert rules["EMAIL"]["action"] == "TOKENIZE"
    assert rules["EMAIL"]["threshold"] == 0.4
    assert rules["EMAIL"]["enabled"] is True
    assert rules["TC_KIMLIK"]["action"] == "BLOCK"
    assert rules["TC_KIMLIK"]["enabled"] is False
    # Every row exposes the fields the admin policies endpoint overlays.
    for row in rules.values():
        assert {"id", "entity_type", "threshold", "action", "department", "enabled"} <= set(row)


def test_list_rules_reflects_upsert(monkeypatch):
    client = _client(monkeypatch)
    client.add_rule("EMAIL", action=Action.TOKENIZE)
    client.add_rule("EMAIL", action=Action.MASK)  # same (type, dept) -> update in place
    rows = [r for r in client.list_rules() if r["entity_type"] == "EMAIL"]
    assert len(rows) == 1
    assert rows[0]["action"] == "MASK"


# --------------------------------------------------------------------------
# get_audit_log
# --------------------------------------------------------------------------
def test_get_audit_log_empty(monkeypatch):
    result = _client(monkeypatch).get_audit_log()
    assert result == {"rows": [], "total": 0}


def test_get_audit_log_orders_newest_first_and_stamps_epoch_ms(monkeypatch):
    client = _client(monkeypatch)
    before = int(time.time() * 1000)
    client.log_detection("sess-1", entities=[{"type": "EMAIL"}], action=Action.TOKENIZE, layer=1)
    client.log_detection("sess-2", entities=[{"type": "NAME"}], action=Action.BLOCK, layer=3)
    after = int(time.time() * 1000)

    result = client.get_audit_log()
    assert result["total"] == 2
    rows = result["rows"]
    # Newest first (sess-2 logged last).
    assert rows[0]["request_id"] == "sess-2"
    assert rows[1]["request_id"] == "sess-1"
    # ts is epoch milliseconds within the window we just observed.
    for row in rows:
        assert isinstance(row["ts"], int)
        assert before <= row["ts"] <= after + 1000


def test_get_audit_log_pagination(monkeypatch):
    client = _client(monkeypatch)
    for i in range(5):
        client.log_detection(f"sess-{i}", entities=[{"type": "EMAIL"}], action=Action.TOKENIZE, layer=1)

    page1 = client.get_audit_log(limit=2, offset=0)
    page2 = client.get_audit_log(limit=2, offset=2)
    assert page1["total"] == 5 and page2["total"] == 5
    assert len(page1["rows"]) == 2 and len(page2["rows"]) == 2
    # No overlap between consecutive pages.
    ids = {r["id"] for r in page1["rows"]} | {r["id"] for r in page2["rows"]}
    assert len(ids) == 4


def test_get_audit_log_filters_by_layers(monkeypatch):
    client = _client(monkeypatch)
    client.log_detection("s1", entities=[{"type": "EMAIL"}], action=Action.TOKENIZE, layer=1)
    client.log_detection("s2", entities=[{"type": "NAME"}], action=Action.BLOCK, layer=2)
    client.log_detection("s3", entities=[{"type": "TC_KIMLIK"}], action=Action.BLOCK, layer=3)

    blocks = client.get_audit_log(layers=[2, 3])
    assert blocks["total"] == 2
    assert {r["layer"] for r in blocks["rows"]} == {2, 3}


def test_get_audit_log_filters_by_action_and_entity_type(monkeypatch):
    client = _client(monkeypatch)
    client.log_detection("s1", entities=[{"type": "EMAIL"}], action=Action.TOKENIZE, layer=1)
    client.log_detection("s2", entities=[{"type": "NAME"}, {"type": "EMAIL"}], action=Action.BLOCK, layer=3)

    by_action = client.get_audit_log(action=Action.BLOCK)
    assert by_action["total"] == 1 and by_action["rows"][0]["request_id"] == "s2"

    by_type = client.get_audit_log(entity_type="NAME")
    assert by_type["total"] == 1 and by_type["rows"][0]["request_id"] == "s2"


def test_get_audit_log_entities_are_pii_safe(monkeypatch):
    """Raw values must never surface via the audit read (audit_raw defaults off)."""
    client = _client(monkeypatch)
    client.log_detection(
        "s1",
        entities=[{"type": "NAME", "text": "Ali Yılmaz", "start": 0, "end": 10, "score": 0.97}],
        action=Action.TOKENIZE,
        layer=1,
    )
    row = client.get_audit_log()["rows"][0]
    entity = row["entities"][0]
    assert entity["type"] == "NAME"
    assert entity["start"] == 0 and entity["end"] == 10
    assert "text" not in entity  # raw PII value is NOT stored/returned
    assert row["score"] == 0.97
