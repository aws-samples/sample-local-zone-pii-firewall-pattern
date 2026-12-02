# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Unit tests for rulesdb.client (in-memory backend; no PostgreSQL)."""
from __future__ import annotations

from rulesdb.client import RulesDBClient
from rulesdb.models import Action, TABLES, create_all_sql


def _client(monkeypatch, **kw):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    kw.setdefault("default_threshold", 0.5)
    return RulesDBClient(**kw)


# --------------------------------------------------------------------------
# status / schema
# --------------------------------------------------------------------------
def test_defaults_to_memory_backend(monkeypatch):
    assert _client(monkeypatch).enabled is False


def test_create_all_sql_mentions_every_table():
    sql = create_all_sql()
    for table in TABLES:
        assert f"CREATE TABLE IF NOT EXISTS {table} " in sql
    assert set(TABLES) == {"rules", "whitelist", "audit_log", "feedback_rules", "custom_patterns",
                           "layer_review_items", "alert_settings", "detection_cache",
                           "response_cache", "cache_settings", "vision_settings",
                           "unmapped_labels", "type_aliases", "word_list_entries"}


# --------------------------------------------------------------------------
# thresholds
# --------------------------------------------------------------------------
def test_get_threshold_defaults_when_no_rule(monkeypatch):
    client = _client(monkeypatch, default_threshold=0.5)
    assert client.get_threshold("EMAIL") == 0.5


def test_get_threshold_prefers_department_over_global(monkeypatch):
    client = _client(monkeypatch)
    client.add_rule("TC_KIMLIK", threshold=0.5)                       # global
    client.add_rule("TC_KIMLIK", threshold=0.8, department="legal")   # specific
    assert client.get_threshold("TC_KIMLIK", "legal") == 0.8
    assert client.get_threshold("TC_KIMLIK") == 0.5
    assert client.get_threshold("TC_KIMLIK", "hr") == 0.5             # falls to global


def test_add_rule_upserts_threshold(monkeypatch):
    client = _client(monkeypatch)
    client.add_rule("EMAIL", threshold=0.4)
    client.add_rule("EMAIL", threshold=0.9)  # same (type, dept) -> update
    assert client.get_threshold("EMAIL") == 0.9


# --------------------------------------------------------------------------
# whitelist / entity exceptions
# --------------------------------------------------------------------------
def test_check_whitelist_untyped_matches_any_type(monkeypatch):
    client = _client(monkeypatch)
    client.add_whitelist_entry("TR330006100519786457841326", reason="public company IBAN")
    assert client.check_whitelist("TR330006100519786457841326", "IBAN") is True
    assert client.check_whitelist("TR330006100519786457841326", "OTHER") is True


def test_check_whitelist_typed_matches_only_that_type(monkeypatch):
    client = _client(monkeypatch)
    client.add_whitelist_entry("Deniz", entity_type="NAME", reason="also a common word")
    assert client.check_whitelist("Deniz", "NAME") is True
    assert client.check_whitelist("Deniz", "ADDRESS") is False


def test_check_whitelist_is_case_insensitive(monkeypatch):
    client = _client(monkeypatch)
    client.add_whitelist_entry("Acme Corp")
    assert client.check_whitelist("acme corp", "NAME") is True


def test_check_whitelist_unknown_is_false(monkeypatch):
    assert _client(monkeypatch).check_whitelist("nobody", "NAME") is False


def test_is_allowlisted_alias(monkeypatch):
    client = _client(monkeypatch)
    client.add_whitelist_entry("Acme Corp")
    assert client.is_allowlisted("Acme Corp", "NAME") is True


def test_get_entity_exceptions_returns_record_or_none(monkeypatch):
    client = _client(monkeypatch)
    client.add_whitelist_entry("00000000000", entity_type="TC_KIMLIK", reason="test fixture id")
    exc = client.get_entity_exceptions("00000000000")
    assert exc == {
        "text": "00000000000",
        "type": "TC_KIMLIK",
        "reason": "test fixture id",
        "created_by": None,
    }
    assert client.get_entity_exceptions("11111111111") is None


# --------------------------------------------------------------------------
# custom patterns + feedback loop
# --------------------------------------------------------------------------
def test_custom_patterns_scope_by_department_plus_global(monkeypatch):
    client = _client(monkeypatch)
    client.add_custom_pattern("EMP_ID", r"EMP-\d{6}", department="hr")
    client.add_custom_pattern("PROJECT_CODE", r"PRJ-\d{4}")  # global
    hr = {p["entity_type"] for p in client.get_custom_patterns("hr", include_feedback=False)}
    assert hr == {"EMP_ID", "PROJECT_CODE"}
    legal = {p["entity_type"] for p in client.get_custom_patterns("legal", include_feedback=False)}
    assert legal == {"PROJECT_CODE"}  # hr-scoped pattern excluded


def test_feedback_rule_dedup_and_hit_count(monkeypatch):
    client = _client(monkeypatch)
    id1 = client.add_feedback_rule("TC_KIMLIK", r"\b[1-9]\d{10}\b", source_layer=3)
    id2 = client.add_feedback_rule("TC_KIMLIK", r"\b[1-9]\d{10}\b", source_layer=3)
    assert id1 == id2  # same (type, pattern) reinforced, not duplicated
    patterns = client.get_custom_patterns()
    tc = [p for p in patterns if p["entity_type"] == "TC_KIMLIK"]
    assert len(tc) == 1
    assert tc[0]["source"] == "feedback"


def test_feedback_rules_included_in_custom_patterns_by_default(monkeypatch):
    client = _client(monkeypatch)
    client.add_feedback_rule("LICENSE_PLATE", r"\d{2}\s?[A-Z]{1,3}\s?\d{2,4}", action=Action.BLOCK)
    with_fb = client.get_custom_patterns()
    without_fb = client.get_custom_patterns(include_feedback=False)
    assert any(p["entity_type"] == "LICENSE_PLATE" for p in with_fb)
    assert not any(p["entity_type"] == "LICENSE_PLATE" for p in without_fb)


# --------------------------------------------------------------------------
# audit log — PII-safe by default
# --------------------------------------------------------------------------
class _CaptureBackend:
    persistent = False

    def __init__(self):
        self.calls = []

    def log_detection(self, request_id, entities, action, layer, score, reason):
        self.calls.append(
            {
                "request_id": request_id,
                "entities": entities,
                "action": action,
                "layer": layer,
                "score": score,
                "reason": reason,
            }
        )
        return 1


def test_log_detection_strips_raw_pii_by_default():
    backend = _CaptureBackend()
    client = RulesDBClient(backend=backend, audit_raw=False)
    client.log_detection(
        "req-1",
        entities=[{"type": "NAME", "text": "Ali Yılmaz", "start": 0, "end": 10, "score": 0.97}],
        action="TOKENIZE",
        layer=1,
        reason="detected",
    )
    stored = backend.calls[0]["entities"][0]
    assert stored["type"] == "NAME"
    assert stored["start"] == 0 and stored["end"] == 10
    assert stored["score"] == 0.97
    assert "text" not in stored  # raw PII value must NOT be persisted
    assert backend.calls[0]["score"] == 0.97  # per-decision score derived from entities


def test_log_detection_can_keep_raw_when_enabled():
    backend = _CaptureBackend()
    client = RulesDBClient(backend=backend, audit_raw=True)
    client.log_detection("req-2", entities=[{"type": "EMAIL", "text": "a@b.com"}])
    assert backend.calls[0]["entities"][0]["text"] == "a@b.com"


def test_log_detection_derives_max_score():
    backend = _CaptureBackend()
    client = RulesDBClient(backend=backend)
    client.log_detection(
        "req-3",
        entities=[{"type": "A", "score": 0.4}, {"type": "B", "score": 0.88}],
    )
    assert backend.calls[0]["score"] == 0.88
