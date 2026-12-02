# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Editable word lists: defaults in the code, admin changes on top.

The admin endpoints add, turn off, turn on, remove and reset words; a change applies
from the next request (Layer 1 name labels, role words, Layer 2 label words), is
audited, and a default word is never removed. In-memory stores, no network.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import orchestrator.app as app_module
from orchestrator import field_labels, layer1_filters, layer1_patterns, word_lists
from orchestrator.layer1_rules import Layer1RuleEngine
from rulesdb.client import RulesDBClient


@pytest.fixture
def admin(monkeypatch):
    for var in ("RULESDB_URL", "VECTORDB_URL", "SESSIONSDB_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    rules = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", rules)
    monkeypatch.setattr(app_module, "layer1_rules", Layer1RuleEngine(rules.load_layer1_rules))
    word_lists.set_overrides([])
    yield TestClient(app_module.app), rules
    word_lists.set_overrides([])


def _list(client, name):
    lists = client.get("/admin/word-lists").json()["lists"]
    return next(entry for entry in lists if entry["name"] == name)


def _words(view, source=None):
    return {e["word"]: e["enabled"] for e in view["entries"]
            if source is None or e["source"] == source}


def test_every_list_starts_with_its_code_defaults():
    lists = word_lists.catalog()
    assert list(lists) == ["layer1_name_labels", "layer1_username_labels",
                           "layer1_role_words", "layer1_common_words",
                           "layer1_name_placeholders", "layer1_heading_words",
                           "layer2_label_words", "layer2_field_words"]
    assert lists["layer1_name_labels"].defaults is layer1_patterns.NAME_LABELS
    assert lists["layer1_role_words"].defaults is layer1_filters.ROLE_WORDS
    assert lists["layer1_username_labels"].defaults is layer1_patterns.USERNAME_LABELS
    assert lists["layer2_label_words"].defaults is field_labels.LABEL_WORDS
    assert "öğrenci" in layer1_patterns.NAME_LABELS and "ogrenci" in field_labels.LABEL_WORDS


def test_the_admin_view_lists_defaults_and_changes(admin):
    client, _rules = admin
    view = _list(client, "layer2_label_words")
    assert view["layer"] == "Layer 2" and view["changed"] == 0
    assert all(e["source"] == "default" and e["enabled"] for e in view["entries"])
    assert "ogrenci" in _words(view)


def test_an_added_name_label_applies_from_the_next_request(admin):
    client, _rules = admin
    text = "Kursiyer: Selin Arslan\nKurs: Python"
    assert [e for e in layer1_patterns.detect(text) if e["type"] == "NAME"] == []
    resp = client.post("/admin/word-lists/layer1_name_labels/words", json={"word": "Kursiyer"})
    assert resp.status_code == 201, resp.text
    assert _words(resp.json(), "admin") == {"kursiyer": True}
    names = [e["text"] for e in layer1_patterns.detect(text) if e["type"] == "NAME"]
    assert names == ["Selin Arslan"]


def test_a_default_word_can_be_turned_off_and_on_but_not_removed(admin):
    client, rules = admin
    assert field_labels.is_label_word("Öğrenci")
    resp = client.patch("/admin/word-lists/layer2_label_words/words",
                        json={"word": "Öğrenci", "enabled": False})
    assert resp.status_code == 200, resp.text
    assert _words(resp.json())["ogrenci"] is False
    assert not field_labels.is_label_word("Öğrenci")
    assert client.post("/admin/word-lists/layer2_label_words/words/remove",
                       json={"word": "ogrenci"}).status_code == 409
    resp = client.patch("/admin/word-lists/layer2_label_words/words",
                        json={"word": "ogrenci", "enabled": True})
    assert _words(resp.json())["ogrenci"] is True and resp.json()["changed"] == 0
    assert field_labels.is_label_word("Öğrenci")
    audit = [r for r in rules.get_audit_log(action="RULE_CHANGED")["rows"]
             if "word list" in str(r.get("reason"))]
    assert len(audit) >= 2


def test_an_added_role_word_is_trimmed_from_document_names_and_reset_undoes_it(admin):
    client, _rules = admin
    text = "Kursiyer Selin Arslan"
    span = [{"type": "NAME", "start": 0, "end": len(text), "raw_type": "PERSON",
             "score": 0.9, "text": text}]
    assert layer1_filters.document_names(text, span)[0]["text"] == text
    client.post("/admin/word-lists/layer1_role_words/words", json={"word": "kursiyer"})
    assert layer1_filters.document_names(text, span)[0]["text"] == "Selin Arslan"
    assert client.post("/admin/word-lists/layer1_role_words/reset").status_code == 200
    assert layer1_filters.document_names(text, span)[0]["text"] == text


def test_an_added_word_can_be_removed(admin):
    client, _rules = admin
    client.post("/admin/word-lists/layer2_field_words/words", json={"word": "Biopsy"})
    assert field_labels.in_colon_label("Biopsy Site: left", 0, 6)
    resp = client.post("/admin/word-lists/layer2_field_words/words/remove",
                       json={"word": "biopsy"})
    assert resp.status_code == 200 and "biopsy" not in _words(resp.json())
    assert not field_labels.in_colon_label("Biopsy Site: left", 0, 6)


@pytest.mark.parametrize("name, word", [
    ("layer2_label_words", "two words"),
    ("layer2_label_words", "a"),
    ("layer2_label_words", "1234"),
    ("layer2_label_words", "<script>"),
    ("layer1_name_labels", "one two three four five"),
    ("layer1_name_labels", "x" * 41),
])
def test_an_invalid_entry_is_refused(admin, name, word):
    client, _rules = admin
    assert client.post(f"/admin/word-lists/{name}/words", json={"word": word}).status_code == 422


def test_an_unknown_list_or_word_is_not_found(admin):
    client, _rules = admin
    assert client.post("/admin/word-lists/nope/words", json={"word": "abc"}).status_code == 404
    assert client.patch("/admin/word-lists/layer1_role_words/words",
                        json={"word": "kursiyer", "enabled": False}).status_code == 404


def test_the_word_list_changes_change_the_detection_cache_key(admin):
    from orchestrator.result_cache import ruleset_fingerprint
    client, _rules = admin
    before = ruleset_fingerprint(app_module.layer1_rules.rules())
    client.post("/admin/word-lists/layer1_role_words/words", json={"word": "kursiyer"})
    assert ruleset_fingerprint(app_module.layer1_rules.rules()) != before


def test_the_overlay_keeps_defaults_when_nothing_is_stored():
    word_lists.set_overrides([])
    assert word_lists.effective("layer1_role_words", layer1_filters.ROLE_WORDS) \
        is layer1_filters.ROLE_WORDS
