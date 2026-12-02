# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""One "Name" policy entry for every person name.

GLiNER labels a person either as one "person" span or as separate first / middle /
last name spans, chosen per message; the VLM and Layer 3 can name a part too. All of
those labels normalize to NAME (``entity_policy.TYPE_ALIASES``), so the console's
single Name row governs every name span on every medium:

* Layer 1 still merges adjacent name spans into one NAME span
  (``layer1_rules.merge_name_parts``): one token per full name.
* A lone first or last name is typed, resolved and tokenized as NAME.
* The Rules DB migration folds old FIRST/MIDDLE/LAST_NAME rows into NAME.
"""
from __future__ import annotations

import re
import secrets
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from fastapi.testclient import TestClient

import orchestrator.app as app_module
from orchestrator import entity_policy as ep
from orchestrator import review_queue
from orchestrator.layer1_rules import Layer1RuleEngine, merge_name_parts
from orchestrator.masker import NAME_MASK
from orchestrator.token_vault import MemoryTokenVault
from orchestrator.tokenizer import PIITokenizer
from rulesdb import models
from rulesdb.client import RulesDBClient, _MemoryRulesBackend, _PostgresRulesBackend
from rulesdb.models import Action
from sessionsdb import SessionStore
from sessionsdb.client import _MemorySessionsBackend


_TOKEN = re.compile(r"<PII:([A-Z0-9_]+):[0-9a-f]+>")
VALID_TCKN = "10000000146"


class _SpanDetector:
    """Fake GLiNER: returns fixed spans (type, start, end, score) for any text."""

    def __init__(self, spans):
        self._spans = spans

    def detect(self, text):
        return [
            {"type": t, "text": text[s:e], "start": s, "end": e, "score": sc}
            for t, s, e, sc in self._spans
        ]


class _EchoBedrock:
    def __init__(self):
        self.prompts = []

    def invoke(self, prompt, system_prompt=None, **_):
        self.prompts.append(prompt)
        return prompt


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module.settings, "chat_system_prompt", None)
    rules = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", rules)
    monkeypatch.setattr(app_module, "layer1_rules", Layer1RuleEngine(rules.load_layer1_rules))
    bedrock = _EchoBedrock()
    monkeypatch.setattr(app_module, "bedrock", bedrock)
    monkeypatch.setattr(app_module, "tokenizer", PIITokenizer(secret_key=secrets.token_hex(16)))
    client = TestClient(app_module.app)

    def set_media(etype, text=None, image=None, enabled=True):
        body = {"enabled": enabled}
        if text is not None:
            body["text_action"] = text
        if image is not None:
            body["image_action"] = image
        resp = client.put(f"/admin/policies/{etype}", json=body)
        assert resp.status_code == 200, resp.text
        return resp.json()

    def chat(message, spans):
        monkeypatch.setattr(app_module, "detector", _SpanDetector(spans))
        return client.post("/chat", json={"message": message, "session_id": "sess-name"})

    return SimpleNamespace(client=client, rules=rules, bedrock=bedrock, monkeypatch=monkeypatch,
                           set_media=set_media, chat=chat)


def _ents(text, *specs):
    """Entity dicts for (type, value) specs, located in ``text`` in order."""
    out, pos = [], 0
    for etype, value in specs:
        start = text.index(value, pos)
        out.append({"type": etype, "text": value, "start": start, "end": start + len(value)})
        pos = start + len(value)
    return out


# --------------------------------------------------------------------------- #
# /chat: a lone first name, a lone last name and a merged full name, x 3 actions
# --------------------------------------------------------------------------- #
NAME_CASES = {
    "lone first name": ("Ahmet geldi.", [("FIRST_NAME", 0, 5, 0.6)], ["Ahmet"]),
    "lone last name": ("Sayın Yılmaz geldi.", [("LAST_NAME", 6, 12, 0.7)], ["Yılmaz"]),
    "merged full name": ("Mehmet Demir geldi.",
                         [("FIRST_NAME", 0, 6, 0.5), ("LAST_NAME", 7, 12, 0.7)],
                         ["Mehmet", "Demir"]),
}


@pytest.mark.parametrize("case", sorted(NAME_CASES))
def test_name_block_blocks_every_name_shape(env, case):
    message, spans, _values = NAME_CASES[case]
    env.set_media("NAME", text="BLOCK")
    body = env.chat(message, spans).json()
    assert body["was_blocked"] is True
    assert body["blocked_types"] == ["NAME"]
    assert env.bedrock.prompts == []                     # nothing egressed


@pytest.mark.parametrize("case", sorted(NAME_CASES))
def test_name_mask_masks_every_name_shape_to_five_asterisks(env, case):
    message, spans, values = NAME_CASES[case]
    env.set_media("NAME", text="MASK")
    body = env.chat(message, spans).json()
    assert body["was_blocked"] is False
    prompt = env.bedrock.prompts[-1]
    assert prompt.count(NAME_MASK) == 1                  # one span, one fixed mask
    assert not any(v in prompt for v in values) and not _TOKEN.search(prompt)
    assert [d["action"] for d in body["pii_detected"]] == ["mask"]


@pytest.mark.parametrize("case", sorted(NAME_CASES))
def test_name_tokenize_gives_a_name_token_for_every_name_shape(env, case):
    message, spans, values = NAME_CASES[case]
    env.set_media("NAME", text="TOKENIZE")
    body = env.chat(message, spans).json()
    prompt = env.bedrock.prompts[-1]
    assert _TOKEN.findall(prompt) == ["NAME"]
    assert not any(v in prompt for v in values)
    assert body["response"] == message                   # re-hydrated
    assert [d["type"] for d in body["pii_detected"]] == ["NAME"]


def test_username_is_not_a_name(env):
    env.set_media("NAME", text="BLOCK")
    assert app_module._resolve_action("USERNAME") == Action.TOKENIZE
    body = env.chat("login ahmet_42 ok", [("USERNAME", 6, 14, 0.8)]).json()
    assert body["was_blocked"] is False
    assert _TOKEN.search(env.bedrock.prompts[-1]).group(1) == "USERNAME"


def test_a_disabled_name_row_leaves_names_unenforced(env):
    env.set_media("NAME", text="BLOCK", enabled=False)
    assert app_module._resolve_action("FIRST_NAME") == Action.ALLOW
    assert app_module._resolve_image_action("LAST_NAME") == Action.ALLOW


# --------------------------------------------------------------------------- #
# Merging and typing
# --------------------------------------------------------------------------- #
def test_first_plus_last_merges_into_one_name_span():
    text = "Mehmet Demir aradı"
    out = merge_name_parts(text, [
        {"type": "FIRST_NAME", "start": 0, "end": 6, "score": 0.52},
        {"type": "LAST_NAME", "start": 7, "end": 12, "score": 0.70},
    ])
    assert len(out) == 1
    span = out[0]
    assert (span["type"], span["text"], span["start"], span["end"]) == ("NAME", "Mehmet Demir", 0, 12)
    assert span["score"] == pytest.approx(0.70)
    assert "name_parts" not in span                      # the inheritance input is gone


@pytest.mark.parametrize("types", [
    ("FIRST_NAME", "FIRST_NAME", "LAST_NAME"),
    ("FIRST_NAME", "MIDDLE_NAME", "LAST_NAME"),
    ("NAME", "LAST_NAME", "LAST_NAME"),
])
def test_three_part_turkish_name_is_one_span(types):
    text = "Ayşe Nur Yılmaz geldi"
    out = merge_name_parts(text, _ents(text, *zip(types, ("Ayşe", "Nur", "Yılmaz"))))
    assert [(e["type"], e["text"]) for e in out] == [("NAME", "Ayşe Nur Yılmaz")]


def test_hyphenated_given_name_merges():
    text = "Ayşe-Nur Yılmaz"
    out = merge_name_parts(text, _ents(text, ("FIRST_NAME", "Ayşe"), ("FIRST_NAME", "Nur"),
                                       ("LAST_NAME", "Yılmaz")))
    assert [(e["type"], e["text"]) for e in out] == [("NAME", "Ayşe-Nur Yılmaz")]


@pytest.mark.parametrize("text", ["Ali, Veli", "Ali\nVeli", "Ali ve Veli", "Ali'nin Veli"])
def test_names_with_anything_but_spaces_between_stay_two_name_spans(text):
    second = text.rindex("Veli")
    out = merge_name_parts(text, [
        {"type": "FIRST_NAME", "start": 0, "end": 3},
        {"type": "FIRST_NAME", "start": second, "end": second + 4},
    ])
    assert [e["type"] for e in out] == ["NAME", "NAME"]


def test_tc_kimlik_span_is_untouched_and_breaks_a_name_run():
    text = f"Mehmet {VALID_TCKN} Demir"
    ents = _ents(text, ("FIRST_NAME", "Mehmet"), ("TC_KIMLIK", VALID_TCKN), ("LAST_NAME", "Demir"))
    out = merge_name_parts(text, ents)
    assert [(e["type"], e["text"]) for e in out] == [
        ("NAME", "Mehmet"), ("TC_KIMLIK", VALID_TCKN), ("NAME", "Demir")]
    text = f"Mehmet Demir {VALID_TCKN}"
    out = merge_name_parts(text, _ents(text, ("FIRST_NAME", "Mehmet"), ("LAST_NAME", "Demir"),
                                       ("TC_KIMLIK", VALID_TCKN)))
    assert [(e["type"], e["text"]) for e in out] == [("NAME", "Mehmet Demir"),
                                                    ("TC_KIMLIK", VALID_TCKN)]
    assert out[1]["start"] == 13


def test_layer1_text_detect_types_gliner_name_labels_as_name(env, monkeypatch):
    text = f"Mehmet Demir TCKN {VALID_TCKN}, Ayşe"
    ayse = text.index("Ayşe")
    monkeypatch.setattr(app_module, "detector", _SpanDetector(
        [("first name", 0, 6, 0.5), ("last name", 7, 12, 0.7), ("first name", ayse, ayse + 4, 0.6)]))
    found = app_module._layer1_text_detect(text)
    assert [(e["type"], e["text"]) for e in found] == [
        ("NAME", "Mehmet Demir"), ("TC_KIMLIK", VALID_TCKN), ("NAME", "Ayşe")]


def test_allowlisted_full_name_passes_but_allowlisted_part_does_not_expose_the_rest():
    text = "Mehmet Demir"
    spans = [{"type": "FIRST_NAME", "start": 0, "end": 6, "score": 0.5},
             {"type": "LAST_NAME", "start": 7, "end": 12, "score": 0.7}]
    full = Layer1RuleEngine(lambda: {"patterns": [], "allowlist": [{"text": "mehmet demir"}]})
    assert full.apply(text, spans) == []
    part = Layer1RuleEngine(lambda: {"patterns": [], "allowlist": [{"text": "Mehmet"}]})
    kept = part.apply(text, spans)
    assert [(e["type"], text[e["start"]:e["end"]]) for e in kept] == [("NAME", "Demir")]
    # A typed allowlist entry saved under a retired part still matches (it is NAME now).
    typed = Layer1RuleEngine(lambda: {"patterns": [], "allowlist": [
        {"text": "Demir", "type": "LAST_NAME"}]})
    assert [text[e["start"]:e["end"]] for e in typed.apply(text, spans[1:])] == []


def test_name_part_labels_normalize_to_name_and_username_does_not():
    for label in ("FIRST_NAME", "middle name", "Last-Name", "GIVEN_NAME", "FORENAME",
                  "SURNAME", "FAMILY_NAME", "PERSON", "FULL_NAME"):
        assert ep.normalize_type(label) == "NAME", label
        assert ep.is_name_type(label), label
    assert ep.normalize_type("USERNAME") == "USERNAME"
    assert not ep.is_name_type("USERNAME")
    assert ep.is_retired_name_key("first name") and ep.is_retired_name_key("SURNAME")
    assert not ep.is_retired_name_key("NAME") and not ep.is_retired_name_key("PERSON")


def test_taxonomy_has_43_types_and_no_name_parts():
    assert len(ep.TAXONOMY) == 43
    assert not set(ep.RETIRED_NAME_PARTS) & set(ep.CANONICAL_TYPES)
    assert ep.LABELS["NAME"] == "Name (Person)"
    for removed in ("NAME_PARTS", "NAME_GROUP", "is_name_part", "stricter_action",
                    "stricter_image_action"):
        assert not hasattr(ep, removed), removed


def test_rulesdb_retired_name_list_matches_the_taxonomy():
    # rulesdb does not import the orchestrator; its copy must not drift.
    assert models.RETIRED_NAME_TYPES == ep.RETIRED_NAME_KEYS
    assert models.RETIRED_NAME_PARTS == ep.RETIRED_NAME_PARTS
    assert models.NAME_TYPE == ep.NAME_TYPE
    assert all(ep.normalize_type(t) == "NAME" for t in models.RETIRED_NAME_TYPES)


# --------------------------------------------------------------------------- #
# Document text and page image
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("action, expect", [("BLOCK", "masked"), ("MASK", "masked"),
                                            ("TOKENIZE", "token")])
def test_document_text_lone_and_merged_names_follow_name(env, action, expect):
    env.set_media("NAME", text=action)
    text = "Hasta: Ahmet, eşi Mehmet Demir"
    ents = merge_name_parts(text, _ents(text, ("FIRST_NAME", "Ahmet"),
                                        ("FIRST_NAME", "Mehmet"), ("LAST_NAME", "Demir")))
    out, mappings, _ = app_module._apply_text_policies(text, ents)
    assert not any(v in out for v in ("Ahmet", "Mehmet", "Demir"))
    if expect == "token":
        assert _TOKEN.findall(out) == ["NAME", "NAME"]
        assert sorted(m[2] for m in mappings) == ["Ahmet", "Mehmet Demir"]
        assert {m[1] for m in mappings} == {"NAME"}
    else:
        assert out.count(NAME_MASK) == 2 and mappings == []


def test_vlm_first_name_value_in_document_text_is_a_name_token(env):
    # A VLM text finding has a value and no offsets; it is swept into the text.
    env.set_media("NAME", text="TOKENIZE")
    text = "Ad: Zeynep"
    out, mappings, _ = app_module._apply_text_policies(
        text, [{"type": "FIRST_NAME", "text": "Zeynep", "source": "vision"}])
    assert _TOKEN.findall(out) == ["NAME"]
    assert mappings[0][1:] == ("NAME", "Zeynep")


@pytest.mark.parametrize("image, treatment", [("BOX", "box"), ("BLUR", "blur"),
                                              ("IGNORE", "skip")])
def test_image_path_vlm_first_name_span_uses_the_name_image_action(env, image, treatment):
    env.set_media("NAME", text="TOKENIZE", image=image)
    resolve = app_module._build_image_policy_resolver()
    # The VLM emits UPPER_SNAKE labels; GLiNER natural-language ones.
    for label in ("FIRST_NAME", "LAST_NAME", "SURNAME", "first name", "NAME"):
        assert resolve(label) == treatment, label


# --------------------------------------------------------------------------- #
# Admin API
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("path", ["FIRST_NAME", "MIDDLE_NAME", "LAST_NAME", "SURNAME",
                                  "given_name", "first name"])
def test_put_on_a_name_part_is_404_and_points_at_name(env, path):
    resp = env.client.put(f"/admin/policies/{path}",
                          json={"text_action": "BLOCK", "enabled": True})
    assert resp.status_code == 404
    assert "configured under NAME" in resp.json()["detail"]
    # Nothing was written under either key.
    assert env.rules.list_rules() == []


def test_put_on_a_name_alias_still_saves_name(env):
    resp = env.client.put("/admin/policies/PERSON", json={"text_action": "MASK", "enabled": True})
    assert resp.status_code == 200, resp.text
    assert resp.json()["entity_type"] == "NAME"
    assert app_module._resolve_action("FIRST_NAME") == Action.MASK


def test_put_name_returns_no_inheritance_fields(env):
    body = env.set_media("NAME", text="MASK", image="BLUR")
    assert (body["text_action"], body["image_action"]) == ("MASK", "BLUR")
    assert not {"governed_by", "effective_action", "effective_text_action",
                "effective_image_action"} & set(body)


def test_get_lists_43_types_and_no_name_parts(env):
    # A stale part row (as if the migration had not run) must not resurface as a row.
    env.rules.add_rule("LAST_NAME", action="BLOCK")
    rows = env.client.get("/admin/policies").json()
    types = [r["entity_type"] for r in rows]
    assert len(types) == 43 == len(set(types))
    assert not set(ep.RETIRED_NAME_PARTS) & set(types)
    assert "NAME" in types and "USERNAME" in types
    # ...and it does not leak into the NAME row either: NAME shows what enforcement uses.
    name = next(r for r in rows if r["entity_type"] == "NAME")
    assert name["text_action"] == app_module._resolve_action("NAME") == Action.TOKENIZE


def test_put_still_500s_when_the_write_does_not_take(env, monkeypatch):
    monkeypatch.setattr(env.rules, "get_action", lambda *a, **k: Action.IGNORE)
    resp = env.client.put("/admin/policies/NAME", json={"text_action": "BLOCK", "enabled": True})
    assert resp.status_code == 500


# --------------------------------------------------------------------------- #
# Old tokens in stored sessions
# --------------------------------------------------------------------------- #
def test_an_old_last_name_token_in_a_stored_session_still_rehydrates(env, monkeypatch):
    store = SessionStore(backend=_MemorySessionsBackend())
    vault = MemoryTokenVault()
    monkeypatch.setattr(app_module, "session_store", store)
    monkeypatch.setattr(app_module, "token_vault", vault)
    sid = env.client.post("/sessions").json()["id"]
    old = "<PII:LAST_NAME:0123456789abcdef>"
    vault.put_mappings(sid, [(old, "LAST_NAME", "Demir")])
    store.add_message(sid, "user", f"Sayın {old} geldi.")
    messages = env.client.get(f"/sessions/{sid}/messages").json()["messages"]
    assert [m["content"] for m in messages] == ["Sayın Demir geldi."]


# --------------------------------------------------------------------------- #
# Layer 2 / Layer 3 review queue
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("label", ["FIRST_NAME", "LAST_NAME", "SURNAME", "first name",
                                   "NAME", "PERSON"])
def test_any_name_label_from_any_source_maps_to_name(label):
    assert review_queue.safe_type(label) == "NAME"
    trace = {"outputAssessments": {"g": [{"sensitiveInformationPolicy": {
        "piiEntities": [{"type": label, "match": "Ayşe", "action": "BLOCKED"}]}}]}}
    assert review_queue.guardrail_findings(trace) == [("NAME", "Ayşe")]
    reply = 'PII_DETECTED {"entities": [{"type": "%s", "text": "Ayşe"}]}' % label
    assert review_queue.sentinel_findings(reply) == [("NAME", "Ayşe")]


def test_review_findings_merge_adjacent_names():
    context = "Hasta Mehmet Demir, oda 4, Ali\nVeli"
    findings = [("NAME", "Mehmet"), ("NAME", "Demir"), ("PHONE", None),
                ("NAME", "Ali"), ("NAME", "Veli")]
    out = review_queue.merge_name_findings(findings, context)
    assert out == [("NAME", "Mehmet Demir"), ("PHONE", None), ("NAME", "Ali"), ("NAME", "Veli")]


def test_layer3_name_parts_become_one_review_item(env):
    context = "Mehmet Demir yarın gelecek."
    findings = review_queue.sentinel_findings(
        'PII_DETECTED {"entities": [{"type": "FIRST_NAME", "text": "Mehmet"}, '
        '{"type": "LAST_NAME", "text": "Demir"}]}')
    ids, counts = app_module._record_later_layer_block("L3", "INPUT", findings, context,
                                                       "sess-name", "user-1")
    assert len(ids) == 1 and counts == {"NAME": 1}
    item = env.rules.get_review_item(ids[0])
    assert (item["entity_type"], item["matched_text"]) == ("NAME", "Mehmet Demir")
    assert "Mehmet" not in item["context_excerpt"]


def test_approving_an_old_first_name_item_creates_a_name_pattern(env):
    item_id = env.rules.add_review_item(layer="L3", source="INPUT", entity_type="FIRST_NAME",
                                        matched_text="Zeynep", context_excerpt="[FIRST_NAME]",
                                        session_id="sess-name", user_sub="user-1")
    resp = env.client.post(f"/admin/review-queue/{item_id}/approve", json={"kind": "literal"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["entity_type"] == "NAME"
    env.set_media("NAME", text="BLOCK")
    # GLiNER finds nothing; the approved literal catches it as NAME -> BLOCK.
    assert env.chat("Zeynep aradı.", []).json()["was_blocked"] is True
    assert env.bedrock.prompts == []


# --------------------------------------------------------------------------- #
# Migration: in-memory backend
# --------------------------------------------------------------------------- #
def _memory(rules=(), *, patterns=(), allow=(), reviews=(), feedback=()):
    backend = _MemoryRulesBackend()
    for etype, action, image, enabled in rules:
        backend.add_rule(etype, None, action, None, enabled, image_action=image)
    for etype, pattern in patterns:
        backend.add_custom_pattern(etype, pattern, "TOKENIZE", None, None, True)
    for text, etype in allow:
        backend.add_whitelist_entry(text, etype, None, None)
    for etype in reviews:
        backend.add_review_item(models.ReviewItem(
            layer="L3", source="INPUT", entity_type=etype, matched_text="x"))
    for etype, pattern in feedback:
        backend.add_feedback_rule(etype, pattern, "BLOCK", 2)
    return backend


def _version(backend):
    return (backend.get_cache_settings() or {"version": 0})["version"]


def test_memory_migration_deletes_part_rows_and_keeps_name():
    backend = _memory([("NAME", "MASK", "BLUR", True), ("FIRST_NAME", "BLOCK", "BOX", True),
                       ("LAST_NAME", "IGNORE", "IGNORE", True), ("EMAIL", "TOKENIZE", "BOX", True)])
    result = backend.migrate_name_entry()
    assert result == {"deleted": 2, "created": 0, "retyped": 0}
    rows = {r["entity_type"]: r for r in backend.list_rules()}
    assert set(rows) == {"NAME", "EMAIL"}
    assert (rows["NAME"]["action"], rows["NAME"]["image_action"]) == ("MASK", "BLUR")
    assert _version(backend) == 1


@pytest.mark.parametrize("parts, text, image", [
    ([("FIRST_NAME", "TOKENIZE", "BLUR", True), ("LAST_NAME", "MASK", "IGNORE", True)],
     "MASK", "BLUR"),
    ([("FIRST_NAME", "IGNORE", "IGNORE", True), ("MIDDLE_NAME", "BLOCK", "BOX", True)],
     "BLOCK", "BOX"),
    # A disabled part enforced nothing, so it does not set NAME's action.
    ([("FIRST_NAME", "BLOCK", "BOX", False), ("LAST_NAME", "TOKENIZE", "BLUR", True)],
     "TOKENIZE", "BLUR"),
    # A legacy single-action BLUR row maps to MASK + BLUR before ranking.
    ([("LAST_NAME", "BLUR", None, True), ("FIRST_NAME", "TOKENIZE", "IGNORE", True)],
     "MASK", "BLUR"),
])
def test_memory_migration_creates_name_from_the_strictest_part(parts, text, image):
    backend = _memory(parts)
    result = backend.migrate_name_entry()
    assert result["created"] == 1 and result["deleted"] == len(parts)
    [row] = backend.list_rules()
    assert (row["entity_type"], row["action"], row["image_action"], row["department"]) == \
        ("NAME", text, image, None)
    assert row["enabled"] is True


def test_memory_migration_all_parts_disabled_creates_a_disabled_name():
    backend = _memory([("FIRST_NAME", "BLOCK", "BOX", False)])
    backend.migrate_name_entry()
    [row] = backend.list_rules()
    assert (row["entity_type"], row["action"], row["enabled"]) == ("NAME", "BLOCK", False)


def test_memory_migration_retypes_patterns_allowlist_reviews_and_feedback():
    backend = _memory(
        patterns=[("FIRST_NAME", "Zeynep"), ("EMAIL", "a@b.c")],
        allow=[("Ayşe", "LAST_NAME"), ("Ankara", "CITY"), ("Ali", None)],
        reviews=["SURNAME", "PHONE"],
        feedback=[("FIRST_NAME", "Ali"), ("NAME", "Veli"), ("LAST_NAME", "Veli")],
    )
    result = backend.migrate_name_entry()
    assert result == {"deleted": 0, "created": 0, "retyped": 5}
    assert [c["entity_type"] for c in backend.list_custom_patterns_admin()] == ["NAME", "EMAIL"]
    assert [w["type"] for w in backend.list_allowlist()] == ["NAME", "CITY", None]
    assert sorted(r["entity_type"] for r in backend.list_review_items(None, 10)) == ["NAME", "PHONE"]
    feedback = sorted((r["entity_type"], r["pattern"])
                      for r in backend.get_custom_patterns(None, True) if r["source"] == "feedback")
    assert feedback == [("NAME", "Ali"), ("NAME", "Veli")]          # duplicate dropped
    assert _version(backend) == 1


def test_memory_migration_second_run_is_a_no_op_and_bumps_once():
    backend = _memory([("FIRST_NAME", "BLOCK", "BOX", True)], patterns=[("LAST_NAME", "x")])
    first = backend.migrate_name_entry()
    assert first["deleted"] == 1 and first["created"] == 1 and first["retyped"] == 1
    assert _version(backend) == 1
    snapshot = (backend.list_rules(), backend.list_custom_patterns_admin())
    assert backend.migrate_name_entry() == {"deleted": 0, "created": 0, "retyped": 0}
    assert (backend.list_rules(), backend.list_custom_patterns_admin()) == snapshot
    assert _version(backend) == 1


def test_memory_migration_nothing_to_do_does_not_bump():
    backend = _memory([("NAME", "MASK", "BOX", True)])
    assert backend.migrate_name_entry() == {"deleted": 0, "created": 0, "retyped": 0}
    assert backend.get_cache_settings() is None


def test_bootstrap_runs_the_migration_and_logs_one_line(caplog):
    backend = _memory([("FIRST_NAME", "BLOCK", "BOX", True), ("LAST_NAME", "MASK", "BOX", True)])
    caplog.set_level("INFO", logger="pii_firewall.rulesdb")
    with caplog.at_level("INFO"):
        backend.ensure_basic_schema()
        backend.ensure_basic_schema()
    lines = [r.getMessage() for r in caplog.records if "name-entry migration" in r.getMessage()]
    assert len(lines) == 1
    assert "deleted 2 first/middle/last name rule row(s)" in lines[0]
    assert "created NAME from the strictest part: yes" in lines[0]
    # PATIENT_ID: the added-types migration gives a store with global rows its row.
    assert [r["entity_type"] for r in backend.list_rules()] == ["NAME", "PATIENT_ID"]


def test_client_facade_runs_and_fails_soft():
    client = RulesDBClient()
    client.add_rule("FIRST_NAME", action="BLOCK")
    assert client.migrate_name_entry()["deleted"] == 1
    assert client.get_action("NAME") == "BLOCK"

    class _Broken:
        def migrate_name_entry(self):
            raise RuntimeError("db down")

    client._backend = _Broken()
    assert client.migrate_name_entry() == {"deleted": 0, "created": 0, "retyped": 0}


# --------------------------------------------------------------------------- #
# Migration: PostgreSQL code path (recording fake connection)
# --------------------------------------------------------------------------- #
class _FakePg:
    """Just enough PostgreSQL for the name migration: rules rows + rowcounts."""

    def __init__(self, rules, retype_counts=None):
        # rules: {entity_type: (action, image_action, enabled, threshold, verify)}
        self.rules = dict(rules)
        self.retype_counts = dict(retype_counts or {})
        self.calls = []
        self.commits = 0

    def cursor(self):
        return _FakePgCursor(self)

    def commit(self):
        self.commits += 1

    def rollback(self):
        pass


class _FakePgCursor:
    def __init__(self, conn):
        self.conn = conn
        self.rowcount = 0
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def execute(self, sql, params=None):
        conn = self.conn
        conn.calls.append((sql, params))
        self.rowcount = 0
        if sql.startswith("SELECT 1 FROM rules WHERE department IS NULL"):
            self._rows = [(1,)] if conn.rules else []
        elif sql.startswith("SELECT entity_type, action, image_action, enabled, threshold"):
            name, retired = params
            self._rows = [(t, *v) for t, v in conn.rules.items() if t == name or t in retired]
        elif sql.startswith("INSERT INTO rules"):
            etype, threshold, action, enabled, verify, image = params
            if etype not in conn.rules:
                conn.rules[etype] = (action, image, enabled, threshold, verify)
                self.rowcount = 1
        elif sql.startswith("DELETE FROM rules"):
            (retired,) = params
            gone = [t for t in conn.rules if t in retired]
            for t in gone:
                del conn.rules[t]
            self.rowcount = len(gone)
        elif sql.startswith(("UPDATE custom_patterns", "UPDATE whitelist",
                             "UPDATE layer_review_items", "DELETE FROM feedback_rules",
                             "UPDATE feedback_rules")):
            table = sql.split()[2] if sql.startswith("DELETE") else sql.split()[1]
            key = ("delete:" if sql.startswith("DELETE") else "") + table
            self.rowcount = conn.retype_counts.pop(key, 0)

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


def _pg(conn):
    backend = _PostgresRulesBackend("postgres:///unused")

    @contextmanager
    def _connection():
        yield conn

    backend._connection = _connection
    return backend


def _assert_literal_and_bound(calls):
    for sql, params in calls:
        assert type(sql) is str
        for value in params or ():
            for item in (value if isinstance(value, list) else [value]):
                if isinstance(item, str):
                    assert f"'{item}'" not in sql, sql          # bound, never inlined


def test_postgres_migration_creates_name_from_strictest_and_deletes_parts():
    conn = _FakePg({"FIRST_NAME": ("TOKENIZE", "BLUR", True, 0.6, False),
                    "LAST_NAME": ("MASK", "IGNORE", True, 0.4, True),
                    "EMAIL": ("TOKENIZE", "BOX", True, None, False)},
                   retype_counts={"custom_patterns": 2, "whitelist": 1})
    pg = _pg(conn)
    result = pg.migrate_name_entry()
    assert result == {"deleted": 2, "created": 1, "retyped": 3}
    assert conn.rules["NAME"] == ("MASK", "BLUR", True, 0.4, True)
    assert set(conn.rules) == {"NAME", "EMAIL"}
    _assert_literal_and_bound(conn.calls)
    sql = [s for s, _ in conn.calls]
    assert "UPDATE whitelist SET type = %s WHERE type = ANY(%s);" in sql
    assert "UPDATE custom_patterns SET entity_type = %s WHERE entity_type = ANY(%s);" in sql
    assert "UPDATE layer_review_items SET entity_type = %s WHERE entity_type = ANY(%s);" in sql
    assert "UPDATE feedback_rules SET entity_type = %s WHERE entity_type = ANY(%s);" in sql
    assert sum(s.startswith("INSERT INTO cache_settings") for s in sql) == 1     # bumped once
    assert conn.commits == 1


def test_postgres_migration_keeps_an_existing_name_row():
    conn = _FakePg({"NAME": ("BLOCK", "BOX", True, None, False),
                    "MIDDLE_NAME": ("IGNORE", "IGNORE", True, None, False)})
    result = _pg(conn).migrate_name_entry()
    assert result == {"deleted": 1, "created": 0, "retyped": 0}
    assert conn.rules == {"NAME": ("BLOCK", "BOX", True, None, False)}
    assert not any(s.startswith("INSERT INTO rules") for s, _ in conn.calls)


def test_postgres_migration_second_run_is_a_no_op():
    conn = _FakePg({"FIRST_NAME": ("BLOCK", "BOX", True, None, False)})
    pg = _pg(conn)
    assert pg.migrate_name_entry()["deleted"] == 1
    conn.calls.clear()
    assert pg.migrate_name_entry() == {"deleted": 0, "created": 0, "retyped": 0}
    sql = [s for s, _ in conn.calls]
    assert not any(s.startswith(("INSERT", "DELETE FROM rules")) for s in sql)
    assert not any(s.startswith("INSERT INTO cache_settings") for s in sql)


def test_postgres_bootstrap_runs_the_name_migration_and_survives_a_failure(monkeypatch):
    conn = _FakePg({})
    pg = _pg(conn)
    pg.ensure_basic_schema()
    assert any(s.startswith("SELECT entity_type, action, image_action, enabled, threshold")
               for s, _ in conn.calls)

    def boom():
        raise RuntimeError("db hiccup")

    monkeypatch.setattr(pg, "migrate_name_entry", boom)
    pg.ensure_basic_schema()                                  # logs a warning, no raise


# --------------------------------------------------------------------------- #
# Part 2: aliases for labels that would otherwise get the unknown default
# --------------------------------------------------------------------------- #
ALIAS_FIXES = {
    "PATIENT_NAME": "NAME",
    "DOB": "DATE_OF_BIRTH",
    "BIRTH_DATE": "DATE_OF_BIRTH",
    "BIRTHDATE": "DATE_OF_BIRTH",
    "TC_KIMLIK_NUMBER": "TC_KIMLIK",
    "turkish-tc-kimlik": "TC_KIMLIK",
    "turkish-phone": "PHONE",
    "MOBILE_PHONE": "PHONE",
    "MOBILE_PHONE_NUMBER": "PHONE",
    "CELL_PHONE": "PHONE",
    "PHONE_NO": "PHONE",
    "POSTAL_ADDRESS": "ADDRESS",
    "HOME_ADDRESS": "ADDRESS",
    "POSTCODE": "ZIP_CODE",
    "IPV4": "IP_ADDRESS",
    "IPV6": "IP_ADDRESS",
    "MRN": "PATIENT_ID",
}


@pytest.mark.parametrize("label", sorted(ALIAS_FIXES))
def test_alias_fix_normalizes_to_the_existing_entry(label):
    assert ep.normalize_type(label) == ALIAS_FIXES[label]


@pytest.mark.parametrize("label", sorted(ALIAS_FIXES))
def test_alias_fix_uses_that_entrys_policy_not_the_unknown_default(env, label):
    target = ALIAS_FIXES[label]
    # IGNORE differs from both the unknown text default (TOKENIZE) and image default (BOX).
    env.set_media(target, text="IGNORE", image="IGNORE")
    assert app_module._resolve_action(label) == Action.IGNORE
    assert app_module._build_image_policy_resolver()(label) == "skip"
