# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Learned rules and label variants live under their entity row.

* Custom patterns, allowlist entries and semantic rules carry an on/off switch, are
  listed under their row, and every change applies from the next request.
* A label that maps to no row is recorded (label, source, counts; never a value)
  and can be filed under a row as an admin alias, and removed again.
* An unmapped review item can not be approved without choosing a row.
* Masks use the NORMALIZED type, and tokens are minted under the canonical type.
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
from orchestrator.layer1_rules import Layer1RuleEngine
from orchestrator.masker import mask_entity
from orchestrator.result_cache import ResultCache
from orchestrator.semantic_rules import SemanticRuleEngine
from orchestrator.token_vault import MemoryTokenVault
from orchestrator.tokenizer import PIITokenizer
from rulesdb import models
from rulesdb.client import RulesDBClient, _PostgresRulesBackend
from sessionsdb import SessionStore
from sessionsdb.client import _MemorySessionsBackend
from vectordb.client import VectorDBClient


_TOKEN = re.compile(r"<PII:([A-Z0-9_]+):[0-9a-f]+>")


class _SpecDetector:
    """Fake GLiNER: finds each (raw label, value) verbatim, labels left as given."""

    def __init__(self, spec):
        self._spec = spec

    def detect(self, text):
        out = []
        for label, value in self._spec:
            for match in re.finditer(re.escape(value), text):
                out.append({"type": label, "text": value, "start": match.start(),
                            "end": match.end(), "score": 0.9})
        return out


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
    engine = SemanticRuleEngine(VectorDBClient(dim=3, rules_dim=3),
                                embed_fn=lambda t: [1.0, 0.0, 0.0])
    monkeypatch.setattr(app_module, "semantic_engine", engine)
    # The Step 8 cache over the in-memory store, so version bumps are observable.
    monkeypatch.setattr(app_module, "result_cache", ResultCache(
        lambda: app_module.rulesdb, secrets.token_bytes(32), require_persistent=False))
    client = TestClient(app_module.app)

    def chat(message, spec=()):
        monkeypatch.setattr(app_module, "detector", _SpecDetector(spec))
        resp = client.post("/chat", json={"message": message, "session_id": "sess-08b"})
        assert resp.status_code == 200, resp.text
        return resp.json()

    def version():
        return (rules.get_cache_settings() or {"version": 0})["version"]

    yield SimpleNamespace(client=client, rules=rules, bedrock=bedrock, engine=engine,
                          chat=chat, version=version)
    ep.set_admin_aliases({})          # the overlay is process-wide; never leak it


def _patterns(env, etype=None):
    items = env.client.get("/admin/custom-patterns").json()["items"]
    return [p for p in items if etype is None or p["entity_type"] == etype]


def _allow(env, etype=None):
    items = env.client.get("/admin/allowlist").json()["items"]
    return [a for a in items if etype is None or a["type"] == etype]


# --------------------------------------------------------------------------- #
# Custom patterns: approve -> listed under the row -> disable / enable / delete
# --------------------------------------------------------------------------- #
def test_approved_pattern_is_listed_under_its_row_and_switches_on_and_off(env):
    item_id = env.rules.add_review_item(layer="L2", source="OUTPUT", entity_type="NAME",
                                        matched_text="Zeynep", context_excerpt="[NAME]",
                                        session_id="sess-08b", user_sub="user-1")
    resp = env.client.post(f"/admin/review-queue/{item_id}/approve", json={"kind": "literal"})
    assert resp.status_code == 200, resp.text
    [pattern] = _patterns(env, "NAME")
    assert pattern["source"] == f"review item #{item_id}, Layer 2 OUTPUT"
    assert pattern["created_by"] and pattern["created_at"] and pattern["enabled"] is True
    assert "action" not in pattern                                  # not returned
    assert env.rules._backend._custom[0].action is None             # stored as NULL
    pid = pattern["id"]

    # GLiNER finds nothing; the pattern does (NAME default: pseudonymize).
    env.chat("Zeynep aradı.")
    assert _TOKEN.findall(env.bedrock.prompts[-1]) == ["NAME"]

    before = env.version()
    resp = env.client.patch(f"/admin/custom-patterns/{pid}", json={"enabled": False})
    assert resp.status_code == 200 and resp.json() == {"id": pid, "enabled": False}
    assert env.version() == before + 1
    assert _patterns(env, "NAME")[0]["enabled"] is False
    env.chat("Zeynep aradı.")
    assert "Zeynep" in env.bedrock.prompts[-1]                      # no longer applied

    assert env.client.patch(f"/admin/custom-patterns/{pid}",
                            json={"enabled": True}).status_code == 200
    env.chat("Zeynep aradı.")
    assert "Zeynep" not in env.bedrock.prompts[-1]                  # applies again

    assert env.client.delete(f"/admin/custom-patterns/{pid}").status_code == 200
    assert _patterns(env) == []
    assert env.client.patch(f"/admin/custom-patterns/{pid}",
                            json={"enabled": True}).status_code == 404


def test_toggles_are_audit_logged(env):
    pid = env.client.post("/admin/custom-patterns", json={
        "entity_type": "PHONE", "kind": "regex", "value": r"\b9\d{3}\b"}).json()["id"]
    env.client.patch(f"/admin/custom-patterns/{pid}", json={"enabled": False})
    rows = env.rules.get_audit_log(limit=50)["rows"]
    assert any(r["action"] == "RULE_CHANGED" and f"disabled custom pattern {pid}" in r["reason"]
               for r in rows)


def test_add_pattern_from_a_row_is_pretyped_and_vetted(env):
    resp = env.client.post("/admin/custom-patterns", json={
        "entity_type": "PERSON", "kind": "literal", "value": "Ayşe"})
    assert resp.status_code == 201, resp.text
    assert resp.json()["entity_type"] == "NAME"
    [p] = _patterns(env, "NAME")
    assert (p["source"], p["kind"]) == ("manual", "literal")
    # The literal value is masked in the list, like a review-item literal.
    assert "Ayşe" not in p["pattern"]
    # Regex vetting and row checks.
    assert env.client.post("/admin/custom-patterns", json={
        "entity_type": "NAME", "kind": "regex", "value": "(a+)+"}).status_code == 422
    assert env.client.post("/admin/custom-patterns", json={
        "entity_type": "NOT_A_ROW", "kind": "literal", "value": "x"}).status_code == 422
    assert env.client.post("/admin/custom-patterns", json={
        "entity_type": "FIRST_NAME", "kind": "literal", "value": "x"}).status_code == 422
    assert env.client.post("/admin/custom-patterns", json={
        "entity_type": "NAME", "kind": "other", "value": "x"}).status_code == 422


# --------------------------------------------------------------------------- #
# Allowlist entries: same switch
# --------------------------------------------------------------------------- #
def test_allowlist_entry_from_a_row_switches_on_and_off(env):
    spec = [("NAME", "Ankara")]                    # a GLiNER false positive
    resp = env.client.post("/admin/allowlist", json={"entity_type": "NAME", "text": "Ankara"})
    assert resp.status_code == 201, resp.text
    entry_id = resp.json()["id"]
    [entry] = _allow(env, "NAME")
    assert entry["enabled"] is True and entry["created_by"]
    assert "text" not in entry and entry["text_masked"] != "Ankara"

    env.chat("Ankara'da buluşalım.", spec)
    assert "Ankara" in env.bedrock.prompts[-1]                      # allowlisted

    before = env.version()
    assert env.client.patch(f"/admin/allowlist/{entry_id}",
                            json={"enabled": False}).status_code == 200
    assert env.version() == before + 1
    env.chat("Ankara'da buluşalım.", spec)
    assert "Ankara" not in env.bedrock.prompts[-1]                  # detected again

    env.client.patch(f"/admin/allowlist/{entry_id}", json={"enabled": True})
    env.chat("Ankara'da buluşalım.", spec)
    assert "Ankara" in env.bedrock.prompts[-1]

    assert env.client.delete(f"/admin/allowlist/{entry_id}").status_code == 200
    assert _allow(env) == []
    assert env.client.patch(f"/admin/allowlist/{entry_id}",
                            json={"enabled": False}).status_code == 404


def test_a_disabled_allowlist_entry_is_ignored_by_every_reader(env):
    entry_id = env.rules.add_whitelist_entry("Ankara", entity_type="NAME", created_by="t")
    env.rules.set_allowlist_enabled(entry_id, False)
    assert env.rules.check_whitelist("Ankara", "NAME") is False
    assert env.rules.get_entity_exceptions("Ankara") is None
    assert env.rules.load_layer1_rules()["allowlist"] == []


# --------------------------------------------------------------------------- #
# Semantic rules: listed under a row, switch, delete
# --------------------------------------------------------------------------- #
def test_semantic_rule_under_a_row_switches_on_and_off(env):
    resp = env.client.post("/admin/semantic-rules", json={
        "example_text": "the tall man on Bahariye street", "action": "BLOCK",
        "description": "physical description", "entity_type": "ADDRESS"})
    assert resp.status_code == 200, resp.text
    rule_id = resp.json()["rule_id"]
    [rule] = env.client.get("/admin/semantic-rules").json()["rules"]
    assert (rule["entity_type"], rule["enabled"]) == ("ADDRESS", True)
    assert env.engine.match("anything")                            # embed_fn matches all

    assert env.client.patch(f"/admin/semantic-rules/{rule_id}",
                            json={"enabled": False}).status_code == 200
    assert env.engine.match("anything") == []
    assert env.client.get("/admin/semantic-rules").json()["rules"][0]["enabled"] is False
    env.client.patch(f"/admin/semantic-rules/{rule_id}", json={"enabled": True})
    assert env.engine.match("anything")
    assert env.client.patch(f"/admin/semantic-rules/{rule_id}",
                            json={"entity_type": "NOT_A_ROW"}).status_code == 422
    assert env.client.patch("/admin/semantic-rules/nope",
                            json={"enabled": True}).status_code == 404
    assert env.client.delete(f"/admin/semantic-rules/{rule_id}").status_code == 200
    assert env.client.get("/admin/semantic-rules").json()["rules"] == []


# --------------------------------------------------------------------------- #
# Labels per row
# --------------------------------------------------------------------------- #
def test_type_labels_list_detector_guardrail_and_alias_labels_per_row(env):
    types = env.client.get("/admin/type-labels").json()["types"]
    assert set(types) == set(ep.CANONICAL_TYPES)
    card = types["CREDIT_CARD"]
    assert card["gliner"] == ["credit card number"]
    assert card["guardrail"] == ["CREDIT_DEBIT_CARD_NUMBER"]
    assert "CARD_NUMBER" in card["alias"] and card["admin_alias"] == []
    assert types["TC_KIMLIK"]["guardrail_regex"] == ["turkish-tc-kimlik"]
    assert "first name" in types["NAME"]["gliner"]


def test_label_copies_match_deploy_template_and_prompts():
    """The read-only label lists must equal what the sources actually emit."""
    import importlib.util
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("_deploy_08b", root / "scripts" / "deploy.py")
    deploy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deploy)
    assert list(ep.GLINER_LABELS) == [x.strip() for x in deploy.DEFAULT_GLINER_LABELS.split(",")]

    class _Loader(yaml.SafeLoader):
        pass

    _Loader.add_multi_constructor("!", lambda loader, suffix, node: None)
    loader = _Loader((root / "infra" / "pii-firewall-stack.yaml").read_text())
    try:
        template = loader.get_single_data()
    finally:
        loader.dispose()
    policy = template["Resources"]["Guardrail"]["Properties"]["SensitiveInformationPolicyConfig"]
    assert [e["Type"] for e in policy["PiiEntitiesConfig"]] == list(ep.GUARDRAIL_PII_TYPES)
    assert [r["Name"] for r in policy["RegexesConfig"]] == list(ep.GUARDRAIL_REGEXES)

    from orchestrator import litellm_client
    from redactor.visual_pii import LABEL_TYPES, PICTURE_LABELS
    assert tuple(ep.VLM_TYPES) == PICTURE_LABELS
    for label in ep.VLM_TYPES:
        assert f"({label})" in litellm_client.PICTURE_PROMPT, label
        assert ep.normalize_type(label) == LABEL_TYPES[label], label
    for _source, labels in ep.LABEL_SOURCES:
        for label in labels:
            assert not ep.is_unmapped(label), label


# --------------------------------------------------------------------------- #
# Unmapped labels and admin aliases
# --------------------------------------------------------------------------- #
def test_unknown_label_is_recorded_mapped_and_unmapped(env):
    spec = [("personel no", "PRS-4471"), ("personel no", "PRS-9902")]
    message = "Kayıt PRS-4471 ve PRS-9902."
    body = env.chat(message, spec)
    assert body["was_blocked"] is False
    assert _TOKEN.findall(env.bedrock.prompts[-1]) == ["PERSONEL_NO", "PERSONEL_NO"]
    env.chat(message + " Tekrar.", spec)        # a new message: detection runs again

    listing = env.client.get("/admin/unmapped-labels").json()
    [row] = listing["items"]
    assert (row["label"], row["source"], row["seen_count"]) == ("PERSONEL_NO", "gliner", 4)
    assert row["first_seen"] and row["last_seen"] and row["mapped_to"] is None
    assert "PRS-" not in repr(listing) and "PRS-" not in repr(env.rules._backend._unmapped)

    env.client.put("/admin/policies/NATIONAL_ID", json={"text_action": "BLOCK", "enabled": True})
    before = env.version()
    resp = env.client.post("/admin/type-aliases",
                           json={"label": "personel no", "entity_type": "NATIONAL_ID"})
    assert resp.status_code == 201, resp.text
    # No vision model in this environment: no suggestion, so the row reads its type's
    # default description until the admin accepts or writes one.
    assert resp.json() == {"label": "PERSONEL_NO", "entity_type": "NATIONAL_ID",
                           "description": ep.TYPE_DESCRIPTIONS["NATIONAL_ID"],
                           "description_source": "default"}
    assert env.version() == before + 1
    row = env.client.get("/admin/unmapped-labels").json()["items"][0]
    assert (row["mapped_to"], row["admin_alias"]) == ("NATIONAL_ID", True)
    labels = env.client.get("/admin/type-labels").json()["types"]["NATIONAL_ID"]
    assert labels["admin_alias"] == ["PERSONEL_NO"]

    # The next request uses NATIONAL_ID's action (BLOCK).
    assert env.chat(message, spec)["was_blocked"] is True
    assert app_module._resolve_action("PERSONEL_NO") == "BLOCK"

    assert env.client.delete("/admin/type-aliases/PERSONEL_NO").status_code == 200
    body = env.chat(message, spec)
    assert body["was_blocked"] is False                             # back to the default
    assert _TOKEN.findall(env.bedrock.prompts[-1]) == ["PERSONEL_NO", "PERSONEL_NO"]
    assert env.client.delete("/admin/type-aliases/PERSONEL_NO").status_code == 404


def test_builtin_aliases_can_not_be_added_changed_or_removed(env):
    assert env.client.post("/admin/type-aliases", json={
        "label": "PHONE_NUMBER", "entity_type": "EMAIL"}).status_code == 409
    assert env.client.post("/admin/type-aliases", json={
        "label": "EMAIL", "entity_type": "PHONE"}).status_code == 409
    assert env.client.delete("/admin/type-aliases/PHONE_NUMBER").status_code == 409
    assert env.client.post("/admin/type-aliases", json={
        "label": "PERSONEL_NO", "entity_type": "NOT_A_ROW"}).status_code == 422
    assert env.client.post("/admin/type-aliases", json={
        "label": "bad label!", "entity_type": "NATIONAL_ID"}).status_code == 422
    # The overlay itself refuses the same things, whatever the DB holds.
    ep.set_admin_aliases({"PHONE_NUMBER": "EMAIL", "X_NO": "NOT_A_ROW", "Y_NO": "SSN"})
    assert ep.admin_aliases() == {"Y_NO": "SSN"}
    assert ep.normalize_type("PHONE_NUMBER") == "PHONE"


def test_guardrail_and_layer3_unmapped_labels_are_recorded_by_source(env):
    findings = [("US_PASSPORT_NUMBER", "X1234567"), ("NAME", "Ali"), ("UNKNOWN", None)]
    app_module._record_later_layer_block("L2", "OUTPUT", findings, "x X1234567 Ali", None, None)
    app_module._record_later_layer_block("L3", "INPUT", [("BLOOD_TYPE", "0+")], "0+", None, None)
    rows = {(r["label"], r["source"]): r for r in env.rules.list_unmapped_labels()}
    assert set(rows) == {("US_PASSPORT_NUMBER", "guardrail"), ("BLOOD_TYPE", "layer3")}
    assert "X1234567" not in repr(rows) and "0+" not in repr(rows)


def test_vlm_unmapped_labels_are_recorded(env, monkeypatch):
    app_module._record_unmapped_safely("vlm", ["FACE", "BLOOD_TYPE", "a value with spaces!",
                                               "x" * 80, None])
    rows = [(r["label"], r["source"]) for r in env.rules.list_unmapped_labels()]
    assert rows == [("BLOOD_TYPE", "vlm")]                # junk and long labels dropped


def test_recording_failure_never_fails_a_request(env, monkeypatch):
    def boom(_counts):
        raise RuntimeError("db down")

    monkeypatch.setattr(env.rules._backend, "record_unmapped_labels", boom)
    assert env.chat("Kayıt PRS-1.", [("personel no", "PRS-1")])["was_blocked"] is False


# --------------------------------------------------------------------------- #
# Review items whose type is unmapped
# --------------------------------------------------------------------------- #
def test_unmapped_review_item_needs_a_row_before_approve(env):
    item_id = env.rules.add_review_item(layer="L2", source="INPUT", entity_type="US_PASSPORT_NUMBER",
                                        matched_text="X1234567", context_excerpt="[US_PASSPORT_NUMBER]",
                                        session_id="sess-08b", user_sub="user-1")
    resp = env.client.post(f"/admin/review-queue/{item_id}/approve", json={"kind": "literal"})
    assert resp.status_code == 422
    assert "choose the row" in resp.json()["detail"]
    assert _patterns(env) == []
    resp = env.client.post(f"/admin/review-queue/{item_id}/approve",
                           json={"kind": "literal", "entity_type": "BOGUS"})
    assert resp.status_code == 422
    resp = env.client.post(f"/admin/review-queue/{item_id}/approve",
                           json={"kind": "literal", "entity_type": "PASSPORT_NUMBER"})
    assert resp.status_code == 200, resp.text
    assert [p["entity_type"] for p in _patterns(env)] == ["PASSPORT_NUMBER"]


def test_approve_can_refile_a_mapped_item_under_another_row(env):
    item_id = env.rules.add_review_item(layer="L3", source="INPUT", entity_type="NATIONAL_ID",
                                        matched_text="10000000146", context_excerpt="[NATIONAL_ID]",
                                        session_id="sess-08b", user_sub="user-1")
    resp = env.client.post(f"/admin/review-queue/{item_id}/approve",
                           json={"kind": "literal", "entity_type": "TC_KIMLIK"})
    assert resp.status_code == 200 and resp.json()["entity_type"] == "TC_KIMLIK"


# --------------------------------------------------------------------------- #
# Storage: the enabled columns on a fresh and an existing database
# --------------------------------------------------------------------------- #
def test_ddl_adds_enabled_columns_idempotently():
    statements = models.basic_ddl_statements()
    for wanted in (
        "ALTER TABLE whitelist ADD COLUMN IF NOT EXISTS enabled BOOLEAN NOT NULL DEFAULT TRUE;",
        "ALTER TABLE custom_patterns ADD COLUMN IF NOT EXISTS enabled BOOLEAN NOT NULL DEFAULT TRUE;",
        "ALTER TABLE custom_patterns ADD COLUMN IF NOT EXISTS created_by TEXT;",
        "ALTER TABLE custom_patterns ADD COLUMN IF NOT EXISTS source TEXT;",
        "ALTER TABLE custom_patterns ALTER COLUMN action DROP NOT NULL;",
    ):
        assert wanted in statements, wanted
    # Fresh database: each ALTER runs after its table's CREATE.
    create_whitelist = next(s for s in statements if s.startswith("CREATE TABLE IF NOT EXISTS whitelist"))
    create_patterns = next(s for s in statements
                           if s.startswith("CREATE TABLE IF NOT EXISTS custom_patterns"))
    first_alter = statements.index(
        "ALTER TABLE whitelist ADD COLUMN IF NOT EXISTS enabled BOOLEAN NOT NULL DEFAULT TRUE;")
    assert statements.index(create_whitelist) < first_alter
    assert statements.index(create_patterns) < first_alter
    for table in ("unmapped_labels", "type_aliases"):
        assert any(s.startswith(f"CREATE TABLE IF NOT EXISTS {table} ") for s in statements)
    # Every statement is a no-op once applied.
    for s in statements:
        if "unmapped_labels" in s or "type_aliases" in s or s.startswith("ALTER TABLE whitelist") \
                or s.startswith("ALTER TABLE custom_patterns"):
            assert "IF NOT EXISTS" in s or "DROP NOT NULL" in s, s


class _RecordingConn:
    def __init__(self):
        self.calls = []

    def cursor(self):
        conn = self

        class _Cur:
            rowcount = 0

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def execute(self, sql, params=None):
                conn.calls.append(sql)

            def fetchall(self):
                return []

            def fetchone(self):
                return None

        return _Cur()

    def commit(self):
        pass

    def rollback(self):
        pass


def test_postgres_bootstrap_runs_the_same_ddl_twice_with_no_data_change():
    conn = _RecordingConn()
    pg = _PostgresRulesBackend("postgres:///unused")

    @contextmanager
    def _connection():
        yield conn

    pg._connection = _connection
    pg.ensure_basic_schema()
    first = list(conn.calls)
    conn.calls.clear()
    pg.ensure_basic_schema()
    assert conn.calls == first                     # same idempotent statements
    assert "ALTER TABLE whitelist ADD COLUMN IF NOT EXISTS enabled BOOLEAN NOT NULL DEFAULT TRUE;" in first
    # No rule row is written on an empty database, and the cache is not bumped.
    assert not any(s.startswith(("UPDATE rules", "INSERT INTO rules", "DELETE FROM rules",
                                 "INSERT INTO cache_settings")) for s in first)


def test_memory_store_defaults_existing_rows_to_enabled():
    client = RulesDBClient()
    pid = client.add_custom_pattern("NAME", r"Ali", name="old")
    eid = client.add_whitelist_entry("Ankara", entity_type="NAME")
    assert client.list_custom_patterns_admin()[0]["enabled"] is True
    assert client.list_allowlist()[0]["enabled"] is True
    assert client.set_custom_pattern_enabled(pid, False) is True
    assert client.set_allowlist_enabled(eid, False) is True
    assert client.load_layer1_rules()["patterns"] == []
    assert client.load_layer1_rules()["allowlist"] == []
    assert client.set_custom_pattern_enabled(999, True) is False


# --------------------------------------------------------------------------- #
# The mask format follows the NORMALIZED type
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("etype, value, expected", [
    ("CREDIT_CARD", "4111 1111 1111 1111", "**** **** **** ****"),
    ("CREDIT_CARD_CVV", "123", "***"),
    ("CREDIT_CARD_EXPIRY", "05/27", "**/**"),
    ("IBAN", "TR330006100519786457841326", "TR************************"),
])
def test_canonical_types_get_their_mask_format(etype, value, expected):
    assert mask_entity(value, etype) == expected
    # Every alias of the type masks the same way.
    for alias, target in ep.TYPE_ALIASES.items():
        if target == etype:
            assert mask_entity(value, alias) == expected, alias


def test_a_masked_cvv_keeps_no_digit():
    for label in ("CREDIT_CARD_CVV", "cvv", "CVC", "CREDIT_DEBIT_CARD_CVV"):
        assert mask_entity("123", label) == "***", label


def test_chat_mask_of_a_gliner_cvv_hides_every_digit(env):
    env.client.put("/admin/policies/CREDIT_CARD_CVV", json={"text_action": "MASK", "enabled": True})
    env.chat("CVV 123 tamam.", [("cvv", "123")])
    assert env.bedrock.prompts[-1] == "CVV *** tamam."


# --------------------------------------------------------------------------- #
# Tokens are minted under the canonical type
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("label, canonical", [
    ("CREDIT_DEBIT_CARD_NUMBER", "CREDIT_CARD"),
    ("INTERNATIONAL_BANK_ACCOUNT_NUMBER", "IBAN"),
    ("PHONE_NUMBER", "PHONE"),
    ("MRN", "PATIENT_ID"),
    ("PHI", "HEALTH_RECORD"),
    ("first name", "NAME"),
])
def test_tokens_are_minted_under_the_canonical_type(label, canonical):
    tok = PIITokenizer(secret_key=secrets.token_hex(16))
    token = tok.token_for(label, "value-1")
    assert _TOKEN.fullmatch(token).group(1) == canonical
    # Same value, any spelling of the type: the same token.
    assert tok.token_for(canonical, "value-1") == token


def test_vlm_card_value_in_document_text_is_a_credit_card_token(env):
    text = "Kart: 4111 1111 1111 1111"
    out, mappings, _ = app_module._apply_text_policies(
        text, [{"type": "CREDIT_DEBIT_CARD_NUMBER", "text": "4111 1111 1111 1111",
                "source": "vision"}])
    env.client.get("/health")
    # CREDIT_CARD defaults to BLOCK -> an irreversible mask in document text.
    assert "4111 1111" not in out
    env.client.put("/admin/policies/CREDIT_CARD", json={"text_action": "TOKENIZE", "enabled": True})
    out, mappings, _ = app_module._apply_text_policies(
        text, [{"type": "CREDIT_DEBIT_CARD_NUMBER", "text": "4111 1111 1111 1111",
                "source": "vision"}])
    assert _TOKEN.findall(out) == ["CREDIT_CARD"]
    assert mappings[0][1] == "CREDIT_CARD"


def test_an_old_raw_label_token_still_rehydrates(env, monkeypatch):
    store = SessionStore(backend=_MemorySessionsBackend())
    vault = MemoryTokenVault()
    monkeypatch.setattr(app_module, "session_store", store)
    monkeypatch.setattr(app_module, "token_vault", vault)
    sid = env.client.post("/sessions").json()["id"]
    old = "<PII:CREDIT_DEBIT_CARD_NUMBER:0123456789abcdef>"
    vault.put_mappings(sid, [(old, "CREDIT_DEBIT_CARD_NUMBER", "4111 1111 1111 1111")])
    store.add_message(sid, "user", f"Kart {old} ile ödedim.")
    [message] = env.client.get(f"/sessions/{sid}/messages").json()["messages"]
    assert message["content"] == "Kart 4111 1111 1111 1111 ile ödedim."
