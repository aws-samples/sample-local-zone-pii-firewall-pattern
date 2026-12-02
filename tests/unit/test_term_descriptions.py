# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""What a token's TYPE means to the model: the shipped type descriptions, the Layer 3
prompt's type table, and the descriptions of admin terms (custom patterns, type
aliases, semantic rules).

Covers:
  * every canonical type has a neutral one-line description (no digit run, no
    address, no example value) and the rendered prompt lists each type once with no
    placeholder left;
  * the checks a description passes before it is stored or used;
  * the in-zone suggestion: its input holds names only (a fake client asserts it
    never receives the matched value or the example), a failing answer is dropped
    and an unreachable model leaves the field empty without blocking the rule;
  * the admin flow: create (suggested, not in the prompt), accept / edit (admin, in
    the prompt, wins over the default), rejected text, the suggest endpoint;
  * the migration: the columns are added without touching rows, a row without a
    description reads its type's default, and the PATIENT_ID default row is added
    only where none exists.

Synthetic values only. Cognito is disabled (dev posture).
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
from orchestrator import term_descriptions as td
from orchestrator.bedrock_client import load_layer3_system_prompt, render_type_table_line
from orchestrator.layer1_rules import Layer1RuleEngine
from orchestrator.litellm_client import LiteLLMClient
from orchestrator.result_cache import ResultCache
from orchestrator.semantic_rules import SemanticRuleEngine
from rulesdb import models
from rulesdb.client import RulesDBClient, _PostgresRulesBackend
from vectordb.client import VectorDBClient

VALUE = "Zeynep Kaya"            # a synthetic matched value
EXAMPLE = "Kardelen Yıldırım ve Ankara"


# --------------------------------------------------------------------------- #
# Shipped descriptions and the prompt's type table
# --------------------------------------------------------------------------- #
def test_every_canonical_type_has_a_description():
    without = [t for t in ep.CANONICAL_TYPES if not ep.TYPE_DESCRIPTIONS.get(t, "").strip()]
    assert not without, without
    assert "PATIENT_ID" in ep.CANONICAL_TYPES


@pytest.mark.parametrize("etype", ep.CANONICAL_TYPES)
def test_a_description_is_one_neutral_line_without_digits_or_example_values(etype):
    text = ep.TYPE_DESCRIPTIONS[etype]
    assert td.problem(text) is None, (etype, td.problem(text))
    assert "\n" not in text and len(text) <= ep.MAX_DESCRIPTION_CHARS
    assert not re.search(r"\d", text)                       # not even a single digit
    assert not re.search(r"[\"'`]\w[^\"'`]*[\"'`]", text.replace("person's", "")
                         .replace("'s ", " ")), text        # no quoted example value
    assert not re.search(r"\b(?:e\.g\.|for example)", text, re.I), text


def test_the_rendered_prompt_lists_every_type_once_and_no_placeholder():
    ep.set_admin_descriptions({})
    prompt = load_layer3_system_prompt()
    assert ep.TYPE_TABLE_PLACEHOLDER not in prompt and "{{" not in prompt
    for etype in ep.CANONICAL_TYPES:
        lines = [l for l in prompt.splitlines() if l.startswith(f"  - {etype}:")]
        assert len(lines) == 1, (etype, len(lines))
        assert lines[0] == f"  - {etype}: {ep.TYPE_DESCRIPTIONS[etype]}"


def test_the_prompt_examples_use_full_length_codes():
    prompt = load_layer3_system_prompt()
    codes = re.findall(r"<PII:[A-Z_]+:([0-9a-f]+)>", prompt)
    assert codes and all(len(c) == 64 for c in codes)


def test_an_accepted_admin_description_wins_over_the_default_for_its_type():
    try:
        ep.set_admin_descriptions({"PATIENT_ID": ["a hospital record code; refer to it as "
                                                  "the record code"],
                                   "NOT_A_TYPE": ["ignored"]})
        table = render_type_table_line(ep.TYPE_TABLE_PLACEHOLDER)
        assert "  - PATIENT_ID: a hospital record code; refer to it as the record code" in table
        assert "ignored" not in table and "NOT_A_TYPE" not in table
        assert f"  - NAME: {ep.TYPE_DESCRIPTIONS['NAME']}" in table
    finally:
        ep.set_admin_descriptions({})


# --------------------------------------------------------------------------- #
# The checks
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text,code", [
    ("", "empty"),
    ("a" * 161, "too_long"),
    ("a code of 12 characters", "digits"),
    ("write to someone@ the clinic", "at_sign"),
    ("see https://example.org for the format", "url"),
    ("see www.example for the format", "url"),
    ("a name like example.com", "url"),
    ("a name such as Zeynep Kaya; refer to it as the name", "value"),
    ("the kaya family name; refer to it as the surname", "value"),     # shared word
])
def test_problem_names_what_is_wrong(text, code):
    assert td.problem(text, [VALUE]) == code


def test_a_clean_description_passes_and_is_folded_onto_one_line():
    assert td.problem("a ward code;\n refer to it as the ward", [VALUE]) is None
    assert td.admin_text('  "a ward code;\n refer to it as the ward"  ', [VALUE]) == \
        "a ward code; refer to it as the ward"
    assert len("a" * 160) == td.MAX_CHARS and td.problem("a" * 160) is None


def test_a_failing_admin_text_is_refused_with_the_fixed_message():
    with pytest.raises(td.DescriptionRejected) as info:
        td.admin_text("Zeynep's record", [VALUE])
    assert info.value.public_message == td.REJECTED_MESSAGE
    assert VALUE not in td.REJECTED_MESSAGE


def test_safe_input_drops_a_label_holding_a_value_even_past_the_cut():
    assert td.safe_input("staff name", [VALUE]) == "staff name"
    assert td.safe_input("Zeynep's ward", [VALUE]) == ""
    assert td.safe_input("ward 12", []) == ""
    long_label = "the record " + "x" * 50 + " kaya"   # the value's word sits past 64 chars
    assert td.safe_input(long_label, [VALUE]) == ""
    cut = td.safe_input("record of the " + "ward " * 15, [])
    assert cut and len(cut) <= td.MAX_INPUT_CHARS and not cut.endswith(" ")


def test_field_label_before_reads_the_words_before_the_placeholder():
    assert td.field_label_before("kayit dosya no [PATIENT_ID] acildi", "PATIENT_ID") == \
        "kayit dosya no"
    assert td.field_label_before("hasta Z**** geldi", "NAME") == "hasta"
    assert td.field_label_before("dosya no: ***-**** acildi", "PATIENT_ID") == "dosya no"
    assert td.field_label_before("nothing here", "NAME") == ""


# --------------------------------------------------------------------------- #
# The suggestion
# --------------------------------------------------------------------------- #
class _FakeDescriber:
    """A ``LiteLLMClient`` stand-in that records its input and answers a set text."""

    enabled = True

    def __init__(self, answer="a hospital record code; refer to it as the record code"):
        self.answer = answer
        self.calls = []
        self.error = None

    def describe_term(self, entity_type, *, label="", intent="", field_label=""):
        self.calls.append({"entity_type": entity_type, "label": label, "intent": intent,
                           "field_label": field_label})
        if self.error is not None:
            raise self.error
        return self.answer

    def assert_never_saw(self, *values):
        seen = repr(self.calls).casefold()
        for value in values:
            for word in re.findall(r"\w{3,}", value):
                assert word.casefold() not in seen, word


def test_suggest_sends_names_only_and_returns_a_checked_line():
    fake = _FakeDescriber()
    text = td.suggest(fake, "patient id", label="record of Zeynep", intent="ward code",
                      field_label="dosya no", forbidden=[VALUE])
    assert text == fake.answer
    assert fake.calls == [{"entity_type": "PATIENT_ID", "label": "", "intent": "ward code",
                           "field_label": "dosya no"}]
    fake.assert_never_saw(VALUE)


@pytest.mark.parametrize("answer", ["a code like Zeynep Kaya", "a code of 1234",
                                    "see https://example.org", "x" * 200, ""])
def test_a_suggestion_that_fails_the_checks_is_dropped(answer):
    assert td.suggest(_FakeDescriber(answer), "PATIENT_ID", forbidden=[VALUE]) == ""


@pytest.mark.parametrize("error", [OSError("unreachable"), RuntimeError("no token"),
                                   ValueError("bad json")])
def test_the_model_down_gives_an_empty_suggestion(error):
    fake = _FakeDescriber()
    fake.error = error
    assert td.suggest(fake, "PATIENT_ID") == ""


def test_no_client_or_a_disabled_client_gives_an_empty_suggestion():
    assert td.suggest(None, "PATIENT_ID") == ""
    off = _FakeDescriber()
    off.enabled = False
    assert td.suggest(off, "PATIENT_ID") == "" and off.calls == []


def test_describe_term_sends_the_names_to_the_vision_model_and_nothing_else():
    payloads = []

    def completion(payload):
        payloads.append(payload)
        return "a ward code; refer to it as the ward"

    client = LiteLLMClient(base_url="http://vision.invalid/v1", api_key="k",
                           vision_model="gemma-test", completion_fn=completion)
    assert client.describe_term("PATIENT_ID", label="ward", field_label="dosya no") == \
        "a ward code; refer to it as the ward"
    [payload] = payloads
    assert payload["model"] == "gemma-test"
    [message] = payload["messages"]
    assert isinstance(message["content"], str)          # text only, no image part
    assert "Type: PATIENT_ID" in message["content"]
    assert "Admin label: ward" in message["content"]
    assert "Field label next to the value: dosya no" in message["content"]
    assert "Rule intent" not in message["content"]      # empty inputs are left out


# --------------------------------------------------------------------------- #
# The admin flow
# --------------------------------------------------------------------------- #
@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    rules = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", rules)
    engine_l1 = Layer1RuleEngine(rules.load_layer1_rules)
    monkeypatch.setattr(app_module, "layer1_rules", engine_l1)
    semantic = SemanticRuleEngine(VectorDBClient(dim=3, rules_dim=3),
                                  embed_fn=lambda t: [1.0, 0.0, 0.0])
    monkeypatch.setattr(app_module, "semantic_engine", semantic)
    monkeypatch.setattr(app_module, "result_cache", ResultCache(
        lambda: app_module.rulesdb, secrets.token_bytes(32), require_persistent=False))
    fake = _FakeDescriber()
    monkeypatch.setattr(app_module, "vision_client", fake)

    def prompt():
        engine_l1.rules()                       # the next request's rule set
        return load_layer3_system_prompt()

    yield SimpleNamespace(client=TestClient(app_module.app), rules=rules, fake=fake,
                          prompt=prompt)
    ep.set_admin_descriptions({})
    ep.set_admin_aliases({})


def _pattern(env, pattern_id):
    items = env.client.get("/admin/custom-patterns").json()["items"]
    return next(p for p in items if p["id"] == pattern_id)


def test_a_new_pattern_gets_a_suggestion_that_stays_out_of_the_prompt(env):
    resp = env.client.post("/admin/custom-patterns", json={
        "entity_type": "PATIENT_ID", "kind": "literal", "value": VALUE, "label": "ward code"})
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert (body["description"], body["description_source"]) == (env.fake.answer, "suggested")
    env.fake.assert_never_saw(VALUE)
    assert env.fake.calls[0]["label"] == "ward code"
    assert env.fake.answer not in env.prompt()          # not accepted yet

    # Accept: the shown text as is, stored as the admin's; it reaches the prompt.
    resp = env.client.put(f"/admin/custom-patterns/{body['id']}/description",
                          json={"description": body["description"]})
    assert resp.status_code == 200, resp.text
    assert resp.json()["description_source"] == "admin"
    assert _pattern(env, body["id"])["description_source"] == "admin"
    assert f"  - PATIENT_ID: {env.fake.answer}" in env.prompt()


def test_edit_stores_the_admin_text_and_a_rejected_text_changes_nothing(env):
    pid = env.client.post("/admin/custom-patterns", json={
        "entity_type": "PATIENT_ID", "kind": "literal", "value": VALUE}).json()["id"]
    edited = "a clinic file code; refer to it as the file code"
    assert env.client.put(f"/admin/custom-patterns/{pid}/description",
                          json={"description": edited}).status_code == 200
    resp = env.client.put(f"/admin/custom-patterns/{pid}/description",
                          json={"description": "the file of Zeynep"})
    assert resp.status_code == 422 and resp.json()["detail"] == td.REJECTED_MESSAGE
    assert VALUE not in resp.text
    assert _pattern(env, pid)["description"] == edited
    assert f"  - PATIENT_ID: {edited}" in env.prompt()

    # Empty text goes back to the type's default.
    env.client.put(f"/admin/custom-patterns/{pid}/description", json={"description": ""})
    row = _pattern(env, pid)
    assert (row["description"], row["description_source"]) == \
        (ep.TYPE_DESCRIPTIONS["PATIENT_ID"], "default")
    assert f"  - PATIENT_ID: {ep.TYPE_DESCRIPTIONS['PATIENT_ID']}" in env.prompt()


def test_an_admin_description_on_create_is_checked(env):
    resp = env.client.post("/admin/custom-patterns", json={
        "entity_type": "PATIENT_ID", "kind": "literal", "value": VALUE,
        "description": "the code 4471", "description_source": "admin"})
    assert resp.status_code == 422 and resp.json()["detail"] == td.REJECTED_MESSAGE
    assert env.client.get("/admin/custom-patterns").json()["items"] == []
    resp = env.client.post("/admin/custom-patterns", json={
        "entity_type": "PATIENT_ID", "kind": "literal", "value": VALUE,
        "description": "a ward code; refer to it as the ward", "description_source": "admin"})
    assert resp.status_code == 201 and resp.json()["description_source"] == "admin"
    assert env.fake.calls == []                          # nothing to suggest


def test_the_model_down_leaves_the_default_and_never_blocks_the_rule(env):
    env.fake.error = OSError("unreachable")
    resp = env.client.post("/admin/custom-patterns", json={
        "entity_type": "PATIENT_ID", "kind": "literal", "value": VALUE})
    assert resp.status_code == 201, resp.text
    assert resp.json()["description_source"] == "default"
    resp = env.client.post("/admin/term-descriptions/suggest",
                           json={"entity_type": "PATIENT_ID", "label": "ward"})
    assert resp.status_code == 200
    assert resp.json()["description"] == "" and resp.json()["description_source"] == "default"


def test_approving_a_review_item_suggests_from_the_field_label_never_the_value(env):
    item_id = env.rules.add_review_item(
        layer="L2", source="INPUT", entity_type="PATIENT_ID", matched_text=VALUE,
        context_excerpt="kayit dosya no [PATIENT_ID] acildi", session_id="s", user_sub="u")
    resp = env.client.post("/admin/term-descriptions/suggest",
                           json={"entity_type": "PATIENT_ID", "review_item_id": item_id})
    assert resp.status_code == 200 and resp.json()["description"] == env.fake.answer
    resp = env.client.post(f"/admin/review-queue/{item_id}/approve", json={"kind": "literal"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["description_source"] == "suggested"
    assert all(c["field_label"] == "kayit dosya no" for c in env.fake.calls)
    env.fake.assert_never_saw(VALUE)


def test_a_suggestion_echoing_a_review_match_is_dropped(env):
    env.fake.answer = "a code such as Zeynep Kaya"
    item_id = env.rules.add_review_item(
        layer="L2", source="INPUT", entity_type="PATIENT_ID", matched_text=VALUE,
        context_excerpt="dosya no [PATIENT_ID]", session_id="s", user_sub="u")
    resp = env.client.post(f"/admin/review-queue/{item_id}/approve", json={"kind": "literal"})
    assert resp.status_code == 200
    assert resp.json()["description_source"] == "default"
    assert VALUE not in resp.text


def test_an_alias_gets_a_description_and_accepting_it_reaches_the_prompt(env):
    resp = env.client.post("/admin/type-aliases",
                           json={"label": "klinik kodu", "entity_type": "PATIENT_ID"})
    assert resp.status_code == 201, resp.text
    assert resp.json()["description_source"] == "suggested"
    assert env.fake.calls[-1]["label"] == "klinik kodu"
    resp = env.client.put("/admin/type-aliases/KLINIK_KODU/description",
                          json={"description": "a clinic file code; refer to it as the file"})
    assert resp.status_code == 200 and resp.json()["description_source"] == "admin"
    listing = env.client.get("/admin/unmapped-labels").json()
    [alias] = listing["aliases"]
    assert alias["description"] == "a clinic file code; refer to it as the file"
    assert "  - PATIENT_ID: a clinic file code; refer to it as the file" in env.prompt()


def test_a_semantic_rule_gets_a_term_description_from_its_intent_not_its_example(env):
    resp = env.client.post("/admin/semantic-rules", json={
        "example_text": EXAMPLE, "action": "FLAG", "description": "a person and a place",
        "entity_type": "NAME"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert (body["term_description"], body["term_description_source"]) == \
        (env.fake.answer, "suggested")
    assert env.fake.calls[-1]["intent"] == "a person and a place"
    env.fake.assert_never_saw(EXAMPLE)
    rid = body["rule_id"]
    resp = env.client.put(f"/admin/semantic-rules/{rid}/description",
                          json={"description": "a staff member; refer to them as the staff"})
    assert resp.status_code == 200 and resp.json()["term_description_source"] == "admin"
    [rule] = env.client.get("/admin/semantic-rules").json()["rules"]
    assert rule["term_description"] == "a staff member; refer to them as the staff"
    resp = env.client.put(f"/admin/semantic-rules/{rid}/description",
                          json={"description": "near Ankara"})
    assert resp.status_code == 422
    assert env.client.put("/admin/semantic-rules/none/description",
                          json={"description": "x"}).status_code == 404


def test_a_stored_description_that_fails_the_checks_is_not_used(env):
    pid = env.rules.add_custom_pattern("PATIENT_ID", r"(?<!\w)Zeynep\ Kaya(?!\w)",
                                       name="manual:literal")
    env.rules.set_custom_pattern_description(pid, "the code of Zeynep", "admin")
    assert "the code of Zeynep" not in env.prompt()
    assert f"  - PATIENT_ID: {ep.TYPE_DESCRIPTIONS['PATIENT_ID']}" in env.prompt()


# --------------------------------------------------------------------------- #
# Migration
# --------------------------------------------------------------------------- #
def test_the_columns_are_added_without_touching_existing_rows():
    statements = models.basic_ddl_statements()
    for table in ("custom_patterns", "type_aliases"):
        for column in ("description", "description_source"):
            assert f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} TEXT;" in statements
    joined = " ".join(statements).lower()
    assert "update custom_patterns" not in joined and "update type_aliases" not in joined


def test_a_row_saved_before_the_columns_reads_its_type_default(env):
    env.rules.add_custom_pattern("INSURANCE_ID", r"\bPOL-\w+", name="manual:regex")
    [row] = env.client.get("/admin/custom-patterns").json()["items"]
    assert (row["description"], row["description_source"]) == \
        (ep.TYPE_DESCRIPTIONS["INSURANCE_ID"], "default")


def test_the_added_types_migration_adds_patient_id_only_where_none_exists():
    empty = RulesDBClient()
    assert empty.migrate_added_types() == 0              # reads the shipped defaults

    store = RulesDBClient()
    store.add_rule("NAME", action="TOKENIZE")
    assert store.migrate_added_types() == 1
    assert store.migrate_added_types() == 0              # a second run creates nothing
    [row] = [r for r in store.list_rules() if r["entity_type"] == "PATIENT_ID"]
    assert (row["action"], row["image_action"]) == ("TOKENIZE", "BOX")

    admin = RulesDBClient()
    admin.add_rule("PATIENT_ID", action="BLOCK", source="admin")
    assert admin.migrate_added_types() == 0
    [row] = [r for r in admin.list_rules() if r["entity_type"] == "PATIENT_ID"]
    assert row["action"] == "BLOCK"                      # the admin row is kept


class _Cursor:
    def __init__(self, conn):
        self.conn = conn
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def execute(self, sql, params=None):
        self.conn.calls.append((sql, params))
        self.rowcount = 1 if sql.startswith("INSERT") else 0

    def fetchone(self):
        return (1,) if self.conn.has_rows else None


class _Conn:
    def __init__(self, has_rows):
        self.has_rows = has_rows
        self.calls = []
        self.commits = 0

    def cursor(self):
        return _Cursor(self)

    def commit(self):
        self.commits += 1


def _pg(conn):
    backend = _PostgresRulesBackend.__new__(_PostgresRulesBackend)

    @contextmanager
    def connection():
        yield conn

    backend._connection = connection
    return backend


def test_the_postgres_migration_inserts_only_when_no_global_row_of_the_type_exists():
    conn = _Conn(has_rows=False)
    assert _pg(conn).migrate_added_types() == 0
    assert not any(s.startswith("INSERT") for s, _ in conn.calls)

    conn = _Conn(has_rows=True)
    assert _pg(conn).migrate_added_types() == len(models.ADDED_DEFAULT_ROWS)
    [(sql, params)] = [(s, p) for s, p in conn.calls if s.startswith("INSERT")]
    assert "WHERE NOT EXISTS (SELECT 1 FROM rules WHERE entity_type = %s" in sql
    assert params[0] == params[-1] == "PATIENT_ID" and conn.commits == 1
