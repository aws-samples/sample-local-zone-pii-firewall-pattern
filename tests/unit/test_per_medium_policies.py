# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""One redaction setting per medium (text / image) per entity type.

* Text (chat, document text, review queue): BLOCK, MASK, TOKENIZE, IGNORE.
* Image (page images): BOX, BLUR, IGNORE.
* FACE / PHOTO / SIGNATURE / BIOMETRIC are image-only.

Why: a first-letter mask on text ("Hello I am O****") makes Bedrock Guardrails flag
"Your name is O****." on the model's reply as a NAME. Names mask to a constant
"*****".

The admin endpoints run through the real auth middleware with a stand-in
authenticator, in both identity-provider modes (Cognito ``cognito:groups`` and
Keycloak ``groups``).
"""
from __future__ import annotations

import logging
import re
import secrets
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import orchestrator.app as app_module
from orchestrator import entity_policy as ep
from orchestrator.layer1_rules import Layer1RuleEngine
from orchestrator.result_cache import ResultCache
from orchestrator.tokenizer import PIITokenizer
from rulesdb import models
from rulesdb.client import RulesDBClient, _MemoryRulesBackend, _PostgresRulesBackend
from rulesdb.models import Action

_TOKEN = re.compile(r"<PII:([A-Z0-9_]+):[0-9a-f]+>")
ADMIN = secrets.token_urlsafe(16)
USER = secrets.token_urlsafe(16)
IDP_MODES = {"cognito": "cognito:groups", "keycloak": "groups"}
ADMIN_UI = Path(__file__).resolve().parents[2] / "backend" / "orchestrator" / "admin_ui.html"


class _Auth:
    issuer = "https://idp.example.test"

    def __init__(self, groups_claim):
        self.claims = {
            ADMIN: {"sub": "admin-sub", "email": "admin@example.test",
                    groups_claim: ["pii-firewall-admins"]},
            USER: {"sub": "user-sub", "email": "user@example.test", groups_claim: []},
        }

    def authenticate(self, *, authorization, oidc_data, session_token=None):
        value = (authorization or "").removeprefix("Bearer ").strip()
        if value in self.claims:
            return self.claims[value]
        raise app_module.AuthError("unknown test credential")

    def login_url(self, state=None):
        return "https://login.example.test/"

    def can_complete_login(self):
        return False


class _SpanDetector:
    def __init__(self, spans):
        self._spans = spans

    def detect(self, text):
        return [{"type": t, "text": text[s:e], "start": s, "end": e, "score": sc}
                for t, s, e, sc in self._spans]


class _EchoBedrock:
    def __init__(self):
        self.prompts = []

    def invoke(self, prompt, system_prompt=None, **_):
        self.prompts.append(prompt)
        return prompt


@pytest.fixture(params=sorted(IDP_MODES))
def env(request, monkeypatch):
    groups_claim = IDP_MODES[request.param]
    for var in ("RULESDB_URL", "VECTORDB_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(app_module, "authenticator", _Auth(groups_claim))
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module.settings, "chat_system_prompt", None)
    monkeypatch.setattr(app_module.settings, "admin_group", "pii-firewall-admins")
    monkeypatch.setattr(app_module.settings, "groups_claim", groups_claim)
    rules = RulesDBClient(backend=_MemoryRulesBackend())
    monkeypatch.setattr(app_module, "rulesdb", rules)
    monkeypatch.setattr(app_module, "layer1_rules", Layer1RuleEngine(rules.load_layer1_rules))
    monkeypatch.setattr(app_module, "result_cache",
                        ResultCache(lambda: app_module.rulesdb, secrets.token_bytes(32),
                                    require_persistent=False, settings_ttl=0.0,
                                    retry_after=0.0))
    bedrock = _EchoBedrock()
    monkeypatch.setattr(app_module, "bedrock", bedrock)
    monkeypatch.setattr(app_module, "tokenizer", PIITokenizer(secret_key=secrets.token_hex(16)))
    client = TestClient(app_module.app, follow_redirects=False)
    admin_headers = {"Authorization": f"Bearer {ADMIN}"}

    def put(etype, body, token=ADMIN):
        return client.put(f"/admin/policies/{etype}", json=body,
                          headers={"Authorization": f"Bearer {token}"})

    def set_media(etype, text=None, image=None, enabled=True):
        body = {"enabled": enabled}
        if text is not None:
            body["text_action"] = text
        if image is not None:
            body["image_action"] = image
        resp = put(etype, body)
        assert resp.status_code == 200, resp.text
        return resp.json()

    def policies():
        resp = client.get("/admin/policies", headers=admin_headers)
        assert resp.status_code == 200, resp.text
        return {p["entity_type"]: p for p in resp.json()}

    def chat(message, spans):
        monkeypatch.setattr(app_module, "detector", _SpanDetector(spans))
        resp = client.post("/chat", json={"message": message, "session_id": "sess-medium"},
                           headers={"Authorization": f"Bearer {USER}"})
        assert resp.status_code == 200, resp.text
        return resp.json()

    return SimpleNamespace(client=client, rules=rules, bedrock=bedrock, put=put,
                           set_media=set_media, policies=policies, chat=chat,
                           idp=request.param)


# --------------------------------------------------------------------------- #
# The live case: a masked name is "*****", with nothing of the name kept
# --------------------------------------------------------------------------- #
LIVE = "Hello I am Orkun"


def test_live_case_name_mask_sends_five_asterisks(env):
    env.set_media("NAME", text="MASK")
    body = env.chat(LIVE, [("NAME", 11, 16, 0.9)])
    assert body["was_blocked"] is False
    assert env.bedrock.prompts[-1] == "Hello I am *****"
    assert "O*" not in env.bedrock.prompts[-1]


def test_live_case_first_name_split_detection_is_masked_the_same(env):
    env.set_media("NAME", text="MASK")
    env.chat(LIVE, [("FIRST_NAME", 11, 16, 0.6)])
    assert env.bedrock.prompts[-1] == "Hello I am *****"


def test_live_case_full_name_merged_from_parts_is_one_fixed_mask(env):
    env.set_media("NAME", text="MASK")
    env.chat("Hello I am Orkun Tor", [("FIRST_NAME", 11, 16, 0.6), ("LAST_NAME", 17, 20, 0.6)])
    assert env.bedrock.prompts[-1] == "Hello I am *****"


def test_document_text_name_mask_is_five_asterisks(env):
    env.set_media("NAME", text="MASK")
    text = "Hasta: Orkun"
    out, mappings, _ = app_module._apply_text_policies(
        text, [{"type": "FIRST_NAME", "text": "Orkun", "start": 7, "end": 12}])
    assert out == "Hasta: *****" and mappings == []


# --------------------------------------------------------------------------- #
# PUT validation per medium
# --------------------------------------------------------------------------- #
def test_put_text_blur_is_422_and_names_the_value(env):
    resp = env.put("NAME", {"text_action": "BLUR"})
    assert resp.status_code == 422
    assert "BLUR" in resp.json()["detail"]


@pytest.mark.parametrize("value", ["BOX", "blur", "PSEUDO", ""])
def test_put_text_non_text_action_is_422(env, value):
    assert env.put("EMAIL", {"text_action": value}).status_code == 422


@pytest.mark.parametrize("value", ["MASK", "BLOCK", "TOKENIZE", "NUKE"])
def test_put_image_non_image_action_is_422(env, value):
    resp = env.put("NAME", {"image_action": value})
    assert resp.status_code == 422
    assert value in resp.json()["detail"]


@pytest.mark.parametrize("value", ["MASK", "BLOCK", "TOKENIZE", "IGNORE", "BLUR"])
@pytest.mark.parametrize("etype", ["FACE", "PHOTO", "SIGNATURE", "BIOMETRIC"])
def test_put_visual_only_type_with_any_text_action_is_422(env, etype, value):
    resp = env.put(etype, {"text_action": value, "image_action": "BLUR"})
    assert resp.status_code == 422
    assert "no text setting" in resp.json()["detail"]


def test_put_legacy_action_together_with_a_medium_is_422(env):
    assert env.put("EMAIL", {"action": "MASK", "text_action": "MASK"}).status_code == 422


def test_put_requires_admin_in_both_idp_modes(env):
    assert env.put("EMAIL", {"text_action": "MASK"}, token=USER).status_code == 403


def test_put_stores_both_media_and_get_reports_them(env):
    body = env.set_media("EMAIL", text="MASK", image="BLUR")
    assert (body["text_action"], body["image_action"]) == ("MASK", "BLUR")
    row = env.policies()["EMAIL"]
    assert (row["text_action"], row["image_action"], row["media"]) == \
        ("MASK", "BLUR", ["text", "image"])
    # A medium left out keeps its stored value.
    env.set_media("EMAIL", image="IGNORE")
    row = env.policies()["EMAIL"]
    assert (row["text_action"], row["image_action"]) == ("MASK", "IGNORE")


def test_put_accepts_the_console_label_for_tokenize(env):
    assert env.set_media("EMAIL", text="pseudonymize")["text_action"] == "TOKENIZE"


def test_legacy_action_is_mapped_with_the_migration_rule_and_warns(env, caplog):
    with caplog.at_level(logging.WARNING, logger="pii_firewall.orchestrator"):
        resp = env.put("NAME", {"action": "BLUR"})
    assert resp.status_code == 200, resp.text
    assert (resp.json()["text_action"], resp.json()["image_action"]) == ("MASK", "BLUR")
    assert any("deprecated 'action' field" in r.getMessage() for r in caplog.records)
    resp = env.put("CITY", {"action": "TOKENIZE"})
    assert (resp.json()["text_action"], resp.json()["image_action"]) == ("TOKENIZE", "BOX")
    resp = env.put("FACE", {"action": "IGNORE"})
    assert (resp.json()["text_action"], resp.json()["image_action"]) == (None, "IGNORE")


def test_a_policy_put_bumps_the_cache_version(env):
    before = (env.rules.get_cache_settings() or {"version": 0})["version"]
    env.set_media("EMAIL", image="BLUR")
    middle = env.rules.get_cache_settings()["version"]
    env.set_media("EMAIL", text="MASK")
    after = env.rules.get_cache_settings()["version"]
    assert before < middle < after


def test_put_500s_when_the_image_write_does_not_take(env, monkeypatch):
    monkeypatch.setattr(env.rules, "get_image_action", lambda *a, **k: Action.IGNORE)
    resp = env.put("EMAIL", {"image_action": "BLUR"})
    assert resp.status_code == 500
    assert "image" in resp.json()["detail"]


# --------------------------------------------------------------------------- #
# GET /admin/policies and /admin/policy-options
# --------------------------------------------------------------------------- #
def test_get_reports_media_defaults_and_no_text_blur_anywhere(env):
    rows = env.policies()
    for etype, row in rows.items():
        assert row["image_action"] in ep.IMAGE_ACTIONS, etype
        assert row["text_action"] != "BLUR", etype
        if etype in ep.VISUAL_ONLY_TYPES:
            assert row["media"] == ["image"] and row["text_action"] is None
            assert row["default_image_action"] == ("BOX" if etype == "STAMP" else "BLUR")
        else:
            assert row["media"] == ["text", "image"]
            assert row["text_action"] in ("BLOCK", "MASK", "TOKENIZE", "IGNORE")
    assert rows["COUNTRY"]["default_image_action"] == "IGNORE"
    assert rows["TC_KIMLIK"]["default_image_action"] == "BOX"


def test_get_lists_one_name_row_and_no_inheritance_fields(env):
    env.set_media("NAME", text="BLOCK", image="BLUR")
    rows = env.policies()
    assert not {"FIRST_NAME", "MIDDLE_NAME", "LAST_NAME"} & set(rows)
    assert (rows["NAME"]["text_action"], rows["NAME"]["image_action"]) == ("BLOCK", "BLUR")
    for row in rows.values():
        assert not {"governed_by", "effective_text_action", "effective_image_action",
                    "effective_action"} & set(row)


def test_policy_options_list_each_medium_separately(env):
    body = env.client.get("/admin/policy-options",
                          headers={"Authorization": f"Bearer {ADMIN}"}).json()
    assert body["text_actions"] == ["BLOCK", "MASK", "TOKENIZE", "IGNORE"]
    assert body["image_actions"] == ["BOX", "BLUR", "IGNORE"]


# --------------------------------------------------------------------------- #
# Resolution: the image path reads image_action only, the text path text only
# --------------------------------------------------------------------------- #
def test_image_resolver_reads_the_image_action(env):
    env.set_media("NAME", image="BLUR")
    assert app_module._build_image_policy_resolver()("NAME") == "blur"
    env.set_media("NAME", image="IGNORE")
    assert app_module._build_image_policy_resolver()("NAME") == "skip"


def test_image_resolver_name_parts_use_the_name_image_action(env):
    for action, treatment in (("BOX", "box"), ("BLUR", "blur"), ("IGNORE", "skip")):
        env.set_media("NAME", image=action)
        resolve = app_module._build_image_policy_resolver()
        for label in ("NAME", "FIRST_NAME", "LAST_NAME", "MIDDLE_NAME", "SURNAME"):
            assert resolve(label) == treatment, (action, label)


def test_image_resolver_face_defaults_to_blur_and_unknown_to_box(env):
    resolve = app_module._build_image_policy_resolver()
    assert resolve("FACE") == "blur"
    assert resolve("PORTRAIT") == "blur"
    assert resolve("SOMETHING_NEW") == "box"


def test_image_resolver_ignores_the_text_action(env):
    env.set_media("TC_KIMLIK", text="IGNORE", image="BOX")
    assert app_module._build_image_policy_resolver()("TC_KIMLIK") == "box"


def test_vlm_span_of_a_text_type_uses_that_types_image_action(env):
    env.set_media("PHONE", text="TOKENIZE", image="BLUR")
    assert app_module._build_image_policy_resolver()("PHONE_NUMBER") == "blur"


def test_text_resolver_ignores_the_image_action(env):
    env.set_media("NAME", text="TOKENIZE", image="IGNORE")
    body = env.chat(LIVE, [("NAME", 11, 16, 0.9)])
    prompt = env.bedrock.prompts[-1]
    assert "Orkun" not in prompt
    assert _TOKEN.search(prompt).group(1) == "NAME"
    assert body["pii_detected"][0]["action"] == "tokenize"


def test_name_parts_resolve_to_name_per_medium(env):
    env.set_media("NAME", text="BLOCK", image="IGNORE")
    assert app_module._resolve_action("FIRST_NAME") == Action.BLOCK
    assert app_module._resolve_image_action("FIRST_NAME") == Action.IGNORE


# --------------------------------------------------------------------------- #
# Migration: memory backend
# --------------------------------------------------------------------------- #
def _legacy_memory_backend():
    backend = _MemoryRulesBackend()
    # Rows stored the older way: one action, no image action.
    for etype, action in (("NAME", "BLUR"), ("EMAIL", "TOKENIZE"), ("CITY", "IGNORE"),
                          ("TC_KIMLIK", "BLOCK"), ("FACE", "BLUR"), ("PORTRAIT", "BLOCK"),
                          ("ADDRESS", "MASK")):
        backend.add_rule(etype, None, action, None, True, False, None)
    backend.add_custom_pattern("NAME", "Zeynep", "BLUR", None, "legacy", True)
    return backend


def test_memory_migration_maps_every_row_and_is_idempotent():
    backend = _legacy_memory_backend()
    client = RulesDBClient(backend=backend)
    assert client.migrate_media_actions() == 8
    rows = {r["entity_type"]: (r["action"], r["image_action"]) for r in client.list_rules()}
    assert rows == {
        "NAME": ("MASK", "BLUR"),
        "EMAIL": ("TOKENIZE", "BOX"),
        "CITY": ("IGNORE", "IGNORE"),
        "TC_KIMLIK": ("BLOCK", "BOX"),
        "FACE": (None, "BLUR"),
        "PORTRAIT": (None, "BOX"),
        "ADDRESS": ("MASK", "BOX"),
    }
    assert client.list_custom_patterns_admin()[0]["action"] == "MASK"
    assert client.migrate_media_actions() == 0                    # second run: no-op
    assert {r["entity_type"]: (r["action"], r["image_action"])
            for r in client.list_rules()} == rows


def test_memory_ensure_schema_runs_the_migration():
    backend = _legacy_memory_backend()
    RulesDBClient(backend=backend).ensure_schema()
    assert backend.get_action("NAME", None) == ("MASK", True)
    assert backend.get_image_action("NAME", None) == ("BLUR", "MASK", True)


def test_unmigrated_rows_are_read_safely_per_medium():
    """Before the migration reaches a row, reads already apply the same rule."""
    backend = _MemoryRulesBackend()
    backend.add_rule("NAME", None, "BLUR", None, True, False, None)
    backend.add_rule("EMAIL", None, "TOKENIZE", None, True, False, None)
    client = RulesDBClient(backend=backend)
    assert client.get_action("NAME") == Action.MASK
    assert client.get_image_action("NAME") == Action.BLUR
    assert client.get_image_action("EMAIL") == Action.BOX
    assert client.get_image_action("UNKNOWN_TYPE") == Action.BOX


def test_migration_rule_function():
    m = models.migrate_rule_media
    assert m("NAME", "BLUR", None) == ("MASK", "BLUR")
    assert m("NAME", "TOKENIZE", None) == ("TOKENIZE", "BOX")
    assert m("CITY", "IGNORE", None) == ("IGNORE", "IGNORE")
    assert m("X", "ALLOW", None) == ("ALLOW", "IGNORE")
    assert m("FACE", "BLUR", None) == (None, "BLUR")
    assert m("SIGNATURE", None, "BLUR") == (None, "BLUR")
    # An admin's later choice is never overwritten.
    assert m("CITY", "IGNORE", "BOX") == ("IGNORE", "BOX")
    assert m("EMAIL", "MASK", "BLUR") == ("MASK", "BLUR")


# --------------------------------------------------------------------------- #
# Migration and bootstrap: PostgreSQL code path (recording fake connection)
# --------------------------------------------------------------------------- #
class _FakeRulesTable:
    """Just enough of PostgreSQL for the migration: a ``rules`` table in memory."""

    def __init__(self, rows):
        self.rows = {r[0]: list(r) for r in rows}
        self.calls = []
        self.commits = 0

    def cursor(self):
        return _FakeCursor(self)

    def commit(self):
        self.commits += 1

    def rollback(self):
        pass


class _FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self.rowcount = 0
        self._result = []

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def execute(self, sql, params=None):
        self.conn.calls.append((sql, params))
        self.rowcount = 0
        if sql.startswith("SELECT id, entity_type, action, image_action FROM rules"):
            self._result = [tuple(r) for r in self.conn.rows.values()]
        elif sql.startswith("UPDATE rules SET action = %s, image_action = %s WHERE id = %s"):
            action, image, rule_id = params
            self.conn.rows[rule_id][2:4] = [action, image]
            self.rowcount = 1

    def fetchall(self):
        return self._result

    def fetchone(self):
        return (1,)


def _fake_pg(conn):
    backend = _PostgresRulesBackend("postgres:///unused")

    @contextmanager
    def _connection():
        yield conn

    backend._connection = _connection
    return backend


def test_postgres_migration_is_literal_bound_and_idempotent():
    conn = _FakeRulesTable([
        (1, "NAME", "BLUR", None),
        (2, "EMAIL", "TOKENIZE", None),
        (3, "CITY", "IGNORE", None),
        (4, "FACE", "BLUR", None),
        (5, "TC_KIMLIK", "BLOCK", "BOX"),       # already migrated
    ])
    pg = _fake_pg(conn)
    assert pg.migrate_media_actions() == 4
    assert conn.rows[1][2:] == ["MASK", "BLUR"]
    assert conn.rows[2][2:] == ["TOKENIZE", "BOX"]
    assert conn.rows[3][2:] == ["IGNORE", "IGNORE"]
    assert conn.rows[4][2:] == [None, "BLUR"]
    assert conn.rows[5][2:] == ["BLOCK", "BOX"]
    for sql, params in conn.calls:
        assert type(sql) is str
        for value in params or ():
            if isinstance(value, str):
                assert f"'{value}'" not in sql, sql        # values are bound, not inlined
    text = " ".join(sql for sql, _ in conn.calls)
    assert "UPDATE custom_patterns SET action = %s WHERE upper(action) = %s;" in text
    assert "UPDATE feedback_rules SET action = %s WHERE upper(action) = %s;" in text

    conn.calls.clear()
    assert pg.migrate_media_actions() == 0                    # second run: no-op
    assert not any(sql.startswith("UPDATE rules") for sql, _ in conn.calls)


def test_fresh_database_bootstrap_creates_image_action():
    statements = models.basic_ddl_statements()
    create = next(s for s in statements if s.startswith("CREATE TABLE IF NOT EXISTS rules "))
    assert "image_action      TEXT" in create
    assert "action            TEXT DEFAULT 'TOKENIZE'," in create          # nullable
    assert "ALTER TABLE rules ADD COLUMN IF NOT EXISTS image_action TEXT;" in statements
    assert "ALTER TABLE rules ALTER COLUMN action DROP NOT NULL;" in statements
    # The ALTERs run after CREATE TABLE, so a live table gains the column too.
    assert statements.index(create) < statements.index(
        "ALTER TABLE rules ADD COLUMN IF NOT EXISTS image_action TEXT;")
    assert "image_action" in models.create_all_sql()


def test_postgres_ensure_basic_schema_runs_ddl_then_the_migration():
    conn = _FakeRulesTable([(1, "NAME", "BLUR", None)])
    pg = _fake_pg(conn)
    pg.ensure_basic_schema()
    executed = [sql for sql, _ in conn.calls]
    alter = executed.index("ALTER TABLE rules ADD COLUMN IF NOT EXISTS image_action TEXT;")
    select = executed.index("SELECT id, entity_type, action, image_action FROM rules;")
    assert alter < select
    assert conn.rows[1][2:] == ["MASK", "BLUR"]


def test_postgres_rule_reads_and_writes_carry_image_action():
    conn = _FakeRulesTable([])
    pg = _fake_pg(conn)
    conn.cursor = lambda: _RowCursor(conn, (7,))
    assert pg.add_rule("NAME", None, "MASK", None, True, False, "BLUR") == 7
    conn.cursor = lambda: _RowCursor(conn, ("BLUR", "MASK", True))
    assert pg.get_image_action("NAME", None) == ("BLUR", "MASK", True)
    insert, params = conn.calls[0]
    assert "image_action = EXCLUDED.image_action" in insert
    assert "source = EXCLUDED.source" in insert
    assert params[6:] == ("BLUR", None)          # image_action, source


class _RowCursor(_FakeCursor):
    def __init__(self, conn, row):
        super().__init__(conn)
        self._row = row

    def fetchone(self):
        return self._row


# --------------------------------------------------------------------------- #
# Admin console (static checks on the page)
# --------------------------------------------------------------------------- #
def _js_array(html, name):
    match = re.search(rf"const {name} = \[([^\]]*)\];", html)
    assert match, name
    return re.findall(r"'([A-Z_]+)'", match.group(1))


def test_ui_text_column_offers_no_blur_and_image_column_no_text_actions():
    html = ADMIN_UI.read_text(encoding="utf-8")
    text_actions = _js_array(html, "TEXT_ACTIONS")
    image_actions = _js_array(html, "IMAGE_ACTIONS")
    assert text_actions == ["BLOCK", "MASK", "TOKENIZE", "IGNORE"]
    assert image_actions == ["BOX", "BLUR", "IGNORE"]
    text_labels = re.search(r"const TEXT_LABEL = \{([^}]*)\}", html).group(1)
    assert "BLUR" not in text_labels and "Blur" not in text_labels
    assert "Pseudonymize" in text_labels
    assert "Black box" in re.search(r"const IMAGE_LABEL = \{([^}]*)\}", html).group(1)
    # The text dropdown is built from the text vocabulary only.
    assert "actionSelect(p, 'text_action', textActions, TEXT_LABEL" in html
    assert "actionSelect(p, 'image_action', imageActions, IMAGE_LABEL" in html


def test_ui_has_two_columns_the_dash_for_visual_types_and_the_help_line():
    html = ADMIN_UI.read_text(encoding="utf-8")
    assert '<th style="width:150px">Text</th>' in html
    assert '<th style="width:150px">Image</th>' in html
    assert "Image only: no text setting' }, '—')" in html
    assert ("Black box is the safe choice for text in images; blurred text can "
            "sometimes be recovered.") in html
    # One Name row, so there is no inheritance note any more.
    assert "Also governed by Name" not in html


def test_ui_audit_filter_lists_only_real_actions():
    html = ADMIN_UI.read_text(encoding="utf-8")
    block = re.search(r'<select id="aAction">(.*?)</select>', html, re.S).group(1)
    values = re.findall(r'<option value="([A-Z_]*)"', block)
    assert "REDACT" not in values and "BLUR" not in values and "IGNORE" not in values
    assert {"BLOCK", "MASK", "TOKENIZE", "ALLOW", "CACHE_HIT", "RULE_CREATED"} <= set(values)
    alerts = re.search(r'<select id="fAction">(.*?)</select>', html, re.S).group(1)
    assert "REDACT" not in alerts and '"FLAG"' not in alerts


def test_semantic_rules_reject_image_only_actions():
    from orchestrator.semantic_rules import SemanticRuleEngine

    for action in ("BLUR", "BOX"):
        with pytest.raises(ValueError):
            SemanticRuleEngine._normalize_action(action)
    assert SemanticRuleEngine._normalize_action("mask") == "MASK"
