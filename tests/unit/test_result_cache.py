# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The detection + response cache.

/chat runs against the in-memory RulesDB backend (same API as PostgreSQL) with a
ResultCache that accepts it (``require_persistent=False``), a fake GLiNER detector
and a fake Bedrock that count their calls, the real tokenizer, and the Vault token
map behind FakeVaultServer. Authentication goes through the real middleware with a
stand-in authenticator, in both identity-provider modes (Cognito
``cognito:groups`` / Keycloak ``groups``), so the user subject is the token's ``sub``.
"""
from __future__ import annotations

import json
import logging
import secrets
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import orchestrator.app as app_module
from orchestrator.bedrock_client import GuardrailInterventionError
from orchestrator.result_cache import CACHE_HIT, ResultCache, spans_only
from orchestrator.token_vault import VaultTokenVault
from orchestrator.tokenizer import PIITokenizer
from rulesdb import models
from rulesdb.client import RulesDBClient, _MemoryRulesBackend, _PostgresRulesBackend
from sessionsdb import SessionStore
from sessionsdb.client import _MemorySessionsBackend
from vault_test_support import FakeVaultServer, make_client

EMAIL = "ayse.yilmaz@example.com"
NAME = "Ayşe Yılmaz"
MESSAGE = f"Please write to {NAME} at {EMAIL} about the invoice."

ALICE = secrets.token_urlsafe(16)
BOB = secrets.token_urlsafe(16)
ADMIN = secrets.token_urlsafe(16)

IDP_MODES = {
    "cognito": "cognito:groups",
    "keycloak": "groups",
}


class _Auth:
    issuer = "https://idp.example.test"

    def __init__(self, groups_claim: str):
        self.claims = {
            ALICE: {"sub": "alice-sub", "email": "alice@example.test", groups_claim: []},
            BOB: {"sub": "bob-sub", "email": "bob@example.test", groups_claim: []},
            ADMIN: {"sub": "admin-sub", "email": "admin@example.test",
                    groups_claim: ["pii-firewall-admins"]},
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


class _CountingDetector:
    def __init__(self):
        self.calls = 0
        # What serves on the PII-Detection host (part of the cache key).
        self.model_id = "urchade/gliner_multi_pii-v1"
        self.runtime = "onnx-fp32"

    def detect(self, text):
        self.calls += 1
        out = []
        for etype, value in (("NAME", NAME), ("EMAIL", EMAIL)):
            start = text.find(value)
            if start >= 0:
                out.append({"type": etype, "text": value, "start": start,
                            "end": start + len(value), "score": 0.93, "raw_type": etype.lower()})
        return out


class _CountingBedrock:
    model_id = "eu.anthropic.claude-opus-4-8"
    system_policy = "layer 3 policy"
    default_guardrail_id = "gr-test"
    default_guardrail_version = "1"
    max_tokens = 1024

    def __init__(self):
        self.calls = 0
        self.reply = None  # callable(prompt) -> str, or an exception to raise

    def invoke(self, prompt, system_prompt=None, history=None, **_):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        if callable(self.reply):
            return self.reply(prompt)
        return f"Noted: {prompt}"


@pytest.fixture(params=sorted(IDP_MODES))
def env(request, monkeypatch):
    groups_claim = IDP_MODES[request.param]
    for var in ("RULESDB_URL", "VECTORDB_URL", "SESSIONSDB_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(app_module, "authenticator", _Auth(groups_claim))
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module.settings, "chat_system_prompt", None)
    monkeypatch.setattr(app_module.settings, "admin_group", "pii-firewall-admins")
    monkeypatch.setattr(app_module.settings, "groups_claim", groups_claim)

    clock = SimpleNamespace(now=1_000_000.0)
    backend = _MemoryRulesBackend(clock=lambda: clock.now)
    rules = RulesDBClient(backend=backend)
    for etype in ("NAME", "EMAIL"):
        rules.add_rule(etype, action=models.Action.TOKENIZE)
    monkeypatch.setattr(app_module, "rulesdb", rules)
    monkeypatch.setattr(app_module, "layer1_rules",
                        app_module.Layer1RuleEngine(rules.load_layer1_rules))
    monkeypatch.setattr(app_module, "session_store",
                        SessionStore(backend=_MemorySessionsBackend()))
    monkeypatch.setattr(app_module, "tokenizer", PIITokenizer(secret_key=secrets.token_bytes(32)))
    server = FakeVaultServer()
    monkeypatch.setattr(app_module, "token_vault", VaultTokenVault(make_client(server)))
    bedrock = _CountingBedrock()
    monkeypatch.setattr(app_module, "bedrock", bedrock)
    detector = _CountingDetector()
    monkeypatch.setattr(app_module, "detector", detector)
    cache = ResultCache(lambda: app_module.rulesdb, secrets.token_bytes(32),
                        require_persistent=False, settings_ttl=0.0, retry_after=0.0)
    monkeypatch.setattr(app_module, "result_cache", cache)
    client = TestClient(app_module.app, follow_redirects=False)
    return SimpleNamespace(client=client, backend=backend, rules=rules, bedrock=bedrock,
                           detector=detector, cache=cache, clock=clock, server=server,
                           idp=request.param)


def _h(who):
    return {"Authorization": f"Bearer {who}"}


def _new_session(env, who=ALICE):
    resp = env.client.post("/sessions", headers=_h(who))
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


def _chat(env, who=ALICE, message=MESSAGE, session_id=None):
    sid = session_id or _new_session(env, who)
    return env.client.post("/chat", headers=_h(who),
                           json={"message": message, "session_id": sid})


def _audit_actions(env):
    return [e.action for e in env.backend._audit]


def _stored_rows(env):
    return {kind: dict(rows) for kind, rows in env.backend._cache.items()}


# --------------------------------------------------------------------------- #
# Hits
# --------------------------------------------------------------------------- #
def test_a_hit_skips_bedrock_and_the_detector_and_is_rehydrated(env):
    first = _chat(env)
    assert first.status_code == 200, first.text
    second = _chat(env)  # same user, new session: same (empty) history
    assert second.status_code == 200, second.text
    assert env.bedrock.calls == 1 and env.detector.calls == 1
    body = second.json()
    # The cached reply is tokenized; this response shows the real values again.
    assert EMAIL in body["response"] and NAME in body["response"]
    assert body["response"] == first.json()["response"]
    assert {d["type"] for d in body["pii_detected"]} == {"NAME", "EMAIL"}
    assert _audit_actions(env).count(CACHE_HIT) == 2  # detection + response
    # The second session's own mappings were written to Vault before the hit.
    sid_paths = {k.split("/")[2] for k in env.server.kv if k.startswith("pii-firewall/tokens/")}
    assert len(sid_paths) == 2


def test_a_token_without_a_vault_mapping_stays_a_token_on_a_hit(env):
    stray = "<PII:EMAIL:00000000deadbeef>"
    env.bedrock.reply = lambda prompt: f"See {stray} and {prompt}"
    _chat(env)
    hit = _chat(env)
    assert env.bedrock.calls == 1
    assert stray in hit.json()["response"]
    assert EMAIL in hit.json()["response"]


def test_users_never_share_an_entry(env):
    assert _chat(env, ALICE).status_code == 200
    assert _chat(env, BOB).status_code == 200
    assert env.bedrock.calls == 2 and env.detector.calls == 2
    assert CACHE_HIT not in _audit_actions(env)


def test_a_different_history_is_a_different_request(env):
    sid = _new_session(env)
    _chat(env, session_id=sid)
    _chat(env, session_id=sid)  # second turn replays the first: new response key
    assert env.bedrock.calls == 2
    assert env.detector.calls == 1  # the detection key does not include history


# --------------------------------------------------------------------------- #
# Invalidation
# --------------------------------------------------------------------------- #
def test_a_policy_change_invalidates_even_with_the_same_action(env):
    _chat(env)
    resp = env.client.put("/admin/policies/EMAIL", headers=_h(ADMIN),
                          json={"action": "TOKENIZE", "enabled": True})
    assert resp.status_code == 200, resp.text
    _chat(env)
    assert env.bedrock.calls == 2 and env.detector.calls == 2


def test_every_rule_and_review_change_bumps_the_version(env):
    def version():
        return env.backend.get_cache_settings()["version"]

    item = env.rules.add_review_item(layer="L2", source="INPUT", entity_type="EMAIL",
                                     matched_text=EMAIL, context_excerpt=None,
                                     session_id=None, user_sub="alice-sub")
    before = version() if env.backend.get_cache_settings() else 0
    resp = env.client.post(f"/admin/review-queue/{item}/approve", headers=_h(ADMIN),
                           json={"kind": "literal"})
    assert resp.status_code == 200, resp.text
    assert version() == before + 1
    pattern_id = resp.json()["pattern_id"]
    assert env.client.delete(f"/admin/custom-patterns/{pattern_id}",
                             headers=_h(ADMIN)).status_code == 200
    assert version() == before + 2

    item2 = env.rules.add_review_item(layer="L3", source="INPUT", entity_type="EMAIL",
                                      matched_text=EMAIL, context_excerpt=None,
                                      session_id=None, user_sub="alice-sub")
    resp = env.client.post(f"/admin/review-queue/{item2}/allowlist", headers=_h(ADMIN))
    assert resp.status_code == 200, resp.text
    assert version() == before + 3
    entry = resp.json()["allowlist_id"]
    assert env.client.delete(f"/admin/allowlist/{entry}", headers=_h(ADMIN)).status_code == 200
    assert version() == before + 4


def test_an_allowlist_change_is_seen_by_the_next_detection(env):
    _chat(env)
    item = env.rules.add_review_item(layer="L2", source="INPUT", entity_type="EMAIL",
                                     matched_text=EMAIL, context_excerpt=None,
                                     session_id=None, user_sub="alice-sub")
    env.client.post(f"/admin/review-queue/{item}/allowlist", headers=_h(ADMIN))
    body = _chat(env).json()
    assert env.detector.calls == 2
    assert {d["type"] for d in body["pii_detected"]} == {"NAME"}


def test_a_failed_invalidation_keeps_the_cache_off_until_it_succeeds(env, monkeypatch):
    _chat(env)
    real_bump = env.backend.bump_cache_version

    def failing(updated_by):
        raise RuntimeError("db down")

    monkeypatch.setattr(env.backend, "bump_cache_version", failing)
    env.cache.invalidate("test")
    _chat(env)
    assert env.bedrock.calls == 2  # not served from the now-stale entry
    monkeypatch.setattr(env.backend, "bump_cache_version", real_bump)
    _chat(env)  # the pending bump runs first; still a miss (new version)
    _chat(env)  # now a hit
    assert env.bedrock.calls == 3


# --------------------------------------------------------------------------- #
# Never cached
# --------------------------------------------------------------------------- #
def test_a_layer1_block_stores_no_response(env):
    env.rules.add_rule("EMAIL", action=models.Action.BLOCK)
    assert _chat(env).json()["was_blocked"] is True
    assert not _stored_rows(env)["response"]
    assert env.bedrock.calls == 0


def test_a_layer2_block_is_never_stored(env):
    env.bedrock.reply = GuardrailInterventionError("blocked", source="INPUT", assessments=[])
    assert _chat(env).json()["was_blocked"] is True
    assert not _stored_rows(env)["response"]
    _chat(env)
    assert env.bedrock.calls == 2


def test_a_layer3_refusal_is_never_stored(env):
    env.bedrock.reply = lambda prompt: app_module._LAYER3_REFUSAL_SENTINEL
    assert _chat(env).json()["was_blocked"] is True
    assert not _stored_rows(env)["response"]
    _chat(env)
    assert env.bedrock.calls == 2


def test_a_reply_whose_tokens_could_not_be_stored_is_never_cached(env):
    env.server.fail_writes = True
    assert _chat(env).status_code == 503
    assert not _stored_rows(env)["response"]
    env.server.fail_writes = False
    # No session (opaque id): the tokens have no Vault home, so no response cache.
    resp = env.client.post("/chat", headers=_h(ALICE),
                           json={"message": MESSAGE, "session_id": "opaque-client-id"})
    assert resp.status_code == 200, resp.text
    assert not _stored_rows(env)["response"]


def test_stored_rows_hold_no_raw_values(env):
    _chat(env)
    _chat(env, BOB)
    rows = _stored_rows(env)
    assert rows["detection"] and rows["response"]
    dump = json.dumps({k: list(v.items()) for k, v in rows.items()}, ensure_ascii=False)
    for raw in (EMAIL, NAME, "ayse", "Yılmaz", "alice-sub", "bob-sub"):
        assert raw not in dump, raw
    for value, _expiry in rows["response"].values():
        assert "<PII:EMAIL:" in value and "<PII:NAME:" in value
    for value, _expiry in rows["detection"].values():
        spans = json.loads(value)
        assert {tuple(sorted(s)) for s in spans} <= {
            ("end", "raw_type", "score", "start", "type")}


def test_spans_only_refuses_entities_it_cannot_store_without_text():
    text = "call 0532"
    assert spans_only(text, [{"type": "PHONE", "text": "0532"}]) is None
    assert spans_only(text, [{"type": "a b'c", "start": 5, "end": 9}]) is None
    out = spans_only(text, [{"type": "PHONE", "start": 5, "end": 9, "raw_type": text,
                             "name_parts": ["FIRST_NAME"]}])
    # Only the listed fields are stored; the older "name_parts" label is not.
    assert out == [{"start": 5, "end": 9, "type": "PHONE", "raw_type": "call 0532"}]


# --------------------------------------------------------------------------- #
# TTL, toggle, clear
# --------------------------------------------------------------------------- #
def test_entries_expire_after_the_ttl(env):
    assert env.cache.ttl_seconds == 24 * 3600
    _chat(env)
    env.clock.now += 24 * 3600 - 5
    _chat(env)
    assert env.bedrock.calls == 1
    env.clock.now += 10
    _chat(env)
    assert env.bedrock.calls == 2


def test_the_toggle_defaults_on_and_off_means_no_cache(env):
    status = env.client.get("/admin/cache", headers=_h(ADMIN)).json()
    assert status["enabled"] is True and status["available"] is True
    assert status["ttl_seconds"] == 24 * 3600
    resp = env.client.put("/admin/cache", headers=_h(ADMIN), json={"enabled": False})
    assert resp.status_code == 200 and resp.json()["enabled"] is False
    _chat(env)
    _chat(env)
    assert env.bedrock.calls == 2 and env.detector.calls == 2
    assert not any(_stored_rows(env).values())
    env.client.put("/admin/cache", headers=_h(ADMIN), json={"enabled": True})
    _chat(env)
    _chat(env)
    assert env.bedrock.calls == 3


def test_clear_removes_every_entry(env):
    _chat(env)
    resp = env.client.post("/admin/cache/clear", headers=_h(ADMIN))
    assert resp.status_code == 200, resp.text
    assert resp.json()["cleared"] == 2
    assert resp.json()["entries"] == {"detection": 0, "response": 0}
    _chat(env)
    assert env.bedrock.calls == 2
    assert "CACHE_CLEARED" in _audit_actions(env)


@pytest.mark.parametrize("method, path, body", [
    ("GET", "/admin/cache", None),
    ("PUT", "/admin/cache", {"enabled": False}),
    ("POST", "/admin/cache/clear", None),
])
def test_cache_admin_is_403_for_a_non_admin(env, method, path, body):
    resp = env.client.request(method, path, headers=_h(ALICE), json=body)
    assert resp.status_code == 403
    assert env.client.request(method, path, headers=_h(ADMIN), json=body).status_code == 200


# --------------------------------------------------------------------------- #
# Database down -> cache off
# --------------------------------------------------------------------------- #
def test_database_down_means_cache_off_logged_once(env, monkeypatch, caplog):
    def down(*_a, **_k):
        raise ConnectionError("rules db unreachable")

    for name in ("get_cache_settings", "cache_get", "cache_put"):
        monkeypatch.setattr(env.backend, name, down)
    with caplog.at_level(logging.WARNING, logger="pii_firewall.result_cache"):
        for _ in range(3):
            assert _chat(env).status_code == 200
    assert env.bedrock.calls == 3
    warnings = [r for r in caplog.records if "Result cache unavailable" in r.getMessage()]
    assert len(warnings) == 1
    assert env.client.get("/admin/cache", headers=_h(ADMIN)).json()["available"] is False
    assert env.client.put("/admin/cache", headers=_h(ADMIN),
                          json={"enabled": True}).status_code == 200


def test_a_store_failure_never_fails_the_request(env, monkeypatch):
    def down(*_a, **_k):
        raise ConnectionError("rules db unreachable")

    monkeypatch.setattr(env.backend, "cache_put", down)
    assert _chat(env).status_code == 200
    assert _chat(env).status_code == 200


def test_without_a_persistent_db_the_production_cache_is_off():
    cache = ResultCache(lambda: RulesDBClient(), secrets.token_bytes(32))
    assert cache.status()["available"] is False
    assert cache.lookup_response("sub", {"prompt": "x"}) is None
    assert app_module.result_cache._require_persistent is True


# --------------------------------------------------------------------------- #
# Schema + PostgreSQL statements
# --------------------------------------------------------------------------- #
def test_the_schema_bootstrap_creates_the_cache_tables():
    sql = models.create_all_sql()
    for table in ("detection_cache", "response_cache", "cache_settings"):
        assert f"CREATE TABLE IF NOT EXISTS {table} " in sql
    assert "enabled     BOOLEAN NOT NULL DEFAULT TRUE" in sql


class _Cursor:
    def __init__(self, conn):
        self.conn = conn
        self.rowcount = 1

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def execute(self, sql, params=None):
        self.conn.calls.append((sql, params))

    def fetchone(self):
        return self.conn.row


class _Conn:
    def __init__(self, row=None):
        self.calls = []
        self.row = row

    def cursor(self):
        return _Cursor(self)


def _pg(conn):
    backend = _PostgresRulesBackend("postgres:///unused")

    @contextmanager
    def _connection():
        yield conn

    backend._connection = _connection
    return backend


def test_postgres_cache_statements_are_literal_and_bound():
    conn = _Conn(row=(3,))
    pg = _pg(conn)
    pg.cache_put("detection", "k1", [{"start": 0, "end": 4, "type": "EMAIL"}], 60)
    pg.cache_put("response", "k2", "<PII:EMAIL:0123456789abcdef> noted", 60)
    pg.cache_get("detection", "k1")
    pg.cache_get("response", "k2")
    pg.bump_cache_version("admin")
    pg.save_cache_enabled(False, "admin")
    pg.cache_clear()
    pg.cache_purge_expired()
    pg.cache_stats()
    conn.row = (True, 3)
    assert pg.get_cache_settings() == {"enabled": True, "version": 3}
    for sql, params in conn.calls:
        assert type(sql) is str
        for value in (params or ()):
            assert str(value) not in sql or isinstance(value, bool)
    text = " ".join(sql for sql, _ in conn.calls)
    for table in ("detection_cache", "response_cache", "cache_settings"):
        assert table in text
    assert "expires_at > now()" in text
    with pytest.raises(ValueError):
        pg.cache_get("other", "k")
    with pytest.raises(ValueError):
        pg.cache_put("other", "k", "v", 1)


def test_postgres_settings_default_when_the_row_is_absent():
    pg = _pg(_Conn(row=None))
    assert pg.get_cache_settings() is None
    cache = ResultCache(lambda: SimpleNamespace(supports_cache=True, enabled=True,
                                                get_cache_settings=lambda: None),
                        secrets.token_bytes(32))
    assert cache._state() == {"enabled": True, "version": 0}


def test_the_admin_page_has_the_toggle_and_the_clear_button():
    html = app_module._ADMIN_UI_FILE.read_text(encoding="utf-8")
    assert 'id="cacheEnabled"' in html and 'id="cacheClear"' in html
    assert "api('/admin/cache'" in html and "api('/admin/cache/clear'" in html


# --------------------------------------------------------------------------- #
# The serving runtime and model id are part of the detection key
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("attr, value", [("runtime", "torch"),
                                         ("runtime", "onnx-fp16"),
                                         ("model_id", "urchade/another-model")])
def test_a_runtime_or_model_switch_cannot_serve_old_detections(env, attr, value):
    sid = _new_session(env)
    assert _chat(env, session_id=sid).status_code == 200
    assert _chat(env, session_id=sid).status_code == 200
    assert env.detector.calls == 1          # the second turn was a detection hit
    setattr(env.detector, attr, value)
    assert _chat(env, session_id=sid).status_code == 200
    assert env.detector.calls == 2          # a different key: detected again


def test_the_fingerprint_names_runtime_and_model(env):
    import json as _json

    fp = _json.loads(app_module._detector_fingerprint())
    assert fp["runtime"] == "onnx-fp32" and fp["model_id"] == "urchade/gliner_multi_pii-v1"
