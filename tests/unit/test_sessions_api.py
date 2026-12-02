# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Endpoint + integration tests for chat-session management.

Drives the FastAPI app in-process with a fake detector + a history-recording fake
Bedrock and fresh in-memory Rules/Sessions stores, so we can assert:

  * the /sessions CRUD surface (create / list / messages / delete),
  * that /chat persists each turn and re-hydrates history for the owner while the
    STORED content stays tokenized (PII-free),
  * that multi-turn context replayed to Bedrock is tokenized (no raw PII re-sent),
  * that sessions are strictly per-user (ownership isolation), and
  * that a legacy/opaque (non-UUID) session id still works with NO persistence.

Cognito is disabled (dev posture), so the routes are reachable without a token.
Skipped cleanly when the web/runtime deps are absent.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from fastapi.testclient import TestClient

import orchestrator.app as app_module
from rulesdb.client import RulesDBClient
from sessionsdb import SessionStore
from sessionsdb.client import _MemorySessionsBackend


class _SpecDetector:
    """Fake Layer 1 detector: finds each (type, value) spec verbatim in the text."""

    def __init__(self, spec):
        self._spec = spec

    def detect(self, text):
        out = []
        for etype, value in self._spec:
            start = text.find(value)
            if start >= 0:
                out.append(
                    {"type": etype, "text": value, "start": start, "end": start + len(value)}
                )
        return out


class _HistoryBedrock:
    """Fake Bedrock: records the outbound prompt + replayed history, echoes prompt.

    Echoing means <PII:TYPE:HASH> tokens survive so the orchestrator's re-hydration
    is exercised; recording ``history`` lets us assert the multi-turn context that
    egressed is tokenized (PII-free).
    """

    def __init__(self):
        self.last_prompt = None
        self.last_history = None
        self.calls = 0

    def invoke(self, prompt, system_prompt=None, history=None, **_):
        self.last_prompt = prompt
        self.last_history = list(history or [])
        self.calls += 1
        return prompt


@pytest.fixture
def api(monkeypatch):
    for var in ("RULESDB_URL", "VECTORDB_URL", "SESSIONSDB_URL"):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setattr(app_module, "authenticator", None)  # dev mode: no auth gate
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module.settings, "chat_system_prompt", None)
    monkeypatch.setattr(app_module, "rulesdb", RulesDBClient())
    monkeypatch.setattr(app_module, "session_store", SessionStore(backend=_MemorySessionsBackend()))

    from orchestrator.tokenizer import PIITokenizer

    import os
    monkeypatch.setattr(app_module, "tokenizer", PIITokenizer(secret_key=os.environ.get("TEST_SECRET_KEY", "unit-test-secret")))
    bedrock = _HistoryBedrock()
    monkeypatch.setattr(app_module, "bedrock", bedrock)

    client = TestClient(app_module.app)

    def post_chat(message, spec=None, session_id="sess-legacy"):
        monkeypatch.setattr(app_module, "detector", _SpecDetector(spec or []))
        return client.post("/chat", json={"message": message, "session_id": session_id})

    return SimpleNamespace(client=client, bedrock=bedrock, app=app_module, post_chat=post_chat)


# --------------------------------------------------------------------------
# CRUD
# --------------------------------------------------------------------------
def test_create_and_list_sessions(api):
    assert api.client.get("/sessions").json()["total"] == 0

    created = api.client.post("/sessions")
    assert created.status_code == 201
    sid = created.json()["id"]
    uuid.UUID(sid)  # a real UUID

    listing = api.client.get("/sessions").json()
    assert listing["total"] == 1
    assert listing["sessions"][0]["id"] == sid
    assert listing["sessions"][0]["message_count"] == 0


def test_get_messages_404_for_unknown_session(api):
    assert api.client.get(f"/sessions/{uuid.uuid4()}/messages").status_code == 404


# --------------------------------------------------------------------------
# /chat persistence + re-hydration + PII-free storage
# --------------------------------------------------------------------------
def test_chat_persists_turn_and_rehydrates_history(api):
    sid = api.client.post("/sessions").json()["id"]

    resp = api.post_chat(
        "reach me at ali@example.com", [("EMAIL", "ali@example.com")], session_id=sid
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["was_blocked"] is False
    assert body["session_id"] == sid
    # Only a token egressed to the model.
    assert "ali@example.com" not in api.bedrock.last_prompt
    assert "<PII:EMAIL:" in api.bedrock.last_prompt

    # The history endpoint re-hydrates content for the authorized owner.
    msgs = api.client.get(f"/sessions/{sid}/messages").json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert "ali@example.com" in msgs[0]["content"]
    assert "<PII:EMAIL:" not in msgs[0]["content"]

    # ...but what is actually STORED is tokenized (the DB never holds raw PII),
    # and the pii_detected summary carries no raw value.
    stored = api.app.session_store.get_messages(sid)
    assert "<PII:EMAIL:" in stored[0]["content"]
    assert "ali@example.com" not in stored[0]["content"]
    assert stored[0]["pii_detected"][0]["type"] == "EMAIL"
    assert "text" not in stored[0]["pii_detected"][0]

    # The sidebar row now shows the count and a re-hydrated title preview.
    summary = api.client.get("/sessions").json()["sessions"][0]
    assert summary["message_count"] == 2
    assert "ali@example.com" in summary["title"]


def test_multi_turn_context_is_tokenized(api):
    sid = api.client.post("/sessions").json()["id"]

    api.post_chat("email ali@example.com", [("EMAIL", "ali@example.com")], session_id=sid)
    assert api.bedrock.last_history == []  # first turn has no prior context

    api.post_chat("what domain is that?", [], session_id=sid)
    hist = api.bedrock.last_history
    assert [h["role"] for h in hist] == ["user", "assistant"]
    joined = " ".join(h["content"] for h in hist)
    assert "<PII:EMAIL:" in joined         # prior turn replayed as context...
    assert "ali@example.com" not in joined  # ...and it is PII-free (tokenized)


def test_block_persists_tokenized_user_turn(api):
    sid = api.client.post("/sessions").json()["id"]
    api.app.rulesdb.add_rule("TC_KIMLIK", action="block")

    resp = api.post_chat("my id is 12345678901", [("TC_KIMLIK", "12345678901")], session_id=sid)
    assert resp.json()["was_blocked"] is True
    assert api.bedrock.calls == 0  # fail closed: nothing egressed

    # Both the (tokenized) user turn and the block notice are stored.
    stored = api.app.session_store.get_messages(sid)
    assert [m["role"] for m in stored] == ["user", "assistant"]
    assert "12345678901" not in stored[0]["content"]
    assert "<PII:TC_KIMLIK:" in stored[0]["content"]
    # The owner still sees their original value re-hydrated on read.
    msgs = api.client.get(f"/sessions/{sid}/messages").json()["messages"]
    assert "12345678901" in msgs[0]["content"]


# --------------------------------------------------------------------------
# Delete
# --------------------------------------------------------------------------
def test_delete_session_removes_history(api):
    sid = api.client.post("/sessions").json()["id"]
    api.post_chat("hello there", [], session_id=sid)

    assert api.client.delete(f"/sessions/{sid}").status_code == 200
    assert api.client.get(f"/sessions/{sid}/messages").status_code == 404
    assert api.client.get("/sessions").json()["total"] == 0


def test_delete_unknown_session_404(api):
    assert api.client.delete(f"/sessions/{uuid.uuid4()}").status_code == 404


# --------------------------------------------------------------------------
# Ownership isolation (a user only ever sees their OWN sessions)
# --------------------------------------------------------------------------
def test_sessions_are_per_user(api):
    sid = api.client.post("/sessions").json()["id"]
    api.post_chat("hello", [], session_id=sid)

    # Simulate a DIFFERENT signed-in principal via a dependency override.
    api.app.app.dependency_overrides[api.app.require_user] = lambda: "another-user"
    try:
        assert api.client.get("/sessions").json()["total"] == 0
        assert api.client.get(f"/sessions/{sid}/messages").status_code == 404
        assert api.client.delete(f"/sessions/{sid}").status_code == 404
    finally:
        api.app.app.dependency_overrides.pop(api.app.require_user, None)

    # The real owner still has it intact.
    assert api.client.get("/sessions").json()["total"] == 1


# --------------------------------------------------------------------------
# Backward compatibility: a legacy / opaque (non-UUID) session id -> no persistence
# --------------------------------------------------------------------------
def test_legacy_non_uuid_session_id_is_not_persisted(api):
    resp = api.post_chat("just a plain question", [], session_id="sess-legacy")
    assert resp.status_code == 200
    assert resp.json()["was_blocked"] is False
    assert resp.json()["session_id"] is None       # not DB-backed
    # Nothing was written to the session store.
    assert api.client.get("/sessions").json()["total"] == 0


# --------------------------------------------------------------------------
# Beacon delete alias (POST /sessions/{id}/delete) used on tab close
# --------------------------------------------------------------------------
def test_beacon_delete_deletes_owned_session_idempotently(api):
    sid = api.client.post("/sessions").json()["id"]
    api.post_chat("hello there", [], session_id=sid)

    # navigator.sendBeacon can only POST, so tab-close cleanup targets this alias.
    r = api.client.post(f"/sessions/{sid}/delete")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert api.client.get(f"/sessions/{sid}/messages").status_code == 404

    # Idempotent: a second beacon (or a duplicate) is a 200 "not_found", never 404.
    r2 = api.client.post(f"/sessions/{sid}/delete")
    assert r2.status_code == 200
    assert r2.json()["status"] == "not_found"


def test_beacon_delete_is_ownership_scoped(api):
    sid = api.client.post("/sessions").json()["id"]

    api.app.app.dependency_overrides[api.app.require_user] = lambda: "another-user"
    try:
        r = api.client.post(f"/sessions/{sid}/delete")
        assert r.status_code == 200
        assert r.json()["status"] == "not_found"  # not theirs -> nothing deleted
    finally:
        api.app.app.dependency_overrides.pop(api.app.require_user, None)

    # The real owner's session is untouched.
    assert api.client.get(f"/sessions/{sid}/messages").status_code == 200


def test_a_token_from_an_earlier_turn_is_restored_and_reported(api, monkeypatch):
    """The answer to a follow-up names a token from the history: it is restored from
    the session's token map, and the reply reports how many tokens of which type were
    restored (live and in the stored history), never the value."""
    sid = api.client.post("/sessions").json()["id"]
    api.post_chat("Name: Ayse Kaya, mail ali@example.com",
                  [("NAME", "Ayse Kaya"), ("EMAIL", "ali@example.com")], session_id=sid)
    stored = api.app.session_store.get_messages(sid)
    import re
    name_token = re.search(r"<PII:NAME:[0-9a-f]+>", stored[0]["content"]).group(0)

    def reply(prompt, system_prompt=None, history=None, **_):
        return f"The patient is {name_token}; {name_token} is the only name."

    monkeypatch.setattr(api.bedrock, "invoke", reply)
    body = api.post_chat("what is the patient name", [], session_id=sid).json()
    assert body["response"] == "The patient is Ayse Kaya; Ayse Kaya is the only name."
    assert body["tokenized_count"] == 0
    assert body["restored_count"] == 1 and body["restored_types"] == {"NAME": 1}
    assert "Ayse" not in str(body["restored_types"])

    msgs = api.client.get(f"/sessions/{sid}/messages").json()["messages"]
    last = msgs[-1]
    assert last["role"] == "assistant" and last["restored_count"] == 1
    assert last["restored_types"] == {"NAME": 1}
    assert msgs[-2]["restored_count"] == 0


def test_an_answer_without_tokens_restores_nothing(api):
    sid = api.client.post("/sessions").json()["id"]
    body = api.post_chat("hello there", [], session_id=sid).json()
    assert body["restored_count"] == 0 and body["restored_types"] == {}


def test_a_session_token_in_the_message_is_not_tokenized_again(api):
    """A message that carries a token this session holds (the tokenized text of an
    uploaded document): a detector hit inside the token's code is dropped, so no token
    is nested in another; a hit that reaches over the token keeps the raw part
    outside it. A token-shaped string the session does not hold is not protected."""
    sid = api.client.post("/sessions").json()["id"]
    token = api.app.tokenizer.token_for("PHONE", "(888) 555-0142")
    api.app.token_vault.put_mappings(sid, [(token, "PHONE", "(888) 555-0142")])
    code = token.split(":")[2].rstrip(">")
    inside = code[10:22]
    message = f"Lab phone {token} and the clinic at 0532 111 22 33."
    body = api.post_chat(message, [("PHONE", inside), ("PHONE", "0532 111 22 33")],
                         session_id=sid).json()
    assert body["was_blocked"] is False
    sent = api.bedrock.last_prompt
    assert token in sent and "<PII:PHONE:<PII" not in sent
    assert "0532 111 22 33" not in sent
    assert body["response"].count("(888) 555-0142") == 1

    forged = "<PII:PHONE:" + "a1b2c3d4" * 8 + ">"
    api.post_chat(f"see {forged}", [("PHONE", "c3d4a1b2c3d4")], session_id=sid)
    assert forged not in api.bedrock.last_prompt


def test_spans_are_clipped_to_the_text_outside_session_tokens(api):
    clip = api.app._outside_session_tokens
    token = "<PII:NAME:" + "ab12" * 16 + ">"
    text = f"Martha {token} called"
    t0 = text.index(token)
    spans = [{"type": "NAME", "start": 0, "end": t0 + len(token), "score": 0.9},
             {"type": "PHONE", "start": t0 + 12, "end": t0 + 20},
             {"type": "NAME", "start": t0 + len(token) + 1, "end": len(text)},
             {"type": "OTHER"}]
    out = clip(text, spans, {token})
    assert [(e["type"], text[e["start"]:e["end"]]) for e in out if "start" in e] == \
        [("NAME", "Martha"), ("NAME", "called")]
    assert out[0]["score"] == 0.9 and {"type": "OTHER"} in out
    assert clip(text, spans, set()) == spans


def test_a_picture_token_in_the_answer_comes_back_as_a_marker_with_its_url(api, monkeypatch):
    """The picture's IMAGE token is resolved through the session's token map: the reply
    marks it, the picture URL names the session and the token code, and that URL serves
    the stored crop to the session's owner only."""
    from orchestrator import picture_refs
    sid = api.client.post("/sessions").json()["id"]
    value = picture_refs.value_for("job-abc", 0)
    token = api.app.tokenizer.token_for(picture_refs.IMAGE_TYPE, value)
    api.app.token_vault.put_mappings(sid, [(token, picture_refs.IMAGE_TYPE, value)])
    code = token[len("<PII:IMAGE:"):-1]
    url = f"/sessions/{sid}/pictures/{code}"

    def reply(prompt, system_prompt=None, history=None, **_):
        return f"The picture {token} shows a headshot; the face is blurred."

    monkeypatch.setattr(api.bedrock, "invoke", reply)
    body = api.post_chat(f"what is in the picture? [Picture {token} on page 1]", [],
                         session_id=sid).json()
    assert body["response"] == "The picture [[image:0]] shows a headshot; the face is blurred."
    assert body["images"] == [{"key": 0, "url": url}]
    assert body["restored_count"] == 0
    assert "picture:job-abc" not in body["processed_input"]
    assert "[picture]" in body["processed_input"]
    msgs = api.client.get(f"/sessions/{sid}/messages").json()["messages"]
    assert msgs[-1]["images"] == [{"key": 0, "url": url}]
    assert "[[image:0]]" in msgs[-1]["content"] and "[picture]" in msgs[-2]["content"]

    stored = {picture_refs.storage_key("job-abc", 0): b"\x89PNG-bytes"}
    monkeypatch.setattr(api.app.storage, "get_bytes", lambda key: stored[key])
    ok = api.client.get(url)
    assert ok.status_code == 200 and ok.content == b"\x89PNG-bytes"
    assert ok.headers["content-type"] == "image/png"
    other = api.client.post("/sessions").json()["id"]
    assert api.client.get(f"/sessions/{other}/pictures/{code}").status_code == 404
    assert api.client.get(f"/sessions/{sid}/pictures/{'ab' * 32}").status_code == 404
    assert api.client.get(f"/sessions/{sid}/pictures/not-hex").status_code == 404
