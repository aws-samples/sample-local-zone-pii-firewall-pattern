# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Why a masked turn was shown as Blocked, and stored-turn rendering data.

Covers:
  * ``blocked_layer`` / ``blocked_reason`` on every /chat block path (Layer 1 policy,
    Layer 1 semantic rule, Layer 2 on the reply, Layer 2 on the replayed history,
    Layer 3), returned by /chat AND by ``GET /sessions/{id}/messages``, with no raw
    value in either;
  * the stored-turn summary (was_blocked, counts) that lets the chat UI render a
    reloaded turn like the live one, including old rows without the new fields;
  * the history hypothesis: the Layer 2 input check runs over the whole conversation,
    so a stored turn the guardrail flags blocks a clean new message. Reproduced with
    the real ``BedrockClient`` over a fake Converse and ApplyGuardrail client;
  * the behaviour: blocked turns and older name masks are not replayed.

Synthetic values only. Cognito is disabled (dev posture).
"""
from __future__ import annotations

import os
import re
import uuid
from html.parser import HTMLParser
from types import SimpleNamespace

import pytest

from fastapi.testclient import TestClient

import orchestrator.app as app_module
from orchestrator.bedrock_client import BedrockClient, load_layer3_system_prompt
from orchestrator.tokenizer import PIITokenizer
from rulesdb.client import RulesDBClient
from sessionsdb import SessionStore
from sessionsdb.client import _MemorySessionsBackend
from sessionsdb.models import Role


NAME = "Orkun"                 # synthetic first name, masked by Layer 1
MISSED_NAME = "Zeynep Kayaoglu"  # a name Layer 1 did not detect (guardrail catches it)
TCKN = "10000000146"           # synthetic TC Kimlik
EMAIL = "ali@example.com"
LEGACY_MASK = "O****"          # the older first-letter name mask
GUARDRAIL_ID = "gr-test"

# What the fake guardrail flags as a NAME: a first-letter mask and the name Layer 1
# missed. Nothing else.
_FLAGGED = re.compile(r"(?<![\w*])[A-Za-z]\*{2,}|" + re.escape(MISSED_NAME))


class _SpecDetector:
    """Fake Layer 1 detector: finds each (type, value) spec verbatim in the text."""

    def __init__(self, spec):
        self._spec = spec

    def detect(self, text):
        out = []
        for etype, value in self._spec:
            start = text.find(value)
            if start >= 0:
                out.append({"type": etype, "text": value, "start": start,
                            "end": start + len(value), "score": 0.99})
        return out


class _FakeConverse:
    """A bedrock-runtime stand-in: ``converse`` returns the reply, ``apply_guardrail``
    flags :data:`_FLAGGED` in the content it is given. ``BedrockClient`` runs the
    guardrail as an ``ApplyGuardrail`` INPUT check on the prompt and every replayed
    turn, then an OUTPUT check on the reply.
    https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ApplyGuardrail.html
    """

    def __init__(self):
        self.calls = []
        self.guardrail_calls = []
        self.reply = "Hello *****, nice to meet you."

    def apply_guardrail(self, **kwargs):
        """A real-shaped ApplyGuardrail result: ``assessments`` is a list."""
        self.guardrail_calls.append(kwargs)
        texts = [b["text"]["text"] for b in kwargs["content"] if "text" in b]
        hits = [m.group(0) for t in texts for m in _FLAGGED.finditer(t)]
        if not hits:
            return {"action": "NONE", "outputs": [], "assessments": [{}]}
        policy = {"sensitiveInformationPolicy": {"piiEntities": [
            {"type": "NAME", "match": m, "action": "BLOCKED", "detected": True}
            for m in hits]}}
        metrics = {"invocationMetrics": {"guardrailProcessingLatency": 120}}
        return {"action": "GUARDRAIL_INTERVENED",
                "outputs": [{"text": "Request blocked"}],
                "assessments": [{**policy, **metrics}]}

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        return {"stopReason": "end_turn",
                "output": {"message": {"role": "assistant",
                                       "content": [{"text": self.reply}]}}}


@pytest.fixture
def env(monkeypatch):
    for var in ("RULESDB_URL", "VECTORDB_URL", "SESSIONSDB_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module.settings, "chat_system_prompt", None)
    rules = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", rules)
    store = SessionStore(backend=_MemorySessionsBackend())
    monkeypatch.setattr(app_module, "session_store", store)
    monkeypatch.setattr(app_module, "tokenizer", PIITokenizer(
        secret_key=os.environ.get("TEST_SECRET_KEY", "unit-test-secret")))
    converse = _FakeConverse()
    bedrock = BedrockClient(client=converse, guardrail_id=GUARDRAIL_ID,
                            guardrail_version="1")
    monkeypatch.setattr(app_module, "bedrock", bedrock)
    monkeypatch.setattr(app_module.semantic_engine, "match", lambda _t: [])
    rules.add_rule("NAME", action="mask")  # FIRST_NAME spans are governed by NAME
    rules.add_rule("TC_KIMLIK", action="block")
    rules.add_rule("EMAIL", action="tokenize")
    client = TestClient(app_module.app)

    def chat(message, spec=(), sid=None):
        monkeypatch.setattr(app_module, "detector", _SpecDetector(list(spec)))
        return client.post("/chat", json={"message": message, "session_id": sid})

    def new_session():
        return client.post("/sessions").json()["id"]

    def stored_user_rows(sid):
        return [m for m in client.get(f"/sessions/{sid}/messages").json()["messages"]
                if m["role"] == "user"]

    return SimpleNamespace(client=client, chat=chat, new_session=new_session,
                           store=store, converse=converse, rules=rules,
                           stored_user_rows=stored_user_rows, monkeypatch=monkeypatch)


def _seed(store, sid, user_text, reply, pii=(), action="MASK"):
    store.add_message(sid, Role.USER, user_text, pii_detected=list(pii), action_taken=action)
    store.add_message(sid, Role.ASSISTANT, reply)


def _replayed_texts(call):
    """Every text block of a Converse call except the final (current) user block."""
    blocks = [b["text"] for m in call["messages"] for b in m["content"] if "text" in b]
    return blocks[:-1]


def _no_raw(*values, within):
    blob = repr(within)
    return all(v not in blob for v in values)


# --------------------------------------------------------------------------
# blocked_layer / blocked_reason on each block path
# --------------------------------------------------------------------------
def test_layer1_policy_block_names_layer1_in_chat_and_in_history(env):
    sid = env.new_session()
    body = env.chat(f"my id is {TCKN}", [("TC_KIMLIK", TCKN)], sid).json()
    assert body["was_blocked"] is True
    assert body["blocked_layer"] == "L1"
    assert "Layer 1" in body["blocked_reason"] and "TC_KIMLIK" in body["blocked_reason"]
    assert TCKN not in body["blocked_reason"]
    assert env.converse.calls == []

    [row] = env.stored_user_rows(sid)
    assert row["was_blocked"] is True
    assert row["blocked_layer"] == "L1"
    assert row["blocked_reason"] == body["blocked_reason"]
    assert row["blocked_types"] == ["TC_KIMLIK"]
    assert _no_raw(TCKN, within=env.store.get_messages(sid))


def test_layer1_semantic_block_reason_has_no_rule_text(env):
    secret_description = "rule about a person called " + NAME
    env.monkeypatch.setattr(app_module.semantic_engine, "match", lambda _t: [
        {"rule_id": "r1", "action": "BLOCK", "description": secret_description,
         "example_text": NAME, "similarity": 0.9}])
    sid = env.new_session()
    body = env.chat("a harmless sentence", [], sid).json()
    assert body["blocked_layer"] == "L1"
    assert "semantic rule" in body["blocked_reason"]
    assert NAME not in body["blocked_reason"]
    [row] = env.stored_user_rows(sid)
    assert row["blocked_layer"] == "L1" and NAME not in row["blocked_reason"]


def test_layer2_on_the_reply_names_the_guardrail_types_not_layer1s(env):
    env.converse.reply = f"Your name is {MISSED_NAME}."
    sid = env.new_session()
    body = env.chat(f"Hello I am {NAME}", [("FIRST_NAME", NAME)], sid).json()
    assert body["was_blocked"] is True
    assert body["processed_input"] == "Hello I am *****"
    assert body["blocked_layer"] == "L2"
    assert body["blocked_reason"] == \
        "Blocked by Layer 2 (Bedrock Guardrail) on the model reply: NAME"
    # The guardrail's type, not Layer 1's FIRST_NAME that was masked correctly.
    assert body["blocked_types"] == ["NAME"]
    [row] = env.stored_user_rows(sid)
    assert (row["blocked_layer"], row["blocked_reason"], row["blocked_types"]) == \
        ("L2", body["blocked_reason"], ["NAME"])
    # No value in the reason, the types or anything stored (the response's own
    # pii_detected echoes the owner's spans, as before; not checked here).
    assert _no_raw(MISSED_NAME, NAME, within=[body["blocked_reason"], body["blocked_types"],
                                              row["blocked_reason"], env.store.get_messages(sid)])


def test_layer3_refusal_names_layer3(env):
    env.converse.reply = "PII_DETECTED: request refused under data-sovereignty policy."
    sid = env.new_session()
    body = env.chat("tell me a joke", [], sid).json()
    assert body["was_blocked"] is True
    assert body["blocked_layer"] == "L3"
    assert "Layer 3" in body["blocked_reason"]
    [row] = env.stored_user_rows(sid)
    assert row["blocked_layer"] == "L3" and row["blocked_reason"] == body["blocked_reason"]


def test_a_chat_l3_item_stores_the_strict_excerpt_and_the_shared_policy(env):
    env.converse.reply = "PII_DETECTED: request refused under data-sovereignty policy."
    calls = []
    real = app_module.review_queue.strict_excerpt

    def recording(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    env.monkeypatch.setattr(app_module.review_queue, "strict_excerpt", recording)
    sid = env.new_session()
    # Layer 1 detects the e-mail and the label-anchored date of birth: the name reaches
    # Layer 3 raw.
    body = env.chat(f"hasta Mehmet Demir icin rapor, dogum tarihi 12.03.1985, {EMAIL}",
                    [("EMAIL", EMAIL)], sid).json()
    assert body["blocked_layer"] == "L3"
    (item,) = [i for i in env.rules.list_review_items(None) if i["layer"] == "L3"]
    excerpt = item["context_excerpt"]
    for marker in ("Mehmet", "Demir", "12.03.1985", "1985", EMAIL):
        assert marker not in excerpt, marker
    assert "rapor" in excerpt and "dogum tarihi" in excerpt
    assert re.search(r"<PII:DATE_OF_BIRTH:[0-9a-f]{8,64}>", excerpt)
    # The e-mail token follows; the 200-character window may end inside it.
    assert "<PII:EMAIL:" in excerpt
    assert calls, "the chat L3 path did not use strict_excerpt"
    # The chat call sends the same policy the upload checks send.
    system = env.converse.calls[-1]["system"][0]["text"]
    assert system == load_layer3_system_prompt() and not system.startswith("#")


def test_unblocked_turn_has_no_block_fields(env):
    sid = env.new_session()
    body = env.chat(f"Hello I am {NAME}", [("FIRST_NAME", NAME)], sid).json()
    assert body["was_blocked"] is False
    assert body["blocked_layer"] is None and body["blocked_reason"] is None
    [row] = env.stored_user_rows(sid)
    assert row["was_blocked"] is False and row["blocked_layer"] is None


# --------------------------------------------------------------------------
# The replayed history is assessed; what is left out of it
# --------------------------------------------------------------------------
def test_layer2_input_check_assesses_the_replayed_history(env):
    """The INPUT check covers the whole conversation: every replayed turn and the
    prompt. The Converse call itself carries no guardrail."""
    sid = env.new_session()
    _seed(env.store, sid, "earlier question", "earlier answer", action="ALLOW")
    env.chat("next question", [], sid)
    call = env.converse.calls[-1]
    assert "guardrailConfig" not in call
    assert not any("guardContent" in b for m in call["messages"] for b in m["content"])
    assert _replayed_texts(call) == ["earlier question", "earlier answer"]
    checks = env.converse.guardrail_calls[-2:]
    assert [c["source"] for c in checks] == ["INPUT", "OUTPUT"]
    assert all((c["guardrailIdentifier"], c["guardrailVersion"]) == (GUARDRAIL_ID, "1")
               for c in checks)
    assert [b["text"]["text"] for b in checks[0]["content"]] == \
        ["earlier question", "earlier answer", "next question"]
    assert [b["text"]["text"] for b in checks[1]["content"]] == [env.converse.reply]


def test_history_hypothesis_clean_masked_message_blocked_by_an_earlier_turn(env):
    """Reproduces the report: Layer 1 masks the name correctly, the new message alone
    passes the guardrail, yet the turn is blocked because an earlier turn that is
    still replayed contains text the guardrail flags."""
    sid = env.new_session()
    # An earlier turn that is legitimately replayed (Layer 1 did not detect the name).
    _seed(env.store, sid, f"Please greet {MISSED_NAME}", "Sure.", action="ALLOW")
    body = env.chat(f"Hello I am {NAME}", [("FIRST_NAME", NAME)], sid).json()
    assert body["processed_input"] == "Hello I am *****"
    assert body["was_blocked"] is True
    assert body["blocked_layer"] == "L2"
    assert body["blocked_reason"] == ("Blocked by Layer 2 (Bedrock Guardrail) on earlier "
                                      "turns replayed as conversation history: NAME")
    assert MISSED_NAME not in body["blocked_reason"]
    # The same new message in a fresh session passes.
    fresh = env.chat(f"Hello I am {NAME}", [("FIRST_NAME", NAME)], env.new_session()).json()
    assert fresh["was_blocked"] is False


def test_legacy_name_mask_turn_is_not_replayed(env):
    """Older rows ("Hello I am O****" / "Your name is O****.") would block every
    later turn of the session. They are left out of the replayed context."""
    sid = env.new_session()
    pii = [{"type": "FIRST_NAME", "action": "mask", "start": 11, "end": 16}]
    _seed(env.store, sid, f"Hello I am {LEGACY_MASK}", f"Your name is {LEGACY_MASK}.", pii)
    _seed(env.store, sid, "what is 2+2?", "4", action="ALLOW")
    body = env.chat(f"Hello again, I am {NAME}", [("FIRST_NAME", NAME)], sid).json()
    assert body["was_blocked"] is False
    replayed = _replayed_texts(env.converse.calls[-1])
    assert replayed == ["what is 2+2?", "4"]
    assert not any(LEGACY_MASK in t for t in replayed)


def test_legacy_turn_reply_without_the_mask_is_still_replayed():
    stored = [
        {"role": "user", "content": f"Hi, I am {LEGACY_MASK}",
         "pii_detected": [{"type": "NAME", "action": "mask"}], "action_taken": "MASK"},
        {"role": "assistant", "content": "Nice to meet you."},
    ]
    assert app_module._replayable_history(stored) == [
        {"role": "assistant", "content": "Nice to meet you."}]


def test_current_name_mask_and_tc_mask_are_replayed():
    stored = [
        {"role": "user", "content": "I am ***** and my id is 100*****146",
         "pii_detected": [{"type": "NAME", "action": "mask"},
                          {"type": "TC_KIMLIK", "action": "mask"}], "action_taken": "MASK"},
        {"role": "assistant", "content": "Hello *****."},
    ]
    assert [h["content"] for h in app_module._replayable_history(stored)] == [
        "I am ***** and my id is 100*****146", "Hello *****."]


def test_blocked_turns_are_never_sent_to_bedrock(env):
    sid = env.new_session()
    # Layer 1 block (never egressed), then a Layer 2 block (would block again).
    env.chat(f"my id is {TCKN}", [("TC_KIMLIK", TCKN)], sid)
    env.converse.reply = f"Your name is {MISSED_NAME}."
    env.chat(f"Hello I am {NAME}", [("FIRST_NAME", NAME)], sid)
    assert env.stored_user_rows(sid)[1]["blocked_layer"] == "L2"
    env.converse.reply = "Fine."
    body = env.chat("a clean question", [], sid).json()
    assert body["was_blocked"] is False
    replayed = _replayed_texts(env.converse.calls[-1])
    assert replayed == []
    assert not any(app_module._BLOCKED_MESSAGE in t for t in replayed)


def test_orphan_block_notice_at_the_window_edge_is_dropped():
    stored = [
        {"role": "assistant", "content": app_module._BLOCKED_MESSAGE},
        {"role": "user", "content": "q", "pii_detected": [], "action_taken": "ALLOW"},
        {"role": "assistant", "content": "a"},
    ]
    assert app_module._replayable_history(stored) == [
        {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]


# --------------------------------------------------------------------------
# Stored-turn summary for rendering after a reload
# --------------------------------------------------------------------------
def test_stored_turns_carry_the_live_summary(env):
    sid = env.new_session()
    env.chat(f"my id is {TCKN}", [("TC_KIMLIK", TCKN)], sid)                # blocked
    env.chat(f"Hello I am {NAME}", [("FIRST_NAME", NAME)], sid)             # masked
    env.chat(f"mail {EMAIL}", [("EMAIL", EMAIL)], sid)                      # tokenized
    env.chat(f"I am {NAME}, mail {EMAIL}", [("FIRST_NAME", NAME), ("EMAIL", EMAIL)], sid)
    rows = env.stored_user_rows(sid)
    summary = [(r["was_blocked"], r["blocked_layer"], r["masked_count"], r["tokenized_count"])
               for r in rows]
    assert summary == [(True, "L1", 0, 0), (False, None, 1, 0),
                       (False, None, 0, 1), (False, None, 1, 1)]
    assert [e["action"] for e in rows[3]["pii_detected"]] == ["mask", "tokenize"]
    # Content stays PII-free in the store; the owner sees re-hydrated tokens only.
    assert _no_raw(TCKN, NAME, EMAIL, within=env.store.get_messages(sid))


def test_old_rows_without_the_new_fields_still_report_blocked(env):
    sid = env.new_session()
    # Rows written by an older version: no blocked_* values.
    _seed(env.store, sid, "<PII:TC_KIMLIK:abcdef12>", app_module._BLOCKED_MESSAGE,
          [{"type": "TC_KIMLIK", "action": "block", "start": 0, "end": 11}], action="BLOCK")
    _seed(env.store, sid, "Hello I am *****", "Hello *****.",
          [{"type": "FIRST_NAME", "action": "mask", "start": 11, "end": 16}])
    rows = env.stored_user_rows(sid)
    assert (rows[0]["was_blocked"], rows[0]["blocked_layer"], rows[0]["blocked_types"]) == \
        (True, None, [])
    assert rows[0]["action_taken"] == "BLOCK"
    assert (rows[1]["was_blocked"], rows[1]["masked_count"]) == (False, 1)


def test_assistant_rows_have_no_turn_summary(env):
    sid = env.new_session()
    env.chat(f"Hello I am {NAME}", [("FIRST_NAME", NAME)], sid)
    msgs = env.client.get(f"/sessions/{sid}/messages").json()["messages"]
    reply = [m for m in msgs if m["role"] == "assistant"][0]
    assert reply["was_blocked"] is False and reply["masked_count"] == 0


def test_sessions_schema_adds_the_block_columns_idempotently():
    from sessionsdb import models
    sql = models.create_all_sql()
    for column in ("blocked_layer", "blocked_reason", "blocked_types"):
        assert f"ALTER TABLE messages ADD COLUMN IF NOT EXISTS {column}" in sql
    # The ALTERs run after CREATE TABLE messages and before its index.
    assert sql.index("CREATE TABLE IF NOT EXISTS messages") < \
        sql.index("ALTER TABLE messages") < sql.index("messages_session_idx")


def test_unknown_uuid_session_is_unaffected(env):
    body = env.chat("hello", [], str(uuid.uuid4())).json()
    assert body["was_blocked"] is False


# --------------------------------------------------------------------------
# Chat page (static). The behaviour is exercised by tests/js/chat_history_render.test.mjs
# (node --test), which runs the page's own render functions.
# --------------------------------------------------------------------------
class _InlineScripts(HTMLParser):
    """Collects the text of every inline <script> element (no ``src`` attribute).

    The HTML parser matches tag names case-insensitively and handles attributes and
    whitespace inside the tags, so the result does not depend on how a tag is written.
    """

    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.blocks = []
        self._current = None

    def handle_starttag(self, tag, attrs):
        if tag == "script" and not any(name == "src" for name, _ in attrs):
            self._current = []

    def handle_endtag(self, tag):
        if tag == "script" and self._current is not None:
            self.blocks.append("".join(self._current))
            self._current = None

    def handle_data(self, data):
        if self._current is not None:
            self._current.append(data)


def _chat_script():
    parser = _InlineScripts()
    parser.feed(app_module._CHAT_UI_FILE.read_text(encoding="utf-8"))
    parser.close()
    return max(parser.blocks, key=len)


def _function(src, name):
    start = src.index(f"function {name}(")
    depth = 0
    for i in range(src.index("{", start), len(src)):
        depth += {"{": 1, "}": -1}.get(src[i], 0)
        if depth == 0:
            return src[start:i + 1]
    raise AssertionError(name)


def test_live_and_stored_turns_share_one_renderer():
    js = _chat_script()
    load, post = _function(js, "loadMessages"), _function(js, "postChatTurn")
    assert "turnsFromStoredMessages(msgs).forEach(function (t) { renderTurn(t); })" in load
    assert "renderTurn(turnFromChatResponse(data, text)" in post
    for fn in (load, post):
        for direct in ("showBlockedWarning", "showMaskNotice", "showTokenizeNotice",
                       "appendUserMessage"):
            assert direct not in fn


def test_block_warning_shows_layer_and_reason_as_text():
    js = _chat_script()
    warning = _function(js, "showBlockedWarning")
    assert "reason.textContent = block.reason" in warning
    assert "innerHTML" not in warning
    assert "'L2'" in warning and "'L3'" in warning
    turn = _function(js, "renderTurn")
    assert "layer: turn.blockedLayer" in turn and "reason: turn.blockedReason" in turn
    stored = _function(js, "turnsFromStoredMessages")
    # Old rows (no was_blocked) fall back to action_taken.
    assert "String(m.action_taken || '').toUpperCase() === 'BLOCK'" in stored


def test_layer2_audit_reason_says_where_and_has_no_value(env):
    sid = env.new_session()
    _seed(env.store, sid, f"Please greet {MISSED_NAME}", "Sure.", action="ALLOW")
    env.chat(f"Hello I am {NAME}", [("FIRST_NAME", NAME)], sid)
    rows = env.rules.get_audit_log(limit=10)
    rows = rows.get("rows", rows) if isinstance(rows, dict) else rows
    [l2] = [r for r in rows if r.get("layer") == 2]
    assert "replayed as conversation history" in l2["reason"]
    assert "history turns replayed=2" in l2["reason"]
    assert MISSED_NAME not in l2["reason"] and NAME not in l2["reason"]


def test_chat_layer2_knows_this_turns_tokens_and_the_sessions_stored_tokens(env):
    """``known_tokens`` is this turn's tokens plus the tokens of the replayed history
    that have a mapping in the session's token map; a token without a mapping is not
    in it."""
    from orchestrator.token_vault import MemoryTokenVault

    env.monkeypatch.setattr(app_module, "token_vault", MemoryTokenVault())
    seen = []
    real = app_module.bedrock.invoke

    def spy(*args, **kwargs):
        seen.append(kwargs.get("known_tokens"))
        return real(*args, **kwargs)

    env.monkeypatch.setattr(app_module.bedrock, "invoke", spy)
    sid = env.new_session()
    assert env.chat(f"mail {EMAIL}", [("EMAIL", EMAIL)], sid).json()["was_blocked"] is False
    (first,) = seen[-1]
    stray = "<PII:EMAIL:" + "0" * 64 + ">"
    _seed(env.store, sid, f"old {stray}", "ok", action="ALLOW")
    other = "veli@example.com"
    assert env.chat(f"and {other}", [("EMAIL", other)], sid).json()["was_blocked"] is False
    known = seen[-1]
    assert isinstance(known, frozenset) and len(known) == 2
    assert first in known and stray not in known
    (this_turn,) = known - {first}
    sent = env.converse.calls[-1]["messages"][-1]["content"][-1]["text"]
    assert this_turn in sent and other not in sent
