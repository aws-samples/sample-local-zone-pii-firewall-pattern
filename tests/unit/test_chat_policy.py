# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Endpoint tests for real-time, per-entity-type policy enforcement in /chat.

Drives the FastAPI app in-process with a fake detector + fake Bedrock and a
fresh in-memory Rules DB, so we can assert exactly what egresses (masked /
tokenized / nothing) per configured action -- and that an admin policy change
is honored on the very NEXT request. Cognito is disabled (dev posture), so the
admin routes and /chat are reachable without a token.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from fastapi.testclient import TestClient

import orchestrator.app as app_module
from rulesdb.client import RulesDBClient
from rulesdb.models import Action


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


class _EchoBedrock:
    """Fake Bedrock: records the outbound prompt and echoes it back.

    Echoing means any <PII:TYPE:HASH> tokens survive so the orchestrator's
    re-hydration is exercised, while masked values (no token) stay masked.
    """

    def __init__(self):
        self.last_prompt = None
        self.calls = 0

    def invoke(self, prompt, system_prompt=None, **_):
        self.last_prompt = prompt
        self.calls += 1
        return prompt


@pytest.fixture
def chat(monkeypatch):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.delenv("VECTORDB_URL", raising=False)

    monkeypatch.setattr(app_module, "authenticator", None)  # dev mode: no auth gate
    # Disable the optional static bearer-token gate on /chat (robust to a polluted env).
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module.settings, "chat_system_prompt", None)
    monkeypatch.setattr(app_module, "rulesdb", RulesDBClient())
    bedrock = _EchoBedrock()
    monkeypatch.setattr(app_module, "bedrock", bedrock)
    # A fresh tokenizer so re-hydration state does not leak across tests.
    from orchestrator.tokenizer import PIITokenizer

    import os
    monkeypatch.setattr(app_module, "tokenizer", PIITokenizer(secret_key=os.environ.get("TEST_SECRET_KEY", "unit-test-secret")))

    def _post(message, spec):
        monkeypatch.setattr(app_module, "detector", _SpecDetector(spec))
        client = TestClient(app_module.app)
        return client.post("/chat", json={"message": message, "session_id": "sess-1"})

    return SimpleNamespace(post=_post, bedrock=bedrock, app=app_module)


# --------------------------------------------------------------------------
# TOKENIZE (default for EMAIL) -> reversible: token egresses, answer re-hydrates
# --------------------------------------------------------------------------
def test_tokenize_sends_token_and_rehydrates(chat):
    resp = chat.post("reach me at ali@example.com please", [("EMAIL", "ali@example.com")])
    assert resp.status_code == 200
    body = resp.json()

    assert body["was_blocked"] is False
    # The raw email never reaches Bedrock; a token does.
    assert "ali@example.com" not in chat.bedrock.last_prompt
    assert "<PII:EMAIL:" in chat.bedrock.last_prompt
    # ...but the trusted caller sees it restored (re-hydrated) in the answer.
    assert "ali@example.com" in body["response"]
    # The response tells the UI exactly what happened so it can show the right
    # banner: one entity tokenized (reversible), nothing masked.
    assert body["tokenized_count"] == 1
    assert body["masked_count"] == 0
    assert body["pii_detected"][0]["action"] == "tokenize"


# --------------------------------------------------------------------------
# BLOCK (default for TC_KIMLIK) -> whole request rejected, nothing egresses
# --------------------------------------------------------------------------
def test_block_rejects_and_never_calls_bedrock(chat):
    chat.app.rulesdb.add_rule("TC_KIMLIK", action=Action.BLOCK)
    resp = chat.post("my id is 12345678901 ok", [("TC_KIMLIK", "12345678901")])
    assert resp.status_code == 200
    body = resp.json()

    assert body["was_blocked"] is True
    assert "could not be processed" in body["response"]
    # Fail closed BEFORE egress: Bedrock must not have been called at all.
    assert chat.bedrock.last_prompt is None
    assert chat.bedrock.calls == 0
    # The UI can name the offending type(s) in the red block error.
    assert body["blocked_types"] == ["TC_KIMLIK"]


# --------------------------------------------------------------------------
# MASK -> irreversible: masked value egresses AND stays masked in the answer
# --------------------------------------------------------------------------
def test_mask_is_irreversible(chat):
    chat.app.rulesdb.add_rule("NAME", action=Action.MASK)  # admin sets NAME -> MASK

    resp = chat.post("customer Ali Yılmaz called", [("NAME", "Ali Yılmaz")])
    assert resp.status_code == 200
    body = resp.json()

    assert body["was_blocked"] is False
    assert "Ali Yılmaz" not in chat.bedrock.last_prompt
    # A name masks to a fixed "*****": no initial, no length.
    assert "customer ***** called" in chat.bedrock.last_prompt
    # Masking is one-way: the real name is NOT restored in the response.
    assert "Ali Yılmaz" not in body["response"]
    assert "*****" in body["response"]
    # ...and the response says one entity was masked (not tokenized), so the UI
    # shows the one-way mask banner rather than the re-hydration one.
    assert body["masked_count"] == 1
    assert body["tokenized_count"] == 0
    assert body["pii_detected"][0]["action"] == "mask"


# --------------------------------------------------------------------------
# MIXED: one MASK type + one TOKENIZE type -> both counts reported, each entity
# labeled, so the UI can show distinct "masked" and "tokenized" banners.
# --------------------------------------------------------------------------
def test_mask_and_tokenize_counts_reported_separately(chat):
    chat.app.rulesdb.add_rule("NAME", action=Action.MASK)  # NAME -> MASK
    # EMAIL keeps its pseudonymize (TOKENIZE) default.

    resp = chat.post(
        "customer Ali Yılmaz at ali@example.com",
        [("NAME", "Ali Yılmaz"), ("EMAIL", "ali@example.com")],
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["was_blocked"] is False
    assert body["masked_count"] == 1
    assert body["tokenized_count"] == 1
    # The masked name stays masked; the tokenized email is re-hydrated.
    assert "customer ***** at" in body["response"]
    assert "ali@example.com" in body["response"]
    # Each detected entity carries the action applied to its type.
    actions = {e["type"]: e["action"] for e in body["pii_detected"]}
    assert actions == {"NAME": "mask", "EMAIL": "tokenize"}


# --------------------------------------------------------------------------
# Disabled policy -> ALLOW: value passes through unchanged
# --------------------------------------------------------------------------
def test_disabled_policy_passes_through(chat):
    chat.app.rulesdb.add_rule("EMAIL", action=Action.BLOCK, enabled=False)

    resp = chat.post("mail ali@example.com", [("EMAIL", "ali@example.com")])
    assert resp.status_code == 200
    assert resp.json()["was_blocked"] is False
    # ALLOW == pass through unchanged (no token, no mask).
    assert "ali@example.com" in chat.bedrock.last_prompt
    assert "<PII:" not in chat.bedrock.last_prompt


# --------------------------------------------------------------------------
# THE core requirement: a policy change takes effect on the NEXT request
# --------------------------------------------------------------------------
def test_policy_change_applies_to_next_request_no_restart(chat):
    # 1) EMAIL defaults to pseudonymize (TOKENIZE): first request is NOT blocked.
    first = chat.post("mail ali@example.com", [("EMAIL", "ali@example.com")])
    assert first.json()["was_blocked"] is False

    # 2) Admin flips EMAIL -> BLOCK through the same shared rulesdb the /chat path reads.
    put = TestClient(chat.app.app).put(
        "/admin/policies/EMAIL", json={"action": "BLOCK", "enabled": True}
    )
    assert put.status_code == 200

    # 3) The very next /chat request is blocked -- no restart, no cache clear.
    second = chat.post("mail ali@example.com", [("EMAIL", "ali@example.com")])
    assert second.json()["was_blocked"] is True


def test_admin_put_and_chat_share_one_rulesdb_instance(chat):
    """The admin write and the /chat read must hit the same client object."""
    TestClient(chat.app.app).put(
        "/admin/policies/NAME", json={"action": "MASK", "enabled": True}
    )
    # The change is visible directly on the module-level client /chat resolves against.
    assert chat.app.rulesdb.get_action("NAME") == Action.MASK


# --------------------------------------------------------------------------
# Mixed policies in one message: BLOCK dominates the whole request
# --------------------------------------------------------------------------
def test_block_dominates_mixed_message(chat):
    # EMAIL -> TOKENIZE (default), TC_KIMLIK -> BLOCK (explicit). A message with both
    # is rejected wholesale; the email is never tokenized-and-sent.
    chat.app.rulesdb.add_rule("TC_KIMLIK", action=Action.BLOCK)
    resp = chat.post(
        "email ali@example.com id 12345678901",
        [("EMAIL", "ali@example.com"), ("TC_KIMLIK", "12345678901")],
    )
    result = resp.json()
    assert result["was_blocked"] is True
    assert chat.bedrock.calls == 0
    # Only the BLOCK-configured type is reported as the block reason.
    assert result["blocked_types"] == ["TC_KIMLIK"]


# --------------------------------------------------------------------------
# No PII -> clean pass-through
# --------------------------------------------------------------------------
def test_clean_message_passes_through(chat):
    resp = chat.post("what is the weather today?", [])
    assert resp.status_code == 200
    body = resp.json()
    assert body["was_blocked"] is False
    assert body["pii_detected"] == []
    assert chat.bedrock.last_prompt == "what is the weather today?"
