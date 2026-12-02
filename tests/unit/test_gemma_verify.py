# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Tests for the optional "Verify with Gemma" per-entity-type second opinion.

Three layers are covered without any network:
  * ``LiteLLMClient.verify_pii`` — verdict parsing + fail-safe posture (injected
    transport, so no model server or LiteLLM is contacted).
  * ``RulesDBClient`` — the ``verify_with_gemma`` flag round-trips through
    add_rule / get_verify_with_gemma / list_rules (in-memory backend).
  * ``POST /chat`` — a span whose type opted in and that Gemma REJECTS is dropped
    (allowed through), while a CONFIRMED span keeps its type's action.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from orchestrator.litellm_client import LiteLLMClient
from rulesdb.client import RulesDBClient
from rulesdb.models import Action
from throwaway import _throwaway_secret
from fastapi.testclient import TestClient
import orchestrator.app as app_module


# ==========================================================================
# LiteLLMClient.verify_pii (pure; transport injected)
# ==========================================================================
def _verifier(content):
    """A client whose HTTP transport is replaced by a canned ``content`` string."""
    return LiteLLMClient(
        base_url="http://127.0.0.1:4000/v1",
        api_key=_throwaway_secret(),
        completion_fn=lambda payload: content,
    )


def test_verify_confirms_all_when_model_confirms():
    content = json.dumps([{"id": 0, "is_pii": True}, {"id": 1, "is_pii": True}])
    got = _verifier(content).verify_pii("some text", [{"type": "NAME", "text": "Ada"}, {"type": "EMAIL", "text": "a@b.com"}])
    assert got == {0, 1}


def test_verify_drops_only_explicit_false():
    content = json.dumps([{"id": 0, "is_pii": True}, {"id": 1, "is_pii": False}])
    got = _verifier(content).verify_pii("t", [{"type": "NAME", "text": "Ada"}, {"type": "NAME", "text": "Table"}])
    assert got == {0}  # index 1 explicitly rejected -> dropped


def test_verify_tolerates_code_fences():
    content = "Sure:\n```json\n[{\"id\":0,\"is_pii\":false}]\n```"
    got = _verifier(content).verify_pii("t", [{"type": "NAME", "text": "Deniz"}])
    assert got == set()  # the single candidate was rejected


def test_verify_fail_safe_on_bad_json_keeps_all():
    got = _verifier("not json at all").verify_pii("t", [{"type": "NAME", "text": "Ada"}])
    assert got == {0}  # unusable output -> keep the detection (fail safe)


def test_verify_fail_safe_on_transport_error_keeps_all():
    def boom(_payload):
        raise RuntimeError("connection refused")

    client = LiteLLMClient(base_url="http://127.0.0.1:4000/v1", api_key=_throwaway_secret(), completion_fn=boom)
    assert client.verify_pii("t", [{"type": "NAME", "text": "Ada"}, {"type": "EMAIL", "text": "a@b"}]) == {0, 1}


def test_verify_disabled_client_keeps_all_without_calling_transport():
    calls = []
    client = LiteLLMClient(
        base_url="http://127.0.0.1:4000/v1",
        api_key=None,  # -> disabled
        completion_fn=lambda p: calls.append(p) or "[]",
    )
    assert client.verify_pii("t", [{"type": "NAME", "text": "Ada"}]) == {0}
    assert calls == []  # transport never invoked when disabled


def test_verify_no_candidates_is_empty_set():
    assert _verifier("[]").verify_pii("t", []) == set()


# ==========================================================================
# RulesDBClient: verify_with_gemma round-trips (in-memory backend)
# ==========================================================================
def _client(monkeypatch, **kw):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    return RulesDBClient(**kw)


def test_verify_flag_defaults_false(monkeypatch):
    client = _client(monkeypatch)
    assert client.get_verify_with_gemma("EMAIL") is False
    client.add_rule("EMAIL", action=Action.TOKENIZE)  # not specified -> defaults off
    assert client.get_verify_with_gemma("EMAIL") is False


def test_verify_flag_roundtrips(monkeypatch):
    client = _client(monkeypatch)
    client.add_rule("NAME", action=Action.TOKENIZE, verify_with_gemma=True)
    assert client.get_verify_with_gemma("NAME") is True
    rows = {r["entity_type"]: r for r in client.list_rules()}
    assert rows["NAME"]["verify_with_gemma"] is True


def test_verify_flag_upsert_can_toggle_off(monkeypatch):
    client = _client(monkeypatch)
    client.add_rule("NAME", action=Action.TOKENIZE, verify_with_gemma=True)
    client.add_rule("NAME", action=Action.TOKENIZE, verify_with_gemma=False)  # same (type, dept)
    assert client.get_verify_with_gemma("NAME") is False


def test_verify_flag_department_precedence(monkeypatch):
    client = _client(monkeypatch)
    client.add_rule("NAME", action=Action.TOKENIZE, verify_with_gemma=False)                  # global
    client.add_rule("NAME", action=Action.TOKENIZE, verify_with_gemma=True, department="legal")  # specific
    assert client.get_verify_with_gemma("NAME", "legal") is True
    assert client.get_verify_with_gemma("NAME") is False


class _NoMethodBackend:
    persistent = False

    def get_verify_with_gemma(self, entity_type, department):
        raise RuntimeError("db down")


def test_verify_flag_fails_soft_to_default():
    client = RulesDBClient(backend=_NoMethodBackend())
    assert client.get_verify_with_gemma("NAME") is False
    assert client.get_verify_with_gemma("NAME", default=True) is True


# ==========================================================================
# POST /chat: Gemma verification drops false positives, keeps confirmed spans
# ==========================================================================


class _SpecDetector:
    def __init__(self, spec):
        self._spec = spec

    def detect(self, text):
        out = []
        for etype, value in self._spec:
            start = text.find(value)
            if start >= 0:
                out.append({"type": etype, "text": value, "start": start, "end": start + len(value)})
        return out


class _EchoBedrock:
    def __init__(self):
        self.last_prompt = None
        self.calls = 0

    def invoke(self, prompt, system_prompt=None, **_):
        self.last_prompt = prompt
        self.calls += 1
        return prompt


class _FakeVerifier:
    """Stand-in for the LiteLLM client: confirms every candidate except ``reject``."""

    def __init__(self, reject_types=()):
        self.enabled = True
        self.reject_types = set(reject_types)
        self.calls = []

    def verify_pii(self, text, candidates):
        self.calls.append((text, list(candidates)))
        return {i for i, c in enumerate(candidates) if c.get("type") not in self.reject_types}


@pytest.fixture
def chat(monkeypatch):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.delenv("VECTORDB_URL", raising=False)

    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module.settings, "chat_system_prompt", None)
    monkeypatch.setattr(app_module, "rulesdb", RulesDBClient())
    monkeypatch.setattr(app_module, "bedrock", _EchoBedrock())
    # Isolate: no semantic matching in these tests.
    monkeypatch.setattr(app_module.semantic_engine, "match", lambda message: [])

    from orchestrator.tokenizer import PIITokenizer

    import os
    monkeypatch.setattr(app_module, "tokenizer", PIITokenizer(secret_key=os.environ.get("TEST_SECRET_KEY", "unit-test-secret")))

    def _post(message, spec, verifier):
        monkeypatch.setattr(app_module, "detector", _SpecDetector(spec))
        monkeypatch.setattr(app_module, "vision_client", verifier)
        client = TestClient(app_module.app)
        return client.post("/chat", json={"message": message, "session_id": "sess-verify"})

    return SimpleNamespace(post=_post, app=app_module)


def test_verify_enabled_and_rejected_span_is_allowed_through(chat):
    # NAME -> BLOCK, but with verify_with_gemma ON. Gemma REJECTS the span, so it is
    # a false positive: the request is NOT blocked and the value passes through.
    chat.app.rulesdb.add_rule("NAME", action=Action.BLOCK, verify_with_gemma=True)
    verifier = _FakeVerifier(reject_types={"NAME"})

    resp = chat.post("customer Ali Yılmaz called", [("NAME", "Ali Yılmaz")], verifier)
    assert resp.status_code == 200
    body = resp.json()
    assert body["was_blocked"] is False
    assert body["pii_detected"] == []          # the rejected span was dropped
    assert verifier.calls, "Gemma verification should have been invoked"


def test_verify_enabled_and_confirmed_span_keeps_its_action(chat):
    # Same policy, but Gemma CONFIRMS the span -> the BLOCK action still applies.
    chat.app.rulesdb.add_rule("NAME", action=Action.BLOCK, verify_with_gemma=True)
    verifier = _FakeVerifier(reject_types=set())  # confirm everything

    resp = chat.post("customer Ali Yılmaz called", [("NAME", "Ali Yılmaz")], verifier)
    body = resp.json()
    assert body["was_blocked"] is True
    assert body["blocked_types"] == ["NAME"]


def test_verify_not_enabled_skips_gemma(chat):
    # NAME -> BLOCK with verification OFF: Gemma is never called and BLOCK applies.
    chat.app.rulesdb.add_rule("NAME", action=Action.BLOCK, verify_with_gemma=False)
    verifier = _FakeVerifier(reject_types={"NAME"})  # would reject if called

    resp = chat.post("customer Ali Yılmaz called", [("NAME", "Ali Yılmaz")], verifier)
    body = resp.json()
    assert body["was_blocked"] is True             # block still applied
    assert verifier.calls == []                    # verification skipped (type opted out)
