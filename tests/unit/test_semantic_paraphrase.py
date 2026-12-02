# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Semantic rule variations ("Improve") come from the vision model in the Local Zone.

* ``LiteLLMClient.paraphrase`` sends a text-only request (the rule example and intent)
  through the inference middleware with thinking off, a bounded output and its own
  timeout, and returns a list of strings or raises ``ParaphraseUnavailable``.
* ``semantic_rules`` holds no Bedrock reference; the engine has no Bedrock attribute.
* Every generated variation is screened with Layer 1; one with a finding is dropped and
  only counted. A failed paraphrase call or screen stores nothing.
* ``POST /admin/semantic-rules/improve`` improves the rules named in ``rule_ids`` or,
  without a body, every authored rule; an unknown id gives a 404 with a constant message.

Synthetic values only.
"""
from __future__ import annotations

import inspect
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from fastapi.testclient import TestClient

import orchestrator.app as app_module
from orchestrator import litellm_client as litellm_module
from orchestrator import semantic_rules
from orchestrator.gliner_detector import DetectionUnavailable
from orchestrator.litellm_client import LiteLLMClient, ParaphraseUnavailable
from orchestrator.semantic_rules import SemanticRuleEngine, SemanticRuleError
from rulesdb import RulesDBClient
from throwaway import _throwaway_secret
from vectordb.client import VectorDBClient

SEED = "physical description near a location"
INTENT = "appearance and place"
PII_NAME = "Martha Rivera"
MARKER = "MARKER-7731"


# --------------------------------------------------------------------------- #
# LiteLLMClient.paraphrase
# --------------------------------------------------------------------------- #
def _client(completion):
    return LiteLLMClient(base_url="http://vision.invalid/v1", api_key=_throwaway_secret(),
                         vision_model="gemma-test", completion_fn=completion)


def test_paraphrase_sends_only_the_example_and_intent_as_text():
    payloads = []

    def completion(payload):
        payloads.append(payload)
        return 'Here: ["a tall person in red nearby", "someone in a red coat on a street"]'

    result = _client(completion).paraphrase(SEED, INTENT, 2)
    assert result == ["a tall person in red nearby", "someone in a red coat on a street"]
    [payload] = payloads
    assert payload["model"] == "gemma-test"
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["max_tokens"] == 400
    [message] = payload["messages"]
    assert isinstance(message["content"], str)            # text only, no image part
    assert f"<<<\n{SEED}\n>>>" in message["content"]
    assert f"Rule intent: {INTENT}" in message["content"]
    assert "JSON array of 2 strings" in message["content"]


def test_paraphrase_leaves_out_an_empty_intent_and_caps_the_count():
    payloads = []
    _client(lambda p: payloads.append(p) or "[]").paraphrase(SEED, "", 50)
    content = payloads[0]["messages"][0]["content"]
    assert "Rule intent" not in content
    assert f"JSON array of {litellm_module.PARAPHRASE_MAX_COUNT} strings" in content


def test_paraphrase_keeps_only_non_empty_strings_of_bounded_length():
    long_text = "x" * (litellm_module.PARAPHRASE_MAX_CHARS + 50)
    result = _client(lambda p: f'["  one  ", "", 7, null, "{long_text}"]').paraphrase(SEED)
    assert result == ["one", "x" * litellm_module.PARAPHRASE_MAX_CHARS]


@pytest.mark.parametrize("reply", ["", "no array here", "[not json", '{"a": 1}'])
def test_paraphrase_raises_on_a_reply_without_a_json_array(reply):
    with pytest.raises(ParaphraseUnavailable):
        _client(lambda p: reply).paraphrase(SEED)


def test_paraphrase_raises_a_constant_error_when_the_call_fails(caplog):
    def completion(_payload):
        raise requests.ConnectionError(MARKER)

    with caplog.at_level(logging.WARNING), pytest.raises(ParaphraseUnavailable) as info:
        _client(completion).paraphrase(SEED, INTENT)
    assert MARKER not in str(info.value)
    assert MARKER not in caplog.text
    assert "ConnectionError" in caplog.text


def test_paraphrase_without_a_configured_model_makes_no_call(monkeypatch):
    monkeypatch.setattr(litellm_module, "_cognito_m2m_configured", lambda: False)
    calls = []
    client = LiteLLMClient(base_url="http://vision.invalid/v1", api_key="",
                           completion_fn=lambda p: calls.append(p) or "[]")
    monkeypatch.setattr(client, "api_key", "")
    assert client.enabled is False
    with pytest.raises(ParaphraseUnavailable):
        client.paraphrase(SEED)
    assert calls == []


def test_paraphrase_uses_the_inference_token_and_its_own_timeout(monkeypatch):
    monkeypatch.delenv("LITELLM_MASTER_KEY", raising=False)
    monkeypatch.delenv("LITELLM_API_KEY", raising=False)
    monkeypatch.setenv("PARAPHRASE_TIMEOUT", "42")
    seen = {}

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": '["one"]'}}]}

    def post(url, data=None, headers=None, timeout=None):
        seen.update(url=url, headers=headers, timeout=timeout)
        return _Resp()

    monkeypatch.setattr(litellm_module.requests, "post", post)
    token = _throwaway_secret()
    client = LiteLLMClient(base_url="http://vision.invalid/v1", api_key="",
                           token_provider=lambda: token)
    assert client.paraphrase(SEED) == ["one"]
    assert seen["url"] == "http://vision.invalid/v1/chat/completions"
    assert seen["headers"]["Authorization"] == f"Bearer {token}"
    assert seen["timeout"] == 42.0


# --------------------------------------------------------------------------- #
# The engine: no Bedrock, screened variations
# --------------------------------------------------------------------------- #
class _FakeParaphraser:
    def __init__(self, variations=("variation one", "variation two"), error=None):
        self.variations = list(variations)
        self.error = error
        self.calls = []

    def paraphrase(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.error is not None:
            raise self.error
        return list(self.variations)


def _engine(paraphraser=None):
    return SemanticRuleEngine(VectorDBClient(dim=3, rules_dim=3),
                              embed_fn=lambda t: [1.0, 0.0, 0.0], paraphraser=paraphraser)


def _no_findings(_text):
    return []


def test_semantic_rules_module_has_no_bedrock_reference():
    source = Path(inspect.getfile(semantic_rules)).read_text(encoding="utf-8")
    assert "bedrock" not in source.lower()


def test_the_engine_has_no_bedrock_attribute_or_parameter():
    engine = _engine(_FakeParaphraser())
    assert not any("bedrock" in name.lower() for name in vars(engine))
    assert not any("bedrock" in name.lower()
                   for name in inspect.signature(SemanticRuleEngine).parameters)


def test_the_paraphraser_receives_the_example_and_intent_only():
    paraphraser = _FakeParaphraser()
    engine = _engine(paraphraser)
    rid = engine.add_rule(SEED, "BLOCK", INTENT, metadata={"entity_type": "OTHER"})
    engine.improve(engine.list_rules(), screen=_no_findings, variations_per_rule=3)
    assert paraphraser.calls == [((SEED, INTENT, 3), {})]
    assert rid not in repr(paraphraser.calls)


def test_a_variation_with_a_layer1_finding_is_dropped_and_counted():
    paraphraser = _FakeParaphraser(["clean variation", f"{PII_NAME} in a red coat"])
    engine = _engine(paraphraser)
    engine.add_rule(SEED, "BLOCK", INTENT)
    screened = []

    def screen(text):
        screened.append(text)
        return [{"type": "NAME"}] if PII_NAME in text else []

    result = engine.improve(engine.list_rules(), screen=screen)
    assert screened == ["clean variation", f"{PII_NAME} in a red coat"]
    assert result.dropped_for_pii == 1
    assert [r["example_text"] for r in result.created] == ["clean variation"]
    assert PII_NAME not in repr(engine.list_rules())


def test_a_failed_screen_stores_nothing():
    engine = _engine(_FakeParaphraser())
    engine.add_rule(SEED, "BLOCK", INTENT)

    def screen(_text):
        raise DetectionUnavailable("down")

    with pytest.raises(DetectionUnavailable):
        engine.improve(engine.list_rules(), screen=screen)
    assert engine.count() == 1


def test_a_failed_paraphrase_call_raises_and_stores_nothing():
    engine = _engine(_FakeParaphraser(error=ParaphraseUnavailable("the paraphrase call failed")))
    engine.add_rule(SEED, "BLOCK", INTENT)
    engine.add_rule("a second seed", "FLAG", "")
    with pytest.raises(SemanticRuleError):
        engine.improve(engine.list_rules(), screen=_no_findings)
    assert engine.count() == 2


def test_variations_drop_the_seed_duplicates_and_extra_items():
    engine = _engine(_FakeParaphraser([SEED.upper(), "one", "ONE", "two", "three"]))
    engine.add_rule(SEED, "BLOCK", INTENT)
    result = engine.improve(engine.list_rules(), screen=_no_findings, variations_per_rule=2)
    assert [r["example_text"] for r in result.created] == ["one", "two"]


# --------------------------------------------------------------------------- #
# POST /admin/semantic-rules/improve
# --------------------------------------------------------------------------- #
class _NameDetector:
    """Finds the synthetic name; ``down_on`` makes detection fail for matching text."""

    configured = True

    def __init__(self, down_on=None):
        self.down_on = down_on

    def detect(self, text):
        if self.down_on and self.down_on in text:
            raise DetectionUnavailable("down")
        start = text.find(PII_NAME)
        if start < 0:
            return []
        return [{"type": "NAME", "text": PII_NAME, "start": start,
                 "end": start + len(PII_NAME), "score": 0.99}]


class _CountingBedrock:
    def __init__(self):
        self.calls = 0

    def invoke(self, *_args, **_kwargs):
        self.calls += 1
        return "[]"


@pytest.fixture
def api(monkeypatch):
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module, "rulesdb", RulesDBClient())
    monkeypatch.setattr(app_module, "detector", _NameDetector())
    bedrock = _CountingBedrock()
    monkeypatch.setattr(app_module, "bedrock", bedrock)
    paraphraser = _FakeParaphraser()

    def use(paraphraser_obj):
        engine = _engine(paraphraser_obj)
        monkeypatch.setattr(app_module, "semantic_engine", engine)
        return engine

    engine = use(paraphraser)
    return SimpleNamespace(client=TestClient(app_module.app), engine=engine,
                           paraphraser=paraphraser, bedrock=bedrock, use=use,
                           monkeypatch=monkeypatch)


def _add(api, example, description=""):
    resp = api.client.post("/admin/semantic-rules", json={
        "example_text": example, "action": "BLOCK", "description": description})
    assert resp.status_code == 200
    return resp.json()["rule_id"]


def _generated(engine):
    return [r for r in engine.list_rules() if (r.get("metadata") or {}).get("generated")]


def test_without_a_body_every_authored_rule_is_improved(api):
    _add(api, SEED, INTENT)
    _add(api, "a second seed")
    resp = api.client.post("/admin/semantic-rules/improve")
    assert resp.status_code == 200
    assert resp.json()["created"] == 4
    assert len(api.paraphraser.calls) == 2
    assert api.bedrock.calls == 0


def test_rule_ids_improve_only_the_named_rules(api):
    first = _add(api, SEED, INTENT)
    _add(api, "a second seed")
    resp = api.client.post("/admin/semantic-rules/improve", json={"rule_ids": [first]})
    assert resp.status_code == 200
    assert resp.json()["created"] == 2
    assert [call[0][0] for call in api.paraphraser.calls] == [SEED]
    assert {r["metadata"]["parent_rule_id"] for r in _generated(api.engine)} == {first}


def test_a_named_generated_rule_is_not_used_as_a_seed(api):
    first = _add(api, SEED, INTENT)
    api.client.post("/admin/semantic-rules/improve", json={"rule_ids": [first]})
    generated_ids = [r["rule_id"] for r in _generated(api.engine)]
    api.paraphraser.calls.clear()
    resp = api.client.post("/admin/semantic-rules/improve", json={"rule_ids": generated_ids})
    assert resp.status_code == 200
    assert resp.json()["created"] == 0
    assert api.paraphraser.calls == []


def test_an_unknown_rule_id_is_a_404_with_a_constant_message(api):
    first = _add(api, SEED, INTENT)
    resp = api.client.post("/admin/semantic-rules/improve",
                           json={"rule_ids": [first, MARKER]})
    assert resp.status_code == 404
    assert resp.json()["detail"] == "One or more semantic rules were not found."
    assert MARKER not in resp.text
    assert api.paraphraser.calls == []


def test_an_empty_rule_id_list_is_rejected(api):
    _add(api, SEED, INTENT)
    assert api.client.post("/admin/semantic-rules/improve",
                           json={"rule_ids": []}).status_code == 422
    assert api.paraphraser.calls == []


def test_a_variation_with_pii_is_dropped_and_only_counted(api, caplog):
    api.paraphraser.variations = ["clean variation", f"{PII_NAME} in a red coat"]
    _add(api, SEED, INTENT)
    with caplog.at_level(logging.INFO):
        resp = api.client.post("/admin/semantic-rules/improve")
    assert resp.status_code == 200
    body = resp.json()
    assert body["created"] == 1 and body["dropped_for_pii"] == 1
    assert PII_NAME not in resp.text
    assert PII_NAME not in caplog.text
    assert "dropped 1 variation" in caplog.text
    assert PII_NAME not in repr(api.engine.list_rules())


def test_detection_down_on_a_variation_stores_nothing(api):
    api.paraphraser.variations = ["variation one"]
    _add(api, SEED, INTENT)
    api.monkeypatch.setattr(app_module, "detector", _NameDetector(down_on="variation"))
    resp = api.client.post("/admin/semantic-rules/improve")
    assert resp.status_code == 503
    assert resp.json()["detail"] == "PII detection is unavailable; no variation was stored."
    assert _generated(api.engine) == []


@pytest.mark.parametrize("down", ["unreachable", "unconfigured"])
def test_vision_down_gives_the_constant_failure_and_no_bedrock_call(api, monkeypatch, down):
    if down == "unreachable":
        def completion(_payload):
            raise requests.ConnectionError(MARKER)
        client = LiteLLMClient(base_url="http://vision.invalid/v1",
                               api_key=_throwaway_secret(), completion_fn=completion)
    else:
        monkeypatch.setattr(litellm_module, "_cognito_m2m_configured", lambda: False)
        client = LiteLLMClient(base_url="http://vision.invalid/v1", api_key="")
        monkeypatch.setattr(client, "api_key", "")
        assert client.enabled is False
    engine = api.use(client)
    _add(api, SEED, INTENT)

    resp = api.client.post("/admin/semantic-rules/improve")
    assert resp.status_code == 502
    assert resp.json()["detail"] == "Semantic rule could not be processed."
    assert MARKER not in resp.text
    assert api.bedrock.calls == 0
    assert engine.count() == 1          # the rule itself was created without variations


def test_the_app_wires_the_vision_client_as_the_paraphraser():
    assert app_module.semantic_engine.paraphraser is app_module.vision_client
