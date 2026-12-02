# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Tests for multi-model selection: the /chat model override + allowlist guard.

Covers the three layers the feature spans:

  * ``BedrockClient._resolve_model_id`` / ``invoke`` -- a per-request override is
    used when allowlisted and rejected (fail-closed) otherwise, while the trusted
    server-configured default is always usable.
  * ``POST /chat`` -- forwards an allowlisted ``model`` to Bedrock, falls back to
    the server default when omitted, and rejects an unknown model with HTTP 400
    BEFORE any egress.
  * ``GET /`` -- the chat UI ships the model selector markup and the server injects
    the allowlist + default into the page runtime config.

The BedrockClient tests need no AWS SDK (a fake client is injected). The app/UI
tests are skipped cleanly when the web/runtime deps are absent.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from orchestrator.bedrock_client import (
    ALLOWED_MODELS,
    MODEL_PROVIDER_ORDER,
    BedrockClient,
    BedrockError,
    is_allowed_model,
    model_provider,
)

# A default vs. non-default pair, both drawn from the real allowlist.
_DEFAULT = "eu.anthropic.claude-opus-4-8"
_ALLOWED_NON_DEFAULT = "eu.anthropic.claude-sonnet-4-5-20250929-v1:0"


class _RecordingConverse:
    """Minimal fake ``bedrock-runtime`` client: records kwargs, returns fixed text."""

    def __init__(self, text: str = "ok") -> None:
        self.last_kwargs = None
        self.calls = 0
        self._text = text

    def converse(self, **kwargs):
        self.last_kwargs = kwargs
        self.calls += 1
        return {"output": {"message": {"content": [{"text": self._text}]}}}


# --------------------------------------------------------------------------
# BedrockClient: model override resolution + allowlist enforcement
# --------------------------------------------------------------------------
def test_default_model_is_allowlisted():
    # The advertised default MUST be selectable, else the UI's default 500s.
    assert is_allowed_model(_DEFAULT)
    assert is_allowed_model("totally.made.up") is False


def test_invoke_defaults_to_configured_model():
    fake = _RecordingConverse()
    client = BedrockClient(model_id=_DEFAULT, client=fake)
    client.invoke("hi", include_system_policy=False)
    assert fake.last_kwargs["modelId"] == _DEFAULT


def test_invoke_uses_allowlisted_override():
    fake = _RecordingConverse()
    client = BedrockClient(model_id=_DEFAULT, client=fake)
    client.invoke("hi", include_system_policy=False, model_id=_ALLOWED_NON_DEFAULT)
    assert fake.last_kwargs["modelId"] == _ALLOWED_NON_DEFAULT


@pytest.mark.parametrize("override", ["", None])
def test_invoke_empty_override_uses_default(override):
    fake = _RecordingConverse()
    client = BedrockClient(model_id=_DEFAULT, client=fake)
    client.invoke("hi", include_system_policy=False, model_id=override)
    assert fake.last_kwargs["modelId"] == _DEFAULT


def test_invoke_rejects_non_allowlisted_override_fail_closed():
    fake = _RecordingConverse()
    client = BedrockClient(model_id=_DEFAULT, client=fake)
    with pytest.raises(BedrockError):
        client.invoke("hi", include_system_policy=False, model_id="evil.injected.model")
    # Fail closed: the unapproved model was never invoked.
    assert fake.calls == 0


def test_invoke_allows_override_equal_to_untrusted_default():
    # A server-configured default that is NOT itself in the allowlist is still
    # trusted; an override equal to it must be accepted (the == self.model_id path).
    custom_default = "eu.anthropic.some-private-preview"
    assert custom_default not in ALLOWED_MODELS
    fake = _RecordingConverse()
    client = BedrockClient(model_id=custom_default, client=fake)
    client.invoke("hi", include_system_policy=False, model_id=custom_default)
    assert fake.last_kwargs["modelId"] == custom_default


# --------------------------------------------------------------------------
# Provider grouping (drives the UI's grouped dropdown)
# --------------------------------------------------------------------------
def test_model_provider_maps_known_namespaces():
    assert model_provider("eu.anthropic.claude-opus-5") == "Anthropic"
    assert model_provider("amazon.nova-pro-v1:0") == "Amazon"
    assert model_provider("eu.openai.gpt-5-5") == "OpenAI"
    assert model_provider("eu.meta.llama-4-scout-17b-instruct-v1:0") == "Meta"
    assert model_provider("eu.mistral.mistral-large-2-v1:0") == "Mistral"
    assert model_provider("eu.deepseek.r1-v1:0") == "DeepSeek"
    # Unknown namespace falls back to a catch-all group (never dropped).
    assert model_provider("eu.somenewco.model-x") == "Other"


def test_every_allowlisted_model_has_a_known_provider_group():
    # Guards against adding a model id whose namespace no group recognizes (which
    # would strand it under "Other" instead of a real provider header).
    for model_id in ALLOWED_MODELS:
        provider = model_provider(model_id)
        assert provider in MODEL_PROVIDER_ORDER, f"{model_id} -> {provider} (ungrouped)"


# --------------------------------------------------------------------------
# /chat endpoint + UI (needs the web/runtime stack)
# --------------------------------------------------------------------------
class _NoDetector:
    """Detector that finds no PII, so a clean message reaches Bedrock unchanged."""

    def detect(self, text):
        return []


class _ModelRecordingBedrock:
    """Fake orchestrator Bedrock: records the model id the handler forwarded."""

    def __init__(self) -> None:
        self.last_model_id = "UNSET"
        self.calls = 0

    def invoke(self, prompt, system_prompt=None, history=None, model_id=None, **_):
        self.last_model_id = model_id
        self.calls += 1
        return prompt


@pytest.fixture
def app_client(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    pytest.importorskip("boto3")
    pytest.importorskip("jwt")
    pytest.importorskip("multipart")

    from fastapi.testclient import TestClient

    import orchestrator.app as app_module
    from orchestrator.tokenizer import PIITokenizer
    from rulesdb.client import RulesDBClient

    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)  # dev posture: no auth gate
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module.settings, "chat_system_prompt", None)
    monkeypatch.setattr(app_module, "rulesdb", RulesDBClient())
    monkeypatch.setattr(app_module, "detector", _NoDetector())
    bedrock = _ModelRecordingBedrock()
    monkeypatch.setattr(app_module, "bedrock", bedrock)
    import os
    monkeypatch.setattr(app_module, "tokenizer", PIITokenizer(secret_key=os.environ.get("TEST_SECRET_KEY", "unit-test-secret")))

    return SimpleNamespace(client=TestClient(app_module.app), bedrock=bedrock)


def test_chat_forwards_allowlisted_model(app_client):
    resp = app_client.client.post(
        "/chat",
        json={"message": "hello there", "session_id": "s1", "model": _ALLOWED_NON_DEFAULT},
    )
    assert resp.status_code == 200
    assert app_client.bedrock.last_model_id == _ALLOWED_NON_DEFAULT


def test_chat_without_model_defaults_to_server_model(app_client):
    resp = app_client.client.post(
        "/chat", json={"message": "hello there", "session_id": "s1"}
    )
    assert resp.status_code == 200
    # Empty override => the handler passes None => BedrockClient uses its default.
    assert app_client.bedrock.last_model_id is None


def test_chat_rejects_unknown_model_with_400_before_egress(app_client):
    resp = app_client.client.post(
        "/chat",
        json={"message": "hello there", "session_id": "s1", "model": "evil.injected.model"},
    )
    assert resp.status_code == 400
    # Fail closed BEFORE any egress: Bedrock was never called.
    assert app_client.bedrock.calls == 0


def test_ui_ships_selector_and_injects_model_config(app_client):
    body = app_client.client.get("/").text
    # The selector markup ships in the page.
    assert 'id="modelSelector"' in body
    assert 'id="modelBtn"' in body
    # The server injected the whole allowlist (id + label) and a default into the
    # page runtime config, so the dropdown is a single source of truth.
    for model_id, label in ALLOWED_MODELS.items():
        assert model_id in body, f"config missing model id {model_id}"
        assert label in body, f"config missing model label {label}"
    assert "defaultModel" in body
    # Provider grouping metadata drives the dropdown's grouped headers.
    assert "modelProviderOrder" in body
    for provider in MODEL_PROVIDER_ORDER:
        assert provider in body, f"config missing provider group {provider}"
