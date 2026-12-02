# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Tests for how the generative/vision egress hop authenticates.

WHY THIS FILE EXISTS
--------------------
A ``client_credentials`` token expires about every hour, so a header resolved ONCE
at proxy start (``extra_headers`` from ``os.environ/...``) would work for an hour
after each deploy and then be refused. The token is set per request on both code
paths, and both are checked here:

  * ``orchestrator/litellm_client.py`` - the DEPLOYED path. deploy.py points
    ``LITELLM_BASE_URL`` straight at the VL host's ``auth_middleware.py``, so the
    client sets ``Authorization`` itself, per request.
  * ``backend/litellm_m2m_hook.py`` - the path for the optional LiteLLM-proxy
    topology, via the proxy's ``async_pre_call_hook``.

Plus the config file itself, because a stale ``extra_headers`` block left behind
would silently take precedence over the hook for whoever starts the proxy.
"""
from __future__ import annotations

from pathlib import Path

import yaml

import litellm_m2m_hook
from orchestrator import cognito_m2m
from orchestrator.litellm_client import LiteLLMClient
from throwaway import _throwaway_secret


_PROXY_KEY = _throwaway_secret()

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG = _REPO_ROOT / "backend" / "litellm_config.yaml"


class _FakeResp:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise AssertionError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def _completion_payload(text="[]"):
    return {"choices": [{"message": {"content": text}}]}


# --------------------------------------------------------------------------- #
# litellm_client.py - the deployed path
# --------------------------------------------------------------------------- #
def _capture_post(monkeypatch, module):
    captured = {}

    def fake_post(url, data=None, headers=None, timeout=None):
        captured["url"] = url
        captured["headers"] = dict(headers or {})
        return _FakeResp(_completion_payload())

    monkeypatch.setattr(module.requests, "post", fake_post)
    return captured


def test_a_fresh_token_is_minted_for_every_request(monkeypatch):
    """Per request, not per client: a long-lived client must not go stale.

    The orchestrator builds one LiteLLMClient at import time and keeps it for the
    life of the process, so a token captured in ``__init__`` would expire while
    the client stayed in use.
    """
    import orchestrator.litellm_client as mod

    captured = _capture_post(monkeypatch, mod)
    minted = []

    def token_provider():
        minted.append(f"token-{len(minted)}")
        return minted[-1]

    client = LiteLLMClient(
        base_url="http://vl-host:8000/v1", api_key=None, token_provider=token_provider
    )
    client._http_chat_completion({"model": "gemma-4-e2b-it", "messages": []})
    assert captured["headers"]["Authorization"] == "Bearer token-0"

    client._http_chat_completion({"model": "gemma-4-e2b-it", "messages": []})
    assert captured["headers"]["Authorization"] == "Bearer token-1"
    assert len(minted) == 2


def test_the_token_is_sent_in_authorization_only(monkeypatch):
    import orchestrator.litellm_client as mod

    captured = _capture_post(monkeypatch, mod)
    client = LiteLLMClient(
        base_url="http://vl-host:8000/v1", api_key=None, token_provider=lambda: "tok"
    )
    client._http_chat_completion({"model": "gemma-4-e2b-it", "messages": []})
    assert captured["headers"]["Authorization"] == "Bearer tok"
    assert [k for k, v in captured["headers"].items() if "tok" in str(v)] == ["Authorization"]


def test_an_explicit_litellm_key_takes_precedence_over_a_token(monkeypatch):
    """The LiteLLM-proxy topology: the proxy validates its own master key.

    Precedence is explicit rather than guessed, so an operator who sets
    LITELLM_MASTER_KEY gets exactly that key on the wire.
    """
    import orchestrator.litellm_client as mod

    captured = _capture_post(monkeypatch, mod)
    called = []
    client = LiteLLMClient(
        base_url="http://127.0.0.1:4000/v1",
        api_key=_PROXY_KEY,
        token_provider=lambda: called.append(1) or "tok",
    )
    client._http_chat_completion({"model": "chat-default", "messages": []})
    assert captured["headers"]["Authorization"] == f"Bearer {_PROXY_KEY}"
    assert called == [], "a token was minted even though a proxy key was configured"


def test_no_authorization_header_when_no_credential_is_available(monkeypatch):
    """A missing credential must not become a malformed header."""
    import orchestrator.litellm_client as mod

    captured = _capture_post(monkeypatch, mod)
    client = LiteLLMClient(
        base_url="http://vl-host:8000/v1", api_key=None, token_provider=lambda: None
    )
    client._http_chat_completion({"model": "gemma-4-e2b-it", "messages": []})
    assert "Authorization" not in captured["headers"]


def test_control_bytes_are_stripped_from_the_token(monkeypatch):
    """A CR/LF in a header value could split the request."""
    import orchestrator.litellm_client as mod

    captured = _capture_post(monkeypatch, mod)
    client = LiteLLMClient(
        base_url="http://vl-host:8000/v1",
        api_key=None,
        token_provider=lambda: "good\r\nX-Injected: yes",
    )
    client._http_chat_completion({"model": "gemma-4-e2b-it", "messages": []})
    value = captured["headers"]["Authorization"]
    assert value == "Bearer goodX-Injected: yes"
    assert not set(value) & {"\r", "\n", "\x00"}


def test_the_default_token_provider_asks_for_the_inference_scope(monkeypatch):
    """Least privilege: the inference hop requests the inference scope only."""
    import orchestrator.litellm_client as mod

    asked = []
    monkeypatch.setattr(mod, "get_token_or_none", lambda scope: asked.append(scope) or "tok")
    captured = _capture_post(monkeypatch, mod)
    client = LiteLLMClient(base_url="http://vl-host:8000/v1", api_key=None)
    client._http_chat_completion({"model": "gemma-4-e2b-it", "messages": []})
    assert asked == [cognito_m2m.SCOPE_INFERENCE]


def test_there_is_no_key_header_override():
    """The middleware reads only Authorization, so the header is not configurable."""
    source = (_REPO_ROOT / "backend" / "orchestrator" / "litellm_client.py").read_text()
    assert "LITELLM_KEY_HEADER" not in source
    assert "key_header" not in source


# --------------------------------------------------------------------------- #
# litellm_m2m_hook.py - the proxy topology
# --------------------------------------------------------------------------- #
def test_the_hook_sets_a_fresh_authorization_header(monkeypatch):
    minted = []
    monkeypatch.setattr(
        litellm_m2m_hook, "get_token_or_none",
        lambda scope: minted.append(scope) or f"token-{len(minted) - 1}",
    )
    data = litellm_m2m_hook.inject_m2m_authorization({"model": "pii-detect-vision"})
    assert data["extra_headers"]["Authorization"] == "Bearer token-0"
    assert minted == [cognito_m2m.SCOPE_INFERENCE]

    data = litellm_m2m_hook.inject_m2m_authorization(data)
    assert data["extra_headers"]["Authorization"] == "Bearer token-1", (
        "the hook reused a token, so the proxy would 401 an hour after starting"
    )


def test_the_hook_preserves_other_extra_headers(monkeypatch):
    monkeypatch.setattr(litellm_m2m_hook, "get_token_or_none", lambda scope: "tok")
    data = litellm_m2m_hook.inject_m2m_authorization(
        {"extra_headers": {"X-Request-Id": "abc"}}
    )
    assert data["extra_headers"]["X-Request-Id"] == "abc"
    assert data["extra_headers"]["Authorization"] == "Bearer tok"


def test_the_hook_leaves_the_header_absent_when_no_token_is_available(monkeypatch):
    monkeypatch.setattr(litellm_m2m_hook, "get_token_or_none", lambda scope: None)
    data = litellm_m2m_hook.inject_m2m_authorization({"model": "x"})
    assert "extra_headers" not in data or "Authorization" not in data["extra_headers"]


def test_the_hook_tolerates_a_missing_or_malformed_extra_headers(monkeypatch):
    monkeypatch.setattr(litellm_m2m_hook, "get_token_or_none", lambda scope: "tok")
    assert litellm_m2m_hook.inject_m2m_authorization(None)["extra_headers"][
        "Authorization"
    ] == "Bearer tok"
    # A non-dict extra_headers from somewhere else must not crash the call.
    data = litellm_m2m_hook.inject_m2m_authorization({"extra_headers": "nonsense"})
    assert data["extra_headers"]["Authorization"] == "Bearer tok"


def test_the_hook_strips_control_bytes(monkeypatch):
    monkeypatch.setattr(
        litellm_m2m_hook, "get_token_or_none", lambda scope: "good\r\nX-Injected: 1"
    )
    data = litellm_m2m_hook.inject_m2m_authorization({})
    value = data["extra_headers"]["Authorization"]
    assert not set(value) & {"\r", "\n", "\x00"}


def test_the_hook_class_exposes_the_litellm_entry_point():
    """LiteLLM calls ``async_pre_call_hook``; the instance it loads must have it."""
    instance = litellm_m2m_hook.proxy_handler_instance
    assert isinstance(instance, litellm_m2m_hook.M2MAuthHook)
    assert callable(getattr(instance, "async_pre_call_hook", None))


def test_the_hook_coroutine_returns_the_mutated_data(monkeypatch):
    import asyncio

    monkeypatch.setattr(litellm_m2m_hook, "get_token_or_none", lambda scope: "tok")
    result = asyncio.run(
        litellm_m2m_hook.proxy_handler_instance.async_pre_call_hook(
            user_api_key_dict=None, cache=None, data={"model": "x"},
            call_type="completion",
        )
    )
    assert result["extra_headers"]["Authorization"] == "Bearer tok"


# --------------------------------------------------------------------------- #
# litellm_config.yaml
# --------------------------------------------------------------------------- #
def _config() -> dict:
    return yaml.safe_load(_CONFIG.read_text(encoding="utf-8"))


def test_the_config_registers_the_token_refresh_hook():
    settings = _config()["litellm_settings"]
    assert settings["callbacks"] == "litellm_m2m_hook.proxy_handler_instance"


def test_no_model_carries_a_statically_resolved_auth_header():
    """A leftover extra_headers block would override the hook and expire silently."""
    for model in _config()["model_list"]:
        params = model["litellm_params"]
        headers = params.get("extra_headers") or {}
        assert headers == {}, model["model_name"]


def test_the_config_reads_no_credential_header_from_the_environment():
    config = _config()
    for model in config["model_list"]:
        for key, value in model["litellm_params"].items():
            if key != "api_base" and key != "aws_region_name":
                assert not str(value).startswith("os.environ/"), (model["model_name"], key)
