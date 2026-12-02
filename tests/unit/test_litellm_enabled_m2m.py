"""LiteLLMClient.enabled must count a Cognito M2M client as a credential.

deploy.py writes no LITELLM_MASTER_KEY: the Backend authenticates to the inference
hosts with Cognito M2M tokens. ``enabled`` must therefore accept a configured M2M
client as well as an API key; otherwise the vision tier (faces, signatures) would be
off on deployed stacks.
"""
import secrets

from orchestrator import litellm_client as lc


def _clear(monkeypatch):
    for k in ("LITELLM_MASTER_KEY", "LITELLM_API_KEY",
              "COGNITO_M2M_CLIENT_ID", "COGNITO_M2M_CLIENT_SECRET"):
        monkeypatch.delenv(k, raising=False)


def test_disabled_without_base_url(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setattr(lc, "_cognito_m2m_configured", lambda: True)
    c = lc.LiteLLMClient(base_url="")
    c.base_url = ""
    assert c.enabled is False


def test_enabled_with_m2m_and_no_static_key(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setattr(lc, "_cognito_m2m_configured", lambda: True)
    c = lc.LiteLLMClient(base_url="http://vl-host:8000/v1")
    assert c.enabled is True


def test_disabled_without_any_credential(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setattr(lc, "_cognito_m2m_configured", lambda: False)
    c = lc.LiteLLMClient(base_url="http://vl-host:8000/v1")
    assert c.enabled is False


def test_enabled_with_static_key(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setattr(lc, "_cognito_m2m_configured", lambda: False)
    c = lc.LiteLLMClient(base_url="http://vl-host:8000/v1",
                         api_key=secrets.token_urlsafe(16))
    assert c.enabled is True


def test_enabled_with_injected_token_provider(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setattr(lc, "_cognito_m2m_configured", lambda: False)
    c = lc.LiteLLMClient(base_url="http://vl-host:8000/v1",
                         token_provider=lambda: secrets.token_urlsafe(16))
    assert c.enabled is True
