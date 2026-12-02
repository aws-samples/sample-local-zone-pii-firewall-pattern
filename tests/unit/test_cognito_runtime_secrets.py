# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Cognito client secrets are fetched by the Backend at runtime and held in memory.

No client secret travels through SSM command parameters or sits in
/etc/pii-firewall.env: the Backend calls DescribeUserPoolClient with its instance role at startup; cognito_m2m
and the hosted-UI code exchange read the in-memory copy; the backend-side check
scripts do the same fetch.
"""
from __future__ import annotations

import importlib.util
import secrets
import sys
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from orchestrator import cognito_m2m, cognito_secrets

_CHECKS = Path(__file__).resolve().parents[2] / "scripts" / "backend-checks"
POOL = "eu-central-1_TestPool1"


class _Cognito:
    def __init__(self, table, fail=None):
        self.table, self.fail, self.calls = table, fail, []

    def describe_user_pool_client(self, UserPoolId, ClientId):
        self.calls.append((UserPoolId, ClientId))
        if self.fail:
            raise self.fail
        return {"UserPoolClient": {"ClientId": ClientId,
                                   "ClientSecret": self.table.get(ClientId)}}


@pytest.fixture(autouse=True)
def _clean():
    cognito_secrets.reset()
    yield
    cognito_secrets.reset()


def test_secrets_are_fetched_per_client_and_kept_in_memory():
    table = {"browser": secrets.token_urlsafe(32), "m2m": secrets.token_urlsafe(32)}
    fake = _Cognito(table)
    got = cognito_secrets.fetch(POOL, ["browser", "m2m"], client=fake)
    assert got == table
    assert fake.calls == [(POOL, "browser"), (POOL, "m2m")]
    assert cognito_secrets.get("m2m") == table["m2m"]


def test_a_failed_call_raises_and_stores_nothing():
    table = {"browser": secrets.token_urlsafe(32)}
    with pytest.raises(cognito_secrets.CognitoSecretError, match="m2m"):
        cognito_secrets.fetch(POOL, ["browser", "m2m"], client=_Cognito(table))
    assert cognito_secrets.get("browser") is None
    with pytest.raises(cognito_secrets.CognitoSecretError, match="ClientError"):
        cognito_secrets.fetch(POOL, ["browser"], client=_Cognito(table, ClientError({"Error": {"Code": "AccessDeniedException", "Message": "denied"}}, "DescribeUserPoolClient")))


def test_the_region_comes_from_the_pool_id():
    assert cognito_secrets.region_from_pool_id(POOL) == "eu-central-1"
    assert cognito_secrets.region_from_pool_id("garbage") is None
    seen = {}

    def factory(region):
        seen["region"] = region
        return _Cognito({"c": secrets.token_urlsafe(16)})

    cognito_secrets.fetch(POOL, ["c"], client_factory=factory)
    assert seen["region"] == "eu-central-1"


def test_load_from_env_resolves_both_client_ids():
    table = {"browser": secrets.token_urlsafe(32), "m2m": secrets.token_urlsafe(32)}
    fake = _Cognito(table)
    cognito_secrets.load_from_env({"COGNITO_USER_POOL_ID": POOL, "COGNITO_CLIENT_ID": "browser",
                                   "COGNITO_M2M_CLIENT_ID": "m2m"}, client=fake)
    assert {c for _, c in fake.calls} == {"browser", "m2m"}


def test_the_m2m_provider_uses_the_in_memory_secret(monkeypatch):
    monkeypatch.delenv("COGNITO_M2M_CLIENT_SECRET", raising=False)
    value = secrets.token_urlsafe(32)
    sent = {}

    class _Resp:
        status_code = 200

        def json(self):
            return {"access_token": secrets.token_urlsafe(20), "expires_in": 3600}

    def post(url, data=None, auth=None, headers=None, timeout=None):
        sent["auth"] = auth
        return _Resp()

    provider = cognito_m2m.CognitoM2MTokenProvider(
        domain="pool.auth.eu-central-1.amazoncognito.com", client_id="m2m", post_fn=post)
    assert not provider.configured           # nothing loaded yet, no env fallback
    cognito_secrets.put("m2m", value)        # what the startup fetch does
    assert provider.configured
    provider.token(cognito_m2m.SCOPE_INFERENCE)
    assert sent["auth"] == ("m2m", value)
    assert value not in str(provider.redacted())


def test_the_hosted_ui_code_exchange_reads_the_in_memory_secret(monkeypatch):
    import orchestrator.app as app_module

    value = secrets.token_urlsafe(32)
    monkeypatch.setenv("COGNITO_CLIENT_ID", "browser")
    monkeypatch.delenv("COGNITO_CLIENT_SECRET", raising=False)
    cognito_secrets.put("browser", value)
    settings = app_module.load_settings(app_module.load_startup_secrets({}))
    assert settings.cognito_client_secret == value


# --------------------------------------------------------------------------- #
# Backend-side check scripts use the same runtime fetch
# --------------------------------------------------------------------------- #
def _load_check(name):
    sys.path.insert(0, str(_CHECKS))
    spec = importlib.util.spec_from_file_location(f"pii_fw_{name}", _CHECKS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def backend_env(tmp_path, monkeypatch):
    env = tmp_path / "pii-firewall.env"
    env.write_text(f"COGNITO_USER_POOL_ID={POOL}\nCOGNITO_CLIENT_ID=browser\n"
                   "COGNITO_M2M_CLIENT_ID=m2m\n")
    monkeypatch.setenv("PII_FW_ENV_FILE", str(env))
    for var in ("COGNITO_USER_POOL_ID", "COGNITO_CLIENT_ID", "COGNITO_M2M_CLIENT_ID"):
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)
    return env


def test_prepare_backend_fetches_the_secrets_with_the_instance_role(backend_env, monkeypatch):
    common = _load_check("check_common")
    calls = []
    monkeypatch.setattr(cognito_secrets, "load_from_env", lambda *a, **k: calls.append(1))
    assert common.prepare_backend() is None
    assert calls == [1]


def test_prepare_backend_reports_a_failed_fetch(backend_env, monkeypatch):
    common = _load_check("check_common")

    def boom(*a, **k):
        raise cognito_secrets.CognitoSecretError("DescribeUserPoolClient failed (AccessDenied)")

    monkeypatch.setattr(cognito_secrets, "load_from_env", boom)
    assert "instance role" in common.prepare_backend()


def test_inference_health_check_mints_its_own_token(backend_env, monkeypatch, capsys):
    check = _load_check("inference_health_check")
    bearer = secrets.token_urlsafe(24)
    monkeypatch.setattr(cognito_secrets, "load_from_env", lambda *a, **k: {})
    monkeypatch.setattr(cognito_m2m, "get_token", lambda scope: bearer)
    seen = {}

    class _Resp:
        status_code = 200

    def get(url, headers=None, timeout=None, allow_redirects=True):
        seen.update(url=url, auth=headers["Authorization"], redirects=allow_redirects)
        return _Resp()

    monkeypatch.setattr("requests.get", get)
    assert check.main(["http://10.0.2.17:8000", "/health"]) == 0
    assert seen == {"url": "http://10.0.2.17:8000/health", "auth": f"Bearer {bearer}",
                    "redirects": False}
    out = capsys.readouterr().out
    assert out.strip() == "INFERENCE_HEALTH=PASS http=200" and bearer not in out


def test_inference_health_check_fails_on_a_redirect(backend_env, monkeypatch, capsys):
    check = _load_check("inference_health_check")
    monkeypatch.setattr(cognito_secrets, "load_from_env", lambda *a, **k: {})
    monkeypatch.setattr(cognito_m2m, "get_token", lambda scope: secrets.token_urlsafe(8))

    class _Resp:
        status_code = 302

    monkeypatch.setattr("requests.get", lambda *a, **k: _Resp())
    assert check.main(["http://10.0.2.17:8000", "/health"]) == 1
    assert "HTTP 302" in capsys.readouterr().out
    assert check.main(["http://10.0.2.17:8000", "health; rm"]) == 1
