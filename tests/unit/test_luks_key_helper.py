# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""scripts/luks/luks_key.py: the Backend's boot-time LUKS key fetch.

It must write the key - and only the key - to stdout (a pipe into cryptsetup),
authenticate to Vault with the Backend's M2M token for scope pii-firewall/vault,
verify Vault's certificate against the deploy CA, revoke its Vault token, refuse
any KV path but a LUKS key, and report failures on stderr without values.
"""
from __future__ import annotations

import importlib.util
import json
import secrets
from types import SimpleNamespace

import pytest

from deploy_test_support import REPO_ROOT

_PATH = REPO_ROOT / "scripts" / "luks" / "luks_key.py"
# Random per run (no literal credentials in tests).
_M2M_JWT = "eyJ" + secrets.token_urlsafe(12)
_VAULT_TOK = "hvs." + secrets.token_urlsafe(12)


@pytest.fixture
def helper():
    spec = importlib.util.spec_from_file_location("pii_fw_luks_key", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Pool:
    def __init__(self, calls, key, *, kv_status=200):
        self.calls, self.key, self.kv_status = calls, key, kv_status

    def request(self, method, url, **kwargs):
        self.calls.append(SimpleNamespace(method=method, url=url, **kwargs))
        if url.endswith("/oauth2/token"):
            body = {"access_token": _M2M_JWT, "expires_in": 3600}
        elif url.endswith("/v1/auth/jwt/login"):
            body = {"auth": {"client_token": _VAULT_TOK, "lease_duration": 900}}
        elif "/v1/kv/data/" in url:
            if self.kv_status != 200:
                return SimpleNamespace(status=self.kv_status, data=b"{}")
            body = {"data": {"data": {"key": self.key}}}
        else:
            body = {}
        return SimpleNamespace(status=200, data=json.dumps(body).encode())


@pytest.fixture
def env_file(tmp_path):
    path = tmp_path / "pii-firewall.env"
    path.write_text("\n".join([
        "AWS_REGION=eu-central-1",
        "COGNITO_USER_POOL_ID=eu-central-1_TestPool1",
        "COGNITO_M2M_CLIENT_ID=m2mclient",
        "COGNITO_DOMAIN=pool.auth.eu-central-1.amazoncognito.com",
        "VAULT_ADDR=https://10.0.2.200:8200",
        "VAULT_CACERT=/etc/pii-firewall/tls/db-ca.crt",
    ]) + "\n")
    return str(path)


def _wire(helper, monkeypatch, key, **kw):
    calls, pools = [], []

    def pool(ca_file):
        pools.append(ca_file)
        return _Pool(calls, key, **kw)

    monkeypatch.setattr(helper, "_pool", pool)
    monkeypatch.setattr(helper, "m2m_secret", lambda env: secrets.token_urlsafe(24))
    return calls, pools


def test_prints_only_the_key_and_revokes_its_token(helper, monkeypatch, capsys, env_file):
    key = secrets.token_urlsafe(66)
    calls, pools = _wire(helper, monkeypatch, key)
    assert helper.main(["--env-file", env_file, "pii-firewall/luks/backend"]) == 0
    out = capsys.readouterr()
    assert out.out == key and out.err == ""
    token_req = next(c for c in calls if c.url.endswith("/oauth2/token"))
    assert token_req.fields["scope"] == "pii-firewall/vault"
    login = next(c for c in calls if c.url.endswith("/v1/auth/jwt/login"))
    assert json.loads(login.body) == {"role": "pii-firewall-backend", "jwt": _M2M_JWT}
    assert any(c.url.endswith("/v1/auth/token/revoke-self") for c in calls)
    # Vault is verified against the deploy CA; Cognito against the system store.
    assert "/etc/pii-firewall/tls/db-ca.crt" in pools and None in pools


def test_a_vault_refusal_prints_nothing_on_stdout(helper, monkeypatch, capsys, env_file):
    _wire(helper, monkeypatch, "unused", kv_status=403)
    assert helper.main(["--env-file", env_file, "pii-firewall/luks/backend"]) == 1
    out = capsys.readouterr()
    assert out.out == "" and "KeyFetchError" in out.err


@pytest.mark.parametrize("path", ["pii-firewall/hmac", "pii-firewall/tokens/x",
                                  "pii-firewall/luks/../hmac", "kv/pii-firewall/luks/backend"])
def test_only_luks_key_paths_are_accepted(helper, monkeypatch, capsys, env_file, path):
    calls, _ = _wire(helper, monkeypatch, "unused")
    assert helper.main(["--env-file", env_file, path]) == 2
    assert calls == [] and capsys.readouterr().out == ""


def test_plain_http_vault_is_refused(helper, monkeypatch, capsys, tmp_path, env_file):
    text = open(env_file).read().replace("https://10.0.2.200", "http://10.0.2.200")
    path = tmp_path / "http.env"
    path.write_text(text)
    _wire(helper, monkeypatch, "unused")
    assert helper.main(["--env-file", str(path), "pii-firewall/luks/backend"]) == 1
    assert capsys.readouterr().out == ""
