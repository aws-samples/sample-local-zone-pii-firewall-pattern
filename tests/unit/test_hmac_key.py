# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The tokenization key comes from HashiCorp Vault and a bad one stops the app.

The key lives in Vault on the Vault host (``kv/pii-firewall/hmac``) and is read at
startup into memory only. ``HMAC_SECRET`` in the
environment stays a dev-only fallback, and outside dev mode a missing, short,
malformed or placeholder key -- or no Vault at all -- makes the import raise
``SystemExit`` with a clear ERROR.
"""
from __future__ import annotations

import base64
import importlib.util
import logging
import os
import secrets
import sys
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from orchestrator import cognito_secrets, hmac_key
from orchestrator.hmac_key import HmacKeyError, load_hmac_key
from orchestrator.vault_client import VaultClient, VaultError

_APP = Path(__file__).resolve().parents[2] / "backend" / "orchestrator" / "app.py"
_COGNITO_ENV = {
    "COGNITO_USER_POOL_ID": "eu-central-1_TestPool1",
    "COGNITO_CLIENT_ID": "browserclient",
    "COGNITO_DOMAIN": "pool.auth.eu-central-1.amazoncognito.com",
}


class FakeVault:
    """Answers ``kv_read`` like VaultClient; records the paths read."""

    def __init__(self, data=None, error: Exception | None = None):
        self.data = data
        self.error = error
        self.reads: list[str] = []

    def kv_read(self, path):
        self.reads.append(path)
        if self.error is not None:
            raise self.error
        return self.data


def _good(n: int = 32) -> tuple[FakeVault, bytes]:
    key = secrets.token_bytes(n)
    return FakeVault({"key": base64.b64encode(key).decode()}), key


def test_the_key_is_read_from_vault_and_decoded():
    vault, key = _good()
    loaded = load_hmac_key(dev_mode=False, environ={}, vault=vault)
    assert loaded.key == key and loaded.source == "vault" and not loaded.ephemeral
    assert vault.reads == ["pii-firewall/hmac"]


@pytest.mark.parametrize("value, reason", [
    ("", "empty"),
    (base64.b64encode(b"x" * 31).decode(), "31 bytes"),
    ("not base64 at all !!", "base64"),
    (hmac_key.LEGACY_PLACEHOLDER, "placeholder"),
    (12345, "not a string"),
])
def test_unacceptable_keys_in_vault_are_refused(value, reason):
    with pytest.raises(HmacKeyError, match=reason):
        load_hmac_key(dev_mode=False, environ={}, vault=FakeVault({"key": value}))


@pytest.mark.parametrize("data", [None, {}, {"other": "x"}])
def test_a_missing_key_in_vault_is_refused(data):
    with pytest.raises(HmacKeyError, match="does not exist"):
        load_hmac_key(dev_mode=False, environ={}, vault=FakeVault(data))


def test_an_unreachable_vault_is_refused_without_echoing_anything():
    vault = FakeVault(error=VaultError("Vault unreachable (ConnectionError)."))
    with pytest.raises(HmacKeyError, match="cannot read vault kv/pii-firewall/hmac"):
        load_hmac_key(dev_mode=False, environ={}, vault=vault)


def test_outside_dev_mode_vault_is_required_and_env_and_file_are_ignored(tmp_path):
    path = tmp_path / "hmac.key"
    path.write_text(base64.b64encode(secrets.token_bytes(32)).decode())
    env = {"HMAC_SECRET": secrets.token_urlsafe(48), "HMAC_SECRET_FILE": str(path)}
    with pytest.raises(HmacKeyError, match="Vault is not configured"):
        load_hmac_key(dev_mode=False, environ=env, vault=None)


def test_the_host_key_file_path_is_gone():
    assert not hasattr(hmac_key, "DEFAULT_KEY_FILE")
    assert "/etc/pii-firewall/hmac.key" not in Path(hmac_key.__file__).read_text()


def test_dev_mode_accepts_the_env_value_but_never_the_placeholder():
    value = secrets.token_urlsafe(48)
    assert load_hmac_key(dev_mode=True, environ={"HMAC_SECRET": value}).key == value.encode()
    with pytest.raises(HmacKeyError):
        load_hmac_key(dev_mode=True, environ={"HMAC_SECRET": hmac_key.LEGACY_PLACEHOLDER})


def test_dev_mode_without_any_key_is_ephemeral_and_never_touches_vault():
    vault = FakeVault(error=AssertionError("dev mode must not read Vault"))
    loaded = load_hmac_key(dev_mode=True, environ={}, vault=vault)
    assert loaded.ephemeral and len(loaded.key) == 32 and vault.reads == []


# --------------------------------------------------------------------------- #
# The app refuses to start
# --------------------------------------------------------------------------- #
def _import_app_fresh(name: str, monkeypatch):
    """Execute app.py as a NEW module (the cached orchestrator.app is untouched)."""
    spec = importlib.util.spec_from_file_location(name, _APP)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)  # dataclasses look it up
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("stored", ["no-vault", None, hmac_key.LEGACY_PLACEHOLDER,
                                    base64.b64encode(b"short").decode()])
def test_the_app_exits_non_zero_on_a_bad_key_outside_dev_mode(monkeypatch, caplog, stored):
    for var, value in _COGNITO_ENV.items():
        monkeypatch.setenv(var, value)
    # The Cognito fetch succeeds; the failure under test is the key.
    monkeypatch.setattr(cognito_secrets, "load_from_env", lambda env=None, client=None: {})
    if stored == "no-vault":
        monkeypatch.delenv("VAULT_ADDR", raising=False)
    else:
        monkeypatch.setenv("VAULT_ADDR", "https://10.0.2.200:8200")
        data = None if stored is None else {"key": stored}
        monkeypatch.setattr(VaultClient, "kv_read", lambda self, path: data)
    with caplog.at_level(logging.ERROR, logger="pii_firewall.orchestrator"):
        with pytest.raises(SystemExit) as info:
            _import_app_fresh("pii_fw_app_refuses_bad_key", monkeypatch)
    assert info.value.code == 2
    # The reviewed reason and the class names; never the underlying error's text.
    assert "REFUSING TO START: tokenization key could not be loaded" in caplog.text
    assert "[StartupConfigError, cause HmacKeyError]" in caplog.text


def test_a_plain_http_vault_address_is_refused(monkeypatch):
    import orchestrator.app as app_module

    env = dict(_COGNITO_ENV, VAULT_ADDR="http://10.0.2.200:8200")
    with pytest.raises(app_module.StartupConfigError, match="https://"):
        app_module.build_vault_client(env)


def test_load_startup_secrets_fetches_cognito_first_then_the_vault_key():
    import orchestrator.app as app_module

    vault, key = _good()
    env = dict(_COGNITO_ENV, COGNITO_M2M_CLIENT_ID="m2mclient")

    class Failing:
        def describe_user_pool_client(self, **kwargs):
            raise ClientError({"Error": {"Code": "AccessDeniedException", "Message": "denied"}}, "DescribeUserPoolClient")

    with pytest.raises(app_module.StartupConfigError, match="Cognito client secrets"):
        app_module.load_startup_secrets(env, cognito_client=Failing(), vault=vault)
    # Without the M2M secret there is no Vault login token, so Vault is not asked.
    assert vault.reads == []

    browser, m2m = secrets.token_urlsafe(32), secrets.token_urlsafe(32)

    class Works:
        def describe_user_pool_client(self, UserPoolId, ClientId):
            assert UserPoolId == env["COGNITO_USER_POOL_ID"]
            return {"UserPoolClient": {"ClientSecret": {"browserclient": browser,
                                                        "m2mclient": m2m}[ClientId]}}

    try:
        assert app_module.load_startup_secrets(env, cognito_client=Works(),
                                               vault=vault).key == key
        assert cognito_secrets.get("browserclient") == browser
        assert cognito_secrets.get("m2mclient") == m2m
    finally:
        cognito_secrets.reset()


def test_the_key_is_not_copied_into_the_process_environment():
    import orchestrator.app as app_module

    assert "HMAC_SECRET" not in os.environ
    assert isinstance(app_module.settings.hmac_key, bytes)
    assert app_module.tokenizer is not None
