# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The Backend's Vault client: IdP-token login, short leases renewed, KV v2 calls.

The Backend authenticates to Vault only with its Cognito M2M
access token (Vault JWT auth), never with a stored Vault credential; the Vault
token it gets back is short-lived and renewed by the Backend; TLS is verified
against the deploy CA; and no token, key or stored value appears in an error.
"""
from __future__ import annotations

import pytest

from orchestrator.vault_client import VaultClient, VaultError
from vault_test_support import ADDR, ROLE, FakeClock, FakeVaultServer, make_client


def test_login_sends_the_idp_token_for_the_configured_role():
    server = FakeVaultServer()
    client = make_client(server)
    assert client.kv_read("pii-firewall/hmac") is None
    login = server.requests[0]
    assert login.path == "/v1/auth/jwt/login"
    assert login.json == {"role": ROLE, "jwt": server.jwt}
    assert "X-Vault-Token" not in login.headers
    # Every request verifies the listener certificate against the deploy CA.
    assert {r.verify for r in server.requests} == {"/etc/pii-firewall/tls/db-ca.crt"}


def test_the_vault_token_is_reused_until_two_thirds_of_its_lease():
    server, clock = FakeVaultServer(lease=900), FakeClock()
    client = make_client(server, clock=clock)
    client.kv_read("a")
    clock.now += 599
    client.kv_read("b")
    assert server.logins == 1 and server.renewals == 0


def test_the_token_is_renewed_after_two_thirds_of_its_lease():
    server, clock = FakeVaultServer(lease=900), FakeClock()
    client = make_client(server, clock=clock)
    client.kv_read("a")
    clock.now += 601
    client.kv_read("b")
    assert server.renewals == 1 and server.logins == 1
    renew = [r for r in server.requests if r.path == "/v1/auth/token/renew-self"][0]
    assert renew.headers["X-Vault-Token"] in server.tokens


def test_a_renewal_that_buys_too_little_time_logs_in_again():
    # At token_max_ttl Vault caps the renewal; under min_ttl the client re-logs in.
    server, clock = FakeVaultServer(lease=900, renew_lease=30), FakeClock()
    client = make_client(server, clock=clock)
    client.kv_read("a")
    clock.now += 700
    client.kv_read("b")
    assert server.renewals == 1 and server.logins == 2


def test_an_expired_token_is_replaced_by_a_fresh_login():
    server, clock = FakeVaultServer(lease=900), FakeClock()
    client = make_client(server, clock=clock)
    client.kv_read("a")
    clock.now += 2000
    client.kv_read("b")
    assert server.logins == 2 and server.renewals == 0


def test_a_revoked_token_is_retried_once_with_a_new_login():
    server = FakeVaultServer()
    client = make_client(server)
    client.kv_read("a")
    server.revoke_all()
    assert client.kv_read("a") is None
    assert server.logins == 2


def test_a_refused_login_is_an_error_without_the_jwt():
    server = FakeVaultServer()
    client = VaultClient(addr=ADDR, ca_file=None, jwt_source=lambda: "eyJwrong",
                         role=ROLE, session=server, clock=FakeClock())
    with pytest.raises(VaultError, match="login refused") as info:
        client.kv_read("a")
    assert "eyJwrong" not in str(info.value)


def test_no_idp_token_means_no_login():
    def failing():
        raise RuntimeError("Cognito unreachable")

    client = VaultClient(addr=ADDR, ca_file=None, jwt_source=failing,
                         session=FakeVaultServer(), clock=FakeClock())
    with pytest.raises(VaultError, match="no IdP token"):
        client.kv_read("a")


def test_plain_http_is_refused():
    with pytest.raises(VaultError, match="https"):
        VaultClient(addr="http://10.0.2.200:8200", ca_file=None, jwt_source=lambda: "x")


def test_kv_create_never_overwrites():
    server = FakeVaultServer()
    client = make_client(server)
    assert client.kv_create("p/one", {"value": "first"}) is True
    assert client.kv_create("p/one", {"value": "second"}) is False
    assert client.kv_read("p/one") == {"value": "first"}
    write = [r for r in server.requests if r.method == "POST" and "kv/data" in r.path][0]
    assert write.json["options"] == {"cas": 0}


def test_kv_list_and_destroy():
    server = FakeVaultServer()
    client = make_client(server)
    client.kv_create("p/s/a", {"v": "1"})
    client.kv_create("p/s/b", {"v": "2"})
    assert client.kv_list("p/s") == ["a", "b"]
    client.kv_destroy("p/s/a")
    assert client.kv_list("p/s") == ["b"]
    assert client.kv_list("p/none") == []


def test_errors_name_the_status_never_the_token_or_value():
    server = FakeVaultServer()
    client = make_client(server)
    client.kv_read("warm-up")
    server.fail_writes = True
    with pytest.raises(VaultError) as info:
        client.kv_create("p/x", {"value": "Ali Yilmaz"})
    message = str(info.value)
    assert "503" in message and "Ali Yilmaz" not in message
    assert not any(t in message for t in server.tokens)


def test_unreachable_vault_is_a_vault_error():
    server = FakeVaultServer()
    server.unreachable = True
    with pytest.raises(VaultError, match="unreachable"):
        make_client(server).kv_read("a")


def test_from_env_is_none_without_an_address_and_reads_the_settings():
    assert VaultClient.from_env({}, jwt_source=lambda: "x") is None
    client = VaultClient.from_env(
        {"VAULT_ADDR": ADDR + "/", "VAULT_CACERT": "/ca.pem", "VAULT_ROLE": "r1",
         "VAULT_TIMEOUT": "2.5"},
        jwt_source=lambda: "x",
    )
    assert (client.addr, client.ca_file, client.role, client.timeout) == (ADDR, "/ca.pem", "r1", 2.5)
    assert "token" not in str(client.redacted()).lower().replace("logged_in", "")


def test_the_default_jwt_source_asks_for_the_vault_scope(monkeypatch):
    from orchestrator import cognito_m2m

    asked = []
    monkeypatch.setattr(cognito_m2m, "get_token", lambda scope: asked.append(scope) or "eyJx")
    client = VaultClient.from_env({"VAULT_ADDR": ADDR})
    assert client._jwt_source() == "eyJx"
    assert asked == ["pii-firewall/vault"] == [cognito_m2m.SCOPE_VAULT]
