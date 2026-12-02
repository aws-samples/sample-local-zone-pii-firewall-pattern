# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The session token map lives in HashiCorp Vault and fails closed.

The rules:
  * each new mapping is written at ``kv/pii-firewall/tokens/<session_id>/<token>``;
  * re-hydration reads from Vault (only the tokens present in the text);
  * there is no PostgreSQL copy;
  * if a mapping cannot be written, /chat does not call Bedrock (503);
  * if a mapping cannot be read, the token stays in the reply (never guess);
  * session ownership checks stay, and deleting a session deletes its mappings.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from orchestrator.token_vault import (
    MemoryTokenVault, TokenVaultError, VaultTokenVault, token_vault_from_client,
)
from vault_test_support import FakeVaultServer, make_client
from fastapi.testclient import TestClient
import orchestrator.app as app_module
from orchestrator.tokenizer import PIITokenizer
from rulesdb.client import RulesDBClient
from sessionsdb import SessionStore
from sessionsdb.client import _MemorySessionsBackend


SID = str(uuid.uuid4())
T_EMAIL = "<PII:EMAIL:0123456789abcdef>"
T_NAME = "<PII:NAME:fedcba9876543210>"
T_OTHER = "<PII:EMAIL:ffffffffffffffff>"


@pytest.fixture
def vault():
    server = FakeVaultServer()
    return SimpleNamespace(server=server, store=VaultTokenVault(make_client(server)))


def test_mappings_are_written_per_session_and_token(vault):
    vault.store.put_mappings(SID, [(T_EMAIL, "EMAIL", "ali@example.com"),
                                   (T_NAME, "NAME", "Ali Yilmaz")])
    assert vault.server.kv == {
        f"pii-firewall/tokens/{SID}/EMAIL-0123456789abcdef":
            {"value": "ali@example.com", "type": "EMAIL", "token": T_EMAIL},
        f"pii-firewall/tokens/{SID}/NAME-fedcba9876543210":
            {"value": "Ali Yilmaz", "type": "NAME", "token": T_NAME},
    }
    assert vault.store.lookup(SID, [T_EMAIL, T_NAME]) == {
        T_EMAIL: "ali@example.com", T_NAME: "Ali Yilmaz"}


def test_writing_the_same_token_again_is_a_no_op(vault):
    vault.store.put_mappings(SID, [(T_EMAIL, "EMAIL", "ali@example.com")])
    vault.store.put_mappings(SID, [(T_EMAIL, "EMAIL", "ali@example.com")])
    assert len(vault.server.kv) == 1


def test_a_write_failure_raises_and_names_no_value(vault):
    vault.store.lookup(SID, [T_EMAIL])  # log in first
    vault.server.fail_writes = True
    with pytest.raises(TokenVaultError) as info:
        vault.store.put_mappings(SID, [(T_EMAIL, "EMAIL", "ali@example.com")])
    assert "ali@example.com" not in str(info.value)


def test_an_unreadable_mapping_is_left_out(vault):
    vault.store.put_mappings(SID, [(T_EMAIL, "EMAIL", "ali@example.com"),
                                   (T_NAME, "NAME", "Ali Yilmaz")])
    vault.server.fail_reads.add(f"pii-firewall/tokens/{SID}/NAME-fedcba9876543210")
    assert vault.store.lookup(SID, [T_EMAIL, T_NAME]) == {T_EMAIL: "ali@example.com"}


def test_a_record_that_does_not_match_its_token_is_not_used(vault):
    key = f"pii-firewall/tokens/{SID}/EMAIL-0123456789abcdef"
    vault.server.kv[key] = {"value": "someone-else", "token": T_OTHER}
    assert vault.store.lookup(SID, [T_EMAIL]) == {}


def test_another_session_cannot_read_the_mapping(vault):
    vault.store.put_mappings(SID, [(T_EMAIL, "EMAIL", "ali@example.com")])
    assert vault.store.lookup(str(uuid.uuid4()), [T_EMAIL]) == {}


@pytest.mark.parametrize("bad_sid", ["", "../hmac", "not-a-uuid", None])
def test_paths_outside_a_session_uuid_are_refused(vault, bad_sid):
    with pytest.raises(TokenVaultError):
        vault.store.put_mappings(bad_sid, [(T_EMAIL, "EMAIL", "x")])
    assert vault.store.lookup(bad_sid, [T_EMAIL]) == {}
    assert vault.server.kv == {}


@pytest.mark.parametrize("bad_token", ["<PII:EMAIL:../../hmac>", "EMAIL-01234567", "<PII:x:12345678>"])
def test_malformed_tokens_are_never_stored(vault, bad_token):
    with pytest.raises(TokenVaultError):
        vault.store.put_mappings(SID, [(bad_token, "EMAIL", "x")])
    assert vault.store.lookup(SID, [bad_token]) == {}
    assert vault.server.kv == {}


def test_purge_deletes_every_mapping_of_the_session_only(vault):
    other = str(uuid.uuid4())
    vault.store.put_mappings(SID, [(T_EMAIL, "EMAIL", "a"), (T_NAME, "NAME", "b")])
    vault.store.put_mappings(other, [(T_EMAIL, "EMAIL", "c")])
    vault.store.purge_session(SID)
    assert list(vault.server.kv) == [f"pii-firewall/tokens/{other}/EMAIL-0123456789abcdef"]


def test_purge_failure_raises(vault):
    vault.store.put_mappings(SID, [(T_EMAIL, "EMAIL", "a")])
    vault.server.unreachable = True
    with pytest.raises(TokenVaultError):
        vault.store.purge_session(SID)


def test_the_store_is_vault_when_configured_and_memory_otherwise():
    assert isinstance(token_vault_from_client(None), MemoryTokenVault)
    assert isinstance(token_vault_from_client(make_client(FakeVaultServer())), VaultTokenVault)


def test_memory_store_has_the_same_contract():
    store = MemoryTokenVault()
    store.put_mappings(SID, [(T_EMAIL, "EMAIL", "a")])
    assert store.lookup(SID, [T_EMAIL, T_NAME]) == {T_EMAIL: "a"}
    store.purge_session(SID)
    assert store.lookup(SID, [T_EMAIL]) == {}
    with pytest.raises(TokenVaultError):
        store.put_mappings("nope", [(T_EMAIL, "EMAIL", "a")])


# --------------------------------------------------------------------------- #
# /chat and /sessions against the Vault-backed store
# --------------------------------------------------------------------------- #


_EMAIL = "ali@example.com"


class _SpecDetector:
    def __init__(self, spec):
        self._spec = spec

    def detect(self, text):
        out = []
        for etype, value in self._spec:
            start = text.find(value)
            if start >= 0:
                out.append({"type": etype, "text": value, "start": start,
                            "end": start + len(value)})
        return out


class _EchoBedrock:
    def __init__(self):
        self.calls = 0

    def invoke(self, prompt, system_prompt=None, history=None, **_):
        self.calls += 1
        return f"Reply about {prompt}"


@pytest.fixture
def api(monkeypatch):
    for var in ("RULESDB_URL", "VECTORDB_URL", "SESSIONSDB_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module.settings, "chat_system_prompt", None)
    monkeypatch.setattr(app_module, "rulesdb", RulesDBClient())
    store = SessionStore(backend=_MemorySessionsBackend())
    monkeypatch.setattr(app_module, "session_store", store)
    monkeypatch.setattr(app_module, "tokenizer", PIITokenizer(secret_key=b"k" * 32))
    server = FakeVaultServer()
    monkeypatch.setattr(app_module, "token_vault", VaultTokenVault(make_client(server)))
    bedrock = _EchoBedrock()
    monkeypatch.setattr(app_module, "bedrock", bedrock)
    monkeypatch.setattr(app_module, "detector", _SpecDetector([("EMAIL", _EMAIL)]))
    client = TestClient(app_module.app)
    sid = client.post("/sessions").json()["id"]
    return SimpleNamespace(client=client, server=server, bedrock=bedrock, sid=sid, store=store)


def _chat(api, message):
    return api.client.post("/chat", json={"message": message, "session_id": api.sid})


def test_chat_writes_the_mapping_to_vault_before_bedrock_and_rehydrates(api):
    resp = _chat(api, f"Write to {_EMAIL}")
    assert resp.status_code == 200
    assert _EMAIL in resp.json()["response"]
    stored = [v for k, v in api.server.kv.items() if k.startswith(f"pii-firewall/tokens/{api.sid}/")]
    assert [v["value"] for v in stored] == [_EMAIL]
    # The conversation store holds tokenized text only.
    for message in api.store.get_messages(api.sid):
        assert _EMAIL not in message["content"]


def test_a_vault_write_failure_refuses_the_turn_without_calling_bedrock(api):
    api.server.fail_writes = True
    resp = _chat(api, f"Write to {_EMAIL}")
    assert resp.status_code == 503
    assert "not sent to the model" in resp.json()["detail"]
    assert api.bedrock.calls == 0
    assert api.store.get_messages(api.sid) == []


def test_a_turn_without_reversible_tokens_does_not_need_vault(api):
    api.server.fail_writes = True
    resp = _chat(api, "No personal data here.")
    assert resp.status_code == 200 and api.bedrock.calls == 1


def test_an_unreadable_mapping_leaves_the_token_in_history(api):
    assert _chat(api, f"Write to {_EMAIL}").status_code == 200
    for key in list(api.server.kv):
        api.server.fail_reads.add(key)
    messages = api.client.get(f"/sessions/{api.sid}/messages").json()["messages"]
    assert messages and all(_EMAIL not in m["content"] for m in messages)
    assert any("<PII:EMAIL:" in m["content"] for m in messages)
    # Readable again: the owner sees the real value.
    api.server.fail_reads.clear()
    messages = api.client.get(f"/sessions/{api.sid}/messages").json()["messages"]
    assert any(_EMAIL in m["content"] for m in messages)


def test_a_token_from_an_earlier_turn_is_rehydrated_from_vault(api, monkeypatch):
    assert _chat(api, f"Write to {_EMAIL}").status_code == 200
    token = next(iter(api.server.kv.values()))["token"]

    class _RepeatBedrock(_EchoBedrock):
        def invoke(self, prompt, system_prompt=None, history=None, **_):
            self.calls += 1
            return f"Earlier you mentioned {token}."

    monkeypatch.setattr(app_module, "bedrock", _RepeatBedrock())
    monkeypatch.setattr(app_module, "detector", _SpecDetector([]))
    resp = _chat(api, "What did I say?")
    assert resp.json()["response"] == f"Earlier you mentioned {_EMAIL}."
    # ...and if Vault cannot return it, the token stays (never guess).
    for key in list(api.server.kv):
        api.server.fail_reads.add(key)
    resp = _chat(api, "And again?")
    assert resp.json()["response"] == f"Earlier you mentioned {token}."


def test_deleting_a_session_deletes_its_vault_mappings(api):
    assert _chat(api, f"Write to {_EMAIL}").status_code == 200
    assert api.server.kv
    assert api.client.delete(f"/sessions/{api.sid}").status_code == 200
    assert api.server.kv == {}


def test_a_session_is_kept_when_its_mappings_cannot_be_deleted(api):
    assert _chat(api, f"Write to {_EMAIL}").status_code == 200
    api.server.unreachable = True
    assert api.client.delete(f"/sessions/{api.sid}").status_code == 503
    assert api.client.post(f"/sessions/{api.sid}/delete").json()["status"] == "error"
    api.server.unreachable = False
    assert api.client.get(f"/sessions/{api.sid}/messages").status_code == 200


def test_another_user_cannot_purge_a_session_they_do_not_own(api):
    assert _chat(api, f"Write to {_EMAIL}").status_code == 200
    app_module.app.dependency_overrides[app_module.require_user] = lambda: "intruder"
    try:
        assert api.client.delete(f"/sessions/{api.sid}").status_code == 404
        assert api.client.post(f"/sessions/{api.sid}/delete").json()["status"] == "not_found"
    finally:
        app_module.app.dependency_overrides.clear()
    assert api.server.kv
