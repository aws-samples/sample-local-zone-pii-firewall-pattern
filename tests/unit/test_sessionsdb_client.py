# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Unit tests for the SessionStore (in-memory backend).

Exercise the conversation store's contract directly -- sessions, message history,
the session-scoped token vault, pagination, and (critically) per-user ownership
isolation -- without a database or the web stack. The PostgreSQL backend mirrors
this same API, so these tests pin the behavior both backends must honor.
"""
from __future__ import annotations

import uuid

from sessionsdb import SessionStore
from sessionsdb.client import _MemorySessionsBackend
from sessionsdb.models import Role


def _store() -> SessionStore:
    # Force the in-memory backend regardless of any *_URL env var in the shell.
    return SessionStore(backend=_MemorySessionsBackend())


# --------------------------------------------------------------------------
# Sessions
# --------------------------------------------------------------------------
def test_create_session_assigns_uuid_and_is_owned():
    store = _store()
    s = store.create_session("user-a", title="hello")
    assert s is not None
    uuid.UUID(s["id"])  # a real UUID was assigned
    assert s["user_id"] == "user-a"
    assert s["title"] == "hello"
    assert s["message_count"] == 0
    # Fetchable by its owner...
    assert store.get_session(s["id"], "user-a") is not None
    # ...but NOT by anyone else.
    assert store.get_session(s["id"], "user-b") is None


def test_create_session_with_explicit_uuid_is_adopted_once():
    store = _store()
    sid = str(uuid.uuid4())
    s = store.create_session("user-a", session_id=sid)
    assert s is not None and s["id"] == sid
    # A different user cannot adopt the same id (returns None, never steals it).
    assert store.create_session("user-b", session_id=sid) is None
    # The original owner still owns it.
    assert store.get_session(sid, "user-a") is not None


def test_create_session_rejects_non_uuid_id():
    store = _store()
    assert store.create_session("user-a", session_id="not-a-uuid") is None


def test_list_sessions_newest_first_with_counts_and_pagination():
    store = _store()
    ids = [store.create_session("user-a")["id"] for _ in range(3)]
    # Touch the OLDEST session so it bubbles to the top (updated_at ordering).
    store.add_message(ids[0], Role.USER, "hi", set_title=True)

    listing = store.list_sessions("user-a", limit=2, offset=0)
    assert listing["total"] == 3
    assert len(listing["rows"]) == 2
    assert listing["rows"][0]["id"] == ids[0]  # most recently updated first
    assert listing["rows"][0]["message_count"] == 1
    # Pagination returns the remainder.
    page2 = store.list_sessions("user-a", limit=2, offset=2)
    assert len(page2["rows"]) == 1


def test_list_sessions_is_scoped_to_the_user():
    store = _store()
    store.create_session("user-a")
    store.create_session("user-b")
    assert store.list_sessions("user-a")["total"] == 1
    assert store.list_sessions("user-b")["total"] == 1


# --------------------------------------------------------------------------
# Messages
# --------------------------------------------------------------------------
def test_add_message_sets_title_on_first_turn_and_counts():
    store = _store()
    sid = store.create_session("user-a")["id"]
    store.add_message(sid, Role.USER, "first question", set_title=True)
    store.add_message(sid, Role.ASSISTANT, "an answer")
    store.add_message(sid, Role.USER, "second question", set_title=True)

    s = store.get_session(sid, "user-a")
    assert s["message_count"] == 3
    # Title comes from the FIRST user turn only (COALESCE semantics).
    assert s["title"] == "first question"


def test_get_messages_chronological_and_context_window():
    store = _store()
    sid = store.create_session("user-a")["id"]
    for i in range(5):
        store.add_message(sid, Role.USER if i % 2 == 0 else Role.ASSISTANT, f"m{i}")

    allm = store.get_messages(sid)
    assert [m["content"] for m in allm] == ["m0", "m1", "m2", "m3", "m4"]

    # Context window returns the LAST n, still in chronological order.
    ctx = store.get_context_messages(sid, limit=2)
    assert [m["content"] for m in ctx] == ["m3", "m4"]


def test_pii_detected_and_action_are_stored():
    store = _store()
    sid = store.create_session("user-a")["id"]
    store.add_message(
        sid, Role.USER, "masked text",
        pii_detected=[{"type": "EMAIL", "action": "tokenize", "start": 0, "end": 4}],
        action_taken="TOKENIZE",
    )
    m = store.get_messages(sid)[0]
    assert m["action_taken"] == "TOKENIZE"
    assert m["pii_detected"][0]["type"] == "EMAIL"


# --------------------------------------------------------------------------
# No token map in PostgreSQL (it lives in HashiCorp Vault)
# --------------------------------------------------------------------------
def test_the_sessions_store_holds_no_token_map():
    """No dual storage. The token map is in Vault only."""
    from sessionsdb import models

    assert "token_mappings" not in models.create_all_sql()
    assert models.TABLES == ("sessions", "messages")
    for name in ("add_token_mappings", "get_token_map", "get_token_maps_for"):
        assert not hasattr(SessionStore, name)


# --------------------------------------------------------------------------
# Delete + cascade + ownership
# --------------------------------------------------------------------------
def test_delete_cascades_messages():
    store = _store()
    sid = store.create_session("user-a")["id"]
    store.add_message(sid, Role.USER, "hi")

    assert store.delete_session(sid, "user-a") is True
    assert store.get_session(sid, "user-a") is None
    assert store.get_messages(sid) == []


def test_delete_requires_ownership():
    store = _store()
    sid = store.create_session("user-a")["id"]
    # Another user cannot delete it.
    assert store.delete_session(sid, "user-b") is False
    assert store.get_session(sid, "user-a") is not None


def test_non_uuid_ids_fail_soft_everywhere():
    store = _store()
    assert store.get_session("nope", "user-a") is None
    assert store.get_messages("nope") == []
    assert store.delete_session("nope", "user-a") is False
    # add_message simply no-ops on a bad id (never raises).
    assert store.add_message("nope", Role.USER, "x") is None
