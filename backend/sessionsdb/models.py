# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Database schemas and row types for chat sessions / conversation history.

Tables (all created by ``sessionsdb.client.SessionStore.ensure_schema``)
-----------------------------------------------------------------------
``sessions``        One row per conversation. Owned by a Cognito user (``user_id``).
                    ``title`` is a short preview of the first user message, stored
                    in its TOKENIZED (PII-free) form and re-hydrated for display.
``messages``        One row per turn. ``content`` is stored TOKENIZED / masked
                    (PII-free) -- exactly what egressed to Bedrock -- and is
                    re-hydrated for the authorized owner on read using the
                    session's token map. ``pii_detected`` is a PII-SAFE summary
                    (type/action/offsets, never raw values), like ``audit_log``.

Sovereignty note
----------------
Everything Bedrock ever sees is tokenized, and ``messages.content`` persists that
same tokenized text, so the conversation store never becomes a second copy of raw
PII. The reversible ``token -> original`` map is NOT in PostgreSQL: it lives in
HashiCorp Vault under ``kv/pii-firewall/tokens/<session_id>/`` (see
``orchestrator/token_vault.py``) and is deleted with the session. There is no
``token_mappings`` table any more (no dual storage).

The DDL targets PostgreSQL (the same Vault-host instance as the Rules/Vector DBs).
The in-memory dev backend in the client mirrors these shapes without a database.

Security
--------
All SQL in the client uses parameterized queries; no user value is interpolated
into SQL text, and every session-scoped read/write is constrained to the owning
``user_id`` (directly or via a join to ``sessions``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


class Role:
    """Canonical message roles (stored as TEXT)."""

    USER = "user"
    ASSISTANT = "assistant"

    ALL = (USER, ASSISTANT)


# --------------------------------------------------------------------------
# Row types
# --------------------------------------------------------------------------
@dataclass
class Session:
    """A single conversation owned by one user."""

    id: str
    user_id: str
    title: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    message_count: int = 0


@dataclass
class Message:
    """One turn in a conversation. ``content`` is PII-free (tokenized/masked)."""

    session_id: str
    role: str
    content: str
    pii_detected: List[Dict[str, Any]] = field(default_factory=list)
    action_taken: Optional[str] = None
    created_at: Optional[datetime] = None
    id: Optional[int] = None
    # Only set on a BLOCKED user turn: which layer blocked it ("L1" / "L2" / "L3"),
    # a short PII-free reason, and the entity types that layer named. Never a value.
    blocked_layer: Optional[str] = None
    blocked_reason: Optional[str] = None
    blocked_types: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# DDL (PostgreSQL)
# --------------------------------------------------------------------------
# NOTE ON UUIDs: the ``DEFAULT gen_random_uuid()`` is honored on PostgreSQL 13+
# (built into core; no pgcrypto extension required). The client ALSO generates
# the UUID in Python and inserts it explicitly, so session creation never depends
# on that default being resolvable at runtime.
CREATE_SESSIONS = """
CREATE TABLE IF NOT EXISTS sessions (
    id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id    TEXT NOT NULL,
    title      TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

# List "my sessions, newest first" is the hot path (the sidebar), so index it.
CREATE_SESSIONS_INDEX = """
CREATE INDEX IF NOT EXISTS sessions_user_updated_idx
    ON sessions (user_id, updated_at DESC);
"""

CREATE_MESSAGES = """
CREATE TABLE IF NOT EXISTS messages (
    id           BIGSERIAL PRIMARY KEY,
    session_id   UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role         TEXT NOT NULL,
    content      TEXT NOT NULL,
    pii_detected JSONB NOT NULL DEFAULT '[]'::jsonb,
    action_taken TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    blocked_layer  TEXT,
    blocked_reason TEXT,
    blocked_types  JSONB NOT NULL DEFAULT '[]'::jsonb
);
"""

# Why a turn was blocked, so a reload renders the same warning as the live
# turn. ADD COLUMN IF NOT EXISTS upgrades a database created before these columns
# existed and is a no-op afterwards (and on a fresh database, where CREATE TABLE
# above already has them). Old rows keep NULL / '[]' and render from action_taken.
ALTER_MESSAGES_BLOCK_INFO = """
ALTER TABLE messages ADD COLUMN IF NOT EXISTS blocked_layer TEXT;
ALTER TABLE messages ADD COLUMN IF NOT EXISTS blocked_reason TEXT;
ALTER TABLE messages ADD COLUMN IF NOT EXISTS blocked_types JSONB NOT NULL DEFAULT '[]'::jsonb;
"""

# Fetching a conversation (and counting its messages) is always scoped by session
# and ordered by insertion; ``id`` is monotonic so it doubles as the time order.
CREATE_MESSAGES_INDEX = """
CREATE INDEX IF NOT EXISTS messages_session_idx ON messages (session_id, id);
"""

# Ordered so a table is created before the index that depends on it.
ALL_DDL: List[str] = [
    CREATE_SESSIONS,
    CREATE_SESSIONS_INDEX,
    CREATE_MESSAGES,
    ALTER_MESSAGES_BLOCK_INFO,
    CREATE_MESSAGES_INDEX,
]

TABLES = ("sessions", "messages")


def create_all_sql() -> str:
    """Return all DDL as a single script (used by ``ensure_schema``)."""
    return "\n".join(statement.strip() for statement in ALL_DDL)
