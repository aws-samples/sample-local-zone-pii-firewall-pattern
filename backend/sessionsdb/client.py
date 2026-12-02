# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Chat-session / conversation-history store (PostgreSQL) for the PII Firewall.

Persists per-user chat sessions and their (tokenized) message history. The
session-scoped token map that re-hydrates them lives in HashiCorp Vault, not here
(``orchestrator/token_vault.py``). See ``sessionsdb/models.py`` for the table shapes
and the sovereignty note.

Backends
--------
* PostgreSQL when ``SESSIONSDB_URL`` (or, as a convenience, ``RULESDB_URL`` /
  ``VECTORDB_URL``, since all three live on the same Vault-host PostgreSQL) is set.
* An in-process store otherwise (dev / CI), so the chat + session UI still work
  without a database. Same public API either way.

Failure posture
---------------
Session persistence must NEVER break a chat. Reads fail soft (return ``None`` /
``[]`` / ``{}``), writes log the error and return ``None`` -- the orchestrator
treats a failure as "this turn was not persisted" and still answers the user.

Security
--------
All SQL uses parameterized queries; no user value is interpolated into SQL text.
Every session-scoped read/write is constrained to the owning ``user_id`` (directly
or via a join to ``sessions``), so one user can never read or delete another
user's conversation.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Sequence

import db_connection
from db_connection import DB_ERRORS

from . import models


logger = logging.getLogger("pii_firewall.sessionsdb.client")

# Pre-baked message SELECTs, one per sort direction. ORDER BY direction cannot be a
# bound parameter, and building the statement by concatenation would put SQL text
# assembly back in the hot path; PostgreSQL treats ``LIMIT NULL`` as "no limit", so
# the optional limit is a bound parameter too and both statements stay constants.
_SELECT_MESSAGES_ASC_SQL = (
    "SELECT id, session_id, role, content, pii_detected, action_taken, created_at, "
    "blocked_layer, blocked_reason, blocked_types "
    "FROM messages WHERE session_id = %s::uuid ORDER BY id ASC LIMIT %s;"
)
_SELECT_MESSAGES_DESC_SQL = (
    "SELECT id, session_id, role, content, pii_detected, action_taken, created_at, "
    "blocked_layer, blocked_reason, blocked_types "
    "FROM messages WHERE session_id = %s::uuid ORDER BY id DESC LIMIT %s;"
)

def _json_list(value: Any) -> List[Any]:
    """A JSONB list column as a Python list (psycopg may hand back str/bytes)."""
    if isinstance(value, (str, bytes)):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return []
    return list(value) if isinstance(value, list) else []


def _block_info(info: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The normalized blocked_* fields of a message (all empty for a normal turn)."""
    info = info or {}
    types = info.get("blocked_types") or []
    return {
        "blocked_layer": info.get("blocked_layer") or None,
        "blocked_reason": info.get("blocked_reason") or None,
        "blocked_types": [str(t) for t in types if t],
    }


# A <PII:TYPE:HASH> token (the tokenizer's wire format), kept whole in a preview so
# the title can be re-hydrated.
_TOKEN = re.compile(r"<PII:[A-Z0-9_]+:[0-9a-f]{8,64}>")


def _preview(text: str, limit: int = 80) -> str:
    """A short, single-line title preview from a (tokenized) first message.

    The cut never falls inside a token: a token that straddles it is kept whole.
    """
    collapsed = " ".join((text or "").split())
    if len(collapsed) <= limit:
        return collapsed
    cut = limit - 1
    for match in _TOKEN.finditer(collapsed):
        if match.start() < cut < match.end():
            cut = match.end()
            break
    if cut >= len(collapsed):
        return collapsed
    return collapsed[:cut].rstrip() + "\u2026"  # ellipsis


def _is_uuid(value: str) -> bool:
    try:
        uuid.UUID(str(value))
        return True
    except (ValueError, AttributeError, TypeError):
        return False


# ==========================================================================
# In-memory backend (dev / CI)
# ==========================================================================
class _MemorySessionsBackend:
    """In-process session store. Not durable; for local dev and unit tests."""

    persistent = False

    def __init__(self) -> None:
        self._sessions: Dict[str, models.Session] = {}
        self._messages: List[models.Message] = []
        self._seq = 0
        self._lock = threading.Lock()

    def ensure_schema(self) -> None:
        return None

    def _now(self) -> datetime:
        return datetime.now(timezone.utc)

    # -- sessions ----------------------------------------------------------
    def create_session(
        self, user_id: str, title: Optional[str], session_id: Optional[str]
    ) -> Optional[Dict[str, Any]]:
        sid = str(session_id) if session_id else str(uuid.uuid4())
        with self._lock:
            existing = self._sessions.get(sid)
            if existing is not None:
                # Adopting an id that already belongs to someone else is refused.
                return None if existing.user_id != user_id else self._as_dict(existing)
            now = self._now()
            sess = models.Session(
                id=sid, user_id=user_id, title=title, created_at=now, updated_at=now
            )
            self._sessions[sid] = sess
            return self._as_dict(sess)

    def get_session(self, session_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            sess = self._sessions.get(str(session_id))
            if sess is None or sess.user_id != user_id:
                return None
            return self._as_dict(sess)

    def list_sessions(
        self, user_id: str, limit: int, offset: int
    ) -> Dict[str, Any]:
        with self._lock:
            owned = [s for s in self._sessions.values() if s.user_id == user_id]
            owned.sort(key=lambda s: (s.updated_at or self._now()), reverse=True)
            total = len(owned)
            page = owned[offset : offset + limit] if limit else owned[offset:]
            rows = [self._as_dict(s) for s in page]
            return {"rows": rows, "total": total}

    def delete_session(self, session_id: str, user_id: str) -> bool:
        sid = str(session_id)
        with self._lock:
            sess = self._sessions.get(sid)
            if sess is None or sess.user_id != user_id:
                return False
            del self._sessions[sid]
            self._messages = [m for m in self._messages if m.session_id != sid]
            return True

    # -- messages ----------------------------------------------------------
    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        pii_detected: List[Dict[str, Any]],
        action_taken: Optional[str],
        title_hint: Optional[str],
        block_info: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        sid = str(session_id)
        info = _block_info(block_info)
        with self._lock:
            sess = self._sessions.get(sid)
            if sess is None:
                return None
            self._seq += 1
            msg = models.Message(
                id=self._seq,
                session_id=sid,
                role=role,
                content=content,
                pii_detected=list(pii_detected or []),
                action_taken=action_taken,
                created_at=self._now(),
                blocked_layer=info["blocked_layer"],
                blocked_reason=info["blocked_reason"],
                blocked_types=info["blocked_types"],
            )
            self._messages.append(msg)
            sess.updated_at = self._now()
            if not sess.title and title_hint:
                sess.title = title_hint
            return self._msg_dict(msg)

    def get_messages(
        self, session_id: str, limit: Optional[int], newest_first: bool
    ) -> List[Dict[str, Any]]:
        sid = str(session_id)
        with self._lock:
            rows = [m for m in self._messages if m.session_id == sid]
        rows.sort(key=lambda m: m.id or 0)
        if newest_first:
            rows = list(reversed(rows))
        if limit:
            rows = rows[:limit]
        return [self._msg_dict(m) for m in rows]

    def count_messages(self, session_id: str) -> int:
        sid = str(session_id)
        with self._lock:
            return sum(1 for m in self._messages if m.session_id == sid)

    def close(self) -> None:
        return None

    # -- helpers -----------------------------------------------------------
    def _as_dict(self, sess: models.Session) -> Dict[str, Any]:
        return {
            "id": sess.id,
            "user_id": sess.user_id,
            "title": sess.title,
            "created_at": sess.created_at,
            "updated_at": sess.updated_at,
            "message_count": sum(1 for m in self._messages if m.session_id == sess.id),
        }

    @staticmethod
    def _msg_dict(msg: models.Message) -> Dict[str, Any]:
        return {
            "id": msg.id,
            "session_id": msg.session_id,
            "role": msg.role,
            "content": msg.content,
            "pii_detected": msg.pii_detected,
            "action_taken": msg.action_taken,
            "created_at": msg.created_at,
            "blocked_layer": msg.blocked_layer,
            "blocked_reason": msg.blocked_reason,
            "blocked_types": list(msg.blocked_types or []),
        }


# ==========================================================================
# PostgreSQL backend
# ==========================================================================
class _PostgresSessionsBackend:
    """PostgreSQL-backed session store. The psycopg (v3) driver is loaded on first use."""

    persistent = True

    def __init__(self, url: str) -> None:
        self.url = url
        self._pool = None
        self._no_pool = False
        self._psycopg = None
        self._lock = threading.Lock()

    def _driver(self):
        if self._psycopg is None:
            try:
                import psycopg  # psycopg 3
            except ImportError as exc:
                raise RuntimeError(
                    "psycopg (v3) is required for the PostgreSQL sessions backend "
                    "(pip install 'psycopg[binary]'). Unset SESSIONSDB_URL to use the "
                    "in-memory dev fallback."
                ) from exc
            self._psycopg = psycopg
        return self._psycopg

    def _ensure_pool(self):
        if self._pool is not None or self._no_pool:
            return self._pool
        with self._lock:
            if self._pool is not None or self._no_pool:
                return self._pool
            self._driver()
            try:
                from psycopg_pool import ConnectionPool

                # connection_class supplies a freshly-minted Cognito M2M access
                # token as the password for every NEW connection the pool opens,
                # including replacements made hours after start-up.
                pool = ConnectionPool(
                    self.url,
                    min_size=1,
                    max_size=8,
                    open=False,
                    **db_connection.pool_kwargs(self._psycopg),
                )
                pool.open()
                self._pool = pool
                logger.info("Sessions DB connection pool opened.")
            except ImportError:
                logger.info(
                    "psycopg_pool not installed; using per-call sessions connections."
                )
                self._no_pool = True
        return self._pool

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        pool = self._ensure_pool()
        if pool is not None:
            with pool.connection() as conn:
                yield conn
            return
        conn = db_connection.connect(self._driver(), self.url)
        committed = False
        try:
            yield conn
            conn.commit()
            committed = True
        finally:
            # Any failure, of any type, rolls the transaction back before close.
            if not committed:
                conn.rollback()
            conn.close()

    # -- schema ------------------------------------------------------------
    def ensure_schema(self) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(models.create_all_sql())
        logger.info("Sessions DB schema ready (%s).", ", ".join(models.TABLES))

    # -- sessions ----------------------------------------------------------
    def create_session(
        self, user_id: str, title: Optional[str], session_id: Optional[str]
    ) -> Optional[Dict[str, Any]]:
        sid = str(session_id) if session_id else str(uuid.uuid4())
        with self._connection() as conn:
            with conn.cursor() as cur:
                # ON CONFLICT DO NOTHING so adopting an id that already exists (a
                # different user's, or a race) inserts nothing and returns no row;
                # the caller then treats it as "not mine" rather than overwriting.
                cur.execute(
                    "INSERT INTO sessions (id, user_id, title) "
                    "VALUES (%s::uuid, %s, %s) "
                    "ON CONFLICT (id) DO NOTHING "
                    "RETURNING id, user_id, title, created_at, updated_at;",
                    (sid, user_id, title),
                )
                row = cur.fetchone()
                if row is None:
                    # Existing row: return it only if it belongs to this user.
                    cur.execute(
                        "SELECT id, user_id, title, created_at, updated_at "
                        "FROM sessions WHERE id = %s::uuid AND user_id = %s;",
                        (sid, user_id),
                    )
                    row = cur.fetchone()
                    if row is None:
                        return None
        return self._session_row(row, message_count=0)

    def get_session(self, session_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT s.id, s.user_id, s.title, s.created_at, s.updated_at, "
                    "       (SELECT count(*) FROM messages m WHERE m.session_id = s.id) "
                    "FROM sessions s WHERE s.id = %s::uuid AND s.user_id = %s;",
                    (str(session_id), user_id),
                )
                row = cur.fetchone()
        if row is None:
            return None
        return self._session_row(row[:5], message_count=int(row[5]))

    def list_sessions(self, user_id: str, limit: int, offset: int) -> Dict[str, Any]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT count(*) FROM sessions WHERE user_id = %s;", (user_id,)
                )
                total = int(cur.fetchone()[0])
                cur.execute(
                    "SELECT s.id, s.user_id, s.title, s.created_at, s.updated_at, "
                    "       (SELECT count(*) FROM messages m WHERE m.session_id = s.id) "
                    "FROM sessions s WHERE s.user_id = %s "
                    "ORDER BY s.updated_at DESC, s.id DESC "
                    "LIMIT %s OFFSET %s;",
                    (user_id, limit, offset),
                )
                rows = cur.fetchall()
        out = [self._session_row(r[:5], message_count=int(r[5])) for r in rows]
        return {"rows": out, "total": total}

    def delete_session(self, session_id: str, user_id: str) -> bool:
        with self._connection() as conn:
            with conn.cursor() as cur:
                # messages cascade via ON DELETE CASCADE. The token map lives in
                # Vault and is purged by the caller first (orchestrator/app.py).
                cur.execute(
                    "DELETE FROM sessions WHERE id = %s::uuid AND user_id = %s;",
                    (str(session_id), user_id),
                )
                return cur.rowcount > 0

    # -- messages ----------------------------------------------------------
    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        pii_detected: List[Dict[str, Any]],
        action_taken: Optional[str],
        title_hint: Optional[str],
        block_info: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        sid = str(session_id)
        info = _block_info(block_info)
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO messages (session_id, role, content, pii_detected, "
                    "action_taken, blocked_layer, blocked_reason, blocked_types) "
                    "VALUES (%s::uuid, %s, %s, %s::jsonb, %s, %s, %s, %s::jsonb) "
                    "RETURNING id, created_at;",
                    (sid, role, content, json.dumps(pii_detected or []), action_taken,
                     info["blocked_layer"], info["blocked_reason"],
                     json.dumps(info["blocked_types"])),
                )
                row = cur.fetchone()
                # Bump the session's updated_at (so it sorts to the top of the
                # sidebar) and set its title from the first message if still unset.
                cur.execute(
                    "UPDATE sessions SET updated_at = now(), "
                    "title = COALESCE(title, %s) WHERE id = %s::uuid;",
                    (title_hint, sid),
                )
        return {
            "id": int(row[0]),
            "session_id": sid,
            "role": role,
            "content": content,
            "pii_detected": pii_detected or [],
            "action_taken": action_taken,
            "created_at": row[1],
            **info,
        }

    def get_messages(
        self, session_id: str, limit: Optional[int], newest_first: bool
    ) -> List[Dict[str, Any]]:
        statement = (
            _SELECT_MESSAGES_DESC_SQL if newest_first else _SELECT_MESSAGES_ASC_SQL
        )
        # LIMIT NULL == no limit, so a single statement covers both cases.
        params: List[Any] = [str(session_id), int(limit) if limit else None]
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(statement, params)
                rows = cur.fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            pii = _json_list(r[4])
            out.append(
                {
                    "id": int(r[0]),
                    "session_id": str(r[1]),
                    "role": r[2],
                    "content": r[3],
                    "pii_detected": pii or [],
                    "action_taken": r[5],
                    "created_at": r[6],
                    **_block_info({
                        "blocked_layer": r[7] if len(r) > 7 else None,
                        "blocked_reason": r[8] if len(r) > 8 else None,
                        "blocked_types": _json_list(r[9]) if len(r) > 9 else [],
                    }),
                }
            )
        return out

    def count_messages(self, session_id: str) -> int:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT count(*) FROM messages WHERE session_id = %s::uuid;",
                    (str(session_id),),
                )
                return int(cur.fetchone()[0])

    def close(self) -> None:
        if self._pool is not None:
            try:
                self._pool.close()
            except DB_ERRORS as exc:
                logger.error("Error closing the sessions DB connection pool (%s).",
                             type(exc).__name__)
            self._pool = None

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _session_row(row: Sequence[Any], message_count: int) -> Dict[str, Any]:
        return {
            "id": str(row[0]),
            "user_id": row[1],
            "title": row[2],
            "created_at": row[3],
            "updated_at": row[4],
            "message_count": message_count,
        }


# ==========================================================================
# Public client
# ==========================================================================
class SessionStore:
    """Conversation-history facade over PostgreSQL, with an in-memory dev fallback.

    Parameters
    ----------
    url:
        libpq URL. Defaults to ``SESSIONSDB_URL`` then ``RULESDB_URL`` then
        ``VECTORDB_URL`` (all live on the same Vault host). Unset -> in-memory dev
        backend.
    max_context_messages:
        Default number of most-recent messages replayed to Bedrock as multi-turn
        context (``CHAT_HISTORY_MESSAGES``; default 10). Kept modest so the prompt
        stays bounded.
    backend:
        Inject a backend directly (tests). Overrides ``url``.
    """

    def __init__(
        self,
        url: Optional[str] = None,
        *,
        max_context_messages: Optional[int] = None,
        backend: Any = None,
    ) -> None:
        self.url = (
            url
            if url is not None
            else (
                os.environ.get("SESSIONSDB_URL")
                or os.environ.get("RULESDB_URL")
                or os.environ.get("VECTORDB_URL")
            )
        )
        self.max_context_messages = (
            max_context_messages
            if max_context_messages is not None
            else _default_context_messages()
        )

        if backend is not None:
            self._backend = backend
        elif self.url:
            self._backend = _PostgresSessionsBackend(self.url)
        else:
            self._backend = _MemorySessionsBackend()

    # -- status ------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        """True when backed by a persistent PostgreSQL store (not the dev fallback)."""
        return bool(getattr(self._backend, "persistent", False))

    def ensure_schema(self) -> None:
        """Create the session tables + indexes (idempotent)."""
        self._backend.ensure_schema()

    # -- sessions ----------------------------------------------------------
    def create_session(
        self,
        user_id: str,
        title: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Create (or adopt an owned) session. Returns None if the id belongs to
        another user or on any DB error (caller then skips persistence)."""
        if not user_id:
            return None
        if session_id is not None and not _is_uuid(session_id):
            return None
        try:
            return self._backend.create_session(user_id, title, session_id)
        except DB_ERRORS as exc:  # never break the chat on a DB hiccup
            logger.error("create_session failed (%s).", type(exc).__name__)
            return None

    def get_session(
        self, session_id: str, user_id: str
    ) -> Optional[Dict[str, Any]]:
        """Return the owned session, or None if missing / not owned / on error."""
        if not (session_id and user_id and _is_uuid(session_id)):
            return None
        try:
            return self._backend.get_session(str(session_id), user_id)
        except DB_ERRORS as exc:
            logger.error("get_session failed (%s).", type(exc).__name__)
            return None

    def list_sessions(
        self, user_id: str, *, limit: int = 50, offset: int = 0
    ) -> Dict[str, Any]:
        """List a user's sessions, newest first. Fails soft to an empty page."""
        limit = max(1, min(int(limit), 200))
        offset = max(0, int(offset))
        try:
            return self._backend.list_sessions(user_id, limit, offset)
        except DB_ERRORS as exc:
            logger.error("list_sessions failed (%s).", type(exc).__name__)
            return {"rows": [], "total": 0}

    def delete_session(self, session_id: str, user_id: str) -> bool:
        """Delete an owned session (messages cascade). False if not owned."""
        if not (session_id and user_id and _is_uuid(session_id)):
            return False
        try:
            return self._backend.delete_session(str(session_id), user_id)
        except DB_ERRORS as exc:
            logger.error("delete_session failed (%s).", type(exc).__name__)
            return False

    # -- messages ----------------------------------------------------------
    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        pii_detected: Optional[List[Dict[str, Any]]] = None,
        action_taken: Optional[str] = None,
        set_title: bool = False,
        blocked_layer: Optional[str] = None,
        blocked_reason: Optional[str] = None,
        blocked_types: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Append a message; optionally seed the session title from it (first turn).

        ``content`` is expected to be PII-free (tokenized/masked). ``blocked_*`` are
        set only on a blocked user turn (layer, short PII-free reason, entity types).
        Fails soft.
        """
        if not (session_id and _is_uuid(session_id)) or role not in models.Role.ALL:
            return None
        title_hint = _preview(content) if set_title else None
        try:
            return self._backend.add_message(
                str(session_id),
                role,
                content,
                pii_detected or [],
                action_taken,
                title_hint,
                {"blocked_layer": blocked_layer, "blocked_reason": blocked_reason,
                 "blocked_types": blocked_types or []},
            )
        except DB_ERRORS as exc:
            logger.error("add_message failed (%s).", type(exc).__name__)
            return None

    def get_messages(
        self, session_id: str, *, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """All messages for a session, chronological. Fails soft to []."""
        if not (session_id and _is_uuid(session_id)):
            return []
        try:
            return self._backend.get_messages(str(session_id), limit, False)
        except DB_ERRORS as exc:
            logger.error("get_messages failed (%s).", type(exc).__name__)
            return []

    def get_context_messages(
        self, session_id: str, *, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """The most-recent ``limit`` messages, in chronological order, for replay
        to Bedrock as multi-turn context. Fails soft to []."""
        if not (session_id and _is_uuid(session_id)):
            return []
        n = self.max_context_messages if limit is None else max(0, int(limit))
        if n <= 0:
            return []
        try:
            recent = self._backend.get_messages(str(session_id), n, True)
        except DB_ERRORS as exc:
            logger.error("get_context_messages failed (%s).", type(exc).__name__)
            return []
        recent.reverse()  # newest-first -> chronological
        return recent

    def close(self) -> None:
        try:
            self._backend.close()
        except DB_ERRORS as exc:
            logger.error("Error closing the sessions store (%s).", type(exc).__name__)


def _default_context_messages() -> int:
    raw = os.environ.get("CHAT_HISTORY_MESSAGES")
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            logger.warning("CHAT_HISTORY_MESSAGES=%r is not an int; using 10.", raw)
    return 10
