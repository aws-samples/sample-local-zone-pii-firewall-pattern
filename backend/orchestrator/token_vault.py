# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""PII Firewall - the session-scoped token map, stored in HashiCorp Vault.

Every reversible ``<PII:TYPE:HASH>`` token minted in a chat session (or by an upload
attached to it) is written to Vault's KV v2 mount as::

    kv/pii-firewall/tokens/<session_id>/<TYPE>-<HASH>   {"value": ..., "type": ...,
                                                         "token": ...}

and re-hydration reads exactly the tokens that occur in the text being shown. This
is the ONLY place a raw PII value is stored by the Backend: the conversation store
in PostgreSQL holds tokenized text only, and there is no PostgreSQL copy of the map.

Failure posture (fail closed, never guess)
------------------------------------------
* :meth:`put_mappings` raises :class:`TokenVaultError` if any mapping cannot be
  written. ``/chat`` turns that into a 503 BEFORE calling Bedrock, so a token is
  never sent out that could not be reversed later.
* :meth:`lookup` returns only the tokens it could read and verify. A token that is
  missing, unreadable, or whose stored record does not match the token stays in
  the reply as ``<PII:...>``.
* :meth:`purge_session` raises if the session's mappings cannot be deleted, so the
  caller keeps the session (and can retry) rather than orphaning raw values.

Session ownership is checked by the caller (``SessionStore.get_session(sid, user)``)
before any of these run; the paths here are additionally restricted to a UUID
session id and a well-formed token, so no caller-supplied string can address a
Vault path outside ``pii-firewall/tokens/<uuid>/``.

Backends
--------
``VaultTokenVault`` on a deployed Backend (``VAULT_ADDR`` set; required outside dev
mode). ``MemoryTokenVault`` for local development and unit tests.
"""
from __future__ import annotations

import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from orchestrator.tokenizer import TOKEN_RE
from orchestrator.vault_client import VaultClient, VaultError

LOG = logging.getLogger("pii_firewall.token_vault")

TOKENS_PREFIX = "pii-firewall/tokens"
# (token, entity_type, original_value)
TokenTriple = Tuple[str, str, str]


class TokenVaultError(RuntimeError):
    """The token map could not be written or purged; the caller must fail closed."""


def _session_key(session_id: str) -> Optional[str]:
    try:
        return str(uuid.UUID(str(session_id)))
    except (ValueError, AttributeError, TypeError):
        return None


def _token_key(token: str) -> Optional[str]:
    match = TOKEN_RE.fullmatch(token or "")
    if match is None:
        return None
    return f"{match.group(1)}-{match.group(2)}"


def _valid_triples(mappings: Iterable[TokenTriple]) -> Dict[str, TokenTriple]:
    """De-duplicated, validated mappings keyed by Vault key name."""
    out: Dict[str, TokenTriple] = {}
    for token, etype, value in mappings:
        key = _token_key(token)
        if key is None or not isinstance(value, str):
            raise TokenVaultError("refusing to store a malformed token mapping.")
        out.setdefault(key, (token, etype, value))
    return out


class MemoryTokenVault:
    """In-process token map (dev / CI). Same contract as :class:`VaultTokenVault`."""

    persistent = False

    def __init__(self) -> None:
        self._maps: Dict[str, Dict[str, str]] = {}
        self._lock = threading.Lock()

    def put_mappings(self, session_id: str, mappings: Iterable[TokenTriple]) -> None:
        sid = _session_key(session_id)
        if sid is None:
            raise TokenVaultError("token mappings need a session id.")
        triples = _valid_triples(mappings)
        with self._lock:
            bucket = self._maps.setdefault(sid, {})
            for token, _etype, value in triples.values():
                bucket.setdefault(token, value)

    def lookup(self, session_id: str, tokens: Iterable[str]) -> Dict[str, str]:
        sid = _session_key(session_id)
        if sid is None:
            return {}
        with self._lock:
            bucket = self._maps.get(sid, {})
            return {t: bucket[t] for t in tokens if t in bucket}

    def purge_session(self, session_id: str) -> None:
        sid = _session_key(session_id)
        if sid is None:
            return
        with self._lock:
            self._maps.pop(sid, None)


class VaultTokenVault:
    """Token map in Vault KV v2. Reads and writes run in parallel (bounded pool)."""

    persistent = True

    def __init__(self, client: VaultClient, *, prefix: str = TOKENS_PREFIX,
                 max_workers: int = 8) -> None:
        self._client = client
        self._prefix = prefix.strip("/")
        self._max_workers = max(1, int(max_workers))

    def _path(self, sid: str, key: str) -> str:
        return f"{self._prefix}/{sid}/{key}"

    def _map(self, fn, items: Sequence) -> List:
        if len(items) <= 1:
            return [fn(item) for item in items]
        with ThreadPoolExecutor(max_workers=min(self._max_workers, len(items))) as pool:
            return list(pool.map(fn, items))

    def put_mappings(self, session_id: str, mappings: Iterable[TokenTriple]) -> None:
        sid = _session_key(session_id)
        if sid is None:
            raise TokenVaultError("token mappings need a session id.")
        triples = _valid_triples(mappings)
        if not triples:
            return

        def _write(item) -> Optional[str]:
            key, (token, etype, value) = item
            try:
                self._client.kv_create(self._path(sid, key),
                                       {"value": value, "type": etype, "token": token})
                return None
            except VaultError as exc:
                return type(exc).__name__

        failures = [f for f in self._map(_write, list(triples.items())) if f]
        if failures:
            # Counts and the error class only; never a value.
            LOG.error("Session %s: %d of %d mapping(s) not written to the vault: %s",
                      sid, len(failures), len(triples), failures[0])
            raise TokenVaultError(
                f"{len(failures)} of {len(triples)} token mapping(s) could not be stored."
            )

    def lookup(self, session_id: str, tokens: Iterable[str]) -> Dict[str, str]:
        sid = _session_key(session_id)
        if sid is None:
            return {}
        wanted = [(t, _token_key(t)) for t in dict.fromkeys(tokens)]
        wanted = [(t, k) for t, k in wanted if k is not None]
        if not wanted:
            return {}

        def _read(item) -> Tuple[str, Optional[str], bool]:
            token, key = item
            try:
                data = self._client.kv_read(self._path(sid, key))
            except VaultError:
                return token, None, True
            if not data or data.get("token") != token or not isinstance(data.get("value"), str):
                return token, None, False
            return token, data["value"], False

        found: Dict[str, str] = {}
        errors = 0
        for token, value, failed in self._map(_read, wanted):
            errors += int(failed)
            if value is not None:
                found[token] = value
        if errors:
            LOG.error("Session %s: %d of %d token(s) could not be read from the vault and "
                      "stay unresolved.", sid, errors, len(wanted))
        return found

    def purge_session(self, session_id: str) -> None:
        sid = _session_key(session_id)
        if sid is None:
            return
        base = f"{self._prefix}/{sid}"
        try:
            keys = self._client.kv_list(base)
            for key in keys:
                self._client.kv_destroy(f"{base}/{key.strip('/')}")
        except VaultError as exc:
            raise TokenVaultError(f"could not delete the session's token mappings: {exc}") from exc


def token_vault_from_client(client: Optional[VaultClient]):
    """``VaultTokenVault`` when a Vault client is configured, else the memory store."""
    return VaultTokenVault(client) if client is not None else MemoryTokenVault()
