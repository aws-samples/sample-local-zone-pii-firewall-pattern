# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Step 8 result cache: Layer 1 detection results and Bedrock replies.

Two tables in the RulesDB PostgreSQL on the Vault host (``rulesdb/models.py``):

``detection_cache``
    key   = HMAC(user subject, message text, cache version, Layer 1 rule-set
            fingerprint, detector config)
    value = the spans only: ``start``, ``end``, ``type``, ``score`` and the type
            label ``raw_type``. Never the text: on a hit the
            entity text is re-cut from the caller's own message.

``response_cache``
    key   = HMAC(user subject, cache version, model id, Layer 3 prompt, guardrail
            id + version, extra system prompt, the full TOKENIZED request incl. the
            replayed history)
    value = the TOKENIZED Bedrock reply (exactly what the session history already
            stores), never re-hydrated text.

Keys are HMAC-SHA256 under a key derived from the Vault HMAC key (domain separated
from the tokenizer's use of it), so a row reveals nothing about its inputs and a
key cannot be recomputed without the Vault key. The user subject (``sub``, in both
IdP modes) is part of every key, so users never share an entry.

Invalidation: ``cache_settings.version`` is part of every key. Every admin policy,
rule, allowlist or review-queue change calls :meth:`ResultCache.invalidate`, which
bumps it, so older rows are never read again and expire by TTL. If that bump fails
the cache stays OFF until a later bump succeeds (stale entries are never served).
The rule-set fingerprint additionally pins a detection entry to the custom
patterns + allowlist that were actually applied.

TTL (``RESULT_CACHE_TTL_SECONDS``, default 24 h) is enforced on read by the
database clock; expired rows are purged opportunistically.

Failure posture: the cache is an optimisation, never a dependency. Any database
error makes it behave as OFF (logged once, retried after ``retry_after`` seconds);
no method used on the request path raises. Admin operations (toggle, clear) raise
:class:`CacheUnavailable` so the admin console can answer 503.

Without a persistent RulesDB (dev, unit tests) the cache is OFF unless
``require_persistent=False`` is passed.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from db_connection import DB_ERRORS

logger = logging.getLogger("pii_firewall.result_cache")

# Audit action recorded for every cache hit.
CACHE_HIT = "CACHE_HIT"

DEFAULT_TTL_SECONDS = 24 * 3600
_MAX_TTL_SECONDS = 30 * 24 * 3600
# Bumped when the key layout or the stored value shape changes.
_SCHEMA = 1
_KEY_CONTEXT = b"pii-firewall/result-cache/v1"
# Type labels that may be stored next to a span (detector labels such as "person",
# "first name", "CUSTOM_PATTERN:12", "PERSON+LAST NAME"). Anything else is dropped.
_LABEL_RE = re.compile(r"^[A-Za-z0-9_:+.\- ]{1,128}$")
_PURGE_EVERY_S = 600.0


class CacheUnavailable(RuntimeError):
    """The cache database could not be reached for an admin operation."""


def ttl_from_env(environ: Optional[Mapping[str, str]] = None) -> int:
    raw = (environ if environ is not None else os.environ).get("RESULT_CACHE_TTL_SECONDS", "")
    try:
        value = int(raw) if str(raw).strip() else DEFAULT_TTL_SECONDS
    except ValueError:
        return DEFAULT_TTL_SECONDS
    return max(60, min(_MAX_TTL_SECONDS, value))


def source_digest(paths: Iterable[Any]) -> str:
    """SHA-256 over the given source files (module objects or paths), so a deploy
    that changes detection code also changes every detection key."""
    digest = hashlib.sha256()
    for item in paths:
        path = Path(getattr(item, "__file__", item))
        digest.update(path.name.encode("utf-8"))
        try:
            digest.update(path.read_bytes())
        except OSError:
            digest.update(b"<unreadable>")
    return digest.hexdigest()


def ruleset_fingerprint(rules: Any) -> str:
    """Stable hash of a Layer 1 ``RuleSet``: its patterns, allowlists, aliases and
    word-list changes (a set without word-list changes hashes as before)."""
    patterns = sorted(
        (str(pid), str(etype), str(getattr(compiled, "pattern", compiled)))
        for pid, etype, compiled in (getattr(rules, "patterns", ()) or ())
    )
    allow_any = sorted(repr(v) for v in (getattr(rules, "allow_any", ()) or ()))
    allow_typed = sorted(repr(v) for v in (getattr(rules, "allow_typed", ()) or ()))
    aliases = sorted(repr(v) for v in (getattr(rules, "aliases", ()) or ()))
    words = sorted(repr(v) for v in (getattr(rules, "word_lists", ()) or ()))
    parts = [patterns, allow_any, allow_typed, aliases] + ([words] if words else [])
    blob = json.dumps(parts, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _label(value: Any) -> Optional[str]:
    text = str(value) if value is not None else ""
    return text if _LABEL_RE.match(text) else None


def spans_only(text: str, entities: Sequence[Mapping[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    """The storable form of Layer 1 entities, or None when one cannot be stored
    without its text (no valid offsets or an unexpected type value)."""
    out: List[Dict[str, Any]] = []
    for entity in entities or ():
        try:
            start, end = int(entity["start"]), int(entity["end"])
        except (KeyError, TypeError, ValueError):
            return None
        etype = _label(entity.get("type"))
        if etype is None or not 0 <= start < end <= len(text):
            return None
        span: Dict[str, Any] = {"start": start, "end": end, "type": etype}
        score = entity.get("score")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            span["score"] = float(score)
        raw_type = _label(entity.get("raw_type"))
        if raw_type is not None:
            span["raw_type"] = raw_type
        out.append(span)
    return out


def _rebuild(text: str, spans: Any) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(spans, list):
        return None
    out: List[Dict[str, Any]] = []
    for span in spans:
        if not isinstance(span, dict):
            return None
        try:
            start, end = int(span["start"]), int(span["end"])
        except (KeyError, TypeError, ValueError):
            return None
        if not 0 <= start < end <= len(text):
            return None
        entity = dict(span)
        entity["text"] = text[start:end]
        out.append(entity)
    return out


class ResultCache:
    """Detection + response cache over the RulesDB facade (see module docstring).

    ``store_provider`` returns the RulesDB client at call time (so a swapped client
    is picked up). ``key`` is the Vault HMAC key (bytes).
    """

    def __init__(
        self,
        store_provider: Callable[[], Any],
        key: bytes,
        *,
        ttl_seconds: Optional[int] = None,
        require_persistent: bool = True,
        retry_after: float = 30.0,
        settings_ttl: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not key:
            raise ValueError("ResultCache needs the HMAC key.")
        self._store_provider = store_provider
        self._key = hmac.new(bytes(key), _KEY_CONTEXT, hashlib.sha256).digest()
        self.ttl_seconds = int(ttl_seconds) if ttl_seconds is not None else ttl_from_env()
        self._require_persistent = require_persistent
        self._retry_after = float(retry_after)
        self._settings_ttl = float(settings_ttl)
        self._clock = clock
        self._lock = threading.Lock()
        self._settings: Optional[Dict[str, Any]] = None
        self._settings_at = 0.0
        self._down_until = 0.0
        self._down_logged = False
        self._bump_pending = False
        self._next_purge = 0.0

    # -- plumbing ----------------------------------------------------------
    def _store(self) -> Any:
        store = self._store_provider()
        if store is None or not getattr(store, "supports_cache", False):
            return None
        if self._require_persistent and not getattr(store, "enabled", False):
            return None
        return store

    def _failed(self, operation: str, exc: BaseException) -> None:
        with self._lock:
            self._down_until = self._clock() + self._retry_after
            self._settings = None
            first = not self._down_logged
            self._down_logged = True
        if first:
            logger.warning(
                "Result cache unavailable (%s during %s); behaving as cache OFF until "
                "the database answers again. Requests are not affected.",
                type(exc).__name__, operation)

    def _recovered(self) -> None:
        if self._down_logged:
            with self._lock:
                self._down_logged = False
            logger.info("Result cache database reachable again.")

    def _state(self) -> Optional[Dict[str, Any]]:
        """``{enabled, version}`` when the cache may be used now, else None."""
        store = self._store()
        if store is None:
            return None
        now = self._clock()
        with self._lock:
            if now < self._down_until:
                return None
            if self._settings is not None and now - self._settings_at < self._settings_ttl \
                    and not self._bump_pending:
                return dict(self._settings)
            pending = self._bump_pending
        read = False
        try:
            if pending:
                store.bump_cache_version(updated_by="result-cache-retry")
            row = store.get_cache_settings() or {}
            read = True
        except DB_ERRORS as exc:
            read = True
            self._failed("settings read", exc)
            return None
        finally:
            if not read:  # any other error type: cache OFF, then the error propagates
                self._failed("settings read", sys.exc_info()[1])
        settings = {"enabled": bool(row.get("enabled", True)),
                    "version": int(row.get("version", 0))}
        with self._lock:
            self._settings, self._settings_at = settings, now
            if pending:
                self._bump_pending = False
        self._recovered()
        return dict(settings)

    def _hmac(self, kind: str, version: int, parts: Sequence[Any]) -> str:
        payload = json.dumps([_SCHEMA, kind, int(version), list(parts)],
                             ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        return hmac.new(self._key, payload.encode("utf-8"), hashlib.sha256).hexdigest()

    def _maybe_purge(self, store: Any) -> None:
        now = self._clock()
        with self._lock:
            if now < self._next_purge:
                return
            self._next_purge = now + _PURGE_EVERY_S
        try:
            store.cache_purge_expired()
        except DB_ERRORS as exc:
            self._failed("purge", exc)

    def _get(self, kind: str, parts: Sequence[Any]) -> Any:
        state = self._state()
        if not state or not state["enabled"]:
            return None
        store = self._store()
        found = False
        try:
            value = store.cache_get(kind, self._hmac(kind, state["version"], parts))
            found = True
        except DB_ERRORS as exc:
            found = True
            self._failed(f"{kind} lookup", exc)
            return None
        finally:
            if not found:  # any other error type: cache OFF (never a hit), then it propagates
                self._failed(f"{kind} lookup", sys.exc_info()[1])
        return value

    def _put(self, kind: str, parts: Sequence[Any], value: Any) -> None:
        state = self._state()
        if not state or not state["enabled"]:
            return
        store = self._store()
        stored = False
        try:
            store.cache_put(kind, self._hmac(kind, state["version"], parts), value,
                            self.ttl_seconds)
            stored = True
        except DB_ERRORS as exc:
            stored = True
            self._failed(f"{kind} store", exc)
            return
        finally:
            if not stored:  # any other error type: cache OFF, then it propagates
                self._failed(f"{kind} store", sys.exc_info()[1])
        self._maybe_purge(store)

    # -- request path (a store error is a miss; an unlisted error type propagates) --
    def lookup_detection(self, subject: Optional[str], text: str, *, rules_fp: str,
                         detector_fp: str) -> Optional[List[Dict[str, Any]]]:
        if not subject or not text:
            return None
        spans = self._get("detection", [subject, text, rules_fp, detector_fp])
        return _rebuild(text, spans) if spans is not None else None

    def store_detection(self, subject: Optional[str], text: str,
                        entities: Sequence[Mapping[str, Any]], *, rules_fp: str,
                        detector_fp: str) -> None:
        if not subject or not text:
            return
        spans = spans_only(text, entities)
        if spans is None:
            return
        self._put("detection", [subject, text, rules_fp, detector_fp], spans)

    def lookup_response(self, subject: Optional[str],
                        request: Mapping[str, Any]) -> Optional[str]:
        if not subject:
            return None
        value = self._get("response", [subject, dict(request)])
        return value if isinstance(value, str) and value else None

    def store_response(self, subject: Optional[str], request: Mapping[str, Any],
                       tokenized_response: str) -> None:
        if not subject or not isinstance(tokenized_response, str) or not tokenized_response:
            return
        self._put("response", [subject, dict(request)], tokenized_response)

    def invalidate(self, reason: str, updated_by: Optional[str] = None) -> None:
        """Bump the cache version after a policy/rule/allowlist/review change. On a
        DB error the cache stays OFF until a later bump succeeds."""
        store = self._store()
        if store is None:
            return
        try:
            version = store.bump_cache_version(updated_by=updated_by)
        except DB_ERRORS as exc:
            with self._lock:
                self._bump_pending = True
            self._failed("invalidation", exc)
            logger.error("Result cache NOT invalidated after %s; it stays off until "
                         "the version bump succeeds.", reason)
            return
        with self._lock:
            if self._settings is not None:
                self._settings["version"] = int(version)
                self._settings_at = self._clock()
            self._bump_pending = False
        self._recovered()
        logger.info("Result cache invalidated (%s): version %d.", reason, version)

    # -- admin (raise CacheUnavailable) -------------------------------------
    def status(self) -> Dict[str, Any]:
        store = self._store()
        base = {"ttl_seconds": self.ttl_seconds, "available": False, "enabled": False,
                "version": None, "entries": None}
        if store is None:
            base["reason"] = "no persistent database"
            return base
        try:
            row = store.get_cache_settings() or {}
            entries = store.cache_stats()
        except DB_ERRORS as exc:
            self._failed("status", exc)
            base["reason"] = "database unavailable"
            return base
        self._recovered()
        base.update(available=True, enabled=bool(row.get("enabled", True)),
                    version=int(row.get("version", 0)),
                    entries={"detection": int(entries.get("detection", 0)),
                             "response": int(entries.get("response", 0))})
        if self._bump_pending:
            base["reason"] = "invalidation pending; cache off until it succeeds"
        return base

    def set_enabled(self, enabled: bool, updated_by: Optional[str]) -> None:
        store = self._store()
        if store is None:
            raise CacheUnavailable("no persistent database")
        try:
            store.save_cache_enabled(enabled=bool(enabled), updated_by=updated_by)
        except DB_ERRORS as exc:
            self._failed("toggle", exc)
            raise CacheUnavailable(type(exc).__name__) from exc
        with self._lock:
            self._settings = None
        logger.info("Result cache %s by an admin.", "enabled" if enabled else "disabled")

    def clear(self, updated_by: Optional[str]) -> int:
        store = self._store()
        if store is None:
            raise CacheUnavailable("no persistent database")
        try:
            removed = store.cache_clear()
            store.bump_cache_version(updated_by=updated_by)
        except DB_ERRORS as exc:
            self._failed("clear", exc)
            raise CacheUnavailable(type(exc).__name__) from exc
        with self._lock:
            self._settings = None
        logger.info("Result cache cleared by an admin (%d row(s)).", removed)
        return removed
