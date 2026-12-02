# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Rules DB / policy engine for the PII Firewall.

Responsibilities
----------------
* Confidence thresholds per entity type (optionally per department).
* An allowlist of known non-PII values that would otherwise look like PII
  (``check_whitelist`` / ``get_entity_exceptions``).
* Extra (optionally department-scoped) regex patterns layered on the built-in
  detector taxonomy (``get_custom_patterns``).
* An audit trail of every detection decision (``log_detection``) that stores a
  PII-SAFE summary by default.
* A feedback loop: when a later layer (esp. Layer 3, the model system prompt)
  catches PII that Layer 1 missed, ``add_feedback_rule`` records a rule so Layer 1
  improves over time; those rules are then returned by ``get_custom_patterns``.

Backends
--------
* PostgreSQL when ``RULESDB_URL`` (or, as a convenience, ``VECTORDB_URL``, since
  both live on the same Vault-host PostgreSQL) is set.
* An in-process store otherwise (dev / CI), so ``/chat`` still works without a
  database. Same public API either way.

Failure posture (why each read fails the "safe" way)
----------------------------------------------------
On a DB error the reads degrade toward *more* protection, never less:
  ``check_whitelist``      -> False   (nothing is allowlisted -> treat as PII)
  ``get_entity_exceptions``-> None    (no exception -> treat as PII)
  ``get_threshold``        -> default (a sane confidence floor)
  ``get_custom_patterns``  -> []      (fall back to built-in detection)
Writes (``log_detection``, ``add_feedback_rule``) log the error and return
``None`` rather than breaking the user request; production should queue/retry
audit writes so no decision is silently lost.

Environment
-----------
RULESDB_URL            libpq URL for the policy DB. Falls back to ``VECTORDB_URL``.
                       Unset -> in-memory dev fallback.
DEFAULT_PII_THRESHOLD  Confidence floor when no rule matches (default 0.5, aligned
                       with the GLiNER detector default).
RULESDB_AUDIT_RAW      "1"/"true" to store raw PII values in ``audit_log.entities``.
                       Default FALSE: only type/offsets/score are stored, so the
                       audit trail never becomes a second copy of the PII.

Security
--------
Every statement is a fixed string literal with ``%s`` bound parameters; no user
value and no identifier is ever interpolated into SQL text. Optional filters are
toggled by NULL parameters rather than by composing clauses.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterator, List, Optional, Sequence

import db_connection
from db_connection import DB_ERRORS
from log_safety import AdminInputError

from . import models


logger = logging.getLogger("pii_firewall.rulesdb.client")

_REVIEW_STATUSES_TEXT = ", ".join(models.REVIEW_STATUSES)

_DEFAULT_THRESHOLD_FALLBACK = 0.5


def _default_threshold() -> float:
    raw = os.environ.get("DEFAULT_PII_THRESHOLD")
    if raw:
        try:
            return float(raw)
        except ValueError:
            logger.warning("DEFAULT_PII_THRESHOLD=%r is not a float; using 0.5.", raw)
    return _DEFAULT_THRESHOLD_FALLBACK


def _audit_raw_enabled() -> bool:
    return os.environ.get("RULESDB_AUDIT_RAW", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _env_int(name: str) -> Optional[int]:
    """Parse a positive int from ``name``; None if unset/invalid (with a warning)."""
    raw = os.environ.get(name)
    if not raw:
        return None
    try:
        value = int(raw)
        return value if value > 0 else None
    except ValueError:
        logger.warning("%s=%r is not a positive int; ignoring.", name, raw)
        return None


# Recorded as ``cache_settings.updated_by`` when the name-entry migration bumps it.
_NAME_MIGRATION_ACTOR = "migration:single-name-entry"
# Recorded as ``cache_settings.updated_by`` when the default-policy migration bumps it.
_DEFAULTS_MIGRATION_ACTOR = "migration:default-policies"


def _rowcount(cur: Any) -> int:
    return max(int(getattr(cur, "rowcount", 0) or 0), 0)


def _log_name_migration(result: Dict[str, int]) -> None:
    """One log line when the name-entry migration changed anything."""
    if any(result.values()):
        logger.info(
            "Rules DB name-entry migration: deleted %d first/middle/last name rule "
            "row(s), created NAME from the strictest part: %s, re-typed %d pattern/"
            "allowlist/review/feedback row(s) to NAME; cache version bumped.",
            result.get("deleted", 0), "yes" if result.get("created") else "no",
            result.get("retyped", 0),
        )


def _log_defaults_migration(changed: int) -> None:
    """One log line when the default-policy migration moved any row."""
    if changed:
        logger.info(
            "Rules DB default-policy migration: moved %d row(s) that followed an old "
            "default to the new default; rows an admin set were left as they are; "
            "cache version bumped.", changed,
        )


def _log_added_types(created: int) -> None:
    """One log line when the added-types migration created a row."""
    if created:
        logger.info("Rules DB added-types migration: created %d default row(s) for new "
                    "entity types; existing rows were left as they are.", created)


def _accepted_descriptions(patterns: Sequence[Dict[str, Any]],
                           aliases: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``[{entity_type, description, pattern}]`` of every accepted (``admin``)
    description of an enabled pattern or an alias (``pattern`` is the pattern text, or
    None for an alias), so the loader can check the text against it before use."""
    out: List[Dict[str, Any]] = []
    for row in list(patterns) + list(aliases):
        if (row.get("description_source") == models.DESCRIPTION_ADMIN
                and (row.get("description") or "").strip()):
            out.append({"entity_type": row.get("entity_type"),
                        "description": row.get("description"),
                        "pattern": row.get("pattern")})
    return out


def _entity_field(entity: Any, name: str) -> Any:
    if isinstance(entity, dict):
        return entity.get(name)
    return getattr(entity, name, None)


# ==========================================================================
# In-memory backend (dev / CI)
# ==========================================================================
class _MemoryRulesBackend:
    """In-process policy store. Not durable; for local dev and unit tests."""

    persistent = False

    def __init__(self, *, clock=None) -> None:
        import time as _time

        # Wall clock for the result-cache TTL (injectable for tests).
        self._clock = clock or _time.time
        self._cache: Dict[str, Dict[str, tuple]] = {"detection": {}, "response": {}}
        self._cache_settings: Optional[Dict[str, Any]] = None
        self._rules: List[models.Rule] = []
        self._whitelist: List[models.WhitelistEntry] = []
        self._audit: List[models.AuditLogEntry] = []
        self._feedback: Dict[tuple, models.FeedbackRule] = {}
        self._custom: List[models.CustomPattern] = []
        self._reviews: List[models.ReviewItem] = []
        self._alert_settings: Optional[Dict[str, Any]] = None
        self._vision_settings: Optional[Dict[str, Any]] = None
        # labels that hit the unknown-type default, and admin aliases.
        self._unmapped: Dict[tuple, Dict[str, Any]] = {}
        self._aliases: Dict[str, Dict[str, Any]] = {}
        self._word_lists: Dict[tuple, Dict[str, Any]] = {}
        self._seq = 0
        self._lock = threading.Lock()

    def ensure_schema(self) -> None:
        self.ensure_basic_schema()

    def ensure_basic_schema(self) -> None:
        # No DDL to run, but the per-medium migration applies here too, so a row
        # stored with one action and no image action is mapped identically,
        # and so does the name-entry migration.
        self.migrate_media_actions()
        _log_name_migration(self.migrate_name_entry())
        _log_defaults_migration(self.migrate_default_policies())
        _log_added_types(self.migrate_added_types())

    def ensure_vector_schema(self) -> None:
        return None

    def migrate_added_types(self) -> int:
        """A global ``source = 'default'`` row for each :data:`models.ADDED_DEFAULT_ROWS`
        type that has none, in a store that holds global rows (an empty store reads the
        shipped defaults). Existing rows are left alone. Returns the rows created."""
        created = 0
        with self._lock:
            if not any(r.department is None for r in self._rules):
                return 0  # an empty store reads the shipped defaults
            for entity_type, action, image_action in models.ADDED_DEFAULT_ROWS:
                if any(r.department is None and r.entity_type == entity_type
                       for r in self._rules):
                    continue
                self._rules.append(models.Rule(
                    entity_type=entity_type, threshold=None, action=action,
                    department=None, enabled=True, image_action=image_action,
                    source=models.RULE_SOURCE_DEFAULT, id=self._next_id()))
                created += 1
        return created

    def migrate_media_actions(self) -> int:
        """Apply :func:`models.migrate_rule_media` to every rule.

        Custom patterns and feedback rules carry a TEXT action only (the matched span
        becomes an entity of the row's type, and that type's policy decides), so a
        legacy BLUR there becomes MASK. Returns the number of rows changed.
        """
        changed = 0
        with self._lock:
            for rule in self._rules:
                new = models.migrate_rule_media(rule.entity_type, rule.action,
                                                rule.image_action)
                if new != (rule.action, rule.image_action):
                    rule.action, rule.image_action = new
                    changed += 1
            for item in list(self._custom) + list(self._feedback.values()):
                if (item.action or "").upper() == models.Action.BLUR:
                    item.action = models.Action.MASK
                    changed += 1
        return changed

    def migrate_name_entry(self) -> Dict[str, int]:
        """Fold the retired FIRST/MIDDLE/LAST_NAME rows into NAME.

        Same steps as the PostgreSQL backend: seed NAME from the strictest part when
        it has no global row, delete the global part rows, re-type custom patterns,
        feedback rules, allowlist entries and review items to NAME, and bump the cache
        version once if anything changed. A second run changes nothing.
        """
        retired = set(models.RETIRED_NAME_TYPES)
        name = models.NAME_TYPE
        with self._lock:
            parts = [r for r in self._rules if r.department is None and r.entity_type in retired]
            created = 0
            if parts and not any(r.department is None and r.entity_type == name
                                 for r in self._rules):
                seed = models.name_row_from_parts([vars(r) for r in parts])
                self._rules.append(models.Rule(
                    entity_type=name, threshold=seed["threshold"], action=seed["action"],
                    department=None, enabled=seed["enabled"],
                    verify_with_gemma=seed["verify_with_gemma"],
                    image_action=seed["image_action"], id=self._next_id()))
                created = 1
            self._rules = [r for r in self._rules if not any(r is p for p in parts)]
            retyped = 0
            for item in self._custom:
                if item.entity_type in retired:
                    item.entity_type, retyped = name, retyped + 1
            for entry in self._whitelist:
                if entry.type in retired:
                    entry.type, retyped = name, retyped + 1
            for review in self._reviews:
                if review.entity_type in retired:
                    review.entity_type, retyped = name, retyped + 1
            # (entity_type, pattern) is unique: a part rule whose pattern NAME (or an
            # earlier part) already has is dropped instead of re-typed.
            for key in sorted((k for k in self._feedback if k[0] in retired),
                              key=lambda k: self._feedback[k].id or 0):
                rule = self._feedback.pop(key)
                if (name, key[1]) not in self._feedback:
                    rule.entity_type = name
                    self._feedback[(name, key[1])] = rule
                retyped += 1
        result = {"deleted": len(parts), "created": created, "retyped": retyped}
        if any(result.values()):
            self.bump_cache_version(_NAME_MIGRATION_ACTOR)
        return result

    def migrate_default_policies(self) -> int:
        """Move global rows that still follow an old shipped default to the new one
        (:func:`models.migrate_default_row`). Rows an admin set are left alone. Bumps
        the cache version once if a row changed. Returns the number of rows changed."""
        changed = 0
        with self._lock:
            for rule in self._rules:
                if rule.department is not None:
                    continue
                new = models.migrate_default_row(rule.entity_type, rule.action,
                                                 rule.image_action, rule.source)
                if new is not None:
                    rule.action, rule.image_action = new
                    changed += 1
        if changed:
            self.bump_cache_version(_DEFAULTS_MIGRATION_ACTOR)
        return changed

    def verify_connection(self) -> None:
        # The in-memory backend is always "reachable"; nothing to round-trip.
        return None

    def _next_id(self) -> int:
        self._seq += 1
        return self._seq

    # -- rules -------------------------------------------------------------
    def add_rule(
        self,
        entity_type: str,
        threshold: Optional[float],
        action: str,
        department: Optional[str],
        enabled: bool,
        verify_with_gemma: bool = False,
        image_action: Optional[str] = None,
        source: Optional[str] = None,
    ) -> int:
        with self._lock:
            for rule in self._rules:
                if rule.entity_type == entity_type and rule.department == department:
                    rule.threshold = threshold
                    rule.action = action
                    rule.enabled = enabled
                    rule.verify_with_gemma = verify_with_gemma
                    rule.image_action = image_action
                    rule.source = source
                    return rule.id or 0
            rule = models.Rule(
                entity_type=entity_type,
                threshold=threshold,
                action=action,
                department=department,
                enabled=enabled,
                verify_with_gemma=verify_with_gemma,
                image_action=image_action,
                id=self._next_id(),
                source=source,
            )
            self._rules.append(rule)
            return rule.id or 0

    def get_threshold(
        self, entity_type: str, department: Optional[str]
    ) -> Optional[float]:
        specific = None
        glob = None
        with self._lock:
            for rule in self._rules:
                if not rule.enabled or rule.entity_type != entity_type:
                    continue
                if rule.threshold is None:
                    continue
                if department is not None and rule.department == department:
                    specific = rule.threshold
                elif rule.department is None:
                    glob = rule.threshold
        return specific if specific is not None else glob

    def get_action(
        self, entity_type: str, department: Optional[str]
    ) -> Optional[tuple]:
        """Return ``(action, enabled)`` for the best-matching rule, or ``None``.

        Department-specific rules take precedence over the global (NULL) rule,
        mirroring :meth:`get_threshold`. ``enabled`` is returned as-is so the
        client can decide how a disabled rule behaves.
        """
        specific = None
        glob = None
        with self._lock:
            for rule in self._rules:
                if rule.entity_type != entity_type:
                    continue
                if department is not None and rule.department == department:
                    specific = (rule.action, rule.enabled)
                elif rule.department is None:
                    glob = (rule.action, rule.enabled)
        return specific if specific is not None else glob

    def get_image_action(
        self, entity_type: str, department: Optional[str]
    ) -> Optional[tuple]:
        """``(image_action, action, enabled)`` for the best-matching rule, or ``None``.

        Same precedence as :meth:`get_action`. The text action is returned too so the
        client can derive an image action for a row the migration has not reached.
        """
        specific = None
        glob = None
        with self._lock:
            for rule in self._rules:
                if rule.entity_type != entity_type:
                    continue
                found = (rule.image_action, rule.action, rule.enabled)
                if department is not None and rule.department == department:
                    specific = found
                elif rule.department is None:
                    glob = found
        return specific if specific is not None else glob

    def get_verify_with_gemma(
        self, entity_type: str, department: Optional[str]
    ) -> Optional[bool]:
        """Return the verify-with-Gemma flag for the best-matching rule, or ``None``.

        Department-specific rules take precedence over the global (NULL) rule,
        mirroring :meth:`get_action`.
        """
        specific = None
        glob = None
        with self._lock:
            for rule in self._rules:
                if rule.entity_type != entity_type:
                    continue
                if department is not None and rule.department == department:
                    specific = bool(rule.verify_with_gemma)
                elif rule.department is None:
                    glob = bool(rule.verify_with_gemma)
        return specific if specific is not None else glob

    def list_rules(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "id": rule.id,
                    "entity_type": rule.entity_type,
                    "threshold": rule.threshold,
                    "action": rule.action,
                    "image_action": rule.image_action,
                    "department": rule.department,
                    "enabled": rule.enabled,
                    "verify_with_gemma": rule.verify_with_gemma,
                    "source": rule.source,
                }
                for rule in self._rules
            ]

    # -- whitelist ---------------------------------------------------------
    def add_whitelist_entry(
        self,
        text: str,
        type_: Optional[str],
        reason: Optional[str],
        created_by: Optional[str],
    ) -> int:
        with self._lock:
            entry = models.WhitelistEntry(
                text=text,
                type=type_,
                reason=reason,
                created_by=created_by,
                created_at=datetime.now(timezone.utc),
                id=self._next_id(),
            )
            self._whitelist.append(entry)
            return entry.id or 0

    def check_whitelist(self, text: str, type_: Optional[str]) -> bool:
        needle = text.strip().lower()
        with self._lock:
            for entry in self._whitelist:
                if not entry.enabled or entry.text.strip().lower() != needle:
                    continue
                if entry.type is None or type_ is None or entry.type == type_:
                    return True
        return False

    def get_entity_exceptions(self, text: str) -> Optional[Dict[str, Any]]:
        needle = text.strip().lower()
        with self._lock:
            for entry in self._whitelist:
                if entry.enabled and entry.text.strip().lower() == needle:
                    return {
                        "text": entry.text,
                        "type": entry.type,
                        "reason": entry.reason,
                        "created_by": entry.created_by,
                    }
        return None

    # -- custom patterns + feedback ---------------------------------------
    def add_custom_pattern(
        self,
        entity_type: str,
        pattern: str,
        action: Optional[str],
        department: Optional[str],
        name: Optional[str],
        enabled: bool,
        created_by: Optional[str] = None,
        source: Optional[str] = None,
        description: Optional[str] = None,
        description_source: Optional[str] = None,
    ) -> int:
        with self._lock:
            item = models.CustomPattern(
                entity_type=entity_type,
                pattern=pattern,
                action=action,
                department=department,
                name=name,
                enabled=enabled,
                created_by=created_by,
                source=source,
                description=description,
                description_source=description_source,
                created_at=datetime.now(timezone.utc),
                id=self._next_id(),
            )
            self._custom.append(item)
            return item.id or 0

    def get_custom_patterns(
        self, department: Optional[str], include_feedback: bool
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        with self._lock:
            for item in self._custom:
                if not item.enabled:
                    continue
                if item.department is None or item.department == department:
                    out.append(
                        {
                            "source": "custom",
                            "name": item.name,
                            "entity_type": item.entity_type,
                            "pattern": item.pattern,
                            "action": item.action,
                            "department": item.department,
                        }
                    )
            if include_feedback:
                for rule in self._feedback.values():
                    if not rule.enabled:
                        continue
                    out.append(
                        {
                            "source": "feedback",
                            "name": None,
                            "entity_type": rule.entity_type,
                            "pattern": rule.pattern,
                            "action": rule.action,
                            "department": None,
                        }
                    )
        return out

    def add_feedback_rule(
        self,
        entity_type: str,
        pattern: str,
        action: str,
        source_layer: Optional[int],
    ) -> int:
        key = (entity_type, pattern)
        with self._lock:
            existing = self._feedback.get(key)
            if existing is not None:
                existing.hit_count += 1
                existing.enabled = True
                return existing.id or 0
            rule = models.FeedbackRule(
                entity_type=entity_type,
                pattern=pattern,
                action=action,
                source_layer=source_layer,
                id=self._next_id(),
            )
            self._feedback[key] = rule
            return rule.id or 0

    # -- Layer 2/3 review queue + Layer 1 rule management -------------------
    @staticmethod
    def _review_dict(item: "models.ReviewItem") -> Dict[str, Any]:
        return {
            "id": item.id, "created_at": item.created_at, "layer": item.layer,
            "session_id": item.session_id, "user_sub": item.user_sub,
            "source": item.source, "entity_type": item.entity_type,
            "matched_text": item.matched_text, "context_excerpt": item.context_excerpt,
            "status": item.status, "decided_by": item.decided_by,
            "decided_at": item.decided_at, "rule_ref": item.rule_ref,
        }

    def add_review_item(self, item: "models.ReviewItem") -> int:
        with self._lock:
            item.id = self._next_id()
            item.created_at = item.created_at or datetime.now(timezone.utc)
            self._reviews.append(item)
            return item.id

    def list_review_items(self, status: Optional[str], limit: int) -> List[Dict[str, Any]]:
        with self._lock:
            rows = [r for r in self._reviews if status is None or r.status == status]
            rows.sort(key=lambda r: r.id or 0, reverse=True)
            return [self._review_dict(r) for r in rows[:limit]]

    def get_review_item(self, item_id: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            for item in self._reviews:
                if item.id == item_id:
                    return self._review_dict(item)
        return None

    def decide_review_item(self, item_id: int, status: str, decided_by: Optional[str],
                           rule_ref: Optional[str]) -> bool:
        with self._lock:
            for item in self._reviews:
                if item.id == item_id and item.status == "pending":
                    item.status = status
                    item.decided_by = decided_by
                    item.decided_at = datetime.now(timezone.utc)
                    item.rule_ref = rule_ref
                    return True
        return False

    def purge_review_items(self, older_than_days: int) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
        with self._lock:
            keep = [r for r in self._reviews if r.created_at is None or r.created_at >= cutoff]
            removed = len(self._reviews) - len(keep)
            self._reviews = keep
            return removed

    def list_custom_patterns_admin(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [{"id": c.id, "name": c.name, "entity_type": c.entity_type,
                     "pattern": c.pattern, "action": c.action, "department": c.department,
                     "enabled": c.enabled, "created_at": c.created_at,
                     "created_by": c.created_by, "source": c.source,
                     "description": c.description,
                     "description_source": c.description_source}
                    for c in self._custom]

    def set_custom_pattern_enabled(self, pattern_id: int, enabled: bool) -> bool:
        with self._lock:
            for item in self._custom:
                if item.id == pattern_id:
                    item.enabled = bool(enabled)
                    return True
        return False

    def set_custom_pattern_description(self, pattern_id: int, description: Optional[str],
                                       description_source: Optional[str]) -> bool:
        with self._lock:
            for item in self._custom:
                if item.id == pattern_id:
                    item.description, item.description_source = description, description_source
                    return True
        return False

    def delete_custom_pattern(self, pattern_id: int) -> bool:
        with self._lock:
            before = len(self._custom)
            self._custom = [c for c in self._custom if c.id != pattern_id]
            return len(self._custom) != before

    def list_allowlist(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [{"id": w.id, "text": w.text, "type": w.type, "reason": w.reason,
                     "created_by": w.created_by, "created_at": w.created_at,
                     "enabled": w.enabled}
                    for w in self._whitelist]

    def set_allowlist_enabled(self, entry_id: int, enabled: bool) -> bool:
        with self._lock:
            for entry in self._whitelist:
                if entry.id == entry_id:
                    entry.enabled = bool(enabled)
                    return True
        return False

    def delete_allowlist_entry(self, entry_id: int) -> bool:
        with self._lock:
            before = len(self._whitelist)
            self._whitelist = [w for w in self._whitelist if w.id != entry_id]
            return len(self._whitelist) != before

    def load_layer1_rules(self) -> Dict[str, List[Dict[str, Any]]]:
        with self._lock:
            enabled = [{"entity_type": c.entity_type, "pattern": c.pattern,
                        "description": c.description,
                        "description_source": c.description_source}
                       for c in self._custom if c.enabled]
            return {
                "patterns": [{"id": c.id, "entity_type": c.entity_type, "pattern": c.pattern}
                             for c in self._custom if c.enabled],
                "allowlist": [{"id": w.id, "text": w.text, "type": w.type}
                              for w in self._whitelist if w.enabled],
                "aliases": [{"label": a["label"], "entity_type": a["entity_type"]}
                            for a in self._aliases.values()],
                "descriptions": _accepted_descriptions(enabled, list(self._aliases.values())),
                "word_lists": [{"list_name": r["list_name"], "word": r["word"],
                                "enabled": r["enabled"]}
                               for _k, r in sorted(self._word_lists.items())],
            }

    # -- unmapped labels + admin type aliases ---------------------------
    def record_unmapped_labels(self, counts: Dict[tuple, int]) -> None:
        now = datetime.now(timezone.utc)
        with self._lock:
            for (label, source), count in counts.items():
                row = self._unmapped.get((label, source))
                if row is None:
                    self._unmapped[(label, source)] = {
                        "label": label, "source": source, "first_seen": now,
                        "last_seen": now, "seen_count": int(count)}
                else:
                    row["last_seen"] = now
                    row["seen_count"] += int(count)

    def list_unmapped_labels(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = [dict(r) for r in self._unmapped.values()]
        rows.sort(key=lambda r: r["last_seen"], reverse=True)
        return rows

    def list_type_aliases(self) -> List[Dict[str, Any]]:
        with self._lock:
            return sorted((dict(a) for a in self._aliases.values()), key=lambda a: a["label"])

    def upsert_type_alias(self, label: str, entity_type: str,
                          created_by: Optional[str], description: Optional[str] = None,
                          description_source: Optional[str] = None) -> None:
        with self._lock:
            self._aliases[label] = {"label": label, "entity_type": entity_type,
                                    "created_by": created_by,
                                    "created_at": datetime.now(timezone.utc),
                                    "description": description,
                                    "description_source": description_source}

    def set_type_alias_description(self, label: str, description: Optional[str],
                                   description_source: Optional[str]) -> bool:
        with self._lock:
            row = self._aliases.get(label)
            if row is None:
                return False
            row["description"], row["description_source"] = description, description_source
            return True

    def delete_type_alias(self, label: str) -> bool:
        with self._lock:
            return self._aliases.pop(label, None) is not None

    # -- editable word lists (admin changes only; defaults are in the code) ----
    def list_word_list_entries(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(r) for _k, r in sorted(self._word_lists.items())]

    def upsert_word_list_entry(self, list_name: str, word: str, enabled: bool,
                               created_by: Optional[str]) -> None:
        with self._lock:
            self._word_lists[(list_name, word)] = {
                "list_name": list_name, "word": word, "enabled": bool(enabled),
                "created_by": created_by, "created_at": datetime.now(timezone.utc)}

    def delete_word_list_entry(self, list_name: str, word: str) -> bool:
        with self._lock:
            return self._word_lists.pop((list_name, word), None) is not None

    def reset_word_list(self, list_name: str) -> int:
        with self._lock:
            keys = [k for k in self._word_lists if k[0] == list_name]
            for k in keys:
                del self._word_lists[k]
            return len(keys)

    # -- admin email-alert setting (single row) ----------------------------
    def get_alert_settings(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._alert_settings is None:
                return None
            return {"email_enabled": self._alert_settings["email_enabled"],
                    "recipients": list(self._alert_settings["recipients"])}

    def save_alert_settings(self, email_enabled: bool, recipients: List[str],
                            updated_by: Optional[str]) -> None:
        with self._lock:
            self._alert_settings = {"email_enabled": bool(email_enabled),
                                    "recipients": list(recipients),
                                    "updated_by": updated_by}

    # -- admin vision setting (single row) -----------------------------------
    def get_vision_settings(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._vision_settings is None:
                return None
            return {"safety_check": self._vision_settings["safety_check"]}

    def save_vision_settings(self, safety_check: bool, updated_by: Optional[str]) -> None:
        with self._lock:
            self._vision_settings = {"safety_check": bool(safety_check),
                                     "updated_by": updated_by}

    # -- result cache (blog Step 8) ------------------------------------------
    def get_cache_settings(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return dict(self._cache_settings) if self._cache_settings else None

    def save_cache_enabled(self, enabled: bool, updated_by: Optional[str]) -> None:
        with self._lock:
            current = self._cache_settings or {"enabled": True, "version": 0}
            self._cache_settings = {"enabled": bool(enabled),
                                    "version": int(current["version"]),
                                    "updated_by": updated_by}

    def bump_cache_version(self, updated_by: Optional[str]) -> int:
        with self._lock:
            current = self._cache_settings or {"enabled": True, "version": 0}
            version = int(current["version"]) + 1
            self._cache_settings = {"enabled": bool(current["enabled"]), "version": version,
                                    "updated_by": updated_by}
            return version

    def cache_get(self, kind: str, key: str) -> Any:
        with self._lock:
            hit = self._cache[kind].get(key)
            if hit is None or hit[1] <= self._clock():
                return None
            return json.loads(hit[0]) if kind == "detection" else hit[0]

    def cache_put(self, kind: str, key: str, value: Any, ttl_seconds: int) -> None:
        stored = json.dumps(value) if kind == "detection" else str(value)
        with self._lock:
            self._cache[kind][key] = (stored, self._clock() + int(ttl_seconds))

    def cache_clear(self) -> int:
        with self._lock:
            count = sum(len(rows) for rows in self._cache.values())
            for rows in self._cache.values():
                rows.clear()
            return count

    def cache_purge_expired(self) -> int:
        now = self._clock()
        with self._lock:
            removed = 0
            for rows in self._cache.values():
                for key in [k for k, (_v, exp) in rows.items() if exp <= now]:
                    del rows[key]
                    removed += 1
            return removed

    def cache_stats(self) -> Dict[str, int]:
        now = self._clock()
        with self._lock:
            return {kind: sum(1 for (_v, exp) in rows.values() if exp > now)
                    for kind, rows in self._cache.items()}

    # -- audit -------------------------------------------------------------
    def log_detection(
        self,
        request_id: str,
        entities: List[Dict[str, Any]],
        action: Optional[str],
        layer: Optional[int],
        score: Optional[float],
        reason: Optional[str],
    ) -> Optional[int]:
        with self._lock:
            entry = models.AuditLogEntry(
                request_id=request_id,
                entities=entities,
                action=action,
                layer=layer,
                score=score,
                reason=reason,
                timestamp=datetime.now(timezone.utc),
                id=self._next_id(),
            )
            self._audit.append(entry)
            return entry.id

    def get_audit_log(
        self,
        *,
        limit: int,
        offset: int,
        layers: Optional[Sequence[int]],
        action: Optional[str],
        entity_type: Optional[str],
    ) -> Dict[str, Any]:
        layer_set = set(layers) if layers else None
        with self._lock:
            rows = list(self._audit)

        matched: List[models.AuditLogEntry] = []
        for entry in rows:
            if layer_set is not None and entry.layer not in layer_set:
                continue
            if action and entry.action != action:
                continue
            if entity_type and not any(
                (ent or {}).get("type") == entity_type for ent in (entry.entities or [])
            ):
                continue
            matched.append(entry)

        # Newest first. ids are monotonic, so ordering by id desc == insertion order.
        matched.sort(key=lambda e: e.id or 0, reverse=True)
        total = len(matched)
        page = matched[offset : offset + limit] if limit else matched[offset:]
        out_rows = [
            {
                "id": entry.id,
                "request_id": entry.request_id,
                "ts": entry.timestamp,
                "entities": entry.entities,
                "action": entry.action,
                "layer": entry.layer,
                "score": entry.score,
                "reason": entry.reason,
            }
            for entry in page
        ]
        return {"rows": out_rows, "total": total}

    def close(self) -> None:
        return None


# ==========================================================================
# PostgreSQL backend
# ==========================================================================
class _PostgresRulesBackend:
    """PostgreSQL-backed policy store. The driver is loaded on first use."""

    persistent = True

    def __init__(self, url: str, rules_dim: int = models.DEFAULT_SEMANTIC_RULES_DIM) -> None:
        self.url = url
        self.rules_dim = int(rules_dim)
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
                    "psycopg (v3) is required for the PostgreSQL Rules DB backend "
                    "(pip install 'psycopg[binary]'). Unset RULESDB_URL to use the "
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
                logger.info("Rules DB connection pool opened.")
            except ImportError:
                logger.info(
                    "psycopg_pool not installed; using per-call Rules DB connections."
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
        """Two-phase, fail-soft schema init.

        Stage 1 (basic policy tables) ALWAYS runs and is independent of stage 2.
        Stage 2 (the pgvector-dependent ``semantic_rules`` table) is best-effort:
        if the ``vector`` extension is unavailable it is skipped with a warning and
        the basic tables are unaffected. Neither phase raises out of this method.
        """
        self.ensure_basic_schema()
        self.ensure_vector_schema()

    def ensure_basic_schema(self) -> None:
        """Stage 1: create the basic policy tables (NO pgvector).

        Each statement is idempotent (``IF NOT EXISTS``) and committed on its own,
        rolling back only the failing statement, so a single failure can never
        abort the remaining basic tables. Never raises.
        """
        statements = models.basic_ddl_statements()
        failures = 0
        try:
            with self._connection() as conn:
                for statement in statements:
                    try:
                        with conn.cursor() as cur:
                            cur.execute(statement)
                        conn.commit()
                    except DB_ERRORS as exc:  # isolate per statement
                        conn.rollback()
                        failures += 1
                        logger.warning(
                            "Rules DB basic-schema statement failed (continuing): %s",
                            type(exc).__name__,
                        )
        except DB_ERRORS as exc:  # connection-level failure; do not crash
            logger.error(
                "Rules DB basic-schema init could not open a connection; "
                "policy persistence may be degraded (%s).", type(exc).__name__
            )
            return
        try:
            changed = self.migrate_media_actions()
        except DB_ERRORS as exc:  # fail soft; reads derive the image action per medium
            logger.warning(
                "Rules DB per-medium policy migration failed (continuing; the image "
                "action is derived from the text action on read): %s", type(exc).__name__,
            )
        else:
            if changed:
                logger.info("Rules DB per-medium policy migration updated %d row(s).",
                            changed)
        try:
            _log_name_migration(self.migrate_name_entry())
        except DB_ERRORS as exc:  # fail soft; the part rows are simply no longer read
            logger.warning(
                "Rules DB name-entry migration failed (continuing; name parts already "
                "resolve to the NAME row): %s", type(exc).__name__,
            )
        try:
            _log_defaults_migration(self.migrate_default_policies())
        except DB_ERRORS as exc:  # fail soft; the rows keep their stored actions
            logger.warning(
                "Rules DB default-policy migration failed (continuing; rows keep their "
                "stored actions): %s", type(exc).__name__,
            )
        try:
            _log_added_types(self.migrate_added_types())
        except DB_ERRORS as exc:  # fail soft; a type with no row reads the code defaults
            logger.warning(
                "Rules DB added-types migration failed (continuing; a type with no row "
                "reads the shipped defaults): %s", type(exc).__name__,
            )
        if failures:
            logger.warning(
                "Rules DB basic schema created with %d failed statement(s); "
                "the remaining tables (%s) were created.",
                failures,
                ", ".join(models.TABLES),
            )
        else:
            logger.info("Rules DB basic schema ready (%s).", ", ".join(models.TABLES))

    def ensure_vector_schema(self) -> None:
        """Stage 2: create the pgvector ``semantic_rules`` table, best-effort.

        Runs ``CREATE EXTENSION vector`` then the vector table in their own
        transaction. If pgvector is not installed (or the role lacks privilege to
        create the extension), this logs a warning and returns WITHOUT raising, so
        Stage 1's basic tables remain intact. Never raises.
        """
        try:
            with self._connection() as conn:
                for statement in models.vector_ddl_statements(self.rules_dim):
                    with conn.cursor() as cur:
                        cur.execute(statement)
                conn.commit()
        except DB_ERRORS as exc:  # pgvector optional; fail soft
            logger.warning(
                "Rules DB vector schema (semantic_rules) skipped: pgvector "
                "unavailable or table creation failed (basic tables are "
                "unaffected): %s",
                type(exc).__name__,
            )
            return
        logger.info(
            "Rules DB vector schema ready (semantic_rules; dim=%d).", self.rules_dim
        )

    def migrate_media_actions(self) -> int:
        """Apply :func:`models.migrate_rule_media` to every stored rule.

        One transaction. Rows are read, mapped in Python by the same function the
        in-memory backend uses, and only changed rows are written back, so a second
        run issues no UPDATE. Custom patterns and feedback rules carry a text action
        only; a legacy BLUR there becomes MASK. Returns the number of rows changed.
        """
        changed = 0
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id, entity_type, action, image_action FROM rules;")
                rows = list(cur.fetchall() or ())
                for rule_id, entity_type, action, image_action in rows:
                    new_action, new_image = models.migrate_rule_media(
                        entity_type, action, image_action
                    )
                    if (new_action, new_image) == (action, image_action):
                        continue
                    cur.execute(
                        "UPDATE rules SET action = %s, image_action = %s WHERE id = %s;",
                        (new_action, new_image, rule_id),
                    )
                    changed += 1
                cur.execute(
                    "UPDATE custom_patterns SET action = %s WHERE upper(action) = %s;",
                    (models.Action.MASK, models.Action.BLUR),
                )
                changed += max(int(getattr(cur, "rowcount", 0) or 0), 0)
                cur.execute(
                    "UPDATE feedback_rules SET action = %s WHERE upper(action) = %s;",
                    (models.Action.MASK, models.Action.BLUR),
                )
                changed += max(int(getattr(cur, "rowcount", 0) or 0), 0)
            conn.commit()
        return changed

    def migrate_name_entry(self) -> Dict[str, int]:
        """Fold the retired FIRST/MIDDLE/LAST_NAME rows into NAME.

        One transaction, literal SQL with bound values:

        1. read the global (department NULL) NAME and part rows;
        2. if there are part rows and no NAME row, insert NAME seeded from the
           strictest part (:func:`models.name_row_from_parts`);
        3. delete the global part rows;
        4. re-type custom patterns, allowlist entries and review items to NAME, and
           feedback rules too (a part rule whose pattern NAME, or an older part rule,
           already has is deleted first: ``(entity_type, pattern)`` is unique);
        5. bump the cache version once if any step changed a row.

        A second run finds no part rows and changes nothing.
        """
        retired = list(models.RETIRED_NAME_TYPES)
        name = models.NAME_TYPE
        result = {"deleted": 0, "created": 0, "retyped": 0}
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT entity_type, action, image_action, enabled, threshold, "
                    "verify_with_gemma FROM rules "
                    "WHERE department IS NULL AND (entity_type = %s OR entity_type = ANY(%s));",
                    (name, retired),
                )
                rows = [dict(zip(("entity_type", "action", "image_action", "enabled",
                                  "threshold", "verify_with_gemma"), r))
                        for r in (cur.fetchall() or ())]
                parts = [r for r in rows if r["entity_type"] != name]
                if parts and len(parts) == len(rows):
                    seed = models.name_row_from_parts(parts)
                    cur.execute(
                        "INSERT INTO rules (entity_type, threshold, action, department, "
                        "enabled, verify_with_gemma, image_action) "
                        "VALUES (%s, %s, %s, NULL, %s, %s, %s) "
                        "ON CONFLICT (entity_type, COALESCE(department, '')) DO NOTHING;",
                        (name, seed["threshold"], seed["action"], seed["enabled"],
                         seed["verify_with_gemma"], seed["image_action"]),
                    )
                    result["created"] = _rowcount(cur)
                if parts:
                    cur.execute(
                        "DELETE FROM rules WHERE department IS NULL AND entity_type = ANY(%s);",
                        (retired,),
                    )
                    result["deleted"] = _rowcount(cur)
                cur.execute(
                    "UPDATE custom_patterns SET entity_type = %s WHERE entity_type = ANY(%s);",
                    (name, retired),
                )
                result["retyped"] += _rowcount(cur)
                cur.execute(
                    "UPDATE whitelist SET type = %s WHERE type = ANY(%s);",
                    (name, retired),
                )
                result["retyped"] += _rowcount(cur)
                cur.execute(
                    "UPDATE layer_review_items SET entity_type = %s "
                    "WHERE entity_type = ANY(%s);",
                    (name, retired),
                )
                result["retyped"] += _rowcount(cur)
                cur.execute(
                    "DELETE FROM feedback_rules f WHERE f.entity_type = ANY(%s) AND EXISTS ("
                    "SELECT 1 FROM feedback_rules o WHERE o.pattern = f.pattern AND "
                    "(o.entity_type = %s OR (o.entity_type = ANY(%s) AND o.id < f.id)));",
                    (retired, name, retired),
                )
                result["retyped"] += _rowcount(cur)
                cur.execute(
                    "UPDATE feedback_rules SET entity_type = %s WHERE entity_type = ANY(%s);",
                    (name, retired),
                )
                result["retyped"] += _rowcount(cur)
                if any(result.values()):
                    cur.execute(
                        "INSERT INTO cache_settings (id, version, updated_by, updated_at) "
                        "VALUES (1, 1, %s, now()) ON CONFLICT (id) DO UPDATE SET "
                        "version = cache_settings.version + 1, "
                        "updated_by = EXCLUDED.updated_by, updated_at = now();",
                        (_NAME_MIGRATION_ACTOR,),
                    )
            conn.commit()
        return result

    def migrate_default_policies(self) -> int:
        """Move global rows that still follow an old shipped default to the new one.

        One transaction, literal SQL with bound values: read the global rows whose
        source is ``'default'``, map each with :func:`models.migrate_default_row`,
        write back only the rows that change (the UPDATE re-checks the source, so a
        concurrent admin save is never overwritten), and bump the cache version once
        if a row changed. Rows an admin set (source ``'admin'`` or NULL) are never
        read for writing. A second run changes nothing. Returns the rows changed.
        """
        changed = 0
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, entity_type, action, image_action, source FROM rules "
                    "WHERE department IS NULL AND source = %s;",
                    (models.RULE_SOURCE_DEFAULT,),
                )
                rows = list(cur.fetchall() or ())
                for rule_id, entity_type, action, image_action, source in rows:
                    new = models.migrate_default_row(entity_type, action, image_action,
                                                     source)
                    if new is None:
                        continue
                    cur.execute(
                        "UPDATE rules SET action = %s, image_action = %s "
                        "WHERE id = %s AND source = %s AND action = %s "
                        "AND image_action = %s;",
                        (new[0], new[1], rule_id, models.RULE_SOURCE_DEFAULT, action,
                         image_action),
                    )
                    changed += _rowcount(cur)
                if changed:
                    cur.execute(
                        "INSERT INTO cache_settings (id, version, updated_by, updated_at) "
                        "VALUES (1, 1, %s, now()) ON CONFLICT (id) DO UPDATE SET "
                        "version = cache_settings.version + 1, "
                        "updated_by = EXCLUDED.updated_by, updated_at = now();",
                        (_DEFAULTS_MIGRATION_ACTOR,),
                    )
            conn.commit()
        return changed

    def migrate_added_types(self) -> int:
        """A global ``source = 'default'`` row for each :data:`models.ADDED_DEFAULT_ROWS`
        type that has none, in a database that holds global rows (one transaction; an
        empty database reads the shipped defaults). The INSERT does nothing when a global row
        of the type exists, so an admin row is never overwritten and a second run
        creates nothing. Returns the rows created."""
        created = 0
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM rules WHERE department IS NULL LIMIT 1;")
                if cur.fetchone() is None:
                    return 0  # an empty database reads the shipped defaults
                for entity_type, action, image_action in models.ADDED_DEFAULT_ROWS:
                    cur.execute(
                        "INSERT INTO rules (entity_type, threshold, action, department, "
                        "enabled, verify_with_gemma, image_action, source) "
                        "SELECT %s, NULL, %s, NULL, TRUE, FALSE, %s, %s "
                        "WHERE NOT EXISTS (SELECT 1 FROM rules WHERE entity_type = %s "
                        "AND department IS NULL);",
                        (entity_type, action, image_action, models.RULE_SOURCE_DEFAULT,
                         entity_type),
                    )
                    created += _rowcount(cur)
            conn.commit()
        return created

    def verify_connection(self) -> None:
        """Round-trip a ``SELECT 1`` to prove the DB is actually reachable.

        Raises on any failure so the caller can distinguish "URL configured" from
        "connection actually works" (Vault-issued credential, TLS, scram).
        """
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
                cur.fetchone()

    # -- rules -------------------------------------------------------------
    def add_rule(
        self,
        entity_type: str,
        threshold: Optional[float],
        action: str,
        department: Optional[str],
        enabled: bool,
        verify_with_gemma: bool = False,
        image_action: Optional[str] = None,
        source: Optional[str] = None,
    ) -> int:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO rules "
                    "(entity_type, threshold, action, department, enabled, verify_with_gemma, "
                    "image_action, source) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (entity_type, COALESCE(department, '')) DO UPDATE SET "
                    "  threshold = EXCLUDED.threshold, action = EXCLUDED.action, "
                    "  enabled = EXCLUDED.enabled, "
                    "  verify_with_gemma = EXCLUDED.verify_with_gemma, "
                    "  image_action = EXCLUDED.image_action, "
                    "  source = EXCLUDED.source "
                    "RETURNING id;",
                    (entity_type, threshold, action, department, enabled, verify_with_gemma,
                     image_action, source),
                )
                return int(cur.fetchone()[0])

    def get_threshold(
        self, entity_type: str, department: Optional[str]
    ) -> Optional[float]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT threshold FROM rules "
                    "WHERE entity_type = %s AND enabled AND threshold IS NOT NULL "
                    "  AND (department = %s OR department IS NULL) "
                    # Department-specific rows (department IS NULL -> FALSE) sort first.
                    "ORDER BY (department IS NULL) "
                    "LIMIT 1;",
                    (entity_type, department),
                )
                row = cur.fetchone()
        return float(row[0]) if row and row[0] is not None else None

    def get_action(
        self, entity_type: str, department: Optional[str]
    ) -> Optional[tuple]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT action, enabled FROM rules "
                    "WHERE entity_type = %s AND (department = %s OR department IS NULL) "
                    # Department-specific rows (department IS NULL -> FALSE) sort first.
                    "ORDER BY (department IS NULL) "
                    "LIMIT 1;",
                    (entity_type, department),
                )
                row = cur.fetchone()
        if not row:
            return None
        return (row[0], bool(row[1]))

    def get_image_action(
        self, entity_type: str, department: Optional[str]
    ) -> Optional[tuple]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT image_action, action, enabled FROM rules "
                    "WHERE entity_type = %s AND (department = %s OR department IS NULL) "
                    # Department-specific rows (department IS NULL -> FALSE) sort first.
                    "ORDER BY (department IS NULL) "
                    "LIMIT 1;",
                    (entity_type, department),
                )
                row = cur.fetchone()
        if not row:
            return None
        return (row[0], row[1], bool(row[2]))

    def get_verify_with_gemma(
        self, entity_type: str, department: Optional[str]
    ) -> Optional[bool]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT verify_with_gemma FROM rules "
                    "WHERE entity_type = %s AND (department = %s OR department IS NULL) "
                    # Department-specific rows (department IS NULL -> FALSE) sort first.
                    "ORDER BY (department IS NULL) "
                    "LIMIT 1;",
                    (entity_type, department),
                )
                row = cur.fetchone()
        if not row:
            return None
        return bool(row[0])

    def list_rules(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, entity_type, threshold, action, department, enabled, "
                    "verify_with_gemma, image_action, source "
                    "FROM rules ORDER BY entity_type, COALESCE(department, '');"
                )
                return [
                    {
                        "id": r[0],
                        "entity_type": r[1],
                        "threshold": float(r[2]) if r[2] is not None else None,
                        "action": r[3],
                        "department": r[4],
                        "enabled": bool(r[5]),
                        "verify_with_gemma": bool(r[6]),
                        "image_action": r[7] if len(r) > 7 else None,
                        "source": r[8] if len(r) > 8 else None,
                    }
                    for r in cur.fetchall()
                ]

    # -- whitelist ---------------------------------------------------------
    def add_whitelist_entry(
        self,
        text: str,
        type_: Optional[str],
        reason: Optional[str],
        created_by: Optional[str],
    ) -> int:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO whitelist (text, type, reason, created_by) "
                    "VALUES (%s, %s, %s, %s) RETURNING id;",
                    (text, type_, reason, created_by),
                )
                return int(cur.fetchone()[0])

    def check_whitelist(self, text: str, type_: Optional[str]) -> bool:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT 1 FROM whitelist "
                    "WHERE enabled AND lower(text) = lower(%s) "
                    "  AND (type IS NULL OR %s IS NULL OR type = %s) "
                    "LIMIT 1;",
                    (text, type_, type_),
                )
                return cur.fetchone() is not None

    def get_entity_exceptions(self, text: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT text, type, reason, created_by FROM whitelist "
                    "WHERE enabled AND lower(text) = lower(%s) ORDER BY id LIMIT 1;",
                    (text,),
                )
                row = cur.fetchone()
        if not row:
            return None
        return {"text": row[0], "type": row[1], "reason": row[2], "created_by": row[3]}

    # -- custom patterns + feedback ---------------------------------------
    def add_custom_pattern(
        self,
        entity_type: str,
        pattern: str,
        action: Optional[str],
        department: Optional[str],
        name: Optional[str],
        enabled: bool,
        created_by: Optional[str] = None,
        source: Optional[str] = None,
        description: Optional[str] = None,
        description_source: Optional[str] = None,
    ) -> int:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO custom_patterns "
                    "(name, entity_type, pattern, action, department, enabled, created_by, "
                    "source, description, description_source) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id;",
                    (name, entity_type, pattern, action, department, enabled, created_by,
                     source, description, description_source),
                )
                return int(cur.fetchone()[0])

    def get_custom_patterns(
        self, department: Optional[str], include_feedback: bool
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT name, entity_type, pattern, action, department "
                    "FROM custom_patterns "
                    "WHERE enabled AND (department = %s OR department IS NULL) "
                    "ORDER BY id;",
                    (department,),
                )
                for name, entity_type, pattern, action, dept in cur.fetchall():
                    out.append(
                        {
                            "source": "custom",
                            "name": name,
                            "entity_type": entity_type,
                            "pattern": pattern,
                            "action": action,
                            "department": dept,
                        }
                    )
                if include_feedback:
                    cur.execute(
                        "SELECT entity_type, pattern, action FROM feedback_rules "
                        "WHERE enabled ORDER BY id;"
                    )
                    for entity_type, pattern, action in cur.fetchall():
                        out.append(
                            {
                                "source": "feedback",
                                "name": None,
                                "entity_type": entity_type,
                                "pattern": pattern,
                                "action": action,
                                "department": None,
                            }
                        )
        return out

    def add_feedback_rule(
        self,
        entity_type: str,
        pattern: str,
        action: str,
        source_layer: Optional[int],
    ) -> int:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO feedback_rules (entity_type, pattern, action, source_layer) "
                    "VALUES (%s, %s, %s, %s) "
                    "ON CONFLICT (entity_type, pattern) DO UPDATE SET "
                    "  hit_count = feedback_rules.hit_count + 1, "
                    "  enabled = TRUE, updated_at = now() "
                    "RETURNING id;",
                    (entity_type, pattern, action, source_layer),
                )
                return int(cur.fetchone()[0])

    # -- Layer 2/3 review queue + Layer 1 rule management -------------------
    # Literal table names and parameterized values only (see test_sql_literal_queries).
    _REVIEW_COLUMNS = (
        "id, created_at, layer, session_id, user_sub, source, entity_type, "
        "matched_text, context_excerpt, status, decided_by, decided_at, rule_ref"
    )

    @staticmethod
    def _review_row(r: Sequence[Any]) -> Dict[str, Any]:
        keys = ("id", "created_at", "layer", "session_id", "user_sub", "source",
                "entity_type", "matched_text", "context_excerpt", "status",
                "decided_by", "decided_at", "rule_ref")
        return dict(zip(keys, r))

    def add_review_item(self, item: "models.ReviewItem") -> int:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO layer_review_items "
                    "(layer, session_id, user_sub, source, entity_type, matched_text, "
                    " context_excerpt) VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id;",
                    (item.layer, item.session_id, item.user_sub, item.source,
                     item.entity_type, item.matched_text, item.context_excerpt),
                )
                return int(cur.fetchone()[0])

    def list_review_items(self, status: Optional[str], limit: int) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, created_at, layer, session_id, user_sub, source, "
                    "entity_type, matched_text, context_excerpt, status, decided_by, "
                    "decided_at, rule_ref FROM layer_review_items "
                    "WHERE (%s::text IS NULL OR status = %s::text) "
                    "ORDER BY created_at DESC, id DESC LIMIT %s;",
                    (status, status, int(limit)),
                )
                return [self._review_row(r) for r in cur.fetchall()]

    def get_review_item(self, item_id: int) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, created_at, layer, session_id, user_sub, source, "
                    "entity_type, matched_text, context_excerpt, status, decided_by, "
                    "decided_at, rule_ref FROM layer_review_items WHERE id = %s;",
                    (int(item_id),),
                )
                row = cur.fetchone()
        return self._review_row(row) if row else None

    def decide_review_item(self, item_id: int, status: str, decided_by: Optional[str],
                           rule_ref: Optional[str]) -> bool:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE layer_review_items SET status = %s, decided_by = %s, "
                    "decided_at = now(), rule_ref = %s "
                    "WHERE id = %s AND status = 'pending' RETURNING id;",
                    (status, decided_by, rule_ref, int(item_id)),
                )
                return cur.fetchone() is not None

    def purge_review_items(self, older_than_days: int) -> int:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM layer_review_items "
                    "WHERE created_at < now() - make_interval(days => %s);",
                    (int(older_than_days),),
                )
                return int(cur.rowcount or 0)

    def list_custom_patterns_admin(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, name, entity_type, pattern, action, department, enabled, "
                    "created_at, created_by, source, description, description_source "
                    "FROM custom_patterns ORDER BY id;"
                )
                keys = ("id", "name", "entity_type", "pattern", "action", "department",
                        "enabled", "created_at", "created_by", "source", "description",
                        "description_source")
                return [dict(zip(keys, r)) for r in cur.fetchall()]

    def set_custom_pattern_description(self, pattern_id: int, description: Optional[str],
                                       description_source: Optional[str]) -> bool:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE custom_patterns SET description = %s, description_source = %s "
                    "WHERE id = %s RETURNING id;",
                    (description, description_source, int(pattern_id)))
                found = cur.fetchone() is not None
            conn.commit()
        return found

    def set_custom_pattern_enabled(self, pattern_id: int, enabled: bool) -> bool:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("UPDATE custom_patterns SET enabled = %s WHERE id = %s RETURNING id;",
                            (bool(enabled), int(pattern_id)))
                return cur.fetchone() is not None

    def delete_custom_pattern(self, pattern_id: int) -> bool:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM custom_patterns WHERE id = %s RETURNING id;",
                            (int(pattern_id),))
                return cur.fetchone() is not None

    def list_allowlist(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, text, type, reason, created_by, created_at, enabled "
                    "FROM whitelist ORDER BY id;"
                )
                keys = ("id", "text", "type", "reason", "created_by", "created_at", "enabled")
                return [dict(zip(keys, r)) for r in cur.fetchall()]

    def set_allowlist_enabled(self, entry_id: int, enabled: bool) -> bool:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("UPDATE whitelist SET enabled = %s WHERE id = %s RETURNING id;",
                            (bool(enabled), int(entry_id)))
                return cur.fetchone() is not None

    def delete_allowlist_entry(self, entry_id: int) -> bool:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM whitelist WHERE id = %s RETURNING id;",
                            (int(entry_id),))
                return cur.fetchone() is not None

    def load_layer1_rules(self) -> Dict[str, List[Dict[str, Any]]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, entity_type, pattern, description, description_source "
                    "FROM custom_patterns WHERE enabled ORDER BY id;"
                )
                rows = cur.fetchall()
                patterns = [{"id": r[0], "entity_type": r[1], "pattern": r[2]} for r in rows]
                described = [{"entity_type": r[1], "pattern": r[2], "description": r[3],
                              "description_source": r[4]} for r in rows]
                cur.execute("SELECT id, text, type FROM whitelist WHERE enabled ORDER BY id;")
                allow = [{"id": r[0], "text": r[1], "type": r[2]} for r in cur.fetchall()]
                cur.execute("SELECT label, entity_type, description, description_source "
                            "FROM type_aliases ORDER BY label;")
                alias_rows = [{"label": r[0], "entity_type": r[1], "description": r[2],
                               "description_source": r[3]} for r in cur.fetchall()]
                cur.execute("SELECT list_name, word, enabled FROM word_list_entries "
                            "ORDER BY list_name, word;")
                word_rows = [{"list_name": r[0], "word": r[1], "enabled": bool(r[2])}
                             for r in cur.fetchall()]
        aliases = [{"label": r["label"], "entity_type": r["entity_type"]} for r in alias_rows]
        return {"patterns": patterns, "allowlist": allow, "aliases": aliases,
                "descriptions": _accepted_descriptions(described, alias_rows),
                "word_lists": word_rows}

    # -- unmapped labels + admin type aliases ---------------------------
    def record_unmapped_labels(self, counts: Dict[tuple, int]) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                for (label, source), count in sorted(counts.items()):
                    cur.execute(
                        "INSERT INTO unmapped_labels (label, source, seen_count) "
                        "VALUES (%s, %s, %s) ON CONFLICT (label, source) DO UPDATE SET "
                        "last_seen = now(), "
                        "seen_count = unmapped_labels.seen_count + EXCLUDED.seen_count;",
                        (label, source, int(count)),
                    )
            conn.commit()

    def list_unmapped_labels(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT label, source, first_seen, last_seen, seen_count "
                    "FROM unmapped_labels ORDER BY last_seen DESC LIMIT 500;"
                )
                keys = ("label", "source", "first_seen", "last_seen", "seen_count")
                return [dict(zip(keys, r)) for r in cur.fetchall()]

    def list_type_aliases(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT label, entity_type, created_by, created_at, description, "
                    "description_source FROM type_aliases ORDER BY label;"
                )
                keys = ("label", "entity_type", "created_by", "created_at", "description",
                        "description_source")
                return [dict(zip(keys, r)) for r in cur.fetchall()]

    def upsert_type_alias(self, label: str, entity_type: str,
                          created_by: Optional[str], description: Optional[str] = None,
                          description_source: Optional[str] = None) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO type_aliases (label, entity_type, created_by, description, "
                    "description_source) VALUES (%s, %s, %s, %s, %s) ON CONFLICT (label) DO "
                    "UPDATE SET entity_type = EXCLUDED.entity_type, "
                    "created_by = EXCLUDED.created_by, created_at = now(), "
                    "description = EXCLUDED.description, "
                    "description_source = EXCLUDED.description_source;",
                    (label, entity_type, created_by, description, description_source),
                )
            conn.commit()

    def set_type_alias_description(self, label: str, description: Optional[str],
                                   description_source: Optional[str]) -> bool:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE type_aliases SET description = %s, description_source = %s "
                    "WHERE label = %s RETURNING label;",
                    (description, description_source, label))
                found = cur.fetchone() is not None
            conn.commit()
        return found

    def delete_type_alias(self, label: str) -> bool:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM type_aliases WHERE label = %s RETURNING label;",
                            (label,))
                found = cur.fetchone() is not None
            conn.commit()
        return found

    # -- editable word lists (admin changes only; defaults are in the code) ----
    def list_word_list_entries(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT list_name, word, enabled, created_by, created_at "
                            "FROM word_list_entries ORDER BY list_name, word;")
                keys = ("list_name", "word", "enabled", "created_by", "created_at")
                return [dict(zip(keys, r)) for r in cur.fetchall()]

    def upsert_word_list_entry(self, list_name: str, word: str, enabled: bool,
                               created_by: Optional[str]) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO word_list_entries (list_name, word, enabled, created_by) "
                    "VALUES (%s, %s, %s, %s) ON CONFLICT (list_name, word) DO UPDATE SET "
                    "enabled = EXCLUDED.enabled, created_by = EXCLUDED.created_by, "
                    "created_at = now();",
                    (list_name, word, bool(enabled), created_by))
            conn.commit()

    def delete_word_list_entry(self, list_name: str, word: str) -> bool:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM word_list_entries WHERE list_name = %s AND "
                            "word = %s RETURNING word;", (list_name, word))
                found = cur.fetchone() is not None
            conn.commit()
        return found

    def reset_word_list(self, list_name: str) -> int:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM word_list_entries WHERE list_name = %s "
                            "RETURNING word;", (list_name,))
                count = len(cur.fetchall())
            conn.commit()
        return count

    # -- admin email-alert setting (single row, id = 1) --------------------
    def get_alert_settings(self) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT email_enabled, recipients FROM alert_settings WHERE id = 1;"
                )
                row = cur.fetchone()
        if not row:
            return None
        recipients = row[1]
        if isinstance(recipients, str):  # driver without a JSONB loader
            recipients = json.loads(recipients)
        return {"email_enabled": bool(row[0]), "recipients": list(recipients or [])}

    def save_alert_settings(self, email_enabled: bool, recipients: List[str],
                            updated_by: Optional[str]) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO alert_settings (id, email_enabled, recipients, updated_by, "
                    "updated_at) VALUES (1, %s, %s::jsonb, %s, now()) "
                    "ON CONFLICT (id) DO UPDATE SET email_enabled = EXCLUDED.email_enabled, "
                    "recipients = EXCLUDED.recipients, updated_by = EXCLUDED.updated_by, "
                    "updated_at = now();",
                    (bool(email_enabled), json.dumps(list(recipients)), updated_by),
                )

    # -- admin vision setting (single row, id = 1) ---------------------------
    def get_vision_settings(self) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT safety_check FROM vision_settings WHERE id = 1;")
                row = cur.fetchone()
        if not row:
            return None
        return {"safety_check": bool(row[0])}

    def save_vision_settings(self, safety_check: bool, updated_by: Optional[str]) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO vision_settings (id, safety_check, updated_by, updated_at) "
                    "VALUES (1, %s, %s, now()) ON CONFLICT (id) DO UPDATE SET "
                    "safety_check = EXCLUDED.safety_check, "
                    "updated_by = EXCLUDED.updated_by, updated_at = now();",
                    (bool(safety_check), updated_by),
                )

    # -- result cache (blog Step 8) ------------------------------------------
    # One fixed statement per table (``kind`` only selects which literal runs).
    def get_cache_settings(self) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT enabled, version FROM cache_settings WHERE id = 1;")
                row = cur.fetchone()
        if not row:
            return None
        return {"enabled": bool(row[0]), "version": int(row[1])}

    def save_cache_enabled(self, enabled: bool, updated_by: Optional[str]) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO cache_settings (id, enabled, updated_by, updated_at) "
                    "VALUES (1, %s, %s, now()) ON CONFLICT (id) DO UPDATE SET "
                    "enabled = EXCLUDED.enabled, updated_by = EXCLUDED.updated_by, "
                    "updated_at = now();",
                    (bool(enabled), updated_by),
                )

    def bump_cache_version(self, updated_by: Optional[str]) -> int:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO cache_settings (id, version, updated_by, updated_at) "
                    "VALUES (1, 1, %s, now()) ON CONFLICT (id) DO UPDATE SET "
                    "version = cache_settings.version + 1, updated_by = EXCLUDED.updated_by, "
                    "updated_at = now() RETURNING version;",
                    (updated_by,),
                )
                return int(cur.fetchone()[0])

    def cache_get(self, kind: str, key: str) -> Any:
        with self._connection() as conn:
            with conn.cursor() as cur:
                if kind == "detection":
                    cur.execute(
                        "SELECT spans FROM detection_cache "
                        "WHERE cache_key = %s AND expires_at > now();",
                        (key,),
                    )
                elif kind == "response":
                    cur.execute(
                        "SELECT response FROM response_cache "
                        "WHERE cache_key = %s AND expires_at > now();",
                        (key,),
                    )
                else:
                    raise ValueError(f"unknown cache kind: {kind!r}")
                row = cur.fetchone()
        if not row:
            return None
        value = row[0]
        if kind == "detection" and isinstance(value, str):  # driver without a JSONB loader
            value = json.loads(value)
        return value

    def cache_put(self, kind: str, key: str, value: Any, ttl_seconds: int) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                if kind == "detection":
                    cur.execute(
                        "INSERT INTO detection_cache (cache_key, spans, created_at, expires_at) "
                        "VALUES (%s, %s::jsonb, now(), now() + %s * interval '1 second') "
                        "ON CONFLICT (cache_key) DO UPDATE SET spans = EXCLUDED.spans, "
                        "created_at = now(), expires_at = EXCLUDED.expires_at;",
                        (key, json.dumps(value), int(ttl_seconds)),
                    )
                elif kind == "response":
                    cur.execute(
                        "INSERT INTO response_cache (cache_key, response, created_at, expires_at) "
                        "VALUES (%s, %s, now(), now() + %s * interval '1 second') "
                        "ON CONFLICT (cache_key) DO UPDATE SET response = EXCLUDED.response, "
                        "created_at = now(), expires_at = EXCLUDED.expires_at;",
                        (key, str(value), int(ttl_seconds)),
                    )
                else:
                    raise ValueError(f"unknown cache kind: {kind!r}")

    def cache_clear(self) -> int:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM detection_cache;")
                removed = max(0, int(cur.rowcount or 0))
                cur.execute("DELETE FROM response_cache;")
                removed += max(0, int(cur.rowcount or 0))
        return removed

    def cache_purge_expired(self) -> int:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM detection_cache WHERE expires_at <= now();")
                removed = max(0, int(cur.rowcount or 0))
                cur.execute("DELETE FROM response_cache WHERE expires_at <= now();")
                removed += max(0, int(cur.rowcount or 0))
        return removed

    def cache_stats(self) -> Dict[str, int]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM detection_cache WHERE expires_at > now();")
                detection = int(cur.fetchone()[0])
                cur.execute("SELECT count(*) FROM response_cache WHERE expires_at > now();")
                response = int(cur.fetchone()[0])
        return {"detection": detection, "response": response}

    # -- audit -------------------------------------------------------------
    def log_detection(
        self,
        request_id: str,
        entities: List[Dict[str, Any]],
        action: Optional[str],
        layer: Optional[int],
        score: Optional[float],
        reason: Optional[str],
    ) -> Optional[int]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO audit_log (request_id, entities, action, layer, score, reason) "
                    "VALUES (%s, %s::jsonb, %s, %s, %s, %s) RETURNING id;",
                    (request_id, json.dumps(entities), action, layer, score, reason),
                )
                return int(cur.fetchone()[0])

    def get_audit_log(
        self,
        *,
        limit: int,
        offset: int,
        layers: Optional[Sequence[int]],
        action: Optional[str],
        entity_type: Optional[str],
    ) -> Dict[str, Any]:
        # Optional filters are expressed *inside* one fixed statement: a NULL bound
        # parameter disables its own predicate, so the SQL text is a constant and no
        # clause list is ever composed. audit_log is small enough that the
        # "(%s IS NULL OR ...)" form costs nothing measurable here.
        layer_filter = [int(layer) for layer in layers] if layers else None
        action_filter = action or None
        # entities @> '[{"type": ...}]' is true when the JSONB array contains an
        # element {"type": <entity_type>}.
        entity_filter = json.dumps([{"type": entity_type}]) if entity_type else None
        filters: List[Any] = [
            layer_filter,
            layer_filter,
            action_filter,
            action_filter,
            entity_filter,
            entity_filter,
        ]

        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT count(*) FROM audit_log WHERE "
                    "(%s::int[] IS NULL OR layer = ANY(%s::int[])) "
                    "AND (%s::text IS NULL OR action = %s::text) "
                    "AND (%s::jsonb IS NULL OR entities @> %s::jsonb);",
                    filters,
                )
                total = int(cur.fetchone()[0])
                cur.execute(
                    "SELECT id, request_id, ts, entities, action, layer, score, reason "
                    "FROM audit_log WHERE "
                    "(%s::int[] IS NULL OR layer = ANY(%s::int[])) "
                    "AND (%s::text IS NULL OR action = %s::text) "
                    "AND (%s::jsonb IS NULL OR entities @> %s::jsonb) "
                    "ORDER BY ts DESC, id DESC LIMIT %s OFFSET %s;",
                    filters + [limit, offset],
                )
                rows = cur.fetchall()

        out_rows: List[Dict[str, Any]] = []
        for r in rows:
            entities = r[3]
            if isinstance(entities, (str, bytes)):
                try:
                    entities = json.loads(entities)
                except (ValueError, TypeError):
                    entities = []
            out_rows.append(
                {
                    "id": r[0],
                    "request_id": r[1],
                    "ts": r[2],
                    "entities": entities or [],
                    "action": r[4],
                    "layer": r[5],
                    "score": float(r[6]) if r[6] is not None else None,
                    "reason": r[7],
                }
            )
        return {"rows": out_rows, "total": total}

    def close(self) -> None:
        if self._pool is not None:
            try:
                self._pool.close()
            except DB_ERRORS as exc:
                logger.error("Error closing the Rules DB connection pool (%s).",
                             type(exc).__name__)
            self._pool = None


# ==========================================================================
# Public client
# ==========================================================================
class RulesDBClient:
    """Policy-engine facade over PostgreSQL, with an in-memory dev fallback.

    Parameters
    ----------
    url:
        libpq URL. Defaults to ``RULESDB_URL`` then ``VECTORDB_URL`` (both DBs
        live on the same Vault host). Unset -> in-memory dev backend.
    default_threshold:
        Confidence floor when no rule matches (default from ``DEFAULT_PII_THRESHOLD``).
    audit_raw:
        Store raw PII values in the audit log (default from ``RULESDB_AUDIT_RAW``,
        which is False). Leave off unless you accept a second copy of the PII.
    backend:
        Inject a backend directly (tests). Overrides ``url``.
    """

    def __init__(
        self,
        url: Optional[str] = None,
        *,
        default_threshold: Optional[float] = None,
        audit_raw: Optional[bool] = None,
        rules_dim: Optional[int] = None,
        backend: Any = None,
    ) -> None:
        self.url = (
            url
            if url is not None
            else (os.environ.get("RULESDB_URL") or os.environ.get("VECTORDB_URL"))
        )
        self.default_threshold = (
            default_threshold if default_threshold is not None else _default_threshold()
        )
        self.audit_raw = audit_raw if audit_raw is not None else _audit_raw_enabled()
        # Width of the pgvector ``semantic_rules`` column (Stage 2). Matches the
        # Vector DB's SEMANTIC_RULES_DIM so both tables agree on the embedding model.
        self.rules_dim = (
            rules_dim
            if rules_dim is not None
            else (_env_int("SEMANTIC_RULES_DIM") or models.DEFAULT_SEMANTIC_RULES_DIM)
        )

        if backend is not None:
            self._backend = backend
        elif self.url:
            self._backend = _PostgresRulesBackend(self.url, rules_dim=self.rules_dim)
        else:
            self._backend = _MemoryRulesBackend()

    # -- status ------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        """True when backed by a persistent PostgreSQL store (not the dev fallback)."""
        return bool(getattr(self._backend, "persistent", False))

    def ensure_schema(self) -> None:
        """Create all policy tables and indexes (idempotent), in two phases.

        Stage 1 creates the basic policy tables (rules/whitelist/audit_log/
        feedback_rules/custom_patterns) and NEVER depends on pgvector. Stage 2
        creates the pgvector ``semantic_rules`` table only if the ``vector``
        extension is available; if not, it is skipped with a warning and Stage 1
        is unaffected. This method does not raise on a pgvector-missing error.
        """
        self._backend.ensure_schema()

    def ensure_basic_schema(self) -> None:
        """Stage 1 only: create the basic, pgvector-free policy tables."""
        ensure_basic = getattr(self._backend, "ensure_basic_schema", None)
        if callable(ensure_basic):
            ensure_basic()
        else:  # backend predates the two-phase split
            self._backend.ensure_schema()

    def ensure_vector_schema(self) -> None:
        """Stage 2 only: best-effort creation of the pgvector ``semantic_rules``
        table. A no-op on backends without pgvector support."""
        ensure_vector = getattr(self._backend, "ensure_vector_schema", None)
        if callable(ensure_vector):
            ensure_vector()

    def verify_connection(self) -> bool:
        """Return True if the backing store is actually reachable.

        For the PostgreSQL backend this round-trips a ``SELECT 1`` (proving the
        full path Backend -> Vault credential -> TLS -> PostgreSQL works, not merely that a
        URL is configured). The in-memory dev backend is always reachable. Fails
        soft to ``False`` on any error instead of raising.
        """
        verify = getattr(self._backend, "verify_connection", None)
        if not callable(verify):
            # An injected/legacy backend without a probe; assume reachable.
            return True
        try:
            verify()
            return True
        except DB_ERRORS as exc:  # report unreachable rather than crash
            logger.error("Rules DB verify_connection failed (%s).", type(exc).__name__)
            return False

    # -- required policy API ----------------------------------------------
    def check_whitelist(self, entity_text: str, entity_type: str) -> bool:
        """Return True if ``entity_text`` is an allowlisted (known non-PII) value.

        Matching is case-insensitive on the text. A whitelist row with no type
        matches any type; a typed row matches only that type. Fails soft to
        ``False`` (nothing allowlisted) so a DB outage never *widens* what leaks.

        Note: ``is_allowlisted`` is a synonym provided for inclusive-language call
        sites; both hit the same ``whitelist`` table named in the schema.
        """
        if not entity_text:
            return False
        try:
            return self._backend.check_whitelist(entity_text, entity_type or None)
        except DB_ERRORS as exc:  # fail closed (not allowlisted)
            logger.error("check_whitelist failed; treating as NOT allowlisted (%s).",
                         type(exc).__name__)
            return False

    # Inclusive-language alias (see method docstring above).
    def is_allowlisted(self, entity_text: str, entity_type: str) -> bool:
        return self.check_whitelist(entity_text, entity_type)

    def get_threshold(
        self, entity_type: str, department: Optional[str] = None
    ) -> float:
        """Confidence threshold for ``entity_type`` (department-specific if set,
        else global, else the configured default). Fails soft to the default."""
        try:
            value = self._backend.get_threshold(entity_type, department)
        except DB_ERRORS as exc:  # fall back to the default floor
            logger.error("get_threshold failed; using default %.3f (%s).", self.default_threshold,
                         type(exc).__name__)
            return self.default_threshold
        return value if value is not None else self.default_threshold

    def get_action(
        self,
        entity_type: str,
        department: Optional[str] = None,
        *,
        default: Optional[str] = None,
    ) -> str:
        """Return the enforcement action for ``entity_type`` (read fresh per call).

        This is what the ``/chat`` path calls PER REQUEST to decide, per detected
        entity, whether to BLOCK / MASK / TOKENIZE / ALLOW it -- so an admin's
        policy change is honored on the very next request with no restart or cache
        to clear.

        Resolution:
          * A department-specific rule wins over the global rule.
          * An ENABLED rule returns its action (upper-cased).
          * A DISABLED rule returns ``ALLOW`` (the admin switched enforcement off
            for this type, so it passes through unchanged).
          * No rule returns ``default`` if given, else ``TOKENIZE``.

        Failure posture: on a DB error this returns ``default`` (the caller's
        intended policy, e.g. ``BLOCK`` for a national id) if provided, otherwise
        ``TOKENIZE`` -- i.e. it degrades toward MORE protection, never toward
        leaking raw PII, consistent with the other reads in this client.
        """
        fallback = default if default is not None else models.Action.TOKENIZE
        try:
            found = self._backend.get_action(entity_type, department)
        except DB_ERRORS as exc:  # fail safe toward protection
            logger.error(
                "get_action failed for %s; failing safe to %s (%s).", entity_type, fallback,
                type(exc).__name__
            )
            return fallback
        if not found:
            return fallback
        action, enabled = found
        if not enabled:
            return models.Action.ALLOW
        action = (action or "").upper()
        if action == models.Action.BLUR:
            # A row the per-medium migration has not reached yet: BLUR was never a
            # text action, and its text equivalent is MASK (models.migrate_rule_media).
            return models.Action.MASK
        return action or fallback

    def get_image_action(
        self,
        entity_type: str,
        department: Optional[str] = None,
        *,
        default: Optional[str] = None,
    ) -> str:
        """Return the IMAGE action (BOX / BLUR / IGNORE) for ``entity_type``.

        Read fresh per call, like :meth:`get_action`, and resolved the same way:
        department row over global row, a DISABLED rule returns ``ALLOW``, no rule
        returns ``default`` (else ``BOX``). A row with no ``image_action`` yet (the
        migration has not reached it) gets one derived from its text action by
        :func:`models.migrate_rule_media`. On a DB error this returns ``default``
        (else ``BOX``), the protective direction.
        """
        fallback = (default or models.Action.BOX).upper()
        try:
            lookup = getattr(self._backend, "get_image_action", None)
            if callable(lookup):
                found = lookup(entity_type, department)
            else:  # an injected backend that predates the image column
                legacy = self._backend.get_action(entity_type, department)
                found = (None, legacy[0], legacy[1]) if legacy else None
        except DB_ERRORS as exc:  # fail safe toward protection
            logger.error(
                "get_image_action failed for %s; failing safe to %s (%s).", entity_type, fallback,
                type(exc).__name__
            )
            return fallback
        if not found:
            return fallback
        image_action, action, enabled = found
        if not enabled:
            return models.Action.ALLOW
        _, image = models.migrate_rule_media(entity_type, action, image_action)
        return image or fallback

    def migrate_media_actions(self) -> int:
        """Run the one-time, idempotent per-medium migration now.

        ``ensure_schema`` already runs it; this is for callers that want the count.
        Fails soft to 0.
        """
        migrate = getattr(self._backend, "migrate_media_actions", None)
        if not callable(migrate):
            return 0
        try:
            return int(migrate())
        except DB_ERRORS as exc:  # fail soft: reads still map unmigrated rows
            logger.error("Per-medium policy migration failed (%s).", type(exc).__name__)
            return 0

    def migrate_name_entry(self) -> Dict[str, int]:
        """Run the idempotent name-entry migration now.

        ``ensure_schema`` already runs it; this is for callers that want the counts.
        Fails soft to all zeros.
        """
        empty = {"deleted": 0, "created": 0, "retyped": 0}
        migrate = getattr(self._backend, "migrate_name_entry", None)
        if not callable(migrate):
            return empty
        try:
            return dict(migrate())
        except DB_ERRORS as exc:  # fail soft: name parts already resolve to NAME on read
            logger.error("Name-entry migration failed (%s).", type(exc).__name__)
            return empty

    def migrate_added_types(self) -> int:
        """Run the idempotent added-types migration now (a default row for each type in
        ``models.ADDED_DEFAULT_ROWS`` that has none; existing rows are left alone).

        ``ensure_schema`` already runs it; this is for callers that want the count.
        Fails soft to 0.
        """
        migrate = getattr(self._backend, "migrate_added_types", None)
        if not callable(migrate):
            return 0
        try:
            return int(migrate())
        except DB_ERRORS as exc:  # fail soft: a type with no row reads the code defaults
            logger.error("Added-types migration failed (%s).", type(exc).__name__)
            return 0

    def migrate_default_policies(self) -> int:
        """Run the idempotent default-policy migration now (rows that follow an old
        shipped default move to the new one; admin rows are left alone).

        ``ensure_schema`` already runs it; this is for callers that want the count.
        Fails soft to 0.
        """
        migrate = getattr(self._backend, "migrate_default_policies", None)
        if not callable(migrate):
            return 0
        try:
            return int(migrate())
        except DB_ERRORS as exc:  # fail soft: rows keep their stored actions
            logger.error("Default-policy migration failed (%s).", type(exc).__name__)
            return 0

    def get_verify_with_gemma(
        self,
        entity_type: str,
        department: Optional[str] = None,
        *,
        default: bool = False,
    ) -> bool:
        """Whether detected spans of ``entity_type`` should get a Gemma second opinion.

        Read fresh per call (like :meth:`get_action`), so an admin toggling the flag
        in the console is honored on the very next ``/chat`` request with no restart.
        A department-specific rule wins over the global rule. Fails soft to
        ``default`` (and treats "no rule" as ``default``), so a DB hiccup, an old
        schema missing the column, or an injected backend that predates this method
        never changes enforcement -- it simply behaves as if verification were off.
        """
        try:
            found = self._backend.get_verify_with_gemma(entity_type, department)
        except DB_ERRORS as exc:  # fail soft: behave as if the flag were off
            logger.error(
                "get_verify_with_gemma failed for %s; using default %s (%s).",
                entity_type,
                default, type(exc).__name__,
            )
            return default
        return bool(found) if found is not None else default

    def get_custom_patterns(
        self, department: Optional[str] = None, *, include_feedback: bool = True
    ) -> List[Dict[str, Any]]:
        """Return additional detection patterns for ``department`` (plus global).

        Each item: ``{source, name, entity_type, pattern, action, department}``.
        ``include_feedback`` (default True) also returns active feedback rules, so
        a Layer 3 catch fed in via :meth:`add_feedback_rule` is applied by Layer 1
        on the next request -- closing the feedback loop. Fails soft to ``[]``.
        """
        try:
            return self._backend.get_custom_patterns(department, include_feedback)
        except DB_ERRORS as exc:  # fall back to built-in detection only
            logger.error("get_custom_patterns failed; returning [] (%s).", type(exc).__name__)
            return []

    def log_detection(
        self,
        request_id: str,
        entities: Sequence[Any],
        action: Optional[str] = None,
        layer: Optional[int] = None,
        reason: Optional[str] = None,
    ) -> Optional[int]:
        """Append a detection decision to the audit trail.

        ``entities`` may be dicts or ``Entity``-like objects. By default only a
        PII-SAFE summary (type/offsets/score) is stored -- set ``RULESDB_AUDIT_RAW``
        to also store raw values. A per-decision ``score`` is derived as the max
        entity confidence. Returns the row id, or ``None`` on failure (logged; the
        request does not fail because of an audit write).
        """
        summary = self._sanitize_entities(entities)
        score = self._max_score(entities)
        try:
            return self._backend.log_detection(
                request_id, summary, action, layer, score, reason
            )
        except DB_ERRORS as exc:  # never break a request over an audit write
            logger.error("log_detection failed for request_id=%s (%s).", request_id,
                         type(exc).__name__)
            return None

    def add_feedback_rule(
        self,
        entity_type: str,
        pattern: str,
        action: str = models.Action.BLOCK,
        source_layer: Optional[int] = None,
    ) -> Optional[int]:
        """Record (or reinforce) a rule learned from a later-layer catch.

        Called when Layer 3 (or Layer 2) flags PII that Layer 1 missed, so the
        pattern is applied by Layer 1 going forward (via ``get_custom_patterns``).
        Idempotent per (entity_type, pattern): a repeat bumps ``hit_count``.
        Returns the row id, or ``None`` on failure.
        """
        if not entity_type or not pattern:
            raise ValueError("entity_type and pattern are required for a feedback rule.")
        try:
            return self._backend.add_feedback_rule(
                entity_type, pattern, action, source_layer
            )
        except DB_ERRORS as exc:
            logger.error("add_feedback_rule failed (%s) (%s).", entity_type, type(exc).__name__)
            return None

    def get_entity_exceptions(self, entity_text: str) -> Optional[Dict[str, Any]]:
        """Return the allowlist record for a known non-PII value, or ``None``.

        Result: ``{text, type, reason, created_by}``. Backed by the ``whitelist``
        table (an "exception" is a known non-PII value). Fails soft to ``None``.
        """
        if not entity_text:
            return None
        try:
            return self._backend.get_entity_exceptions(entity_text)
        except DB_ERRORS as exc:
            logger.error("get_entity_exceptions failed; returning None (%s).", type(exc).__name__)
            return None

    # -- admin / seeding writers ------------------------------------------
    def add_rule(
        self,
        entity_type: str,
        *,
        threshold: Optional[float] = None,
        action: Optional[str] = models.Action.TOKENIZE,
        department: Optional[str] = None,
        enabled: bool = True,
        verify_with_gemma: bool = False,
        image_action: Optional[str] = None,
        source: Optional[str] = None,
    ) -> Optional[int]:
        """Create/update a detection policy (upsert per entity_type+department).

        ``action`` is the TEXT action (None for a visual-only type) and
        ``image_action`` the IMAGE action. When ``image_action`` is omitted, both are
        mapped by :func:`models.migrate_rule_media` as for a legacy row, so a caller
        that only knows one action (seeding, older code) still stores both media.
        ``source`` is ``'default'`` or ``'admin'`` (see
        :func:`models.migrate_default_row`); None is read as an admin choice.
        """
        if image_action is None:
            action, image_action = models.migrate_rule_media(entity_type, action, None)
        try:
            return self._backend.add_rule(
                entity_type, threshold, action, department, enabled, verify_with_gemma,
                image_action, source,
            )
        except DB_ERRORS as exc:
            logger.error("add_rule failed for %s (%s).", entity_type, type(exc).__name__)
            return None

    def add_whitelist_entry(
        self,
        text: str,
        *,
        entity_type: Optional[str] = None,
        reason: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> Optional[int]:
        """Add a known non-PII value to the allowlist (``entity_type`` is stored in
        the entry's ``type`` column; None matches every type)."""
        if not text:
            raise ValueError("text is required for a whitelist entry.")
        try:
            return self._backend.add_whitelist_entry(text, entity_type, reason, created_by)
        except DB_ERRORS as exc:
            # The value itself is never logged: allowlist entries come from review
            # items, whose text is raw PII.
            logger.error("add_whitelist_entry failed (type=%s) (%s).", entity_type,
                         type(exc).__name__)
            return None

    def add_custom_pattern(
        self,
        entity_type: str,
        pattern: str,
        *,
        action: Optional[str] = None,
        department: Optional[str] = None,
        name: Optional[str] = None,
        enabled: bool = True,
        created_by: Optional[str] = None,
        source: Optional[str] = None,
        description: Optional[str] = None,
        description_source: Optional[str] = None,
    ) -> Optional[int]:
        """Add an extra detection regex pattern (optionally department-scoped).

        ``action`` defaults to NULL: a match becomes an entity of ``entity_type`` and
        that type's own row decides what happens to it. ``description`` /
        ``description_source`` say what a token of a match means to the model
        (``models.DESCRIPTION_SOURCES``; the caller checks the text).
        """
        if not entity_type or not pattern:
            raise ValueError("entity_type and pattern are required for a custom pattern.")
        try:
            return self._backend.add_custom_pattern(
                entity_type, pattern, action, department, name, enabled, created_by, source,
                description, description_source,
            )
        except DB_ERRORS as exc:
            logger.error("add_custom_pattern failed (%s) (%s).", entity_type, type(exc).__name__)
            return None

    # -- Layer 2/3 review queue + Layer 1 rules ----------------------------
    # The writes below fail soft like the rest of this client, but they never put
    # a value in a log line: review items and allowlist entries are PII by nature.
    # The admin READS raise, so the console reports "database unavailable" instead
    # of an empty queue that looks like "nothing to review".
    def add_review_item(
        self,
        *,
        layer: str,
        source: str,
        entity_type: str,
        matched_text: Optional[str],
        context_excerpt: Optional[str],
        session_id: Optional[str],
        user_sub: Optional[str],
    ) -> Optional[int]:
        if layer not in models.REVIEW_LAYERS or source not in models.REVIEW_SOURCES:
            raise ValueError("layer must be one of REVIEW_LAYERS and source one of "
                             "REVIEW_SOURCES.")
        item = models.ReviewItem(
            layer=layer, source=source, entity_type=entity_type or "UNKNOWN",
            matched_text=matched_text or None, context_excerpt=context_excerpt or None,
            session_id=session_id or None, user_sub=user_sub or None,
        )
        try:
            return self._backend.add_review_item(item)
        except DB_ERRORS as exc:  # never break a request; no value logged
            logger.error("add_review_item failed (%s, type=%s): %s",
                         layer, entity_type, type(exc).__name__)
            return None

    def list_review_items(self, status: Optional[str] = "pending",
                          limit: int = 200) -> List[Dict[str, Any]]:
        if status is not None and status not in models.REVIEW_STATUSES:
            raise AdminInputError(f"unknown review status; use one of {_REVIEW_STATUSES_TEXT}.")
        rows = self._backend.list_review_items(status, max(1, min(int(limit), 1000)))
        for row in rows:
            row["created_at"] = self._to_epoch_ms(row.get("created_at"))
            row["decided_at"] = self._to_epoch_ms(row.get("decided_at"))
        return rows

    def get_review_item(self, item_id: int) -> Optional[Dict[str, Any]]:
        row = self._backend.get_review_item(int(item_id))
        if row:
            row["created_at"] = self._to_epoch_ms(row.get("created_at"))
            row["decided_at"] = self._to_epoch_ms(row.get("decided_at"))
        return row

    def decide_review_item(self, item_id: int, status: str, *,
                           decided_by: Optional[str], rule_ref: Optional[str] = None) -> bool:
        """Move a PENDING item to ``status``. False if it was not pending (or absent)."""
        if status not in models.REVIEW_STATUSES or status == "pending":
            raise ValueError(f"cannot decide a review item as {status!r}")
        return bool(self._backend.decide_review_item(int(item_id), status, decided_by,
                                                     rule_ref))

    def purge_review_items(self, older_than_days: int) -> int:
        """Delete review items older than ``older_than_days``. Fails soft to 0."""
        try:
            return int(self._backend.purge_review_items(max(1, int(older_than_days))))
        except DB_ERRORS as exc:
            logger.warning("purge_review_items failed: %s", type(exc).__name__)
            return 0

    def list_custom_patterns_admin(self) -> List[Dict[str, Any]]:
        rows = self._backend.list_custom_patterns_admin()
        for row in rows:
            row["created_at"] = self._to_epoch_ms(row.get("created_at"))
        return rows

    def delete_custom_pattern(self, pattern_id: int) -> bool:
        return bool(self._backend.delete_custom_pattern(int(pattern_id)))

    def set_custom_pattern_enabled(self, pattern_id: int, enabled: bool) -> bool:
        """Switch one pattern on or off. False if it does not exist. RAISES on a DB error."""
        return bool(self._backend.set_custom_pattern_enabled(int(pattern_id), bool(enabled)))

    def set_custom_pattern_description(self, pattern_id: int, description: Optional[str],
                                       description_source: str) -> bool:
        """Store a pattern's description and its source. False if the pattern does not
        exist. RAISES on a DB error."""
        return bool(self._backend.set_custom_pattern_description(
            int(pattern_id), description, description_source))

    def list_allowlist(self) -> List[Dict[str, Any]]:
        rows = self._backend.list_allowlist()
        for row in rows:
            row["created_at"] = self._to_epoch_ms(row.get("created_at"))
        return rows

    def delete_allowlist_entry(self, entry_id: int) -> bool:
        return bool(self._backend.delete_allowlist_entry(int(entry_id)))

    def set_allowlist_enabled(self, entry_id: int, enabled: bool) -> bool:
        """Switch one allowlist entry on or off. False if absent. RAISES on a DB error."""
        return bool(self._backend.set_allowlist_enabled(int(entry_id), bool(enabled)))

    # -- unmapped labels + admin type aliases -------------------
    def record_unmapped_labels(self, counts: Dict[tuple, int]) -> None:
        """Add ``{(label, source): count}`` to the unmapped-labels table.

        Labels only, never a matched value. Fails soft: a DB problem loses the
        counts, never the request.
        """
        if not counts:
            return
        try:
            self._backend.record_unmapped_labels(dict(counts))
        except DB_ERRORS as exc:  # observability only
            logger.warning("record_unmapped_labels failed: %s", type(exc).__name__)

    def list_unmapped_labels(self) -> List[Dict[str, Any]]:
        rows = self._backend.list_unmapped_labels()
        for row in rows:
            row["first_seen"] = self._to_epoch_ms(row.get("first_seen"))
            row["last_seen"] = self._to_epoch_ms(row.get("last_seen"))
        return rows

    def list_type_aliases(self) -> List[Dict[str, Any]]:
        rows = self._backend.list_type_aliases()
        for row in rows:
            row["created_at"] = self._to_epoch_ms(row.get("created_at"))
        return rows

    def upsert_type_alias(self, label: str, entity_type: str, *,
                          created_by: Optional[str] = None, description: Optional[str] = None,
                          description_source: Optional[str] = None) -> None:
        self._backend.upsert_type_alias(label, entity_type, created_by, description,
                                        description_source)

    def set_type_alias_description(self, label: str, description: Optional[str],
                                   description_source: str) -> bool:
        """Store an alias's description and its source. False if the alias does not
        exist. RAISES on a DB error."""
        return bool(self._backend.set_type_alias_description(label, description,
                                                             description_source))

    def delete_type_alias(self, label: str) -> bool:
        return bool(self._backend.delete_type_alias(label))

    # -- editable word lists ------------------------------------------------
    # All RAISE on a database error; the admin endpoints answer 503.
    def list_word_list_entries(self) -> List[Dict[str, Any]]:
        rows = self._backend.list_word_list_entries()
        for row in rows:
            row["created_at"] = self._to_epoch_ms(row.get("created_at"))
        return rows

    def upsert_word_list_entry(self, list_name: str, word: str, enabled: bool, *,
                               created_by: Optional[str] = None) -> None:
        self._backend.upsert_word_list_entry(list_name, word, enabled, created_by)

    def delete_word_list_entry(self, list_name: str, word: str) -> bool:
        return bool(self._backend.delete_word_list_entry(list_name, word))

    def reset_word_list(self, list_name: str) -> int:
        return int(self._backend.reset_word_list(list_name))

    # -- admin email-alert setting -----------------------------------------
    # Both RAISE on a database error. The caller (orchestrator.app) decides what an
    # unreadable setting means: alerts are treated as OFF, and a save answers 503.
    def get_alert_settings(self) -> Dict[str, Any]:
        """``{email_enabled, recipients}``; off with no recipients when never saved."""
        row = self._backend.get_alert_settings()
        if not row:
            return {"email_enabled": False, "recipients": []}
        return {"email_enabled": bool(row.get("email_enabled")),
                "recipients": [str(r) for r in (row.get("recipients") or [])]}

    def save_alert_settings(self, *, email_enabled: bool, recipients: Sequence[str],
                            updated_by: Optional[str]) -> None:
        self._backend.save_alert_settings(bool(email_enabled), [str(r) for r in recipients],
                                          updated_by)

    # -- admin vision setting ------------------------------------------------
    # Both RAISE on a database error; orchestrator.app decides what that means.
    def get_vision_settings(self) -> Dict[str, Any]:
        """``{safety_check}``; off when never saved."""
        row = self._backend.get_vision_settings()
        return {"safety_check": bool((row or {}).get("safety_check", False))}

    def save_vision_settings(self, *, safety_check: bool, updated_by: Optional[str]) -> None:
        self._backend.save_vision_settings(bool(safety_check), updated_by)

    # -- result cache (blog Step 8) -----------------------------------------
    # Every method RAISES on a database error (and AttributeError on a backend
    # without cache support). orchestrator.result_cache treats any failure as
    # "cache off" and never fails the request.
    @property
    def supports_cache(self) -> bool:
        return callable(getattr(self._backend, "cache_get", None))

    def get_cache_settings(self) -> Optional[Dict[str, Any]]:
        return self._backend.get_cache_settings()

    def save_cache_enabled(self, *, enabled: bool, updated_by: Optional[str]) -> None:
        self._backend.save_cache_enabled(bool(enabled), updated_by)

    def bump_cache_version(self, *, updated_by: Optional[str] = None) -> int:
        return int(self._backend.bump_cache_version(updated_by))

    def cache_get(self, kind: str, key: str) -> Any:
        return self._backend.cache_get(kind, key)

    def cache_put(self, kind: str, key: str, value: Any, ttl_seconds: int) -> None:
        self._backend.cache_put(kind, key, value, int(ttl_seconds))

    def cache_clear(self) -> int:
        return int(self._backend.cache_clear())

    def cache_purge_expired(self) -> int:
        return int(self._backend.cache_purge_expired())

    def cache_stats(self) -> Dict[str, int]:
        return dict(self._backend.cache_stats())

    def load_layer1_rules(self) -> Dict[str, List[Dict[str, Any]]]:
        """Enabled custom patterns + the allowlist, for Layer 1's rule step.

        RAISES on a database error (unlike the fail-soft readers above): the caller,
        ``orchestrator.layer1_rules``, must tell "no rules" from "could not load
        rules" so it can keep using the last set it loaded.
        """
        return self._backend.load_layer1_rules()

    def close(self) -> None:
        """Release backend resources (connection pool), if any."""
        close = getattr(self._backend, "close", None)
        if callable(close):
            close()

    # -- admin / read API --------------------------------------------------
    def list_rules(self) -> List[Dict[str, Any]]:
        """Return every detection policy row (for the admin policy console).

        Each item: ``{id, entity_type, threshold, action, department, enabled}``.
        Fails soft to ``[]`` so the console degrades rather than erroring.
        """
        try:
            return self._backend.list_rules()
        except DB_ERRORS as exc:  # admin read must not crash the console
            logger.error("list_rules failed; returning [] (%s).", type(exc).__name__)
            return []

    def get_audit_log(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        layers: Optional[Sequence[int]] = None,
        action: Optional[str] = None,
        entity_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return a page of audit decisions plus the total match count.

        Result: ``{"rows": [{id, request_id, ts, entities, action, layer, score,
        reason}], "total": int}`` with ``ts`` normalized to epoch MILLISECONDS
        (what the admin UI expects). ``layers`` filters to a set of layers (e.g.
        ``[2, 3]`` for the alerts view). Fails soft to an empty result.
        """
        try:
            result = self._backend.get_audit_log(
                limit=max(1, int(limit)),
                offset=max(0, int(offset)),
                layers=list(layers) if layers else None,
                action=action,
                entity_type=entity_type,
            )
        except DB_ERRORS as exc:  # admin read must not crash the console
            logger.error("get_audit_log failed; returning empty result (%s).", type(exc).__name__)
            return {"rows": [], "total": 0}
        for row in result.get("rows", []):
            row["ts"] = self._to_epoch_ms(row.get("ts"))
        return result

    # -- internals ---------------------------------------------------------
    @staticmethod
    def _to_epoch_ms(ts: Any) -> Optional[int]:
        """Normalize a timestamp (datetime or numeric) to epoch milliseconds."""
        if ts is None:
            return None
        if isinstance(ts, bool):  # guard: bool is an int subclass
            return None
        if isinstance(ts, (int, float)):
            return int(ts)
        if isinstance(ts, datetime):
            aware = ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
            return int(aware.timestamp() * 1000)
        return None
    def _sanitize_entities(self, entities: Sequence[Any]) -> List[Dict[str, Any]]:
        """Reduce entities to a PII-safe summary unless raw auditing is enabled."""
        summary: List[Dict[str, Any]] = []
        for entity in entities or []:
            etype = _entity_field(entity, "type")
            item: Dict[str, Any] = {"type": str(etype) if etype else "OTHER"}
            for field_name in ("start", "end"):
                value = _entity_field(entity, field_name)
                if value is not None:
                    try:
                        item[field_name] = int(value)
                    except (TypeError, ValueError):
                        pass
            score = _entity_field(entity, "score")
            if score is not None:
                try:
                    item["score"] = float(score)
                except (TypeError, ValueError):
                    pass
            if self.audit_raw:
                text = _entity_field(entity, "text")
                if text is not None:
                    item["text"] = str(text)
            summary.append(item)
        return summary

    @staticmethod
    def _max_score(entities: Sequence[Any]) -> Optional[float]:
        scores: List[float] = []
        for entity in entities or []:
            value = _entity_field(entity, "score")
            if value is not None:
                try:
                    scores.append(float(value))
                except (TypeError, ValueError):
                    pass
        return max(scores) if scores else None
