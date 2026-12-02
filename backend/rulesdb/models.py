# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Database schemas and row types for the Rules DB / policy engine.

Tables (all created by ``rulesdb.client.RulesDBClient.ensure_schema``)
---------------------------------------------------------------------
``rules``            Detection policies: per (entity_type, department) confidence
                     threshold, TEXT action (``action``) and IMAGE action
                     (``image_action``), and who set them (``source``: default
                     or admin). Backs :meth:`get_threshold`.
``whitelist``        Known non-PII entities ("looks like PII but isn't"), e.g. a
                     public company IBAN or a test TC Kimlik No. Backs
                     :meth:`check_whitelist` and :meth:`get_entity_exceptions`.
``audit_log``        One row per detection decision. Stores a PII-SAFE entity
                     summary (types/offsets/scores, NOT raw values) by default --
                     see ``RULESDB_AUDIT_RAW`` in the client.
``feedback_rules``   Rules auto-created when a later layer (esp. Layer 3) catches
                     PII that Layer 1 missed, so Layer 1 improves over time.
``custom_patterns``  Extra regex patterns (optionally department-scoped) applied
                     on top of the built-in detector taxonomy. Layer 1's rule step
                     (``orchestrator.layer1_rules``) applies the enabled ones to
                     every /chat message and document text after GLiNER.
``layer_review_items`` One row per entity a LATER layer caught: a Bedrock Guardrail
                     block (Layer 2) or a model refusal (Layer 3) on /chat or an
                     upload, plus every upload span the low-confidence checker
                     cleared (``L1_CHECK``). An admin turns each into a custom
                     pattern, an allowlist entry, or dismisses it. ``matched_text`` is raw PII and lives only here, in the
                     in-zone PostgreSQL; it is never logged, never alerted on, and
                     only returned masked unless an admin explicitly reveals it.
``alert_settings``   ONE row (``id = 1``): whether admin alert emails are sent and
                     to which admin contact addresses. Absent row = off, no
                     recipients. The addresses are also the email subscriptions
                     of the SNS alert topic (the Backend reconciles them on save).
``detection_cache``  Blog Step 8. Layer 1 detection results keyed by an HMAC (the
                     Vault HMAC key) over user subject + text + rule-set version +
                     detector config. The value is spans only (start, end, type,
                     score, plus type labels) -- never the text. Rows expire.
``response_cache``   Blog Step 8. Bedrock replies keyed by an HMAC over user subject
                     + model + Layer 3 prompt + guardrail + the full TOKENIZED
                     request (history included). The value is the TOKENIZED reply,
                     never re-hydrated text. Rows expire.
``cache_settings``   ONE row (``id = 1``): the admin cache switch (absent row = ON)
                     and the cache version, which every policy / rule / allowlist /
                     review-queue change bumps. The version is part of every key.
                     See ``orchestrator.result_cache``.
``vision_settings``  ONE row (``id = 1``): the admin "Vision safety check" switch
                     (absent row = OFF). A finding of that check is a
                     ``layer_review_items`` row with layer ``VISION_CHECK``.

The DDL targets PostgreSQL (the Vault host's instance). The in-memory dev backend
in the client mirrors these shapes without a database.

Column note
-----------
The audit "timestamp" is the SQL column ``ts`` (``timestamp`` is a type name in
PostgreSQL; ``ts`` avoids the ambiguity). It is surfaced as ``timestamp`` on
:class:`AuditLogEntry` and in the client's dict results, per the design's naming.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


class Action:
    """Canonical policy actions (stored as TEXT; not a DB enum for flexibility)."""

    BLOCK = "BLOCK"        # fail closed (Layer 2/3 posture)
    TOKENIZE = "TOKENIZE"  # replace with a <PII:TYPE:HASH> token (Layer 1 default)
    MASK = "MASK"          # one-way, non-reversible masking (e.g. "Ali" -> "A**")
    REDACT = "REDACT"      # burn-in redaction on documents/images
    FLAG = "FLAG"          # allow but record for review
    ALLOW = "ALLOW"        # explicitly permit (e.g. an allowlisted value)
    # IMAGE actions (``rules.image_action``). A page image is pixels, so it can carry
    # an opaque box, a Gaussian blur, or nothing (IGNORE). BLUR and BOX are never text
    # actions: a legacy text BLUR is migrated to MASK (see :func:`migrate_rule_media`).
    BOX = "BOX"    # opaque black box on the page image
    BLUR = "BLUR"  # heavy Gaussian blur on the page image
    # Pass through unredacted. Distinct from ALLOW in intent, not effect: ALLOW is
    # "this specific value is allowlisted", IGNORE is "this whole entity TYPE is not
    # sensitive here" (e.g. CITY, COUNTRY, AGE). Kept separate so the audit log
    # records which of the two decisions was made.
    IGNORE = "IGNORE"

    ALL = (BLOCK, TOKENIZE, MASK, REDACT, FLAG, ALLOW, BLUR, IGNORE, BOX)

    # What an admin may configure per medium. Text covers chat, document
    # text and the review queue; image covers page images.
    TEXT = (BLOCK, MASK, TOKENIZE, IGNORE)
    IMAGE = (BOX, BLUR, IGNORE)


# Types that exist only on a page image (the vision path's visual categories). They
# have no text setting: ``rules.action`` is NULL for them and only ``image_action`` is
# stored. Canonical keys plus every alias ``orchestrator.entity_policy`` folds onto
# them, because a row may have been saved under an alias before canonicalisation and
# this package does not import the orchestrator's taxonomy. A unit test keeps the two
# in step.
VISUAL_ONLY_TYPES = frozenset({
    "FACE", "PHOTO", "SIGNATURE", "BIOMETRIC", "STAMP",
    "FACE_PHOTO", "PORTRAIT", "HEADSHOT", "PHOTOGRAPH",
    "HANDWRITTEN_SIGNATURE", "BIOMETRIC_DATA", "FINGERPRINT", "SEAL",
})

# Legacy single-action values that let the value through; on the image they mean
# "leave it" (IGNORE). Every other legacy value drew a box.
_PASS_THROUGH = frozenset({Action.IGNORE, Action.ALLOW, Action.FLAG})


def migrate_rule_media(
    entity_type: Optional[str], action: Optional[str], image_action: Optional[str]
) -> Tuple[Optional[str], Optional[str]]:
    """Map one stored rule onto the per-medium columns. Idempotent.

    The rule, applied identically by every store:

    * ``action='BLUR'``  -> ``action='MASK'``, ``image_action='BLUR'``;
    * any other action with a NULL ``image_action`` -> ``image_action='BOX'``, except
      a pass-through action (IGNORE, and the legacy ALLOW / FLAG) -> ``'IGNORE'``;
    * a visual-only type keeps its image action and its text action becomes NULL.

    A row that already has an ``image_action`` and a non-BLUR text action is returned
    unchanged, so a second run (and every run after an admin edit) is a no-op.
    Returns ``(action, image_action)``, upper-cased.
    """
    act = (action or "").strip().upper() or None
    img = (image_action or "").strip().upper() or None
    if act == Action.BLUR:
        act, img = Action.MASK, Action.BLUR
    elif img is None and act is not None:
        img = Action.IGNORE if act in _PASS_THROUGH else Action.BOX
    if (entity_type or "").strip().upper() in VISUAL_ONLY_TYPES:
        act = None
    return act, img


# --------------------------------------------------------------------------
# Rows that follow the shipped defaults
# --------------------------------------------------------------------------
# A policy row is written only when an admin saves a type on the console (or by the
# name-entry migration). The save records ``source``:
#
# * ``'default'`` when the saved text and image actions equal the shipped defaults,
#   so the row keeps following the defaults when they change;
# * ``'admin'`` otherwise: an admin's choice, never changed by a migration.
#
# A row saved before the column existed has a NULL source and is treated as an admin
# choice. A type with no row reads the code defaults, so a fresh database (and every
# type nobody saved) gets new defaults without a migration.
RULE_SOURCE_DEFAULT = "default"
RULE_SOURCE_ADMIN = "admin"

# Changed shipped defaults: (entity_type, old text, old image, new text, new image).
# This package does not import the orchestrator's taxonomy; a unit test keeps the new
# values equal to ``orchestrator.entity_policy``.
DEFAULT_ACTION_CHANGES: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("CITY", Action.IGNORE, Action.IGNORE, Action.TOKENIZE, Action.BOX),
    ("STATE", Action.IGNORE, Action.IGNORE, Action.TOKENIZE, Action.BOX),
    ("IP_ADDRESS", Action.TOKENIZE, Action.BOX, Action.MASK, Action.BOX),
    ("MAC_ADDRESS", Action.TOKENIZE, Action.BOX, Action.MASK, Action.BOX),
)


# Types added to the taxonomy after a database was first created, with their shipped
# defaults (entity_type, text action, image action). :meth:`migrate_added_types` gives
# each one a global row with ``source = 'default'`` when it has none; a row that
# exists (an admin's or an earlier run's) is never changed. A unit test keeps the
# values equal to ``orchestrator.entity_policy``.
ADDED_DEFAULT_ROWS: Tuple[Tuple[str, str, str], ...] = (
    ("PATIENT_ID", Action.TOKENIZE, Action.BOX),
)


def migrate_default_row(
    entity_type: Optional[str], action: Optional[str], image_action: Optional[str],
    source: Optional[str],
) -> Optional[Tuple[str, str]]:
    """The new ``(action, image_action)`` for a global row that still follows an old
    default, or None to leave the row alone.

    A row is moved only when its source is ``'default'`` and both actions still hold
    the old defaults. An ``'admin'`` or NULL source, or any other value, is left as
    it is. Idempotent: a moved row holds the new defaults, so a second run moves
    nothing.
    """
    if (source or "").strip().lower() != RULE_SOURCE_DEFAULT:
        return None
    etype = (entity_type or "").strip().upper()
    act = (action or "").strip().upper()
    img = (image_action or "").strip().upper()
    for changed, old_text, old_image, new_text, new_image in DEFAULT_ACTION_CHANGES:
        if etype == changed and (act, img) == (old_text, old_image):
            return new_text, new_image
    return None


# --------------------------------------------------------------------------
# One NAME entry (first / middle / last name rows folded into it)
# --------------------------------------------------------------------------
# The orchestrator normalizes every person-name label to NAME
# (``orchestrator.entity_policy.TYPE_ALIASES``). These are the keys a row could have
# been saved under before that: the three retired rows plus the aliases that used to
# reach them. This package does not import the orchestrator's taxonomy; a unit test
# keeps the two lists in step.
NAME_TYPE = "NAME"
RETIRED_NAME_PARTS: Tuple[str, ...] = ("FIRST_NAME", "MIDDLE_NAME", "LAST_NAME")
RETIRED_NAME_TYPES: Tuple[str, ...] = RETIRED_NAME_PARTS + (
    "GIVEN_NAME", "FORENAME", "SURNAME", "FAMILY_NAME",
)

# Strictness used to seed NAME from the retired rows when it has no row of its own.
# Text: BLOCK > MASK > TOKENIZE > IGNORE (legacy REDACT ranks with BLOCK, FLAG and
# ALLOW with IGNORE). Image: BOX > BLUR > IGNORE. An unknown value ranks lowest.
_TEXT_RANK = {Action.BLOCK: 4, Action.REDACT: 4, Action.MASK: 3, Action.TOKENIZE: 2,
              Action.IGNORE: 1, Action.FLAG: 1, Action.ALLOW: 1}
_IMAGE_RANK = {Action.BOX: 3, Action.BLUR: 2, Action.IGNORE: 1}


def _strictest(values: List[Optional[str]], rank: Dict[str, int]) -> Optional[str]:
    best: Optional[str] = None
    for value in values:
        if value is not None and (best is None or rank.get(value, 0) > rank.get(best, 0)):
            best = value
    return best


def name_row_from_parts(parts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The NAME rule to create from retired name-part rows when NAME has none.

    Each medium takes the strictest value across the parts (text: BLOCK > MASK >
    TOKENIZE > IGNORE; image: BOX > BLUR > IGNORE), after mapping each part with
    :func:`migrate_rule_media`. Only ENABLED parts are ranked, because a disabled row
    enforced nothing; if every part is disabled, all are ranked and NAME is created
    disabled. The confidence threshold is the lowest one set (it catches the most),
    and verify-with-Gemma is on if any ranked part had it on.
    """
    enabled = [p for p in parts if p.get("enabled", True)]
    ranked = enabled or list(parts)
    media = [migrate_rule_media(NAME_TYPE, p.get("action"), p.get("image_action"))
             for p in ranked]
    thresholds = [float(p["threshold"]) for p in ranked if p.get("threshold") is not None]
    return {
        "entity_type": NAME_TYPE,
        "action": _strictest([m[0] for m in media], _TEXT_RANK) or Action.TOKENIZE,
        "image_action": _strictest([m[1] for m in media], _IMAGE_RANK) or Action.BOX,
        "enabled": bool(enabled),
        "threshold": min(thresholds) if thresholds else None,
        "verify_with_gemma": any(bool(p.get("verify_with_gemma")) for p in ranked),
    }


# --------------------------------------------------------------------------
# Row types
# --------------------------------------------------------------------------
@dataclass
class Rule:
    """A detection policy for an entity type (optionally per department)."""

    entity_type: str
    threshold: Optional[float] = None
    # The TEXT action (chat, document text, review queue). None for a visual-only type.
    action: Optional[str] = Action.TOKENIZE
    department: Optional[str] = None
    enabled: bool = True
    # The IMAGE action (page images): BOX, BLUR or IGNORE. None only on a row that
    # predates the column; :func:`migrate_rule_media` fills it in.
    image_action: Optional[str] = None
    # When True, a detected span of this type is ALSO sent to Gemma 4 E2B for a
    # second-opinion confirmation before its action is applied; spans Gemma rejects
    # are treated as false positives and allowed through (see the /chat pipeline).
    verify_with_gemma: bool = False
    created_at: Optional[datetime] = None
    id: Optional[int] = None
    # Who set the row's actions: ``'default'`` (both equal the shipped defaults when
    # saved) or ``'admin'``. NULL on a row saved before the column existed, which is
    # treated as an admin choice. See :func:`migrate_default_row`.
    source: Optional[str] = None


@dataclass
class WhitelistEntry:
    """A known non-PII value that would otherwise look like PII."""

    text: str
    type: Optional[str] = None
    reason: Optional[str] = None
    created_by: Optional[str] = None
    created_at: Optional[datetime] = None
    id: Optional[int] = None
    # A disabled entry stays listed under its entity row but Layer 1 ignores it.
    enabled: bool = True


@dataclass
class AuditLogEntry:
    """One detection decision. ``entities`` is a PII-safe summary by default."""

    request_id: str
    entities: List[Dict[str, Any]] = field(default_factory=list)
    action: Optional[str] = None
    layer: Optional[int] = None
    score: Optional[float] = None
    reason: Optional[str] = None
    timestamp: Optional[datetime] = None
    id: Optional[int] = None


@dataclass
class FeedbackRule:
    """A rule auto-generated from a later-layer catch (e.g. Layer 3)."""

    entity_type: str
    pattern: str
    action: str = Action.BLOCK
    source_layer: Optional[int] = None
    hit_count: int = 1
    enabled: bool = True
    created_at: Optional[datetime] = None
    id: Optional[int] = None


# Where the description of an admin term (a custom pattern or a type alias) came
# from. ``default``: none stored, the type's default text applies (also every row
# saved before the columns existed, which hold NULL). ``suggested``: proposed by the
# in-zone model and not yet accepted, so the system prompt does not use it.
# ``admin``: written or accepted by an admin; the system prompt uses it.
DESCRIPTION_DEFAULT = "default"
DESCRIPTION_SUGGESTED = "suggested"
DESCRIPTION_ADMIN = "admin"
DESCRIPTION_SOURCES = (DESCRIPTION_DEFAULT, DESCRIPTION_SUGGESTED, DESCRIPTION_ADMIN)


@dataclass
class CustomPattern:
    """An additional regex pattern, optionally scoped to a department."""

    entity_type: str
    pattern: str
    # Not used for enforcement: the entity type's own row decides what happens to a
    # match. New patterns store NULL; older rows may hold a value, which is ignored.
    action: Optional[str] = None
    department: Optional[str] = None
    name: Optional[str] = None
    enabled: bool = True
    created_at: Optional[datetime] = None
    id: Optional[int] = None
    # Who added it and from where ("review item #12, Layer 2 OUTPUT", "manual").
    created_by: Optional[str] = None
    source: Optional[str] = None
    # What a token minted from a match means to the model (DESCRIPTION_SOURCES).
    description: Optional[str] = None
    description_source: Optional[str] = None


@dataclass
class ReviewItem:
    """An entity a later layer caught that Layer 1 did not (see the module doc)."""

    layer: str                       # REVIEW_LAYERS
    source: str                      # REVIEW_SOURCES
    entity_type: str
    matched_text: Optional[str] = None
    context_excerpt: Optional[str] = None
    session_id: Optional[str] = None
    user_sub: Optional[str] = None
    status: str = "pending"          # REVIEW_STATUSES
    decided_by: Optional[str] = None
    decided_at: Optional[datetime] = None
    rule_ref: Optional[str] = None
    created_at: Optional[datetime] = None
    id: Optional[int] = None


# VISION_CHECK: the optional vision safety check on a redacted upload page.
# VISION: a picture the vision model classified as personal data and that was redacted
# (the excerpt holds its masked description).
# L1_CHECK: an upload text span the low-confidence checker cleared as not PII.
REVIEW_LAYERS = ("L2", "L3", "VISION_CHECK", "VISION", "L1_CHECK")
# INPUT / OUTPUT: the side of a /chat call. UPLOAD: an upload's tokenized text.
# UPLOAD_IMAGE: an upload's redacted page image.
REVIEW_SOURCES = ("INPUT", "OUTPUT", "UPLOAD", "UPLOAD_IMAGE")
REVIEW_STATUSES = ("pending", "pattern_created", "allowlisted", "dismissed")


# --------------------------------------------------------------------------
# DDL (PostgreSQL)
# --------------------------------------------------------------------------
CREATE_RULES = """
CREATE TABLE IF NOT EXISTS rules (
    id                BIGSERIAL PRIMARY KEY,
    entity_type       TEXT NOT NULL,
    threshold         REAL,
    action            TEXT DEFAULT 'TOKENIZE',
    department        TEXT,
    enabled           BOOLEAN NOT NULL DEFAULT TRUE,
    verify_with_gemma BOOLEAN NOT NULL DEFAULT FALSE,
    image_action      TEXT,
    source            TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

# Additive migration for deployments whose ``rules`` table predates the
# verify-with-Gemma flag. ADD COLUMN IF NOT EXISTS is a no-op once the column is
# present (and harmless right after CREATE TABLE for a fresh database).
ALTER_RULES_ADD_VERIFY = """
ALTER TABLE rules ADD COLUMN IF NOT EXISTS verify_with_gemma BOOLEAN NOT NULL DEFAULT FALSE;
"""

# One action per medium. ``action`` stays the TEXT action and becomes
# nullable (a visual-only type has no text setting); ``image_action`` is the IMAGE
# action. Both statements are no-ops once applied, and harmless right after CREATE
# TABLE on a fresh database. Existing rows are mapped by ``migrate_rule_media``,
# which the client runs after this DDL.
ALTER_RULES_ADD_IMAGE_ACTION = """
ALTER TABLE rules ADD COLUMN IF NOT EXISTS image_action TEXT;
"""

ALTER_RULES_ACTION_NULLABLE = """
ALTER TABLE rules ALTER COLUMN action DROP NOT NULL;
"""

# Who set a row's actions ('default' | 'admin'; NULL = saved before the column, read as
# 'admin'). A no-op once applied, and harmless right after CREATE TABLE.
ALTER_RULES_ADD_SOURCE = """
ALTER TABLE rules ADD COLUMN IF NOT EXISTS source TEXT;
"""

# One policy per (entity_type, department); COALESCE folds the global (NULL)
# scope into the uniqueness so upserts of a global threshold are well defined.
CREATE_RULES_INDEX = """
CREATE UNIQUE INDEX IF NOT EXISTS rules_type_dept_uniq
    ON rules (entity_type, COALESCE(department, ''));
"""

CREATE_WHITELIST = """
CREATE TABLE IF NOT EXISTS whitelist (
    id         BIGSERIAL PRIMARY KEY,
    text       TEXT NOT NULL,
    type       TEXT,
    reason     TEXT,
    created_by TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

CREATE_WHITELIST_INDEX = """
CREATE INDEX IF NOT EXISTS whitelist_text_idx ON whitelist (lower(text));
"""

CREATE_AUDIT_LOG = """
CREATE TABLE IF NOT EXISTS audit_log (
    id         BIGSERIAL PRIMARY KEY,
    request_id TEXT NOT NULL,
    ts         TIMESTAMPTZ NOT NULL DEFAULT now(),
    entities   JSONB NOT NULL DEFAULT '[]'::jsonb,
    action     TEXT,
    layer      INTEGER,
    score      REAL,
    reason     TEXT
);
"""

CREATE_AUDIT_LOG_INDEXES = """
CREATE INDEX IF NOT EXISTS audit_log_request_idx ON audit_log (request_id);
CREATE INDEX IF NOT EXISTS audit_log_ts_idx ON audit_log (ts DESC);
"""

CREATE_FEEDBACK_RULES = """
CREATE TABLE IF NOT EXISTS feedback_rules (
    id           BIGSERIAL PRIMARY KEY,
    entity_type  TEXT NOT NULL,
    pattern      TEXT NOT NULL,
    action       TEXT NOT NULL DEFAULT 'BLOCK',
    source_layer INTEGER,
    hit_count    INTEGER NOT NULL DEFAULT 1,
    enabled      BOOLEAN NOT NULL DEFAULT TRUE,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

# De-duplicate identical learned rules; re-catches bump hit_count instead.
CREATE_FEEDBACK_RULES_INDEX = """
CREATE UNIQUE INDEX IF NOT EXISTS feedback_rules_uniq
    ON feedback_rules (entity_type, pattern);
"""

CREATE_CUSTOM_PATTERNS = """
CREATE TABLE IF NOT EXISTS custom_patterns (
    id          BIGSERIAL PRIMARY KEY,
    name        TEXT,
    entity_type TEXT NOT NULL,
    pattern     TEXT NOT NULL,
    action      TEXT NOT NULL DEFAULT 'BLOCK',
    department  TEXT,
    enabled     BOOLEAN NOT NULL DEFAULT TRUE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

CREATE_CUSTOM_PATTERNS_INDEX = """
CREATE INDEX IF NOT EXISTS custom_patterns_dept_idx
    ON custom_patterns (COALESCE(department, ''));
"""

CREATE_LAYER_REVIEW_ITEMS = """
CREATE TABLE IF NOT EXISTS layer_review_items (
    id              BIGSERIAL PRIMARY KEY,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    layer           TEXT NOT NULL CHECK (layer IN ('L2', 'L3', 'VISION_CHECK', 'VISION',
                                                   'L1_CHECK')),
    session_id      TEXT,
    user_sub        TEXT,
    source          TEXT NOT NULL CHECK (source IN ('INPUT', 'OUTPUT', 'UPLOAD',
                                                     'UPLOAD_IMAGE')),
    entity_type     TEXT NOT NULL,
    matched_text    TEXT,
    context_excerpt TEXT,
    status          TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'pattern_created', 'allowlisted', 'dismissed')),
    decided_by      TEXT,
    decided_at      TIMESTAMPTZ,
    rule_ref        TEXT
);
"""

# Dropping and re-adding the layer and source CHECKs under PostgreSQL's default names
# converges a fresh table and an existing one to the same sets, and a second run
# changes nothing.
ALTER_LAYER_REVIEW_ITEMS_LAYERS = """
ALTER TABLE layer_review_items DROP CONSTRAINT IF EXISTS layer_review_items_layer_check;
ALTER TABLE layer_review_items ADD CONSTRAINT layer_review_items_layer_check
    CHECK (layer IN ('L2', 'L3', 'VISION_CHECK', 'VISION', 'L1_CHECK'));
ALTER TABLE layer_review_items DROP CONSTRAINT IF EXISTS layer_review_items_source_check;
ALTER TABLE layer_review_items ADD CONSTRAINT layer_review_items_source_check
    CHECK (source IN ('INPUT', 'OUTPUT', 'UPLOAD', 'UPLOAD_IMAGE'));
"""

CREATE_LAYER_REVIEW_ITEMS_INDEXES = """
CREATE INDEX IF NOT EXISTS layer_review_items_status_idx
    ON layer_review_items (status, created_at DESC);
CREATE INDEX IF NOT EXISTS layer_review_items_created_idx
    ON layer_review_items (created_at);
"""

# Single-row table: the admin console's email-alert setting. ``id`` is pinned to 1 by
# the CHECK, so an upsert on ``id`` is the only way to write it. ``recipients`` is a
# JSON array of admin contact addresses (validated by the Backend before insert).
CREATE_ALERT_SETTINGS = """
CREATE TABLE IF NOT EXISTS alert_settings (
    id            SMALLINT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    email_enabled BOOLEAN NOT NULL DEFAULT FALSE,
    recipients    JSONB NOT NULL DEFAULT '[]'::jsonb,
    updated_by    TEXT,
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

# Result cache (blog Step 8, orchestrator/result_cache.py). ``cache_key`` is a hex
# HMAC-SHA256 that already contains the user subject and the cache version; the
# value columns never hold raw text (spans / the tokenized reply only).
CREATE_DETECTION_CACHE = """
CREATE TABLE IF NOT EXISTS detection_cache (
    cache_key   TEXT PRIMARY KEY,
    spans       JSONB NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at  TIMESTAMPTZ NOT NULL
);
"""

CREATE_DETECTION_CACHE_INDEX = """
CREATE INDEX IF NOT EXISTS detection_cache_expires_idx ON detection_cache (expires_at);
"""

CREATE_RESPONSE_CACHE = """
CREATE TABLE IF NOT EXISTS response_cache (
    cache_key   TEXT PRIMARY KEY,
    response    TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at  TIMESTAMPTZ NOT NULL
);
"""

CREATE_RESPONSE_CACHE_INDEX = """
CREATE INDEX IF NOT EXISTS response_cache_expires_idx ON response_cache (expires_at);
"""

CREATE_CACHE_SETTINGS = """
CREATE TABLE IF NOT EXISTS cache_settings (
    id          SMALLINT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    enabled     BOOLEAN NOT NULL DEFAULT TRUE,
    version     BIGINT NOT NULL DEFAULT 0,
    updated_by  TEXT,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

# Single-row table: the admin "Vision safety check" switch (absent row = OFF). When on,
# every redacted upload page is shown to the vision model before it is published.
CREATE_VISION_SETTINGS = """
CREATE TABLE IF NOT EXISTS vision_settings (
    id            SMALLINT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    safety_check  BOOLEAN NOT NULL DEFAULT FALSE,
    updated_by    TEXT,
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

# Rules listed under their entity row, each with an on/off switch.
# ``custom_patterns`` has had ``enabled`` since it was created; the ADD COLUMN is a
# no-op there and covers a table that predates it. ``action`` becomes nullable
# because a pattern's own action was never enforced (the type's row decides).
ALTER_RULE_SOURCES = """
ALTER TABLE whitelist ADD COLUMN IF NOT EXISTS enabled BOOLEAN NOT NULL DEFAULT TRUE;
ALTER TABLE custom_patterns ADD COLUMN IF NOT EXISTS enabled BOOLEAN NOT NULL DEFAULT TRUE;
ALTER TABLE custom_patterns ADD COLUMN IF NOT EXISTS created_by TEXT;
ALTER TABLE custom_patterns ADD COLUMN IF NOT EXISTS source TEXT;
ALTER TABLE custom_patterns ALTER COLUMN action DROP NOT NULL;
"""

# Labels a detector, the VLM, the guardrail or Layer 3 reported that map to no entity
# row (they fell to the unknown-type default). The label only: never a matched value.
CREATE_UNMAPPED_LABELS = """
CREATE TABLE IF NOT EXISTS unmapped_labels (
    label       TEXT NOT NULL,
    source      TEXT NOT NULL,
    first_seen  TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen   TIMESTAMPTZ NOT NULL DEFAULT now(),
    seen_count  BIGINT NOT NULL DEFAULT 1,
    PRIMARY KEY (label, source)
);
"""

# Admin-added aliases: an unmapped label filed under an existing entity row. Used by
# ``orchestrator.entity_policy.normalize_type`` after the built-in aliases.
CREATE_TYPE_ALIASES = """
CREATE TABLE IF NOT EXISTS type_aliases (
    label       TEXT PRIMARY KEY,
    entity_type TEXT NOT NULL,
    created_by  TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

# Admin changes to the editable word lists of Layers 1 and 2 (orchestrator.word_lists).
# The default words are in the code; a row is a default turned off (enabled false) or
# an added word. Resetting a list deletes its rows.
CREATE_WORD_LIST_ENTRIES = """
CREATE TABLE IF NOT EXISTS word_list_entries (
    list_name   TEXT NOT NULL,
    word        TEXT NOT NULL,
    enabled     BOOLEAN NOT NULL,
    created_by  TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (list_name, word)
);
"""

# The description of an admin term and where it came from (DESCRIPTION_SOURCES).
# Existing rows keep NULL in both, which reads as the default text of their type.
ALTER_TERM_DESCRIPTIONS = """
ALTER TABLE custom_patterns ADD COLUMN IF NOT EXISTS description TEXT;
ALTER TABLE custom_patterns ADD COLUMN IF NOT EXISTS description_source TEXT;
ALTER TABLE type_aliases ADD COLUMN IF NOT EXISTS description TEXT;
ALTER TABLE type_aliases ADD COLUMN IF NOT EXISTS description_source TEXT;
"""

# ==========================================================================
# Stage 1 — BASIC tables (NO pgvector). These MUST always be creatable so policy
# persistence (rules/whitelist/audit_log/...) never depends on the optional
# pgvector extension. Ordered so each table is followed by its indexes.
# ==========================================================================
BASIC_DDL: List[str] = [
    CREATE_RULES,
    CREATE_RULES_INDEX,
    ALTER_RULES_ADD_VERIFY,
    ALTER_RULES_ADD_IMAGE_ACTION,
    ALTER_RULES_ACTION_NULLABLE,
    ALTER_RULES_ADD_SOURCE,
    CREATE_WHITELIST,
    CREATE_WHITELIST_INDEX,
    CREATE_AUDIT_LOG,
    CREATE_AUDIT_LOG_INDEXES,
    CREATE_FEEDBACK_RULES,
    CREATE_FEEDBACK_RULES_INDEX,
    CREATE_CUSTOM_PATTERNS,
    CREATE_CUSTOM_PATTERNS_INDEX,
    CREATE_LAYER_REVIEW_ITEMS,
    CREATE_LAYER_REVIEW_ITEMS_INDEXES,
    ALTER_LAYER_REVIEW_ITEMS_LAYERS,
    CREATE_ALERT_SETTINGS,
    CREATE_DETECTION_CACHE,
    CREATE_DETECTION_CACHE_INDEX,
    CREATE_RESPONSE_CACHE,
    CREATE_RESPONSE_CACHE_INDEX,
    CREATE_CACHE_SETTINGS,
    CREATE_VISION_SETTINGS,
    ALTER_RULE_SOURCES,
    CREATE_UNMAPPED_LABELS,
    CREATE_TYPE_ALIASES,
    ALTER_TERM_DESCRIPTIONS,
    CREATE_WORD_LIST_ENTRIES,
]

# Backwards-compatible alias: ``ALL_DDL`` historically meant "the basic tables".
# It deliberately does NOT include the stage 2 (pgvector) DDL below, so callers
# that run this as one script -- e.g. the deploy-time psql step with
# ON_ERROR_STOP=1 -- never fail because pgvector is missing.
ALL_DDL: List[str] = BASIC_DDL

TABLES = ("rules", "whitelist", "audit_log", "feedback_rules", "custom_patterns",
          "layer_review_items", "alert_settings", "detection_cache", "response_cache",
          "cache_settings", "vision_settings", "unmapped_labels", "type_aliases",
          "word_list_entries")

# ==========================================================================
# Stage 2 — VECTOR table (needs the pgvector extension). Created ONLY when the
# ``vector`` extension is available; a failure here (extension not installed,
# insufficient privilege) MUST be caught by the caller and MUST NOT abort the
# stage 1 basic tables above. Kept out of ALL_DDL / create_all_sql() on purpose.
#
# Note: this ``semantic_rules`` table is the pgvector-dependent portion of the
# policy schema. The live RAG/semantic matcher persists its vectors in the
# Vector DB's ``rag_semantic_rules`` table (see vectordb/client.py); this table
# is created here so the policy DB's own schema init is explicitly two-phased and
# resilient to a missing pgvector, per the deployment's fail-soft posture.
# ==========================================================================

# 768 dims == nomic-embed-text, the embedding model used by the semantic engine.
DEFAULT_SEMANTIC_RULES_DIM = 768

# Enabling the extension is a separate, best-effort statement so its failure can
# be isolated (its own transaction) from the table creation and from stage 1.
CREATE_EXTENSION_VECTOR = "CREATE EXTENSION IF NOT EXISTS vector;"

VECTOR_TABLES = ("semantic_rules",)


def create_semantic_rules_sql(dim: int = DEFAULT_SEMANTIC_RULES_DIM) -> str:
    """DDL for the pgvector-backed ``semantic_rules`` table.

    ``dim`` is coerced to ``int`` before being interpolated into the ``vector(N)``
    column width, so no untrusted string is ever placed into the DDL text.
    """
    width = int(dim)
    if width <= 0:
        raise ValueError(f"semantic_rules vector dim must be positive, got {dim!r}")
    return (
        "CREATE TABLE IF NOT EXISTS semantic_rules (\n"
        "    rule_id      TEXT PRIMARY KEY,\n"
        "    example_text TEXT NOT NULL,\n"
        "    action       TEXT NOT NULL DEFAULT 'BLOCK',\n"
        "    description  TEXT NOT NULL DEFAULT '',\n"
        f"    embedding    vector({width}) NOT NULL,\n"
        "    metadata     JSONB NOT NULL DEFAULT '{}'::jsonb,\n"
        "    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()\n"
        ");"
    )


def basic_ddl_statements() -> List[str]:
    """Stage 1 DDL split into individual, idempotent statements.

    Executing one statement at a time (each in its own transaction) lets the
    client keep going if a single statement fails, instead of one failure rolling
    back every basic table. Each statement is ``... IF NOT EXISTS``, so re-runs
    are no-ops.
    """
    statements: List[str] = []
    for chunk in BASIC_DDL:
        for part in chunk.split(";"):
            part = part.strip()
            if part:
                statements.append(part + ";")
    return statements


def vector_ddl_statements(dim: int = DEFAULT_SEMANTIC_RULES_DIM) -> List[str]:
    """Stage 2 DDL (extension + vector table), split into individual statements."""
    return [CREATE_EXTENSION_VECTOR, create_semantic_rules_sql(dim)]


def create_all_sql() -> str:
    """Return the stage 1 (basic, pgvector-free) DDL as a single script.

    This is what ``RulesDBClient.ensure_schema`` runs for the basic tables and
    what the deploy-time psql step executes. It intentionally excludes the stage 2
    vector DDL so a missing pgvector never aborts the basic-table creation.
    """
    return "\n".join(statement.strip() for statement in BASIC_DDL)
