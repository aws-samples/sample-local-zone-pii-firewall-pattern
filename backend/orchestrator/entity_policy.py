# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Canonical PII entity taxonomy and per-type redaction policy.

Why this module exists
----------------------
Several sources name entity types, and they do not agree:

===========================================  =====  ===============================
Source                                       Types  Role
===========================================  =====  ===============================
``scripts/deploy.py`` ``GLINER_LABELS``      14     what the GLiNER host emits
``orchestrator/app.py`` ``_POLICY_TAXONOMY`` 11     what the admin console showed
``redactor/redact.py`` ``_BLUR_TYPES``        5     visual types from the VLM path
===========================================  =====  ===============================

A policy lookup keyed on the RAW detected type string would miss a row whose key no
detector emits: the detectors emit ``INTERNATIONAL_BANK_ACCOUNT_NUMBER``,
``CREDIT_DEBIT_CARD_NUMBER`` and ``TR_TAX_ID`` for the console's ``IBAN``,
``CREDIT_CARD`` and ``VERGI_KIMLIK`` rows. :func:`normalize_type` folds every detected
type to a canonical key through :data:`TYPE_ALIASES` before any policy lookup, so a
policy binds no matter which detector produced the span.

GLiNER is zero-shot
-------------------
``urchade/gliner_multi_pii-v1`` has no fixed label set -- labels are passed per
request (``predict_entities(text, labels, threshold)``). So the taxonomy below is a
DECISION, not a property of the model discovered from its config. Every canonical type
here is backed by a label some detector actually emits or is asked for; see
``GLINER_LABELS`` in ``scripts/deploy.py``, which is extended to match.

Two media, one setting each
---------------------------
Every entity type has one setting per MEDIUM, and each medium offers only the actions
that mean something there:

* **Text** (``/chat``, document text, the review queue): ``BLOCK``, ``MASK``,
  ``TOKENIZE`` (shown as "Pseudonymize") and ``IGNORE``. Stored in ``rules.action``.
  Blur is not a text action: a first-letter name mask (``O****``) makes Bedrock
  Guardrails flag the model's reply as a NAME.
* **Image** (page images, ``redactor.redact``): ``BOX`` (shown as "Black box"),
  ``BLUR`` and ``IGNORE``. Stored in ``rules.image_action``. The image is pixels, so
  these are the only things that can be drawn.

The visual-only types (:data:`VISUAL_ONLY_TYPES`) have an image setting and no text
setting. :func:`image_treatment` maps an image action onto what the redactor draws.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------
# TEXT vocabulary (the console's lower-case names; Rules DB values in app.py)
# --------------------------------------------------------------------------
BLOCK = "block"                # /chat: request rejected; document text: irreversible mask
MASK = "mask"                  # irreversible mask, structure preserved (names: "*****")
PSEUDONYMIZE = "pseudonymize"  # reversible <PII:TYPE:HASH> HMAC token (DB: TOKENIZE)
IGNORE = "ignore"              # pass through unredacted

TEXT_POLICIES: Tuple[str, ...] = (BLOCK, MASK, PSEUDONYMIZE, IGNORE)
# Legacy name: the console's text vocabulary. Blur is not in it.
POLICIES: Tuple[str, ...] = TEXT_POLICIES

# An unrecognised entity type gets this text policy at the taxonomy level. Fail safe.
# (``/chat`` deliberately uses TOKENIZE for unknown types; see ``app._resolve_action``.)
DEFAULT_POLICY = BLOCK

# --------------------------------------------------------------------------
# IMAGE vocabulary (Rules DB values, stored in ``rules.image_action``)
# --------------------------------------------------------------------------
IMAGE_BOX = "BOX"        # opaque black box (console label "Black box")
IMAGE_BLUR = "BLUR"      # heavy Gaussian blur
IMAGE_IGNORE = "IGNORE"  # leave the pixels alone

IMAGE_ACTIONS: Tuple[str, ...] = (IMAGE_BOX, IMAGE_BLUR, IMAGE_IGNORE)

# An unrecognised entity type is covered opaquely on the page.
DEFAULT_IMAGE_ACTION = IMAGE_BOX

# What the redactor draws for each image action (``redactor.redact`` treatments).
_IMAGE_BOX = "box"
_IMAGE_BLUR = "blur"
_IMAGE_SKIP = "skip"

_IMAGE_TREATMENT: Dict[str, str] = {
    IMAGE_BOX: _IMAGE_BOX,
    IMAGE_BLUR: _IMAGE_BLUR,
    IMAGE_IGNORE: _IMAGE_SKIP,
    # A disabled row resolves to ALLOW: enforcement off, nothing drawn.
    "ALLOW": _IMAGE_SKIP,
}

# The text policies, keyed by themselves (a value outside the text vocabulary,
# including a stray "blur", fails safe to BLOCK).
_TEXT_TREATMENT: Dict[str, str] = {p: p for p in TEXT_POLICIES}


def image_treatment(image_action: Optional[str]) -> str:
    """``"box"``, ``"blur"`` or ``"skip"`` for an image action (unknown -> ``"box"``)."""
    return _IMAGE_TREATMENT.get((image_action or "").strip().upper(), _IMAGE_BOX)


def text_treatment(policy: Optional[str]) -> str:
    """The text policy to apply (anything outside the text vocabulary -> ``block``)."""
    return _TEXT_TREATMENT.get((policy or "").strip().lower(), BLOCK)


# --------------------------------------------------------------------------
# Canonical taxonomy: (canonical_type, display_label, category, default_policy)
# --------------------------------------------------------------------------
# Ordered by category, and the category order here is the order the admin console
# renders its groups in. The last field is the default TEXT policy; it is None for the
# visual-only types, which have no text setting. Default IMAGE actions are derived
# below (:data:`DEFAULT_IMAGE_ACTIONS`).
TAXONOMY: Tuple[Tuple[str, str, str, Optional[str]], ...] = (
    # -- Personal identity -------------------------------------------------
    ("NAME",            "Name (Person)",        "Personal Identity", PSEUDONYMIZE),
    ("USERNAME",        "Username",             "Personal Identity", PSEUDONYMIZE),
    ("DATE_OF_BIRTH",   "Date of Birth",        "Personal Identity", PSEUDONYMIZE),
    ("STUDENT_ID",      "Student Number",       "Personal Identity", PSEUDONYMIZE),
    ("AGE",             "Age",                  "Personal Identity", IGNORE),
    ("GENDER",          "Gender",               "Personal Identity", IGNORE),
    # -- National identifiers ----------------------------------------------
    ("TC_KIMLIK",       "TC Kimlik No",         "National IDs",      BLOCK),
    ("NATIONAL_ID",     "National ID",          "National IDs",      BLOCK),
    ("SSN",             "Social Security No",   "National IDs",      BLOCK),
    ("PASSPORT_NUMBER", "Passport Number",      "National IDs",      BLOCK),
    ("DRIVER_ID",       "Driver Licence",       "National IDs",      BLOCK),
    ("TR_TAX_ID",       "Vergi Kimlik No",      "National IDs",      BLOCK),
    # -- Contact -----------------------------------------------------------
    ("EMAIL",           "Email",                "Contact",           PSEUDONYMIZE),
    ("PHONE",           "Phone",                "Contact",           PSEUDONYMIZE),
    ("ADDRESS",         "Address",              "Contact",           PSEUDONYMIZE),
    ("STREET_ADDRESS",  "Street Address",       "Contact",           PSEUDONYMIZE),
    ("ZIP_CODE",        "Postal / ZIP Code",    "Contact",           PSEUDONYMIZE),
    # CITY and STATE are pseudonymized: the guardrail's ADDRESS type matches them
    # (see GUARDRAIL_ALSO_MATCHES), so a raw city would be blocked at Layer 2.
    ("CITY",            "City",                 "Contact",           PSEUDONYMIZE),
    ("STATE",           "State / Province",     "Contact",           PSEUDONYMIZE),
    ("COUNTRY",         "Country",              "Contact",           IGNORE),
    ("URL",             "URL",                  "Contact",           IGNORE),
    # -- Financial ---------------------------------------------------------
    ("IBAN",            "IBAN",                 "Financial",         BLOCK),
    ("CREDIT_CARD",     "Credit / Debit Card",  "Financial",         BLOCK),
    ("CREDIT_CARD_CVV", "Card CVV",             "Financial",         BLOCK),
    ("CREDIT_CARD_EXPIRY", "Card Expiry",       "Financial",         BLOCK),
    ("BANK_ACCOUNT",    "Bank Account No",      "Financial",         BLOCK),
    ("SWIFT_CODE",      "SWIFT / BIC Code",     "Financial",         BLOCK),
    # -- Credentials -------------------------------------------------------
    ("PASSWORD",        "Password",             "Credentials",       BLOCK),
    ("PIN",             "PIN",                  "Credentials",       BLOCK),
    # -- Device / network --------------------------------------------------
    # Masked, not pseudonymized: Bedrock Guardrails read any opaque string after an
    # IP or MAC field label as the address itself, so a <PII:MAC_ADDRESS:...> token
    # is blocked at Layer 2 in nearly every context, while "**:**:**:**:**:**" is not.
    ("IP_ADDRESS",      "IP Address",           "Device & Network",  MASK),
    ("MAC_ADDRESS",     "MAC Address",          "Device & Network",  MASK),
    # A phone's IMEI (orchestrator/layer1_patterns.py). No guardrail type reads it.
    ("DEVICE_ID",       "Device ID (IMEI)",     "Device & Network",  PSEUDONYMIZE),
    # -- Vehicle -----------------------------------------------------------
    ("LICENSE_PLATE",   "Licence Plate",        "Vehicle",           PSEUDONYMIZE),
    ("VEHICLE_ID",      "Vehicle ID (VIN)",     "Vehicle",           PSEUDONYMIZE),
    # -- Biometric / visual (the vision path's categories) -----------------
    ("FACE",            "Face",                 "Biometric & Visual", None),
    ("PHOTO",           "Photograph / Portrait", "Biometric & Visual", None),
    ("SIGNATURE",       "Signature",            "Biometric & Visual", None),
    ("BIOMETRIC",       "Biometric Data",       "Biometric & Visual", None),
    ("STAMP",           "Stamp / Seal",         "Biometric & Visual", None),
    # -- Organisational / health -------------------------------------------
    ("HEALTH_RECORD",   "Health Record (PHI)",  "Health & Org",      BLOCK),
    # The value after a patient / record / case / protocol number label
    # (orchestrator/layer1_patterns.py) and GLiNER's "medical record number".
    ("PATIENT_ID",      "Patient ID / Record No", "Health & Org",    PSEUDONYMIZE),
    ("INSURANCE_ID",    "Insurance Policy No",  "Health & Org",      PSEUDONYMIZE),
    ("ORGANIZATION",    "Organisation",         "Health & Org",      IGNORE),
)

# Quick lookups derived from the taxonomy.
CANONICAL_TYPES: Tuple[str, ...] = tuple(t for t, _, _, _ in TAXONOMY)
LABELS: Dict[str, str] = {t: label for t, label, _, _ in TAXONOMY}
CATEGORIES: Dict[str, str] = {t: cat for t, _, cat, _ in TAXONOMY}
# Default TEXT policy per canonical type (None for a visual-only type). Every
# canonical type is a key, so ``key in DEFAULT_POLICIES`` means "is canonical".
DEFAULT_POLICIES: Dict[str, Optional[str]] = {t: pol for t, _, _, pol in TAXONOMY}
DEFAULT_TEXT_POLICIES = DEFAULT_POLICIES

# Types that exist only on a page image. They have an image setting and no text one.
VISUAL_ONLY_TYPES: Tuple[str, ...] = tuple(t for t, pol in DEFAULT_POLICIES.items()
                                           if pol is None)

# Visual-only types whose default image action is a black box instead of a blur: a
# stamp carries a name or a number that a blur may leave readable.
_BOXED_VISUAL_TYPES = frozenset({"STAMP"})

# Default IMAGE action per canonical type: the visual types blur (STAMP is boxed); a
# type whose text default is IGNORE is left alone; everything else gets a black box
# (HEALTH_RECORD, which a PHI picture is redacted as, included).
DEFAULT_IMAGE_ACTIONS: Dict[str, str] = {
    t: (IMAGE_BOX if t in _BOXED_VISUAL_TYPES
        else IMAGE_BLUR if pol is None else IMAGE_IGNORE if pol == IGNORE else IMAGE_BOX)
    for t, pol in DEFAULT_POLICIES.items()
}

MEDIUM_TEXT = "text"
MEDIUM_IMAGE = "image"


def media_for(entity_type: Optional[str]) -> Tuple[str, ...]:
    """``("text", "image")``, or ``("image",)`` for a visual-only type."""
    if normalize_type(entity_type) in VISUAL_ONLY_TYPES:
        return (MEDIUM_IMAGE,)
    return (MEDIUM_TEXT, MEDIUM_IMAGE)


def is_visual_only(entity_type: Optional[str]) -> bool:
    """True for FACE / PHOTO / SIGNATURE / BIOMETRIC / STAMP (after alias folding)."""
    return normalize_type(entity_type) in VISUAL_ONLY_TYPES

# Category order, de-duplicated while preserving first appearance in TAXONOMY.
CATEGORY_ORDER: Tuple[str, ...] = tuple(
    dict.fromkeys(cat for _, _, cat, _ in TAXONOMY)
)


# --------------------------------------------------------------------------
# Alias map: every raw type a detector can emit -> canonical type
# --------------------------------------------------------------------------
# Sources, in order of how much traffic they carry:
#   * GLINER_LABELS             -- the GLiNER host (Layer 1 text detector), uppercased
#                                  with "_" for spaces
#   * litellm_client prompts     -- the Gemma vision path
#   * SCREAMING_SNAKE names, so policy rows saved against them still bind
#   * redact._BLUR_TYPES        -- visual categories
#   * masker's own alias sets   -- TC_KIMLIK_NO, IBAN_TR, PHONE_TR
#
# Canonical keys are deliberately the SHORT names the console shows (IBAN, not
# INTERNATIONAL_BANK_ACCOUNT_NUMBER).
TYPE_ALIASES: Dict[str, str] = {
    # Person names. Every part of a name is configured under NAME: GLiNER
    # emits "first name" / "middle name" / "last name" next to "person", and the VLM
    # and Layer 3 can name a part too, but there is one policy row for all of them.
    "PERSON": "NAME",
    "PERSON_NAME": "NAME",
    "FULL_NAME": "NAME",
    "FIRST_NAME": "NAME",
    "MIDDLE_NAME": "NAME",
    "LAST_NAME": "NAME",
    "GIVEN_NAME": "NAME",
    "FORENAME": "NAME",
    "SURNAME": "NAME",
    "FAMILY_NAME": "NAME",
    "PATIENT_NAME": "NAME",          # VLM label on medical documents
    # Date of birth (free-form VLM / Layer 3 labels)
    "DOB": "DATE_OF_BIRTH",
    "BIRTH_DATE": "DATE_OF_BIRTH",
    "BIRTHDATE": "DATE_OF_BIRTH",
    # National identifiers
    "TC_KIMLIK_NO": "TC_KIMLIK",
    "TCKN": "TC_KIMLIK",
    "TC_IDENTITY_NUMBER": "TC_KIMLIK",
    "TC_NO": "TC_KIMLIK",
    "TURKISH_IDENTIFICATION_NUMBER": "TC_KIMLIK",
    "TC_KIMLIK_NUMBER": "TC_KIMLIK",   # VLM label
    "TURKISH_TC_KIMLIK": "TC_KIMLIK",  # the guardrail regex name, normalized
    "NATIONAL_ID_NUMBER": "NATIONAL_ID",
    "NATIONAL_IDENTIFIER": "NATIONAL_ID",
    "ID_NUMBER": "NATIONAL_ID",
    "SOCIAL_SECURITY_NUMBER": "SSN",
    "PASSPORT": "PASSPORT_NUMBER",
    "PASSPORT_NO": "PASSPORT_NUMBER",
    "DRIVER_LICENSE": "DRIVER_ID",
    "DRIVERS_LICENSE": "DRIVER_ID",
    "DRIVER_LICENCE": "DRIVER_ID",
    "DRIVER_LICENSE_NUMBER": "DRIVER_ID",
    "DRIVING_LICENCE": "DRIVER_ID",
    # Turkish tax id -- the console called this VERGI_KIMLIK, the detector TR_TAX_ID.
    "VERGI_KIMLIK": "TR_TAX_ID",
    "VERGI_KIMLIK_NO": "TR_TAX_ID",
    "VKN": "TR_TAX_ID",
    "TAX_ID": "TR_TAX_ID",
    "TAX_NUMBER": "TR_TAX_ID",
    "TAX_IDENTIFICATION_NUMBER": "TR_TAX_ID",
    # Contact
    "EMAIL_ADDRESS": "EMAIL",
    "E_MAIL": "EMAIL",
    "PHONE_NUMBER": "PHONE",
    "TELEPHONE": "PHONE",
    "TELEPHONE_NUMBER": "PHONE",
    "MOBILE_NUMBER": "PHONE",
    "TR_PHONE": "PHONE",
    "PHONE_TR": "PHONE",
    # The guardrail regex name, and free-form VLM labels
    "TURKISH_PHONE": "PHONE",
    "MOBILE_PHONE": "PHONE",
    "MOBILE_PHONE_NUMBER": "PHONE",
    "CELL_PHONE": "PHONE",
    "PHONE_NO": "PHONE",
    "POSTAL_ADDRESS": "ADDRESS",
    "HOME_ADDRESS": "ADDRESS",
    "POSTCODE": "ZIP_CODE",
    "POSTAL_CODE": "ZIP_CODE",
    "POST_CODE": "ZIP_CODE",
    "ZIP": "ZIP_CODE",
    "ZIPCODE": "ZIP_CODE",
    "PROVINCE": "STATE",
    "WEBSITE": "URL",
    "WEB_ADDRESS": "URL",
    # Financial
    "INTERNATIONAL_BANK_ACCOUNT_NUMBER": "IBAN",
    "IBAN_TR": "IBAN",
    "IBAN_NUMBER": "IBAN",
    "CREDIT_DEBIT_CARD_NUMBER": "CREDIT_CARD",
    "CREDIT_CARD_NUMBER": "CREDIT_CARD",
    "CARD_NUMBER": "CREDIT_CARD",
    "DEBIT_CARD_NUMBER": "CREDIT_CARD",
    "CREDIT_DEBIT_CARD_CVV": "CREDIT_CARD_CVV",
    "CVV": "CREDIT_CARD_CVV",
    "CVC": "CREDIT_CARD_CVV",
    "CREDIT_DEBIT_CARD_EXPIRY": "CREDIT_CARD_EXPIRY",
    "CARD_EXPIRY": "CREDIT_CARD_EXPIRY",
    "CARD_EXPIRATION_DATE": "CREDIT_CARD_EXPIRY",
    "EXPIRATION_DATE": "CREDIT_CARD_EXPIRY",
    "BANK_ACCOUNT_NUMBER": "BANK_ACCOUNT",
    "ACCOUNT_NUMBER": "BANK_ACCOUNT",
    "SWIFT": "SWIFT_CODE",
    "BIC": "SWIFT_CODE",
    "BIC_CODE": "SWIFT_CODE",
    # Device / network
    "IP": "IP_ADDRESS",
    "IPV4_ADDRESS": "IP_ADDRESS",
    "IPV6_ADDRESS": "IP_ADDRESS",
    "IPV4": "IP_ADDRESS",              # VLM labels
    "IPV6": "IP_ADDRESS",
    # Vehicle
    "VEHICLE_IDENTIFICATION_NUMBER": "VEHICLE_ID",
    "VIN": "VEHICLE_ID",
    "PLATE_NUMBER": "LICENSE_PLATE",
    "LICENCE_PLATE": "LICENSE_PLATE",
    # Biometric / visual
    "PORTRAIT": "PHOTO",
    "HEADSHOT": "PHOTO",
    "PHOTOGRAPH": "PHOTO",
    "FACE_PHOTO": "FACE",
    "HANDWRITTEN_SIGNATURE": "SIGNATURE",
    "BIOMETRIC_DATA": "BIOMETRIC",
    "FINGERPRINT": "BIOMETRIC",
    "SEAL": "STAMP",
    # Health / organisation
    "MEDICAL_RECORD": "HEALTH_RECORD",
    "PHI": "HEALTH_RECORD",
    # Patient and record numbers (GLiNER's "medical record number", VLM labels)
    "MEDICAL_RECORD_NUMBER": "PATIENT_ID",
    "MEDICAL_RECORD_NO": "PATIENT_ID",
    "HEALTH_RECORD_NUMBER": "PATIENT_ID",
    "MRN": "PATIENT_ID",               # VLM label on medical documents
    "PATIENT_NUMBER": "PATIENT_ID",
    "PATIENT_NO": "PATIENT_ID",
    "HASTA_NO": "PATIENT_ID",
    "PROTOKOL_NO": "PATIENT_ID",
    "DOSYA_NO": "PATIENT_ID",
    "ORG": "ORGANIZATION",
    "COMPANY": "ORGANIZATION",
    "EMPLOYER": "ORGANIZATION",
}


# --------------------------------------------------------------------------
# The labels each source can emit (read-only, shown under each entity row)
# --------------------------------------------------------------------------
# Copies, because the Backend cannot read the GLiNER host's env or the CloudFormation
# template at runtime. Unit tests keep them equal to ``scripts/deploy.py``
# ``DEFAULT_GLINER_LABELS``, the guardrail's ``PiiEntitiesConfig`` / ``RegexesConfig``
# in ``infra/pii-firewall-stack.yaml`` and the VLM prompts in ``litellm_client``.
GLINER_LABELS: Tuple[str, ...] = (
    "person", "first name", "last name", "middle name", "username",
    "date of birth", "age", "gender",
    "national id", "turkish identification number", "social security number",
    "passport number", "driver license number", "tax identification number",
    "email", "phone number", "address", "street address", "zip code",
    "city", "state", "country", "url",
    "iban", "credit card number", "cvv", "card expiration date",
    "bank account number", "swift code",
    "password", "pin",
    "ip address", "mac address",
    "license plate", "vehicle identification number",
    "medical record number", "organization",
)
# --------------------------------------------------------------------------
# Layer 2 (Amazon Bedrock Guardrails) <-> Layer 1 canonical types
# --------------------------------------------------------------------------
# Every PII type the stack's guardrail blocks (``PiiEntitiesConfig`` in
# ``infra/pii-firewall-stack.yaml``, every entry Action BLOCK), in template order,
# mapped to the Layer 1 canonical type it corresponds to. A unit test keeps the keys
# equal to the template and enforces the two consistency rules between the layers:
#
# * a type the guardrail blocks never has a Layer 1 text default of Ignore, so
#   Layer 1 redacts it first and the guardrail stays a backstop for what Layer 1
#   misses;
# * a type Layer 1 ignores by default is not matched by the guardrail.
#
# AGE is not a guardrail type: ages and counts ("12 ay") are too ambiguous to block,
# and Layer 1 ignores AGE by default.
# (guardrail type, Layer 1 canonical type), in template order.
_GUARDRAIL_PII_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("NAME", "NAME"),
    ("ADDRESS", "ADDRESS"),
    ("EMAIL", "EMAIL"),
    ("PHONE", "PHONE"),
    ("USERNAME", "USERNAME"),
    ("PASSWORD", "PASSWORD"),
    ("DRIVER_ID", "DRIVER_ID"),
    ("LICENSE_PLATE", "LICENSE_PLATE"),
    ("VEHICLE_IDENTIFICATION_NUMBER", "VEHICLE_ID"),
    ("CREDIT_DEBIT_CARD_NUMBER", "CREDIT_CARD"),
    ("CREDIT_DEBIT_CARD_CVV", "CREDIT_CARD_CVV"),
    ("CREDIT_DEBIT_CARD_EXPIRY", "CREDIT_CARD_EXPIRY"),
    ("INTERNATIONAL_BANK_ACCOUNT_NUMBER", "IBAN"),
    ("PIN", "PIN"),
    ("SWIFT_CODE", "SWIFT_CODE"),
)
GUARDRAIL_PII_TO_CANONICAL: Dict[str, str] = dict(_GUARDRAIL_PII_PAIRS)
GUARDRAIL_PII_TYPES: Tuple[str, ...] = tuple(GUARDRAIL_PII_TO_CANONICAL)

# Layer 1 types a guardrail PII type also matches, beyond its own canonical type.
# The guardrail's ADDRESS covers street, postal code, city and state text: a city
# named on its own ("Ankara hangi bölgededir?") is blocked as an ADDRESS.
GUARDRAIL_ALSO_MATCHES: Dict[str, Tuple[str, ...]] = {
    "ADDRESS": ("STREET_ADDRESS", "ZIP_CODE", "CITY", "STATE"),
}

# The guardrail's custom regexes (``RegexesConfig``, Action BLOCK) and their types.
GUARDRAIL_REGEX_TO_CANONICAL: Dict[str, str] = {
    "turkish-tc-kimlik": "TC_KIMLIK",
    "turkish-phone": "PHONE",
    # Strict formats in place of the built-in IP_ADDRESS / MAC_ADDRESS types.
    "mac-address": "MAC_ADDRESS",
    "ipv4-address": "IP_ADDRESS",
    "ipv6-address": "IP_ADDRESS",
}
GUARDRAIL_REGEXES: Tuple[str, ...] = tuple(GUARDRAIL_REGEX_TO_CANONICAL)


def guardrail_blocked_types() -> Tuple[str, ...]:
    """Every Layer 1 canonical type the guardrail blocks (sorted): the mapped PII
    types, the types they also match, and the regex types."""
    blocked = set(GUARDRAIL_PII_TO_CANONICAL.values())
    blocked.update(t for types in GUARDRAIL_ALSO_MATCHES.values() for t in types)
    blocked.update(GUARDRAIL_REGEX_TO_CANONICAL.values())
    return tuple(sorted(blocked))
# The labels the picture prompt asks for (litellm_client.PICTURE_PROMPT); PHI folds
# onto HEALTH_RECORD.
VLM_TYPES: Tuple[str, ...] = ("FACE", "SIGNATURE", "STAMP", "PHI")
TURKISH_PATTERN_TYPES: Tuple[str, ...] = ("TC_KIMLIK", "IBAN", "PHONE", "TR_TAX_ID")
LAYER1_PATTERN_TYPES: Tuple[str, ...] = ("DEVICE_ID", "ADDRESS", "STUDENT_ID", "INSURANCE_ID",
                                          "PATIENT_ID", "DATE_OF_BIRTH", "NAME", "EMAIL",
                                          "USERNAME")

LABEL_SOURCES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("gliner", GLINER_LABELS),
    ("guardrail", GUARDRAIL_PII_TYPES),
    ("guardrail_regex", GUARDRAIL_REGEXES),
    ("vlm", VLM_TYPES),
    ("turkish_patterns", TURKISH_PATTERN_TYPES),
    ("layer1_patterns", LAYER1_PATTERN_TYPES),
)


def labels_for(canonical: str) -> Dict[str, List[str]]:
    """``{source: [labels]}`` of every built-in label that folds onto ``canonical``,
    plus ``"alias"`` (built-in aliases) and ``"admin_alias"`` (Rules DB aliases)."""
    out: Dict[str, List[str]] = {}
    for source, labels in LABEL_SOURCES:
        hits = [label for label in labels if normalize_type(label) == canonical]
        if hits:
            out[source] = hits
    out["alias"] = builtin_aliases_for(canonical)
    out["admin_alias"] = sorted(k for k, v in _ADMIN_ALIASES.items() if v == canonical)
    return out


# --------------------------------------------------------------------------
# Admin aliases
# --------------------------------------------------------------------------
# An admin can file a label that maps to no row (see :func:`is_unmapped`) under an
# existing entry. Those aliases live in the Rules DB (``type_aliases``) and are loaded
# with the Layer 1 rule set (``layer1_rules``), which calls :func:`set_admin_aliases`.
# They are consulted AFTER the built-in :data:`TYPE_ALIASES`, so a built-in alias can
# never be overridden or removed. The mapping is replaced as a whole (one reference
# swap), so a reader never sees a half-built dict.
_ADMIN_ALIASES: Dict[str, str] = {}


def type_key(entity_type: Optional[str]) -> str:
    """The lookup key for a label: upper-case, spaces / hyphens / repeated
    underscores collapsed to one underscore. Empty for an empty label."""
    return _type_key(entity_type)


def is_builtin_label(label: Optional[str]) -> bool:
    """True when ``label`` is a canonical type or a built-in alias."""
    key = _type_key(label)
    return key in DEFAULT_POLICIES or key in TYPE_ALIASES


def set_admin_aliases(mapping: Dict[str, str]) -> None:
    """Replace the admin alias overlay with ``{label: canonical type}``.

    Entries whose label is built in, or whose target is not a canonical type, are
    ignored: an admin alias can only add a mapping, never change one.
    """
    global _ADMIN_ALIASES
    clean: Dict[str, str] = {}
    for label, target in (mapping or {}).items():
        key, canonical = _type_key(label), _type_key(target)
        if key and not is_builtin_label(key) and canonical in DEFAULT_POLICIES:
            clean[key] = canonical
    _ADMIN_ALIASES = clean


def admin_aliases() -> Dict[str, str]:
    """A copy of the current admin alias overlay."""
    return dict(_ADMIN_ALIASES)


def builtin_aliases_for(canonical: str) -> List[str]:
    """The built-in alias labels that fold onto ``canonical`` (sorted)."""
    return sorted(k for k, v in TYPE_ALIASES.items() if v == canonical)


def is_unmapped(entity_type: Optional[str]) -> bool:
    """True when ``entity_type`` reaches no entry and so gets the unknown default."""
    return normalize_type(entity_type) not in DEFAULT_POLICIES


def _type_key(entity_type: Optional[str]) -> str:
    """Upper-case, with spaces, hyphens and repeated underscores collapsed to one
    underscore (``"Phone-Number"`` -> ``"PHONE_NUMBER"``). Empty for an empty type."""
    raw = (entity_type or "").strip().upper()
    return "_".join(part for part in raw.replace("-", "_").replace(" ", "_").split("_") if part)


def normalize_type(entity_type: Optional[str]) -> str:
    """Fold a raw detected type onto its canonical key.

    Case- and separator-insensitive (``"phone number"``, ``"Phone-Number"`` and
    ``"PHONE_NUMBER"`` all reach ``"PHONE"``), because the GLiNER host emits
    natural-language labels and only uppercases spaces, while the vision prompts
    emit SCREAMING_SNAKE.

    An unrecognised type is returned normalised-but-unmapped (e.g. ``"OTHER"``), which
    :func:`policy_for` then resolves to :data:`DEFAULT_POLICY`.
    """
    key = _type_key(entity_type)
    if not key:
        return "OTHER"
    if key in DEFAULT_POLICIES:
        return key
    builtin = TYPE_ALIASES.get(key)
    if builtin is not None:
        return builtin
    return _ADMIN_ALIASES.get(key, key)


# --------------------------------------------------------------------------
# The person-name entry
# --------------------------------------------------------------------------
# GLiNER decides per message whether a person is one "person" span or separate
# "first name" / "last name" spans. All of them normalize to NAME through
# :data:`TYPE_ALIASES`, so the console's single Name row governs every name span, and
# Layer 1 still merges adjacent name spans into one (``layer1_rules.merge_name_parts``)
# so a full name is one span and one token.
#
# First / Middle / Last Name have no rows of their own. :data:`RETIRED_NAME_PARTS`
# lists those keys (and their aliases) so the admin API can answer them with a
# pointer to NAME. The Rules DB migration that folds their rows into NAME keeps its
# own copy (``rulesdb.models.RETIRED_NAME_PARTS``; a unit test keeps the two in step).
#
# USERNAME is deliberately not a name: it is an account handle, not a person name.
NAME_TYPE = "NAME"
RETIRED_NAME_PARTS: Tuple[str, ...] = ("FIRST_NAME", "MIDDLE_NAME", "LAST_NAME")
RETIRED_NAME_KEYS: Tuple[str, ...] = RETIRED_NAME_PARTS + (
    "GIVEN_NAME", "FORENAME", "SURNAME", "FAMILY_NAME",
)

# Text allowed BETWEEN two name spans for them to count as one name: nothing, spaces
# or tabs (never a newline), or a single hyphen with no spaces ("Ayşe-Nur"). A comma,
# an apostrophe, a newline or any word in between keeps them apart.
NAME_JOINER = re.compile(r"[ \t\u00a0]*|-")

def is_name_type(entity_type: Optional[str]) -> bool:
    """True for NAME and every alias of it, name parts included (after alias folding)."""
    return normalize_type(entity_type) == NAME_TYPE


def is_retired_name_key(entity_type: Optional[str]) -> bool:
    """True for FIRST_NAME / MIDDLE_NAME / LAST_NAME and their old aliases, spelled
    any way :func:`normalize_type` accepts (``"first name"``, ``"Last-Name"``)."""
    return _type_key(entity_type) in RETIRED_NAME_KEYS


def default_policy_for(entity_type: Optional[str]) -> Optional[str]:
    """Taxonomy default TEXT policy (unknown -> :data:`DEFAULT_POLICY`; None for a
    visual-only type, which has no text setting)."""
    canonical = normalize_type(entity_type)
    if canonical in DEFAULT_POLICIES:
        return DEFAULT_POLICIES[canonical]
    return DEFAULT_POLICY


def default_image_action_for(entity_type: Optional[str]) -> str:
    """Taxonomy default IMAGE action (unknown -> :data:`DEFAULT_IMAGE_ACTION`)."""
    return DEFAULT_IMAGE_ACTIONS.get(normalize_type(entity_type), DEFAULT_IMAGE_ACTION)


def grouped_taxonomy() -> List[Dict[str, object]]:
    """The taxonomy as ``[{category, types: [{entity_type, label, default, ...}]}]``.

    Shaped for the admin console, which renders one table per category. ``default``
    is the text default (None for a visual-only type).
    """
    groups: Dict[str, List[Dict[str, object]]] = {cat: [] for cat in CATEGORY_ORDER}
    for etype, label, category, default in TAXONOMY:
        groups[category].append(
            {"entity_type": etype, "label": label, "default": default,
             "default_image_action": DEFAULT_IMAGE_ACTIONS[etype],
             "media": list(media_for(etype))}
        )
    return [{"category": cat, "types": groups[cat]} for cat in CATEGORY_ORDER]


# --------------------------------------------------------------------------
# What a token's TYPE means to the model
# --------------------------------------------------------------------------
# One constant line per canonical type: what kind of value the token replaced and how
# to refer to it. The Layer 3 system prompt carries these lines as its type table
# (:func:`render_type_table`, substituted for :data:`TYPE_TABLE_PLACEHOLDER` by the
# prompt loader), so the prompt and the taxonomy cannot drift apart. The text never
# depends on a value: no gender, origin, place, length or format of the value is
# derived from it.
# Canonical type of passwords and other secrets (named so the description table below
# keys it by name).
_CREDENTIAL_TYPE = "PASSWORD"

TYPE_DESCRIPTIONS: Dict[str, str] = {
    "NAME": "a person's name; the field label or sentence around it says whose "
            "(patient, physician, customer)",
    "USERNAME": "an account user name or login handle; refer to it as the user name",
    "DATE_OF_BIRTH": "a person's date of birth; refer to it as the date of birth, do not "
                     "compute an age from it",
    "STUDENT_ID": "a student number issued by a school; refer to it as the student number",
    "AGE": "a person's age; refer to it as the age",
    "GENDER": "a person's gender; refer to it as the gender",
    "TC_KIMLIK": "a Turkish national ID number (TC Kimlik No); refer to it as the "
                 "national ID number",
    "NATIONAL_ID": "a national identity number; refer to it as the ID number",
    "SSN": "a US Social Security number; refer to it as the Social Security number",
    "PASSPORT_NUMBER": "a passport number; refer to it as the passport number",
    "DRIVER_ID": "a driving licence number; refer to it as the licence number",
    "TR_TAX_ID": "a Turkish tax ID number (Vergi Kimlik No); refer to it as the tax number",
    "EMAIL": "an email address; refer to it as the email address",
    "PHONE": "a telephone number; refer to it as the phone number",
    "ADDRESS": "a postal address, possibly with city and postcode; refer to it as the "
               "address",
    "STREET_ADDRESS": "the street part of a postal address; refer to it as the street "
                      "address",
    "ZIP_CODE": "a postal code; refer to it as the postal code",
    "CITY": "a city or district name; refer to it as the city",
    "STATE": "a state or province name; refer to it as the state or province",
    "COUNTRY": "a country name; refer to it as the country",
    "URL": "a web address; refer to it as the link",
    "IBAN": "an international bank account number (IBAN); refer to it as the IBAN",
    "CREDIT_CARD": "a payment card number; refer to it as the card number",
    "CREDIT_CARD_CVV": "a payment card security code; refer to it as the security code",
    "CREDIT_CARD_EXPIRY": "a payment card expiry date; refer to it as the expiry date",
    "BANK_ACCOUNT": "a bank account number; refer to it as the account number",
    "SWIFT_CODE": "a bank's SWIFT or BIC code; refer to it as the SWIFT code",
    _CREDENTIAL_TYPE: "a password or other secret; refer to it as the password",
    "PIN": "a personal identification number of a card or account; refer to it as the PIN",
    "IP_ADDRESS": "a network IP address; refer to it as the IP address",
    "MAC_ADDRESS": "a network hardware (MAC) address of a device; refer to it as the MAC "
                   "address",
    "DEVICE_ID": "a phone's device number (IMEI); refer to it as the device number",
    "LICENSE_PLATE": "a vehicle licence plate; refer to it as the plate number",
    "VEHICLE_ID": "a vehicle identification number (VIN); refer to it as the VIN",
    "FACE": "a person's face in an image; refer to it as the face",
    "PHOTO": "a photograph or portrait of a person; refer to it as the photo",
    "SIGNATURE": "a handwritten signature; refer to it as the signature",
    "BIOMETRIC": "biometric data such as a fingerprint; refer to it as the biometric data",
    "STAMP": "an official stamp or seal; refer to it as the stamp",
    "HEALTH_RECORD": "health information about a person; refer to it as the health record",
    "PATIENT_ID": "a patient, medical record or case number issued by a hospital or "
                  "clinic; refer to it as the patient ID",
    "INSURANCE_ID": "an insurance policy number; refer to it as the policy number",
    "ORGANIZATION": "the name of an organisation; refer to it as the organisation",
}

# The line of config/system_prompt.txt that the prompt loader replaces with the table.
TYPE_TABLE_PLACEHOLDER = "{{TOKEN_TYPE_TABLE}}"

# Longest description text, default or admin.
MAX_DESCRIPTION_CHARS = 160

# Accepted admin descriptions per canonical type, from the Rules DB (custom patterns
# and type aliases, ``description_source = 'admin'``). Loaded with the Layer 1 rule
# set (``layer1_rules``), which calls :func:`set_admin_descriptions`. Replaced as a
# whole, like the admin aliases.
_ADMIN_DESCRIPTIONS: Dict[str, Tuple[str, ...]] = {}


def _one_line(text: Optional[str]) -> str:
    return " ".join(str(text or "").split())[:MAX_DESCRIPTION_CHARS]


def set_admin_descriptions(mapping: Dict[str, Sequence[str]]) -> None:
    """Replace the accepted admin descriptions with ``{canonical type: [texts]}``.

    A key that is not a canonical type is ignored. Each text is folded onto one line
    and cut to :data:`MAX_DESCRIPTION_CHARS`; duplicates are dropped.
    """
    global _ADMIN_DESCRIPTIONS
    clean: Dict[str, Tuple[str, ...]] = {}
    for etype, texts in (mapping or {}).items():
        key = _type_key(etype)
        if key not in DEFAULT_POLICIES:
            continue
        lines = sorted({_one_line(t) for t in texts or () if _one_line(t)})
        if lines:
            clean[key] = tuple(lines)
    _ADMIN_DESCRIPTIONS = clean


def admin_descriptions() -> Dict[str, Tuple[str, ...]]:
    """A copy of the accepted admin descriptions."""
    return dict(_ADMIN_DESCRIPTIONS)


def description_for(entity_type: Optional[str]) -> str:
    """The text the model reads for ``entity_type``: the accepted admin descriptions
    of its type when there are any, else :data:`TYPE_DESCRIPTIONS` (empty for a type
    that is not canonical)."""
    canonical = normalize_type(entity_type)
    admin = _ADMIN_DESCRIPTIONS.get(canonical)
    if admin:
        return "; ".join(admin)
    return TYPE_DESCRIPTIONS.get(canonical, "")


# The picture reference type (orchestrator.picture_refs): not a policy type, but a token
# the model sees in uploaded documents.
IMAGE_TYPE_LINE = (
    "  - IMAGE: a picture from an uploaded document, already redacted in the Local Zone "
    "as its line says; you cannot see it. To show the picture to the user, write its "
    "token where the picture belongs in your answer")

# How the model answers about pictures (rendered with the type table): the document
# text describes its pictures in "[Picture ...]" lines, with or without a token.
PICTURE_LINES_NOTE = (
    "  Lines that start with \"[Picture\" describe the pictures of an uploaded "
    "document; answer questions about pictures from those lines. A line without a "
    "token is a picture that was checked and has no personal data. If the document "
    "has no such line, say that the document text includes no description of its "
    "pictures. Do not mention tokens, token formats or how the text was prepared.")


def render_type_table() -> str:
    """One line per canonical type, in taxonomy order: ``  - TYPE: description``, then
    the picture reference line and the note on picture lines."""
    return "\n".join([f"  - {etype}: {description_for(etype)}" for etype in CANONICAL_TYPES]
                     + [IMAGE_TYPE_LINE, PICTURE_LINES_NOTE])

