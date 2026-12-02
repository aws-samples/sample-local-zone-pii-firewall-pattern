# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Which detected spans a model may never clear.

Two places let a model turn a detection into "not PII": the low-confidence span check
on a page crop (``redactor.redact.verify_low_confidence_entities``) and the optional
/chat second opinion (``orchestrator.app._verify_detections_with_gemma``). Both ask
:func:`model_review_barred` first. A span it returns a reason for is not sent to the
model and stays redacted, whatever its confidence. The rule, in order:

1. ``validated``      the span's value passes a checksum: TC Kimlik No, a TR IBAN
                      (ISO 13616 mod-97), a Vergi Kimlik No (``turkish_patterns``) or
                      a Luhn-valid card number of 13 to 19 digits. Digit runs inside
                      the span are checked with single spaces, dots or dashes between
                      digits allowed, so an OCR read of ``"No: 123 456 789 01"`` counts.
2. ``deterministic``  a deterministic detector produced the span: the Turkish
                      patterns (``raw_type`` ``TR_PATTERN:*``) or an administrator's
                      custom pattern (``CUSTOM_PATTERN:*``, which is also what an
                      approved review-queue rule becomes), alone or merged with a
                      GLiNER span.
3. ``high_risk``      the default TEXT policy of the span's type, after alias
                      normalization, is BLOCK (``entity_policy.DEFAULT_POLICIES``):
                      national IDs, financial values (card number, CVV, expiry, IBAN,
                      bank account, SWIFT), credentials and health records. A type
                      that maps to no row has the BLOCK default too
                      (``entity_policy.default_policy_for``) and is kept the same way.

Everything else (a GLiNER-only NAME, ADDRESS, PHONE, ...) may still be dropped by an
explicit "no" from the model. The function reads the span's text and type only; it
never logs either.
"""
from __future__ import annotations

import re
from typing import Mapping, Optional

from orchestrator.entity_policy import BLOCK, default_policy_for
from orchestrator.turkish_patterns import iban_valid, luhn_valid, tckn_valid, vkn_valid

VALIDATED = "validated"
DETERMINISTIC = "deterministic"
HIGH_RISK = "high_risk"
REASONS = (VALIDATED, DETERMINISTIC, HIGH_RISK)

_DETERMINISTIC_PREFIXES = ("TR_PATTERN:", "L1_PATTERN:", "CUSTOM_PATTERN:")
# A run of digits with at most one space, dot or dash between two digits.
_DIGIT_RUN = re.compile(r"\d(?:[ .\-]?\d)*")
_IBAN_TR = re.compile(r"TR\d{24}")


def _digit_runs(text: str):
    for match in _DIGIT_RUN.finditer(text):
        yield re.sub(r"\D", "", match.group(0))


def value_is_validated(text: str) -> bool:
    """True when ``text`` holds a checksum-valid TC Kimlik, VKN, TR IBAN or card number."""
    if not text:
        return False
    compact = re.sub(r"\s", "", text).upper()
    if any(iban_valid(m.group(0)) for m in _IBAN_TR.finditer(compact)):
        return True
    for digits in _digit_runs(text):
        if len(digits) == 11 and tckn_valid(digits):
            return True
        if len(digits) == 10 and vkn_valid(digits):
            return True
        if luhn_valid(digits):
            return True
    return False


def from_deterministic_detector(entity: Mapping) -> bool:
    """True when a Turkish pattern, a Layer 1 pattern (``orchestrator.layer1_patterns``)
    or a custom pattern produced (part of) the span."""
    raw = str(entity.get("raw_type") or "")
    return any(part.strip().upper().startswith(_DETERMINISTIC_PREFIXES)
               for part in raw.split("+"))


def is_high_risk_type(entity_type: Optional[str]) -> bool:
    """True when the type's default TEXT policy is BLOCK (after alias normalization)."""
    return default_policy_for(entity_type) == BLOCK


def model_review_barred(entity: Mapping) -> Optional[str]:
    """The reason no model may clear ``entity`` (see the module docstring), or None."""
    if value_is_validated(str(entity.get("text") or "")):
        return VALIDATED
    if from_deterministic_detector(entity):
        return DETERMINISTIC
    if is_high_risk_type(entity.get("type")):
        return HIGH_RISK
    return None
