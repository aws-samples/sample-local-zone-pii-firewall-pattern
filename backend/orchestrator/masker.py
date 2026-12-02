# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""One-way (irreversible) PII masking (Layer 1, ``MASK`` action).

Where :mod:`orchestrator.tokenizer` produces reversible ``<PII:TYPE:HASH>`` tokens
that are re-hydrated for the trusted recipient, masking is the OPPOSITE: it
replaces characters with asterisks and keeps NO mapping back to the original, so
a masked value can never be restored. It is used for the ``MASK`` policy action,
where an admin wants the model (and the eventual reader) to see only a redacted
shape of the value -- enough to preserve sentence structure, never the PII.

The mask is shaped by entity type so the result stays recognizable:

    NAME      "Ali Yılmaz"        -> "*****"             (fixed; nothing kept)
    ADDRESS   "Bağdat Cad."       -> "B***** C**."       (keep each word's initial)
    TR_PHONE  "+90 532 111 2233"  -> "+90 *** *** ****"  (keep the +90 country code)
    TC_KIMLIK "12345678901"       -> "***********"       (no digit survives)
    IBAN      "TR33 0006 1005 ..."-> "TR** **** **** ..."(letters at the ends only)
    EMAIL     "ali@example.com"   -> "a**@example.com"   (keep 1 char + the domain)
    DOB       "1990-05-21"        -> "****-**-**"         (mask every digit)
    MAC       "AA:BB:CC:DD:EE:FF" -> "**:**:**:**:**:**"  (mask every character)

Everything not covered by a specific rule falls back to the "keep each word's
initial" strategy, which is a safe, structure-preserving default.

Person names (NAME and every alias of it, first / middle / last name included) are
the exception: they mask to a constant ``*****`` whatever their length. A
kept first letter (``O****``) leaks the initial and the length, and Bedrock
Guardrails classify it as a NAME on the model's reply ("Your name is O****."), which
blocks the turn at Layer 2. A mask of asterisks alone carries no personal data, and
the guardrail reads one as a value of its own in some sentences (``*****`` as a
PASSWORD), so Layer 2 does not count a finding that holds only mask characters
(:func:`only_mask_characters`, used by ``orchestrator.bedrock_client``).

Design notes
------------
* Separators (spaces, ``+``, ``-``, ``@``, ``.``, ``/`` ...) are preserved so the
  masked value keeps its visual shape; only alphanumerics are turned into ``*``.
* Unicode-aware: Turkish letters (``ı ş ğ ç ö ü`` and their capitals) count as
  alphanumeric, so "Yılmaz" masks to "Y*****" (6 chars), not "Y****" .
* Deterministic and side-effect free -- there is deliberately no reverse map.
* No digit of a structured identifier survives. Bedrock Guardrails read digits a
  mask keeps as a value of their own: the kept ends of a card or tax number
  (``"999* **** **** *999"``) as a card CVV, and of a TC Kimlik No
  (``"999*****999"``) as a password, so such a mask is blocked at Layer 2. Letters
  at the ends (the ``TR`` of an IBAN, a SWIFT code's bank code) still show.
"""

from __future__ import annotations

import re

from orchestrator.entity_policy import NAME_TYPE, normalize_type

__all__ = ["mask_entity", "only_mask_characters", "MASK_CHAR", "NAME_MASK"]

# The character every strategy below writes in place of a kept character.
MASK_CHAR = "*"

# The mask for every person-name type: fixed length, so the length does not leak.
NAME_MASK = "*****"

# A run of alphanumeric characters (Unicode letters + digits), excluding the
# underscore so it acts as a separator like other punctuation.
_WORD_RUN = re.compile(r"[^\W_]+", re.UNICODE)

# How many characters to keep at each end for the "keep the ends" strategy, and
# the minimum length required before we dare keep both ends (so a short value is
# not almost fully revealed).
_KEEP_ENDS = 3
_MIN_LEN_FOR_ENDS = _KEEP_ENDS * 2 + 2  # need >= 2 masked chars in the middle

# The sets below hold CANONICAL types (``entity_policy.TAXONOMY``). The type passed in
# is normalized first, so every alias a detector emits (CREDIT_DEBIT_CARD_NUMBER,
# "cvv", IBAN_TR, PHONE_TR, ...) gets its entry's format, and a CVV "123" is never
# masked with the word-initial default ("1**").
#
# Types whose values are free-form words/phrases: keep each word's first letter.
# (Person names are handled before this, with :data:`NAME_MASK`.)
_WORD_INITIAL_TYPES = frozenset(
    {"ADDRESS", "USERNAME", "OTHER"}
)
# Phone numbers: keep an optional "+CC" country code, mask the subscriber digits.
_PHONE_TYPES = frozenset({"PHONE"})
# Email addresses: keep one local-part char and the whole domain.
_EMAIL_TYPES = frozenset({"EMAIL"})
# Structured identifiers: keep the first and last few chars, mask the middle.
_KEEP_ENDS_TYPES = frozenset(
    {
        "TC_KIMLIK",
        "TR_TAX_ID",
        "CREDIT_CARD",
        "IBAN",
        "PASSPORT_NUMBER",
        "DRIVER_ID",
        "SWIFT_CODE",
        "LICENSE_PLATE",
        "VEHICLE_ID",
    }
)
# High-sensitivity or short values where NO character should survive. IP and MAC
# addresses are hex or digit groups, so any kept character reads as a value too; the
# same holds for an IMEI, a student number and an insurance policy number.
_FULL_MASK_TYPES = frozenset(
    {
        "DATE_OF_BIRTH",
        "AGE",
        "PASSWORD",
        "PIN",
        "CREDIT_CARD_CVV",
        "CREDIT_CARD_EXPIRY",
        "IP_ADDRESS",
        "MAC_ADDRESS",
        "DEVICE_ID",
        "STUDENT_ID",
        "INSURANCE_ID",
    }
)


def mask_entity(text: str, entity_type: str) -> str:
    """Return an irreversible, type-aware asterisk mask of ``text``.

    Parameters
    ----------
    text:
        The raw PII value to mask (a single detected span, e.g. ``"Ali Yılmaz"``).
    entity_type:
        The detected entity type (e.g. ``"NAME"``, ``"TR_PHONE"``, ``"TC_KIMLIK"``).
        Case-insensitive; unknown types use the word-initial default.

    The transformation keeps NO mapping to the original -- it cannot be undone.
    """
    if not text:
        return text
    # The entry the type belongs to, however a detector labelled it.
    etype = normalize_type(entity_type)

    # Person names (PERSON, "first name", SURNAME, ...).
    if etype == NAME_TYPE:
        return NAME_MASK
    if etype in _EMAIL_TYPES:
        return _mask_email(text)
    if etype in _PHONE_TYPES:
        return _mask_phone(text)
    if etype in _KEEP_ENDS_TYPES:
        return _mask_keep_ends(text)
    if etype in _FULL_MASK_TYPES:
        return _mask_all(text)
    # ADDRESS / unknown -> keep each word's first character.
    return _mask_word_initial(text)


def only_mask_characters(text: str) -> bool:
    """True when ``text`` holds at least one mask character and no letter or digit.

    What a mask leaves of a value is ``*`` and the separators of its shape, and there
    is no mapping back, so such a value carries no personal data: Layer 2 does not
    count a guardrail finding whose match is only mask characters
    (``orchestrator.bedrock_client``). A mask that keeps a character (``a**@x.com``,
    ``B***** C**.``) has a letter or a digit in it and is not one.
    """
    return bool(text) and MASK_CHAR in text and not any(ch.isalnum() for ch in text)


# --------------------------------------------------------------------------
# Strategies
# --------------------------------------------------------------------------
def _mask_word_initial(text: str) -> str:
    """Keep the first char of each alphanumeric run, mask the rest.

    ``"Bağdat Caddesi"`` -> ``"B***** C******"``. A single-character run is returned
    unchanged (there is nothing to mask after the first character).
    """

    def repl(match: "re.Match[str]") -> str:
        word = match.group(0)
        return word[0] + "*" * (len(word) - 1)

    return _WORD_RUN.sub(repl, text)


def _mask_all(text: str) -> str:
    """Mask every alphanumeric char, preserving separators. ``"1990-05-21"`` -> ``"****-**-**"``."""
    return _WORD_RUN.sub(lambda m: "*" * len(m.group(0)), text)


def _mask_phone(text: str) -> str:
    """Keep an optional leading ``+CC`` country code, mask all other digits.

    ``"+90 532 111 2233"`` -> ``"+90 *** *** ****"``. A number WITHOUT a leading
    ``+`` (national format) has every digit masked, since the country code -- the
    only part safe to reveal -- is absent.
    """
    keep_country_code = text.lstrip().startswith("+")
    kept = 0
    out = []
    for ch in text:
        if ch.isdigit():
            if keep_country_code and kept < 2:  # +90 -> keep the two country digits
                out.append(ch)
                kept += 1
            else:
                out.append("*")
        else:
            out.append(ch)  # preserve '+', spaces, '-', '(' ')' ...
    return "".join(out)


def _mask_email(text: str) -> str:
    """Keep the first local-part char and the whole domain. ``"ali@x.com"`` -> ``"a**@x.com"``."""
    if "@" not in text:
        return _mask_word_initial(text)
    local, _, domain = text.partition("@")
    if local:
        local = local[0] + "*" * (len(local) - 1)
    return f"{local}@{domain}"


def _mask_keep_ends(text: str, keep: int = _KEEP_ENDS) -> str:
    """Mask every digit, and every letter except the first and last ``keep`` alphanumerics.

    ``"TR330006100519786457841326"`` -> ``"TR************************"``,
    ``"12345678901"`` -> ``"***********"``, ``"TGBATRISXXX"`` -> ``"TGB*****XXX"``.
    Separators are preserved (so an IBAN or grouped card number keeps its spacing).
    When the value has too few alphanumerics to keep both ends safely, only a leading
    letter survives.
    """
    positions = [i for i, ch in enumerate(text) if ch.isalnum()]
    n = len(positions)
    if n == 0:
        return text

    chars = list(text)
    for order, pos in enumerate(positions):
        if n < _MIN_LEN_FOR_ENDS:
            kept = order == 0
        else:
            kept = order < keep or order >= n - keep
        if not kept or chars[pos].isdigit():
            chars[pos] = "*"
    return "".join(chars)
