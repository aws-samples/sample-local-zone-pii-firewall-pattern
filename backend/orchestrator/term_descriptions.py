# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Descriptions of admin-defined terms for the Layer 3 type table.

An admin term is a custom pattern or a type alias: both can produce a token whose
TYPE the model reads. Each carries a short description (what the value is, how to
refer to it) and where that text came from (``rulesdb.models.DESCRIPTION_SOURCES``).
Only an ``admin`` description reaches the system prompt.

Suggestions
-----------
A suggestion comes from Gemma 4 E2B on the vision host in the Local Zone, through the
inference middleware (``LiteLLMClient.describe_term``), never from Amazon Bedrock.
Its input is the type name, the admin's label or rule intent and the field label
around a match, each checked by :func:`safe_input` first. The matched value and the
raw example are never part of it. A failed call or a suggestion that fails
:func:`problem` gives an empty suggestion; creating the rule is never blocked.

Checks
------
A description is at most :data:`MAX_CHARS` characters, contains no run of two or
more digits, no ``@``, no web address, and does not contain the term's literal, its
example or any match seen in review items: neither as a case-insensitive substring
nor as a shared word of three or more characters. A failing suggestion is dropped; a
failing admin text is refused with :data:`REJECTED_MESSAGE`.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Iterable, Optional, Set

from log_safety import PublicError
from orchestrator.entity_policy import MAX_DESCRIPTION_CHARS, TYPE_DESCRIPTIONS, normalize_type

logger = logging.getLogger("pii_firewall.term_descriptions")

MAX_CHARS = MAX_DESCRIPTION_CHARS
MAX_INPUT_CHARS = 64
# The constant text of :class:`DescriptionRejected` (written out in :func:`admin_text`).
REJECTED_MESSAGE = ("The description was not saved: use at most 160 characters, no run of "
                    "two or more digits, no @, no web address, and no part of a matched "
                    "value.")

_DIGIT_RUN = re.compile(r"\d{2,}")
_URL = re.compile(r"(?i)(?:\b[a-z][a-z0-9+.-]*://|\bwww\.|\b[a-z0-9-]+\."
                  r"(?:com|net|org|edu|gov|io|info|biz|tr|de|uk|eu|co)\b)")
_WORD = re.compile(r"\w{3,}")
# What a suggestion call can raise (the M2M token, the network, a malformed answer).
_CALL_ERRORS = (RuntimeError, OSError, ValueError, TypeError, KeyError, IndexError)


class DescriptionRejected(PublicError, ValueError):
    """An admin description failed the checks; ``public_message`` is a constant text."""


def one_line(text: Optional[str]) -> str:
    """``text`` on one line with single spaces, quotes around the whole removed."""
    line = " ".join(str(text or "").split())
    return line.strip("\"'`").strip()


def _words(text: str) -> Set[str]:
    return {w.casefold() for w in _WORD.findall(text or "")}


def problem(text: Optional[str], forbidden: Iterable[Optional[str]] = ()) -> Optional[str]:
    """Why ``text`` can not be a description (a short code), or None when it can."""
    line = one_line(text)
    if not line:
        return "empty"
    if len(line) > MAX_CHARS:
        return "too_long"
    if _DIGIT_RUN.search(line):
        return "digits"
    if "@" in line:
        return "at_sign"
    if _URL.search(line):
        return "url"
    folded, words = line.casefold(), _words(line)
    for value in forbidden or ():
        value = one_line(value)
        if not value:
            continue
        if len(value) >= 3 and value.casefold() in folded:
            return "value"
        if _words(value) & words:
            return "value"
    return None


def admin_text(text: Optional[str], forbidden: Iterable[Optional[str]] = ()) -> str:
    """The admin's description on one line, or :class:`DescriptionRejected`."""
    if problem(text, forbidden) is not None:
        raise DescriptionRejected("The description was not saved: use at most 160 characters, "
                                  "no run of two or more digits, no @, no web address, and no "
                                  "part of a matched value.")
    return one_line(text)


def default_text(entity_type: Optional[str]) -> str:
    """The shipped description of ``entity_type``'s row (empty for no row)."""
    return TYPE_DESCRIPTIONS.get(normalize_type(entity_type), "")


def safe_input(text: Optional[str], forbidden: Iterable[Optional[str]] = ()) -> str:
    """``text`` as a suggestion input: one line, at most :data:`MAX_INPUT_CHARS`
    characters, or empty when it has a digit run, an ``@``, a web address or a part
    of a forbidden value, so a value typed into a label never reaches the model."""
    line = one_line(text)
    if not line or len(line) > MAX_CHARS or problem(line, forbidden) is not None:
        return ""
    if len(line) > MAX_INPUT_CHARS:  # checked whole, then cut at a word boundary
        line = line[:MAX_INPUT_CHARS].rsplit(" ", 1)[0]
    return line


def field_label_before(excerpt: Optional[str], entity_type: Optional[str]) -> str:
    """The lower-case words right before the first ``[TYPE]`` placeholder or masked
    value in a review item's excerpt (``review_queue.strict_excerpt``): at most four
    words of letters, e.g. ``patient id``. Empty when there are none."""
    text = str(excerpt or "")
    star = text.find("*")
    while star > 0 and not text[star - 1].isspace():
        star -= 1  # a masked word (Z****) starts at its first character
    marks = [i for i in (text.find(f"[{normalize_type(entity_type)}]"), star) if i >= 0]
    if not marks:
        return ""
    tail = re.search(r"((?:[a-zçğıöşü]+[ \t]+){0,3}[a-zçğıöşü]+)[ \t]*[:#.-]?[ \t]*$",
                     text[:min(marks)])
    return tail.group(1) if tail else ""


def suggest(client: Any, entity_type: str, *, label: Optional[str] = None,
            intent: Optional[str] = None, field_label: Optional[str] = None,
            forbidden: Iterable[Optional[str]] = ()) -> str:
    """A checked suggestion from the in-zone model, or ``""``.

    ``client`` is a ``LiteLLMClient`` (or a fake with ``describe_term``). ``""`` when
    no client is configured, the call fails or the answer fails :func:`problem`.
    """
    forbidden = [f for f in forbidden or () if f]
    describe = getattr(client, "describe_term", None)
    if client is None or not callable(describe) or not getattr(client, "enabled", False):
        return ""
    try:
        raw = describe(normalize_type(entity_type), label=safe_input(label, forbidden),
                       intent=safe_input(intent, forbidden),
                       field_label=safe_input(field_label, forbidden))
    except _CALL_ERRORS as exc:  # the admin writes the text instead
        logger.warning("Term description suggestion failed (%s); the field stays empty.",
                       type(exc).__name__)
        return ""
    line = one_line(raw)
    if problem(line, forbidden) is not None:
        logger.info("A term description suggestion did not pass the checks; dropped.")
        return ""
    return line
