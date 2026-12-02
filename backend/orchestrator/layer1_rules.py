# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Layer 1 rule step: admin-approved patterns and the allowlist, applied in-zone.

Where it sits
-------------
For every /chat message and every document page's text::

    GLiNER  ->  Turkish identifier patterns  ->  THIS STEP  ->  per-type policy

1. Every ENABLED row of ``custom_patterns`` is run over the text; each match
   becomes an entity of that row's type (score 1.0, ``source="custom_pattern"``).
2. The new matches are merged with what the earlier detectors found, using the same
   de-duplication as ``gliner_detector`` (overlapping spans are unioned).
3. Any span whose exact text (trimmed, case-insensitive) is on the allowlist for its
   type, or on an untyped allowlist entry, is removed.
4. Adjacent person-name spans (all typed NAME) are merged into one
   NAME span (:func:`merge_name_parts`), and the allowlist is checked once more on
   the merged full names.

The rows come from the review queue: a Layer 2 or Layer 3 block records what the
later layer caught, an admin approves it as a literal or a regex (-> a custom
pattern) or allowlists it, and the next request is decided with that rule.

Caching and failure
-------------------
Rules are loaded from the Rules DB at most every ``LAYER1_RULES_TTL`` seconds
(default 30) and immediately after an admin change (:meth:`Layer1RuleEngine.invalidate`).
If the database is unreachable, the last loaded set keeps being used and a warning
is logged. If nothing was ever loaded, the step does nothing and logs an ERROR: the
request is NOT failed, because GLiNER (and the Turkish patterns) remain the primary
control and have already run.

Admin regexes
-------------
Patterns are compiled with the third-party ``regex`` module, which accepts a
``timeout`` on every match call. :func:`validate_admin_regex` refuses patterns that
are too long, do not compile, can match the empty string, use backreferences or
recursion, or nest a quantifier inside a quantified group (the classic catastrophic
backtracking shape), and it test-runs the pattern against adversarial samples under
a timeout. At request time every pattern runs under :data:`MATCH_TIMEOUT_S`; a
pattern that times out is skipped for that text and logged by id (never the text).
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

import regex

from db_connection import DB_ERRORS
from log_safety import PublicError
from orchestrator.entity_policy import (
    NAME_JOINER,
    NAME_TYPE,
    is_name_type,
    normalize_type,
    set_admin_aliases,
    set_admin_descriptions,
)
from orchestrator import term_descriptions, word_lists
from orchestrator.gliner_detector import _merge_spans

logger = logging.getLogger("pii_firewall.layer1_rules")

# What loading the rule set can raise: the Rules DB (DB_ERRORS) and compiling a stored
# pattern (regex.error). Any other error type reaches the caller, which fails closed.
_LOAD_ERRORS = (*DB_ERRORS, regex.error)

MAX_PATTERN_CHARS = 256
MAX_LITERAL_CHARS = 200
MATCH_TIMEOUT_S = 0.25          # per pattern, per text, at request time
VALIDATION_TIMEOUT_S = 0.2      # per adversarial sample, at approval time
MAX_MATCHES_PER_PATTERN = 1000
DEFAULT_TTL_S = 30.0
_RETRY_AFTER_FAILURE_S = 5.0

# Nested and alternated quantifiers are found by _risky_quantified_group (below), a
# single left-to-right scan of the pattern, so the check itself runs in linear time.
_BACKREFERENCE = re.compile(r"\\[1-9]|\(\?P=|\\g<|\\k<")
_RECURSION = re.compile(r"\(\?R\)|\(\?\d+\)|\(\?&")
_ADVERSARIAL = (
    "a" * 4000 + "!",
    "1" * 4000 + "x",
    " " * 4000 + "-",
    ("ab" * 2000) + "\n",
    ("1-" * 2000) + "@",
)


class PatternRejected(PublicError, ValueError):
    """An admin-supplied pattern failed validation; ``public_message`` says why."""


def _brace_quantifier_end(pattern: str, i: int, comma_required: bool) -> int:
    """End index of a ``{n}``, ``{n,}`` or ``{n,m}`` quantifier starting at ``i``, or -1.

    With ``comma_required`` only ``{n,}`` and ``{n,m}`` count (an exact ``{n}`` repeat
    of an alternation cannot backtrack). Each character is looked at once.
    """
    n = len(pattern)
    if i >= n or pattern[i] != "{":
        return -1
    j = i + 1
    while j < n and pattern[j].isdecimal():
        j += 1
    if j == i + 1:
        return -1
    has_comma = j < n and pattern[j] == ","
    if has_comma:
        j += 1
        while j < n and pattern[j].isdecimal():
            j += 1
    if comma_required and not has_comma:
        return -1
    return j + 1 if j < n and pattern[j] == "}" else -1


def _quantifier_follows(pattern: str, i: int, comma_required: bool) -> bool:
    """True when optional whitespace and then a quantifier start at ``i``."""
    n = len(pattern)
    while i < n and pattern[i].isspace():
        i += 1
    if i < n and pattern[i] in "+*":
        return True
    return _brace_quantifier_end(pattern, i, comma_required) >= 0


def _risky_quantified_group(pattern: str) -> bool:
    """True for a quantified group that can backtrack catastrophically.

    Two shapes are refused, each a group with no unescaped parenthesis inside it:

    * a group that contains a quantifier and is itself quantified:
      ``(a+)+``, ``(\\w*)*``, ``(x{2,})+``, ``(?:ab+){3,}``;
    * a group that contains an alternation and is quantified with ``+``, ``*``,
      ``{n,}`` or ``{n,m}``: ``(a|aa)+``.

    A backslash escapes the next character, so ``\\+`` and ``\\|`` inside a group
    do not count. The check is conservative: an escaped ``\\(`` also opens a group.
    The pattern is read once from left to right, so the time is linear in its length.
    """
    n = len(pattern)
    i = 0
    in_group = False
    has_quantifier = has_alternation = False
    while i < n:
        c = pattern[i]
        if c == "\\":
            if i + 1 >= n:
                break
            if pattern[i + 1] == "(" and not in_group:
                in_group, has_quantifier, has_alternation = True, False, False
            i += 2
            continue
        if c == "(":
            in_group, has_quantifier, has_alternation = True, False, False
        elif c == ")":
            if in_group:
                if has_quantifier and _quantifier_follows(pattern, i + 1, False):
                    return True
                if has_alternation and _quantifier_follows(pattern, i + 1, True):
                    return True
            in_group = False
        elif in_group:
            if c in "+*":
                has_quantifier = True
            elif c == "|":
                has_alternation = True
            elif c == "{":
                end = _brace_quantifier_end(pattern, i, False)
                if end >= 0:
                    has_quantifier = True
                    i = end
                    continue
        i += 1
    return False


def literal_pattern(value: str) -> str:
    """Escaped regex for exactly ``value``, bounded so it cannot match inside a word.

    Same rule as ``tokenizer.boundary_pattern``: a ``\\w`` lookaround is added only at
    an alphanumeric end, so "Ali" does not match inside "Alice" while a value that
    ends in punctuation still matches wherever it occurs.
    """
    value = (value or "").strip()
    if not value:
        raise PatternRejected("a literal pattern needs a non-empty value.")
    if len(value) > MAX_LITERAL_CHARS:
        raise PatternRejected(f"a literal value is limited to {MAX_LITERAL_CHARS} characters.")
    prefix = r"(?<!\w)" if (value[:1].isalnum() or value[:1] == "_") else ""
    suffix = r"(?!\w)" if (value[-1:].isalnum() or value[-1:] == "_") else ""
    return prefix + regex.escape(value) + suffix


def validate_admin_regex(pattern: str):
    """Compile and vet an admin pattern. Returns the compiled pattern or raises."""
    if not isinstance(pattern, str) or not pattern.strip():
        raise PatternRejected("the pattern is empty.")
    if len(pattern) > MAX_PATTERN_CHARS:
        raise PatternRejected(f"the pattern is longer than {MAX_PATTERN_CHARS} characters.")
    if _BACKREFERENCE.search(pattern):
        raise PatternRejected("backreferences are not allowed.")
    if _RECURSION.search(pattern):
        raise PatternRejected("recursive patterns are not allowed.")
    if _risky_quantified_group(pattern):
        raise PatternRejected(
            "nested or alternated quantifiers such as (a+)+ or (a|aa)+ can backtrack "
            "catastrophically; rewrite the pattern without them."
        )
    try:
        compiled = regex.compile(pattern, flags=regex.V0)
    except regex.error as exc:
        if exc.pos is None:
            raise PatternRejected("the pattern does not compile (invalid syntax).") from exc
        raise PatternRejected(
            f"the pattern does not compile (invalid syntax at position {int(exc.pos)})."
        ) from exc
    try:
        if compiled.fullmatch("", timeout=VALIDATION_TIMEOUT_S) is not None:
            raise PatternRejected("the pattern matches the empty string.")
        for sample in _ADVERSARIAL:
            compiled.search(sample, timeout=VALIDATION_TIMEOUT_S)
    except TimeoutError as exc:
        raise PatternRejected(
            "the pattern took too long on a test input (likely catastrophic backtracking)."
        ) from exc
    return compiled


def _norm_text(value: str) -> str:
    return (value or "").strip().casefold()


def merge_detections(text: str, *groups: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge entity lists with ``gliner_detector``'s de-duplication rule.

    Inputs are Layer 1 entity dicts (``type``, ``start``, ``end``, optional ``score``
    and ``raw_type``). Output is sorted by start, with ``text`` re-read from ``text``.
    """
    spans = []
    for group in groups:
        for ent in group or []:
            try:
                start, end = int(ent["start"]), int(ent["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if not (0 <= start < end <= len(text)):
                continue
            score = ent.get("score")
            spans.append({
                "type": normalize_type(ent.get("type")),
                "raw_type": ent.get("raw_type") or ent.get("type"),
                "start": start,
                "end": end,
                "score": float(score) if score is not None else None,
            })
    if not spans:
        return []
    out = []
    for span in _merge_spans(spans):
        item = {"type": span["type"], "text": text[span["start"]:span["end"]],
                "start": span["start"], "end": span["end"], "raw_type": span["raw_type"]}
        if span["score"] is not None:
            item["score"] = span["score"]
        out.append(item)
    out.sort(key=lambda e: e["start"])
    return out


def merge_name_parts(text: str, entities: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Fold runs of adjacent person-name spans into one ``NAME`` span.

    Two or more consecutive person-name spans (NAME, or any label that normalizes to
    it, such as GLiNER's "first name" / "last name"), separated only by
    :data:`entity_policy.NAME_JOINER` (spaces or tabs, or one hyphen), become one NAME
    span over the whole range: ``Mehmet Demir`` and ``Ayşe Nur Yılmaz`` are one name
    each (one token), ``Ali, Veli`` and a name split by a newline are not. The merged
    span keeps the highest part score. Every name span, merged or alone, is governed
    by the one NAME policy.

    Spans that are not names, or that overlap their neighbour, are left exactly as
    they were. Output is sorted by start.
    """
    ordered = sorted((dict(e) for e in entities or []), key=lambda e: (e.get("start", 0)))
    out: List[Dict[str, Any]] = []
    run: List[Dict[str, Any]] = []

    def flush() -> None:
        if len(run) == 1:
            out.append({**run[0], "type": NAME_TYPE})
        elif run:
            start, end = run[0]["start"], run[-1]["end"]
            scores = [float(e["score"]) for e in run if e.get("score") is not None]
            merged: Dict[str, Any] = {
                "type": NAME_TYPE, "text": text[start:end], "start": start, "end": end,
                "raw_type": "+".join(str(e.get("raw_type") or e.get("type")) for e in run),
            }
            if scores:
                merged["score"] = max(scores)
            out.append(merged)
        run.clear()

    for ent in ordered:
        try:
            start, end = int(ent["start"]), int(ent["end"])
        except (KeyError, TypeError, ValueError):
            flush()
            out.append(ent)
            continue
        if not is_name_type(ent.get("type")) or not (0 <= start < end <= len(text)):
            flush()
            out.append(ent)
            continue
        if run:
            prev_end = int(run[-1]["end"])
            if not (start >= prev_end and NAME_JOINER.fullmatch(text[prev_end:start])):
                flush()
        run.append(ent)
    flush()
    return out


@dataclass(frozen=True)
class RuleSet:
    patterns: Tuple[Tuple[Any, str, Any], ...] = ()        # (id, canonical type, compiled)
    allow_any: FrozenSet[str] = frozenset()                # normalized texts, any type
    allow_typed: FrozenSet[Tuple[str, str]] = frozenset()  # (normalized text, type)
    loaded_at: float = 0.0
    skipped: Tuple[Any, ...] = field(default=())           # pattern ids that failed to load
    # Admin type aliases ((label, canonical type)). None when the loader
    # did not return any, so an older loader never wipes the live overlay.
    aliases: Optional[Tuple[Tuple[str, str], ...]] = None
    # Accepted admin descriptions ((canonical type, text)) for the Layer 3 prompt's
    # type table. None when the loader did not return any.
    descriptions: Optional[Tuple[Tuple[str, str], ...]] = None
    # Admin changes to the editable word lists ((list name, word, enabled)). None when
    # the loader did not return any, so an older loader never wipes the live overlay.
    word_lists: Optional[Tuple[Tuple[str, str, bool], ...]] = None

    def allowlisted(self, text: str, entity_type: str) -> bool:
        key = _norm_text(text)
        return key in self.allow_any or (key, normalize_type(entity_type)) in self.allow_typed


def build_ruleset(raw: Dict[str, Sequence[Dict[str, Any]]]) -> RuleSet:
    """Compile the rows returned by ``RulesDBClient.load_layer1_rules``.

    A stored pattern that no longer passes validation is skipped (and logged by id)
    rather than taking the rest of the rules down with it.
    """
    compiled, skipped = [], []
    for row in raw.get("patterns") or []:
        try:
            compiled.append((row.get("id"), normalize_type(row.get("entity_type")),
                             validate_admin_regex(row.get("pattern") or "")))
        except PatternRejected as exc:
            skipped.append(row.get("id"))
            logger.warning("Layer 1 custom pattern id=%s skipped: %s", row.get("id"),
                           type(exc).__name__)
    allow_any, allow_typed = set(), set()
    for row in raw.get("allowlist") or []:
        key = _norm_text(row.get("text") or "")
        if not key:
            continue
        if row.get("type"):
            allow_typed.add((key, normalize_type(row.get("type"))))
        else:
            allow_any.add(key)
    aliases = None
    if raw.get("aliases") is not None:
        aliases = tuple(sorted((str(row.get("label") or ""), str(row.get("entity_type") or ""))
                               for row in raw.get("aliases") or []))
    descriptions = None
    if raw.get("descriptions") is not None:
        # Checked again before use (term_descriptions.problem, against the pattern
        # text): a stored text that fails is left out of the prompt's type table.
        kept, dropped = [], 0
        for row in raw.get("descriptions") or []:
            text = str(row.get("description") or "")
            if term_descriptions.problem(text, [row.get("pattern")]) is not None:
                dropped += 1
                continue
            kept.append((normalize_type(row.get("entity_type")),
                         term_descriptions.one_line(text)))
        if dropped:
            logger.warning("%d stored admin description(s) did not pass the checks and "
                           "are not used.", dropped)
        descriptions = tuple(sorted(kept))
    words = None
    if raw.get("word_lists") is not None:
        words = tuple(sorted((str(row.get("list_name") or ""), str(row.get("word") or ""),
                              bool(row.get("enabled")))
                             for row in raw.get("word_lists") or []))
    return RuleSet(patterns=tuple(compiled), allow_any=frozenset(allow_any),
                   allow_typed=frozenset(allow_typed), loaded_at=time.monotonic(),
                   skipped=tuple(skipped), aliases=aliases, descriptions=descriptions,
                   word_lists=words)


class Layer1RuleEngine:
    """Applies the cached rule set to a text and its detected entities."""

    def __init__(self, loader: Callable[[], Dict[str, Sequence[Dict[str, Any]]]], *,
                 ttl: Optional[float] = None, clock: Callable[[], float] = time.monotonic):
        self._loader = loader
        self._ttl = ttl if ttl is not None else _env_ttl()
        self._clock = clock
        self._lock = threading.Lock()
        self._rules: Optional[RuleSet] = None
        self._next_load = 0.0

    # -- cache --------------------------------------------------------------
    def invalidate(self) -> None:
        """Reload on the next request (called by every admin rule change)."""
        with self._lock:
            self._next_load = 0.0

    @property
    def loaded(self) -> bool:
        return self._rules is not None

    def rules(self) -> RuleSet:
        with self._lock:
            now = self._clock()
            if now < self._next_load and self._rules is not None:
                return self._rules
            if now < self._next_load and self._rules is None:
                return RuleSet()
            try:
                fresh = build_ruleset(self._loader())
            except _LOAD_ERRORS as exc:  # the DB is optional for this step
                self._next_load = now + min(_RETRY_AFTER_FAILURE_S, self._ttl)
                if self._rules is not None:
                    logger.warning(
                        "Layer 1 rules could not be reloaded (%s); using the last loaded "
                        "set (%d pattern(s)).", type(exc).__name__, len(self._rules.patterns))
                    return self._rules
                logger.error(
                    "Layer 1 rules have NEVER been loaded (%s): custom patterns and the "
                    "allowlist are not applied; GLiNER and the Turkish patterns still are.",
                    type(exc).__name__)
                return RuleSet()
            if fresh.aliases is not None:
                # Admin aliases ride on the rule set, so they follow the same TTL and
                # the same invalidate() on every admin change.
                set_admin_aliases(dict(fresh.aliases))
            if fresh.descriptions is not None:
                # The accepted admin descriptions of the Layer 3 type table, on the
                # same TTL and invalidate().
                grouped: Dict[str, List[str]] = {}
                for etype, text in fresh.descriptions:
                    grouped.setdefault(etype, []).append(text)
                set_admin_descriptions(grouped)
            if fresh.word_lists is not None:
                # The admin changes to the editable word lists, on the same TTL and
                # invalidate().
                word_lists.set_overrides(fresh.word_lists)
            self._rules = fresh
            self._next_load = now + self._ttl
            return fresh

    # -- apply --------------------------------------------------------------
    def apply(self, text: str, entities: List[Dict[str, Any]],
              rules: Optional[RuleSet] = None) -> List[Dict[str, Any]]:
        """Apply ``rules`` (default: the cached set) to ``text`` and ``entities``.
        Passing the set lets a caller key a cache on exactly the rules applied."""
        rules = rules if rules is not None else self.rules()
        # Re-normalize with the current admin aliases (the detector normalized with
        # whatever overlay it saw), so a label mapped a moment ago lands on its row.
        found = [{**e, "type": normalize_type(e.get("type"))} if isinstance(e, dict) else e
                 for e in entities or []]
        extra: List[Dict[str, Any]] = []
        for pattern_id, entity_type, compiled in rules.patterns:
            try:
                for count, match in enumerate(
                        compiled.finditer(text, timeout=MATCH_TIMEOUT_S, concurrent=False)):
                    if count >= MAX_MATCHES_PER_PATTERN:
                        break
                    if match.end() > match.start():
                        extra.append({"type": entity_type, "start": match.start(),
                                      "end": match.end(), "score": 1.0,
                                      "raw_type": f"CUSTOM_PATTERN:{pattern_id}"})
            except TimeoutError:
                logger.error("Layer 1 custom pattern id=%s timed out on a %d-char text; "
                             "skipped for this text.", pattern_id, len(text))
        merged = merge_detections(text, found, extra) if extra else found
        if not (rules.allow_any or rules.allow_typed):
            return merge_name_parts(text, merged)
        # The allowlist is checked on each part BEFORE adjacent names are merged (so
        # an allowlisted first name drops out and the surname stays protected on its
        # own) and again on the merged full name (so an allowlisted full name passes).
        kept = merge_name_parts(text, self._drop_allowlisted(rules, text, merged))
        kept = self._drop_allowlisted(rules, text, kept)
        if len(kept) != len(merged):
            logger.info("Layer 1 allowlist and name merge: %d span(s) -> %d.",
                        len(merged), len(kept))
        return kept

    @staticmethod
    def _drop_allowlisted(rules: RuleSet, text: str,
                          entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [e for e in entities
                if not rules.allowlisted(e.get("text") or text[e["start"]:e["end"]],
                                         e.get("type"))]


def _env_ttl() -> float:
    raw = os.environ.get("LAYER1_RULES_TTL", "")
    try:
        return max(1.0, float(raw)) if raw.strip() else DEFAULT_TTL_S
    except ValueError:
        return DEFAULT_TTL_S
