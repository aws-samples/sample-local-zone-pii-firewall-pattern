# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Turn a Layer 2 or Layer 3 block into review-queue rows, without leaking PII.

A later layer blocking a request means Layer 1 let something through (or a false
positive downstream). Each matched entity becomes one ``layer_review_items`` row so
an admin can turn it into a Layer 1 rule. The rules about the raw value are strict:

* ``matched_text`` is stored ONLY in the in-zone PostgreSQL row.
* It is never logged, never put in an SNS alert, and never returned by an API
  except ``POST /admin/review-queue/{id}/reveal`` (audit-logged). Everything else
  gets :func:`mask_value`.
* ``context_excerpt`` is cut from the already-tokenized outbound text, and every
  value this block matched is replaced with ``[TYPE]`` inside it, so the excerpt
  holds no raw value either.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from orchestrator import layer1_patterns, turkish_patterns
from orchestrator.entity_policy import NAME_JOINER, NAME_TYPE, is_name_type, normalize_type
from orchestrator.masker import mask_entity

EXCERPT_CHARS = 200
UNKNOWN = "UNKNOWN"

# Names of the guardrail's custom regexes (infra/pii-firewall-stack.yaml) -> policy keys.
_GUARDRAIL_REGEX_TYPES = {
    "turkish-tc-kimlik": "TC_KIMLIK",
    "turkish-phone": "PHONE",
}
_TYPE_SAFE = re.compile(r"[^A-Z0-9_]")

Finding = Tuple[str, Optional[str]]  # (canonical entity type, matched text or None)


def safe_type(value: Optional[str]) -> str:
    """A canonical type that is safe to put in a log line or an alert."""
    out = _TYPE_SAFE.sub("", normalize_type(value or UNKNOWN))[:64]
    return out or UNKNOWN


def _walk(node: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(node, dict):
        if "sensitiveInformationPolicy" in node:
            yield node["sensitiveInformationPolicy"] or {}
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


def _not_acted(entry: Dict[str, Any]) -> bool:
    return str(entry.get("action") or "").upper() == "NONE"


def guardrail_findings(assessments: Any) -> List[Finding]:
    """(type, matched text) pairs from a Converse guardrail trace.

    ``assessments`` is whatever ``GuardrailInterventionError.assessments`` holds,
    the side that fired: ``inputAssessment`` is ``{guardrailId: assessment}``,
    ``outputAssessments`` is ``{guardrailId: [assessment, ...]}``. Any nesting of
    dicts and lists is walked for ``sensitiveInformationPolicy``, across every
    guardrail id and every output assessment. An entry whose action is ``NONE``
    (detected, but not what blocked) is skipped. Content-filter-only blocks (prompt
    attack) yield no findings.
    """
    out: List[Finding] = []
    seen = set()
    for policy in _walk(assessments):
        for ent in policy.get("piiEntities") or []:
            if not isinstance(ent, dict) or _not_acted(ent):
                continue
            item = (safe_type(ent.get("type")), (ent.get("match") or None))
            if item not in seen:
                seen.add(item)
                out.append(item)
        for rx in policy.get("regexes") or []:
            if not isinstance(rx, dict) or _not_acted(rx):
                continue
            name = str(rx.get("name") or "")
            etype = _GUARDRAIL_REGEX_TYPES.get(name.lower()) or safe_type(name)
            item = (etype, (rx.get("match") or None))
            if item not in seen:
                seen.add(item)
                out.append(item)
    return out


def content_filter_findings(assessments: Any) -> List[Finding]:
    """``(filter type, None)`` for every content filter that BLOCKED (e.g. PROMPT_ATTACK).

    A content-filter block names no entity, so without this its review item would be
    typed UNKNOWN. The upload check records the filter's own type instead.
    """
    out: List[Finding] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for entry in (node.get("contentPolicy") or {}).get("filters") or []:
                if isinstance(entry, dict) and \
                        str(entry.get("action") or "").upper() == "BLOCKED":
                    item = (safe_type(entry.get("type")), None)
                    if item not in out:
                        out.append(item)
            for key, value in node.items():
                if key != "contentPolicy":
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(assessments)
    return out


def sentinel_findings(response_text: str) -> List[Finding]:
    """Findings from a Layer 3 ``PII_DETECTED`` reply.

    If the sentinel is followed by a JSON object with an ``entities`` list, each
    ``{"type", "text"|"match"|"value"}`` item is one finding. Otherwise (the system
    prompt's normal one-line refusal) a single ``UNKNOWN`` finding with no text.
    """
    text = response_text or ""
    brace = text.find("{")
    if brace != -1:
        try:
            payload, _ = json.JSONDecoder().raw_decode(text[brace:])
        except ValueError:
            payload = None
        entities = payload.get("entities") if isinstance(payload, dict) else None
        if isinstance(entities, list):
            out: List[Finding] = []
            for ent in entities:
                if not isinstance(ent, dict):
                    continue
                value = ent.get("text") or ent.get("match") or ent.get("value")
                out.append((safe_type(ent.get("type")),
                            str(value) if isinstance(value, (str, int)) and value != "" else None))
            if out:
                return out
    return [(UNKNOWN, None)]


def _locate(context: str, value: str, taken: List[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    """First occurrence of ``value`` in ``context`` not inside a word or a taken span."""
    prefix = r"(?<!\w)" if value[:1].isalnum() else ""
    suffix = r"(?!\w)" if value[-1:].isalnum() else ""
    for match in re.finditer(prefix + re.escape(value) + suffix, context):
        s, e = match.start(), match.end()
        if all(e <= ts or s >= te for ts, te in taken):
            return s, e
    return None


def merge_name_findings(findings: List[Finding], context: str) -> List[Finding]:
    """Merge adjacent person-name findings into one NAME finding (Layer 1's rule).

    Layer 2 and Layer 3 report ``(type, matched text)`` without offsets, so each
    name finding (NAME, or any label that normalizes to it) is located in
    ``context`` (the outbound text the later layer saw). Findings that sit next to
    each other there, separated only by ``entity_policy.NAME_JOINER``, become one
    ``(NAME, "Mehmet Demir")`` finding, which is what Layer 1 would now detect and so
    what an approved literal should match. Anything that cannot be located, and
    every non-name finding, is returned unchanged and in its original order.
    """
    taken: List[Tuple[int, int]] = []
    located: List[Tuple[int, int, int]] = []  # (start, end, index into findings)
    for index, (etype, value) in enumerate(findings):
        if value and is_name_type(etype):
            span = _locate(context or "", value, taken)
            if span:
                taken.append(span)
                located.append((span[0], span[1], index))
    located.sort()
    groups: List[List[Tuple[int, int, int]]] = []
    for item in located:
        if groups and item[0] >= groups[-1][-1][1] and \
                NAME_JOINER.fullmatch(context[groups[-1][-1][1]:item[0]]):
            groups[-1].append(item)
        else:
            groups.append([item])
    replace: Dict[int, Optional[Finding]] = {}
    for group in groups:
        if len(group) < 2:
            continue
        first = min(index for _, _, index in group)
        for _, _, index in group:
            replace[index] = None
        replace[first] = (NAME_TYPE, context[group[0][0]:group[-1][1]])
    out: List[Finding] = []
    for index, finding in enumerate(findings):
        merged = replace.get(index, finding)
        if merged is not None and not (index in replace and merged in out):
            out.append(merged)
    return out


def _replace_findings(context: str, findings: List[Finding]) -> str:
    masked = context or ""
    for etype, value in sorted(findings, key=lambda f: -len(f[1] or "")):
        if value:
            masked = masked.replace(value, f"[{etype}]")
    return masked


def context_excerpt(context: str, findings: List[Finding], center: Optional[Finding]) -> str:
    """Up to :data:`EXCERPT_CHARS` of ``context`` around the ``center`` finding.

    Every matched value in ``findings`` is replaced by ``[TYPE]`` in the WHOLE text
    before the window is cut, so a value cannot survive half-cut at an edge.
    """
    return _window(_replace_findings(context, findings), center)


# --------------------------------------------------------------------------
# Strict excerpt: what a Layer 3 text review item stores
# --------------------------------------------------------------------------
# A Layer 3 refusal says raw personal data is in the text without saying where, so
# the excerpt is masked as a whole. Kept as they are: <PII:TYPE:HASH> tokens, the
# [TYPE] placeholders of named findings, lowercase words and punctuation (the context
# an admin needs: "numarası", "adresi", "tarihi"). Everything else is masked.
_PII_PLACEHOLDER = r"<PII:[A-Z0-9_]+:[0-9a-z]{8,64}>"
_STRICT_REST = (
    r"|(?P<url>\b(?:https?://|www\.)[^\s<>\"]+)"
    r"|(?P<email>[\w.+*%-]+@[\w*-]+(?:\.[\w*-]+)+)"
    r"|(?P<word>[^\W_]+)"
)
_LOWER_WORD = re.compile(r"[^\W\d_]+")
EMAIL_PLACEHOLDER = "[EMAIL]"
URL_PLACEHOLDER = "[URL]"
# What strict_excerpt's detectors may raise (an administrator pattern source that
# fails): the excerpt then goes on with the character masks alone.
_RULE_ERRORS = (RuntimeError, OSError, ValueError, TypeError, KeyError)


RuleSpans = Callable[[str], Iterable[Dict[str, Any]]]


def _strict_word(word: str) -> str:
    """A lowercase word stays. Any other word keeps its first character if that is a
    letter (``Ahmet`` -> ``A****``); every other character, and every digit, is '*'."""
    if word.islower() and _LOWER_WORD.fullmatch(word):
        return word
    head = word[0] if not word[0].isdigit() else "*"
    return head + "*" * (len(word) - 1)


def _deterministic_spans(text: str, rule_spans: Optional[RuleSpans]) -> List[Dict[str, Any]]:
    spans = turkish_patterns.detect(text) + layer1_patterns.detect(text)
    if rule_spans is None:
        return spans
    try:
        extra = [e for e in (rule_spans(text) or []) if isinstance(e, dict)]
    except _RULE_ERRORS:
        extra = []  # fail closed to the character masks of step 3
    return spans + extra


def strict_excerpt(context: str, findings: Sequence[Finding] = (),
                   center: Optional[Finding] = None,
                   rule_spans: Optional[RuleSpans] = None) -> str:
    """Up to :data:`EXCERPT_CHARS` of ``context``, masked so an admin sees shapes only.

    1. Values named in ``findings`` become ``[TYPE]``; ``<PII:TYPE:HASH>`` tokens stay.
    2. Every deterministic Layer 1 detector (``turkish_patterns``, ``layer1_patterns``
       and, through ``rule_spans(text) -> spans``, the administrator's custom patterns)
       runs on the rest; each match outside a token becomes its type's mask
       (``orchestrator.masker``). When ``rule_spans`` raises, step 3 still runs.
    3. Outside tokens and placeholders: an e-mail address becomes ``[EMAIL]``, a URL
       ``[URL]``, every digit ``*``, and a word that starts with a capital letter (Turkish
       letters included) keeps its first letter, the rest ``*``. A word that mixes
       digits or capitals into lowercase is masked the same way.
    4. Lowercase words and punctuation stay.

    The window is cut after masking, as in :func:`context_excerpt`. The result is
    stored in the review item only; it is never logged.
    """
    text = _replace_findings(context, list(findings))
    placeholders = sorted({re.escape(f"[{etype}]") for etype, value in findings if value},
                          key=len, reverse=True)
    keep = "|".join([_PII_PLACEHOLDER] + placeholders)
    kept = [(m.start(), m.end()) for m in re.finditer(keep, text)]
    spans = sorted(
        (s for s in _deterministic_spans(text, rule_spans)
         if isinstance(s.get("start"), int) and isinstance(s.get("end"), int)
         and s["end"] > s["start"]
         and all(s["end"] <= a or s["start"] >= b for a, b in kept)),
        key=lambda s: (s["start"], -s["end"]))
    out, pos = [], 0
    for span in spans:
        if span["start"] < pos:
            continue  # overlaps a span already masked
        out.append(text[pos:span["start"]])
        out.append(mask_entity(text[span["start"]:span["end"]], str(span.get("type") or "")))
        pos = span["end"]
    out.append(text[pos:])
    masked = "".join(out)

    def scan(match: "re.Match[str]") -> str:
        if match.group("keep"):
            return match.group(0)
        if match.group("url"):
            return URL_PLACEHOLDER
        if match.group("email"):
            return EMAIL_PLACEHOLDER
        return _strict_word(match.group("word"))

    return _window(re.sub(rf"(?P<keep>{keep}){_STRICT_REST}", scan, masked), center)


def _window(masked: str, center: Optional[Finding]) -> str:
    start = 0
    if center and center[1]:
        placeholder = f"[{center[0]}]"
        pos = masked.find(placeholder)
        if pos != -1:
            start = max(0, pos - (EXCERPT_CHARS - len(placeholder)) // 2)
    head = "…" if start > 0 else ""
    body_len = EXCERPT_CHARS - len(head)
    body = masked[start:start + body_len]
    if start + body_len < len(masked):
        body = body[:-1] + "…"
    return head + body


# Runs of digits this long or longer are masked in a picture description whether or
# not the detector flagged them: an ID or a phone number copied off a picture.
_DIGIT_RUN = re.compile(r"\d(?:[ .\-/]?\d){3,}")
DESCRIPTION_WITHHELD = "(description withheld: the PII detector was unavailable)"
# What the Layer 1 detector can raise: DetectionUnavailable (a RuntimeError), the
# network (OSError) and a malformed answer (ValueError, TypeError, KeyError). Any other
# error type reaches the caller, so the description is never stored unmasked.
_DETECT_ERRORS = (RuntimeError, OSError, ValueError, TypeError, KeyError)


def mask_description(description: Optional[str], detect: Any) -> str:
    """A picture description with the PII the Layer 1 detector finds replaced by
    ``[TYPE]``, and every run of four or more digits by ``[NUMBER]``.

    ``detect(text)`` returns spans ``{"type", "start", "end"}``. When it raises, the
    description is withheld rather than stored unmasked. The text itself is never
    logged here.
    """
    text = (description or "").strip()
    if not text:
        return "(no description)"
    try:
        spans = list(detect(text) or [])
    except _DETECT_ERRORS:  # a detector failure withholds the text
        return DESCRIPTION_WITHHELD
    out = text
    for span in sorted(spans, key=lambda e: -int(e.get("start") or 0)):
        start, end = span.get("start"), span.get("end")
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end:
            continue
        out = out[:start] + f"[{safe_type(span.get('type'))}]" + out[end:]
    return _DIGIT_RUN.sub("[NUMBER]", out)


def mask_value(value: Optional[str]) -> Optional[str]:
    """First and last character plus the length, e.g. ``"A…z (6 chars)"``."""
    if not value:
        return None
    if len(value) <= 2:
        return f"{'*' * len(value)} ({len(value)} chars)"
    return f"{value[0]}…{value[-1]} ({len(value)} chars)"


def type_counts(findings: Iterable[Finding]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for etype, _ in findings:
        counts[etype] = counts.get(etype, 0) + 1
    return counts
