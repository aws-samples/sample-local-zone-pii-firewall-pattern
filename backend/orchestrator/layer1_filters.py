# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Plausibility filters for Layer 1 spans: pure functions over spans, no I/O.

GLiNER is a zero-shot model. On medical and laboratory reports it labels gene symbols,
role words and accreditation numbers as personal data. These filters run on the merged
Layer 1 spans and drop or trim the spans that cannot be what their type says.

:func:`filter_spans` runs on every Layer 1 result (chat and document text):

1. ``NAME`` with a digit. A name span whose text holds a digit (``PIK3CA``,
   ``CDH1 gene``, ``ARID1A``) is dropped.
2. ``LICENSE_PLATE`` without a plate shape or label. A plate span is kept only when its
   text has one of the shapes in :func:`plate_shape`, or a plate label (``plaka``,
   ``plakası``, ``plate``, ``licence plate``, ``license plate``, ``registration``) is
   in the span or within :data:`LABEL_CONTEXT_CHARS` characters before it. Gene
   symbols such as ``SUZ12``, ``STAT5B``, ``SBDS`` or ``SET`` have neither.
3. Accreditation and facility numbers. A span that lies on a ``CLIA``, ``CAP``,
   ``ISO``, ``Facility NPI`` / ``NPI facility``, ``Accreditation`` or ``Akreditasyon``
   label and the value directly after it (``CAP 8264013``, ``CLIA 05D2047316``) is
   dropped, whatever its type: the value names a laboratory, not a person. A bare
   ``NPI`` label names a person's provider number and is not on this list.
3b. Number and code types without digits. A span of an identifier or number type
   (:data:`DIGIT_TYPES`: national ID, tax ID, passport, card, account, phone, postal
   code, patient or student number and the like) with fewer than two digits is
   dropped: citation initials (``N.S.A.``) or a word are not an ID. An IP or MAC
   address span needs a digit or two colons, so a web address
   (``www.example.com/ip``) is not an IP address.

:func:`document_names` runs on document text only (uploads). People type names in
lowercase in a chat message, so chat text keeps every name span:

4. A ``NAME`` span needs a name part: a word that starts with an uppercase letter and
   is not a role or common word (:data:`ROLE_WORDS`, :data:`COMMON_WORDS`,
   :data:`ABBREVIATIONS`). A span without one (``patient``, ``PATIENT``,
   ``treating physician``, ``Customer``) is dropped. Words that are not name parts
   are trimmed off both ends, so the span covers exactly the name:
   ``endocrine therapy ER Varden, G.`` becomes ``Varden, G.`` and
   ``Patient Ahmet Yılmaz`` becomes ``Ahmet Yılmaz``. A lowercase name particle
   (``van``, ``de``, ``bin``, ...) at the start is kept when a name part follows it.
   An ALL-CAPS word is a name part unless it is a role or common word
   (``PATIENT TEST`` becomes ``TEST``).

A span produced by a deterministic detector (a Turkish or Layer 1 pattern, or an
administrator's custom pattern, ``span_guard.from_deterministic_detector``) is never
dropped or trimmed by these filters. Spans without valid offsets and entries that are
not dicts pass through unchanged. The functions never log span text.
"""
from __future__ import annotations

import re
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

from orchestrator import word_lists
from orchestrator.entity_policy import normalize_type
from orchestrator.span_guard import from_deterministic_detector

LABEL_CONTEXT_CHARS = 40

# Words that name a role, not a person (English and Turkish), and the words that come
# with them in report text. Stored and compared in the :func:`_key` form (lowercase,
# Turkish dotted and dotless i folded to ``i``).
ROLE_WORDS = frozenset({
    # English
    "patient", "patients", "physician", "physicians", "doctor", "doctors", "nurse",
    "nurses", "pathologist", "pathologists", "technician", "technicians",
    "technologist", "technologists", "customer", "customers", "client", "clients",
    "user", "users", "member", "members", "subscriber", "subscribers", "director",
    "directors", "surgeon", "surgeons", "oncologist", "oncologists", "radiologist",
    "radiologists", "clinician", "clinicians", "provider", "providers", "employee",
    "employees", "applicant", "applicants", "guardian", "caregiver", "staff",
    "treating", "board", "certified", "laboratory", "lab", "attending", "referring",
    "ordering",
    # Turkish
    "hasta", "hastalar", "hastanin", "hastaya", "hastayi", "doktor", "doktoru",
    "doktorlar", "hekim", "hekimi", "hekimler", "hemsire", "hemşire", "musteri",
    "müşteri", "müşterisi", "müşteriler", "abone", "aboneler", "kullanici",
    "kullanicilar", "üye", "üyeler", "yönetici", "yöneticisi", "uzman", "teknisyen",
    "tekniker", "laborant", "patolog", "sorumlu",
})

# Titles, credentials and report words that sit next to a name but are not part of it
# (same :func:`_key` form).
COMMON_WORDS = frozenset({
    "mr", "mrs", "ms", "miss", "dr", "prof", "medical", "clinical", "therapy",
    "endocrine", "gene", "genes", "report", "sayin", "bay", "bayan", "bey", "hanim",
    "doç", "doc", "uzm", "op",
})

# Abbreviations that are not name parts, matched case-sensitively so that a surname
# with the same letters in title case (``Er``) stays a name part.
ABBREVIATIONS = frozenset({"ER", "PR", "MD", "PhD", "RN", "DDS", "MSc", "BSc"})

# Lowercase particles that belong to the name that follows them.
NAME_PARTICLES = frozenset({
    "van", "von", "de", "der", "den", "del", "della", "da", "di", "du", "la", "le",
    "bin", "ibn", "al", "el", "ten", "ter",
})

_TOKEN = re.compile(r"\S+")
_EDGE_PUNCT = ".,;:()[]{}\"'“”‘’«»"
_TRAILING_PUNCT = " \t\n,;:"

# --------------------------------------------------------------------------
# Plate shapes (filter rule 2)
# Turkish: province code 01-81, one to three letters, two to four digits.
_TR_PLATE = re.compile(r"(?:0[1-9]|[1-7]\d|8[01])\s?[A-Z]{1,3}\s?\d{2,4}")
# General: uppercase letters and digits, single spaces or dashes allowed between them.
_GENERAL_PLATE = re.compile(r"[A-Z0-9]+(?:[ -][A-Z0-9]+)*")
# Gene/symbol shape: uppercase letters, a digit tail and at most one trailing letter,
# written without a separator (SUZ12, STAT5B, ZNF217).
_SYMBOL_SHAPE = re.compile(r"[A-Z]{2,}\d+[A-Z]?")
_PLATE_LABEL = re.compile(r"\b(?:plaka\w*|plates?|registration)\b")

# --------------------------------------------------------------------------
# Accreditation labels (filter rule 3). Acronyms are matched in upper case only.
_ACCRED_LABEL = (r"(?:\bCLIA\b|\bCAP\b|\bISO\b|\b[Ff]acility[ \t]+NPI\b"
                 r"|\bNPI[ \t-]+[Ff]acility\b|\b(?i:accreditation|akreditasyon)\b)")
_ACCRED_RE = re.compile(
    _ACCRED_LABEL + r"(?:[ \t-]+" + _ACCRED_LABEL + r")*"
    r"(?:[ \t]*(?i:no\b\.?|number\b|numaras[ıi]\b|id\b|\#))?[ \t]*[:#]?[ \t]*"
    r"(?P<value>[A-Za-z0-9](?:[A-Za-z0-9./:-]*[A-Za-z0-9])?)")


def _key(word: str) -> str:
    """Lowercase form for the word lists (Turkish dotted and dotless i folded)."""
    return word.replace("İ", "i").replace("I", "i").lower().replace("ı", "i")


def _bounds(entity: Dict[str, Any], text: str) -> Optional[Tuple[int, int]]:
    try:
        start, end = int(entity["start"]), int(entity["end"])
    except (KeyError, TypeError, ValueError):
        return None
    if not 0 <= start < end <= len(text):
        return None
    return start, end


def _role_or_common(core: str) -> bool:
    if core in ABBREVIATIONS:
        return True
    key = _key(core)
    return key in role_words() or key in common_words()


def role_words() -> FrozenSet[str]:
    """The role words in use: :data:`ROLE_WORDS` with the admin changes."""
    return word_lists.effective("layer1_role_words", ROLE_WORDS)


def common_words() -> FrozenSet[str]:
    """The title and report words in use: :data:`COMMON_WORDS` with the admin changes."""
    return word_lists.effective("layer1_common_words", COMMON_WORDS)


def _core(token: str) -> str:
    return token.strip(_EDGE_PUNCT)


def is_name_part(token: str) -> bool:
    """True when ``token`` starts with an uppercase letter and is not a role or common word."""
    core = _core(token)
    letters = [ch for ch in core if ch.isalpha()]
    if not letters or not letters[0].isupper():
        return False
    return not _role_or_common(core)


def _particle(token: str) -> bool:
    return _key(_core(token)) in NAME_PARTICLES and _core(token).islower()


def only_common_words(segment: str) -> bool:
    """True when ``segment`` has at least one word and every word in it is a title,
    credential or report word that Layer 1 keeps outside a name span
    (:data:`COMMON_WORDS` with the admin changes, :data:`ABBREVIATIONS`).

    ``Dr.``, ``Prof``, ``Sayın``, ``MD`` are such words; a given name, a surname, a
    role word, a digit or a token is not. Layer 2 uses it for a NAME finding beside a
    person-name token (``orchestrator.bedrock_client``).
    """
    words = [_core(tok) for tok in _TOKEN.findall(segment or "")]
    words = [w for w in words if w]
    return bool(words) and all(w.isalpha() and _role_or_common(w) and
                               _key(w) not in role_words() for w in words)


# --------------------------------------------------------------------------
# All media
def _name_has_digit(entity: Dict[str, Any], value: str) -> bool:
    return normalize_type(entity.get("type")) == "NAME" and any(ch.isdigit() for ch in value)


# Types whose values are numbers or codes with digits (filter rule 3b).
DIGIT_TYPES = frozenset({
    "NATIONAL_ID", "SSN", "TC_KIMLIK", "TR_TAX_ID", "PASSPORT_NUMBER", "DRIVER_ID",
    "BANK_ACCOUNT", "IBAN", "CREDIT_CARD", "CREDIT_CARD_CVV", "CREDIT_CARD_EXPIRY", "PIN",
    "PHONE", "DEVICE_ID", "PATIENT_ID", "STUDENT_ID", "INSURANCE_ID", "ZIP_CODE",
    "VEHICLE_ID",
})
_NETWORK_TYPES = frozenset({"IP_ADDRESS", "MAC_ADDRESS"})


def _implausible_number(entity: Dict[str, Any], value: str) -> bool:
    """True for an identifier span without the digits its type needs (rule 3b)."""
    etype = normalize_type(entity.get("type"))
    digits = sum(ch.isdigit() for ch in value)
    if etype in DIGIT_TYPES:
        return digits < 2
    if etype in _NETWORK_TYPES:
        return digits == 0 and value.count(":") < 2
    return False


def plate_shape(value: str) -> bool:
    """True when ``value`` has an accepted licence plate shape (module docstring).

    * Turkish ``34 ABC 123``, ``06 AB 1234``, ``34ABC123`` (province 01-81).
    * General: uppercase letters and digits, 5 to 8 characters without separators, at
      least two digits and two letters, and not a symbol written as letters with a
      digit tail and no separator: ``7ABC123``, ``AB12 CDE``, ``B-MW 1234``,
      ``ABC 123`` are plates; ``SUZ12``, ``STAT5B``, ``ZNF217`` are not.
    """
    value = (value or "").strip()
    if _TR_PLATE.fullmatch(value):
        return True
    if not _GENERAL_PLATE.fullmatch(value):
        return False
    compact = re.sub(r"[ -]", "", value)
    digits = sum(ch.isdigit() for ch in compact)
    letters = sum(ch.isalpha() for ch in compact)
    if not (5 <= len(compact) <= 8 and digits >= 2 and letters >= 2):
        return False
    return not _SYMBOL_SHAPE.fullmatch(value)


def _plate_labelled(text: str, start: int, end: int) -> bool:
    window = _key(text[max(0, start - LABEL_CONTEXT_CHARS):end])
    return bool(_PLATE_LABEL.search(window))


def _implausible_plate(entity: Dict[str, Any], text: str, start: int, end: int) -> bool:
    if normalize_type(entity.get("type")) != "LICENSE_PLATE":
        return False
    return not (plate_shape(text[start:end]) or _plate_labelled(text, start, end))


def accreditation_values(text: str) -> List[Tuple[int, int, int]]:
    """``(label start, value start, value end)`` for each accreditation or facility
    number in ``text``. The value holds at least one digit."""
    found = []
    for match in _ACCRED_RE.finditer(text or ""):
        if any(ch.isdigit() for ch in match.group("value")):
            found.append((match.start(), match.start("value"), match.end("value")))
    return found


def _on_accreditation(start: int, end: int, values: Sequence[Tuple[int, int, int]]) -> bool:
    return any(label <= start and end <= v_end and start < v_end and end > v_start
               for label, v_start, v_end in values)


def filter_spans(text: str, entities: Sequence[Any]) -> List[Any]:
    """Drop implausible NAME, LICENSE_PLATE and number-type spans and spans on
    accreditation numbers (rules 1-3b of the module docstring). Order is preserved."""
    text = text or ""
    accreditation = accreditation_values(text)
    kept: List[Any] = []
    for entity in entities or []:
        if not isinstance(entity, dict) or from_deterministic_detector(entity):
            kept.append(entity)
            continue
        bounds = _bounds(entity, text)
        if bounds is None:
            kept.append(entity)
            continue
        start, end = bounds
        if _name_has_digit(entity, text[start:end]) \
                or _implausible_number(entity, text[start:end]) \
                or _implausible_plate(entity, text, start, end) \
                or _on_accreditation(start, end, accreditation):
            continue
        kept.append(entity)
    return kept


# --------------------------------------------------------------------------
# Documents only
def name_range(text: str, start: int, end: int) -> Optional[Tuple[int, int]]:
    """The part of ``text[start:end]`` that is a name (rule 4), or None when there is
    no name part in it."""
    tokens = [(start + m.start(), start + m.end(), m.group(0))
              for m in _TOKEN.finditer(text[start:end])]
    if not any(is_name_part(tok) for _s, _e, tok in tokens):
        return None
    first = 0
    while not is_name_part(tokens[first][2]) and not (
            _particle(tokens[first][2]) and first + 1 < len(tokens)
            and is_name_part(tokens[first + 1][2])):
        first += 1
    last = len(tokens) - 1
    while not is_name_part(tokens[last][2]):
        last -= 1
    new_start, new_end = tokens[first][0], tokens[last][1]
    # A leading bracket or quote and a trailing comma stay outside the name.
    while new_start < new_end and text[new_start] in "([{\"'“‘«":
        new_start += 1
    while new_end > new_start and text[new_end - 1] in _TRAILING_PUNCT:
        new_end -= 1
    return new_start, new_end


def document_names(text: str, entities: Sequence[Any]) -> List[Any]:
    """Drop NAME spans with no name part and trim role and common words off the
    ends of the others (rule 4 of the module docstring). Document text only."""
    text = text or ""
    kept: List[Any] = []
    for entity in entities or []:
        if not isinstance(entity, dict) or from_deterministic_detector(entity) \
                or normalize_type(entity.get("type")) != "NAME":
            kept.append(entity)
            continue
        bounds = _bounds(entity, text)
        if bounds is None:
            kept.append(entity)
            continue
        trimmed = name_range(text, *bounds)
        if trimmed is None:
            continue
        if trimmed != bounds:
            entity = {**entity, "start": trimmed[0], "end": trimmed[1],
                      "text": text[trimmed[0]:trimmed[1]]}
        kept.append(entity)
    return kept


# A picture line the upload adds to the document text (orchestrator.picture_refs):
# "[Picture ... on page N: <description>. ...]" on a line of its own.
_PICTURE_LINE = re.compile(r"^\[Picture [^\n]*\]$", re.MULTILINE)


def picture_line_names(text: str, entities: Sequence[Any]) -> List[Any]:
    """Chat text: the document-only name rule (:func:`document_names`) for the NAME
    spans that lie inside a picture line of an attached document. A picture
    description is model-written prose ("close-up portrait of a tabby cat"), so a span
    in it needs a name part like any document text; spans elsewhere are unchanged.
    Order is preserved."""
    text = text or ""
    lines = [(m.start(), m.end()) for m in _PICTURE_LINE.finditer(text)]
    if not lines:
        return list(entities or [])
    out: List[Any] = []
    for entity in entities or []:
        bounds = _bounds(entity, text) if isinstance(entity, dict) else None
        inside = bounds is not None and any(s <= bounds[0] and bounds[1] <= e
                                            for s, e in lines)
        if not inside or normalize_type(entity.get("type")) != "NAME":
            out.append(entity)
            continue
        out.extend(document_names(text, [entity]))
    return out


def role_only_names(text: str, entities: Sequence[Any]) -> List[Any]:
    """Drop NAME spans whose every word is a role, title or report word (in any case:
    ``customer``, ``the patient``, ``Doktor``). Chat text: a lowercase name is kept
    (it is not a role word), and spans from a deterministic detector are kept."""
    text = text or ""
    kept: List[Any] = []
    for entity in entities or []:
        if not isinstance(entity, dict) or from_deterministic_detector(entity) \
                or normalize_type(entity.get("type")) != "NAME":
            kept.append(entity)
            continue
        bounds = _bounds(entity, text)
        if bounds is None:
            kept.append(entity)
            continue
        words = [_core(tok) for tok in _TOKEN.findall(text[bounds[0]:bounds[1]])]
        words = [w[:-2] if w.lower().endswith(("'s", "’s")) else w for w in words]
        words = [w for w in words if w]
        if words and all(_role_or_common(w) or _key(w) in ("the", "a", "an", "my", "our", "your")
                         for w in words):
            continue
        kept.append(entity)
    return kept
