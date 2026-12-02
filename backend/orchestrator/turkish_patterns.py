# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""In-zone Turkish identifier and address patterns, run after GLiNER for chat and
document text.

GLiNER is a zero-shot NER model: it scored a valid TC Kimlik No at 0.67 on the live
stack, close enough to its threshold that it can be missed. These four identifiers
have published check digits or a fixed structure, so a deterministic check finds
them reliably. Every match is validated, not just shaped:

* ``TC_KIMLIK``  11 digits, first digit not 0, both official check digits (10th and
  11th) correct.
* ``PHONE``      a Turkish number with a ``+90`` / ``0090`` / ``0`` prefix, a mobile
  ``5xx`` or a landline area code (``[2-4][1-8][02468]``, plus ``850``), and the usual
  separators (spaces, dots, dashes, parentheses). A bare 10-digit run without a
  prefix is NOT matched.
* ``IBAN``       ``TR`` + 24 digits (single spaces allowed), ISO 13616 mod-97 valid.
* ``TR_TAX_ID``  (Vergi Kimlik No) 10 digits with the official VKN check digit, and
  ONLY when ``vergi``, ``VKN`` or ``V.K.N`` appears within :data:`VKN_CONTEXT_CHARS`
  characters, because bare 10-digit numbers (record, invoice, barcode fragments) are
  everywhere in medical paperwork.
* ``ADDRESS``    a Turkish street address on one line: one to four capitalised words
  before a street marker (``Mahallesi``/``Mah.``, ``Caddesi``/``Cad.``/``Cd.``,
  ``Sokak``/``Sok.``/``Sk.``, ``Bulvarı``/``Blv.``), possibly several such parts, then a
  building number (``No:45/7``, ``No 12``, or a number right after the marker),
  optional ``Kat``/``Daire`` numbers and up to three capitalised place names after
  commas (``Beşiktaş, İstanbul``). The marker AND the number are both required, so a
  street named in running text without a number is left to GLiNER.

Why so strict: a looser regex boxes medical document headers and footers (record
numbers, dates, page numbers). Here a
number must sit on word boundaries (not inside a longer alphanumeric or dotted/slashed
token) AND pass its checksum; ``tests/unit/test_turkish_patterns.py`` keeps a list of
those header/footer shapes that must stay unmatched.

Types are canonical policy keys from ``orchestrator.entity_policy`` and matches carry
``score`` 0.99, so a checksum-valid TC Kimlik wins a merge against a low-confidence
GLiNER span of another type on the same characters.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

SCORE = 0.99
VKN_CONTEXT_CHARS = 40

# Not inside a longer token: no word character, '+', '/', or '.'-joined digits around.
_TCKN_RE = re.compile(r"(?<![\w/.+-])([1-9]\d{10})(?![\w/-]|\.\d)")
_VKN_RE = re.compile(r"(?<![\w/.+-])(\d{10})(?![\w/-]|\.\d)")
_IBAN_RE = re.compile(r"(?<![\w])[Tt][Rr][ ]?\d{2}(?:[ ]?\d){22}(?!\w)")

_NDC = r"(?:5\d{2}|[234][1-8][02468]|850)"
_SEP = r"[ .\-]?"
_SUBSCRIBER = rf"\d{{3}}{_SEP}(?:\d{{2}}{_SEP}\d{{2}}|\d{{4}})"
_PHONE_RE = re.compile(
    rf"(?<![\w+/])"
    rf"(?:"
    rf"(?:\+|00)90{_SEP}\(?{_NDC}\)?"      # +90 532 / 0090 (212) / +90-532
    rf"|\(0{_NDC}\)"                        # (0532)
    rf"|0{_SEP}\(?{_NDC}\)?"                # 0532 / 0 532 / 0(212)
    rf"){_SEP}{_SUBSCRIBER}(?![\w])"
)
_VKN_CONTEXT = re.compile(r"vergi|\bv\.?\s?k\.?\s?n\b")

# A Turkish street address on one line (no newline inside the match, so the field
# label on the line above is never part of it).
_TR_UPPER = "A-ZÇĞİÖŞÜ"
_ADDR_WORD = rf"[{_TR_UPPER}0-9][\w'’-]*\.?"
_STREET = (r"(?:Mahallesi|Mah\.|Mh\.|Caddesi|Cad\.|Cd\.|Sokağı|Sokak|Sok\.|Sk\."
           r"|Bulvarı|Blv\.|Bul\.)")
_BUILDING = r"(?:No[ \t]*[:.]?[ \t]*)?\d{1,5}[A-Za-z]?(?:[ \t]*/[ \t]*\d{1,5}[A-Za-z]?)?(?!\w)"
_FLOOR = r"(?:[ \t]*,?[ \t]*(?:Kat|Daire|D)[ \t]*[:.]?[ \t]*\d{1,4}(?!\w))"
_PLACE = rf"(?:[ \t]*,[ \t]*[{_TR_UPPER}][\w'’-]*(?:[ \t]+[{_TR_UPPER}][\w'’-]*)?)"
_ADDRESS_RE = re.compile(
    rf"(?<![\w.])(?:{_ADDR_WORD}[ \t]+){{1,4}}{_STREET}"
    rf"(?:[ \t]+(?:{_ADDR_WORD}[ \t]+){{1,4}}{_STREET})*"
    rf"[ \t]*,?[ \t]*{_BUILDING}{_FLOOR}*{_PLACE}{{0,3}}"
)


def tckn_valid(number: str) -> bool:
    """Official TC Kimlik No check: 11 digits, d1 != 0, d10 and d11 check digits."""
    if len(number) != 11 or not number.isdigit() or number[0] == "0":
        return False
    d = [int(c) for c in number]
    tenth = ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10
    eleventh = sum(d[:10]) % 10
    return d[9] == tenth and d[10] == eleventh


def vkn_valid(number: str) -> bool:
    """Official Vergi Kimlik No check digit (Gelir İdaresi Başkanlığı algorithm)."""
    if len(number) != 10 or not number.isdigit():
        return False
    total = 0
    for i in range(9):
        v = (int(number[i]) + 9 - i) % 10
        r = (v * 2 ** (9 - i)) % 9
        if v != 0 and r == 0:
            r = 9
        total += r
    return (10 - total % 10) % 10 == int(number[9])


def iban_valid(value: str) -> bool:
    """ISO 13616 mod-97 check for a Turkish IBAN (26 characters once spaces go)."""
    compact = value.replace(" ", "").upper()
    if len(compact) != 26 or not compact.startswith("TR") or not compact[2:].isdigit():
        return False
    rearranged = compact[4:] + compact[:4]
    digits = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(digits) % 97 == 1


def luhn_valid(number: str) -> bool:
    """Luhn (ISO/IEC 7812) check for a payment card number of 13 to 19 digits.

    Not used to detect cards here (GLiNER and the guardrail do that); it tells a real
    card number from a mis-read one where a model could otherwise clear the span
    (``orchestrator.span_guard``).
    """
    if not 13 <= len(number) <= 19 or not number.isdigit():
        return False
    total = 0
    for position, char in enumerate(reversed(number)):
        digit = int(char)
        if position % 2:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _fold(text: str) -> str:
    # Turkish dotted capital I lower-cases to "i" + U+0307 in Unicode; fold it to "i".
    return text.replace("İ", "i").replace("I", "i").lower()


def _entity(etype: str, text: str, start: int, end: int, raw: str) -> Dict[str, Any]:
    return {"type": etype, "text": text[start:end], "start": start, "end": end,
            "score": SCORE, "raw_type": raw}


def detect(text: str) -> List[Dict[str, Any]]:
    """Checksum-validated Turkish identifiers in ``text`` (offsets into ``text``)."""
    if not text:
        return []
    found: List[Dict[str, Any]] = []
    for m in _TCKN_RE.finditer(text):
        if tckn_valid(m.group(1)):
            found.append(_entity("TC_KIMLIK", text, m.start(1), m.end(1), "TR_PATTERN:TCKN"))
    for m in _IBAN_RE.finditer(text):
        if iban_valid(m.group(0)):
            found.append(_entity("IBAN", text, m.start(), m.end(), "TR_PATTERN:IBAN"))
    for m in _PHONE_RE.finditer(text):
        found.append(_entity("PHONE", text, m.start(), m.end(), "TR_PATTERN:PHONE"))
    for m in _VKN_RE.finditer(text):
        if not vkn_valid(m.group(1)):
            continue
        window = _fold(text[max(0, m.start() - VKN_CONTEXT_CHARS):m.end() + VKN_CONTEXT_CHARS])
        if _VKN_CONTEXT.search(window):
            found.append(_entity("TR_TAX_ID", text, m.start(1), m.end(1), "TR_PATTERN:VKN"))
    for m in _ADDRESS_RE.finditer(text):
        found.append(_entity("ADDRESS", text, m.start(), m.end(), "TR_PATTERN:ADDRESS"))
    found.sort(key=lambda e: e["start"])
    return found
