# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Field label words: the words of a form label such as ``Name``, ``Patient Name``,
``Öğrenci / Student`` or ``Rehberlik Notu``.

A label names a field; the value after it is the personal data. The Bedrock Guardrail
sometimes reads a label as a name (``Öğrenci`` after ``Rehberlik Notu``). Layer 2 does
not count a NAME finding whose words are all label words (``orchestrator.bedrock_client``);
a finding with any other word, a digit or a token still blocks.

Report field words (:data:`FIELD_WORDS`: ``Gross``, ``Description``, ``Specimen``,
``Diagnosis``) count only inside a field label that ends with a colon on the same
line (``Gross Description:``), because some of them are also surnames: ``Dr. Gross``
is not a label (:func:`in_colon_label`).

The defaults below are the shipped lists; an admin can turn words off or add words on
the admin page (``orchestrator.word_lists``). The list holds label words only. Words that are also common given names or surnames
(``Anne``, ``Veli``, ``Uzman``) are left out on purpose, so a finding with them blocks.
Words are compared in :func:`fold` form (lowercase, Turkish dotted and dotless i
folded to ``i``, other Turkish letters folded to their ASCII base letter).
"""
from __future__ import annotations

import re
from typing import FrozenSet

from orchestrator import word_lists

_FOLD = str.maketrans({"İ": "i", "I": "i", "ı": "i", "ç": "c", "Ç": "c", "ğ": "g",
                       "Ğ": "g", "ö": "o", "Ö": "o", "ş": "s", "Ş": "s", "ü": "u",
                       "Ü": "u"})


def fold(word: str) -> str:
    """``word`` lowercased with Turkish letters folded (``Öğrenci`` -> ``ogrenci``)."""
    return word.translate(_FOLD).lower()


_WORDS = (
    # English
    "name", "names", "full", "first", "middle", "last", "given", "family", "surname",
    "maiden", "patient", "patients", "student", "students", "customer", "client",
    "employee", "applicant", "insured", "holder", "policyholder", "account", "card",
    "cardholder", "subscriber", "beneficiary", "guardian", "contact", "person",
    "recipient", "physician", "doctor", "attending", "ordering", "referring",
    "treating", "note", "notes", "record", "records", "information", "details",
    "report", "data", "of",
    # Turkish
    "ad", "adi", "soyad", "soyadi", "isim", "ismi", "soyisim", "hasta", "hastanin",
    "ogrenci", "ogrencinin", "musteri", "abone", "sigortali", "police", "sahibi",
    "kart", "hesap", "hekim", "hekimi", "doktor", "doktoru", "sorumlu", "not", "notu",
    "notlari", "bilgi", "bilgileri", "bilgisi", "kayit", "kaydi", "belgesi", "rapor",
    "raporu", "ve", "iletisim", "yil", "yili", "telefon", "telefonu", "adres", "adresi",
    "eposta", "kurum", "okul", "sinif", "bolum", "bolumu",
    # Accreditation acronyms printed as labels
    "clia",
)
LABEL_WORDS: FrozenSet[str] = frozenset(_WORDS)

_FIELD_WORDS = (
    # English report fields
    "gross", "description", "specimen", "specimens", "diagnosis", "diagnoses",
    "pathologic", "pathological", "pathology", "clinical", "history", "collected",
    "received", "initiated", "testing", "test", "tests", "method", "methods", "result",
    "results", "interpretation", "comment", "comments", "findings", "impression",
    "procedure", "site", "source", "type", "date", "time", "id", "number", "no",
    "ordered", "by", "tissue", "block", "sample", "microscopic", "macroscopic", "final",
    "summary", "indication", "status", "accession", "case", "reason", "requested",
    "reported", "signed", "address", "phone", "email", "fax", "sex", "gender", "age",
    "birth", "dob", "code", "level", "grade", "stage", "primary", "secondary",
    # Turkish report fields
    "tani", "tanisi", "aciklama", "aciklamasi", "makroskopi", "makroskopik",
    "mikroskopi", "mikroskopik", "ornek", "numune", "tarih", "tarihi", "yontem",
    "yontemi", "sonuc", "sonucu", "yorum", "bulgular", "bulgu", "turu", "tipi", "no",
    "numarasi", "kodu", "durum", "durumu", "cinsiyet", "yas", "dogum", "adres",
    "telefon", "eposta",
)
# Defaults of the editable "report field words" list (orchestrator.word_lists).
REPORT_FIELD_WORDS: FrozenSet[str] = frozenset(_FIELD_WORDS)
FIELD_WORDS: FrozenSet[str] = REPORT_FIELD_WORDS | LABEL_WORDS
# A field label is at most this many words before its colon.
LABEL_MAX_WORDS = 5

# Characters that separate the words of a label ("Öğrenci / Student", "Adı-Soyadı:").
_SEPARATORS = re.compile(r"[\s/:·•\-–—,;.()]+")


def label_words() -> FrozenSet[str]:
    """The form label words in use: :data:`LABEL_WORDS` with the admin changes."""
    return word_lists.effective("layer2_label_words", LABEL_WORDS)


def report_field_words() -> FrozenSet[str]:
    """The report field words in use: :data:`REPORT_FIELD_WORDS` with the admin changes."""
    return word_lists.effective("layer2_field_words", REPORT_FIELD_WORDS)


def is_label_word(word: str) -> bool:
    """True when ``word`` (letters only) is a field label word."""
    return bool(word) and word.isalpha() and fold(word) in label_words()


def only_label_words(segment: str) -> bool:
    """True when ``segment`` has at least one word and every word in it is a label
    word. A digit, a token, a mask or any other word makes it False."""
    words = [w for w in _SEPARATORS.split(segment or "") if w]
    return bool(words) and all(is_label_word(w) for w in words)


def _field_word(word: str) -> bool:
    key = fold(word) if word and word.isalpha() else ""
    return bool(key) and (key in label_words() or key in report_field_words())


def in_colon_label(text: str, start: int, end: int) -> bool:
    """True when ``text[start:end]`` (whole words) is part of a field label: the words
    from ``start`` to the next colon on the same line are all field words (label
    words or report field words), at most :data:`LABEL_MAX_WORDS` of them, and the
    colon follows within that label (``Gross`` in ``Gross Description: 1 (A)``).
    ``Dr. Gross`` (no colon after it) and ``Martha Rivera Notes:`` (a name word in
    the label) are not labels."""
    line_end = text.find("\n", end)
    line_end = len(text) if line_end < 0 else line_end
    colon = text.find(":", start, line_end)
    if colon < end:
        return False
    words = [w for w in _SEPARATORS.split(text[start:colon]) if w]
    return 0 < len(words) <= LABEL_MAX_WORDS and all(_field_word(w) for w in words)
