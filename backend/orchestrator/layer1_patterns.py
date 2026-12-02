# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""In-zone identifier patterns that are not Turkish-specific, run after GLiNER for chat
and document text (next to ``orchestrator.turkish_patterns``).

The upload's Layer 3 check refused pages where these values were still in the clear
after GLiNER: GLiNER has no label for them. Each pattern is anchored on a
field label or on a shape no other text has, so a bare number is left alone:

* ``DEVICE_ID``     an IMEI (15 digits) or IMEISV (16 digits), single spaces or dashes
  allowed between digit groups, and ONLY when ``IMEI`` (or ``IMEISV``) appears within
  :data:`LABEL_CONTEXT_CHARS` characters before it. The Luhn check digit is not
  required: the label is the anchor, and a mistyped or test IMEI on a subscriber's
  record is still that subscriber's device number.
* ``ADDRESS``       a geographic coordinate pair in decimal degrees: latitude 0-90 and
  longitude 0-180, each with at least three decimals. Either both carry a degree sign
  (``41.0082° K, 28.9784° D``, with an optional hemisphere letter N/S/E/W or the
  Turkish K/G/D/B), or a label (``koordinat``, ``konum``, ``GPS``, ``enlem``,
  ``boylam``, ``coordinates``, ``location``, ``lat``) appears within
  :data:`LABEL_CONTEXT_CHARS` characters before the pair. A location pinned to a
  person is an address for the policy (the guardrail's ADDRESS covers location text).
* ``STUDENT_ID``    the value after an ``Öğrenci No`` / ``Öğrenci Numarası`` /
  ``Student No|Number|ID`` label,
* ``INSURANCE_ID``  the value after a ``Poliçe No`` / ``Poliçe Numarası`` /
  ``Sigorta No`` / ``Policy No|Number`` label:
* ``PATIENT_ID``    the value after a ``Patient ID|No|Number`` / ``MRN`` /
  ``Medical Record No|Number`` / ``Case No|Number`` / ``Hasta No`` / ``Protokol No`` /
  ``Dosya No`` label (``Numarası`` for ``No`` in the Turkish labels):
  for these three, the value is on the same line or the next one, and is one token of
  letters, digits, ``-`` and ``/`` with at least four digits.
* ``DATE_OF_BIRTH`` a date after a ``Date of Birth`` / ``Birth Date`` / ``DOB`` /
  ``Doğum Tarihi`` label, on the same line or the next one: ``12.03.1980``,
  ``12/03/80``, ``1980-03-12``, ``12 March 1980``, ``12 Mart 1980`` or
  ``March 12, 1980``. A date without such a label is left to GLiNER.
* ``NAME``          a cited author: two or more ``Surname, Initials`` items in a row
  (``Pellow, GW, Tam, M.``), or one followed by ``et al`` or by an author written
  initials first (``Varden, G., M. M. Rowan``) (:func:`citation_names`).
* ``NAME``          the value after a name field label: ``Name``, ``Full Name``,
  ``Patient``, ``Patient Name``, ``Student``, ``Customer``, ``Physician`` and the
  like, and ``Ad Soyad``, ``Adı Soyadı``, ``Hasta``, ``Hasta Adı``, ``Öğrenci``,
  ``Müşteri``, ``Abone``, ``Hekim`` and the like (:data:`NAME_LABELS`). The label starts
  its line. Either a colon follows it and the value is on the same line (or, when
  nothing follows the colon, the next one), or the label is the whole line and the
  value is the whole next line. The value is one to :data:`NAME_MAX_WORDS` words of
  letters (with ``.``, ``'`` and ``-``) that ends at the line end, at a wide gap or
  at the next ``Label:``; at least one word is capitalized and is not a placeholder
  such as ``Unknown`` or ``Female`` (:data:`NAME_PLACEHOLDERS`). A value on its own
  line under a label with no colon needs two words, and a bare ``Name`` line is not
  a label there (a table header). A bilingual label (``Hasta / Patient``) is one
  label, and a value with a section heading word (``Specimen Information``) is the
  next heading, not a name (:data:`NAME_HEADING_WORDS`). The words of the value are taken as they are, so a
  test name such as ``PATIENT TEST`` stays one name span.

:func:`extend_names_before_initials` also runs on the merged Layer 1 spans. In the
citation form ``Surname, I.`` (``Kestrel, M.``, ``Fenwick, R.C.``) a name span that holds
only initials grows back over the capitalized surname directly before the comma, so the
author is one name span; the detector sometimes finds only the initials there. A name
span that already covers the surname (sometimes with the word before it) is joined in.

:func:`extend_addresses` runs on the merged Layer 1 spans. An ADDRESS (or
STREET_ADDRESS) span that is directly followed by the place part of the address grows
over it, so the city and postal code are covered by the same span:

* US: ``, City[ City[ City]], ST 12345`` or ``12345-6789``, where ST is a two-letter
  state or territory code from :data:`US_STATES` and City is capitalised words;
* Turkish: an optional postal code, an optional district and one of the 81 province
  names (:data:`TR_PROVINCES`): ``, 06420 Çankaya/Ankara``, ``Kadıköy / İstanbul``,
  ``34710 Kadıköy İstanbul``.

Between the address and the place part only a comma, a bullet, a dash or a slash,
spaces and at most one line break are allowed. A place part with no address span
right before it is not touched by this rule.

Matches carry ``score`` 0.99 and a ``raw_type`` starting with ``L1_PATTERN:``, which
``orchestrator.span_guard`` treats as deterministic, so a match wins an overlap with a
GLiNER span and is never sent to the low-confidence checker.
"""
from __future__ import annotations

import re
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

from orchestrator import word_lists
from orchestrator.entity_policy import normalize_type
from orchestrator.span_guard import from_deterministic_detector

SCORE = 0.99
LABEL_CONTEXT_CHARS = 40
RAW_PREFIX = "L1_PATTERN:"
TYPES = ("DEVICE_ID", "ADDRESS", "STUDENT_ID", "INSURANCE_ID", "PATIENT_ID",
         "DATE_OF_BIRTH", "NAME", "EMAIL", "USERNAME")

_IMEI_RE = re.compile(r"(?<![\w/.+-])(\d(?:[ -]?\d){14,15})(?![\w/-]|\.\d)")
_IMEI_LABEL = re.compile(r"\bimei(?:sv)?\b")

_HEMI_LAT = r"[NSKG]"
_HEMI_LON = r"[EWDB]"
_LAT = r"[-+]?\d{1,2}\.\d{3,}"
_LON = r"[-+]?\d{1,3}\.\d{3,}"
_COORD_DEGREE_RE = re.compile(
    rf"(?<![\w.])({_LAT})[ \t]*°[ \t]*(?:{_HEMI_LAT}\b)?[ \t]*[,;]?[ \t]*"
    rf"({_LON})[ \t]*°(?:[ \t]*{_HEMI_LON}\b)?"
)
_COORD_PLAIN_RE = re.compile(rf"(?<![\w.])({_LAT})[ \t]*[,;][ \t]*({_LON})(?![\w.])")
_COORD_LABEL = re.compile(r"koordinat|konum|\bgps\b|enlem|boylam|coordinate|location|\blat\b")

# Matched on the folded text (:func:`_fold`, same length), so a label is found in any
# case, "ÖĞRENCİ NO" included. The value may sit on the line after its label.
_VALUE = r"\.?[ \t]*:?[ \t]*\n?[ \t]*(?P<value>[a-z0-9][a-z0-9/-]{3,24})(?![\w/-])"
_LABELLED_IDS = (
    ("STUDENT_ID", re.compile(
        r"(?:[öo][ğg]renc[iı][ \t]+(?:no|numaras[ıi])|student[ \t]+(?:no|number|id))"
        + _VALUE)),
    ("INSURANCE_ID", re.compile(
        r"(?:poli[çc]e[ \t]+(?:no|numaras[ıi])|sigorta[ \t]+no|policy[ \t]+(?:no|number))"
        + _VALUE)),
    ("PATIENT_ID", re.compile(
        r"(?:\bpatient[ \t]+(?:id|no|number)|\bmrn|\bmedical[ \t]+record[ \t]+(?:no|number)"
        r"|\bcase[ \t]+(?:no|number)|\b(?:hasta|protokol|dosya)[ \t]+(?:no|numaras[ıi]))"
        + _VALUE)),
)

# A date after a date-of-birth label (folded text). The value may sit on the next line.
_MONTH = (r"(?:january|february|march|april|may|june|july|august|september|october"
          r"|november|december|sept|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec"
          r"|ocak|[şs]ubat|mart|nisan|may[ıi]s|haziran|temmuz|a[ğg]ustos|eyl[üu]l|ekim"
          r"|kas[ıi]m|aral[ıi]k)")
_DATE = (r"(?:\d{1,2}[./-]\d{1,2}[./-](?:\d{4}|\d{2})"
         r"|\d{4}[./-]\d{1,2}[./-]\d{1,2}"
         rf"|\d{{1,2}}[ \t.]+{_MONTH}\.?[ \t,]+\d{{4}}"
         rf"|{_MONTH}\.?[ \t]+\d{{1,2}}(?:st|nd|rd|th)?,?[ \t]+\d{{4}})(?![\w./-])")
_DOB_RE = re.compile(
    r"(?:\bdate[ \t]+of[ \t]+birth|\bbirth[ \t]*date|\bd\.?o\.?b\b|do[ğg]um[ \t]+tarih[iı])"
    rf"\.?[ \t]*[:-]?[ \t]*\n?[ \t]*(?P<value>{_DATE})")

# A name after a name field label (folded text, so "ADI SOYADI" and "Adı Soyadı" match).
NAME_MAX_WORDS = 5
NAME_LABELS: FrozenSet[str] = frozenset((
    # English
    "full name", "patient name", "patient's name", "patient", "customer name", "customer",
    "client name", "client", "student name", "student", "employee name", "employee",
    "applicant name", "applicant", "insured name", "insured", "policy holder",
    "policyholder", "account holder", "account name", "card holder", "cardholder name",
    "cardholder", "subscriber name", "subscriber", "beneficiary", "guardian name",
    "guardian", "contact name", "contact person", "recipient name", "recipient",
    "attending physician", "ordering physician", "referring physician",
    "treating physician", "physician", "doctor", "first name", "given name",
    "middle name", "last name", "family name", "surname", "maiden name",
    "mother's name", "father's name", "name",
    # Turkish (each letter also matches its plain form: "adi" for "adı")
    "adı soyadı", "ad soyad", "ad-soyad", "ad ve soyad", "isim soyisim",
    "hasta adı soyadı", "hasta adı", "hastanın adı", "hasta",
    "öğrenci adı soyadı", "öğrenci adı", "öğrenci",
    "müşteri adı", "müşteri", "abone adı", "abone",
    "sigortalı adı", "sigortalı", "poliçe sahibi", "kart sahibi",
    "hesap sahibi", "veli adı", "veli", "anne adı", "baba adı",
    "sorumlu hekim", "hekim", "doktor", "soyadı", "adı", "isim",
))
# A bare "Name" line is a table header more often than a label (value on the next line).
_NAME_HEADER_ONLY = frozenset({"name"})
NAME_PLACEHOLDERS = frozenset({
    "unknown", "n/a", "na", "none", "not", "provided", "available", "applicable", "see",
    "below", "above", "yes", "no", "male", "female", "other", "test", "sample",
    "erkek", "kadın", "kadin", "bilinmiyor", "yok", "belirtilmemiş", "belirtilmemis",
})
# Section heading and field label words: a value with one of them is the next heading
# or label, not a name ("Patient" above "Specimen Information" in a two-column header).
NAME_HEADING_WORDS = frozenset({
    "information", "info", "details", "detail", "specimen", "ordered", "report", "record",
    "records", "data", "section", "summary", "history", "results", "result", "contact",
    "address", "bilgileri", "bilgiler", "bilgisi", "bilgi", "kimliği", "kimligi",
    "sonuç", "sonuçları", "iletişim", "adres", "kayıt", "kayit",
    # Field label words: the line is the next label ("Kan Grubu", "Doğum Tarihi").
    "date", "number", "phone", "email", "type", "status", "group", "grubu", "tarihi",
    "numarası", "numarasi", "kimlik", "telefon", "tipi", "durumu", "bölüm", "bolum",
})
# A Turkish letter in a label also matches its plain form, and the reverse ("öğrenci"
# matches "ogrenci", "adi" matches "adı"); spaces match any run of spaces or tabs.
_LABEL_LETTERS = {"ı": "[ıi]", "i": "[ıi]", "ö": "[öo]", "o": "[öo]", "ü": "[üu]",
                  "u": "[üu]", "ş": "[şs]", "s": "[şs]", "ç": "[çc]", "c": "[çc]",
                  "ğ": "[ğg]", "g": "[ğg]"}
_label_re_cache: Dict[FrozenSet[str], "re.Pattern[str]"] = {}


def fold_label(label: str) -> str:
    """A name label in its stored form: folded case, single spaces."""
    return " ".join(_fold(label).split())


def _label_regex(label: str) -> str:
    return "".join("[ \\t]+" if ch == " " else _LABEL_LETTERS.get(ch, re.escape(ch))
                   for ch in fold_label(label))


def name_labels() -> FrozenSet[str]:
    """The name labels in use: :data:`NAME_LABELS` with the admin changes."""
    return word_lists.effective("layer1_name_labels", NAME_LABELS)


def name_placeholders() -> FrozenSet[str]:
    return word_lists.effective("layer1_name_placeholders", NAME_PLACEHOLDERS)


def name_heading_words() -> FrozenSet[str]:
    return word_lists.effective("layer1_heading_words", NAME_HEADING_WORDS)


def _name_label_re() -> "re.Pattern[str]":
    """The label regex for the labels in use (longest label first, so "patient name"
    wins over "patient"); compiled once per set of labels."""
    labels = name_labels()
    compiled = _label_re_cache.get(labels)
    if compiled is None:
        ordered = sorted(labels, key=lambda lab: (-len(lab), lab))
        alt = "(?:" + "|".join(_label_regex(lab) for lab in ordered) + r")(?![\w'’])"
        # A bilingual label ("Hasta / Patient", "Abone / Subscriber") is one label.
        compiled = re.compile(
            r"(?im)^[ \t]*(?:[-*•·][ \t]*)?(?P<label>" + alt
            + r"(?:[ \t]*/[ \t]*" + alt + r")?)[ \t]*(?P<colon>:)?[ \t]*")
        if len(_label_re_cache) > 16:
            _label_re_cache.clear()
        _label_re_cache[labels] = compiled
    return compiled
_NAME_WORD = re.compile(r"[^\W\d_][^\W\d_.'’-]*(?:[.'’-][^\W\d_]*)*\.?")
_NAME_STOP_GAP = re.compile(r"[ \t]{2,}|\t|[|•·]")


def _name_value(text: str, start: int, end: int, min_words: int) -> Optional[Tuple[int, int]]:
    """The name at ``text[start:end]`` (one line), or None (module docstring)."""
    line = text[start:end]
    gap = _NAME_STOP_GAP.search(line)
    if gap is not None:
        line = line[:gap.start()]
    words = []
    for m in re.finditer(r"\S+", line):
        token = m.group(0)
        if token.endswith(":"):
            break  # the next label on the same line
        core = token.rstrip(",;")
        if not _NAME_WORD.fullmatch(core):
            if not words:
                return None
            break
        words.append((start + m.start(), start + m.start() + len(core), core))
        if core != token:
            break
    if not words or len(words) < min_words or len(words) > NAME_MAX_WORDS:
        return None
    rest = line[words[-1][1] - start:].strip(" \t,;")
    if rest and not rest.endswith(":") and len(words) == NAME_MAX_WORDS:
        return None  # prose after the label, not a name field
    placeholders, headings = name_placeholders(), name_heading_words()
    if not any(w[0].isupper() and _fold(w.strip(".")) not in placeholders
               for _s, _e, w in words):
        return None
    if any(_fold(w.strip(".")) in headings for _s, _e, w in words):
        return None
    return words[0][0], words[-1][1]


def _line_end(text: str, start: int) -> int:
    end = text.find("\n", start)
    return len(text) if end < 0 else end


def _labelled_names(text: str, haystack: str) -> List[Tuple[int, int]]:
    found = []
    for m in _name_label_re().finditer(haystack):
        line_end = _line_end(text, m.end())
        same_line = text[m.end():line_end].strip()
        if m.group("colon") and same_line:
            span = _name_value(text, m.end(), line_end, 1)
        elif not same_line and (m.group("colon")
                                or _fold(m.group("label")) not in _NAME_HEADER_ONLY):
            if line_end >= len(text):
                continue
            next_start = line_end + 1
            min_words = 1 if m.group("colon") else 2
            span = _name_value(text, next_start, _line_end(text, next_start), min_words)
        else:
            continue
        if span is not None:
            found.append(span)
    return found


# --------------------------------------------------------------------------
# The place part that follows an address (extend_addresses)
# --------------------------------------------------------------------------
# US state and territory codes (USPS).
US_STATES = frozenset((
    "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE "
    "NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC PR GU VI "
    "AS MP").split())

# The 81 provinces of Türkiye, in plate-code order.
TR_PROVINCES = (
    "Adana", "Adıyaman", "Afyonkarahisar", "Ağrı", "Amasya", "Ankara", "Antalya",
    "Artvin", "Aydın", "Balıkesir", "Bilecik", "Bingöl", "Bitlis", "Bolu", "Burdur",
    "Bursa", "Çanakkale", "Çankırı", "Çorum", "Denizli", "Diyarbakır", "Edirne",
    "Elazığ", "Erzincan", "Erzurum", "Eskişehir", "Gaziantep", "Giresun",
    "Gümüşhane", "Hakkari", "Hatay", "Isparta", "Mersin", "İstanbul", "İzmir",
    "Kars", "Kastamonu", "Kayseri", "Kırklareli", "Kırşehir", "Kocaeli", "Konya",
    "Kütahya", "Malatya", "Manisa", "Kahramanmaraş", "Mardin", "Muğla", "Muş",
    "Nevşehir", "Niğde", "Ordu", "Rize", "Sakarya", "Samsun", "Siirt", "Sinop",
    "Sivas", "Tekirdağ", "Tokat", "Trabzon", "Tunceli", "Şanlıurfa", "Uşak", "Van",
    "Yozgat", "Zonguldak", "Aksaray", "Bayburt", "Karaman", "Kırıkkale", "Batman",
    "Şırnak", "Bartın", "Ardahan", "Iğdır", "Yalova", "Karabük", "Kilis",
    "Osmaniye", "Düzce",
)

_ASCII_FOLD = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def _tr_upper(word: str) -> str:
    return word.replace("i", "İ").replace("ı", "I").upper()


def _province_forms() -> List[str]:
    """Each province as written, in Turkish capitals, and both without diacritics."""
    forms = set()
    for name in TR_PROVINCES:
        for form in (name, _tr_upper(name)):
            forms.update((form, form.translate(_ASCII_FOLD)))
    return sorted(forms, key=len, reverse=True)


_TR_UP = "A-ZÇĞİÖŞÜ"
_TR_LOW = "a-zçğıöşü"
_TR_WORD = rf"(?:[{_TR_UP}][{_TR_LOW}]+|[{_TR_UP}]{{2,}})"
_PROVINCE = "(?:" + "|".join(re.escape(f) for f in _province_forms()) + ")"
_US_CITY = r"[A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+){0,2}"
_PLACE_SEPARATOR = re.compile(r"[ \t]*(?:[,•·/\-–—][ \t]*)?(?:\r?\n[ \t]*)?")
_US_PLACE = re.compile(
    rf"(?:{_US_CITY}[ \t]*,?[ \t]+)?(?P<state>[A-Z]{{2}})[ \t]+\d{{5}}(?:-\d{{4}})?(?![\w-])")
_TR_PLACE = re.compile(
    r"(?:(?:0[1-9]|[1-7]\d|8[01])\d{3}[ \t]+)?"
    rf"(?:{_TR_WORD}(?:[ \t]+{_TR_WORD})?[ \t]*(?:[/,\-][ \t]*)?)?"
    rf"{_PROVINCE}(?![\w])")
_ADDRESS_TYPES = ("ADDRESS", "STREET_ADDRESS")


def _fold(text: str) -> str:
    return text.replace("İ", "i").replace("I", "i").lower()


def _entity(etype: str, text: str, start: int, end: int, raw: str) -> Dict[str, Any]:
    return {"type": etype, "text": text[start:end], "start": start, "end": end,
            "score": SCORE, "raw_type": RAW_PREFIX + raw}


def _labelled(label: re.Pattern, text: str, start: int) -> bool:
    return bool(label.search(_fold(text[max(0, start - LABEL_CONTEXT_CHARS):start])))


def _coordinate_pair(lat: str, lon: str) -> bool:
    return abs(float(lat)) <= 90 and abs(float(lon)) <= 180


def detect(text: str) -> List[Dict[str, Any]]:
    """IMEI, coordinate, student, insurance and patient number, date-of-birth,
    labelled name, e-mail address and labelled user name matches (offsets into
    ``text``)."""
    if not text:
        return []
    found: List[Dict[str, Any]] = []
    for m in _IMEI_RE.finditer(text):
        if _labelled(_IMEI_LABEL, text, m.start(1)):
            found.append(_entity("DEVICE_ID", text, m.start(1), m.end(1), "IMEI"))
    taken = []
    for m in _COORD_DEGREE_RE.finditer(text):
        if _coordinate_pair(m.group(1), m.group(2)):
            found.append(_entity("ADDRESS", text, m.start(), m.end(), "GEO_COORDINATES"))
            taken.append((m.start(), m.end()))
    for m in _COORD_PLAIN_RE.finditer(text):
        if any(s < m.end() and m.start() < e for s, e in taken):
            continue
        if _coordinate_pair(m.group(1), m.group(2)) and \
                _labelled(_COORD_LABEL, text, m.start()):
            found.append(_entity("ADDRESS", text, m.start(), m.end(), "GEO_COORDINATES"))
    folded = _fold(text)
    haystack = folded if len(folded) == len(text) else text
    for etype, pattern in _LABELLED_IDS:
        for m in pattern.finditer(haystack):
            if sum(ch.isdigit() for ch in m.group("value")) >= 4:
                found.append(_entity(etype, text, m.start("value"), m.end("value"), etype))
    for m in _DOB_RE.finditer(haystack):
        found.append(_entity("DATE_OF_BIRTH", text, m.start("value"), m.end("value"),
                             "DATE_OF_BIRTH"))
    for start, end in _labelled_names(text, haystack):
        found.append(_entity("NAME", text, start, end, "LABELLED_NAME"))
    for start, end in citation_names(text):
        found.append(_entity("NAME", text, start, end, "CITATION_NAME"))
    emails = email_addresses(text)
    for start, end in emails:
        found.append(_entity("EMAIL", text, start, end, "EMAIL"))
    for start, end in labelled_usernames(text, haystack):
        if not any(s < end and start < e for s, e in emails):
            found.append(_entity("USERNAME", text, start, end, "LABELLED_USERNAME"))
    found.sort(key=lambda e: e["start"])
    return found


# --------------------------------------------------------------------------
# E-mail addresses and labelled user names
# --------------------------------------------------------------------------
# A whole e-mail address: the local part, "@" and a domain of two or more labels whose
# last label is letters. The address is one EMAIL span, so a detector span that covers
# only the local part (as USERNAME) cannot leave the domain in clear.
_EMAIL_RE = re.compile(
    r"(?<![\w.%+-])(?P<local>[A-Za-z0-9][A-Za-z0-9._%+-]{0,63})@"
    r"(?P<domain>[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63}){1,8})(?![\w-])")


def email_addresses(text: str) -> List[Tuple[int, int]]:
    """``(start, end)`` of every e-mail address in ``text``."""
    found = []
    for m in _EMAIL_RE.finditer(text or ""):
        top = m.group("domain").rsplit(".", 1)[-1]
        if len(top) >= 2 and top.isalpha():
            found.append((m.start(), m.end()))
    return found


# The value after one of these labels is a user name or alias ("Current oncall:
# jrivera mkaya", "On behalf of adeniz"). The label is followed by a colon, except
# for the labels in _USERNAME_LABELS_WITHOUT_COLON. Editable on the Word Lists page.
USERNAME_LABELS: FrozenSet[str] = frozenset((
    # English
    "on behalf of", "requester", "requested by", "requestor", "assignee", "assigned to",
    "submitter", "submitted by", "reporter", "reported by", "created by", "updated by",
    "modified by", "resolved by", "closed by", "approver", "approved by", "reviewer",
    "reviewed by", "watchers", "oncall", "on-call", "current oncall", "primary oncall",
    "secondary oncall", "oncall team", "email alias", "alias", "login", "user name",
    "username", "user id", "userid", "user", "handle",
    # Turkish (each letter also matches its plain form)
    "kullanıcı adı", "kullanıcı", "talep eden", "atanan", "oluşturan", "onaylayan",
))
_USERNAME_LABELS_WITHOUT_COLON = frozenset({"on behalf of"})
USERNAME_MAX_VALUES = 5
# A user name or alias: lowercase letters, digits and . _ - with at least one letter;
# a value with a capital letter is a word, a name or the next label, not an alias.
_ALIAS = re.compile(r"[a-z0-9][a-z0-9._-]{1,39}")
# Words after a label that are never an alias.
USERNAME_STOP_WORDS = frozenset((
    "the", "a", "an", "and", "or", "of", "to", "for", "from", "by", "on", "in", "at",
    "with", "via", "as", "is", "are", "was", "were", "be", "this", "that", "these",
    "those", "it", "its", "me", "you", "us", "we", "our", "your", "their", "his", "her",
    "team", "group", "email", "mail", "address", "alias", "none", "unassigned",
    "unknown", "null", "na", "n-a", "tbd", "ve", "ile", "bir", "yok", "veya", "için",
    "de", "da", "ki", "mi", "bu", "şu", "ne",
))
_username_label_cache: Dict[FrozenSet[str], "re.Pattern[str]"] = {}


def username_labels() -> FrozenSet[str]:
    """The user name labels in use: :data:`USERNAME_LABELS` with the admin changes."""
    return word_lists.effective("layer1_username_labels", USERNAME_LABELS)


def _username_label_re() -> "re.Pattern[str]":
    labels = username_labels()
    compiled = _username_label_cache.get(labels)
    if compiled is None:
        ordered = sorted(labels, key=lambda lab: (-len(lab), lab))
        alt = "|".join(_label_regex(lab) for lab in ordered)
        compiled = re.compile(r"(?i)(?<![\w'’-])(?P<label>" + alt
                              + r")(?![\w'’-])[ \t]*(?P<colon>:)?[ \t]*")
        if len(_username_label_cache) > 16:
            _username_label_cache.clear()
        _username_label_cache[labels] = compiled
    return compiled


def labelled_usernames(text: str, haystack: Optional[str] = None) -> List[Tuple[int, int]]:
    """``(start, end)`` of each user name or alias after a user name label, one span
    per value (up to :data:`USERNAME_MAX_VALUES` values separated by spaces or commas
    on the label's line). When the values reach the end of the line, a next line made
    only of further aliases continues them (OCR wraps ``Current oncall: jrivera mkaya``
    after ``jrivera``)."""
    if not text:
        return []
    if haystack is None:
        folded = _fold(text)
        haystack = folded if len(folded) == len(text) else text
    found = []
    for m in _username_label_re().finditer(haystack):
        if not m.group("colon") and \
                _fold(m.group("label")) not in _USERNAME_LABELS_WITHOUT_COLON:
            continue
        pos, line_end = m.end(), _line_end(text, m.end())
        for _ in range(USERNAME_MAX_VALUES):
            v = _ALIAS.match(text, pos, line_end)
            if v is None:
                break
            value, after = v.group(0).rstrip("._-"), v.end()
            nxt = text[after:after + 1]
            if nxt and (nxt.isalnum() or nxt in "@:/("):
                break  # part of a longer word, an e-mail address, a label or a link
            if not any(ch.isalpha() for ch in value) or value in USERNAME_STOP_WORDS:
                break
            found.append((v.start(), v.start() + len(value)))
            sep_end = _separator_end(text, after, line_end)
            if sep_end > after and sep_end < line_end:
                pos = sep_end
                continue
            if text[after:line_end].strip(" \t,;") or line_end >= len(text):
                break
            more = _alias_line(text, line_end + 1)
            if more:
                found.extend(more[:USERNAME_MAX_VALUES - 1])
            break
    return found


def _separator_end(text: str, pos: int, end: int) -> int:
    """The end of the separator at ``text[pos:end]``: spaces or tabs, at most one comma
    or semicolon, spaces or tabs (``pos`` when there is none). A scan, not a regex, so
    the time stays linear in the line length."""
    i = pos
    while i < end and text[i] in " \t":
        i += 1
    if i < end and text[i] in ",;":
        i += 1
    while i < end and text[i] in " \t":
        i += 1
    return i


def _alias_line(text: str, start: int) -> List[Tuple[int, int]]:
    """The aliases of the line at ``start`` when the whole line is aliases (lowercase
    alias shapes with a letter, none a stop word), else []."""
    end = _line_end(text, start)
    words = list(re.finditer(r"[^ \t,;]+", text[start:end]))
    if not words or len(words) >= USERNAME_MAX_VALUES:
        return []
    out = []
    for w in words:
        value = w.group(0)
        if not _ALIAS.fullmatch(value) or not any(ch.isalpha() for ch in value) \
                or value.rstrip("._-") in USERNAME_STOP_WORDS:
            return []
        out.append((start + w.start(), start + w.start() + len(value.rstrip("._-"))))
    return out


def place_after(text: str, end: int) -> Optional[int]:
    """Where the place part that directly follows offset ``end`` ends, or None.

    The separator in between is spaces with at most one comma, bullet, dash or slash
    and at most one line break, and it is not empty.
    """
    sep = _PLACE_SEPARATOR.match(text, end)
    if sep is None or sep.end() == end:
        return None
    start = sep.end()
    us = _US_PLACE.match(text, start)
    if us is not None and us.group("state") in US_STATES:
        return us.end()
    tr = _TR_PLACE.match(text, start)
    return tr.end() if tr is not None else None


def _is_address(entity: Dict[str, Any]) -> bool:
    return normalize_type(entity.get("type")) in _ADDRESS_TYPES


def extend_addresses(text: str, entities: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Grow each address span over the place part right after it (module docstring).

    A span inside the place part (a GLiNER city or postal code) is folded into the
    address. A deterministic span of another type there (a Turkish pattern, a Layer 1
    pattern, an admin pattern) keeps its own span and stops the extension. The
    address keeps its type, raw type and score. Output is sorted by start.
    """
    spans = [dict(e) for e in entities or [] if isinstance(e, dict)]
    out_of_order = [e for e in entities or [] if not isinstance(e, dict)]
    dropped = set()
    for index, span in enumerate(spans):
        if index in dropped or not _is_address(span):
            continue
        try:
            start, end = int(span["start"]), int(span["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if not 0 <= start < end <= len(text):
            continue
        new_end = place_after(text, end)
        if new_end is None:
            continue
        inside = []
        for other_index, other in enumerate(spans):
            if other_index == index or other_index in dropped:
                continue
            try:
                o_start, o_end = int(other["start"]), int(other["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if o_start < new_end and o_end > end:
                inside.append((other_index, o_start, o_end, other))
        if any(o_start < start or (from_deterministic_detector(other) and not _is_address(other))
               for _i, o_start, _e, other in inside):
            continue
        for other_index, _s, o_end, _o in inside:
            new_end = max(new_end, o_end)
            dropped.add(other_index)
        span["end"] = new_end
        span["text"] = text[start:new_end]
    kept = [s for i, s in enumerate(spans) if i not in dropped]
    kept.sort(key=lambda e: int(e.get("start") or 0))
    return kept + out_of_order


# ``M.``, ``R.C.``, ``R. C.``, ``J.-P.``: initials only, each a capital and a dot.
_INITIALS = re.compile(r"[A-ZÇĞİÖŞÜ]\.(?:[ -]?-?[A-ZÇĞİÖŞÜ]\.){0,3}")
# A capitalized surname (one or two parts) directly before ``, `` and the initials,
# on the same line.
_SURNAME_BEFORE = re.compile(
    r"([A-ZÇĞİÖŞÜ][a-zçğıöşü'’]+(?:[ -][A-ZÇĞİÖŞÜ][a-zçğıöşü'’]+)?), ?$")


# Cited authors: "Surname, Initials" items (Pellow, GW; Varden, G.; Harwick, J.M.S.).
_CIT_SURNAME = r"[A-ZÇĞİÖŞÜ][a-zà-ÿçğıöşü'’]+(?:[-'’ ][A-ZÇĞİÖŞÜ][a-zà-ÿçğıöşü'’]+)?"
_CIT_INITIALS = r"[A-Z]\.?(?:[ -]?[A-Z]\.?){0,2}"
# What may follow the initials: punctuation, the end of the line, or a joining word.
_CIT_AFTER = r"(?=[,;.)]|[ \t]*(?:\n|$)|[ \t]+(?:and|&|et[ \t]+al)\b)"
_CIT_ITEM = re.compile(rf"(?<![\w'’-])({_CIT_SURNAME}),[ \t]+({_CIT_INITIALS}){_CIT_AFTER}")
# Letters after a comma that are credentials or suffixes, not initials.
_NOT_INITIALS = frozenset({"MD", "DO", "RN", "NP", "PA", "MS", "MA", "BS", "BA", "JR", "SR",
                           "II", "III", "IV", "DDS", "MPH", "MBA", "PHD", "TC", "NO"})
# What makes one item an author: ``et al`` (also ``et. al``) or a second author written
# initials first (``Varden, G., M. M. Rowan``).
_CIT_FOLLOWER = re.compile(
    rf"[ \t]*,?[ \t]*(?:et\.?[ \t]+al\b|(?:[A-Z]\.[ \t]?){{1,3}}[ \t]*{_CIT_SURNAME})")
_TRAILING_INITIALS = re.compile(rf",[ \t]+({_CIT_INITIALS}){_CIT_AFTER}")


def _initials_ok(value: str) -> bool:
    letters = re.sub(r"[^A-Z]", "", value)
    return bool(letters) and letters not in _NOT_INITIALS


def citation_names(text: str) -> List[Tuple[int, int]]:
    """``(start, end)`` of cited author names: two or more ``Surname, Initials`` items in a
    row (separated by a comma, ``and`` or ``&``), or one followed by ``et al`` or by a
    second author written initials first (``Varden, G., M. M. Rowan, et al.``)."""
    items = [(m.start(), m.end(), m) for m in _CIT_ITEM.finditer(text or "")
             if _initials_ok(m.group(2))]
    found: List[Tuple[int, int]] = []
    run: List[Tuple[int, int]] = []

    def flush() -> None:
        if len(run) >= 2:
            found.extend(run)
        elif len(run) == 1 and _CIT_FOLLOWER.match(text, run[0][1]):
            found.extend(run)

    for start, end, _m in items:
        if run and re.fullmatch(r"\.?[ \t]*,?[ \t]*(?:and[ \t]+|&[ \t]*)?",
                                text[run[-1][1]:start]):
            run.append((start, end))
            continue
        flush()
        run = [(start, end)]
    flush()
    return found


def extend_names_over_initials(text: str,
                               entities: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Grow a NAME span over the initials that directly follow it after a comma
    (``Varden``, ``G.`` -> ``Varden, G.``); credentials (``MD``, ``PhD``) are not initials.
    The initials must not overlap another span. Output keeps the input order."""
    spans = [dict(e) if isinstance(e, dict) else e for e in entities or []]
    taken = [(int(e["start"]), int(e["end"])) for e in spans if isinstance(e, dict)
             and isinstance(e.get("start"), int) and isinstance(e.get("end"), int)]
    for span in spans:
        if not isinstance(span, dict) or normalize_type(span.get("type")) != "NAME":
            continue
        end = span.get("end")
        if not isinstance(end, int) or not 0 < end <= len(text):
            continue
        m = _TRAILING_INITIALS.match(text, end)
        if not m or not _initials_ok(m.group(1)):
            continue
        new_end = m.end(1)
        if any(a < new_end and b > end for a, b in taken if (a, b) != (span["start"], end)):
            continue
        span["end"] = new_end
        span["text"] = text[int(span["start"]):new_end]
    return spans


def extend_names_before_initials(text: str,
                                 entities: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Grow a NAME span that holds only initials over the surname before it (module
    docstring). The surname must not overlap another span; the name keeps its type,
    raw type and score. Output is sorted by start."""
    spans = [dict(e) for e in entities or [] if isinstance(e, dict)]
    rest = [e for e in entities or [] if not isinstance(e, dict)]
    bounds = []
    for span in spans:
        try:
            bounds.append((int(span["start"]), int(span["end"])))
        except (KeyError, TypeError, ValueError):
            bounds.append(None)
    joined = set()
    for index, span in enumerate(spans):
        if index in joined or bounds[index] is None or normalize_type(span.get("type")) != "NAME":
            continue
        start, end = bounds[index]
        if not 0 <= start < end <= len(text) or not _INITIALS.fullmatch(text[start:end]):
            continue
        line_start = text.rfind("\n", 0, start) + 1
        found = _SURNAME_BEFORE.search(text[line_start:start])
        if not found:
            continue
        new_start = line_start + found.start(1)
        # Spans over the surname: a name span (the detector sometimes takes the word
        # before the surname with it, "PR Fenwick") is joined into this one; any other
        # type keeps its span and the initials are left as they are.
        over = [i for i, b in enumerate(bounds)
                if b is not None and i != index and i not in joined
                and b[0] < start and b[1] > new_start]
        if any(normalize_type(spans[i].get("type")) != "NAME" for i in over):
            continue
        for i in over:
            new_start = min(new_start, bounds[i][0])
            joined.add(i)
        scores = [float(x["score"]) for x in [span] + [spans[i] for i in over]
                  if x.get("score") is not None]
        if scores:
            span["score"] = max(scores)
        span["start"] = new_start
        span["text"] = text[new_start:end]
        bounds[index] = (new_start, end)
    spans = [s for i, s in enumerate(spans) if i not in joined]
    spans.sort(key=lambda e: int(e.get("start") or 0))
    return spans + rest
