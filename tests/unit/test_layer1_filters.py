# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Layer 1 plausibility filters: NAME digit rule, document-only NAME role-word rule,
LICENSE_PLATE shape and label rule, accreditation numbers.

The strings come from a laboratory report's text layer; the person names are
synthetic or cited authors.
"""
from __future__ import annotations

import pytest

import orchestrator.app as app_module
from orchestrator import layer1_filters as lf


def _span(text, value, etype="NAME", raw="PERSON", score=0.9, start=None):
    start = text.index(value) if start is None else start
    return {"type": etype, "text": value, "start": start, "end": start + len(value),
            "score": score, "raw_type": raw}


def _texts(spans):
    return [(e["type"], e["text"]) for e in spans]


def _all_media(value, etype="NAME", raw="PERSON", text=None):
    text = text if text is not None else f"Result: {value} was reported."
    return _texts(lf.filter_spans(text, [_span(text, value, etype, raw)]))


def _document(value, text=None):
    text = text if text is not None else f"Seen by {value} on the ward."
    return _texts(lf.document_names(text, [_span(text, value)]))


# --------------------------------------------------------------------------- #
# Rule 1: a NAME with a digit (all media)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("value", ["PIK3CA", "ARID1A", "CDH1 gene"])
def test_a_gene_symbol_name_with_a_digit_is_dropped(value):
    assert _all_media(value) == []


@pytest.mark.parametrize("value", ["Ahmet Yılmaz", "Daniel Whitford", "Hollis, A.C.",
                                   "J. O'Kerrigan"])
def test_a_real_name_stays_name_on_all_media(value):
    assert _all_media(value) == [("NAME", value)]


@pytest.mark.parametrize("raw", ["CUSTOM_PATTERN:7", "PERSON+CUSTOM_PATTERN:7",
                                 "TR_PATTERN:NAME", "L1_PATTERN:NAME"])
def test_a_name_with_a_digit_from_a_deterministic_detector_is_kept(raw):
    assert _all_media("Agent007", raw=raw) == [("NAME", "Agent007")]


def test_a_digit_in_another_type_is_not_touched_by_the_name_rule():
    assert _all_media("A-4157", etype="PATIENT_ID", raw="L1_PATTERN:PATIENT_ID",
                      text="Patient ID: A-4157") == [("PATIENT_ID", "A-4157")]


# --------------------------------------------------------------------------- #
# Rule 2: NAME on documents needs a name part; role words are trimmed
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("value", [
    "patient", "Patient", "PATIENT", "patients", "treating physician", "Customer",
    "customers", "laboratory technician", "board certified pathologist",
    "endocrine therapy ER", "Hasta", "müşteri", "KULLANICI", "Sorumlu Hekim",
    "Medical Director",
])
def test_a_document_name_made_of_role_or_common_words_is_dropped(value):
    assert _document(value) == []


@pytest.mark.parametrize("value", ["Ahmet Yılmaz", "Daniel Whitford", "Hollis, A.C.",
                                   "J. O'Kerrigan", "Mercer, T., E. Dorran-Vespe",
                                   "M. M. Rowan", "AHMET YILMAZ", "Ahmet Er", "van Gogh"])
def test_a_real_name_on_a_document_stays_exact(value):
    assert _document(value) == [("NAME", value)]


@pytest.mark.parametrize("value, expected", [
    ("endocrine therapy ER Varden, G.", "Varden, G."),
    ("Patient Ahmet Yılmaz", "Ahmet Yılmaz"),
    ("PATIENT TEST", "TEST"),
    ("Hasta Ayşe Demir", "Ayşe Demir"),
    ("Dr. Mehmet Kaya", "Mehmet Kaya"),
    ("Daniel Whitford, MD, PhD, Medical Director", "Daniel Whitford"),
    ("PR Fenwick, R.C.", "Fenwick, R.C."),
    ("treating physician Daniel Whitford", "Daniel Whitford"),
])
def test_role_and_common_words_are_trimmed_off_a_document_name(value, expected):
    text = f"Signed: {value}\n"
    out = lf.document_names(text, [_span(text, value, score=0.77)])
    assert _texts(out) == [("NAME", expected)]
    span = out[0]
    assert text[span["start"]:span["end"]] == expected
    assert span["score"] == 0.77 and span["raw_type"] == "PERSON"


def test_a_document_name_from_a_deterministic_detector_is_not_trimmed():
    text = "Hasta ahmet yılmaz"
    spans = [_span(text, text, raw="CUSTOM_PATTERN:3")]
    assert _texts(lf.document_names(text, spans)) == [("NAME", text)]


def test_the_document_name_rule_leaves_other_types_alone():
    text = "patient portal"
    spans = [_span(text, "patient", etype="ORGANIZATION", raw="ORGANIZATION")]
    assert _texts(lf.document_names(text, spans)) == [("ORGANIZATION", "patient")]


def test_entries_without_offsets_pass_through_both_filters():
    odd = [{"type": "NAME", "text": "patient"}, "not-a-dict"]
    assert lf.document_names("patient", odd) == odd
    assert lf.filter_spans("patient", odd) == odd


# --------------------------------------------------------------------------- #
# Rule 3: LICENSE_PLATE shape or label (all media)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("value", ["SUZ12", "SBDS", "SET", "SMC3", "SRSF3", "STAT5B",
                                   "TCEA1", "TOP3B", "TSHZ3", "USP6", "ZFHX3", "ZNF217"])
def test_a_gene_symbol_is_not_a_licence_plate(value):
    assert _all_media(value, etype="LICENSE_PLATE", raw="LICENSE_PLATE") == []


@pytest.mark.parametrize("value", ["34 ABC 123", "06 AB 1234", "34ABC123", "81 A 12",
                                   "7ABC123", "AB12 CDE", "ABC 123", "B-MW 1234"])
def test_a_plate_shape_stays_licence_plate(value):
    assert lf.plate_shape(value)
    assert _all_media(value, etype="LICENSE_PLATE", raw="LICENSE_PLATE") == [
        ("LICENSE_PLATE", value)]


@pytest.mark.parametrize("value", ["SUZ12", "STAT5B", "ZNF217", "ab12cd", "AB1",
                                   "ABCDEFG12", "12345"])
def test_these_values_have_no_plate_shape(value):
    assert not lf.plate_shape(value)


@pytest.mark.parametrize("text, value", [
    ("Plaka: 06 AB 1234", "06 AB 1234"),
    ("Plaka: 06 AB 1234", "Plaka: 06 AB 1234"),
    ("Araç plakası XYZ", "XYZ"),
    ("License plate: SMC3", "SMC3"),
    ("Vehicle registration\nK1NG", "K1NG"),
])
def test_a_value_after_a_plate_label_stays_licence_plate(text, value):
    assert _all_media(value, etype="LICENSE_PLATE", raw="LICENSE_PLATE", text=text) == [
        ("LICENSE_PLATE", value)]


# --------------------------------------------------------------------------- #
# Rule 4: accreditation and facility numbers (all media)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text, value, etype", [
    ("Laboratory CAP 8264013 | CLIA 05D2047316", "CAP 8264013", "PATIENT_ID"),
    ("Laboratory CAP 8264013 | CLIA 05D2047316", "8264013", "PATIENT_ID"),
    ("Laboratory CAP 8264013 | CLIA 05D2047316", "CLIA 05D2047316", "PATIENT_ID"),
    ("Laboratory CAP 8264013 | CLIA 05D2047316", "05D2047316", "MEDICAL_RECORD_NUMBER"),
    ("CAP Accreditation Number: 8264013", "8264013", "PATIENT_ID"),
    ("CLIA #: 05D2047316", "05D2047316", "ID_NUMBER"),
    ("Accredited to ISO 15189:2012", "15189:2012", "PATIENT_ID"),
    ("Akreditasyon No: AB-0123", "AB-0123", "PATIENT_ID"),
    ("Facility NPI 1234567893", "1234567893", "PATIENT_ID"),
])
def test_an_accreditation_number_is_not_redacted(text, value, etype):
    assert _all_media(value, etype=etype, raw=etype, text=text) == []


@pytest.mark.parametrize("text, value, etype", [
    ("Patient ID: 8264013", "8264013", "PATIENT_ID"),
    ("NPI 1234567893", "1234567893", "PATIENT_ID"),
    ("He wore a cap 8264013", "8264013", "PATIENT_ID"),
    # A span that runs past the accreditation value holds more than the number.
    ("CAP 8264013 Ahmet Yılmaz", "8264013 Ahmet Yılmaz", "PATIENT_ID"),
])
def test_a_person_identifier_label_is_not_treated_as_accreditation(text, value, etype):
    assert _all_media(value, etype=etype, raw="PERSON", text=text) == [(etype, value)]


def test_an_accreditation_number_from_a_deterministic_detector_is_kept():
    text = "CAP 8264013"
    spans = [_span(text, "8264013", etype="PATIENT_ID", raw="CUSTOM_PATTERN:9")]
    assert _texts(lf.filter_spans(text, spans)) == [("PATIENT_ID", "8264013")]


# --------------------------------------------------------------------------- #
# Wiring: chat and document entry points
# --------------------------------------------------------------------------- #
class _StaticGliner:
    configured = True

    def __init__(self, spans):
        self._spans = spans

    def detect(self, _text):
        return [dict(s) for s in self._spans]


REPORT = ("PATIENT TEST\nThe patient carries a PIK3CA variant (SUZ12 wild type).\n"
          "CAP 8264013 | treating physician: Daniel Whitford\n"
          "endocrine therapy ER Varden, G.\nPlaka: 06 AB 1234\nahmet yılmaz")


def _report_spans():
    return [
        _span(REPORT, "PATIENT TEST"),
        _span(REPORT, "patient", start=REPORT.index("The patient") + 4),
        _span(REPORT, "PIK3CA"),
        _span(REPORT, "SUZ12", etype="LICENSE_PLATE", raw="LICENSE_PLATE", score=0.72),
        _span(REPORT, "CAP 8264013", etype="MEDICAL_RECORD_NUMBER",
              raw="MEDICAL_RECORD_NUMBER", score=0.51),
        _span(REPORT, "treating physician"),
        _span(REPORT, "Daniel Whitford"),
        _span(REPORT, "endocrine therapy ER Varden, G."),
        _span(REPORT, "06 AB 1234", etype="LICENSE_PLATE", raw="LICENSE_PLATE"),
        _span(REPORT, "ahmet yılmaz"),
    ]


def test_the_chat_detector_applies_the_all_media_rules_and_keeps_lowercase_names(
        monkeypatch):
    monkeypatch.setattr(app_module, "detector", _StaticGliner(_report_spans()))
    found = _texts(app_module._layer1_text_detect(REPORT))
    assert found == [
        ("NAME", "PATIENT TEST"), ("NAME", "patient"), ("NAME", "treating physician"),
        ("NAME", "Daniel Whitford"), ("NAME", "endocrine therapy ER Varden, G."),
        ("LICENSE_PLATE", "06 AB 1234"), ("NAME", "ahmet yılmaz"),
    ]


def test_the_document_detector_also_applies_the_name_rule(monkeypatch):
    monkeypatch.setattr(app_module, "detector", _StaticGliner(_report_spans()))
    found = _texts(app_module._layer1_document_detect(REPORT))
    assert found == [
        ("NAME", "TEST"), ("NAME", "Daniel Whitford"), ("NAME", "Varden, G."),
        ("LICENSE_PLATE", "06 AB 1234"),
    ]


def test_the_upload_path_uses_the_document_detector():
    import inspect
    source = inspect.getsource(app_module)
    assert source.count("text_detector = _layer1_document_detect") == 2
    assert "text_detector = _layer1_text_detect" not in source


@pytest.mark.parametrize("text, span, kept", [
    ("What is the customer's name?", "customer's", False),
    ("What is the customer's name?", "the customer", False),
    ("ask the patient", "patient", False),
    ("Doktor bey geldi", "Doktor", False),
    ("my name is ali", "ali", True),
    ("Ask Martha Rivera", "Martha Rivera", True),
    ("the customer Martha", "customer Martha", True),
])
def test_chat_drops_name_spans_made_only_of_role_words(text, span, kept):
    start = text.index(span)
    entity = {"type": "NAME", "start": start, "end": start + len(span), "raw_type": "PERSON",
              "score": 0.8, "text": span}
    out = lf.role_only_names(text, [entity])
    assert (out == [entity]) is kept


@pytest.mark.parametrize("etype, value, kept", [
    ("NATIONAL_ID", "N.S.A.", False),
    ("NATIONAL_ID", "12345678950", True),
    ("PASSPORT_NUMBER", "U12345678", True),
    ("PHONE", "Fax", False),
    ("IP_ADDRESS", "www.example.com/ip", False),
    ("IP_ADDRESS", "192.0.2.10", True),
    ("IP_ADDRESS", "fe80::1", True),
    ("MAC_ADDRESS", "AA:BB:CC:DD:EE:FF", True),
    ("NAME", "Ali Demir", True),
])
def test_number_types_need_digits(etype, value, kept):
    text = f"see {value} here"
    entity = {"type": etype, "start": 4, "end": 4 + len(value), "raw_type": etype,
              "score": 0.6, "text": value}
    assert (lf.filter_spans(text, [entity]) == [entity]) is kept


def test_a_pattern_span_without_digits_is_kept():
    text = "id N.S.A. end"
    entity = {"type": "NATIONAL_ID", "start": 3, "end": 9, "raw_type": "L1_PATTERN:X",
              "score": 0.99, "text": "N.S.A."}
    assert lf.filter_spans(text, [entity]) == [entity]


picture_line_names = lf.picture_line_names

_LINE = ("[Picture on page 1: close-up portrait of a tabby cat. Checked in the Local Zone: "
         "no personal data found, not redacted.]")


def _picture_span(text, value, etype="NAME"):
    start = text.index(value)
    return {"type": etype, "start": start, "end": start + len(value), "text": value,
            "raw_type": "PERSON", "score": 0.6}


def test_a_lowercase_name_span_in_a_picture_line_is_dropped():
    text = "Describe the picture\n\n--- Attached document ---\n\n" + _LINE
    assert picture_line_names(text, [_picture_span(text, "tabby cat")]) == []


def test_a_capitalized_name_in_a_picture_line_is_kept():
    line = "[Picture on page 1: portrait of John Smith at a desk. Checked in the Local Zone.]"
    text = "what is this?\n\n" + line
    kept = picture_line_names(text, [_picture_span(text, "John Smith")])
    assert [e["text"] for e in kept] == ["John Smith"]


def test_spans_outside_picture_lines_are_unchanged():
    text = "my friend tabby cat said hi\n\n" + _LINE
    span = _picture_span(text, "tabby cat")
    assert picture_line_names(text, [span]) == [span]


def test_other_types_in_a_picture_line_are_unchanged():
    text = "q\n\n" + _LINE
    span = _picture_span(text, "tabby", "USERNAME")
    assert picture_line_names(text, [span]) == [span]
