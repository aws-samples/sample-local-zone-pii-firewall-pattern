# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Label-anchored Layer 1 patterns: IMEI, coordinates, student and insurance numbers.

The upload's Layer 3 check refused sample pages on these values; GLiNER
has no label for them. All values here are synthetic.
"""
from __future__ import annotations

import pytest

import orchestrator.app as app_module
from orchestrator import entity_policy as ep
from orchestrator import layer1_patterns as lp
from orchestrator.masker import mask_entity
from orchestrator.span_guard import from_deterministic_detector

IMEI = "356938035643809"


def _found(text):
    return [(e["type"], e["text"]) for e in lp.detect(text)]


@pytest.mark.parametrize("text, value", [
    (f"Cihaz IMEI\n{IMEI}", IMEI),
    (f"IMEI: {IMEI}", IMEI),
    ("IMEI 35-693803-564380-9", "35-693803-564380-9"),
    ("IMEISV numarası: 3569380356438091", "3569380356438091"),
    ("Imei no 356938035643801", "356938035643801"),  # a wrong check digit is still an IMEI
])
def test_an_imei_after_its_label_is_a_device_id(text, value):
    assert _found(text) == [("DEVICE_ID", value)]


@pytest.mark.parametrize("text", [
    IMEI,                                              # no label
    f"Fatura no {IMEI}",
    "IMEI " + "x" * 50 + f" {IMEI}",                   # label too far away
    "IMEI 35693803564380",                             # 14 digits
])
def test_a_15_digit_number_without_an_imei_label_is_left_alone(text):
    assert _found(text) == []


@pytest.mark.parametrize("text, value", [
    ("Konum\n41.0082° K, 28.9784° D", "41.0082° K, 28.9784° D"),
    ("41.0082°N 28.9784°E", "41.0082°N 28.9784°E"),
    ("-33.8688°, 151.2093°", "-33.8688°, 151.2093°"),
    ("Koordinat: 39.9334, 32.8597", "39.9334, 32.8597"),
    ("GPS 39.9334;32.8597", "39.9334;32.8597"),
])
def test_a_coordinate_pair_is_an_address(text, value):
    assert _found(text) == [("ADDRESS", value)]


@pytest.mark.parametrize("text", [
    "Tutar 39.9334, 32.8597",          # no label and no degree sign
    "Konum 95.1234, 32.8597",          # latitude out of range
    "Konum 41.0082° K, 190.1234° D",   # longitude out of range
    "Konum 41.08, 28.97",              # too few decimals
    "Sürüm 1.2.3, 4.5.6",
])
def test_numbers_that_are_not_a_coordinate_pair_are_left_alone(text):
    assert _found(text) == []


@pytest.mark.parametrize("text, value", [
    ("Öğrenci No\n2023-IST-04512", "2023-IST-04512"),
    ("ÖĞRENCİ NO: 2023-MED-104512", "2023-MED-104512"),
    ("Öğrenci Numarası 20231045", "20231045"),
    ("Student ID: S-20231045", "S-20231045"),
])
def test_the_value_after_a_student_number_label_is_a_student_id(text, value):
    assert _found(text) == [("STUDENT_ID", value)]


@pytest.mark.parametrize("text, value", [
    ("Poliçe No\nTR-SGK-2024-118342", "TR-SGK-2024-118342"),
    ("POLİÇE NUMARASI: 2024118342", "2024118342"),
    ("Policy number PX-55120934", "PX-55120934"),
])
def test_the_value_after_an_insurance_policy_label_is_an_insurance_id(text, value):
    assert _found(text) == [("INSURANCE_ID", value)]


@pytest.mark.parametrize("text", [
    "Öğrenci No\nÖğrenci Adı",        # the next line is another label
    "Öğrenci No: ABC-12",              # fewer than four digits
    "Poliçe No\n\n2024118342",         # a blank line between label and value
    "Öğrenci 2023-IST-04512",          # no 'No' / 'Numarası'
])
def test_a_label_without_an_identifier_after_it_matches_nothing(text):
    assert _found(text) == []


def test_matches_are_deterministic_and_canonical():
    text = (f"IMEI {IMEI}\nKonum 41.0082° K, 28.9784° D\nÖğrenci No 2023-IST-04512\n"
            "Poliçe No TR-SGK-2024-118342\nHasta No HN-55120934\nDoğum Tarihi 12.03.1980\n"
            "Ad Soyad: Ayşe Demir\nE-posta ayse.demir@example.com\nAssignee: ademir")
    found = lp.detect(text)
    assert [e["type"] for e in found] == ["DEVICE_ID", "ADDRESS", "STUDENT_ID", "INSURANCE_ID",
                                          "PATIENT_ID", "DATE_OF_BIRTH", "NAME", "EMAIL",
                                          "USERNAME"]
    for e in found:
        assert text[e["start"]:e["end"]] == e["text"]
        assert e["raw_type"].startswith("L1_PATTERN:") and e["score"] == lp.SCORE
        assert from_deterministic_detector(e)
        assert e["type"] in ep.DEFAULT_POLICIES
        assert ep.DEFAULT_POLICIES[e["type"]] == ep.PSEUDONYMIZE
    assert set(lp.TYPES) == {e["type"] for e in found}
    assert set(ep.LAYER1_PATTERN_TYPES) == set(lp.TYPES)


@pytest.mark.parametrize("etype, value", [
    ("DEVICE_ID", IMEI), ("STUDENT_ID", "2023-IST-04512"),
    ("INSURANCE_ID", "TR-SGK-2024-118342"),
])
def test_a_mask_of_the_new_types_keeps_no_digit(etype, value):
    assert not any(ch.isdigit() for ch in mask_entity(value, etype))


def test_the_layer1_text_detector_runs_the_patterns(monkeypatch):
    class _NoGliner:
        configured = True

        def detect(self, _text):
            return []

    monkeypatch.setattr(app_module, "detector", _NoGliner())
    text = f"Cihaz IMEI\n{IMEI}\nÖğrenci No 2023-IST-04512"
    found = app_module._layer1_text_detect(text)
    assert [(e["type"], e["text"]) for e in found] == [
        ("DEVICE_ID", IMEI), ("STUDENT_ID", "2023-IST-04512")]


# --------------------------------------------------------------------------- #
# Date of birth and patient ID after their labels
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text, value", [
    ("Date of Birth: 12/03/1980", "12/03/1980"),
    ("DOB 1980-03-12", "1980-03-12"),
    ("D.O.B.: 12.03.80", "12.03.80"),
    ("Birth date\nMarch 12, 1980", "March 12, 1980"),
    ("Date of birth: 12 March 1980", "12 March 1980"),
    ("Doğum Tarihi: 12.03.1980", "12.03.1980"),
    ("DOĞUM TARİHİ\n12 Mart 1980", "12 Mart 1980"),
    ("doğum tarihi 3 Şubat 1975", "3 Şubat 1975"),
])
def test_a_date_after_a_date_of_birth_label_is_a_date_of_birth(text, value):
    assert _found(text) == [("DATE_OF_BIRTH", value)]


@pytest.mark.parametrize("text", [
    "Visit date: 12/03/2024",                 # another date label
    "12.03.1980 tarihinde başvurdu.",         # no label
    "Doğum Yeri: Ankara",                     # a birth place, not a date
    "Date of Birth: unknown",
    "Date of Birth\n\n12/03/1980",            # a blank line between label and value
    "adobe 12/03/1980",                       # 'dob' inside a word
])
def test_a_date_without_a_date_of_birth_label_is_left_alone(text):
    assert _found(text) == []


@pytest.mark.parametrize("text, value", [
    ("Patient ID: P-20231045", "P-20231045"),
    ("Patient No 55120934", "55120934"),
    ("MRN: 00482133", "00482133"),
    ("Medical Record No\nMR-2024-118342", "MR-2024-118342"),
    ("Medical record number: 4821937", "4821937"),
    ("Case Number: C-20231045", "C-20231045"),
    ("Hasta No: 2024-118342", "2024-118342"),
    ("HASTA NUMARASI 55120934", "55120934"),
    ("Protokol No: 2024/118342", "2024/118342"),
    ("Dosya No\nD-4821937", "D-4821937"),
])
def test_the_value_after_a_patient_number_label_is_a_patient_id(text, value):
    assert _found(text) == [("PATIENT_ID", value)]


@pytest.mark.parametrize("text", [
    "Patient ID: ABC-12",            # fewer than four digits
    "Hasta No\nHasta Adı",           # the next line is another label
    "Patient 55120934",              # no ID / No / Number
    "Dosya 2024/118342",             # no 'No' / 'Numarası'
    "kmrn 55120934",                 # 'mrn' inside a word
])
def test_a_patient_label_without_an_identifier_matches_nothing(text):
    assert _found(text) == []


def test_the_new_types_have_rows_and_pseudonymize_by_default():
    assert ep.DEFAULT_POLICIES["PATIENT_ID"] == ep.PSEUDONYMIZE
    assert ep.DEFAULT_IMAGE_ACTIONS["PATIENT_ID"] == ep.IMAGE_BOX
    assert ep.CATEGORIES["PATIENT_ID"] == ep.CATEGORIES["HEALTH_RECORD"]
    assert ep.DEFAULT_POLICIES["DATE_OF_BIRTH"] == ep.PSEUDONYMIZE


# --------------------------------------------------------------------------- #
# An address token covers the place part that follows it
# --------------------------------------------------------------------------- #
def _address(text, value, etype="ADDRESS", raw="STREET_ADDRESS", score=0.71):
    start = text.index(value)
    return {"type": etype, "text": value, "start": start, "end": start + len(value),
            "score": score, "raw_type": raw}


@pytest.mark.parametrize("text, street, whole", [
    ("2718 North 17th Place, Suite 210 • Fairview, OR 97024 tel",
     "2718 North 17th Place, Suite 210", "2718 North 17th Place, Suite 210 • Fairview, OR 97024"),
    ("12 Oak Street, Salt Lake City, UT 84101-1234.",
     "12 Oak Street", "12 Oak Street, Salt Lake City, UT 84101-1234"),
    ("12 Oak Street\nSpringfield IL 62704", "12 Oak Street", "12 Oak Street\nSpringfield IL 62704"),
    ("12 Oak Street - NY 10001", "12 Oak Street", "12 Oak Street - NY 10001"),
])
def test_a_us_city_state_and_zip_after_an_address_join_the_address(text, street, whole):
    (span,) = lp.extend_addresses(text, [_address(text, street)])
    assert span["text"] == whole == text[span["start"]:span["end"]]
    assert (span["type"], span["raw_type"], span["score"]) == ("ADDRESS", "STREET_ADDRESS", 0.71)


@pytest.mark.parametrize("text, street, whole", [
    ("Atatürk Cad. No:5, 06420 Çankaya/Ankara adresinde",
     "Atatürk Cad. No:5", "Atatürk Cad. No:5, 06420 Çankaya/Ankara"),
    ("Moda Cad. No 3, Kadıköy / İstanbul.", "Moda Cad. No 3",
     "Moda Cad. No 3, Kadıköy / İstanbul"),
    ("Moda Cad. No 3\n34710 Kadıköy İstanbul", "Moda Cad. No 3",
     "Moda Cad. No 3\n34710 Kadıköy İstanbul"),
    ("Bağdat Cd. No 7 - ISTANBUL", "Bağdat Cd. No 7", "Bağdat Cd. No 7 - ISTANBUL"),
    ("Gazi Blv. No 9, 35000 İZMİR", "Gazi Blv. No 9", "Gazi Blv. No 9, 35000 İZMİR"),
])
def test_a_turkish_postcode_district_and_city_after_an_address_join_the_address(
        text, street, whole):
    (span,) = lp.extend_addresses(text, [_address(text, street, raw="TR_PATTERN:ADDRESS",
                                                  score=0.99)])
    assert span["text"] == whole


def test_a_street_address_span_is_extended_and_keeps_its_type():
    text = "Moda Cad. No 3, Kadıköy / İstanbul"
    (span,) = lp.extend_addresses(text, [_address(text, "Moda Cad. No 3",
                                                  etype="STREET_ADDRESS")])
    assert (span["type"], span["text"]) == ("STREET_ADDRESS", text)


def test_a_place_without_an_address_before_it_is_not_extended_by_this_rule():
    text = "Meeting with Ayse in Fairview, OR 97024 next week"
    name = _address(text, "Ayse", etype="NAME", raw="person")
    assert lp.extend_addresses(text, [name]) == [name]
    assert lp.extend_addresses(text, []) == []
    assert lp.place_after(text, text.index(" Fairview")) is not None   # the shape is there


@pytest.mark.parametrize("text, street", [
    ("12 Oak Street, Fairview, ZZ 97024", "12 Oak Street"),          # not a state code
    ("12 Oak Street, Fairview, AZ", "12 Oak Street"),                # no ZIP
    ("12 Oak Street\n\nFairview, OR 97024", "12 Oak Street"),        # two line breaks
    ("12 Oak Street; Fairview, OR 97024", "12 Oak Street"),          # not an allowed separator
    ("Moda Cad. No 3, Kadıköy / Moda", "Moda Cad. No 3"),           # no province
    ("Moda Cad. No 3, 99999 Ankara", "Moda Cad. No 3"),             # not a Turkish postcode
    ("Moda Cad. No 3,Ankaralı", "Moda Cad. No 3"),                  # a longer word
])
def test_text_that_is_not_a_place_part_is_not_added(text, street):
    (span,) = lp.extend_addresses(text, [_address(text, street)])
    assert span["text"] == street


def test_model_spans_inside_the_place_part_fold_into_the_address():
    text = "2718 North 17th Place • Fairview, OR 97024"
    spans = [_address(text, "2718 North 17th Place"),
             _address(text, "Fairview", etype="CITY", raw="city", score=0.9),
             _address(text, "97024", etype="ZIP_CODE", raw="zip code", score=0.8)]
    (span,) = lp.extend_addresses(text, spans)
    assert (span["type"], span["text"]) == ("ADDRESS", text)


def test_a_pattern_hit_in_the_place_part_keeps_its_span():
    text = "12 Oak Street, Fairview, OR 97024"
    street = _address(text, "12 Oak Street")
    rule = _address(text, "97024", etype="PATIENT_ID", raw="CUSTOM_PATTERN:7", score=1.0)
    out = lp.extend_addresses(text, [street, rule])
    assert [(e["type"], e["text"]) for e in out] == [("ADDRESS", "12 Oak Street"),
                                                     ("PATIENT_ID", "97024")]


def test_there_are_81_provinces_and_the_state_codes_are_two_letters():
    assert len(lp.TR_PROVINCES) == len(set(lp.TR_PROVINCES)) == 81
    assert all(len(code) == 2 and code.isupper() for code in lp.US_STATES)


def test_the_layer1_text_detector_extends_an_address(monkeypatch):
    text = "Adres: 2718 North 17th Place, Suite 210 • Fairview, OR 97024"
    street = "2718 North 17th Place, Suite 210"

    class _Gliner:
        configured = True

        def detect(self, _text):
            start = text.index(street)
            return [{"type": "ADDRESS", "text": street, "start": start,
                     "end": start + len(street), "score": 0.8, "raw_type": "address"}]

    monkeypatch.setattr(app_module, "detector", _Gliner())
    found = app_module._layer1_text_detect(text)
    assert [(e["type"], e["text"]) for e in found] == [
        ("ADDRESS", street + " • Fairview, OR 97024")]


# --------------------------------------------------------------------------- #
# Citation form "Surname, I.": the surname joins the initials' name span
# --------------------------------------------------------------------------- #
def _span(text, value, etype="NAME"):
    start = text.index(value)
    return {"type": etype, "text": value, "start": start, "end": start + len(value)}


@pytest.mark.parametrize("text, surname, initials", [
    ("Endocrine response: ER, PR\nFenwick, R.C. et al. 2019", "Fenwick", "R.C."),
    ("References\nKestrel, M., Smith, I.", "Kestrel", "M."),
    ("cited by Le Tourneau, J.-P. in 2020", "Le Tourneau", "J.-P."),
    ("Yılmaz, A. ve ark. 2021", "Yılmaz", "A."),
])
def test_a_surname_before_initials_joins_the_name_span(text, surname, initials):
    out = lp.extend_names_before_initials(text, [_span(text, initials)])
    assert len(out) == 1
    assert out[0]["text"] == f"{surname}, {initials}" and out[0]["type"] == "NAME"
    assert text[out[0]["start"]:out[0]["end"]] == out[0]["text"]


@pytest.mark.parametrize("text, value", [
    ("Fenwick, Robert visited", "Robert"),          # not initials only
    ("PR, R.C. listed", "R.C."),                     # no lowercase surname before
    ("Fenwick\nR.C.", "R.C."),                       # no comma on the same line
])
def test_other_shapes_are_left_alone(text, value):
    span = _span(text, value)
    assert lp.extend_names_before_initials(text, [span]) == [span]


def test_a_surname_already_in_another_span_is_not_taken():
    text = "Ankara, A. Kurum"
    city, initials = _span(text, "Ankara", "CITY"), _span(text, "A.")
    out = lp.extend_names_before_initials(text, [city, initials])
    assert [e["text"] for e in out] == ["Ankara", "A."]


def test_only_name_spans_are_extended():
    text = "Fenwick, R.C."
    span = _span(text, "R.C.", "ORGANIZATION")
    assert lp.extend_names_before_initials(text, [span]) == [span]


def test_a_name_span_over_the_surname_is_joined_with_the_initials():
    text = "Receptor ER, PR Fenwick, R.C., Hall, J. (2019)"
    over = {**_span(text, "PR Fenwick"), "score": 0.41}
    initials = {**_span(text, "R.C."), "score": 0.93}
    out = lp.extend_names_before_initials(text, [over, initials])
    names = [e for e in out if e["type"] == "NAME"]
    assert [e["text"] for e in names] == ["PR Fenwick, R.C."]
    assert names[0]["score"] == 0.93
    assert text[names[0]["start"]:names[0]["end"]] == names[0]["text"]


# --------------------------------------------------------------------------
# A name after a name field label
# --------------------------------------------------------------------------
@pytest.mark.parametrize("text, name", [
    ("Name: PATIENT TEST\nDate of Birth: ", "PATIENT TEST"),
    ("PATIENT: PATIENT TEST\nCN21-", "PATIENT TEST"),
    ("Patient\nName: PATIENT TEST", "PATIENT TEST"),
    ("Patient Name: Martha Rivera", "Martha Rivera"),
    ("Customer: Martha Rivera DOB: 01/02/1980", "Martha Rivera"),
    ("Name:\nMartha Rivera", "Martha Rivera"),
    ("Ad Soyad: Ahmet Yılmaz  TC: 12345678950", "Ahmet Yılmaz"),
    ("ADI SOYADI: AYŞE DEMİR", "AYŞE DEMİR"),
    ("Hasta Adı: Emine Şahin", "Emine Şahin"),
    ("Öğrenci\nZeynep Kaya\nTC Kimlik", "Zeynep Kaya"),
    ("Hasta / Patient\nAyşe Yılmaz", "Ayşe Yılmaz"),
    ("Abone / Subscriber\nMehmet Öztürk", "Mehmet Öztürk"),
    ("Hekim\nDr. Murat Yıldız", "Dr. Murat Yıldız"),
    ("Physician: J. O'Kerrigan", "J. O'Kerrigan"),
    ("• Name: Ana Marlowe-Quint", "Ana Marlowe-Quint"),
])
def test_value_after_a_name_label_is_a_name(text, name):
    found = [e for e in lp.detect(text) if e["type"] == "NAME"]
    assert [e["text"] for e in found] == [name]
    (e,) = found
    assert text[e["start"]:e["end"]] == name
    assert e["raw_type"] == "L1_PATTERN:LABELLED_NAME" and from_deterministic_detector(e)


@pytest.mark.parametrize("text", [
    "PHYSICIAN: \n2718 North 17th Place, Suite 210",
    "Patient\nSpecimen Information\nOrdered By",
    "Name\nDosage\nFrequency",
    "Patient: Female, 45",
    "Patient: 45-year-old woman",
    "Patient: This patient harbors an activating PIK3CA mutation, however the",
    "File Name: report.pdf",
    "Company Name: Example Corp",
    "Name: <PII:NAME:1cdadb729eaac121b1bae50d70d063a51fda829d3f8ece85a268b14e4a483bb7>",
    "Name: ***** *****",
    "Hasta No HN-55120934",
    "Name: Unknown",
    "Hasta\nKan Grubu",
    "Öğrenci\nDoğum Tarihi",
    "the patient: was seen",
])
def test_no_name_without_a_name_label_and_value(text):
    assert [e for e in lp.detect(text) if e["type"] == "NAME"] == []


def test_labelled_name_survives_the_document_role_word_filter():
    """The role-word rule drops "PATIENT" spans from the detector; the labelled value
    is a deterministic span, so the whole test name stays redacted."""
    from orchestrator import layer1_filters
    text = "Name: PATIENT TEST\nPATIENT: PATIENT TEST\nThis patient harbors a mutation."
    spans = lp.detect(text) + [{"type": "NAME", "text": "patient", "start": 46, "end": 53,
                                 "score": 0.9, "raw_type": "PERSON"}]
    kept = layer1_filters.document_names(text, layer1_filters.filter_spans(text, spans))
    names = sorted(text[e["start"]:e["end"]] for e in kept if e["type"] == "NAME")
    assert names == ["PATIENT TEST", "PATIENT TEST"]


@pytest.mark.parametrize("text, names", [
    ("Pellow, GW, Tam, M., Corin, P. et al", ["Pellow, GW", "Tam, M.", "Corin, P."]),
    ("Varden, G., M. M. Rowan, et al. (2008)", ["Varden, G."]),
    ("Pellow, GW, A. Marlowe-Quint et. al. (2017)", ["Pellow, GW"]),
    ("Harwick, J.M.S., Ashby, C.L.", ["Harwick, J.M.S.", "Ashby, C.L."]),
    ("Talbot, N.S.A., Fenwick, R.C.", ["Talbot, N.S.A.", "Fenwick, R.C."]),
    ("Smith, J. et al (2018)", ["Smith, J."]),
])
def test_cited_authors_are_names(text, names):
    found = [e for e in lp.detect(text) if e["raw_type"] == "L1_PATTERN:CITATION_NAME"]
    assert [e["text"] for e in found] == names


@pytest.mark.parametrize("text", [
    "Fairview, OR 97024", "Ankara, TR. Istanbul", "Daniel Whitford, MD, PhD, Medical Director",
    "ER, PR", "Paris, France, Lyon, Nice", "Paris, F. Smith", "Ahmet Yılmaz, TC Kimlik",
])
def test_places_credentials_and_lists_are_not_cited_authors(text):
    assert [e for e in lp.detect(text) if e["raw_type"] == "L1_PATTERN:CITATION_NAME"] == []


def test_a_name_span_grows_over_the_initials_after_it_but_not_over_credentials():
    text = "Varden, G., and Whitford, MD, PhD"
    second = text.index("Whitford")
    out = lp.extend_names_over_initials(text, [{"type": "NAME", "start": 0, "end": len("Varden")},
                                                {"type": "NAME", "start": second,
                                                 "end": second + len("Whitford")}])
    assert [text[e["start"]:e["end"]] for e in out] == ["Varden, G.", "Whitford"]
