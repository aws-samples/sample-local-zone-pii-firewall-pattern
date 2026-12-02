# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The sample PDFs carry identifiers the in-zone pattern detector accepts.

static/samples/*.pdf (scripts/generate_samples.py) are real one-page PDFs with a text
layer. Every TC Kimlik No printed in them is a check-digit-valid synthetic test
pattern, so both the checksum-validated pattern detector
(orchestrator/turkish_patterns.py) and GLiNER are exercised on them. The text is read
with the redactor's own rasterizer, the way an upload reads it.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from orchestrator import turkish_patterns
from redactor.redact import rasterize


REPO = Path(__file__).resolve().parents[2]
SAMPLES = REPO / "static" / "samples"
GENERATOR = REPO / "scripts" / "generate_samples.py"

# The TC Kimlik No on each sample.
TCKN = {
    "telecom_subscriber.pdf": "12345678950",
    "healthcare_patient.pdf": "98765432150",
    "healthcare_lab.pdf": "34567890170",
    "education_student.pdf": "45678901280",
    "education_transcript.pdf": "78901234510",
}
# The IBAN on the billing sample (the pattern detector validates mod-97).
IBAN = ("telecom_billing.pdf", "TR33 0006 1005 1978 6457 8413 26")


def _text(name: str) -> str:
    (page,) = rasterize((SAMPLES / name).read_bytes(), "application/pdf", dpi=72)
    assert page.text_source == "text_layer", f"{name} has no text layer"
    return page.text


def _found(text: str, etype: str) -> set:
    return {re.sub(r"\s", "", e["text"]) for e in turkish_patterns.detect(text)
            if e["type"] == etype}


def test_every_sample_is_a_one_page_pdf_with_a_text_layer():
    names = sorted(p.name for p in SAMPLES.glob("*.pdf"))
    assert len(names) == 6
    for name in names:
        assert (SAMPLES / name).read_bytes().startswith(b"%PDF-")
        assert _text(name).strip()


@pytest.mark.parametrize("name,number", sorted(TCKN.items()))
def test_each_sample_tc_kimlik_is_check_digit_valid_and_detected(name, number):
    assert turkish_patterns.tckn_valid(number)
    text = _text(name)
    assert number in text
    assert number in _found(text, "TC_KIMLIK")


def test_no_sample_prints_an_eleven_digit_number_that_fails_the_check():
    for path in SAMPLES.glob("*.pdf"):
        for number in re.findall(r"(?<!\d)[1-9]\d{10}(?!\d)", _text(path.name)):
            assert turkish_patterns.tckn_valid(number), f"{path.name}: {number}"


def test_the_generator_prints_exactly_these_tc_kimlik_numbers():
    source = GENERATOR.read_text(encoding="utf-8")
    printed = set(re.findall(r'"TC Kimlik(?: No)?", "(\d{11})"', source))
    assert printed == set(TCKN.values())
    assert "check-digit-valid test patterns, not real identities" in source


def test_the_sample_iban_is_mod97_valid_and_detected():
    name, iban = IBAN
    assert turkish_patterns.iban_valid(iban)
    assert iban.replace(" ", "") in _found(_text(name), "IBAN")
