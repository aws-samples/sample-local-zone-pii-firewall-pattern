# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The cross-page pass copies a detected value onto the pages it was missed on.

A copy carries the type, raw_type and score of the span it was copied from and is
marked ``source="cross_page"``, so the low-confidence check treats it like the
original: a low-scored copy is shown to the region verifier, a deterministic copy stays
exempt from it, and a value the Layer 1 filters dropped is never copied.
"""
from __future__ import annotations

import re

import pytest
from PIL import Image

import redactor.redact as redact_mod
from orchestrator import layer1_filters
from redactor.redact import (Page, Word, _collect_known_pii_values, _locate_values,
                             redact_document)


def _page(text: str) -> Page:
    """A text-layer page with one word box per whitespace-separated word."""
    words = [
        Word(text=m.group(0), bbox=(10.0 + 8 * m.start(), 10.0, 10.0 + 8 * m.end(), 30.0),
             start=m.start(), end=m.end())
        for m in re.finditer(r"\S+", text)
    ]
    return Page(image=Image.new("RGB", (900, 60), "white"), words=words, text=text,
                text_source="text_layer")


@pytest.fixture
def pages(monkeypatch):
    """Install the given pages in place of rasterization."""
    def install(*texts):
        built = [_page(t) for t in texts]
        monkeypatch.setattr(redact_mod, "rasterize", lambda *a, **k: built)
        return built
    return install


def _span(text, value, etype, **extra):
    start = text.index(value)
    return {"type": etype, "text": value, "start": start, "end": start + len(value),
            **extra}


def _detector(per_page):
    """A detector returning ``per_page[text]`` for each page text."""
    return lambda text: [dict(e) for e in per_page.get(text, [])]


class _Verifier:
    """Records what it is shown and answers ``answer`` for every span."""

    def __init__(self, answer):
        self.answer = answer
        self.seen = []

    def __call__(self, _region, info):
        self.seen.append(info)
        return self.answer


def _copies(result):
    return [e for e in result.entities if e.get("source") == "cross_page"]


# --------------------------------------------------------------------------
# _collect_known_pii_values / _locate_values
# --------------------------------------------------------------------------
def test_a_copy_keeps_type_raw_type_and_score():
    known = _collect_known_pii_values([[
        {"type": "PATIENT_ID", "text": "MRN 4471", "start": 0, "end": 8,
         "score": 0.51, "raw_type": "MEDICAL_RECORD_NUMBER"},
    ]])
    assert known == [{"type": "PATIENT_ID", "text": "MRN 4471",
                      "raw_type": "MEDICAL_RECORD_NUMBER", "score": 0.51}]
    located = _locate_values("Ref MRN 4471", known, [])
    assert located == [{"type": "PATIENT_ID", "text": "MRN 4471", "start": 4, "end": 12,
                        "raw_type": "MEDICAL_RECORD_NUMBER", "score": 0.51}]


def test_the_highest_score_of_a_repeated_value_wins():
    known = _collect_known_pii_values([
        [{"type": "NAME", "text": "Daniel Whitford", "score": 0.55, "raw_type": "PERSON"}],
        [{"type": "NAME", "text": "daniel whitford", "score": 0.93, "raw_type": "PERSON"}],
        [{"type": "NAME", "text": "Daniel Whitford", "score": 0.61, "raw_type": "PERSON"}],
    ])
    assert len(known) == 1
    assert known[0]["score"] == 0.93


def test_a_deterministic_occurrence_keeps_its_raw_type_over_a_higher_model_score():
    known = _collect_known_pii_values([
        [{"type": "PATIENT_ID", "text": "HN-20231", "score": 1.0,
          "raw_type": "MEDICAL_RECORD_NUMBER"}],
        [{"type": "PATIENT_ID", "text": "HN-20231", "score": 0.99,
          "raw_type": "L1_PATTERN:PATIENT_NUMBER"}],
    ])
    assert known[0]["raw_type"] == "L1_PATTERN:PATIENT_NUMBER"
    assert known[0]["score"] == 1.0


def test_a_value_without_a_score_is_copied_without_one():
    """A span without a score is never low-confidence; its copy is not either."""
    known = _collect_known_pii_values([[{"type": "NAME", "text": "Ahmet Yılmaz"}]])
    assert known == [{"type": "NAME", "text": "Ahmet Yılmaz"}]
    assert "score" not in _locate_values("Ahmet Yılmaz", known, [])[0]


def test_a_scored_occurrence_gives_an_unscored_one_its_score():
    known = _collect_known_pii_values([
        [{"type": "NAME", "text": "Ahmet Yılmaz"}],
        [{"type": "NAME", "text": "Ahmet Yılmaz", "score": 0.42}],
    ])
    assert known[0]["score"] == 0.42


# --------------------------------------------------------------------------
# Through redact_document
# --------------------------------------------------------------------------
def test_a_low_scored_copy_is_rechecked_and_dropped_like_the_original(pages):
    first, second = "Accession MRN 4471 page one", "Footer MRN 4471 page two"
    pages(first, second)
    verifier = _Verifier(False)
    result = redact_document(
        b"", "application/pdf",
        _detector({first: [_span(first, "MRN 4471", "PATIENT_ID", score=0.51,
                                 raw_type="MEDICAL_RECORD_NUMBER")]}),
        region_verifier=verifier,
    )
    # Both the original and the copy were shown to the checker, with the same score.
    assert [s["page"] for s in verifier.seen] == [0, 1]
    assert {s["confidence"]["detector"] for s in verifier.seen} == {0.51}
    assert result.entities == []
    assert result.verification["rejected"] == 2


def test_a_kept_copy_carries_the_source_marker_and_the_score(pages):
    first, second = "Accession MRN 4471 page one", "Footer MRN 4471 page two"
    pages(first, second)
    result = redact_document(
        b"", "application/pdf",
        _detector({first: [_span(first, "MRN 4471", "PATIENT_ID", score=0.51,
                                 raw_type="MEDICAL_RECORD_NUMBER")]}),
        region_verifier=_Verifier(True),
    )
    copies = _copies(result)
    assert len(copies) == 1
    copy = copies[0]
    assert copy["type"] == "PATIENT_ID"
    assert copy["raw_type"] == "MEDICAL_RECORD_NUMBER"
    assert copy["score"] == 0.51
    assert copy["confidence"]["detector"] == 0.51
    assert copy["verification"] == "confirmed"


def test_a_deterministic_copy_stays_exempt_from_the_checker(pages):
    first, second = "Protocol HN-20231 page one", "Footer HN-20231 page two"
    pages(first, second)
    verifier = _Verifier(False)
    result = redact_document(
        b"", "application/pdf",
        _detector({first: [_span(first, "HN-20231", "PATIENT_ID", score=0.5,
                                 raw_type="CUSTOM_PATTERN:7")]}),
        region_verifier=verifier,
    )
    assert verifier.seen == []
    assert len(result.entities) == 2
    copy = _copies(result)[0]
    assert copy["raw_type"] == "CUSTOM_PATTERN:7"
    assert copy["verification"] == "kept_deterministic"


def test_a_confident_copy_is_not_sent_to_the_checker(pages):
    first, second = "Signed Daniel Whitford", "Reviewed by Daniel Whitford"
    pages(first, second)
    verifier = _Verifier(False)
    result = redact_document(
        b"", "application/pdf",
        _detector({first: [_span(first, "Daniel Whitford", "NAME", score=0.95,
                                 raw_type="PERSON")]}),
        region_verifier=verifier,
    )
    assert verifier.seen == []
    assert len(_copies(result)) == 1


def test_a_value_the_layer1_filters_dropped_is_not_copied(pages):
    first = "PIK3CA mutation found in the patient sample"
    second = "PIK3CA was reviewed for the patient by Daniel Whitford"
    pages(first, second)
    raw = {
        first: [_span(first, "PIK3CA", "NAME", score=0.62, raw_type="PERSON"),
                _span(first, "patient", "NAME", score=0.58, raw_type="PERSON")],
        second: [_span(second, "Daniel Whitford", "NAME", score=0.95, raw_type="PERSON")],
    }

    def detector(text):
        spans = _detector(raw)(text)
        return layer1_filters.document_names(text, layer1_filters.filter_spans(text, spans))

    result = redact_document(b"", "application/pdf", detector)
    texts = [e["text"] for e in result.entities]
    assert texts == ["Daniel Whitford"]
    assert _copies(result) == []
