# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Tests for the low-confidence VLM verification pass (Case 1 of the QA loop).

WHY THIS FILE EXISTS
--------------------
This is the ONE stage in the redaction pipeline whose effect is to REMOVE redaction
boxes. Every other stage can only add coverage, so an error there over-redacts (ugly,
but safe); an error here leaks PII out of a document that reported success. The tests are
therefore weighted heavily towards the fail-closed contract rather than the happy path:
a verifier that raises, times out, returns nonsense, returns None, or cannot be given a
crop at all must all leave the redaction in place. Only an explicit ``False`` drops one.

The second theme is that a MISSING confidence signal must never read as low confidence.
A PDF text layer reports no OCR score and a detector without scores reports no
score, so if absent counted as shaky, every span of every digital PDF would be routed
through the vision model -- turning a ~4s text path into one VLM call per entity.
"""
from __future__ import annotations

import pytest

from backend.redactor import redact
from backend.redactor.redact import Page, Word


def _page(words, image=None):
    return Page(image=image or _FakeImage(), words=list(words),
                text=" ".join(w.text for w in words), text_source="ocr")


class _FakeImage:
    """Enough of a PIL image for the crop path: size, convert, crop."""

    def __init__(self, width=800, height=400):
        self.size = (width, height)
        self.width = width
        self.height = height
        self.crops = []

    def convert(self, _mode):
        return self

    def crop(self, box):
        self.crops.append(box)
        return _FakeImage(int(box[2] - box[0]), int(box[3] - box[1]))


def _word(text, start, confidence, x0=10.0):
    return Word(text=text, bbox=(x0, 20.0, x0 + 80.0, 40.0), start=start,
                end=start + len(text), confidence=confidence)


# --------------------------------------------------------------------------- #
# Confidence computation
# --------------------------------------------------------------------------- #
def test_entity_confidence_uses_the_worst_covered_word():
    """A value is only as trustworthy as its worst-read run; a mean would hide it."""
    words = [_word("Ahmet", 0, 0.99), _word("Yilmaz", 6, 0.41, x0=100.0)]
    entity = {"type": "NAME", "text": "Ahmet Yilmaz", "start": 0, "end": 12}
    assert redact.entity_confidence(words, entity)["ocr"] == pytest.approx(0.41)


def test_entity_confidence_is_none_without_ocr_scores():
    """A PDF text layer is read, not guessed: there is no confidence to invent."""
    words = [_word("Ahmet", 0, None)]
    entity = {"type": "NAME", "text": "Ahmet", "start": 0, "end": 5}
    assert redact.entity_confidence(words, entity)["ocr"] is None


def test_entity_confidence_passes_through_a_detector_score():
    words = [_word("Ahmet", 0, 0.99)]
    entity = {"type": "NAME", "text": "Ahmet", "start": 0, "end": 5, "score": 0.55}
    assert redact.entity_confidence(words, entity)["detector"] == pytest.approx(0.55)


def test_missing_signals_are_not_low_confidence():
    """The load-bearing default: absent != shaky. See the module docstring."""
    assert redact.is_low_confidence({"ocr": None, "detector": None}) is False


@pytest.mark.parametrize("confidence,expected", [
    ({"ocr": 0.79, "detector": None}, True),
    ({"ocr": 0.81, "detector": None}, False),
    ({"ocr": None, "detector": 0.69}, True),
    ({"ocr": None, "detector": 0.71}, False),
    ({"ocr": 0.99, "detector": 0.10}, True),   # either signal is enough
])
def test_low_confidence_thresholds(confidence, expected):
    assert redact.is_low_confidence(confidence) is expected


# --------------------------------------------------------------------------- #
# The verification pass
# --------------------------------------------------------------------------- #
_LOW = {"type": "TR_PHONE", "text": "+90 532 1l1 2233", "start": 0, "end": 16}
_HIGH = {"type": "NAME", "text": "Ahmet", "start": 17, "end": 22}


def _mixed_page():
    return _page([
        _word("+90 532 1l1 2233", 0, 0.57),
        _word("Ahmet", 17, 0.99, x0=200.0),
    ])


def test_confident_spans_are_never_sent_to_the_verifier():
    """The pass must cost nothing on a clean page."""
    calls = []
    kept, stats = redact.verify_low_confidence_entities(
        _mixed_page(), [_HIGH], lambda img, c: calls.append(c) or True
    )
    assert calls == []
    assert stats["checked"] == 0
    assert len(kept) == 1


def test_explicit_rejection_drops_the_span():
    kept, stats = redact.verify_low_confidence_entities(
        _mixed_page(), [_LOW, _HIGH], lambda img, c: False
    )
    assert [e["text"] for e in kept] == ["Ahmet"]
    assert stats == {"checked": 1, "confirmed": 0, "rejected": 1,
                     "indeterminate": 0, "low_confidence": 1, "budget_skipped": 0,
                     "protected": 0}


def test_confirmation_keeps_the_span():
    kept, stats = redact.verify_low_confidence_entities(
        _mixed_page(), [_LOW, _HIGH], lambda img, c: True
    )
    assert len(kept) == 2
    assert stats["confirmed"] == 1
    assert next(e for e in kept if e["type"] == "TR_PHONE")["verification"] == "confirmed"


# -- fail-closed contract --------------------------------------------------- #
def test_no_verifier_keeps_everything_and_still_annotates():
    kept, stats = redact.verify_low_confidence_entities(_mixed_page(), [_LOW, _HIGH], None)
    assert len(kept) == 2
    assert stats["checked"] == 0
    # Confidence must still be reported even with the pass disabled: it is what the
    # status API surfaces and what an operator tunes the thresholds from.
    assert kept[0]["confidence"]["ocr"] == pytest.approx(0.57)


def test_a_raising_verifier_keeps_the_redaction():
    def boom(_image, _candidate):
        raise RuntimeError("connection reset")

    kept, stats = redact.verify_low_confidence_entities(_mixed_page(), [_LOW], boom)
    assert len(kept) == 1, "an exception must not strip a redaction"
    assert stats["indeterminate"] == 1
    assert kept[0]["verification"] == "error"


def test_an_indeterminate_answer_keeps_the_redaction():
    kept, stats = redact.verify_low_confidence_entities(
        _mixed_page(), [_LOW], lambda img, c: None
    )
    assert len(kept) == 1
    assert stats["indeterminate"] == 1
    assert kept[0]["verification"] == "indeterminate"


@pytest.mark.parametrize("answer", ["", "maybe", 0, 1, "NO", object()])
def test_only_boolean_false_ever_drops_a_span(answer):
    """Truthy/falsey is not enough -- the check must be `is False`.

    A verifier returning 0 or "" (e.g. a mangled parse) would drop the span under a
    truthiness test. Only the real boolean False may.
    """
    kept, _stats = redact.verify_low_confidence_entities(
        _mixed_page(), [_LOW], lambda img, c: answer
    )
    assert len(kept) == 1, f"answer {answer!r} must not drop the span"


def test_a_span_with_no_covering_words_is_kept_and_not_verified():
    """No covering words means no confidence signal, so there is nothing to doubt.

    It is kept (and redacted) without a VLM call. Sending it would be pointless: with
    no geometry there is no crop to show.
    """
    page = _page([_word("+90 532 1l1 2233", 0, 0.57)])
    orphan = {"type": "TR_PHONE", "text": "unknown", "start": 900, "end": 910}
    calls = []
    kept, stats = redact.verify_low_confidence_entities(
        page, [orphan], lambda i, c: calls.append(c) or False
    )
    assert len(kept) == 1, "a span with no confidence signal must not be dropped"
    assert calls == []
    assert stats["checked"] == 0


def test_an_offpage_low_confidence_span_keeps_the_redaction():
    """Geometry that does not intersect the page yields no crop -> keep it."""
    offpage = Word(text="+90 532 1l1 2233", bbox=(-500.0, -500.0, -400.0, -480.0),
                   start=0, end=16, confidence=0.57)
    page = _page([offpage])
    kept, stats = redact.verify_low_confidence_entities(page, [_LOW], lambda i, c: False)
    assert len(kept) == 1
    assert kept[0]["verification"] == "unlocatable"
    assert stats["checked"] == 0
    assert stats["low_confidence"] == 1


# -- latency budget --------------------------------------------------------- #
def _many_low_confidence(n):
    words, entities = [], []
    for i in range(n):
        start = i * 6
        words.append(Word(text=f"val{i:02d}", bbox=(10.0 + i, 20.0, 60.0 + i, 40.0),
                          start=start, end=start + 5, confidence=0.5))
        entities.append({"type": "NAME", "text": f"val{i:02d}",
                         "start": start, "end": start + 5})
    return _page(words), entities


def test_the_per_page_budget_caps_verification_calls():
    """Each call is ~75s on CPU, so an unbounded page could run for tens of minutes."""
    calls = []
    page, entities = _many_low_confidence(12)
    kept, stats = redact.verify_low_confidence_entities(
        page, entities, lambda i, c: calls.append(c) or True, max_per_page=4
    )
    assert len(calls) == 4
    assert stats["checked"] == 4
    assert stats["low_confidence"] == 12
    assert stats["budget_skipped"] == 8
    # Everything is still returned: the budget skips VERIFICATION, not redaction.
    assert len(kept) == 12


def test_spans_over_budget_are_kept_not_dropped():
    """The budget must fail closed: unverified means redacted, never skipped."""
    page, entities = _many_low_confidence(6)
    kept, _stats = redact.verify_low_confidence_entities(
        page, entities, lambda i, c: False, max_per_page=2
    )
    # 2 verified and rejected -> dropped; the other 4 were never asked -> kept.
    assert len(kept) == 4
    assert all(e.get("verification") == "budget_skipped" for e in kept)


def test_a_zero_budget_disables_the_cap():
    calls = []
    page, entities = _many_low_confidence(5)
    redact.verify_low_confidence_entities(
        page, entities, lambda i, c: calls.append(c) or True, max_per_page=0
    )
    assert len(calls) == 5


# -- what the verifier is shown --------------------------------------------- #
def test_the_crop_includes_context_padding_and_the_candidate_details():
    seen = {}

    def verifier(image, candidate):
        seen["candidate"] = candidate
        seen["size"] = image.size
        return True

    page = _mixed_page()
    redact.verify_low_confidence_entities(page, [_LOW], verifier, pad_px=24, page_index=3)
    # word bbox is (10,20,90,40); padded by 24 and clamped to the page
    assert page.image.crops == [(0, 0, 114, 64)]
    assert seen["candidate"]["type"] == "TR_PHONE"
    assert seen["candidate"]["page"] == 3
    assert seen["candidate"]["confidence"]["ocr"] == pytest.approx(0.57)
