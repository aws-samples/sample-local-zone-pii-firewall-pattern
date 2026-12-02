# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""No model may clear a validated, deterministic or high-risk span.

Covers ``orchestrator.span_guard`` (the rule), the low-confidence span check on a page
crop (``redactor.redact.verify_low_confidence_entities``: the checker is never called
for such a span and it stays redacted, even when the checker would answer "no"), and
the /chat second opinion (``app._verify_detections_with_gemma``). A low-score
GLiNER-only NAME can still be dropped by a clear "no".
"""
from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from e2e_support import tc_kimlik, tr_iban
from orchestrator import span_guard
from orchestrator.turkish_patterns import luhn_valid, vkn_valid
from redactor import redact
from redactor.redact import Page, Word

_RNG = random.Random(20)
TCKN = tc_kimlik(_RNG)
IBAN = tr_iban(_RNG)
CARD = "4111 1111 1111 1111"       # Luhn-valid test card number
CARD_BAD = "4111 1111 1111 1112"   # fails Luhn


def _vkn() -> str:
    for n in range(1_000_000_000, 1_000_100_000):
        if vkn_valid(str(n)):
            return str(n)
    raise AssertionError("no VKN in range")


VKN = _vkn()


# --------------------------------------------------------------------------- #
# The rule
# --------------------------------------------------------------------------- #
def test_luhn_accepts_a_valid_card_and_refuses_a_changed_digit():
    assert luhn_valid(CARD.replace(" ", ""))
    assert not luhn_valid(CARD_BAD.replace(" ", ""))
    assert not luhn_valid("123")


@pytest.mark.parametrize("text", [
    TCKN, f"No: {TCKN[:3]} {TCKN[3:6]} {TCKN[6:9]} {TCKN[9:]}", IBAN, IBAN.replace(" ", ""),
    VKN, CARD, CARD.replace(" ", "-"),
])
def test_a_checksum_valid_value_is_validated(text):
    assert span_guard.value_is_validated(text)
    assert span_guard.model_review_barred({"type": "NAME", "text": text}) == "validated"


@pytest.mark.parametrize("text", ["Ahmet Yılmaz", CARD_BAD, "12345678901", "TR00 1234"])
def test_other_values_are_not_validated(text):
    assert not span_guard.value_is_validated(text)


@pytest.mark.parametrize("raw_type", ["TR_PATTERN:PHONE", "CUSTOM_PATTERN:7",
                                      "person+CUSTOM_PATTERN:3"])
def test_a_deterministic_detector_bars_model_review(raw_type):
    entity = {"type": "PHONE", "text": "+90 532 1l1 2233", "raw_type": raw_type}
    assert span_guard.model_review_barred(entity) == "deterministic"


@pytest.mark.parametrize("etype", ["TC_KIMLIK", "IBAN", "TR_TAX_ID", "CREDIT_CARD",
                                   "CREDIT_CARD_EXPIRY", "card expiry", "CVV", "cvc",
                                   "PASSWORD", "HEALTH_RECORD", "SSN"])
def test_a_block_default_type_bars_model_review_after_alias_normalization(etype):
    assert span_guard.model_review_barred({"type": etype, "text": "xx"}) == "high_risk"


@pytest.mark.parametrize("etype", ["NAME", "person", "ADDRESS", "PHONE", "EMAIL", "CITY"])
def test_a_gliner_only_span_of_a_lower_risk_type_may_be_reviewed(etype):
    entity = {"type": etype, "text": "Ahmet", "raw_type": etype.upper()}
    assert span_guard.model_review_barred(entity) is None


# --------------------------------------------------------------------------- #
# The low-confidence span check on a page crop
# --------------------------------------------------------------------------- #
class _FakeImage:
    size = (800, 400)
    width, height = size

    def convert(self, _mode):
        return self

    def crop(self, _box):
        return self


def _page_with(text: str) -> Page:
    word = Word(text=text, bbox=(10.0, 20.0, 300.0, 40.0), start=0, end=len(text),
                confidence=0.99)
    return Page(image=_FakeImage(), words=[word], text=text, text_source="ocr")


def _check(entity: dict):
    calls = []

    def checker(_image, candidate):
        calls.append(candidate)
        return False  # a clear "no": would drop anything it is asked about

    kept, stats = redact.verify_low_confidence_entities(
        _page_with(entity["text"]), [entity], checker)
    return kept, stats, calls


@pytest.mark.parametrize("etype, text, reason", [
    ("TC_KIMLIK", TCKN, "validated"),
    ("IBAN", IBAN, "validated"),
    ("TR_TAX_ID", VKN, "validated"),
    ("CREDIT_CARD", CARD, "validated"),
    ("CREDIT_CARD_EXPIRY", "09/29", "high_risk"),
    ("CREDIT_CARD_CVV", "123", "high_risk"),
    ("TC_KIMLIK", "1234567B901", "high_risk"),   # mis-read: no checksum, still BLOCK type
    ("CREDIT_CARD", CARD_BAD, "high_risk"),
])
def test_a_low_score_protected_span_stays_redacted_and_the_checker_is_never_called(
        etype, text, reason):
    entity = {"type": etype, "text": text, "start": 0, "end": len(text), "score": 0.64,
              "raw_type": etype.lower()}
    kept, stats, calls = _check(entity)
    assert calls == []
    assert [e["text"] for e in kept] == [text]
    assert kept[0]["verification"] == f"kept_{reason}"
    assert stats["protected"] == 1 and stats["checked"] == 0 and stats["rejected"] == 0


def test_a_deterministic_low_score_span_stays_redacted():
    entity = {"type": "PHONE", "text": "+90 532 111 22 33", "start": 0, "end": 17,
              "score": 0.5, "raw_type": "TR_PATTERN:PHONE"}
    kept, stats, calls = _check(entity)
    assert calls == [] and len(kept) == 1 and stats["protected"] == 1


def test_a_low_score_gliner_only_name_is_still_dropped_by_a_clear_no():
    entity = {"type": "NAME", "text": "Kontrol Tarihi", "start": 0, "end": 14,
              "score": 0.41, "raw_type": "person"}
    kept, stats, calls = _check(entity)
    assert len(calls) == 1
    assert kept == []
    assert stats["rejected"] == 1 and stats["protected"] == 0


def test_the_protected_count_is_logged_without_values(caplog):
    entity = {"type": "TC_KIMLIK", "text": TCKN, "start": 0, "end": 11, "score": 0.64}
    with caplog.at_level("INFO", logger="redactor.redact"):
        _check(entity)
    assert "1 low-confidence span(s) kept redacted without a model check" in caplog.text
    assert TCKN not in caplog.text


# --------------------------------------------------------------------------- #
# The /chat second opinion
# --------------------------------------------------------------------------- #
class _RejectAll:
    enabled = True

    def __init__(self):
        self.calls = []

    def verify_pii(self, _text, candidates):
        self.calls.append([c["type"] for c in candidates])
        return set()  # rejects every candidate it is shown


@pytest.fixture
def chat_verify(monkeypatch):
    import orchestrator.app as app_module

    flags = {}
    monkeypatch.setattr(app_module, "rulesdb", SimpleNamespace(
        get_verify_with_gemma=lambda etype: flags.get(etype, False)))
    monkeypatch.setattr(app_module, "_notify_admin", lambda *a, **k: None)
    checker = _RejectAll()
    monkeypatch.setattr(app_module, "vision_client", checker)
    return SimpleNamespace(run=app_module._verify_detections_with_gemma, flags=flags,
                           checker=checker)


def test_chat_keeps_a_validated_or_high_risk_span_that_opted_into_gemma(chat_verify):
    chat_verify.flags.update({"TC_KIMLIK": True, "CREDIT_CARD_CVV": True, "NAME": True})
    entities = [
        {"type": "TC_KIMLIK", "text": TCKN, "start": 0, "end": 11},
        {"type": "CREDIT_CARD_CVV", "text": "123", "start": 12, "end": 15},
        {"type": "NAME", "text": "Deniz", "start": 16, "end": 21, "raw_type": "person"},
    ]
    kept = chat_verify.run("message", entities, "sess")
    assert [e["type"] for e in kept] == ["TC_KIMLIK", "CREDIT_CARD_CVV"]
    assert chat_verify.checker.calls == [["NAME"]]


def test_chat_never_calls_the_model_when_every_opted_in_span_is_protected(chat_verify):
    chat_verify.flags.update({"IBAN": True})
    entities = [{"type": "IBAN", "text": IBAN, "start": 0, "end": len(IBAN)}]
    assert chat_verify.run("message", entities, "sess") == entities
    assert chat_verify.checker.calls == []
