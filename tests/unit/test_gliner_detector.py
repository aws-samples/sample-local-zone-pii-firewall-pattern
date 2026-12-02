# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""GlinerDetector: the Layer 1 text detector that calls the in-zone GLiNER host.

The HTTP transport is replaced by ``gliner_test_support.FakeGlinerTransport``, so these
tests exercise the real windowing, offset mapping, de-duplication, type normalisation
and fail-closed handling with no network.
"""
from __future__ import annotations

import requests
import pytest

from gliner_test_support import (
    FakeGlinerTransport,
    FakeResponse,
    find_entities,
    make_detector,
    throwaway_credential,
)
from orchestrator.cognito_m2m import M2MTokenError
from orchestrator.gliner_detector import (
    DetectionInputTooLarge,
    DetectionUnavailable,
    GlinerDetector,
    UnconfiguredDetector,
    detector_from_env,
    split_windows,
)

SENTENCE = "Martha Rivera called from +90 555 012 3456."


# --------------------------------------------------------------------------- #
# Request shape and auth
# --------------------------------------------------------------------------- #
def test_bearer_header_is_sent_and_there_is_no_shared_key():
    detector, transport, bearer = make_detector()
    detector.detect(SENTENCE)
    assert len(transport.calls) == 1
    call = transport.calls[0]
    assert call["url"] == "http://10.0.2.17:8000/detect"
    assert call["headers"]["Authorization"] == f"Bearer {bearer}"
    assert [h for h, v in call["headers"].items() if bearer in str(v)] == ["Authorization"]
    # A 302 from the middleware must surface as a failure, not be followed.
    assert call["allow_redirects"] is False
    assert call["json"]["text"] == SENTENCE
    assert call["timeout"] == detector.timeout


def test_header_value_is_stripped_of_cr_lf_nul():
    raw = throwaway_credential()
    detector, transport, _ = make_detector(token_provider=lambda: f"{raw}\r\nX-Evil: 1\x00")
    detector.detect(SENTENCE)
    value = transport.calls[0]["headers"]["Authorization"]
    assert "\r" not in value and "\n" not in value and "\x00" not in value
    assert value.startswith(f"Bearer {raw}")


def test_default_token_provider_uses_the_inference_scope(monkeypatch):
    seen = []
    bearer = throwaway_credential()

    def fake_get_token(scope):
        seen.append(scope)
        return bearer

    monkeypatch.setattr("orchestrator.gliner_detector.get_token", fake_get_token)
    transport = FakeGlinerTransport()
    GlinerDetector("http://10.0.2.17:8000", post_fn=transport).detect(SENTENCE)
    assert seen == ["pii-firewall/inference"]
    assert transport.calls[0]["headers"]["Authorization"] == f"Bearer {bearer}"


# --------------------------------------------------------------------------- #
# Contract: offsets, sorting, normalisation
# --------------------------------------------------------------------------- #
def test_offsets_index_the_original_text_and_types_are_canonical():
    detector, _, _ = make_detector()
    found = detector.detect(SENTENCE)
    assert [e["type"] for e in found] == ["NAME", "PHONE"]
    assert [e["raw_type"] for e in found] == ["PERSON", "PHONE_NUMBER"]
    for entity in found:
        assert SENTENCE[entity["start"]:entity["end"]] == entity["text"]
        assert isinstance(entity["score"], float)
    assert found[0]["text"] == "Martha Rivera"
    assert found[1]["text"] == "+90 555 012 3456"


@pytest.mark.parametrize("raw, canonical", [
    ("PERSON", "NAME"),
    ("PHONE_NUMBER", "PHONE"),
    ("TURKISH_IDENTIFICATION_NUMBER", "TC_KIMLIK"),
    ("IBAN", "IBAN"),
    ("DATE_OF_BIRTH", "DATE_OF_BIRTH"),
    ("STREET_ADDRESS", "STREET_ADDRESS"),
    ("ZIP_CODE", "ZIP_CODE"),
    ("MEDICAL_RECORD_NUMBER", "PATIENT_ID"),
    ("ORGANIZATION", "ORGANIZATION"),
])
def test_gliner_types_are_normalised_through_entity_policy(raw, canonical):
    text = "value 12345678901 here"

    def respond(window):
        start = window.index("12345678901")
        return FakeResponse(200, {"entities": [
            {"type": raw, "text": "12345678901", "start": start, "end": start + 11,
             "score": 0.9}]})

    detector, _, _ = make_detector(FakeGlinerTransport(respond))
    (entity,) = detector.detect(text)
    assert entity["type"] == canonical
    assert entity["raw_type"] == raw


def test_blank_text_makes_no_call_and_finds_nothing():
    detector, transport, _ = make_detector()
    assert detector.detect("") == []
    assert detector.detect("   \n\t ") == []
    assert transport.calls == []


# --------------------------------------------------------------------------- #
# Windowing
# --------------------------------------------------------------------------- #
def _long_text(total: int):
    """Filler words with a name every ~700 characters; returns (text, name starts)."""
    parts, starts, length, i = [], [], 0, 0
    while length < total:
        chunk = f"filler{i:05d} word{i:05d} " * 25
        parts.append(chunk)
        length += len(chunk)
        name = "Ali Yilmaz"
        starts.append(length)
        parts.append(name + " ")
        length += len(name) + 1
        i += 1
    return "".join(parts), starts


def test_text_longer_than_20000_chars_is_fully_processed():
    text, starts = _long_text(25_000)
    assert len(text) > 20_000 and starts[-1] > 20_000
    detector, transport, _ = make_detector(window_chars=1000, window_overlap=150)
    found = detector.detect(text)
    assert [e["start"] for e in found] == starts
    for entity in found:
        assert text[entity["start"]:entity["end"]] == "Ali Yilmaz"
        assert entity["type"] == "NAME"
    # Nothing was sent in one piece, and no window exceeded the configured size.
    assert len(transport.calls) > 20
    assert max(len(t) for t in transport.texts) <= 1000
    # Every character was inside some window.
    covered = [False] * len(text)
    for s, e in split_windows(text, 1000, 150):
        for k in range(s, e):
            covered[k] = True
    assert all(covered)


def test_entity_split_across_a_window_boundary_is_found_once():
    window, overlap = 200, 60
    phone = "+90 555 012 3456"
    prefix = "lorem " * 30          # 180 chars
    text = prefix + "call " + phone + " today please " + "ipsum " * 40
    windows = split_windows(text, window, overlap)
    phone_start = text.index(phone)
    phone_end = phone_start + len(phone)
    first_end = windows[0][1]
    assert phone_start < first_end < phone_end, "the phone must straddle the first cut"

    detector, transport, _ = make_detector(window_chars=window, window_overlap=overlap)
    found = detector.detect(text)
    phones = [e for e in found if e["type"] == "PHONE"]
    assert len(phones) == 1
    assert phones[0]["text"] == phone
    assert (phones[0]["start"], phones[0]["end"]) == (phone_start, phone_end)
    # The first window really did see only a fragment of it.
    fragments = [e["text"] for e in find_entities(transport.texts[0])]
    assert fragments and fragments[-1] != phone and phone.startswith(fragments[-1])


def test_entity_inside_an_overlap_is_reported_once_with_the_best_score():
    window, overlap = 200, 80
    text = "lorem " * 25 + "Ayse Demir " + "ipsum " * 40
    calls = {"n": 0}

    def respond(chunk):
        calls["n"] += 1
        found = find_entities(chunk)
        for e in found:
            e["score"] = 0.6 if calls["n"] == 1 else 0.95
        return FakeResponse(200, {"entities": found})

    detector, transport, _ = make_detector(FakeGlinerTransport(respond),
                                           window_chars=window, window_overlap=overlap)
    found = detector.detect(text)
    seen_in = sum(1 for t in transport.texts if "Ayse Demir" in t)
    assert seen_in >= 2, "test setup: the name must be in the overlap"
    names = [e for e in found if e["type"] == "NAME"]
    assert len(names) == 1 and names[0]["score"] == 0.95


def test_overlapping_spans_of_different_types_collapse_to_their_union():
    text = "x " * 10 + "Ali Yilmaz Holding" + " y" * 10
    start = text.index("Ali Yilmaz Holding")

    def respond(chunk):
        return FakeResponse(200, {"entities": [
            {"type": "PERSON", "text": "Ali Yilmaz", "start": start, "end": start + 10,
             "score": 0.7},
            {"type": "ORGANIZATION", "text": "Yilmaz Holding", "start": start + 4,
             "end": start + 18, "score": 0.9},
        ]})

    detector, _, _ = make_detector(FakeGlinerTransport(respond))
    (entity,) = detector.detect(text)
    assert entity["type"] == "ORGANIZATION"
    assert entity["text"] == "Ali Yilmaz Holding"


def test_windows_start_on_word_boundaries():
    text = " ".join(f"w{i:04d}" for i in range(2000))
    for s, e in split_windows(text, 300, 60):
        assert s == 0 or text[s - 1].isspace()
        assert e - s <= 300


def test_input_over_the_hard_cap_is_refused_not_truncated():
    detector, transport, _ = make_detector(max_total_chars=1000)
    with pytest.raises(DetectionInputTooLarge):
        detector.detect("a " * 501)
    assert transport.calls == []
    assert issubclass(DetectionInputTooLarge, DetectionUnavailable)


# --------------------------------------------------------------------------- #
# Fail closed
# --------------------------------------------------------------------------- #
def _raising(exc):
    def respond(_chunk):
        raise exc
    return respond


@pytest.mark.parametrize("responder", [
    pytest.param(lambda _t: FakeResponse(500, {"detail": "boom"}), id="http-500"),
    pytest.param(lambda _t: FakeResponse(302, None), id="redirect-302"),
    pytest.param(lambda _t: FakeResponse(401, None), id="http-401"),
    pytest.param(lambda _t: FakeResponse(200, None, raise_json=True), id="invalid-json"),
    pytest.param(lambda _t: FakeResponse(200, {"spans": []}), id="no-entities-key"),
    pytest.param(lambda _t: FakeResponse(200, ["not", "an", "object"]), id="list-body"),
    pytest.param(_raising(requests.Timeout("slow")), id="timeout"),
    pytest.param(_raising(requests.ConnectionError("refused")), id="connection-error"),
])
def test_transport_failures_raise_detection_unavailable(responder):
    detector, _, _ = make_detector(FakeGlinerTransport(responder))
    with pytest.raises(DetectionUnavailable):
        detector.detect(SENTENCE)


@pytest.mark.parametrize("entity", [
    {"type": "PERSON", "text": "Martha Rivers", "start": 0, "end": 13},   # text mismatch
    {"type": "PERSON", "text": "Martha", "start": 0, "end": 999},         # out of range
    {"type": "PERSON", "start": 5, "end": 2},                              # inverted
    {"type": "PERSON", "start": "0", "end": "6"},                          # not ints
    {"type": "", "text": "Martha", "start": 0, "end": 6},                  # no type
    "not-a-dict",
])
def test_bad_entities_raise_detection_unavailable(entity):
    detector, _, _ = make_detector(
        FakeGlinerTransport(lambda _t: FakeResponse(200, {"entities": [entity]}))
    )
    with pytest.raises(DetectionUnavailable):
        detector.detect(SENTENCE)


def test_missing_token_raises_and_sends_nothing():
    transport = FakeGlinerTransport()
    detector, _, _ = make_detector(transport, token_provider=lambda: None)
    with pytest.raises(DetectionUnavailable):
        detector.detect(SENTENCE)
    assert transport.calls == []


def test_token_provider_error_raises_and_sends_nothing():
    def failing():
        raise M2MTokenError("Cognito unreachable")

    transport = FakeGlinerTransport()
    detector, _, _ = make_detector(transport, token_provider=failing)
    with pytest.raises(DetectionUnavailable):
        detector.detect(SENTENCE)
    assert transport.calls == []


def test_a_failure_in_a_later_window_fails_the_whole_call():
    calls = {"n": 0}

    def respond(chunk):
        calls["n"] += 1
        if calls["n"] == 3:
            return FakeResponse(503, None)
        return FakeResponse(200, {"entities": find_entities(chunk)})

    text, _ = _long_text(5000)
    detector, _, _ = make_detector(FakeGlinerTransport(respond))
    with pytest.raises(DetectionUnavailable):
        detector.detect(text)


def test_error_messages_never_contain_the_text():
    secret_text = "Martha Rivera TC 12345678901 " * 3
    detector, _, _ = make_detector(FakeGlinerTransport(
        lambda _t: FakeResponse(200, {"entities": [
            {"type": "PERSON", "text": "Someone Else", "start": 0, "end": 12}]})
    ))
    with pytest.raises(DetectionUnavailable) as info:
        detector.detect(secret_text)
    assert "Martha" not in str(info.value) and "12345678901" not in str(info.value)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("url", ["", "ftp://10.0.0.1:8000", "file:///etc/passwd",
                                 "http://10.0.0.1:8000/detect", "10.0.0.1:8000"])
def test_bad_urls_are_rejected(url):
    with pytest.raises(ValueError):
        GlinerDetector(url, token_provider=throwaway_credential)


def test_window_settings_are_validated():
    with pytest.raises(ValueError):
        GlinerDetector("http://h:8000", window_chars=50, token_provider=throwaway_credential)
    with pytest.raises(ValueError):
        GlinerDetector("http://h:8000", window_chars=400, window_overlap=200,
                       token_provider=throwaway_credential)


def test_env_configuration(monkeypatch):
    monkeypatch.setenv("PII_DETECT_URL", "http://10.0.2.17:8000/")
    monkeypatch.setenv("GLINER_TIMEOUT", "7")
    monkeypatch.setenv("GLINER_WINDOW_CHARS", "800")
    monkeypatch.setenv("GLINER_WINDOW_OVERLAP", "100")
    monkeypatch.setenv("GLINER_THRESHOLD", "0.4")
    monkeypatch.setenv("GLINER_MAX_TOTAL_CHARS", "9000")
    detector = detector_from_env()
    assert isinstance(detector, GlinerDetector)
    assert detector.detect_url == "http://10.0.2.17:8000/detect"
    assert (detector.timeout, detector.window_chars, detector.window_overlap,
            detector.threshold, detector.max_total_chars) == (7.0, 800, 100, 0.4, 9000)


def test_defaults(monkeypatch):
    for var in ("GLINER_TIMEOUT", "GLINER_WINDOW_CHARS", "GLINER_WINDOW_OVERLAP",
                "GLINER_THRESHOLD", "GLINER_MAX_TOTAL_CHARS"):
        monkeypatch.delenv(var, raising=False)
    detector = GlinerDetector("http://h:8000", token_provider=throwaway_credential)
    assert (detector.timeout, detector.window_chars, detector.window_overlap,
            detector.threshold, detector.max_total_chars) == (20.0, 1000, 150, None, 500_000)


@pytest.mark.parametrize("value", [None, "", "ftp://x:8000"])
def test_without_a_usable_url_the_detector_always_refuses(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("PII_DETECT_URL", raising=False)
    else:
        monkeypatch.setenv("PII_DETECT_URL", value)
    detector = detector_from_env()
    assert isinstance(detector, UnconfiguredDetector)
    assert detector.configured is False
    with pytest.raises(DetectionUnavailable):
        detector.detect(SENTENCE)
