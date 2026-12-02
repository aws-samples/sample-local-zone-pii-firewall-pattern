# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The pictures of one page classified in parallel (VISION_PICTURE_CONCURRENCY).

* the findings keep candidate order whatever order the calls end in;
* at most the configured number of calls is in flight;
* 1 classifies one picture after the other on the calling thread, stops at the first
  failed call, and gives the same findings as any other value;
* every fail-closed rule holds at any value: an unreadable answer blacks out that
  picture, a failed call raises VisionUnavailable (the page is unverifiable), an
  unknown error type reaches the caller, and no log line carries exception text;
* no call outlives the page.
"""
from __future__ import annotations

import io
import threading
import time

import fitz
import orchestrator.app as app_module
import pytest
from PIL import Image
from redactor import redact, visual_pii
from redactor.redact import PageUnverifiable, redact_document
from redactor.visual_pii import PictureAnswer, VisionUnavailable, detect_pictures
from throwaway import _throwaway_secret

FULL = (1654, 2339)   # an A4 page at 200 DPI
ZOOM = 200 / 72
N = 8
PII_TEXT = "Ahmet Yilmaz 12345678901"


def _shade(index: int) -> int:
    return 30 + 20 * index


def _page_and_boxes(n: int = N):
    """A white page with ``n`` pictures, each filled with its own grey level."""
    page = Image.new("RGB", FULL, (255, 255, 255))
    boxes = []
    for i in range(n):
        x0, y0 = 120 + (i % 4) * 360, 200 + (i // 4) * 500
        box = (float(x0), float(y0), float(x0 + 260), float(y0 + 340))
        page.paste((_shade(i),) * 3, tuple(int(v) for v in box))
        boxes.append(box)
    return page, boxes


def _index_of(png: bytes) -> int:
    image = Image.open(io.BytesIO(png)).convert("L")
    return (image.getpixel((image.width // 2, image.height // 2)) - 30 + 10) // 20


class Recorder:
    """A classifier that records calls in flight and the threads they ran on."""

    def __init__(self, answer, delay=lambda _i: 0.0):
        self.answer, self.delay = answer, delay
        self.lock = threading.Lock()
        self.in_flight = self.max_in_flight = 0
        self.started, self.ended, self.threads = [], [], set()

    def __call__(self, png: bytes) -> PictureAnswer:
        """Answer for the picture this crop shows, after its delay."""
        index = _index_of(png)
        with self.lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            self.started.append(index)
            self.threads.add(threading.current_thread().name)
        try:
            time.sleep(self.delay(index))
            return self.answer(index)
        finally:
            with self.lock:
                self.in_flight -= 1
                self.ended.append(index)


def _face_on_even(index: int) -> PictureAnswer:
    if index % 2 == 0:
        return PictureAnswer(visual_pii.STATUS_OK, frozenset({"FACE"}), f"photo {index}")
    return PictureAnswer(visual_pii.STATUS_NONE)


def _detect(classify, concurrency, n=N):
    page, boxes = _page_and_boxes(n)
    return detect_pictures(page, classify, pdf_boxes=boxes, pdf_zoom=ZOOM,
                           concurrency=concurrency)


def test_findings_keep_candidate_order_when_calls_end_out_of_order():
    # The first pictures answer last.
    classify = Recorder(_face_on_even, delay=lambda i: 0.02 * (N - i))
    findings = _detect(classify, 4)
    assert classify.ended != sorted(classify.ended), "the calls ended out of order"
    assert [f["picture"] for f in findings] == [0, 2, 4, 6]
    assert [f["description"] for f in findings] == ["photo 0", "photo 2", "photo 4", "photo 6"]


@pytest.mark.parametrize("concurrency", [2, 3, 4, 8])
def test_calls_in_flight_never_exceed_the_setting(concurrency):
    classify = Recorder(_face_on_even, delay=lambda _i: 0.03)
    _detect(classify, concurrency)
    assert classify.max_in_flight == concurrency
    assert sorted(classify.started) == list(range(N))


def test_more_workers_than_pictures_starts_one_call_per_picture():
    classify = Recorder(_face_on_even, delay=lambda _i: 0.02)
    _detect(classify, 16, n=3)
    assert classify.max_in_flight <= 3 and sorted(classify.started) == [0, 1, 2]


def test_concurrency_one_is_one_call_after_the_other_on_the_calling_thread():
    classify = Recorder(_face_on_even, delay=lambda _i: 0.005)
    _detect(classify, 1)
    assert classify.max_in_flight == 1
    assert classify.started == list(range(N))
    assert classify.threads == {threading.current_thread().name}


@pytest.mark.parametrize("concurrency", [0, -3])
def test_a_setting_below_one_is_one(concurrency):
    classify = Recorder(_face_on_even)
    _detect(classify, concurrency)
    assert classify.threads == {threading.current_thread().name}


def test_findings_are_the_same_at_every_setting():
    expected = _detect(Recorder(_face_on_even), 1)
    for concurrency in (2, 4, 8):
        assert _detect(Recorder(_face_on_even, delay=lambda i: 0.002 * (i % 3)),
                       concurrency) == expected


def test_concurrency_one_stops_at_the_first_failed_call():
    def answer(index):
        if index == 2:
            raise VisionUnavailable("the picture classification call failed (TimeoutError)")
        return _face_on_even(index)

    classify = Recorder(answer)
    with pytest.raises(VisionUnavailable):
        _detect(classify, 1)
    assert classify.started == [0, 1, 2]


@pytest.mark.parametrize("concurrency", [1, 4, 8])
def test_a_failed_call_fails_the_page_at_every_setting(concurrency):
    reason = "the picture classification call failed (ConnectionError)"

    def answer(index):
        if index == 5:
            raise VisionUnavailable(reason)
        return _face_on_even(index)

    with pytest.raises(VisionUnavailable) as raised:
        _detect(Recorder(answer, delay=lambda _i: 0.01), concurrency)
    assert raised.value.public_message == reason


def test_the_first_failure_in_candidate_order_is_raised():
    def answer(index):
        if index in (3, 6):
            raise VisionUnavailable(f"call {index} failed")
        return _face_on_even(index)

    # Picture 6 fails first in time, picture 3 first in candidate order.
    with pytest.raises(VisionUnavailable, match="call 3 failed"):
        _detect(Recorder(answer, delay=lambda i: 0.1 if i == 3 else 0.0), 8)


@pytest.mark.parametrize("concurrency", [1, 4])
def test_an_unknown_error_type_in_one_call_still_ends_closed(concurrency):
    def answer(index):
        if index == 1:
            raise AttributeError(PII_TEXT)
        return _face_on_even(index)

    page, boxes = _page_and_boxes()

    def detector(_image, _pictures=None):
        return detect_pictures(page, Recorder(answer), pdf_boxes=boxes, pdf_zoom=ZOOM,
                               concurrency=concurrency)

    # The redactor's vision seam lets an unlisted type through to its caller,
    # which fails the upload; it is never a clean page.
    with pytest.raises(AttributeError):
        redact._call_visual_detector_checked(detector, page, 0)


def test_no_call_outlives_the_page():
    def answer(index):
        if index == 0:
            raise VisionUnavailable("the picture classification call failed (TimeoutError)")
        return _face_on_even(index)

    classify = Recorder(answer, delay=lambda i: 0.05 if i else 0.0)
    with pytest.raises(VisionUnavailable):
        _detect(classify, 4)
    assert classify.in_flight == 0
    assert sorted(classify.started) == sorted(classify.ended)
    assert len(classify.started) < N, "calls not yet started are cancelled"


def test_an_unreadable_answer_still_blacks_out_that_picture():
    def answer(index):
        if index == 3:
            return PictureAnswer(visual_pii.STATUS_UNREADABLE)
        return PictureAnswer(visual_pii.STATUS_NONE)

    findings = _detect(Recorder(answer, delay=lambda _i: 0.01), 4)
    assert len(findings) == 1
    assert findings[0]["picture"] == 3 and findings[0]["type"] == visual_pii.UNREADABLE_TYPE
    assert findings[0]["treatment"] == "box" and findings[0]["unreadable"] is True


# --------------------------------------------------------------------------- #
# The setting on the Backend and a whole document
# --------------------------------------------------------------------------- #
@pytest.fixture()
def wired(monkeypatch):
    """``_build_visual_detector`` with a scripted vision transport."""
    monkeypatch.setattr(app_module.vision_client, "base_url", "http://vl/v1")
    monkeypatch.setattr(app_module.vision_client, "api_key", _throwaway_secret())

    def build(transport):
        monkeypatch.setattr(app_module.vision_client, "_completion_fn", transport)
        return app_module._build_visual_detector()

    return build


@pytest.mark.parametrize("value, expected", [(None, 1), ("4", 4), ("1", 1), ("0", 1),
                                             ("-2", 1), ("many", 1)])
def test_the_backend_reads_vision_picture_concurrency(wired, monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("VISION_PICTURE_CONCURRENCY", raising=False)
    else:
        monkeypatch.setenv("VISION_PICTURE_CONCURRENCY", value)
    seen = {}

    def fake_detect(_image, _classify, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(visual_pii, "detect_pictures", fake_detect)
    wired(lambda _payload: "[]")(Image.new("RGB", (8, 8)), None)
    assert seen["concurrency"] == expected


def _photo_png(seed: int) -> bytes:
    image = Image.new("RGB", (240, 300), (200, 170, 140))
    for x in range(0, 240, 4):
        for y in range(0, 300, 4):
            image.putpixel((x, y), ((x * 3 + seed) % 255, (y * 2) % 255, 120))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _pdf_with_photos(n: int) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 60), "Randevu saati 14:30", fontsize=14)
    for i in range(n):
        x0, y0 = 60 + (i % 3) * 170, 100 + (i // 3) * 220
        page.insert_image(fitz.Rect(x0, y0, x0 + 150, y0 + 190), stream=_photo_png(i * 40))
    data = doc.tobytes()
    doc.close()
    return data


def test_one_failed_call_among_parallel_pictures_makes_the_page_unverifiable(
        wired, monkeypatch, caplog):
    monkeypatch.setenv("VISION_PICTURE_CONCURRENCY", "4")
    lock = threading.Lock()
    calls = []

    def transport(_payload):
        with lock:
            calls.append(threading.current_thread().name)
            number = len(calls)
        if number == 2:
            raise ConnectionError(PII_TEXT)
        return '{"labels": [], "description": "pattern"}'

    with caplog.at_level("DEBUG"), pytest.raises(PageUnverifiable) as raised:
        redact_document(_pdf_with_photos(5), "application/pdf", lambda _text: [],
                        visual_detector=wired(transport))
    assert len(calls) >= 2
    assert any(name.startswith("pii-vision-picture") for name in calls)
    assert "vision model call failed" in str(raised.value)
    assert PII_TEXT not in str(raised.value)
    assert not any(PII_TEXT in r.getMessage() for r in caplog.records)
    assert not any(r.exc_info for r in caplog.records), "no traceback is logged"
