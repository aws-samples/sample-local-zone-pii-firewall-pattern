# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Pages of one document in parallel (VISION_PAGE_CONCURRENCY) and the process-wide
cap on vision calls in flight (VISION_MAX_INFLIGHT).

* pages are joined, checked and assembled in page order at every setting;
* a failure on one page fails the document while other pages run, detection not yet
  started is cancelled, and nothing outlives the call;
* at most the configured number of pages runs at once, and 1 is one page after the
  other exactly as before;
* an unknown error type still ends closed;
* the cap holds across two documents processed at the same time, releases its slot
  however a call ends and never changes a call's result or error.
"""
from __future__ import annotations

import io
import threading
import time

import fitz
import orchestrator.app as app_module
import pytest
import test_app_unexpected_errors as unexpected_errors
from orchestrator import litellm_client as lc
from orchestrator.litellm_client import InflightCap, LiteLLMClient
from PIL import Image
from redactor.redact import PageUnverifiable, redact_document
from redactor.visual_pii import VisionUnavailable
from throwaway import _throwaway_secret

# The upload fixture of test_app_unexpected_errors: _process_upload with every store stubbed.
upload = unexpected_errors.upload

N_PAGES = 6


def _photo_png(seed: int, size=(240, 300)) -> bytes:
    image = Image.new("RGB", size, (200, 170, 140))
    for x in range(0, size[0], 4):
        for y in range(0, size[1], 4):
            image.putpixel((x, y), ((x * 3 + seed) % 255, (y * 2) % 255, 120))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _marker_png(page: int) -> bytes:
    """A flat colour that encodes the page number."""
    buf = io.BytesIO()
    Image.new("RGB", (120, 120), (20 + 30 * page, 40, 200)).save(buf, format="PNG")
    return buf.getvalue()


MARK = fitz.Rect(420, 700, 520, 800)   # where the page marker sits (points)


def _pdf(pages: int = N_PAGES, photos: int = 1) -> bytes:
    """Text-layer pages that each embed photos, so every page needs visual detection,
    and a marker picture whose colour tells a detector which page it was given."""
    doc = fitz.open()
    for p in range(pages):
        page = doc.new_page()
        page.insert_text((72, 60), f"Sayfa {p + 1}", fontsize=14)
        for i in range(photos):
            x0, y0 = 60 + (i % 3) * 170, 100 + (i // 3) * 220
            page.insert_image(fitz.Rect(x0, y0, x0 + 150, y0 + 190),
                              stream=_photo_png(p * 31 + i * 7))
        page.insert_image(MARK, stream=_marker_png(p))
    data = doc.tobytes()
    doc.close()
    return data


def _no_text_pii(_text):
    return []


def _page_of(image) -> int:
    zoom = image.width / 595.0
    red = image.convert("RGB").getpixel((int(MARK.x0 * zoom + 40), int(MARK.y0 * zoom + 40)))[0]
    return round((red - 20) / 30)


class PageDetector:
    """A visual detector that reads its page from the marker and records what overlapped."""

    def __init__(self, delay=lambda _i: 0.0, fail=None):
        self.delay, self.fail = delay, fail or {}
        self.lock = threading.Lock()
        self.in_flight = self.max_in_flight = 0
        self.started, self.ended, self.threads = [], [], set()

    def __call__(self, image, _pictures=None):
        """One page's visual detection: one FACE box whose x encodes the page."""
        index = _page_of(image)
        with self.lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            self.started.append(index)
            self.threads.add(threading.current_thread().name)
        try:
            time.sleep(self.delay(index))
            if index in self.fail:
                raise self.fail[index]
            return [{"type": "FACE", "text": "", "boxes": [(10.0 + index, 10.0, 60.0 + index, 60.0)]}]
        finally:
            with self.lock:
                self.in_flight -= 1
                self.ended.append(index)


def _run(detect, concurrency, data=None):
    return redact_document(data or _pdf(), "application/pdf", _no_text_pii,
                           visual_detector=detect, vision_page_concurrency=concurrency)


def _face_x(result):
    return [min(b[0] for b in boxes["box"] + boxes["blur"]) for boxes in result.page_boxes]


def test_pages_keep_their_order_when_later_pages_finish_first():
    detect = PageDetector(delay=lambda i: 0.03 * (N_PAGES - i))
    result = _run(detect, 4)
    assert detect.ended != sorted(detect.ended), "later pages finished first"
    xs = _face_x(result)
    assert xs == sorted(xs) and len(xs) == N_PAGES
    assert result.pages_vision_scanned == N_PAGES


@pytest.mark.parametrize("concurrency", [2, 3, 4])
def test_pages_in_flight_never_exceed_the_setting(concurrency):
    detect = PageDetector(delay=lambda _i: 0.05)
    _run(detect, concurrency)
    assert detect.max_in_flight == concurrency


def test_concurrency_one_runs_one_page_after_the_other():
    detect = PageDetector(delay=lambda _i: 0.01)
    _run(detect, 1)
    assert detect.max_in_flight == 1
    assert detect.started == list(range(N_PAGES)) == detect.ended


def test_the_redacted_pages_are_the_same_at_every_setting():
    data = _pdf()
    base = _run(PageDetector(), 1, data)
    for concurrency in (2, 4, 8):
        other = _run(PageDetector(delay=lambda i: 0.004 * (i % 3)), concurrency, data)
        assert other.page_boxes == base.page_boxes and other.text == base.text
        assert other.boxes_redacted == base.boxes_redacted


@pytest.mark.parametrize("concurrency", [1, 4])
def test_a_failed_page_fails_the_document_while_other_pages_run(concurrency):
    detect = PageDetector(delay=lambda i: 0.0 if i == 1 else 0.05,
                          fail={1: VisionUnavailable("the picture classification call failed (TimeoutError)")})
    with pytest.raises(PageUnverifiable) as raised:
        _run(detect, concurrency)
    assert raised.value.page_index == 1
    assert "vision model call failed" in str(raised.value)
    assert detect.in_flight == 0, "no detection outlives the document"
    assert sorted(detect.started) == sorted(detect.ended)
    if concurrency == 1:
        assert detect.started == [0, 1], "nothing after the failed page starts"
    else:
        assert len(detect.started) < N_PAGES, "detection not yet started is cancelled"


def test_the_first_failed_page_in_page_order_is_reported():
    detect = PageDetector(delay=lambda i: 0.2 if i == 1 else 0.0,
                          fail={1: VisionUnavailable("call failed"), 3: VisionUnavailable("call failed")})
    with pytest.raises(PageUnverifiable) as raised:
        _run(detect, 4)
    assert raised.value.page_index == 1


@pytest.mark.parametrize("concurrency", [1, 4])
def test_an_unknown_error_type_on_one_page_still_ends_closed(concurrency):
    detect = PageDetector(fail={2: AttributeError("an attribute the code expected is not there")})
    with pytest.raises(AttributeError):
        _run(detect, concurrency)
    assert detect.in_flight == 0


@pytest.mark.parametrize("value", [0, -2])
def test_a_page_setting_below_one_is_one(value):
    detect = PageDetector(delay=lambda _i: 0.01)
    _run(detect, value)
    assert detect.max_in_flight == 1


def test_the_backend_passes_vision_page_concurrency_to_the_redactor(upload, monkeypatch):
    seen = {}

    def capture(*_a, **kwargs):
        seen.update(kwargs)
        raise AttributeError("stop after the call")

    for value, expected in ((None, 1), ("3", 3), ("0", 1), ("many", 1)):
        if value is None:
            monkeypatch.delenv("VISION_PAGE_CONCURRENCY", raising=False)
        else:
            monkeypatch.setenv("VISION_PAGE_CONCURRENCY", value)
        monkeypatch.setattr(upload.redact, "redact_document", capture)
        upload.run()
        assert seen["vision_page_concurrency"] == expected


# --------------------------------------------------------------------------- #
# The process-wide cap
# --------------------------------------------------------------------------- #
class Transport:
    """A vision transport that records how many calls are in flight at once."""

    def __init__(self, delay=0.02, fail_on=None):
        self.delay, self.fail_on = delay, fail_on
        self.lock = threading.Lock()
        self.calls = self.in_flight = self.max_in_flight = 0

    def __call__(self, _payload):
        """Answer after the delay; the configured call fails."""
        with self.lock:
            self.calls += 1
            number = self.calls
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            time.sleep(self.delay)
            if self.fail_on and number == self.fail_on:
                raise ConnectionError("VL host unreachable")
            return '{"labels": [], "description": "pattern"}'
        finally:
            with self.lock:
                self.in_flight -= 1


def test_the_default_cap_is_vllms_cpu_default_max_num_seqs():
    assert lc.DEFAULT_MAX_INFLIGHT == 128
    assert InflightCap(0).limit == 1 and InflightCap(-5).limit == 1


def test_the_cap_holds_across_two_documents_at_once(monkeypatch):
    monkeypatch.setattr(lc, "INFLIGHT", InflightCap(3))
    monkeypatch.setenv("VISION_PICTURE_CONCURRENCY", "4")
    transport = Transport()
    monkeypatch.setattr(app_module.vision_client, "base_url", "http://vl/v1")
    monkeypatch.setattr(app_module.vision_client, "api_key", _throwaway_secret())
    monkeypatch.setattr(app_module.vision_client, "_completion_fn", transport)
    detect = app_module._build_visual_detector()
    data = _pdf(pages=3, photos=4)
    errors, results = [], []

    def job():
        try:
            results.append(redact_document(data, "application/pdf", _no_text_pii,
                                           visual_detector=detect, vision_page_concurrency=3))
        except (PageUnverifiable, OSError, RuntimeError) as exc:
            errors.append(type(exc).__name__)

    threads = [threading.Thread(target=job) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(results) == 2
    assert transport.calls >= 2 * 3 * 2, "every page's pictures were classified"
    assert transport.max_in_flight == 3 == lc.INFLIGHT.peak
    assert lc.INFLIGHT.in_flight == 0


def test_the_cap_releases_its_slot_and_keeps_the_error(monkeypatch):
    monkeypatch.setattr(lc, "INFLIGHT", InflightCap(1))
    client = LiteLLMClient(base_url="http://127.0.0.1:4000/v1", api_key=_throwaway_secret(),
                           completion_fn=Transport(delay=0.0, fail_on=1))
    png = _photo_png(1)
    with pytest.raises(VisionUnavailable, match="ConnectionError"):
        client.classify_picture(png)
    assert lc.INFLIGHT.in_flight == 0
    assert client.classify_picture(png).status == "none", "the slot came back"


def test_a_failed_call_under_the_cap_still_fails_the_page(monkeypatch):
    monkeypatch.setattr(lc, "INFLIGHT", InflightCap(2))
    monkeypatch.setenv("VISION_PICTURE_CONCURRENCY", "4")
    monkeypatch.setattr(app_module.vision_client, "base_url", "http://vl/v1")
    monkeypatch.setattr(app_module.vision_client, "api_key", _throwaway_secret())
    monkeypatch.setattr(app_module.vision_client, "_completion_fn", Transport(fail_on=3))
    with pytest.raises(PageUnverifiable):
        redact_document(_pdf(pages=3, photos=3), "application/pdf", _no_text_pii,
                        visual_detector=app_module._build_visual_detector(),
                        vision_page_concurrency=2)
    assert lc.INFLIGHT.in_flight == 0


def test_every_vision_call_kind_holds_a_slot(monkeypatch):
    cap = InflightCap(4)
    monkeypatch.setattr(lc, "INFLIGHT", cap)
    seen = []

    def transport(payload):
        seen.append(cap.in_flight)
        return '{"leak": false}' if "redaction" in str(payload) else "YES"

    client = LiteLLMClient(base_url="http://127.0.0.1:4000/v1", api_key=_throwaway_secret(),
                           verify_model="gemma-4-e2b-it", completion_fn=transport)
    png = _photo_png(2)
    client.classify_picture(png)
    client.check_redacted_page(png)
    client.verify_region_pii(png, "NAME", "Ada")
    client.verify_pii("Ada called.", [{"type": "NAME", "text": "Ada"}])
    assert seen == [1, 1, 1, 1] and cap.in_flight == 0
