# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Tier 2 OCR on the PII-Detection host: client, service, wire format.

* ``redactor.remote_ocr.RemoteOcrEngine`` (the Backend's only production OCR engine):
  success, the M2M token is sent, a timeout / 5xx / refused token / malformed body
  fails the PAGE as unverifiable, an oversized image is refused before it is sent.
* ``backend/ocr_service.py`` over real localhost HTTP with a fake engine: the response
  shape, the limits, loopback-only binding, consecutive requests in different image
  modes all read on the one predict thread, the two-read startup self-check from new
  threads, and a failure log without page content.
* Shared fixture: the same fake PaddleOCR output, read once through the in-process
  engine and once through service -> wire -> client, gives IDENTICAL page words, i.e.
  the text path reads the same words either way.
* ``default_ocr_engine`` never falls back to a local engine unless OCR_MODE=local.
"""
from __future__ import annotations

import io
import json
import sys
import threading
import types

import pytest
import requests

# One package name throughout (``redactor``, as on the hosts), so the exception classes
# the client raises are the ones the redactor catches.
import ocr_service as svc  # backend/ is on sys.path (tests/conftest.py)
from redactor import ocr_wire as wire
from redactor import redact
from redactor.redact import OcrUnavailable, PageUnverifiable, redact_document
from redactor import remote_ocr
from redactor.remote_ocr import RemoteOcrEngine

# One fake PaddleOCR page, the shared fixture for every shape test below: two lines,
# one of them holding three words, plus a low-confidence fragment.
PADDLE_PAGE = {
    "rec_texts": ["Hasta: Ahmet Kaya", "0532 418 27 63", "x"],
    "rec_scores": [0.991, 0.987, 0.31],
    "rec_polys": [
        [[40, 30], [560, 30], [560, 80], [40, 80]],
        [[40, 120], [470, 120], [470, 170], [40, 170]],
        [[700, 300], [720, 300], [720, 330], [700, 330]],
    ],
}


class _FakePaddle:
    def __init__(self, **_kwargs):
        pass

    def predict(self, _array):
        return [dict(PADDLE_PAGE)]


@pytest.fixture
def fake_paddle(monkeypatch):
    module = types.ModuleType("paddleocr")
    module.PaddleOCR = _FakePaddle
    monkeypatch.setitem(sys.modules, "paddleocr", module)
    monkeypatch.setattr(redact, "_paddle_readers", {}, raising=False)
    return module


def _page(width=800, height=400):
    from PIL import Image

    return Image.new("RGB", (width, height), "white")


class _Resp:
    def __init__(self, status=200, body=None, raw=None):
        self.status_code = status
        self._body = body
        self._raw = raw

    def json(self):
        if self._raw is not None:
            return json.loads(self._raw)
        return self._body


def _ok_body(width=800, height=400):
    return {"engine": "paddleocr", "lang": "tr", "width": width, "height": height,
            "words": [{"text": "Ahmet", "confidence": 0.99, "bbox": [10, 10, 90, 40]},
                      {"text": "Kaya", "confidence": 0.98, "bbox": [100, 10, 160, 40]}]}


def _engine(post, **kw):
    kw.setdefault("token_provider", lambda: "tok-" + "abc")
    return RemoteOcrEngine("http://10.0.2.17:8000", post_fn=post, **kw)


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #
def test_success_returns_fragments_and_sends_the_token_and_png():
    seen = {}

    def post(url, data, headers, timeout, allow_redirects):
        seen.update(url=url, data=data, headers=headers, timeout=timeout,
                    redirects=allow_redirects)
        return _Resp(200, _ok_body())

    fragments = _engine(post)(_page())
    assert fragments == [("Ahmet", (10.0, 10.0, 90.0, 40.0), 0.99),
                         ("Kaya", (100.0, 10.0, 160.0, 40.0), 0.98)]
    assert seen["url"] == "http://10.0.2.17:8000/ocr"
    assert seen["headers"]["Authorization"] == "Bearer tok-abc"
    assert seen["headers"]["Content-Type"] == "image/png"
    assert seen["data"].startswith(b"\x89PNG")
    assert seen["redirects"] is False
    assert isinstance(seen["timeout"], tuple)


def test_control_bytes_are_stripped_from_the_token():
    seen = {}

    def post(url, data, headers, timeout, allow_redirects):
        seen.update(headers)
        return _Resp(200, _ok_body())

    _engine(post, token_provider=lambda: "a\r\nX-Evil: 1")(_page())
    assert seen["Authorization"] == "Bearer aX-Evil: 1"


def test_a_timeout_is_ocr_unavailable():
    def post(*_a, **_k):
        raise requests.Timeout("slow")

    with pytest.raises(OcrUnavailable, match="timed out"):
        _engine(post, timeout=3)(_page())


def test_a_connection_error_is_ocr_unavailable():
    def post(*_a, **_k):
        raise requests.ConnectionError("refused")

    with pytest.raises(OcrUnavailable, match="unreachable"):
        _engine(post)(_page())


@pytest.mark.parametrize("status", [500, 502, 503, 504, 413, 400])
def test_an_error_status_is_ocr_unavailable(status):
    with pytest.raises(OcrUnavailable, match=f"HTTP {status}"):
        _engine(lambda *a, **k: _Resp(status, {"error": "x"}))(_page())


@pytest.mark.parametrize("status", [302, 401])
def test_a_refused_token_is_ocr_unavailable(status):
    with pytest.raises(OcrUnavailable, match="refused the M2M token"):
        _engine(lambda *a, **k: _Resp(status))(_page())


def test_no_token_means_no_request():
    calls = []

    def post(*a, **k):
        calls.append(1)
        return _Resp(200, _ok_body())

    with pytest.raises(OcrUnavailable, match="no M2M token"):
        _engine(post, token_provider=lambda: None)(_page())

    def boom():
        raise RuntimeError("idp down")

    with pytest.raises(OcrUnavailable, match="RuntimeError"):
        _engine(post, token_provider=boom)(_page())
    assert calls == []


def test_an_image_over_the_pixel_limit_is_refused_before_it_is_sent():
    calls = []
    engine = _engine(lambda *a, **k: calls.append(1), max_pixels=800 * 400 - 1)
    with pytest.raises(OcrUnavailable, match="not sent"):
        engine(_page())
    assert calls == []


def test_an_image_over_the_byte_limit_is_refused_before_it_is_sent():
    calls = []
    engine = _engine(lambda *a, **k: calls.append(1), max_image_bytes=100)
    with pytest.raises(OcrUnavailable, match="not sent"):
        engine(_page())
    assert calls == []


@pytest.mark.parametrize("body", [
    {"nope": []},
    {"words": [{"text": "a", "bbox": [0, 0, 1]}]},
    {"words": [{"text": "a", "bbox": [0, 0, 9000, 10]}]},          # outside the image
    {"words": [{"text": "a", "bbox": [0, 0, "x", 10]}]},
    {"words": [{"text": 5, "bbox": [0, 0, 1, 1]}]},
    {"words": [{"text": "a", "bbox": [0, 0, 1, 1], "confidence": float("nan")}]},
    "not an object",
])
def test_a_malformed_body_is_ocr_unavailable(body):
    with pytest.raises(OcrUnavailable, match="malformed"):
        _engine(lambda *a, **k: _Resp(200, body))(_page())


def test_a_non_json_body_is_ocr_unavailable():
    with pytest.raises(OcrUnavailable, match="not JSON"):
        _engine(lambda *a, **k: _Resp(200, raw="<html>"))(_page())


def test_concurrency_is_bounded():
    gate, inside, peak = threading.Event(), [0], [0]
    lock = threading.Lock()

    def post(*_a, **_k):
        with lock:
            inside[0] += 1
            peak[0] = max(peak[0], inside[0])
        gate.wait(5)
        with lock:
            inside[0] -= 1
        return _Resp(200, _ok_body())

    engine = _engine(post, max_concurrency=2)
    threads = [threading.Thread(target=engine, args=(_page(),)) for _ in range(5)]
    for t in threads:
        t.start()
    import time

    time.sleep(0.3)
    assert peak[0] <= 2
    gate.set()
    for t in threads:
        t.join(10)
    assert peak[0] == 2


def test_no_free_slot_within_the_timeout_is_ocr_unavailable():
    release = threading.Event()

    def post(*_a, **_k):
        release.wait(5)
        return _Resp(200, _ok_body())

    engine = _engine(post, max_concurrency=1, timeout=0.2)
    holder = threading.Thread(target=engine, args=(_page(),))
    holder.start()
    import time

    time.sleep(0.05)
    with pytest.raises(OcrUnavailable, match="slot"):
        engine(_page())
    release.set()
    holder.join(5)


@pytest.mark.parametrize("url", ["ftp://x", "http://h:8000/ocr", "http://h?x=1", ""])
def test_the_base_url_is_validated(url):
    with pytest.raises(ValueError):
        RemoteOcrEngine(url, token_provider=lambda: "t")


# --------------------------------------------------------------------------- #
# Fail closed in the redactor
# --------------------------------------------------------------------------- #
def _scanned_png():
    buf = io.BytesIO()
    _page().save(buf, format="PNG")
    return buf.getvalue()


def _detector(_text):
    return []


def test_an_ocr_failure_fails_the_page_even_when_vision_checked_it():
    """Remote OCR down -> PageUnverifiable, never a vision-only publish."""
    def ocr(_image):
        raise OcrUnavailable("the OCR service timed out after 60s")

    with pytest.raises(PageUnverifiable, match="OCR service could not read it"):
        redact_document(_scanned_png(), "image/png", _detector, ocr=ocr,
                        visual_detector=lambda image, pictures=None: [])


def test_a_remote_5xx_fails_the_page():
    engine = _engine(lambda *a, **k: _Resp(503))
    with pytest.raises(PageUnverifiable, match="HTTP 503"):
        redact_document(_scanned_png(), "image/png", _detector, ocr=engine)


def test_a_page_with_a_text_layer_never_calls_ocr():
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    doc.new_page().insert_text((72, 100), "Hasta: Ahmet Kaya")
    data = doc.tobytes()
    doc.close()

    def ocr(_image):
        raise AssertionError("OCR called on a text-layer page")

    result = redact_document(data, "application/pdf", _detector, ocr=ocr)
    assert result.pages_ocred == 0


# --------------------------------------------------------------------------- #
# Engine selection: remote by default, no silent local fallback
# --------------------------------------------------------------------------- #
@pytest.fixture
def ocr_env(monkeypatch):
    for name in ("OCR_ENABLED", "OCR_MODE", "OCR_SERVICE_URL"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_without_a_service_url_every_scanned_page_fails(ocr_env, fake_paddle):
    """PaddleOCR is importable here, and still not used: no silent local fallback."""
    engine = redact.default_ocr_engine(token_provider=lambda: "t")
    assert isinstance(engine, redact.UnavailableOcrEngine)
    with pytest.raises(PageUnverifiable, match="OCR_SERVICE_URL is not set"):
        redact_document(_scanned_png(), "image/png", _detector, ocr=engine,
                        visual_detector=lambda image, pictures=None: [])


def test_a_service_url_gives_the_remote_engine(ocr_env):
    ocr_env.setenv("OCR_SERVICE_URL", "http://10.0.2.17:8000")
    engine = redact.default_ocr_engine(token_provider=lambda: "t")
    assert type(engine).__name__ == "RemoteOcrEngine"
    assert engine.ocr_url == "http://10.0.2.17:8000/ocr"


def test_no_token_provider_or_a_bad_url_or_mode_fails_closed(ocr_env):
    ocr_env.setenv("OCR_SERVICE_URL", "http://10.0.2.17:8000")
    assert isinstance(redact.default_ocr_engine(), redact.UnavailableOcrEngine)
    ocr_env.setenv("OCR_SERVICE_URL", "http://10.0.2.17:8000/path")
    assert isinstance(redact.default_ocr_engine(lambda: "t"), redact.UnavailableOcrEngine)
    ocr_env.setenv("OCR_MODE", "paddle-please")
    assert isinstance(redact.default_ocr_engine(lambda: "t"), redact.UnavailableOcrEngine)


def test_the_local_engine_needs_the_explicit_setting(ocr_env, fake_paddle):
    ocr_env.setenv("OCR_MODE", "local")
    engine = redact.default_ocr_engine()
    assert callable(engine) and not isinstance(engine, redact.UnavailableOcrEngine)
    assert not getattr(engine, "remote", False)


def test_the_app_wires_the_inference_scope_token():
    from pathlib import Path

    source = (Path(__file__).resolve().parents[2] / "backend" / "orchestrator"
              / "app.py").read_text()
    block = source.split("def _get_ocr_engine", 1)[1][:900]
    assert "token_provider=lambda: get_token(SCOPE_INFERENCE)" in block


# --------------------------------------------------------------------------- #
# The service, over real localhost HTTP
# --------------------------------------------------------------------------- #
@pytest.fixture
def service(monkeypatch, fake_paddle):
    monkeypatch.setenv("OCR_LISTEN_PORT", "0")
    monkeypatch.setenv("OCR_MAX_IMAGE_BYTES", "200000")
    monkeypatch.setenv("OCR_MAX_PIXELS", "1000000")
    cfg = svc.Config()
    httpd = svc.build_server(cfg)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _png(image=None) -> bytes:
    buf = io.BytesIO()
    (image or _page()).save(buf, format="PNG")
    return buf.getvalue()


def test_the_service_returns_the_documented_shape(service):
    resp = requests.post(f"{service}/ocr", data=_png(), timeout=10,
                         headers={"Content-Type": "image/png"})
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"engine", "lang", "width", "height", "elapsed_ms", "words"}
    assert (body["engine"], body["lang"], body["width"], body["height"]) == \
        ("paddleocr", "tr", 800, 400)
    texts = [w["text"] for w in body["words"]]
    assert texts == ["Hasta:", "Ahmet", "Kaya", "0532", "418", "27", "63", "x"]
    for word in body["words"]:
        assert set(word) == {"text", "confidence", "bbox"} and len(word["bbox"]) == 4


def test_the_service_health(service):
    body = requests.get(f"{service}/health", timeout=10).json()
    assert body["status"] == "ok" and body["engine"] == "paddleocr"


def test_a_jpeg_is_accepted(service):
    buf = io.BytesIO()
    _page().save(buf, format="JPEG")
    resp = requests.post(f"{service}/ocr", data=buf.getvalue(), timeout=10)
    assert resp.status_code == 200


@pytest.mark.parametrize("data, status", [
    (b"GIF89a....", 415),
    (b"\x89PNG\r\n\x1a\n-truncated", 400),
])
def test_the_service_refuses_bad_input(service, data, status):
    assert requests.post(f"{service}/ocr", data=data, timeout=10).status_code == status


def test_the_service_refuses_an_oversized_body_without_reading_it(service):
    resp = requests.post(f"{service}/ocr", data=b"\x89PNG" + b"0" * 300_000, timeout=10)
    assert resp.status_code == 413


def test_the_service_refuses_too_many_pixels(service):
    big = _png(_page(1200, 1000))  # 1.2 MP over a 1 MP limit, compresses small
    resp = requests.post(f"{service}/ocr", data=big, timeout=10)
    assert resp.status_code == 413


def test_an_engine_failure_is_a_500_without_detail(monkeypatch, fake_paddle):
    monkeypatch.setenv("OCR_LISTEN_PORT", "0")

    def failing(_image):
        raise RuntimeError("secret page text")

    httpd = svc.build_server(svc.Config(), svc.OcrRunner(svc.Config(), engine=failing))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        resp = requests.post(f"http://127.0.0.1:{httpd.server_address[1]}/ocr",
                             data=_png(), timeout=10)
        assert resp.status_code == 500 and "secret" not in resp.text
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_the_service_binds_loopback_only(monkeypatch):
    monkeypatch.setenv("OCR_LISTEN_HOST", "10.0.2.17")
    with pytest.raises(ValueError, match="loopback"):
        svc.build_server(svc.Config())


# --------------------------------------------------------------------------- #
# Shared fixture: remote path == the in-process path, word for word
# --------------------------------------------------------------------------- #
def test_remote_words_equal_the_in_process_words(service, fake_paddle):
    """The text path reads the same redact.Word list from either engine."""
    image = _page()
    local = redact.paddleocr_engine(["tr"])(image)
    local_words, local_text = redact._words_from_ocr(local)

    engine = RemoteOcrEngine(service, token_provider=lambda: "t")
    remote_words, remote_text = redact._words_from_ocr(engine(image))

    assert remote_text == local_text
    assert [(w.text, w.start, w.end) for w in remote_words] == \
        [(w.text, w.start, w.end) for w in local_words]
    for a, b in zip(remote_words, local_words):
        assert a.bbox == pytest.approx(b.bbox, abs=0.01)
        assert a.confidence == pytest.approx(b.confidence, abs=1e-6)


def test_wire_round_trip_keeps_word_boxes():
    fragments = [("Ahmet Kaya", (0.0, 0.0, 100.0, 20.0), 0.9)]
    words = wire.fragments_to_words(fragments)
    assert [w["text"] for w in words] == ["Ahmet", "Kaya"]
    back = wire.words_to_fragments({"words": words}, width=200, height=50)
    assert [f[0] for f in back] == ["Ahmet", "Kaya"]
    assert back[0][1][0] == 0.0 and back[1][1][2] == 100.0


def test_client_and_service_share_the_limits():
    assert remote_ocr.DEFAULT_MAX_IMAGE_BYTES == svc.DEFAULT_MAX_IMAGE_BYTES
    assert remote_ocr.DEFAULT_MAX_PIXELS == svc.DEFAULT_MAX_PIXELS


# --------------------------------------------------------------------------- #
# The service: oneDNN setting, startup self-check, stdout filter
# --------------------------------------------------------------------------- #
class _RecordingPaddle:
    kwargs: dict = {}

    def __init__(self, **kwargs):
        type(self).kwargs = kwargs

    def predict(self, _array):
        return [dict(PADDLE_PAGE)]


class _RaisingPaddle:
    def __init__(self, **_kwargs):
        pass

    def predict(self, _array):
        raise NotImplementedError("operator not supported\nsecond line")


@pytest.fixture
def paddle_class(monkeypatch):
    """Install a fake ``paddleocr`` whose pipeline class the test chooses."""
    module = types.ModuleType("paddleocr")
    monkeypatch.setitem(sys.modules, "paddleocr", module)
    monkeypatch.setattr(redact, "_paddle_readers", {}, raising=False)
    for name in ("OCR_ENABLE_MKLDNN", "OCR_CPU_THREADS", "OCR_PRELOAD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OCR_LISTEN_PORT", "0")

    def use(cls):
        module.PaddleOCR = cls
        return cls
    return use


def test_the_service_runs_paddle_with_onednn_on_by_default(paddle_class):
    paddle_class(_RecordingPaddle)
    cfg = svc.Config()
    assert cfg.enable_mkldnn is True
    assert svc.start_pipeline(cfg, svc.OcrRunner(cfg)) is True
    assert _RecordingPaddle.kwargs["enable_mkldnn"] is True


def test_the_service_passes_ocr_enable_mkldnn_0_and_the_threads(paddle_class, monkeypatch):
    paddle_class(_RecordingPaddle)
    monkeypatch.setenv("OCR_ENABLE_MKLDNN", "0")
    monkeypatch.setenv("OCR_CPU_THREADS", "4")
    cfg = svc.Config()
    assert svc.start_pipeline(cfg, svc.OcrRunner(cfg)) is True
    assert _RecordingPaddle.kwargs["enable_mkldnn"] is False
    assert _RecordingPaddle.kwargs["cpu_threads"] == 4


def test_the_self_check_reads_a_synthetic_image_through_the_pipeline(paddle_class):
    seen = []

    class _Seeing(_RecordingPaddle):
        def predict(self, array):
            seen.append(array.shape)
            return super().predict(array)

    paddle_class(_Seeing)
    cfg = svc.Config()
    assert svc.start_pipeline(cfg, svc.OcrRunner(cfg)) is True
    assert seen == [(96, 320, 3)] * svc.SELF_CHECK_READS


def test_the_self_check_failure_is_one_log_line(paddle_class, caplog):
    paddle_class(_RaisingPaddle)
    cfg = svc.Config()
    with caplog.at_level("INFO", logger="pii_firewall.ocr_service"):
        assert svc.start_pipeline(cfg, svc.OcrRunner(cfg)) is False
    errors = [r for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1 and errors[0].exc_info is None
    message = errors[0].getMessage()
    assert "\n" not in message and "second line" not in message
    assert "oneDNN on" in message and "NotImplementedError" in message


def test_the_service_refuses_to_start_when_the_self_check_raises(paddle_class,
                                                                 monkeypatch):
    paddle_class(_RaisingPaddle)
    served = []
    monkeypatch.setattr(svc, "install_stdout_filter", lambda *a, **k: True)
    monkeypatch.setattr(svc.ThreadingHTTPServer, "serve_forever",
                        lambda self, *a, **k: served.append(True))
    assert svc.main() != 0
    assert served == []


def test_the_service_does_not_turn_onednn_off_on_its_own(paddle_class, monkeypatch):
    built = []

    class _Counting(_RaisingPaddle):
        def __init__(self, **kwargs):
            built.append(kwargs["enable_mkldnn"])

    paddle_class(_Counting)
    cfg = svc.Config()
    assert svc.start_pipeline(cfg, svc.OcrRunner(cfg)) is False
    assert built and all(built)


def test_the_service_starts_when_the_self_check_passes(paddle_class, monkeypatch):
    paddle_class(_RecordingPaddle)
    served = []
    monkeypatch.setattr(svc, "install_stdout_filter", lambda *a, **k: True)
    monkeypatch.setattr(svc.ThreadingHTTPServer, "serve_forever",
                        lambda self, *a, **k: served.append(True))
    assert svc.main() == 0
    assert served == [True]


def test_the_stdout_filter_drops_only_the_onednn_check_lines():
    line_filter = svc.LineFilter()
    out = line_filter.feed(b"keep 1\nI1031 ReduceMeanCheckIfOneDNNSupport x\nke")
    out += line_filter.feed(b"ep 2\nReduceMeanCheckIfOneDNN")
    out += line_filter.feed(b"Support y\nError: a real problem\n")
    out += line_filter.flush()
    assert out == b"keep 1\nkeep 2\nError: a real problem\n"
    assert line_filter.dropped == 2


def test_the_stdout_filter_passes_a_long_unterminated_line_through():
    line_filter = svc.LineFilter(max_line=8)
    assert line_filter.feed(b"0123456789") == b"0123456789"
    assert line_filter.flush() == b""


# --------------------------------------------------------------------------- #
# The service: one predict thread, consecutive requests, sanitized failure log
# --------------------------------------------------------------------------- #
class _ThreadBoundPaddle:
    """A fake pipeline that behaves like Paddle Inference with oneDNN on when it is
    called from short-lived threads: calls on the thread that built it always work;
    calls from other threads fail on every second one."""

    calls: list = []

    def __init__(self, **_kwargs):
        self.owner = threading.get_ident()
        self.foreign_calls = 0
        type(self).calls = []

    def predict(self, array):
        on_owner = threading.get_ident() == self.owner
        type(self).calls.append({"owner": on_owner, "shape": array.shape,
                                 "dtype": str(array.dtype),
                                 "contiguous": bool(array.flags["C_CONTIGUOUS"])})
        if not on_owner:
            self.foreign_calls += 1
            if self.foreign_calls % 2 == 0:
                raise RuntimeError("(PreconditionNotMet) could not execute a primitive")
        return [dict(PADDLE_PAGE)]


class _CallerThreadRunner(svc.OcrRunner):
    """Runs the engine on the calling thread (no predict thread), for comparison."""

    def _submit(self, fn):
        return fn()


def _serve(runner=None):
    cfg = svc.Config()
    httpd = svc.build_server(cfg, runner or svc.OcrRunner(cfg))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _png_in_mode(mode: str) -> bytes:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (800, 400), "white")
    ImageDraw.Draw(image).text((40, 40), "0532 418 27 63", fill="black")
    if mode == "P":
        image = image.convert("P", palette=Image.ADAPTIVE)
    elif mode != "RGB":
        image = image.convert(mode)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def test_consecutive_requests_with_different_input_modes_all_pass(paddle_class):
    paddle_class(_ThreadBoundPaddle)
    httpd, url = _serve()
    try:
        modes = ["RGB", "RGB", "L", "RGBA", "P", "LA", "RGB", "RGB"]
        for mode in modes:
            # requests.post opens a new connection each time, so each request is
            # handled on a new server thread, as behind the auth middleware.
            resp = requests.post(f"{url}/ocr", data=_png_in_mode(mode), timeout=10,
                                 headers={"Content-Type": "image/png"})
            assert resp.status_code == 200, mode
            assert len(resp.json()["words"]) == 8
    finally:
        httpd.shutdown()
        httpd.server_close()
    calls = _ThreadBoundPaddle.calls
    assert len(calls) == len(modes)
    assert all(c["owner"] for c in calls)
    assert {(c["shape"], c["dtype"], c["contiguous"]) for c in calls} == \
        {((400, 800, 3), "uint8", True)}


def test_the_check_page_passes_the_raw_and_client_requests_repeatedly(paddle_class):
    paddle_class(_ThreadBoundPaddle)
    httpd, url = _serve()
    try:
        page = _page(1400, 420)
        engine = RemoteOcrEngine(url, token_provider=lambda: "t")
        for _ in range(5):
            raw = requests.post(f"{url}/ocr", data=_png(page), timeout=10,
                                headers={"Content-Type": "image/png"})
            assert raw.status_code == 200
            assert len(engine(page)) == 8
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_concurrent_requests_are_read_one_at_a_time_on_the_predict_thread(paddle_class):
    paddle_class(_ThreadBoundPaddle)
    httpd, url = _serve()
    statuses = []
    try:
        def post():
            statuses.append(requests.post(f"{url}/ocr", data=_png(), timeout=10).status_code)

        threads = [threading.Thread(target=post) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert statuses == [200] * 6
    assert all(c["owner"] for c in _ThreadBoundPaddle.calls)


def test_the_engine_on_request_threads_fails_the_second_request(paddle_class):
    """The fake reproduces the per-thread behaviour the predict thread avoids."""
    paddle_class(_ThreadBoundPaddle)
    cfg = svc.Config()
    runner = _CallerThreadRunner(cfg)
    runner.load()
    httpd, url = _serve(runner)
    try:
        codes = [requests.post(f"{url}/ocr", data=_png(), timeout=10).status_code
                 for _ in range(4)]
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert codes == [200, 500, 200, 500]


def test_the_self_check_reads_twice_from_new_threads_on_the_predict_thread(paddle_class,
                                                                          monkeypatch):
    paddle_class(_ThreadBoundPaddle)
    cfg = svc.Config()
    runner = svc.OcrRunner(cfg)
    callers = []
    original = runner.read

    def read(image):
        callers.append(threading.current_thread())
        return original(image)

    monkeypatch.setattr(runner, "read", read)
    assert svc.start_pipeline(cfg, runner) is True
    assert len(callers) == svc.SELF_CHECK_READS == 2
    assert callers[0] is not callers[1]
    assert threading.main_thread() not in callers
    assert all(not t.is_alive() for t in callers)          # ended, like request threads
    assert [c["owner"] for c in _ThreadBoundPaddle.calls] == [True, True]
    assert runner.worker_ident is not None


def test_the_self_check_refuses_an_engine_that_fails_on_the_second_thread(paddle_class,
                                                                          caplog):
    """Run on the request threads, the second self-check read fails: no start."""
    paddle_class(_ThreadBoundPaddle)
    cfg = svc.Config()
    with caplog.at_level("INFO", logger="pii_firewall.ocr_service"):
        assert svc.start_pipeline(cfg, _CallerThreadRunner(cfg)) is False
    assert len(_ThreadBoundPaddle.calls) == 2
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1
    assert "paddle PreconditionNotMet" in errors[0]
    assert "oneDNN 'could not execute a primitive'" in errors[0]


def test_the_self_check_refuses_reads_that_disagree(paddle_class):
    pages = iter([dict(PADDLE_PAGE), {"rec_texts": ["other"], "rec_scores": [0.9],
                                      "rec_polys": [PADDLE_PAGE["rec_polys"][0]]}])

    class _Drifting(_RecordingPaddle):
        def predict(self, _array):
            return [next(pages)]

    paddle_class(_Drifting)
    cfg = svc.Config()
    assert svc.start_pipeline(cfg, svc.OcrRunner(cfg)) is False


def test_a_failed_page_does_not_stop_the_predict_thread(fake_paddle):
    outcomes = iter([RuntimeError("first page"), None])

    def engine(_image):
        problem = next(outcomes)
        if problem:
            raise problem
        return [("Ahmet", (0.0, 0.0, 10.0, 10.0), 0.9)]

    cfg = svc.Config()
    runner = svc.OcrRunner(cfg, engine=engine)
    with pytest.raises(RuntimeError):
        runner.read(_page())
    assert runner.read(_page()) == [("Ahmet", (0.0, 0.0, 10.0, 10.0), 0.9)]


PAGE_TEXT = "Ahmet Kaya 0532 418 27 63"


def test_the_failure_log_names_the_frame_and_paddle_class_but_no_page_content(
        monkeypatch, fake_paddle, caplog):
    monkeypatch.setenv("OCR_LISTEN_PORT", "0")

    def failing(_image):
        raise RuntimeError(f"(PreconditionNotMet) could not execute a primitive; "
                           f"input text '{PAGE_TEXT}'\n[Hint: {PAGE_TEXT}]")

    httpd, url = _serve(svc.OcrRunner(svc.Config(), engine=failing))
    try:
        with caplog.at_level("DEBUG"):
            resp = requests.post(f"{url}/ocr", data=_png(), timeout=10)
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert resp.status_code == 500 and PAGE_TEXT not in resp.text
    logged = "\n".join(r.getMessage() for r in caplog.records)
    for part in ("Ahmet", "Kaya", "0532", "input text", "Hint"):
        assert part not in logged
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1
    assert errors[0].startswith("OCR failed on a 800x400 page (RuntimeError at ")
    assert "test_remote_ocr.py:" in errors[0]
    assert "paddle PreconditionNotMet" in errors[0]
    assert "oneDNN 'could not execute a primitive'" in errors[0]
    assert all(r.exc_info is None for r in caplog.records)


@pytest.mark.parametrize("message", [
    PAGE_TEXT,
    f"({PAGE_TEXT}) {PAGE_TEXT}Error: x",
    "(AhmetKaya) NotAPaddleClassError",
    "Fatal External Unavailable",
])
def test_describe_failure_takes_nothing_from_the_message_outside_its_lists(message):
    try:
        raise ValueError(message)
    except ValueError as exc:
        text = svc.describe_failure(exc)
    assert text.startswith("ValueError at test_remote_ocr.py:")
    assert "paddle" not in text and "oneDNN" not in text
    for part in ("Ahmet", "Kaya", "0532"):
        assert part not in text


def test_describe_failure_reads_paddle_error_class_spellings():
    for message, name in (("InvalidArgumentError: shape", "InvalidArgument"),
                          ("(NotFound) var x", "NotFound"),
                          ("C++ Traceback ... (Unimplemented) op", "Unimplemented")):
        assert f"paddle {name}" in svc.describe_failure(RuntimeError(message))
    assert svc.describe_failure(RuntimeError("x")) == "RuntimeError at no frame"
