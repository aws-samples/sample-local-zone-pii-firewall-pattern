# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Tests for the OCR engine selection in ``backend/redactor/redact.py``.

WHY THIS FILE EXISTS
--------------------
PaddleOCR became the default engine on a recall measurement (12/12 vs EasyOCR's 11/12
on the benchmark page; EasyOCR reproducibly reads the digit ``1`` as ``l`` inside phone
numbers). That makes the selection logic security-relevant in a specific way: if the
preferred engine silently fails to load and NOTHING falls back, a scanned page yields
no text, the detector sees nothing, and the page is returned un-redacted while the job
still reports success. So the fallback is asserted here, in both directions, along with
the fragment/geometry contract both engines must satisfy.

Neither real engine is imported. Both are heavy native dependencies and neither is
installed in the unit environment; the tests drive the module's own seams instead.
"""
from __future__ import annotations

import sys
import types

import pytest

from backend.redactor import redact


class _FakeImage:
    """Minimal stand-in for the PIL page image the engines receive."""

    def __init__(self, width=800, height=400):
        self.width = width
        self.height = height

    def convert(self, _mode):
        return self

    def resize(self, size):
        return _FakeImage(size[0], size[1])

    # numpy asks for this when converting; a 2x2 RGB block is enough since the fake
    # PaddleOCR never looks at pixels.
    def __array__(self, dtype=None, copy=None):
        import numpy as np
        arr = np.zeros((self.height, self.width, 3), dtype="uint8")
        return arr if dtype is None else arr.astype(dtype)


class _FakePaddle:
    """Stands in for a PaddleOCR pipeline, recording how it was constructed."""

    last_kwargs: dict = {}

    def __init__(self, **kwargs):
        type(self).last_kwargs = kwargs
        self.calls = 0

    def predict(self, _array):
        self.calls += 1
        return [{
            "rec_texts": ["Ahmet Yilmaz", "12345678901", "low confidence"],
            "rec_scores": [0.99, 0.98, 0.10],
            "rec_polys": [
                [[10, 20], [110, 20], [110, 40], [10, 40]],
                [[10, 60], [120, 60], [120, 80], [10, 80]],
                [[10, 90], [90, 90], [90, 110], [10, 110]],
            ],
        }]


@pytest.fixture
def fake_paddle_module(monkeypatch):
    """Install a fake ``paddleocr`` module and clear the pipeline cache."""
    module = types.ModuleType("paddleocr")
    module.PaddleOCR = _FakePaddle
    monkeypatch.setitem(sys.modules, "paddleocr", module)
    monkeypatch.setattr(redact, "_paddle_readers", {}, raising=False)
    return module


@pytest.fixture(autouse=True)
def clean_ocr_env(monkeypatch):
    for var in ("OCR_ENABLED", "OCR_ENGINE", "OCR_LANGUAGES", "OCR_MAX_EDGE_PX",
                "OCR_MIN_CONFIDENCE", "OCR_WIDTH_THS", "OCR_CPU_THREADS",
                "OCR_ENABLE_MKLDNN", "OCR_SERVICE_URL"):
        monkeypatch.delenv(var, raising=False)
    # These tests cover the in-process engines, which run only behind the explicit
    # dev/test setting. Production OCR is remote: test_remote_ocr.py.
    monkeypatch.setenv("OCR_MODE", "local")


# --------------------------------------------------------------------------- #
# Defaults
# --------------------------------------------------------------------------- #
def test_paddleocr_is_the_default_engine():
    assert redact._DEFAULT_OCR_ENGINE == "paddleocr"


def test_turkish_is_the_first_language():
    """PaddleOCR takes only the FIRST code, so ordering is load-bearing here."""
    assert redact._DEFAULT_OCR_LANGUAGES[0] == "tr"


# --------------------------------------------------------------------------- #
# The PaddleOCR engine's fragment contract
# --------------------------------------------------------------------------- #
def test_paddle_engine_returns_text_and_pixel_boxes(fake_paddle_module):
    engine = redact.paddleocr_engine(["tr"])
    fragments = engine(_FakeImage())
    assert [f[0] for f in fragments] == [
        "Ahmet Yilmaz", "12345678901", "low confidence"
    ]
    # axis-aligned hull of the first quad, unscaled (no downscale at 800x400/1600)
    assert fragments[0][1] == (10.0, 20.0, 110.0, 40.0)


def test_paddle_engine_reports_per_fragment_confidence(fake_paddle_module):
    """The score is the gate for VLM verification, so it must survive the engine."""
    fragments = redact.paddleocr_engine(["tr"])(_FakeImage())
    assert [f[2] for f in fragments] == [0.99, 0.98, 0.10]


def test_paddle_engine_honours_min_confidence(fake_paddle_module):
    engine = redact.paddleocr_engine(["tr"], min_confidence=0.5)
    texts = [f[0] for f in engine(_FakeImage())]
    assert "low confidence" not in texts
    assert len(texts) == 2


def test_paddle_engine_scales_boxes_back_to_full_resolution(fake_paddle_module):
    """A downscaled OCR copy must not shrink the redaction boxes with it."""
    engine = redact.paddleocr_engine(["tr"], max_edge_px=400)
    fragments = engine(_FakeImage(800, 400))
    # 800 -> 400 is a 2x downscale, so every coordinate doubles on the way back.
    assert fragments[0][1] == (20.0, 40.0, 220.0, 80.0)


def test_paddle_pipeline_enables_onednn_by_default(fake_paddle_module):
    """oneDNN is supported with the pinned paddlepaddle 3.2.2 and is about 5x faster."""
    redact.paddleocr_reader(["tr"])
    assert _FakePaddle.last_kwargs["enable_mkldnn"] is True


@pytest.mark.parametrize("value", ["0", "false", "off"])
def test_ocr_enable_mkldnn_0_turns_onednn_off(fake_paddle_module, monkeypatch, value):
    monkeypatch.setenv("OCR_ENABLE_MKLDNN", value)
    redact.paddleocr_reader(["tr"])
    assert _FakePaddle.last_kwargs["enable_mkldnn"] is False


def test_an_explicit_onednn_setting_wins_over_the_env(fake_paddle_module, monkeypatch):
    monkeypatch.setenv("OCR_ENABLE_MKLDNN", "1")
    redact.paddleocr_reader(["tr"], enable_mkldnn=False)
    assert _FakePaddle.last_kwargs["enable_mkldnn"] is False


def test_the_onednn_setting_is_part_of_the_pipeline_cache_key(fake_paddle_module):
    on = redact.paddleocr_reader(["tr"], enable_mkldnn=True)
    off = redact.paddleocr_reader(["tr"], enable_mkldnn=False)
    assert on is not off


def test_cpu_threads_reach_paddle_and_0_leaves_its_default(fake_paddle_module):
    redact.paddleocr_reader(["tr"], cpu_threads=4)
    assert _FakePaddle.last_kwargs["cpu_threads"] == 4
    redact.paddleocr_reader(["tr"], cpu_threads=0)
    assert "cpu_threads" not in _FakePaddle.last_kwargs


def test_paddle_pipeline_disables_the_extra_stages(fake_paddle_module):
    redact.paddleocr_reader(["tr"])
    kwargs = _FakePaddle.last_kwargs
    assert kwargs["use_doc_orientation_classify"] is False
    assert kwargs["use_doc_unwarping"] is False
    assert kwargs["use_textline_orientation"] is False
    assert kwargs["lang"] == "tr"


def test_paddle_pipeline_is_cached_across_pages(fake_paddle_module):
    """Weights load once per process; a per-page reload would dominate latency."""
    first = redact.paddleocr_reader(["tr"])
    assert redact.paddleocr_reader(["tr"]) is first


def test_paddle_takes_only_the_first_language(fake_paddle_module):
    redact.paddleocr_reader(["tr", "en"])
    assert _FakePaddle.last_kwargs["lang"] == "tr"


# --------------------------------------------------------------------------- #
# Engine selection and fallback
# --------------------------------------------------------------------------- #
def test_default_selection_picks_paddleocr(fake_paddle_module, monkeypatch):
    sentinel = object()
    monkeypatch.setattr(redact, "paddleocr_engine", lambda *a, **k: sentinel)
    assert redact.default_ocr_engine() is sentinel


def test_falls_back_to_easyocr_when_paddle_is_missing(monkeypatch):
    """Lower recall is acceptable; producing no text at all is not."""
    monkeypatch.setitem(sys.modules, "paddleocr", None)  # import raises
    easy = object()
    monkeypatch.setattr(redact, "easyocr_engine", lambda *a, **k: easy)
    monkeypatch.setitem(sys.modules, "easyocr", types.ModuleType("easyocr"))
    assert redact.default_ocr_engine() is easy


def test_falls_back_to_easyocr_when_paddle_init_explodes(fake_paddle_module, monkeypatch):
    """Installed but unable to start is the likelier case: native wheels, no libGL."""
    def boom(*_a, **_k):
        raise RuntimeError("libGL.so.1: cannot open shared object file")
    monkeypatch.setattr(redact, "paddleocr_reader", boom)
    easy = object()
    monkeypatch.setattr(redact, "easyocr_engine", lambda *a, **k: easy)
    monkeypatch.setitem(sys.modules, "easyocr", types.ModuleType("easyocr"))
    assert redact.default_ocr_engine() is easy


def test_explicit_easyocr_is_honoured(monkeypatch, fake_paddle_module):
    monkeypatch.setenv("OCR_ENGINE", "easyocr")
    easy = object()
    monkeypatch.setattr(redact, "easyocr_engine", lambda *a, **k: easy)
    monkeypatch.setitem(sys.modules, "easyocr", types.ModuleType("easyocr"))
    assert redact.default_ocr_engine() is easy


def test_unknown_engine_falls_back_to_the_default(monkeypatch, fake_paddle_module):
    monkeypatch.setenv("OCR_ENGINE", "tesseract")
    sentinel = object()
    monkeypatch.setattr(redact, "paddleocr_engine", lambda *a, **k: sentinel)
    assert redact.default_ocr_engine() is sentinel


def test_ocr_disabled_returns_none(monkeypatch):
    monkeypatch.setenv("OCR_ENABLED", "0")
    assert redact.default_ocr_engine() is None


def test_returns_none_when_neither_engine_is_available(monkeypatch):
    """A digital PDF still redacts; only scanned pages lose their text path."""
    monkeypatch.setitem(sys.modules, "paddleocr", None)
    monkeypatch.setitem(sys.modules, "easyocr", None)
    assert redact.default_ocr_engine() is None
