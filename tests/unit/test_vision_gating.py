# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Needs-based gating of visual detection.

Picture classification costs one vision call per picture on the CPU-only host and
looks only for faces, signatures, stamps and medical images. It runs only on pages
that can hold them:

* a page with no text layer (scans, photos, image uploads);
* a text-layer page that EMBEDS a raster image at or above the photo-size threshold --
  a born-digital PDF with a photo or a scanned signature pasted in has a good text
  layer AND a face the text path cannot see.

A text-layer page without such an image gets no vision call, whatever the confidence of
its text detections (low-confidence text spans go to the separate region verifier).
"""
from __future__ import annotations

import pytest

from PIL import Image

from redactor.redact import (
    Page,
    redact_document,
    vision_needed_upfront,
)
import redactor.redact as redact_mod


def _image(width=400, height=200):
    return Image.new("RGB", (width, height), "white")


def _text_layer_page(*, has_images=False, words=None, text="Ahmet Yilmaz"):
    from redactor.redact import Word
    words = words if words is not None else [
        Word(text="Ahmet", bbox=(10.0, 10.0, 60.0, 30.0), start=0, end=5),
        Word(text="Yilmaz", bbox=(65.0, 10.0, 130.0, 30.0), start=6, end=12),
    ]
    return Page(image=_image(), words=words, text=text, text_source="text_layer",
                has_raster_images=has_images)


def _scanned_page():
    return Page(image=_image(), words=[], text="", text_source="none")


# =========================================================================== #
# 1. The gate decision, in isolation
# =========================================================================== #
def test_a_scanned_page_needs_vision():
    assert vision_needed_upfront(_scanned_page()) is not None


def test_a_clean_text_layer_page_does_not_need_vision_upfront():
    assert vision_needed_upfront(_text_layer_page()) is None


def test_a_text_layer_page_with_embedded_images_still_needs_vision():
    """The case this gate must not skip.

    A born-digital PDF can carry both a text layer and a pasted photo/signature. Only
    the vision model can find the face; skipping it would leave a face unredacted on a
    document the pipeline reported as complete.
    """
    reason = vision_needed_upfront(_text_layer_page(has_images=True))
    assert reason is not None
    assert "image" in reason.lower()


def test_a_page_whose_text_layer_is_only_whitespace_needs_vision():
    page = _text_layer_page(text="   ")
    assert vision_needed_upfront(page) is not None


# =========================================================================== #
# 2. The gate inside redact_document
# =========================================================================== #
@pytest.fixture
def one_page(monkeypatch):
    """Install a single page of our choosing in place of rasterization."""
    holder = {}

    def install(page):
        holder["page"] = page
        monkeypatch.setattr(redact_mod, "rasterize", lambda *a, **k: [holder["page"]])
        return page

    return install


def _counting_vision(calls):
    def vision(_image, _pictures=None):
        calls.append(1)
        return []
    return vision


def test_vision_is_skipped_on_a_confident_text_layer_page(one_page):
    """No vision call on a text-layer page without a photo-sized image."""
    one_page(_text_layer_page())
    calls = []
    result = redact_document(
        b"", "application/pdf",
        lambda _t: [{"type": "NAME", "text": "Ahmet Yilmaz", "start": 0, "end": 12}],
        visual_detector=_counting_vision(calls),
    )
    assert calls == [], "vision ran on a page that did not need it"
    assert result.pages_vision_scanned == 0
    # The text path still redacted normally.
    assert result.boxes_redacted >= 1


def test_vision_runs_on_a_scanned_page(one_page):
    one_page(_scanned_page())
    calls = []
    result = redact_document(b"", "application/pdf", lambda _t: [],
                             visual_detector=_counting_vision(calls))
    assert len(calls) == 1
    assert result.pages_vision_scanned == 1


def test_vision_runs_on_a_text_layer_page_with_images(one_page):
    one_page(_text_layer_page(has_images=True))
    calls = []
    result = redact_document(
        b"", "application/pdf",
        lambda _t: [{"type": "NAME", "text": "Ahmet Yilmaz", "start": 0, "end": 12}],
        visual_detector=_counting_vision(calls),
    )
    assert len(calls) == 1, "a page with an embedded photo must still be scanned"
    assert result.pages_vision_scanned == 1


def test_a_low_confidence_text_detection_does_not_call_visual_detection(one_page):
    """Text PII is not the visual path's job; the region verifier handles shaky spans."""
    from redactor.redact import Word
    one_page(_text_layer_page(words=[
        Word(text="Ahmet", bbox=(10.0, 10.0, 60.0, 30.0), start=0, end=5,
             confidence=0.42),
    ], text="Ahmet"))
    calls = []
    result = redact_document(
        b"", "application/pdf",
        lambda _t: [{"type": "NAME", "text": "Ahmet", "start": 0, "end": 5,
                     "score": 0.3}],
        visual_detector=_counting_vision(calls),
        region_verifier=None,
    )
    assert calls == []
    assert result.pages_vision_scanned == 0
    assert result.boxes_redacted >= 1, "the low-confidence span is still redacted"


def test_no_visual_detector_means_no_gate_and_no_crash(one_page):
    one_page(_text_layer_page())
    result = redact_document(
        b"", "application/pdf",
        lambda _t: [{"type": "NAME", "text": "Ahmet Yilmaz", "start": 0, "end": 12}],
    )
    assert result.pages_vision_scanned == 0


# =========================================================================== #
# 3. The embedded-image probe against REAL PDFs
# =========================================================================== #
# The gate's correctness depends on reading PyMuPDF's image list properly, which the
# hand-built Page objects above cannot exercise. These build actual PDFs.
def _pdf(images=()):
    """A one-page PDF with a text layer and optional embedded images.

    ``images`` is a sequence of ``(px_width, px_height)``.
    """
    fitz = pytest.importorskip("fitz")
    import io as _io

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 100), "Ahmet Yilmaz 12345678901")
    for offset, (width, height) in enumerate(images):
        buffer = _io.BytesIO()
        Image.new("RGB", (width, height), "blue").save(buffer, format="PNG")
        x = 300 + offset * 10
        page.insert_image(fitz.Rect(x, 300, x + 80, 400), stream=buffer.getvalue())
    data = doc.tobytes()
    doc.close()
    return data


def test_a_text_only_pdf_reports_no_images():
    from redactor.redact import rasterize
    page = rasterize(_pdf(), "application/pdf", dpi=72)[0]
    assert page.text_source == "text_layer"
    assert page.has_raster_images is False
    assert vision_needed_upfront(page) is None


def test_a_letterhead_logo_does_not_drag_in_the_vision_call():
    """Otherwise the gate fires on nearly every real form and saves nothing."""
    from redactor.redact import rasterize
    page = rasterize(_pdf(images=[(32, 16)]), "application/pdf", dpi=72)[0]
    assert page.has_raster_images is False
    assert vision_needed_upfront(page) is None


def test_a_photo_sized_image_does_drag_in_the_vision_call():
    from redactor.redact import rasterize
    page = rasterize(_pdf(images=[(200, 240)]), "application/pdf", dpi=72)[0]
    assert page.has_raster_images is True
    assert vision_needed_upfront(page) is not None


def test_one_large_image_among_small_ones_is_enough():
    from redactor.redact import rasterize
    page = rasterize(_pdf(images=[(16, 16), (24, 8), (150, 150)]),
                     "application/pdf", dpi=72)[0]
    assert page.has_raster_images is True


def test_a_scanned_pdf_page_has_no_text_layer():
    """Sanity check on the other branch: a page that is just a big image."""
    fitz = pytest.importorskip("fitz")
    import io as _io
    from redactor.redact import rasterize

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    buffer = _io.BytesIO()
    Image.new("RGB", (600, 800), "white").save(buffer, format="PNG")
    page.insert_image(fitz.Rect(0, 0, 595, 842), stream=buffer.getvalue())
    data = doc.tobytes()
    doc.close()

    rendered = rasterize(data, "application/pdf", dpi=72)[0]
    assert rendered.text_source == "none"
    assert vision_needed_upfront(rendered) is not None
