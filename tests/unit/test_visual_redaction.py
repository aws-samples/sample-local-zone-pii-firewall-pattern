# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Redaction from visual geometry: boxes the vision model placed on the page.

A page with no text layer and no OCR text still gets its visual PII redacted, the pixels
inside a box are destroyed, a face is blurred while other types are boxed, and a page
the model could not check is not published.
"""
from __future__ import annotations

import pytest

from PIL import Image

from redactor.redact import redact_document


def _png(width=800, height=600, colour="white") -> bytes:
    import io

    buf = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(buf, format="PNG")
    return buf.getvalue()


def _no_text_detector(_text: str):
    """A text detector that can never contribute: mirrors a page with no text."""
    return []


# --------------------------------------------------------------------------- #
# The pipeline: a page with no text layer must still be redacted
# --------------------------------------------------------------------------- #
def test_an_image_with_no_text_layer_is_redacted_from_visual_geometry_alone():
    calls = []

    def visual(page_image, pictures=None):
        calls.append(page_image.size)
        return [{"type": "FACE", "text": "", "boxes": [(100, 100, 300, 300)]}]

    result = redact_document(
        _png(), "image/png", _no_text_detector, visual_detector=visual
    )
    assert calls, "the visual detector was never called"
    assert result.boxes_redacted >= 1, "no redaction was applied without a text layer"
    assert [e["type"] for e in result.entities] == ["FACE"]
    assert result.entities[0]["source"] == "vision"
    assert result.entities[0]["text"] == ""


def test_pixels_are_actually_destroyed_in_the_redacted_region():
    def visual(page_image, pictures=None):
        return [{"type": "NAME", "text": "x", "boxes": [(10, 10, 110, 60)]}]

    result = redact_document(
        _png(colour="white"), "image/png", _no_text_detector, visual_detector=visual
    )
    page = result.page_images[0]
    assert page.getpixel((50, 30)) == (0, 0, 0), "region was not blacked out"
    assert page.getpixel((700, 500)) == (255, 255, 255), "unrelated pixels changed"


def test_a_face_is_blurred_while_text_is_boxed():
    """Different destruction for different content, in one pass."""
    def visual(page_image, pictures=None):
        return [
            {"type": "NAME", "text": "n", "boxes": [(0, 0, 80, 40)]},
            {"type": "FACE", "text": "", "boxes": [(200, 200, 320, 320)]},
        ]

    # A non-uniform page, so a blur is detectable as "changed but not black".
    import io
    img = Image.new("RGB", (600, 400), "white")
    for x in range(200, 320, 4):
        for y in range(200, 320):
            img.putpixel((x, y), (255, 0, 0))
    buf = io.BytesIO(); img.save(buf, format="PNG")

    result = redact_document(
        buf.getvalue(), "image/png", _no_text_detector, visual_detector=visual
    )
    page = result.page_images[0]
    assert page.getpixel((40, 20)) == (0, 0, 0), "text PII should be an opaque box"
    face_pixel = page.getpixel((260, 260))
    assert face_pixel != (0, 0, 0), "a face should be blurred, not boxed"
    assert face_pixel != (255, 0, 0), "the face region was not blurred at all"


def test_a_visual_detector_failure_on_an_unreadable_page_fails_the_document():
    """The model was the only thing that could have checked this page (no text)."""
    from redactor.redact import PageUnverifiable

    def exploding(_page_image, _pictures=None):
        raise RuntimeError("model unreachable")

    with pytest.raises(PageUnverifiable, match="vision model call failed"):
        redact_document(_png(), "image/png", _no_text_detector, visual_detector=exploding)


def test_no_visual_detector_on_an_unreadable_page_fails_the_document():
    """No text layer, no OCR, no vision: the page was never examined."""
    from redactor.redact import PageUnverifiable

    with pytest.raises(PageUnverifiable, match="no vision model is configured"):
        redact_document(_png(), "image/png", _no_text_detector)


def test_a_visual_detector_failure_fails_a_scanned_page_even_when_ocr_read_it():
    """A scanned page needs vision (faces, signatures); OCR having read it does not
    make it verifiable when the vision call failed."""
    from redactor.redact import PageUnverifiable

    def exploding(_page_image, _pictures=None):
        raise RuntimeError("model unreachable")

    def ocr(_page_image):
        return [("Randevu saati 14:30", (0, 0, 300, 40))]

    with pytest.raises(PageUnverifiable, match="vision model call failed"):
        redact_document(_png(), "image/png", _no_text_detector, ocr=ocr,
                        visual_detector=exploding)


def test_the_pipeline_never_imports_pytesseract():
    """Deliberate: a local OCR *binary* is never a prerequisite.

    Installing the Python requirements is sufficient for the local engines
    (PaddleOCR, EasyOCR); ``pytesseract`` is a wrapper that fails at runtime unless a
    ``tesseract`` binary happens to be on the host.
    """
    from pathlib import Path

    source = Path(__file__).resolve().parents[2] / "backend" / "redactor" / "redact.py"
    body = source.read_text(encoding="utf-8")
    assert "import pytesseract" not in body
    assert "paddleocr" in body, "the local OCR engine should be PaddleOCR"
