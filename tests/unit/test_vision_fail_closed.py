# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The vision tier fails closed whenever the vision gate needed it.

The gate sends a page to the vision model when the text path cannot vouch for it on
its own: no text layer, or an embedded photo-sized image (a face or a signature only
vision can find). If that call fails (the VL host is
unreachable, refuses the token, times out), the page is unverifiable: it is never
published with text-only redaction. A page the gate did NOT send to vision is
unaffected by the VL host being down.
"""
from __future__ import annotations

import io

import pytest

from PIL import Image

from redactor.redact import PageUnverifiable, redact_document
import fitz


NAME = "Ahmet Yilmaz"


def _vl_host_down(_page_image, _pictures=None):
    raise ConnectionError("VL host unreachable")


def _detector(score=0.95):
    def detect(text):
        start = text.find(NAME)
        if start < 0:
            return []
        return [{"type": "NAME", "text": NAME, "start": start, "end": start + len(NAME),
                 "score": score}]
    return detect


def _photo_png(size=(240, 300)) -> bytes:
    image = Image.new("RGB", size, (200, 170, 140))
    for x in range(0, size[0], 4):
        for y in range(0, size[1], 4):
            image.putpixel((x, y), ((x * 3) % 255, (y * 2) % 255, 120))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _pdf(with_photo: bool) -> bytes:
    """A born-digital page with readable text, optionally with an embedded photo."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), f"Hasta: {NAME}", fontsize=14)
    page.insert_text((72, 130), "Randevu saati 14:30", fontsize=14)
    if with_photo:
        page.insert_image(fitz.Rect(350, 80, 470, 230), stream=_photo_png())
    data = doc.tobytes()
    doc.close()
    return data


def test_readable_text_plus_a_photo_fails_closed_when_the_vl_host_is_down():
    calls = []

    def down(image, pictures=None):
        calls.append(image)
        return _vl_host_down(image, pictures)

    with pytest.raises(PageUnverifiable) as raised:
        redact_document(_pdf(with_photo=True), "application/pdf", _detector(),
                        visual_detector=down)
    assert calls, "the gate sent the page to the vision model"
    assert "embeds raster image" in str(raised.value)
    assert "vision model call failed" in str(raised.value)
    assert NAME not in str(raised.value), "the reason never carries page content"


def test_a_low_confidence_text_detection_does_not_need_the_vl_host():
    """Visual detection is not asked about text, so a shaky text span on a page with
    no photo-sized image does not send the page to the VL host."""
    result = redact_document(_pdf(with_photo=False), "application/pdf",
                             _detector(score=0.2), visual_detector=_vl_host_down)
    assert result.pages_vision_scanned == 0 and result.boxes_redacted >= 1


def test_a_page_the_gate_did_not_send_to_vision_is_unaffected():
    """Text layer, confident detections, no image: vision is not called at all."""
    calls = []

    def down(image, pictures=None):
        calls.append(image)
        return _vl_host_down(image, pictures)

    result = redact_document(_pdf(with_photo=False), "application/pdf", _detector(),
                             visual_detector=down)
    assert calls == [] and result.boxes_redacted >= 1


def test_the_same_page_is_published_when_the_vl_host_answers():
    result = redact_document(_pdf(with_photo=True), "application/pdf", _detector(),
                             visual_detector=lambda image, pictures=None: [])
    assert result.page_images and result.boxes_redacted >= 1
    assert result.pages_vision_scanned == 1


def test_ocr_read_text_on_a_scanned_page_with_a_photo_still_fails_closed():
    """The same page as a scan: OCR reads the name, the page embeds a photo-sized
    image, and the VL host is down. Text-only redaction is not published."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(page.rect, stream=_photo_png((600, 800)))
    scanned = doc.tobytes()
    doc.close()

    def ocr(_image):
        return [(f"Hasta: {NAME}", (40, 40, 400, 80))]

    with pytest.raises(PageUnverifiable, match="vision model call failed"):
        redact_document(scanned, "application/pdf", _detector(), ocr=ocr,
                        visual_detector=_vl_host_down)
