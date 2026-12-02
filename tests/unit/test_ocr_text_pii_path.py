# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Tests for the OCR + text-detector path through the redactor.

WHY THIS FILE EXISTS
--------------------
Document text PII comes from the text layer or OCR (text + boxes) into the same text
detector (GLiNER) that the /chat path uses; the vision model is asked only about
pictures, which OCR cannot see.

These tests pin the parts of that path where a mistake means leaked PII rather than a
crash: a page with no text layer is redacted from OCR geometry, only the words that
carry PII are covered (not the whole OCR line), fragment offsets line up with the text
the detector was given, and every failure mode degrades instead of raising.

No EasyOCR here: the engine is a plain ``(page_image) -> [(text, bbox)]`` callable, so
the pipeline is tested with a fake and the real engine is exercised only where it is
installed.
"""
from __future__ import annotations

import re

import pytest

from PIL import Image

from redactor.redact import (
    _reading_order,
    _split_fragment,
    _words_from_ocr,
    default_ocr_engine,
    redact_document,
)


def _png(width=800, height=600, colour="white") -> bytes:
    import io

    buf = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(buf, format="PNG")
    return buf.getvalue()


def _detector_for(*values):
    """A text detector that flags fixed substrings — a stand-in for GLiNER."""

    def detect(text: str):
        found = []
        for value in values:
            start = text.find(value)
            if start >= 0:
                found.append(
                    {"type": "NAME", "text": value, "start": start, "end": start + len(value)}
                )
        return found

    return detect


# --------------------------------------------------------------------------- #
# Fragments -> words + text
# --------------------------------------------------------------------------- #
def test_fragment_offsets_index_the_text_the_detector_sees():
    """Offsets are the contract between OCR and the detector; drift here mis-redacts."""
    words, text = _words_from_ocr(
        [("Hasta Adi: Ahmet Yilmaz", (10, 10, 210, 30)),
         ("TC: 12345678901", (10, 40, 150, 60))]
    )
    assert text == "Hasta Adi: Ahmet Yilmaz\nTC: 12345678901"
    for word in words:
        assert text[word.start:word.end] == word.text


def test_fragments_on_one_line_join_with_a_space_and_lines_with_a_line_break():
    """The page text keeps the page's lines, as a text layer does: a label and its value
    stay together on their line and neighbouring fields do not run into one line."""
    words, text = _words_from_ocr(
        [("TC: 12345678901", (10, 40, 150, 60)),
         ("Ogrenci", (10, 10, 90, 30)), ("Belgesi", (100, 12, 180, 31)),
         ("Telefon:", (10, 70, 90, 90)), ("0532 000 00 00", (100, 71, 250, 90))]
    )
    assert text == "Ogrenci Belgesi\nTC: 12345678901\nTelefon: 0532 000 00 00"
    for word in words:
        assert text[word.start:word.end] == word.text


def test_word_offsets_do_not_depend_on_the_line_breaks():
    fragments = [("Hasta Adi: Ahmet Yilmaz", (10, 10, 210, 30)), ("Tani: grip", (220, 12, 300, 30)),
                 ("TC: 12345678901", (10, 40, 150, 60))]
    words, text = _words_from_ocr(fragments)
    flat = text.replace("\n", " ")
    assert flat == "Hasta Adi: Ahmet Yilmaz Tani: grip TC: 12345678901"
    assert [(w.start, w.end) for w in words] == [(m.start(), m.end()) for m in re.finditer(r"\S+", flat)]


def test_a_word_box_covers_only_that_word_not_the_whole_line():
    """EasyOCR boxes a whole line; redacting all of it would destroy the document."""
    words, _ = _words_from_ocr([("Name Ahmet Yilmaz", (0, 0, 170, 20))])
    by_text = {w.text: w for w in words}
    name = by_text["Ahmet"]
    assert name.bbox[0] > 0, "the second word should not start at the line's left edge"
    assert name.bbox[2] < 170, "the second word should not reach the line's right edge"


def test_word_boxes_stay_inside_the_fragment_box():
    words, _ = _words_from_ocr([("alpha beta gamma", (100, 50, 300, 70))])
    for word in words:
        assert 100 <= word.bbox[0] <= word.bbox[2] <= 300
        assert word.bbox[1] == 50 and word.bbox[3] == 70


def test_interpolated_boxes_overlap_slightly_rather_than_leaving_gaps():
    """Under-covering leaks PII; over-covering costs ink. The slack is deliberate."""
    words = _split_fragment("aa bb", (0, 0, 100, 10), cursor=0)
    first, second = words
    assert first.bbox[2] >= second.bbox[0], "a gap opened between adjacent words"


def test_interpolation_covers_the_first_glyph_of_a_value_after_a_label():
    """THE leak this path had: uniform character width drifts right.

    Numbers are measured from a rendered page ("Hasta Adi: Ahmet Yilmaz" in 34pt
    Arial, OCR'd as one merged line box): the name really begins at x=206, but
    assuming every character is the fragment's mean width puts the estimate at 222.
    The first letter of the name stayed visible under the black box. The box must
    start at or before the true glyph.
    """
    words = _split_fragment("Hasta Adi: Ahmet Yilmaz", (39, 41, 422, 81), cursor=0)
    ahmet = next(w for w in words if w.text == "Ahmet")
    assert ahmet.bbox[0] <= 206, "the redaction box starts after the name does"


def test_a_single_word_fragment_uses_the_ocr_box_verbatim():
    """With word-level boxes there is nothing to interpolate, so nothing to get wrong."""
    words = _split_fragment("Yilmaz", (207, 41, 311, 77), cursor=0)
    assert len(words) == 1
    assert words[0].bbox == (207.0, 41.0, 311.0, 77.0)


def test_a_degenerate_fragment_box_falls_back_to_covering_everything():
    words, _ = _words_from_ocr([("secret name", (50, 10, 50, 20))])
    assert words
    for word in words:
        assert word.bbox[0] == 50 and word.bbox[2] == 50


def test_fragments_are_ordered_top_to_bottom_then_left_to_right():
    ordered = _reading_order([
        ("third", (0, 100, 50, 120)),
        ("second", (200, 10, 250, 30)),
        ("first", (0, 12, 50, 32)),   # same visual line as "second", further left
    ])
    assert [text for text, _ in ordered] == ["first", "second", "third"]


def test_empty_and_whitespace_fragments_are_dropped():
    words, text = _words_from_ocr([("   ", (0, 0, 10, 10)), ("x", (0, 20, 10, 30))])
    assert text == "x"
    assert [w.text for w in words] == ["x"]


# --------------------------------------------------------------------------- #
# The pipeline
# --------------------------------------------------------------------------- #
def test_a_page_with_no_text_layer_is_redacted_from_ocr_geometry():
    """THE point of the OCR path: a scan gets text PII redacted with no vision call."""
    def ocr(_page_image):
        return [("Patient Ahmet Yilmaz", (100, 100, 400, 130))]

    result = redact_document(
        _png(), "image/png", _detector_for("Ahmet Yilmaz"), ocr=ocr
    )
    assert result.pages_ocred == 1
    assert result.boxes_redacted >= 1
    assert "Ahmet Yilmaz" in result.text
    assert [e["type"] for e in result.entities] == ["NAME"]
    assert result.entities[0]["source"] == "ocr"
    # Offsets must index the document text, so a caller can tokenize from them.
    entity = result.entities[0]
    assert result.text[entity["start"]:entity["end"]] == "Ahmet Yilmaz"


def test_ocr_derived_pixels_are_actually_destroyed():
    def ocr(_page_image):
        # One word filling a known box, so the redaction target is unambiguous.
        return [("Yilmaz", (100, 100, 300, 140))]

    result = redact_document(
        _png(colour="white"), "image/png", _detector_for("Yilmaz"), ocr=ocr
    )
    page = result.page_images[0]
    assert page.getpixel((200, 120)) == (0, 0, 0), "the PII word was not blacked out"
    assert page.getpixel((700, 500)) == (255, 255, 255), "unrelated pixels changed"


def test_words_without_pii_survive_redaction():
    def ocr(_page_image):
        return [("Tarih Yilmaz", (0, 100, 200, 140))]

    result = redact_document(
        _png(colour="white"), "image/png", _detector_for("Yilmaz"), ocr=ocr
    )
    page = result.page_images[0]
    # "Tarih" occupies the left half of the fragment and carries no PII.
    assert page.getpixel((20, 120)) == (255, 255, 255), "a non-PII word was redacted"
    assert page.getpixel((180, 120)) == (0, 0, 0), "the PII word was not redacted"


def test_an_ocr_failure_with_no_vision_fails_instead_of_publishing():
    """An unreadable page is not a clean page.

    OCR raising used to leave the page with no text, and with no vision model the
    page was then returned UNREDACTED as if it had been checked.
    """
    from redactor.redact import PageUnverifiable

    def exploding(_page_image, _pictures=None):
        raise RuntimeError("easyocr blew up")

    with pytest.raises(PageUnverifiable, match="page 1"):
        redact_document(_png(), "image/png", _detector_for("anything"), ocr=exploding)


def test_ocr_returning_nothing_with_no_vision_fails():
    from redactor.redact import PageUnverifiable

    with pytest.raises(PageUnverifiable):
        redact_document(_png(), "image/png", _detector_for("x"), ocr=lambda _img: [])


def test_ocr_returning_nothing_is_fine_when_vision_checked_the_page():
    result = redact_document(
        _png(), "image/png", _detector_for("x"), ocr=lambda _img: [],
        visual_detector=lambda _img, _pictures=None: [],
    )
    assert result.text == ""
    assert result.boxes_redacted == 0
    assert result.pages_vision_scanned == 1


def test_the_text_and_visual_paths_both_apply_to_one_page():
    """Text PII is boxed and a face is blurred, from two independent detectors."""
    def ocr(_page_image):
        return [("Ahmet Yilmaz", (0, 0, 200, 40))]

    def visual(_page_image, _pictures=None):
        return [{"type": "FACE", "text": "", "boxes": [(300, 300, 420, 420)]}]

    import io
    img = Image.new("RGB", (600, 500), "white")
    for x in range(300, 420, 4):
        for y in range(300, 420):
            img.putpixel((x, y), (255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    result = redact_document(
        buf.getvalue(), "image/png", _detector_for("Ahmet Yilmaz"),
        ocr=ocr, visual_detector=visual,
    )
    page = result.page_images[0]
    assert page.getpixel((100, 20)) == (0, 0, 0), "text PII should be an opaque box"
    face = page.getpixel((360, 360))
    assert face != (0, 0, 0), "a face should be blurred, not boxed"
    assert face != (255, 0, 0), "the face region was not blurred"
    sources = {e.get("source") for e in result.entities}
    assert "ocr" in sources and "vision" in sources


def test_a_visual_failure_on_a_scanned_page_fails_it_closed():
    """A scanned page goes to vision before detection; when that call fails, the page
    is unverifiable even though OCR read it (text-only redaction is never published)."""
    from redactor.redact import PageUnverifiable

    def ocr(_page_image):
        return [("Ahmet Yilmaz", (0, 0, 200, 40))]

    def exploding(_page_image, _pictures=None):
        raise RuntimeError("model unreachable")

    with pytest.raises(PageUnverifiable, match="no text layer.*vision model call failed"):
        redact_document(_png(), "image/png", _detector_for("Ahmet Yilmaz"),
                        ocr=ocr, visual_detector=exploding)


def test_ocr_is_not_called_when_a_page_already_has_words():
    """A native text layer is exact and free; OCR exists to rescue pages without one."""
    pytest.importorskip("fitz")
    calls = []

    def ocr(page_image):
        calls.append(page_image)
        return []

    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Hasta: Ahmet Yilmaz")
    data = doc.tobytes()
    doc.close()

    result = redact_document(
        data, "application/pdf", _detector_for("Ahmet Yilmaz"), ocr=ocr
    )
    assert calls == [], "OCR ran on a page that already had a text layer"
    assert result.pages_ocred == 0
    assert result.boxes_redacted >= 1, "the text layer should still be redacted"


# --------------------------------------------------------------------------- #
# Engine wiring
# --------------------------------------------------------------------------- #
def test_ocr_can_be_switched_off_by_configuration(monkeypatch):
    """An operator on an undersized host needs a way to turn the torch workload off."""
    monkeypatch.setenv("OCR_ENABLED", "0")
    assert default_ocr_engine() is None


def test_a_missing_easyocr_install_disables_ocr_instead_of_raising(monkeypatch):
    """A digital PDF needs no OCR at all, so the dependency must stay optional."""
    import builtins

    monkeypatch.delenv("OCR_ENABLED", raising=False)
    monkeypatch.setenv("OCR_MODE", "local")  # the in-process engine (dev/test only)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "easyocr":
            raise ImportError("no easyocr here")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert default_ocr_engine() is None


# --------------------------------------------------------------------------- #
# The real engine (skipped unless EasyOCR is installed, as on the Backend host)
# --------------------------------------------------------------------------- #
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_real_easyocr_reads_a_rendered_page_and_covers_the_pii(monkeypatch, tmp_path):
    """End-to-end against EasyOCR itself: render text, OCR it, redact, check pixels.

    The fakes above pin the plumbing; this pins the assumption the plumbing rests on -
    that EasyOCR returns word-granular boxes accurate enough to redact from. Skipped
    where EasyOCR (or its weight cache) is absent, so it costs nothing locally.
    """
    pytest.importorskip("easyocr")
    monkeypatch.delenv("OCR_ENABLED", raising=False)
    monkeypatch.setenv("OCR_MODE", "local")
    import io
    from PIL import ImageDraw, ImageFont

    image = Image.new("RGB", (1000, 200), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 34)
    except OSError:
        font = ImageFont.load_default(34)
    draw.text((40, 40), "Hasta Adi: Ahmet Yilmaz", fill="black", font=font)
    draw.text((40, 120), "Tani: Diyabet Tip 2", fill="black", font=font)
    buf = io.BytesIO()
    image.save(buf, format="PNG")

    engine = default_ocr_engine()
    assert engine is not None, "easyocr imported but the engine was not built"
    try:
        result = redact_document(
            buf.getvalue(), "image/png", _detector_for("Ahmet Yilmaz"), ocr=engine
        )
    except RuntimeError as exc:  # weights not cached and no network in the sandbox
        pytest.skip(f"EasyOCR weights unavailable: {exc}")

    assert result.pages_ocred == 1
    assert "Ahmet Yilmaz" in result.text, f"OCR text was {result.text!r}"
    page = result.page_images[0]
    # Every pixel of the name must be gone: sample across the whole redacted run.
    name = next(e for e in result.entities if e["text"] == "Ahmet Yilmaz")
    assert name["source"] == "ocr"
    dark = sum(
        1 for x in range(210, 420, 10)
        if page.getpixel((x, 60)) == (0, 0, 0)
    )
    assert dark >= 20, "the name was not fully covered"
    # The clinical line is not PII and must survive, or the tool is useless.
    assert page.getpixel((45, 135)) != (0, 0, 0) or page.getpixel((60, 135)) != (0, 0, 0)
