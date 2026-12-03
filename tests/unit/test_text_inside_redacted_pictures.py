# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Text read inside a picture that is redacted whole is not page text.

A picture the vision model labels (a face, a signature, a stamp, a health image) or
whose answer cannot be read is blurred or boxed whole on the published page, so the
text OCR or a text layer reads inside it is covered. Such a word is left out of the
page's words and text before the text detector runs: it is in neither the document
text nor the entities, and so never reaches Layers 1, 2 or 3.

A word is "inside" when its whole box lies inside one redacted picture box (edges
included). A word with any part outside every redacted picture stays, so no visible
text leaves the checks. Words outside pictures, words inside pictures left
unredacted, and words on pages without picture redactions stay.
"""
from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
from PIL import Image

from redactor.redact import (
    TREATMENT_SKIP,
    VisionPolicy,
    Word,
    redact_document,
    redacted_picture_boxes,
    words_outside_pictures,
)

PICTURE = (100.0, 100.0, 300.0, 300.0)


def _words(*specs):
    """Words and page text from ``(text, bbox, line)`` specs, offsets as the OCR path
    builds them (one-character joiners, a line break between lines)."""
    words, parts, cursor, previous = [], [], 0, None
    for text, bbox, line in specs:
        if parts:
            parts.append("\n" if line != previous else " ")
            cursor += 1
        previous = line
        words.append(Word(text=text, bbox=bbox, start=cursor, end=cursor + len(text),
                          confidence=0.9))
        parts.append(text)
        cursor += len(text)
    return words, "".join(parts)


def _assert_offsets(words, text):
    for word in words:
        assert text[word.start:word.end] == word.text


# --------------------------------------------------------------------------- #
# words_outside_pictures
# --------------------------------------------------------------------------- #
def test_a_word_inside_a_redacted_picture_is_dropped_from_the_page_text():
    words, text = _words(("Hasta", (10, 10, 60, 30), 0), ("SLNIE", (150, 200, 220, 220), 1))
    kept, new_text, dropped = words_outside_pictures(words, text, [PICTURE])
    assert dropped == 1
    assert new_text == "Hasta"
    assert [w.text for w in kept] == ["Hasta"]
    _assert_offsets(kept, new_text)


def test_a_word_outside_every_redacted_picture_is_kept():
    words, text = _words(("Ahmet", (400, 100, 460, 120), 0), ("Yilmaz", (470, 100, 540, 120), 0))
    kept, new_text, dropped = words_outside_pictures(words, text, [PICTURE])
    assert dropped == 0
    assert new_text == text and [w.text for w in kept] == ["Ahmet", "Yilmaz"]


def test_a_word_straddling_a_picture_edge_is_kept():
    """Part of the word is outside the redaction, so it is visible and must be checked."""
    words, text = _words(("Ahmet", (280, 150, 340, 170), 0),   # crosses the right edge
                         ("Kaya", (150, 290, 200, 310), 1))    # crosses the bottom edge
    kept, new_text, dropped = words_outside_pictures(words, text, [PICTURE])
    assert dropped == 0 and new_text == "Ahmet\nKaya"


def test_a_word_one_pixel_past_the_edge_is_kept_and_one_on_the_edge_is_dropped():
    words, text = _words(("past", (250, 150, 301, 170), 0), ("edge", (250, 180, 300, 300), 1),
                         ("corner", (100, 100, 160, 120), 2))
    kept, new_text, dropped = words_outside_pictures(words, text, [PICTURE])
    assert [w.text for w in kept] == ["past"] and dropped == 2
    assert new_text == "past"


def test_a_word_across_two_adjacent_redacted_pictures_is_kept():
    """Inside means inside ONE picture box: a word split over two is not dropped."""
    words, text = _words(("across", (250, 150, 350, 170), 0))
    covers = [PICTURE, (300.0, 100.0, 500.0, 300.0)]
    assert words_outside_pictures(words, text, covers)[2] == 0


def test_kept_words_keep_their_lines_offsets_boxes_and_confidence():
    words, text = _words(("Tarih:", (10, 10, 60, 30), 0), ("01.02.2025", (70, 10, 150, 30), 0),
                         ("noise", (150, 150, 200, 170), 1),
                         ("Saat", (10, 400, 50, 420), 2), ("14:30", (60, 400, 110, 420), 2))
    kept, new_text, dropped = words_outside_pictures(words, text, [PICTURE])
    assert dropped == 1
    assert new_text == "Tarih: 01.02.2025\nSaat 14:30"
    _assert_offsets(kept, new_text)
    assert [w.bbox for w in kept] == [w.bbox for w in words if w.text != "noise"]
    assert all(w.confidence == 0.9 for w in kept)


def test_a_word_dropped_inside_a_line_leaves_one_space():
    words, text = _words(("Ad", (10, 150, 50, 170), 0), ("blot", (150, 150, 200, 170), 0),
                         ("Soyad", (350, 150, 420, 170), 0))
    kept, new_text, _ = words_outside_pictures(words, text, [PICTURE])
    assert new_text == "Ad Soyad"
    _assert_offsets(kept, new_text)


def test_without_redacted_pictures_the_page_is_unchanged():
    words, text = _words(("SLNIE", (150, 200, 220, 220), 0))
    kept, new_text, dropped = words_outside_pictures(words, text, [])
    assert (kept, new_text, dropped) == (words, text, 0)


# --------------------------------------------------------------------------- #
# redacted_picture_boxes
# --------------------------------------------------------------------------- #
def test_the_boxes_are_the_redacted_pictures_only():
    visual = [
        {"type": "FACE", "boxes": [PICTURE]},
        {"type": "SIGNATURE", "boxes": [(0, 0, 10, 10)]},
        {"type": "OTHER", "treatment": "box", "unreadable": True, "boxes": [(5, 5, 50, 50)]},
        {"type": "FACE", "boxes": [("x", 1, 2, 3)]},   # malformed: hides nothing
    ]

    def policy(etype):
        return TREATMENT_SKIP if etype == "SIGNATURE" else "blur"

    assert redacted_picture_boxes(visual, policy) == [PICTURE, (5.0, 5.0, 50.0, 50.0)]


# --------------------------------------------------------------------------- #
# redact_document
# --------------------------------------------------------------------------- #
def _png(width=600, height=800) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buf, format="PNG")
    return buf.getvalue()


class _Detector:
    """Flags every word as a NAME and records the text it was given."""

    def __init__(self):
        self.seen = []

    def __call__(self, text):
        self.seen.append(text)
        out, cursor = [], 0
        for token in text.split():
            start = text.index(token, cursor)
            cursor = start + len(token)
            out.append({"type": "NAME", "text": token, "start": start, "end": cursor})
        return out


def _ocr(*fragments):
    return lambda _image: list(fragments)


def _visual(*findings):
    return lambda _image, _pictures=None: [dict(f) for f in findings]


FACE = {"type": "FACE", "text": "", "boxes": [PICTURE], "picture": 0, "labels": ["FACE"],
        "description": "a portrait"}


def test_ocr_text_inside_a_redacted_face_never_reaches_the_detector():
    detector = _Detector()
    result = redact_document(
        _png(), "image/png", detector,
        ocr=_ocr(("SLNIE", (150, 200, 220, 220), 0.6), ("Randevu", (350, 500, 450, 520), 0.99)),
        visual_detector=_visual(FACE))
    assert result.text == "Randevu"
    assert detector.seen == ["Randevu"]
    assert [e["text"] for e in result.entities if e.get("source") == "ocr"] == ["Randevu"]
    assert [e["type"] for e in result.entities if e.get("source") == "vision"] == ["FACE"]


def test_the_only_word_inside_a_redacted_face_leaves_an_empty_page_text():
    detector = _Detector()
    result = redact_document(_png(), "image/png", detector,
                             ocr=_ocr(("SLNIE", (150, 200, 220, 220), 0.6)),
                             visual_detector=_visual(FACE))
    assert result.text == ""
    assert detector.seen == []
    assert result.page_text_sources == ["ocr"]
    assert result.boxes_redacted == 1   # the blurred face only


def test_a_word_inside_a_picture_the_model_found_clean_is_kept():
    detector = _Detector()
    described = {"type": "NO_PII", "described": True, "text": "", "boxes": [PICTURE],
                 "picture": 0, "labels": [], "description": "a diagram"}
    result = redact_document(_png(), "image/png", detector,
                             ocr=_ocr(("Ahmet", (150, 200, 220, 220), 0.9)),
                             visual_detector=_visual(described))
    assert result.text == "Ahmet" and detector.seen == ["Ahmet"]


def test_a_word_inside_a_picture_left_unredacted_by_an_ignore_policy_is_kept():
    detector = _Detector()
    result = redact_document(_png(), "image/png", detector,
                             ocr=_ocr(("Ahmet", (150, 200, 220, 220), 0.9)),
                             visual_detector=_visual(FACE),
                             policy_resolver=lambda etype: TREATMENT_SKIP
                             if etype == "FACE" else "box")
    assert result.text == "Ahmet"


def test_a_word_inside_an_unreadable_picture_is_dropped():
    detector = _Detector()
    unreadable = {"type": "OTHER", "treatment": "box", "unreadable": True, "text": "",
                  "boxes": [PICTURE], "picture": 0, "labels": [], "description": None}
    result = redact_document(_png(), "image/png", detector,
                             ocr=_ocr(("Ahmet", (150, 200, 220, 220), 0.9),
                                      ("Saat", (350, 500, 420, 520), 0.9)),
                             visual_detector=_visual(unreadable))
    assert result.text == "Saat"


def test_a_word_straddling_a_redacted_picture_is_detected_and_boxed():
    detector = _Detector()
    result = redact_document(_png(), "image/png", detector,
                             ocr=_ocr(("Ahmet", (280, 150, 340, 170), 0.9)),
                             visual_detector=_visual(FACE))
    assert result.text == "Ahmet"
    assert result.page_boxes[0]["box"] == [(280.0, 150.0, 340.0, 170.0)]


def test_a_text_layer_word_under_a_redacted_embedded_photo_is_dropped():
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Hasta: Mehmet", fontsize=14)
    page.insert_text((360, 160), "Caption", fontsize=10)
    data = doc.tobytes()
    doc.close()
    zoom = 200 / 72.0
    # A picture box around "Caption" only, in page pixels at 200 DPI.
    photo = (340 * zoom, 130 * zoom, 480 * zoom, 230 * zoom)
    detector = _Detector()
    result = redact_document(
        data, "application/pdf", detector,
        visual_detector=_visual({**FACE, "boxes": [photo]}),
        vision_policy=VisionPolicy.ALWAYS)
    assert result.page_text_sources == ["text_layer"]
    assert result.text == "Hasta: Mehmet"
    assert detector.seen == ["Hasta: Mehmet"]


def test_without_a_visual_detector_no_text_is_dropped():
    detector = _Detector()
    result = redact_document(_png(), "image/png", detector,
                             ocr=_ocr(("Ahmet", (150, 200, 220, 220), 0.9)))
    assert result.text == "Ahmet"


# --------------------------------------------------------------------------- #
# The upload job
# --------------------------------------------------------------------------- #
HEADSHOT = (1086, 1448)
# Where a recogniser can read a stray word on a headshot: the lapel and shirt buttons.
LAPEL_WORD = ("SLNIE", (760.0, 1129.0, 869.0, 1216.0), 0.55)


@pytest.fixture
def headshot_upload(monkeypatch):
    import orchestrator.app as app_module
    from upload_check_fakes import install_clean_bedrock
    from rulesdb.client import RulesDBClient
    from test_layer1_fail_closed import _RecordingStorage

    monkeypatch.delenv("RULESDB_URL", raising=False)
    rules = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", rules)
    monkeypatch.setattr(app_module, "layer1_rules",
                        app_module.Layer1RuleEngine(rules.load_layer1_rules))
    monkeypatch.setattr(app_module, "storage", _RecordingStorage())
    bedrock = install_clean_bedrock(monkeypatch, app_module)
    monkeypatch.setattr(app_module, "job_store", app_module.JobStore())
    monkeypatch.setattr(app_module, "redaction_pipeline_store",
                        app_module.RedactionPipelineStore())
    monkeypatch.setattr(app_module, "session_store", None)
    detected = []

    class Detector:
        configured = True

        def detect(self, text):
            detected.append(text)
            return []

        def describe(self):
            return {"configured": True}

    monkeypatch.setattr(app_module, "detector", Detector())
    monkeypatch.setattr(app_module, "_build_region_verifier", lambda: None)
    monkeypatch.setattr(app_module, "_get_ocr_engine", lambda: (lambda _img: [LAPEL_WORD]))
    monkeypatch.setattr(app_module, "_vision_settings_last", {"safety_check": False})
    width, height = HEADSHOT
    findings = []
    monkeypatch.setattr(app_module, "_build_visual_detector",
                        lambda: (lambda _image, _pictures=None: [dict(f) for f in findings]))

    def run(pictures):
        findings[:] = pictures
        app_module.job_store.create("job-photo")
        buf = io.BytesIO()
        Image.new("RGB", (width, height), "white").save(buf, format="PNG")
        app_module._process_upload("job-photo", buf.getvalue(), "headshot.png", "image/png",
                                   "sess-1", "hybrid")
        return app_module.job_store.get("job-photo")

    return SimpleNamespace(run=run, bedrock=bedrock, detected=detected)


def _face(picture, box):
    return {"type": "FACE", "text": "", "boxes": [box], "picture": picture,
            "labels": ["FACE"], "description": "studio headshot of a person in a blazer"}


def test_a_headshot_whose_only_ocr_word_is_inside_the_face_completes(headshot_upload):
    width, height = HEADSHOT
    # The picture finder's two candidates on such a headshot: the person region and
    # the whole image (a mostly-picture page); both are labelled FACE.
    job = headshot_upload.run([_face(0, (0.0, 236.0, float(width), float(height))),
                               _face(1, (0.0, 0.0, float(width), float(height)))])
    assert job["status"] == "complete", job.get("error")
    assert not any("SLNIE" in (c["guard_text"] or "") or "SLNIE" in c["prompt"]
                   for c in headshot_upload.bedrock.calls)
    assert not any("SLNIE" in text for text in headshot_upload.detected)
    assert "SLNIE" not in job["tokenized_text"]
    assert job["tokenized_text"].startswith("[Picture <PII:IMAGE:")


def test_a_headshot_word_outside_the_face_still_reaches_layer_2(headshot_upload):
    """Control: with the face box above the lapel the word is page text, checked as such."""
    job = headshot_upload.run([_face(0, (200.0, 100.0, 900.0, 1000.0))])
    assert job["status"] == "complete"
    assert any("SLNIE" in (c["guard_text"] or "") for c in headshot_upload.bedrock.text_calls)
    assert "SLNIE" in job["tokenized_text"]
