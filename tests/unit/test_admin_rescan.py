# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Tests for the admin re-scan path (Case 2 of the QA loop).

WHY THIS FILE EXISTS
--------------------
The re-scan exists because PII leaked through: an admin is looking at a rendition with
a legible identifier still on it. Two things about the implementation are easy to get
wrong and expensive if wrong:

1. COORDINATE TRANSLATION. The vision model is shown a CROP, so it reports boxes in
   crop-local coordinates. If those are not translated back by the crop origin, the new
   boxes land somewhere else on the page -- the leak stays visible AND unrelated content
   gets blacked out. The rendition would look redacted while still leaking.
2. GEOMETRY IS ADDITIVE. A re-scan must never lose the first pass's boxes. Rebuilding
   from the original with only the new geometry would un-redact the whole document.

Also covered: the one-word verdict parser, which decides whether a redaction survives
(:meth:`LiteLLMClient._parse_region_verdict`) and so must not treat a hedge as a "no".
"""
from __future__ import annotations

import pytest

from backend.orchestrator.litellm_client import LiteLLMClient
from backend.redactor import redact


# --------------------------------------------------------------------------- #
# The one-word verdict parser
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw,expected", [
    ("YES", True),
    ("yes", True),
    ("Yes.", True),
    ("EVET", True),          # Turkish, since the corpus and prompts are Turkish
    ("NO", False),
    ("no", False),
    ("No.", False),
    ("HAYIR", False),
    # Anything that is not a clean verdict must be indeterminate, NOT a rejection:
    # the caller keeps the redaction for None and drops it only for False.
    ("", None),
    ("   ", None),
    ("maybe", None),
    ("I cannot determine that from this image", None),
    ("It appears to be a phone number", None),
    ("42", None),
    # These begin with a negative token but mean "cannot tell". Matching on the first
    # word would read them as rejections and erase a redaction.
    ("N/A", None),
    ("no idea", None),
    ("not sure", None),
    ("No, wait, actually yes", None),
    # Strictness in the affirmative direction is harmless: indeterminate keeps the box.
    ("YES, a phone number", None),
])
def test_region_verdict_parsing(raw, expected):
    assert LiteLLMClient._parse_region_verdict(raw) is expected


def test_a_hedged_answer_never_reads_as_rejection():
    """The costly failure: a chatty refusal being taken as 'not PII'."""
    for hedge in ("unclear", "possibly not", "N/A", "cannot tell", "no idea"):
        assert LiteLLMClient._parse_region_verdict(hedge) is not False


# --------------------------------------------------------------------------- #
# Re-scan coordinate translation
# --------------------------------------------------------------------------- #
class _FakePage:
    def __init__(self, width=900, height=420):
        self.size = (width, height)
        self.width = width
        self.height = height

    def convert(self, _mode):
        return self

    def crop(self, box):
        return _FakePage(int(box[2] - box[0]), int(box[3] - box[1]))


@pytest.fixture
def fake_raster(monkeypatch):
    """Replace rasterize with a single blank page, so no PDF/PIL work is needed."""
    page = redact.Page(image=_FakePage(), words=[], text="", text_source="none")
    monkeypatch.setattr(redact, "rasterize", lambda *a, **k: [page])
    return page


def test_rescan_translates_crop_boxes_into_page_coordinates(fake_raster):
    """The whole correctness of a region re-scan rests on this offset."""
    # The model reports a box 5,5..55,25 within a crop that starts at (400, 120).
    detector = lambda _image, _pictures=None: [
        {"type": "TR_PHONE", "text": "", "boxes": [(5.0, 5.0, 55.0, 25.0)]}
    ]
    findings, boxes = redact.rescan_region(
        b"", "image/png", 0, detector, region=(400.0, 120.0, 600.0, 200.0)
    )
    assert boxes == [(405.0, 125.0, 455.0, 145.0)]
    # The finding itself is rewritten too, so a caller storing findings gets page coords.
    assert findings[0]["boxes"] == [[405.0, 125.0, 455.0, 145.0]]


def test_rescan_without_a_region_uses_page_coordinates_unchanged(fake_raster):
    detector = lambda _image, _pictures=None: [{"type": "NAME", "boxes": [(10.0, 20.0, 30.0, 40.0)]}]
    _findings, boxes = redact.rescan_region(b"", "image/png", 0, detector)
    assert boxes == [(10.0, 20.0, 30.0, 40.0)]


def test_rescan_rejects_a_region_off_the_page(fake_raster):
    detector = lambda _image, _pictures=None: []
    with pytest.raises(ValueError):
        redact.rescan_region(b"", "image/png", 0, detector,
                             region=(5000.0, 5000.0, 5100.0, 5100.0))


def test_rescan_rejects_an_out_of_range_page(fake_raster):
    with pytest.raises(IndexError):
        redact.rescan_region(b"", "image/png", 7, lambda _i, _p=None: [])


def test_rescan_absorbs_a_failing_detector(fake_raster):
    """_call_visual_detector swallows model errors; a re-scan must not 500 on one."""
    def boom(_image, _pictures=None):
        raise RuntimeError("model timeout")

    findings, boxes = redact.rescan_region(b"", "image/png", 0, boom)
    assert findings == []
    assert boxes == []


# --------------------------------------------------------------------------- #
# Rebuilding the rendition
# --------------------------------------------------------------------------- #
def test_rebuild_applies_stored_and_new_geometry(fake_raster, monkeypatch):
    applied = []

    def fake_apply(image, boxes, mode=redact.RedactionMode.BOX):
        applied.append((mode, list(boxes)))
        return image

    monkeypatch.setattr(redact, "apply_redaction", fake_apply)
    images, drawn = redact.rebuild_redaction(
        b"", "image/png",
        [{"box": [(1.0, 1.0, 2.0, 2.0), (3.0, 3.0, 4.0, 4.0)],
          "blur": [(5.0, 5.0, 6.0, 6.0)]}],
    )
    assert len(images) == 1
    assert drawn == 3
    modes = [mode for mode, _boxes in applied]
    assert redact.RedactionMode.BOX in modes
    assert redact.RedactionMode.BLUR in modes


def test_rebuild_tolerates_fewer_box_entries_than_pages(fake_raster):
    """A page with no stored geometry must render, not raise."""
    images, drawn = redact.rebuild_redaction(b"", "image/png", [])
    assert len(images) == 1
    assert drawn == 0
