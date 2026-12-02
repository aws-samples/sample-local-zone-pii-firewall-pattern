# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Picture finding without a model (``redactor.picture_candidates``), on synthetic pages.

* a textured photo block on a text page is one candidate; the text is not;
* a blue pen scribble (saturated ink) is a candidate whatever its size;
* thin rules and table lines are not candidates;
* a mostly-picture page also gets the whole page as a candidate;
* PDF candidates are the embedded images' placement rectangles;
* crops get a margin and are resized into 448..896 px on the long edge;
* rectangles map back to the full-resolution page rounded outwards.
"""
from __future__ import annotations

import importlib.util
import io

import pytest
from PIL import Image, ImageDraw

from redactor import picture_candidates as pc

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("cv2") is None or importlib.util.find_spec("numpy") is None,
    reason="picture finding needs opencv-python-headless and numpy")

W, H = 1024, 1448  # the working scale of a raster page


def _text_page(lines: int = 40) -> Image.Image:
    """A white page with rows of glyph-sized dark marks (text-like components)."""
    page = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(page)
    for row in range(lines):
        y = 80 + row * 30
        x = 80
        while x < 900:
            draw.rectangle([x, y, x + 7, y + 13], fill=(20, 20, 20))
            x += 12 if (x // 12) % 7 else 30
    return page


def _photo(page: Image.Image, box) -> None:
    """A textured, dark photo-like block."""
    x0, y0, x1, y1 = box
    for x in range(x0, x1, 3):
        for y in range(y0, y1, 3):
            shade = 40 + ((x * 7 + y * 13) % 120)
            page.paste((shade, shade - 10 if shade > 10 else 0, shade + 20), (x, y, x + 3, y + 3))


def _contains(outer, inner) -> bool:
    return (outer[0] <= inner[0] and outer[1] <= inner[1]
            and outer[2] >= inner[2] and outer[3] >= inner[3])


def test_a_photo_on_a_text_page_is_one_candidate_and_the_text_is_not():
    page = _text_page()
    photo = (600, 900, 820, 1180)
    page.paste((255, 255, 255), (560, 860, 880, 1220))
    _photo(page, photo)
    found, stats = pc.raster_candidates(page)
    assert stats["n_text"] > 25 and stats["picture_page"] is False
    regions = [c for c in found if c.kind == pc.KIND_REGION]
    assert any(_contains(c.box, photo) for c in regions), [c.box for c in regions]
    assert not any(c.kind == pc.KIND_PAGE for c in found)
    # No candidate is a single line of text.
    assert all(c.box[3] - c.box[1] > 20 for c in regions)


def test_a_blue_pen_scribble_is_a_candidate():
    page = _text_page()
    page.paste((255, 255, 255), (100, 1250, 600, 1400))
    draw = ImageDraw.Draw(page)
    points = [(150 + i * 12, 1320 + (25 if i % 2 else -25)) for i in range(30)]
    draw.line(points, fill=(20, 40, 200), width=3)
    found, _stats = pc.raster_candidates(page)
    assert any(_contains(c.box, (160, 1300, 480, 1340)) for c in found
               if c.kind == pc.KIND_REGION), [c.box for c in found]


def test_thin_rules_and_table_lines_are_not_candidates():
    page = _text_page()
    draw = ImageDraw.Draw(page)
    for y in (60, 700, 1300):
        draw.line([(40, y), (980, y)], fill=(0, 0, 0), width=2)
    draw.line([(500, 60), (500, 1300)], fill=(0, 0, 0), width=2)
    found, _stats = pc.raster_candidates(page)
    for c in found:
        width, height = c.box[2] - c.box[0], c.box[3] - c.box[1]
        assert not (width > 800 and height < 20), c.box
        assert not (height > 800 and width < 20), c.box


def test_a_mostly_picture_page_also_gets_the_whole_page():
    page = Image.new("RGB", (W, H), (250, 250, 250))
    _photo(page, (100, 100, 900, 1300))
    found, stats = pc.raster_candidates(page)
    assert stats["picture_page"] is True
    assert found[-1] == pc.Candidate((0, 0, W, H), pc.KIND_PAGE)


def test_a_blank_page_has_only_the_page_candidate():
    found, _stats = pc.raster_candidates(Image.new("RGB", (W, H), (255, 255, 255)))
    assert found == [pc.Candidate((0, 0, W, H), pc.KIND_PAGE)]


def test_merge_boxes_joins_overlapping_and_near_boxes():
    assert pc.merge_boxes([[0, 0, 10, 10], [12, 0, 20, 10]], gap=3) == [[0, 0, 20, 10]]
    assert pc.merge_boxes([[0, 0, 10, 10], [30, 0, 40, 10]], gap=3) == \
        [[0, 0, 10, 10], [30, 0, 40, 10]]


def test_the_working_scale_matches_the_tuned_parameters():
    assert pc.working_scale(1654, 2339) == pytest.approx(1448 / 2339)
    assert pc.working_scale(724, 1024) == pytest.approx(1448 / 1024)
    assert pc.working_scale(1654, 2339, pdf_zoom=200 / 72) == pytest.approx(2.0 / (200 / 72))


def test_pdf_candidates_are_the_image_placements():
    fitz = pytest.importorskip("fitz")
    photo = Image.new("RGB", (120, 160), (90, 60, 40))
    buffer = io.BytesIO()
    photo.save(buffer, format="PNG")
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 100), "Hasta: Ahmet Yilmaz", fontsize=12)
    page.insert_image(fitz.Rect(350, 80, 470, 240), stream=buffer.getvalue())
    page.insert_image(fitz.Rect(560, 800, 640, 900), stream=buffer.getvalue())  # off-page
    zoom = 200 / 72
    boxes = pc.pdf_picture_boxes(page, zoom)
    doc.close()
    assert boxes[0] == (int(350 * zoom), int(80 * zoom), 1306, 667)
    assert boxes[1][2] == pytest.approx(595 * zoom, abs=1), "clipped to the page"
    scale = pc.working_scale(0, 0, pdf_zoom=zoom)
    cands = pc.pdf_candidates(boxes, scale, round(595 * zoom * scale), round(842 * zoom * scale))
    assert cands[0].kind == pc.KIND_PDF_IMAGE
    # 350..470 x 80..240 pt at 144 DPI, rounded outwards by at most one pixel.
    assert _contains(cands[0].box, (700, 160, 940, 480))
    assert _contains((699, 159, 941, 481), cands[0].box)


def test_tiny_placements_are_not_candidates():
    assert pc.pdf_candidates([(0, 0, 10, 10), (0, 0, 100, 5)], 1.0, 500, 500) == []


def test_a_small_crop_is_upscaled_and_a_large_one_downscaled_with_a_margin():
    page = Image.new("RGB", (W, H), (255, 255, 255))
    small, factor = pc.crop_for_classify(page, (100, 100, 200, 150))
    # 100 x 50 plus max(4, 6%) per side = 112 x 58, then scaled to a 448 px long edge.
    assert max(small.size) == 448 and factor == pytest.approx(448 / 112, rel=1e-3)
    large, factor = pc.crop_for_classify(page, (0, 0, W, H))
    assert max(large.size) == 896 and factor < 1
    middle, factor = pc.crop_for_classify(page, (100, 100, 600, 500))
    assert factor == 1.0 and middle.size == (560, 448)


def test_working_boxes_map_back_outwards_and_clamped():
    assert pc.to_page_box((10.2, 20.7, 30.1, 40.9), 0.5, 1000, 1000) == (20, 41, 61, 82)
    assert pc.to_page_box((0, 0, 600, 600), 0.5, 1000, 1000) == (0, 0, 1000, 1000)
