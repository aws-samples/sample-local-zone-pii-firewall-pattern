# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The blur radius grows with the blurred area (redactor.redact.blur_radius), and the
Layer 3 image check counts a blur without readable features as redacted."""
from __future__ import annotations

import pytest

from PIL import Image, ImageFilter, ImageStat

from redactor import redact as rd


@pytest.mark.parametrize("box, radius", [
    ((0, 0, 120, 160), 12),        # small photo: the minimum
    ((0, 0, 40, 40), 12),
    ((0, 0, 600, 800), 60),        # a tenth of the shorter side
    ((100, 50, 2100, 2650), 200),
])
def test_the_radius_is_a_tenth_of_the_shorter_side_and_at_least_the_minimum(box, radius):
    assert rd.blur_radius(box) == radius


def _checkerboard(width, height, cell):
    img = Image.new("RGB", (width, height), (255, 255, 255))
    px = img.load()
    for y in range(height):
        for x in range(width):
            if (x // cell + y // cell) % 2:
                px[x, y] = (0, 0, 0)
    return img


def test_a_large_blurred_area_keeps_no_fine_detail():
    """A 600x800 pattern of 20 px cells: the scaled radius flattens it, a fixed 12 px
    would not."""
    img = _checkerboard(600, 800, 20)
    out = rd.apply_redaction(img, [(0, 0, 600, 800)], rd.RedactionMode.BLUR)
    centre = out.crop((200, 300, 400, 500)).convert("L")
    assert ImageStat.Stat(centre).stddev[0] < 3
    fixed = img.filter(ImageFilter.GaussianBlur(radius=12)).crop((200, 300, 400, 500)).convert("L")
    assert ImageStat.Stat(fixed).stddev[0] > 3 * ImageStat.Stat(centre).stddev[0]


def test_the_image_check_counts_a_featureless_blur_as_redacted():
    from orchestrator import app
    text = app.UPLOAD_IMAGE_CHECK_INSTRUCTION
    assert "no facial features (eyes, nose, mouth), no handwriting and no characters" in text
    assert "outline of a head or a body is still visible" in text
    assert "CLEAN if no visible face" in text
