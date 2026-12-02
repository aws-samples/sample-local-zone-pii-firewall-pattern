# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Find the pictures on a page without a model, and cut them out for classification.

Visual PII (faces, signatures, stamps, medical images) is redacted per PICTURE: this
module finds the rectangles that may hold one, and :mod:`redactor.visual_pii` asks the
vision model about each rectangle and redacts the whole rectangle when the answer names
personal data. Nothing here calls a model, and the result depends only on the pixels
(or, for a PDF, on where the embedded images are placed).

Two sources of candidates:

* **PDF page with a text layer**: the placement rectangles of the embedded images
  (PyMuPDF ``Page.get_image_info``), see :func:`pdf_picture_boxes`.
* **Raster page** (an image upload, or a PDF page without a text layer): classical
  image processing with OpenCV, see :func:`raster_candidates`. A pixel is ink when it
  is darker than its local background by ``ink_t`` (grey closing with a ``bg_k``
  kernel). Thin straight rules and frame lines are removed, then every connected
  component is classified: components about the size of a text character are
  text-like and dropped; the others (photos, ink blobs such as signatures and stamps)
  are grown by a small gap, merged with saturated-colour regions (pens, stamps) and
  dark-tone regions (photos with a flat background), and returned as rectangles. The
  whole page is added as one more candidate when the page is mostly picture (few
  text-like components, or one candidate covering most of the page).

The pixel parameters were tuned on raster pages whose long edge is
:data:`RASTER_LONG_EDGE_PX` pixels and on PDF pages rendered at :data:`PDF_ZOOM`
(144 DPI), so the caller works on a copy of the page at that scale
(:func:`working_scale`) and maps the rectangles back to the full-resolution page.
Measured on a synthetic test set with Gemma 4 E2B (BF16 on vLLM, image budget 140) as
the classifier: 100% of faces, 98% of signatures and 100% of stamps fell inside a
candidate that was classified as personal data; on PDFs with embedded images, 100% of
faces and signatures.

OpenCV and NumPy are imported lazily, so the module imports without them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# (x0, y0, x1, y1) in pixels.
PixelBox = Tuple[float, float, float, float]

# Scale the parameters below were tuned at.
RASTER_LONG_EDGE_PX = 1448      # raster page: long edge of the working copy
PDF_ZOOM = 2.0                  # PDF page: working copy at 144 DPI (72 * 2)

# Candidate size limits (working-copy pixels): long side at least MIN_SIDE_PX and short
# side at least MIN_SHORT_PX. Below that a picture is a dot or a rule, not a face.
MIN_SIDE_PX = 24
MIN_SHORT_PX = 8
# Added on every side of a raster candidate.
MARGIN_PX = 4

# Crop sent to the model: the candidate plus CROP_MARGIN of its size on every side
# (at least 4 px), scaled so its long edge is between CROP_MIN_LONG and CROP_MAX_LONG.
CROP_MARGIN = 0.06
CROP_MIN_LONG = 448
CROP_MAX_LONG = 896

KIND_REGION = "region"          # raster: an ink, colour or tone region
KIND_PAGE = "page"              # raster: the whole page (mostly-picture page)
KIND_PDF_IMAGE = "pdf_image"    # PDF: an embedded image's placement rectangle

# Tuned parameters (working-copy pixels; thresholds on 0..255 grey or HSV values).
DEFAULT_PARAMS: Dict[str, float] = {
    "ink_t": 30, "bg_k": 15, "line_len": 100, "line_thick": 3, "text_k": 1.9,
    "text_cap": 34, "grow": 6, "seed_gap_k": 2.5, "text_long_k": 4, "frame_len": 250,
    "frame_fill": 0.03, "page_text_max": 25, "page_cover": 0.45, "tiny_area": 10,
    "tone_k1": 9, "tone_k2": 301, "tone_t": 28, "tone_blur": 1.5, "sat_t": 90,
    "val_t": 210, "sat_area": 150,
}


@dataclass(frozen=True)
class Candidate:
    """One picture rectangle in working-copy pixels and how it was found."""

    box: Tuple[int, int, int, int]
    kind: str


def _load_cv():
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Picture finding needs opencv-python-headless and numpy "
            "(see backend/requirements.txt)."
        ) from exc
    return cv2, np


def working_scale(width: int, height: int, pdf_zoom: Optional[float] = None) -> float:
    """Factor from page pixels to the working copy the parameters were tuned at.

    ``pdf_zoom`` is the zoom the PDF page was rendered at (its DPI / 72); ``None``
    means a raster page, which is scaled so its long edge is
    :data:`RASTER_LONG_EDGE_PX`.
    """
    if pdf_zoom:
        return PDF_ZOOM / float(pdf_zoom)
    longest = max(int(width), int(height), 1)
    return RASTER_LONG_EDGE_PX / float(longest)


def _boxes_overlap(a: Sequence[float], b: Sequence[float], gap: float = 0) -> bool:
    return a[0] - gap < b[2] and b[0] - gap < a[2] and a[1] - gap < b[3] and b[1] - gap < a[3]


def _int_box(box: Sequence[float]) -> Tuple[int, int, int, int]:
    """``box`` as an ``(x0, y0, x1, y1)`` int tuple (``ValueError`` unless four values)."""
    x0, y0, x1, y1 = (int(v) for v in box)
    return (x0, y0, x1, y1)


def merge_boxes(boxes: Iterable[Sequence[float]], gap: float = 0) -> List[List[float]]:
    """Merge boxes that overlap or lie within ``gap`` of each other, until stable."""
    pending = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        out: List[List[float]] = []
        while pending:
            box = pending.pop()
            i = 0
            while i < len(pending):
                if _boxes_overlap(box, pending[i], gap):
                    other = pending.pop(i)
                    box = [min(box[0], other[0]), min(box[1], other[1]),
                           max(box[2], other[2]), max(box[3], other[3])]
                    changed = True
                    i = 0
                else:
                    i += 1
            out.append(box)
        pending = out
    return sorted(pending, key=lambda b: (b[1], b[0]))


def _tone_boxes(grey: Any, p: Dict[str, float]) -> List[List[int]]:
    """Dark-tone regions (photos, filled pictures) relative to their surroundings.

    A grey closing with a small kernel removes text strokes; one with a large kernel
    also removes every dark region smaller than the kernel, which leaves the local
    background (page, card fill). Their difference marks picture-sized dark regions,
    including flat photo backgrounds that have no texture.
    """
    cv2, np = _load_cv()
    height, width = grey.shape
    small = cv2.resize(grey, (max(1, width // 2), max(1, height // 2)),
                       interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), p["tone_blur"])  # halftone dots -> tone
    k1 = cv2.getStructuringElement(cv2.MORPH_RECT, (int(p["tone_k1"]), int(p["tone_k1"])))
    k2 = cv2.getStructuringElement(cv2.MORPH_RECT, (int(p["tone_k2"]), int(p["tone_k2"])))
    c1 = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k1)
    c2 = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k2)
    mask = ((c2.astype(np.int16) - c1.astype(np.int16)) > p["tone_t"]).astype(np.uint8)
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out: List[List[int]] = []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if max(w, h) * 2 >= MIN_SIDE_PX and min(w, h) * 2 >= MIN_SHORT_PX and area >= 40:
            out.append([2 * x, 2 * y, min(width, 2 * (x + w)), min(height, 2 * (y + h))])
    return out


def _colour_seeds(rgb: Any, p: Dict[str, float]) -> List[List[int]]:
    """Components of saturated ink (blue or red pens, stamps, logos), whatever their size."""
    cv2, np = _load_cv()
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = ((hsv[..., 1] >= p["sat_t"]) & (hsv[..., 2] <= p["val_t"])).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [[int(stats[i][0]), int(stats[i][1]), int(stats[i][0] + stats[i][2]),
             int(stats[i][1] + stats[i][3])]
            for i in range(1, count) if stats[i][4] >= p["sat_area"]]


def raster_candidates(image: Any, params: Optional[Dict[str, float]] = None
                      ) -> Tuple[List[Candidate], Dict[str, Any]]:
    """Picture candidates on a raster page (working-copy pixels) and summary stats.

    ``image`` is a PIL image at the working scale (:func:`working_scale`). The stats
    hold counts and sizes only, no pixel content.
    """
    cv2, np = _load_cv()
    p = dict(DEFAULT_PARAMS)
    p.update(params or {})
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = grey.shape
    # Ink: darker than the local background (the grey closing removes strokes thinner
    # than bg_k, which leaves the background).
    bg_k = int(p["bg_k"])
    background = cv2.morphologyEx(grey, cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_RECT, (bg_k, bg_k)))
    ink = ((background.astype(np.int16) - grey.astype(np.int16)) > p["ink_t"]).astype(np.uint8)
    # Thin straight lines (rules, table and card frames): long in one direction, thin
    # in the other.
    length, thick = int(p["line_len"]), int(p["line_thick"]) + 1
    lines = np.zeros_like(ink)
    for k_long, k_thick in (((1, length), (thick * 2 + 1, 1)),
                            ((length, 1), (1, thick * 2 + 1))):
        run = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_RECT, k_long[::-1]))
        wide = cv2.morphologyEx(run, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_RECT, k_thick[::-1]))
        lines |= run & (1 - wide)
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    ink_without_lines = ink & (1 - lines)
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(ink_without_lines,
                                                                connectivity=8)
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    widths = stats[1:, cv2.CC_STAT_WIDTH]
    areas = stats[1:, cv2.CC_STAT_AREA]
    textish = (heights >= 5) & (heights <= 40) & (widths <= 60) & (areas >= p["tiny_area"])
    text_h = float(np.median(heights[textish])) if textish.any() else 14.0
    text_max = min(p["text_cap"], max(16, p["text_k"] * text_h))
    seeds: List[List[int]] = []
    n_text = 0
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < p["tiny_area"]:
            continue
        if min(w, h) <= text_max and max(w, h) <= p["text_long_k"] * text_max:
            n_text += 1
            continue
        if max(w, h) > p["frame_len"] and area < p["frame_fill"] * w * h:
            continue  # hollow outline (card or table frame, skewed rule)
        seeds.append([x, y, x + w, y + h])
    colour = _colour_seeds(rgb, p)
    tone = _tone_boxes(grey, p)
    # Ink seeds merge across letter gaps (signature pieces); colour and tone regions
    # only merge where they touch.
    merged = merge_boxes(merge_boxes(seeds, gap=max(p["grow"], p["seed_gap_k"] * text_h))
                         + colour, gap=p["grow"])
    # Grow each seed by the small pieces within the gap (signature strokes, photo
    # fragments).
    pieces = [[int(stats[i][0]), int(stats[i][1]), int(stats[i][0] + stats[i][2]),
               int(stats[i][1] + stats[i][3])]
              for i in range(1, count) if stats[i][4] >= p["tiny_area"]]
    grown: List[List[float]] = []
    for box in merged:
        for piece in pieces:
            if (_boxes_overlap(box, piece, p["grow"])
                    and min(piece[3] - piece[1], piece[2] - piece[0]) <= text_max * 1.2):
                box = [min(box[0], piece[0]), min(box[1], piece[1]),
                       max(box[2], piece[2]), max(box[3], piece[3])]
        grown.append(box)
    boxes = merge_boxes(grown + tone, gap=p["grow"])
    padded: List[List[float]] = []
    for box in boxes:
        bw, bh = box[2] - box[0], box[3] - box[1]
        if max(bw, bh) < MIN_SIDE_PX or min(bw, bh) < MIN_SHORT_PX:
            continue
        padded.append([max(0, box[0] - MARGIN_PX), max(0, box[1] - MARGIN_PX),
                       min(width, box[2] + MARGIN_PX), min(height, box[3] + MARGIN_PX)])
    found = [Candidate(_int_box(b), KIND_REGION) for b in merge_boxes(padded, gap=1)]
    page_area = float(width * height)
    largest = max(((c.box[2] - c.box[0]) * (c.box[3] - c.box[1]) for c in found),
                  default=0) / page_area
    picture_page = n_text <= p["page_text_max"] or largest >= p["page_cover"]
    if picture_page:
        found = [c for c in found
                 if (c.box[2] - c.box[0]) * (c.box[3] - c.box[1]) < 0.9 * page_area]
        found.append(Candidate((0, 0, width, height), KIND_PAGE))
    stats_out = {"text_h": round(text_h, 1), "text_max": round(text_max, 1),
                 "n_text": int(n_text), "picture_page": bool(picture_page),
                 "largest_share": round(largest, 3), "n_tone": len(tone),
                 "n_colour": len(colour)}
    return found, stats_out


def pdf_picture_boxes(page: Any, zoom: float) -> List[PixelBox]:
    """Placement rectangles of a PDF page's embedded images, in pixels at ``zoom``.

    ``page`` is a PyMuPDF page. A rectangle is clipped to the page; one that is empty
    after clipping is dropped. The same image placed twice yields two rectangles.
    """
    rect = page.rect
    out: List[PixelBox] = []
    for info in page.get_image_info(xrefs=True):
        x0, y0, x1, y1 = (float(v) for v in info.get("bbox") or (0, 0, 0, 0))
        x0, y0 = max(x0, float(rect.x0)), max(y0, float(rect.y0))
        x1, y1 = min(x1, float(rect.x1)), min(y1, float(rect.y1))
        if x1 <= x0 or y1 <= y0:
            continue
        out.append((math.floor(x0 * zoom), math.floor(y0 * zoom),
                    math.ceil(x1 * zoom), math.ceil(y1 * zoom)))
    return out


def pdf_candidates(boxes: Sequence[PixelBox], scale: float, width: int, height: int
                   ) -> List[Candidate]:
    """PDF placement rectangles (page pixels) as working-copy candidates.

    ``width`` / ``height`` are the working copy's size. Rectangles below the minimum
    candidate size at the working scale are dropped.
    """
    out: List[Candidate] = []
    seen = set()
    for box in boxes:
        x0 = max(0, int(math.floor(box[0] * scale)))
        y0 = max(0, int(math.floor(box[1] * scale)))
        x1 = min(width, int(math.ceil(box[2] * scale)))
        y1 = min(height, int(math.ceil(box[3] * scale)))
        bw, bh = x1 - x0, y1 - y0
        if max(bw, bh) < MIN_SIDE_PX or min(bw, bh) < MIN_SHORT_PX:
            continue
        key = (x0, y0, x1, y1)
        if key in seen:
            continue
        seen.add(key)
        out.append(Candidate(key, KIND_PDF_IMAGE))
    return out


def crop_for_classify(image: Any, box: Sequence[float]) -> Tuple[Any, float]:
    """The candidate crop the model is shown, and the factor it was resized by.

    The crop is the candidate plus a margin of :data:`CROP_MARGIN` of its size (at
    least 4 px) on every side, clipped to the page, then resized so its long edge is
    between :data:`CROP_MIN_LONG` and :data:`CROP_MAX_LONG`.
    """
    from PIL import Image

    width, height = image.size
    x0, y0, x1, y1 = box
    mx = max(4.0, CROP_MARGIN * (x1 - x0))
    my = max(4.0, CROP_MARGIN * (y1 - y0))
    crop = image.crop((int(max(0, x0 - mx)), int(max(0, y0 - my)),
                       int(min(width, x1 + mx)), int(min(height, y1 + my))))
    longest = max(crop.size)
    factor = 1.0
    if longest < CROP_MIN_LONG:
        factor = CROP_MIN_LONG / longest
    elif longest > CROP_MAX_LONG:
        factor = CROP_MAX_LONG / longest
    if factor != 1.0:
        crop = crop.resize((max(1, round(crop.width * factor)),
                            max(1, round(crop.height * factor))),
                           Image.Resampling.LANCZOS)
    return crop, round(factor, 4)


def to_page_box(box: Sequence[float], scale: float, width: int, height: int) -> PixelBox:
    """A working-copy rectangle on the full-resolution page (rounded outwards)."""
    return (max(0.0, math.floor(box[0] / scale)), max(0.0, math.floor(box[1] / scale)),
            min(float(width), math.ceil(box[2] / scale)),
            min(float(height), math.ceil(box[3] / scale)))
