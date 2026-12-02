# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The wire format between the OCR service and the Backend's remote OCR client.

The OCR service (``backend/ocr_service.py``, on the PII-Detection host) runs the
same PaddleOCR engine as the in-process engine for local development
(:func:`redactor.redact.paddleocr_engine`) and returns its findings at WORD level. The Backend's client
(:mod:`redactor.remote_ocr`) turns the response back into the OCR fragments the
redactor already consumes (``(text, bbox, confidence)``), so ``_words_from_ocr`` and
the rest of the text path read the same shape as a local engine returns.

Response body (JSON)::

    {
      "engine": "paddleocr", "lang": "tr",
      "width": 1654, "height": 2339,          # pixels of the image that was sent
      "elapsed_ms": 812,
      "words": [
        {"text": "Ahmet", "confidence": 0.998, "bbox": [x0, y0, x1, y1]},
        ...
      ]
    }

``bbox`` is in pixel coordinates of the image that was sent (the service downscales
for recognition and scales the boxes back). A recognised line holding several words is
split with the redactor's own :func:`redactor.redact._split_fragment`, the function the
Backend applied to the same line before, so the word boxes are the ones it used to
compute itself.

Both sides import this module, so the format is defined once. It is pure Python with
no third-party imports.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

from .redact import OcrFragment, _fragment_parts, _split_fragment

# Upper bounds the client enforces on a response, so a faulty or hostile service
# cannot make the Backend allocate without limit.
MAX_WORDS = 20_000
MAX_WORD_CHARS = 512


class OcrWireError(ValueError):
    """The response does not have the documented shape."""


def fragments_to_words(fragments: Sequence[OcrFragment]) -> List[Dict[str, Any]]:
    """Service side: OCR fragments -> word entries (see the module docstring)."""
    words: List[Dict[str, Any]] = []
    for fragment in fragments or []:
        raw_text, bbox, confidence = _fragment_parts(fragment)
        text = " ".join(str(raw_text).split())
        if not text or not bbox or len(bbox) < 4:
            continue
        for word in _split_fragment(text, tuple(float(v) for v in bbox[:4]), 0, confidence):
            words.append({
                "text": word.text,
                "confidence": None if word.confidence is None else round(float(word.confidence), 6),
                "bbox": [round(float(v), 3) for v in word.bbox],
            })
    return words


def _finite(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OcrWireError("a coordinate is not a number")
    number = float(value)
    if not math.isfinite(number):
        raise OcrWireError("a coordinate is not finite")
    return number


def words_to_fragments(body: Any, *, width: int, height: int) -> List[OcrFragment]:
    """Client side: validate a response body and return redactor fragments.

    ``width``/``height`` are the dimensions of the image that was sent; every box
    must lie within them (one pixel of tolerance for rounding).
    """
    if not isinstance(body, dict) or not isinstance(body.get("words"), list):
        raise OcrWireError("the response has no 'words' list")
    words = body["words"]
    if len(words) > MAX_WORDS:
        raise OcrWireError("the response has too many words")
    fragments: List[OcrFragment] = []
    for item in words:
        if not isinstance(item, dict):
            raise OcrWireError("a word is not an object")
        text = item.get("text")
        if not isinstance(text, str) or len(text) > MAX_WORD_CHARS:
            raise OcrWireError("a word has no usable text")
        bbox = item.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise OcrWireError("a word has no 4-number bbox")
        x0, y0, x1, y1 = (_finite(v) for v in bbox)
        if not (-1 <= x0 <= x1 <= width + 1 and -1 <= y0 <= y1 <= height + 1):
            raise OcrWireError("a word box lies outside the image")
        confidence = item.get("confidence")
        if confidence is None:
            conf = 1.0
        else:
            conf = _finite(confidence)
        if not text.strip():
            continue
        box: Tuple[float, float, float, float] = (max(0.0, x0), max(0.0, y0),
                                                  min(float(width), x1), min(float(height), y1))
        fragments.append((text, box, conf))
    return fragments
