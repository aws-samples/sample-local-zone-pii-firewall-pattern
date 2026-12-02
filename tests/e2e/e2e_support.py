# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Helpers for the E2E suite: synthetic PII, safe failure messages, page checks.

Synthetic values only. The TC Kimlik No and the IBAN are generated per run with
valid check digits (the in-zone detectors validate them), so no number that could
belong to a person is committed; names, phone and e-mail are fixed fictional values.
Failure messages never show a value: :func:`fp` gives a short SHA-256 fingerprint.

Host-internal checks are not run from here: scripts/e2e.sh runs them through SSM Run
Command and tests/e2e/host_checks.py reads their results.
"""
from __future__ import annotations

import hashlib
import os
import random
import time
from typing import Iterable, List, Sequence, Tuple


# Seconds kept back from the run deadline so a wait ends, and reports what it was
# waiting for, before scripts/e2e.sh stops the run.
DEADLINE_MARGIN_S = 30.0


def wait_budget(seconds: float) -> float:
    """``seconds``, capped by the run deadline in E2E_DEADLINE_EPOCH (scripts/e2e.sh).

    Returns at least 1 so a wait still makes one attempt and fails with its reason.
    """
    raw = (os.environ.get("E2E_DEADLINE_EPOCH") or "").strip()
    if not raw:
        return seconds
    try:
        left = float(raw) - time.time() - DEADLINE_MARGIN_S
    except ValueError:
        return seconds
    return max(1.0, min(seconds, left))


NAME = "Mehmet Öztürk"
PHONE = "+90 532 111 22 33"
EMAIL = "mehmet.ozturk@example.com"


def fp(value: str) -> str:
    """Fingerprint for messages: sha256:<first 10 hex>, never the value."""
    return "sha256:" + hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:10]


def tc_kimlik(rng: random.Random) -> str:
    """A random 11-digit number that passes both TC Kimlik check digits."""
    d = [rng.randint(1, 9)] + [rng.randint(0, 9) for _ in range(8)]
    d.append(((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10)
    d.append(sum(d) % 10)
    return "".join(map(str, d))


def tr_iban(rng: random.Random) -> str:
    """A random TR IBAN with valid ISO 13616 check digits (grouped by four)."""
    bban = "0006" + "1" + "".join(str(rng.randint(0, 9)) for _ in range(17))
    digits = "".join(str(int(ch, 36)) for ch in bban + "TR00")
    check = 98 - int(digits) % 97
    compact = f"TR{check:02d}{bban}"
    return " ".join(compact[i:i + 4] for i in range(0, len(compact), 4))


def covered(message: str, value: str, entities: Iterable[dict]) -> List[dict]:
    """Detected entities whose span overlaps ``value``'s position in ``message``."""
    start = message.find(value)
    if start < 0:
        return []
    end = start + len(value)
    out = []
    for ent in entities:
        s, e = ent.get("start"), ent.get("end")
        if isinstance(s, int) and isinstance(e, int) and s < end and e > start:
            out.append(ent)
    return out


# --------------------------------------------------------------------------- #
# Page-image checks (redaction geometry), used on the redacted renditions
# --------------------------------------------------------------------------- #
# A region counts as boxed when this share of its pixels is dark, and as changed
# (blurred or boxed) when this share differs clearly from the original.
DARK_LEVEL = 80
BOXED_SHARE = 0.7
CHANGED_LEVEL = 24
CHANGED_SHARE = 0.5


def render_page(pdf_bytes: bytes, index: int = 0, dpi: int = 100):
    """Page ``index`` of a PDF as a grayscale PIL image."""
    import io

    import fitz
    from PIL import Image

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        png = doc[index].get_pixmap(dpi=dpi).tobytes("png")
    return Image.open(io.BytesIO(png)).convert("L")


def value_boxes(pdf_bytes: bytes, value: str, index: int = 0) -> List[Tuple[float, ...]]:
    """Where ``value`` is printed on page ``index``, as normalized (x0, y0, x1, y1)."""
    import fitz

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        page = doc[index]
        width, height = page.rect.width, page.rect.height
        return [(r.x0 / width, r.y0 / height, r.x1 / width, r.y1 / height)
                for r in page.search_for(value)]


def _crop(image, nbox, inset: float = 0.15):
    """The pixels of a normalized box, shrunk by ``inset`` of its size on each side."""
    x0, y0, x1, y1 = nbox
    dx, dy = (x1 - x0) * inset, (y1 - y0) * inset
    w, h = image.size
    box = (int((x0 + dx) * w), int((y0 + dy) * h), int((x1 - dx) * w), int((y1 - dy) * h))
    if box[2] <= box[0] or box[3] <= box[1]:
        box = (int(x0 * w), int(y0 * h), max(int(x1 * w), int(x0 * w) + 1),
               max(int(y1 * h), int(y0 * h) + 1))
    return list(image.crop(box).getdata())


def dark_share(image, nbox) -> float:
    pixels = _crop(image, nbox)
    return sum(1 for p in pixels if p < DARK_LEVEL) / max(1, len(pixels))


def changed_share(before, after, nbox) -> float:
    """Share of the box's pixels that differ clearly between two renderings."""
    after = after.resize(before.size)
    a, b = _crop(before, nbox), _crop(after, nbox)
    return sum(1 for p, q in zip(a, b) if abs(p - q) > CHANGED_LEVEL) / max(1, len(a))


def is_boxed(image, nbox) -> bool:
    return dark_share(image, nbox) >= BOXED_SHARE


def median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
