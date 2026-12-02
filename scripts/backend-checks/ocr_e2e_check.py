#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""End-to-end check of the Tier 2 OCR hop, run ON THE BACKEND.

scripts/deploy.py ships this file (and check_common.py next to it) to the Backend over
SSM and runs it in step 11c, after step 11b wrote OCR_SERVICE_URL. Like
gliner_e2e_check.py it loads /etc/pii-firewall.env the way systemd does and mints the
M2M access token HERE from the client secret the Backend fetches with its own role
(Cognito) or Vault login (Keycloak); nothing secret travels in the SSM command.

The sample page is generated here, at deploy time: a white PNG with a fixed,
synthetic Turkish name and phone number. Checks, all required:

1. ``POST $OCR_SERVICE_URL/ocr`` WITHOUT a token is refused (401/302), so the OCR
   service is not reachable anonymously.
2. The same request with a token for ANOTHER scope (pii-firewall/vault, which the
   Backend's client also holds) is refused: /ocr takes only the inference scope.
3. With the Backend's inference-scope token the response is 200 and holds both words
   of the name and every digit of the phone number, each word with a pixel box
   inside the image.
4. The app's own client (``redactor.remote_ocr.RemoteOcrEngine``) returns the same
   words, and the redactor's ``_words_from_ocr`` turns them into page words. The
   client reads the page CLIENT_READS times in a row, so the service answers
   consecutive requests (each on a new connection), not only the first.

Output is one line, ``OCR_E2E=PASS ...`` or ``OCR_E2E=FAIL reason=...``, with counts,
HTTP codes and latencies only. Exit status is 0 only on PASS.
"""
from __future__ import annotations

import io
import os
import sys
import time

from check_common import prepare_backend, run_check


# Synthetic: no real person or number.
SAMPLE_NAME = ("Ahmet", "Kaya")
SAMPLE_PHONE = "0532 418 27 63"
# The first page after a service restart may still be warming up.
RAW_TIMEOUT = 120.0
CLIENT_READS = 2
# What reading an /ocr body can raise: not JSON (ValueError, also a bbox value that
# is not a number), not an object or a list of objects (TypeError), a missing
# "words", "text" or "bbox" key (KeyError).
_BODY_ERRORS = (ValueError, TypeError, KeyError)
_FONT_CANDIDATES = (
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
)


def fail(reason: str) -> int:
    print(f"OCR_E2E=FAIL reason={reason}")
    return 1


def sample_page():
    """A 1400x420 white page with the name and phone line, as a PIL image."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1400, 420), "white")
    draw = ImageDraw.Draw(image)
    font = None
    for path in _FONT_CANDIDATES:
        if os.path.isfile(path):
            font = ImageFont.truetype(path, 48)
            break
    if font is None:
        font = ImageFont.load_default(size=48)
    draw.text((80, 90), f"Hasta: {' '.join(SAMPLE_NAME)}", fill="black", font=font)
    draw.text((80, 240), f"Telefon: {SAMPLE_PHONE}", fill="black", font=font)
    return image


def png_bytes(image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _found(texts_and_boxes, width: int, height: int) -> str:
    """'' when the name words and phone digits are present with boxes, else why not."""
    def boxed(box) -> bool:
        x0, y0, x1, y1 = box
        return 0 <= x0 < x1 <= width + 1 and 0 <= y0 < y1 <= height + 1

    words = [(str(t).strip(".,:;").casefold(), box) for t, box in texts_and_boxes]
    for part in SAMPLE_NAME:
        if not any(w == part.casefold() and boxed(b) for w, b in words):
            return f"name word {len(part)} chars not read with a box"
    want = "".join(ch for ch in SAMPLE_PHONE if ch.isdigit())
    digit_words = [(w, b) for w, b in words if any(ch.isdigit() for ch in w)]
    digits = "".join(ch for w, _ in digit_words for ch in w if ch.isdigit())
    if want not in digits:
        return "phone digits not read"
    if not all(boxed(b) for _, b in digit_words):
        return "a phone word has no box inside the image"
    return ""


def main() -> int:
    problem = prepare_backend()
    if problem:
        return fail(problem)
    base = (os.environ.get("OCR_SERVICE_URL") or "").strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        return fail("OCR_SERVICE_URL is unset or not http(s) in /etc/pii-firewall.env")
    try:
        import requests

        from orchestrator.cognito_m2m import (SCOPE_INFERENCE, SCOPE_VAULT, M2MTokenError,
                                              get_token)
        from redactor.redact import OcrUnavailable, _words_from_ocr
        from redactor.remote_ocr import RemoteOcrEngine
    except ImportError as exc:
        return fail(f"cannot import the Backend app modules ({type(exc).__name__})")

    url = f"{base}/ocr"
    image = sample_page()
    data = png_bytes(image)

    # 1. no token
    try:
        anon = requests.post(url, data=data, headers={"Content-Type": "image/png"},
                             timeout=30, allow_redirects=False)
    except requests.RequestException as exc:
        return fail(f"POST /ocr without a token failed to connect ({type(exc).__name__})")
    if anon.status_code not in (302, 401):
        return fail(f"POST /ocr without a token returned HTTP {anon.status_code}")

    def bearer(scope: str) -> str:
        token = get_token(scope)
        return token.replace("\r", "").replace("\n", "").replace("\x00", "").strip()

    # 2. a valid token for the wrong scope
    try:
        other_header = f"Bearer {bearer(SCOPE_VAULT)}"
    except M2MTokenError as exc:
        return fail(f"no M2M token for the vault scope ({type(exc).__name__})")
    try:
        wrong = requests.post(url, data=data, timeout=30, allow_redirects=False,
                              headers={"Content-Type": "image/png",
                                       "Authorization": other_header})
    except requests.RequestException as exc:
        return fail(f"POST /ocr with the vault-scope token failed to connect ({type(exc).__name__})")
    if wrong.status_code not in (302, 401):
        return fail(f"POST /ocr with the vault-scope token returned HTTP {wrong.status_code}")

    # 3. the Backend's inference token
    try:
        header = f"Bearer {bearer(SCOPE_INFERENCE)}"
    except M2MTokenError as exc:
        return fail(f"no M2M token for the inference scope ({type(exc).__name__})")
    started = time.monotonic()
    try:
        resp = requests.post(url, data=data, timeout=RAW_TIMEOUT, allow_redirects=False,
                             headers={"Content-Type": "image/png", "Authorization": header})
    except requests.RequestException as exc:
        return fail(f"POST /ocr failed ({type(exc).__name__})")
    raw_ms = int((time.monotonic() - started) * 1000)
    if resp.status_code != 200:
        return fail(f"POST /ocr returned HTTP {resp.status_code}")
    try:
        words = resp.json()["words"]
        pairs = [(w["text"], tuple(float(v) for v in w["bbox"])) for w in words]
        service_ms = resp.json().get("elapsed_ms")
    except _BODY_ERRORS:
        return fail("POST /ocr body is not {words: [{text, bbox}, ...]}")
    why = _found(pairs, image.width, image.height)
    if why:
        return fail(f"raw /ocr read {len(pairs)} word(s): {why}")

    # 4. the app's own client and the redactor's word builder
    try:
        engine = RemoteOcrEngine(base, token_provider=lambda: get_token(SCOPE_INFERENCE),
                                 timeout=RAW_TIMEOUT)
    except (ValueError, TypeError) as exc:  # OcrConfigError is a ValueError
        return fail(f"RemoteOcrEngine could not be built ({type(exc).__name__})")
    client_ms = []
    for attempt in range(1, CLIENT_READS + 1):
        started = time.monotonic()
        try:
            fragments = engine(image)
        except (OcrUnavailable, OSError, ValueError) as exc:
            return fail(f"RemoteOcrEngine failed on read {attempt}/{CLIENT_READS} "
                        f"({type(exc).__name__})")
        client_ms.append(int((time.monotonic() - started) * 1000))
        page_words, _ = _words_from_ocr(fragments)
        why = _found([(w.text, w.bbox) for w in page_words], image.width, image.height)
        if why:
            return fail(f"RemoteOcrEngine read {len(page_words)} word(s) on read "
                        f"{attempt}/{CLIENT_READS}: {why}")

    print(f"OCR_E2E=PASS words={len(pairs)} raw_ms={raw_ms} service_ms={service_ms} "
          f"client_ms={client_ms[0]} no_token=HTTP{anon.status_code} "
          f"wrong_scope=HTTP{wrong.status_code} "
          f"client_reads={len(client_ms)} client_ms_all={'/'.join(map(str, client_ms))}")
    return 0


if __name__ == "__main__":
    sys.exit(run_check(main, fail))
