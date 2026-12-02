# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""E2E: OCR speed and coverage on scanned pages, and the vision tier.

* **OCR speed and coverage.** Every ``static/samples/*.pdf`` is rasterized to an
  image-only PDF and uploaded, one after the other (the OCR service serves one page
  at a time, so parallel uploads would measure queueing). Each page must come back
  redacted (not unverifiable), every known synthetic value on it must sit under a
  redaction box (located with the original's text layer, compared by count), and
  the median OCR time per page, read from the Backend's ``Remote OCR: ... in <n> ms``
  log lines, must be at or below E2E_OCR_MAX_MS_PER_PAGE (default 5000). The vision
  time per page (``Page <n>: picture classification ran in <s>s``) is reported. Both
  are read on the Backend through SSM Run Command.
* **Vision tier.** The Backend runs with vision enabled, and the VL host's middleware
  lists the configured model on ``/v1/models``. Faces and signatures are redacted in
  their regions, using only images listed in tests/fixtures/vision/manifest.json
  (openly licensed, no real private individual, source and licence recorded). While
  that manifest lists no image the test skips and says why.
* **Fails closed.** With the Backend's vision endpoint pointed at a closed port, a
  page only vision can examine (an image with no text), and a page with readable
  text plus an embedded photo-sized image, both fail as unverifiable and no redacted
  rendition is published. The Backend's env file is restored afterwards.

Uploads go through the public entry point over HTTPS from the operator machine. The
per-page times, the Backend's vision configuration, the VL host's model list and the
fail-closed fixture are read or changed on the hosts through SSM Run Command.

Values are synthetic (scripts/generate_samples.py) and messages show types and
counts, never values.
"""
from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

from e2e_support import (
    changed_share, dark_share, is_boxed, median, render_page, value_boxes, wait_budget,
)
from host_checks import require_pass

pytestmark = [pytest.mark.e2e, pytest.mark.document]

REPO = Path(__file__).resolve().parents[2]
SAMPLES = REPO / "static" / "samples"
VISION_FIXTURES = REPO / "tests" / "fixtures" / "vision"
OCR_MAX_MS = float(os.environ.get("E2E_OCR_MAX_MS_PER_PAGE", "5000"))
UPLOAD_TIMEOUT_S = float(os.environ.get("E2E_UPLOAD_TIMEOUT_S", "420"))

# The synthetic PII printed on each sample (scripts/generate_samples.py), by type.
# Only types whose default policy redacts them on a page are listed.
KNOWN_VALUES: Dict[str, List[Tuple[str, str]]] = {
    "telecom_subscriber.pdf": [
        ("NAME", "Mehmet Öztürk"), ("TC_KIMLIK", "12345678950"),
        ("PHONE", "+90 532 111 2233"), ("EMAIL", "mehmet.ozturk@example.com.tr")],
    "telecom_billing.pdf": [
        ("NAME", "Hüseyin Çelik"), ("PHONE", "+90 533 210 4488"),
        ("EMAIL", "huseyin.celik@example.com"), ("IBAN", "TR33 0006 1005 1978 6457 8413 26"),
        ("CREDIT_CARD", "4508 3412 7856 9012")],
    "healthcare_patient.pdf": [
        ("NAME", "Ayşe Yılmaz"), ("TC_KIMLIK", "98765432150"), ("NAME", "Ahmet Kaya")],
    "healthcare_lab.pdf": [
        ("NAME", "Emine Şahin"), ("TC_KIMLIK", "34567890170"), ("NAME", "Murat Yıldız"),
        ("EMAIL", "dr.yildiz@hastane.example.com.tr")],
    "education_student.pdf": [
        ("NAME", "Ali Demir"), ("TC_KIMLIK", "45678901280"),
        ("EMAIL", "ali.demir@okul.example.com.tr"), ("NAME", "Fatma Demir"),
        ("PHONE", "+90 212 444 5566")],
    "education_transcript.pdf": [
        ("NAME", "Zeynep Kaya"), ("TC_KIMLIK", "78901234510"),
        ("EMAIL", "dogrulama@universite.example.com.tr")],
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _scanned(pdf: bytes, dpi: int = 150) -> bytes:
    """Page 1 as an image-only PDF of the same page size."""
    import fitz

    with fitz.open(stream=pdf, filetype="pdf") as src:
        page = src[0]
        png = page.get_pixmap(dpi=dpi).tobytes("png")
        out = fitz.open()
        new = out.new_page(width=page.rect.width, height=page.rect.height)
        new.insert_image(new.rect, stream=png)
        data = out.tobytes()
        out.close()
    return data


def _image_pdf(png: bytes, width: float, height: float) -> bytes:
    import fitz

    out = fitz.open()
    page = out.new_page(width=width, height=height)
    page.insert_image(page.rect, stream=png)
    data = out.tobytes()
    out.close()
    return data


def _upload(api, name: str, data: bytes) -> Tuple[str, dict]:
    resp = api.post("/upload", files={"file": (name, data, "application/pdf")}, timeout=120)
    assert resp.status_code == 202, f"POST /upload ({name}) returned {resp.status_code}"
    job = resp.json()["job_id"]
    budget = wait_budget(UPLOAD_TIMEOUT_S)
    deadline = time.monotonic() + budget
    while time.monotonic() < deadline:
        payload = api.get(f"/upload/{job}", timeout=30).json()
        if payload.get("status") != "processing":
            return job, payload
        time.sleep(3)
    pytest.fail(f"{name}: still processing after {budget:.0f}s", pytrace=False)


def _redacted(api, name: str, job: str) -> bytes:
    resp = api.get(f"/upload/{job}/redacted", timeout=60)
    assert resp.status_code == 200 and resp.content.startswith(b"%PDF-"), \
        f"{name}: redacted download returned {resp.status_code}"
    return resp.content


def _numbers(field: str) -> List[float]:
    """``1,2,3`` (a host check field) -> [1.0, 2.0, 3.0]; ``-`` -> []."""
    return [float(x) for x in (field or "").split(",") if x not in ("", "-")]


# --------------------------------------------------------------------------- #
# Offline: the page checks themselves (no deployment needed)
# --------------------------------------------------------------------------- #
class TestPageChecks:
    def test_every_known_value_is_printed_on_its_sample(self):
        for name, values in KNOWN_VALUES.items():
            pdf = (SAMPLES / name).read_bytes()
            absent = [etype for etype, value in values if not value_boxes(pdf, value)]
            assert not absent, f"{name}: {len(absent)} known value(s) not on the page {absent}"

    def test_a_boxed_value_counts_as_caught_and_plain_text_does_not(self):
        fitz = pytest.importorskip("fitz")
        pdf = (SAMPLES / "telecom_billing.pdf").read_bytes()
        (nbox,) = value_boxes(pdf, "4508 3412 7856 9012")
        assert not is_boxed(render_page(pdf), nbox)
        with fitz.open(stream=pdf, filetype="pdf") as doc:
            page = doc[0]
            w, h = page.rect.width, page.rect.height
            page.draw_rect(fitz.Rect(nbox[0] * w - 2, nbox[1] * h - 2, nbox[2] * w + 2,
                                     nbox[3] * h + 2), color=(0, 0, 0), fill=(0, 0, 0))
            boxed = doc.tobytes()
        assert is_boxed(render_page(boxed), nbox)
        assert changed_share(render_page(pdf), render_page(boxed), nbox) > 0.5
        assert dark_share(render_page(_scanned(boxed)), nbox) >= 0.7, \
            "the check holds on the rasterized rendition too"


# --------------------------------------------------------------------------- #
# OCR speed and coverage
# --------------------------------------------------------------------------- #
class TestScannedSamples:
    def test_every_scanned_sample_is_fast_redacted_and_complete(self, api, host_request,
                                                               record_property):
        """One upload per sample (rasterized, through the ALB), then the Backend
        journal (read on the Backend through SSM Run Command) for the per-page times."""
        since = int(time.time()) - 60
        pages, misses = 0, []
        for name, values in KNOWN_VALUES.items():
            original = (SAMPLES / name).read_bytes()
            job, payload = _upload(api, f"scanned-{name}", _scanned(original))
            assert payload.get("status") == "complete", \
                f"{name}: ended {payload.get('status')!r} ({payload.get('error')!r})"
            assert (payload.get("boxes_redacted") or 0) >= 1, f"{name}: nothing redacted"
            pages += int(payload.get("page_count") or 1)
            redacted = render_page(_redacted(api, name, job))
            for etype, value in values:
                if not all(is_boxed(redacted, box) for box in value_boxes(original, value)):
                    misses.append(f"{name}:{etype}")
        total = sum(len(v) for v in KNOWN_VALUES.values())
        assert not misses, f"{len(misses)} of {total} known values not covered: {misses}"

        times = require_pass(host_request("journal_times", since=since, timeout=180))
        ocr_ms, vision_s = _numbers(times.get("ocr_ms")), _numbers(times.get("vision_s"))
        if ocr_ms:
            record_property("ocr_ms_per_page_median", median(ocr_ms))
        if vision_s:
            record_property("vision_s_per_page_median", median(vision_s))
        print(f"[e2e] {pages} scanned page(s): OCR median "
              f"{median(ocr_ms) if ocr_ms else 0:.0f} ms, vision median "
              f"{median(vision_s) if vision_s else 0:.1f} s, {total} known values covered")
        assert len(ocr_ms) >= pages, f"{len(ocr_ms)} OCR call(s) logged for {pages} page(s)"
        assert median(ocr_ms) <= OCR_MAX_MS, \
            f"median OCR time {median(ocr_ms):.0f} ms per page is above {OCR_MAX_MS:.0f} ms"


# --------------------------------------------------------------------------- #
# Vision tier
# --------------------------------------------------------------------------- #
@pytest.mark.gemma
class TestVisionTier:
    def test_the_backend_runs_with_vision_and_the_vl_host_serves_its_model(
            self, host_result):
        fields = require_pass(host_result("backend.vision", "vision"))
        assert fields.get("vision_enabled") == "1", "the Backend did not start with vision enabled"
        assert fields.get("vision_served") == "1", \
            f"the configured model is not served ({fields.get('vision_models')} model(s) listed)"

    def test_faces_and_signatures_are_redacted_in_their_regions(self, api, policies):
        manifest = VISION_FIXTURES / "manifest.json"
        images = (json.loads(manifest.read_text(encoding="utf-8")).get("images", [])
                  if manifest.is_file() else [])
        if not images:
            pytest.skip("tests/fixtures/vision/manifest.json lists no openly licensed "
                        "face or signature image (see the README there); images of real "
                        "private individuals are not used.")
        from PIL import Image

        actions = {etype: (row.get("image_action") or "").upper()
                   for etype, row in policies.current().items()}
        problems = []
        for item in images:
            for field in ("file", "source", "licence", "regions"):
                assert item.get(field), f"manifest entry without {field}: {item.get('file')}"
            png = (VISION_FIXTURES / item["file"]).read_bytes()
            width, height = Image.open(io.BytesIO(png)).size
            pdf = _image_pdf(png, 595.0, 595.0 * height / width)
            job, payload = _upload(api, item["file"], pdf)
            assert payload.get("status") == "complete", \
                f"{item['file']}: ended {payload.get('status')!r}"
            assert (payload.get("pages_vision_scanned") or 0) >= 1, \
                f"{item['file']}: vision did not look at the page"
            before, after = render_page(pdf), render_page(_redacted(api, item["file"], job))
            for region in item["regions"]:
                action = actions.get(region["type"], "BLUR")
                box = tuple(region["box"])
                if action == "IGNORE":
                    continue
                ok = (is_boxed(after, box) if action == "BOX"
                      else changed_share(before, after, box) >= 0.5)
                if not ok:
                    problems.append(f"{item['file']}:{region['type']}({action})")
        assert not problems, f"regions not redacted: {problems}"


# --------------------------------------------------------------------------- #
# Fail closed without the vision tier
# --------------------------------------------------------------------------- #
def _picture_without_text() -> bytes:
    """A page only vision can examine: shapes and shading, no characters."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (1240, 1754), (236, 236, 230))
    draw = ImageDraw.Draw(image)
    for i in range(0, 1754, 6):
        shade = 200 + (i * 40) // 1754
        draw.line([(0, i), (1240, i)], fill=(shade, shade - 10, shade - 20))
    draw.ellipse([420, 380, 820, 860], fill=(214, 180, 150), outline=(90, 60, 40), width=6)
    draw.rectangle([300, 900, 940, 1500], fill=(70, 90, 140))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return _image_pdf(buffer.getvalue(), 595.0, 842.0)


def _text_with_photo() -> bytes:
    """Readable synthetic text plus an embedded photo-sized image (a generated
    pattern, not a person): the vision gate sends this page to the model."""
    import fitz
    from PIL import Image

    photo = Image.new("RGB", (240, 300), (200, 170, 140))
    for x in range(0, 240, 4):
        for y in range(0, 300, 4):
            photo.putpixel((x, y), ((x * 3) % 255, (y * 2) % 255, 120))
    buffer = io.BytesIO()
    photo.save(buffer, format="PNG")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Hasta: Mehmet Öztürk", fontsize=14, fontname="helv")
    page.insert_text((72, 130), "Randevu saati 14:30", fontsize=14, fontname="helv")
    page.insert_image(fitz.Rect(350, 80, 470, 230), stream=buffer.getvalue())
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture(scope="class")
def vision_unreachable(host_request):
    """Point the Backend's vision endpoint at a closed local port for this class.

    The switch and the restore run on the Backend through SSM Run Command
    (scripts/host/e2e-check.sh vision_off / vision_restore). The switch first puts
    back a copy an interrupted earlier run left, and scripts/e2e.sh restores the env
    file at exit (EXIT, INT and TERM) if this fixture's restore did not run.
    """
    switched = host_request("vision_off", timeout=300)
    try:
        assert switched.passed, f"could not point the Backend at a closed port: " \
                                f"{switched.describe()}"
        yield
    finally:
        restored = host_request("vision_restore", timeout=300)
        assert restored.passed, f"restoring the Backend env file did not finish: " \
                                f"{restored.describe()}"


@pytest.mark.gemma
class TestVisionFailsClosed:
    def test_a_page_only_vision_can_check_fails_as_unverifiable(self, api,
                                                                vision_unreachable):
        job, payload = _upload(api, "picture-without-text.pdf", _picture_without_text())
        assert payload.get("status") == "failed", \
            f"the job ended {payload.get('status')!r} with the vision tier unreachable"
        assert "not published" in (payload.get("error") or ""), payload.get("error")
        assert not payload.get("redacted_url")
        resp = api.get(f"/upload/{job}/redacted", timeout=60)
        assert resp.status_code != 200, "a rendition was published for an unchecked page"

    def test_readable_text_with_a_photo_fails_as_unverifiable(self, api, vision_unreachable):
        """The page has text the text path can read and redact, but its embedded
        photo-sized image needs the vision model: with the VL host unreachable it is
        not published with text-only redaction."""
        job, payload = _upload(api, "text-with-photo.pdf", _text_with_photo())
        assert payload.get("status") == "failed", \
            f"the job ended {payload.get('status')!r} with the vision tier unreachable"
        error = payload.get("error") or ""
        # The user-facing message is fixed text: it names the page, never the
        # underlying vision or network error.
        assert "not published" in error and "could not be checked for PII" in error, error
        for leaked in ("Traceback", "Connection", "Timeout", "http://", "https://",
                       "vision model call failed"):
            assert leaked not in error, f"error text leaked into the job status: {error!r}"
        assert not payload.get("redacted_url")
        resp = api.get(f"/upload/{job}/redacted", timeout=60)
        assert resp.status_code != 200, "a text-only redaction was published"
