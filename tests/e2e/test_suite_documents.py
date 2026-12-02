# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""E2E: documents through ``POST /upload`` on a deployed stack.

The uploads go through the public entry point over HTTPS from the operator machine.
The per-page OCR time is checked in test_suite_vision_ocr.py.

* every ``static/samples/*.pdf`` uploads and comes back redacted (submitted together,
  then polled, to keep the run short);
* a scanned page (a sample rasterized here into an image-only PDF) goes through the
  OCR service on the PII-Detection host and is redacted, not reported unverifiable;
* two scanned uploads in a row both succeed;
* an upload whose tokenized text still holds an e-mail address (Layer 1 set to Ignore
  for EMAIL through the admin API) fails at Layer 2 with an ``L2`` ``UPLOAD`` review
  item. The page-image check (Layer 3) is covered by unit tests only: no shipped
  synthetic sample makes the model refuse a redacted page deterministically.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict

import pytest
from fpdf import FPDF

from e2e_support import EMAIL, fp, wait_budget

pytestmark = [pytest.mark.e2e, pytest.mark.document]

SAMPLES = sorted((Path(__file__).resolve().parents[2] / "static" / "samples").glob("*.pdf"))
UPLOAD_TIMEOUT_S = float(os.environ.get("E2E_UPLOAD_TIMEOUT_S", "420"))


def _submit(api, name: str, data: bytes) -> str:
    resp = api.post("/upload", files={"file": (name, data, "application/pdf")}, timeout=120)
    assert resp.status_code == 202, f"POST /upload ({name}) returned {resp.status_code}"
    return resp.json()["job_id"]


def _wait(api, job_ids: Dict[str, str]) -> Dict[str, dict]:
    """Poll every job until none is processing (or the timeout)."""
    pending, done = dict(job_ids), {}
    budget = wait_budget(UPLOAD_TIMEOUT_S)
    deadline = time.monotonic() + budget
    while pending and time.monotonic() < deadline:
        for name, job in list(pending.items()):
            payload = api.get(f"/upload/{job}", timeout=30).json()
            if payload.get("status") != "processing":
                done[name] = payload
                del pending[name]
        if pending:
            time.sleep(3)
    assert not pending, f"still processing after {budget:.0f}s: {sorted(pending)}"
    return done


def _assert_redacted(api, name: str, job: str, payload: dict) -> None:
    assert payload.get("status") == "complete", \
        f"{name}: ended {payload.get('status')!r} ({payload.get('error')!r})"
    assert payload.get("pii_summary"), f"{name}: nothing detected"
    assert (payload.get("boxes_redacted") or 0) >= 1, f"{name}: nothing redacted"
    out = api.get(f"/upload/{job}/redacted", timeout=60)
    assert out.status_code == 200 and out.content.startswith(b"%PDF-"), \
        f"{name}: redacted download returned {out.status_code}"


def _scanned(pdf: bytes) -> bytes:
    """The first page as an image-only PDF (no text layer)."""
    fitz = pytest.importorskip("fitz")
    with fitz.open(stream=pdf, filetype="pdf") as src:
        page = src[0]
        png = page.get_pixmap(dpi=150).tobytes("png")
        out = fitz.open()
        new = out.new_page(width=page.rect.width, height=page.rect.height)
        new.insert_image(new.rect, stream=png)
        data = out.tobytes()
        out.close()
    with fitz.open(stream=data, filetype="pdf") as check:
        assert not check[0].get_text().strip(), "the rasterized page still has a text layer"
    return data


class TestDocuments:
    def test_every_sample_pdf_comes_back_redacted(self, api):
        assert SAMPLES, "no static/samples/*.pdf found"
        jobs = {p.name: _submit(api, p.name, p.read_bytes()) for p in SAMPLES}
        results = _wait(api, jobs)
        for name, job in jobs.items():
            _assert_redacted(api, name, job, results[name])

    def test_two_scanned_uploads_in_a_row_are_both_redacted(self, api):
        scanned = _scanned(SAMPLES[0].read_bytes())
        for attempt in ("first", "second"):
            job = _submit(api, f"scanned-{attempt}.pdf", scanned)
            payload = _wait(api, {attempt: job})[attempt]
            _assert_redacted(api, f"scanned ({attempt})", job, payload)


def _text_pdf(lines) -> bytes:
    pdf = FPDF(format="A4", unit="mm")
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    for line in lines:
        pdf.cell(0, 10, line, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


class TestUploadLayers:
    def test_an_email_left_by_layer1_fails_the_upload_at_layer2(self, api, policies):
        policies.set("EMAIL", "IGNORE")
        data = _text_pdf(["Iletisim formu", f"E-posta: {EMAIL}"])
        job = _submit(api, "iletisim.pdf", data)
        payload = _wait(api, {"email": job})["email"]
        assert payload.get("status") == "failed", \
            f"expected a Layer 2 failure, got {payload.get('status')!r}"
        assert "Layer 2" in (payload.get("error") or ""), payload.get("error")
        assert not payload.get("redacted_url") and not payload.get("tokenized_text")
        items = api.get("/admin/review-queue", params={"status": "pending"}).json()["items"]
        mine = [i for i in items if f"Upload {job}," in (i.get("context_excerpt") or "")]
        assert any(i.get("layer") == "L2" and i.get("source") == "UPLOAD"
                   and i.get("entity_type") == "EMAIL" for i in mine), \
            f"items: {[(i.get('layer'), i.get('source'), i.get('entity_type')) for i in mine]}"
        assert all(EMAIL not in (i.get("context_excerpt") or "") for i in mine), fp(EMAIL)
        for item in mine:
            api.post(f"/admin/review-queue/{item['id']}/dismiss")
