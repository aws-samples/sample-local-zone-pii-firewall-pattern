# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""End-to-end test for the DOCUMENT path (``POST /upload``) on a live stack.

``tests/e2e/test_e2e.py`` covers the ``/chat`` path and probes the two Layer 1 models
in isolation. This file covers the other half of the product: uploading a document and
getting a redacted copy back. That path fans out further than ``/chat`` does — S3 for
the original and the redacted copy, pdfplumber word boxes, GLiNER, the Gemma-VL vision
second opinion, the reconcile step, then the box-drawing redactor — so it is worth
asserting on end to end rather than per component.

What is asserted
----------------
1. ``POST /upload`` accepts the PDF and returns a job id (202).
2. The job reaches ``complete`` within a bounded wait.
3. The detection summary names the PII types the fixture planted.
4. Redaction geometry is sane: at least one box per planted value, and no more boxes
   than words on the page (a runaway box count means the redactor blacked out the
   whole page, which "passes" a naive PII check while destroying the document).
5. The redacted PDF is retrievable and its text layer no longer carries the values.
6. Wall-clock timing is recorded for the upload and for processing.

Run
---
    python -m pip install -r tests/e2e/requirements-e2e.txt
    pytest tests/e2e/test_document_upload.py -v --profile <your-profile> --region eu-central-1

Only ``test_the_fixture_pdf_is_locatable_synthetic_pii`` runs without a deployment;
the rest upload through the public entry point over HTTPS, as a user does, with the
ALB certificate verified and pinned (tests/e2e/alb_tls.py).
"""
from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Tuple

import pytest

from e2e_support import fp, wait_budget

# Bounded wait for the job to finish. The vision tier is the long pole: one page costs
# ~9s (OCR about 3 s per page on the c7i.2xlarge, measured; vision ~9s warm; overlapped). The FIRST upload after a deploy also pays the model load,
# so the default allows many times the measured single-page cost. Override with
# E2E_UPLOAD_TIMEOUT_S, and raise it for multi-page documents -- pages are sequential.
_UPLOAD_TIMEOUT_S = float(os.environ.get("E2E_UPLOAD_TIMEOUT_S", "420"))
_POLL_INTERVAL_S = 3.0


def _post_upload(api, pdf_bytes: bytes) -> Tuple[object, float]:
    """POST the PDF to /upload; return the response and the elapsed seconds."""
    files = {"file": ("hasta_kayit_formu.pdf", pdf_bytes, "application/pdf")}
    started = time.monotonic()
    resp = api.post("/upload", files=files, timeout=120)
    return resp, time.monotonic() - started


def _poll_until_done(api, job_id: str) -> Tuple[Dict, float]:
    """Poll GET /upload/{job_id} until it leaves ``processing``.

    Returns the terminal payload and the seconds spent processing. A job that never
    settles fails with the last payload attached, because "still processing" and
    "silently wedged" look identical from the outside otherwise.
    """
    budget = wait_budget(_UPLOAD_TIMEOUT_S)
    deadline = time.monotonic() + budget
    started = time.monotonic()
    payload: Dict = {}
    while time.monotonic() < deadline:
        resp = api.get(f"/upload/{job_id}", timeout=30)
        assert resp.status_code == 200, (
            f"GET /upload/{job_id} returned {resp.status_code}: {resp.text[:300]}"
        )
        payload = resp.json()
        if payload.get("status") != "processing":
            return payload, time.monotonic() - started
        time.sleep(_POLL_INTERVAL_S)
    pytest.fail(
        f"upload job {job_id} still processing after {budget:.0f}s; "
        f"last status: {payload.get('status')!r}"
    )


def _summary_types(payload: Dict) -> List[str]:
    """Lowercased entity types from the job's pii_summary (a type -> count map)."""
    return [str(k).lower() for k in (payload.get("pii_summary") or {})]


def _matches(types: List[str], *needles: str) -> bool:
    """Tolerant membership check: GLiNER label spellings drift between versions."""
    return any(n in t for t in types for n in needles)


def _page_word_count(pdf_bytes: bytes) -> Optional[int]:
    """Words on page 1, used as the upper bound for a sane redaction box count."""
    try:
        import fitz
    except ImportError:
        return None
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        return len(doc[0].get_text("words"))


def _text_layer(pdf_bytes: bytes) -> Optional[str]:
    try:
        import fitz
    except ImportError:
        return None
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        return " ".join(page.get_text() for page in doc)


# =========================================================================== #
# Fixture integrity (runs without a deployment)
# =========================================================================== #
class TestUploadFixture:
    def test_the_fixture_pdf_is_locatable_synthetic_pii(self, turkish_pii_pdf):
        """Every planted value must be in the text layer, or the test proves nothing.

        If a value is missing here, a later assertion about it being redacted would
        pass for the wrong reason: the redactor never had it to find.
        """
        pdf_bytes, fields = turkish_pii_pdf
        assert pdf_bytes.startswith(b"%PDF-"), "fixture is not a PDF"

        text = _text_layer(pdf_bytes)
        if text is None:
            pytest.skip("PyMuPDF (fitz) is required to inspect the fixture text layer")
        flat = " ".join(text.split())
        missing = [fp(value) for _label, value, _etype in fields if value not in flat]
        assert not missing, f"fixture values absent from its own text layer: {missing}"

        # The TC Kimlik must be synthetic. The official algorithm requires digit 10 to
        # be ((sum of odd positions)*7 - (sum of even positions)) mod 10; a value that
        # satisfies it could collide with a real citizen's number in a public repo.
        tc = next(v for _l, v, t in fields if t == "TC_KIMLIK")
        digits = [int(c) for c in tc]
        assert digits[9] != ((sum(digits[0:9:2]) * 7) - sum(digits[1:8:2])) % 10, (
            f"fixture TC Kimlik {fp(tc)} satisfies the real check digit; use a synthetic one"
        )


# =========================================================================== #
# Full document pipeline (needs a live Backend)
# =========================================================================== #
@pytest.mark.document
@pytest.mark.slow
class TestDocumentUpload:
    def test_upload_redacts_turkish_pii(self, api, turkish_pii_pdf, record_property):
        pdf_bytes, fields = turkish_pii_pdf

        accepted, upload_s = _post_upload(api, pdf_bytes)
        assert accepted.status_code == 202, (
            f"POST /upload returned {accepted.status_code}: {accepted.text[:300]}"
        )
        job_id = accepted.json().get("job_id")
        assert job_id, f"no job_id in {accepted.text[:200]}"

        payload, process_s = _poll_until_done(api, job_id)
        record_property("upload_seconds", round(upload_s, 2))
        record_property("processing_seconds", round(process_s, 2))
        assert payload.get("status") == "complete", (
            f"job {job_id} ended as {payload.get('status')!r}: {payload.get('error')!r}"
        )

        # -- detection ----------------------------------------------------------
        types = _summary_types(payload)
        assert types, "job completed with an empty pii_summary"
        # Checked individually so a failure names the type that was missed rather than
        # just reporting that "some" PII was found.
        for needles in (
            ("name", "person"),
            ("kimlik", "national_id", "tc"),
            ("phone",),
            ("email",),
        ):
            assert _matches(types, *needles), (
                f"expected a {needles[0]} entity in the summary; got {types}"
            )

        # -- redaction geometry -------------------------------------------------
        boxes = payload.get("boxes_redacted")
        assert isinstance(boxes, int) and boxes >= 1, (
            f"PII was detected but nothing was redacted (boxes_redacted={boxes!r})"
        )
        # One box per planted value is the floor. Multi-word values (the name, the
        # address, the spaced IBAN) legitimately produce several word-tight boxes, so
        # this is a lower bound, not equality.
        assert boxes >= len(fields), (
            f"only {boxes} box(es) for {len(fields)} planted values; the redactor "
            f"likely failed to locate some. summary={payload.get('pii_summary')}"
        )
        words = _page_word_count(pdf_bytes)
        if words:
            assert boxes <= words, (
                f"boxes_redacted={boxes} exceeds the {words} words on the page — the "
                "redactor blacked out non-PII content"
            )
        assert payload.get("page_count") == 1, (
            f"expected a 1-page document, got page_count={payload.get('page_count')!r}"
        )

        # -- the redacted copy no longer carries the values ---------------------
        redacted = api.get(f"/upload/{job_id}/redacted", timeout=60)
        assert redacted.status_code == 200, (
            f"redacted download returned {redacted.status_code}: {redacted.text[:200]}"
        )
        out_text = _text_layer(redacted.content)
        if out_text is not None:
            flat = " ".join(out_text.split())
            leaked = [fp(v) for _l, v, _t in fields if v in flat]
            assert not leaked, f"redacted PDF still contains raw PII: {leaked}"
