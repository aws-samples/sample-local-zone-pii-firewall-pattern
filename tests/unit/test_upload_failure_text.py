# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""A failed upload carries a fixed message and no output, never the error's text.

Each failure branch of ``_process_upload`` is driven by an error whose message is a
marker string. The job must end ``failed`` with that branch's fixed message and with
every output field cleared, and the marker must appear nowhere: not in the job record,
the status response, the audit rows or the captured logs.
"""
from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import orchestrator.app as app_module
from upload_check_fakes import install_clean_bedrock
from orchestrator.gliner_detector import DetectionUnavailable
from redactor.redact import PageLeakSuspected, PageUnverifiable
from rulesdb.client import RulesDBClient

MARKER = "MARKER-7f3c-ali.yilmaz@example.com-s3://amzn-s3-demo-bucket/key"

# Output fields a complete job carries; set up front so the test sees them cleared.
_PREFILLED = {
    "original_url": "s3://amzn-s3-demo-bucket/orig", "redacted_url": "https://example.invalid/red",
    "redacted_key": "red/doc.pdf", "redacted_content_type": "application/pdf",
    "tokenized_text": "<PII:NAME:0123456789abcdef>", "pii_summary": {"NAME": 1},
    "pii_confidence": {"NAME": 0.9}, "page_count": 1, "boxes_redacted": 1,
    "page_boxes": [{"box": [[1.0, 1.0, 2.0, 2.0]], "blur": []}], "rescans": [],
}


class _ConfiguredDetector:
    configured = True

    def detect(self, text):
        return []


@pytest.fixture
def upload(monkeypatch, caplog):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    rules = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", rules)
    monkeypatch.setattr(app_module, "storage", SimpleNamespace(
        put_bytes=lambda key, *a, **k: key, s3_uri=lambda k: "s3://amzn-s3-demo-bucket/" + k,
        presigned_url=lambda k, expires=3600: "https://example.invalid/" + k,
    ))
    install_clean_bedrock(monkeypatch, app_module)
    monkeypatch.setattr(app_module, "job_store", app_module.JobStore())
    monkeypatch.setattr(app_module, "_get_ocr_engine", lambda: None)
    monkeypatch.setattr(app_module, "_build_visual_detector", lambda: None)
    monkeypatch.setattr(app_module, "_build_region_verifier", lambda: None)
    monkeypatch.setattr(app_module, "_vision_safety_check_enabled", lambda: False)
    monkeypatch.setattr(app_module, "detector", _ConfiguredDetector())
    import redactor.redact as redact_mod

    def run(error):
        def failing(*_a, **_k):
            raise error

        monkeypatch.setattr(redact_mod, "redact_document", failing)
        app_module.job_store.create("job-1", **_PREFILLED)
        caplog.clear()
        with caplog.at_level(logging.DEBUG):
            try:
                app_module._process_upload("job-1", b"%PDF-1.4", "d.pdf",
                                           "application/pdf", "sess", "ocr_only")
            except AttributeError:
                pass  # an unlisted type propagates after the job is marked failed
        job = app_module.job_store.get("job-1")
        status = TestClient(app_module.app).get("/upload/job-1")
        return SimpleNamespace(job=job, status=status, rules=rules, logs=caplog.text)

    return run


@pytest.mark.parametrize("error,message", [
    (DetectionUnavailable(MARKER),
     "PII detection is unavailable; the document was not redacted and nothing was "
     "published."),
    (PageLeakSuspected(1, MARKER, types=["NAME"]),
     "The document was not published: the vision safety check did not clear page 2. "
     "An admin can review it in the review queue."),
    (PageUnverifiable(2, MARKER),
     "The document was not published: page 3 could not be checked for PII. Upload a "
     "copy with selectable text or a clearer scan."),
    (OSError(MARKER), "Upload processing failed; nothing was published."),
    (AttributeError(MARKER), "Upload processing failed; nothing was published."),
], ids=["detection", "leak", "unverifiable", "listed-error", "unlisted-error"])
def test_every_failure_branch_reports_a_fixed_message_and_no_output(upload, error, message):
    out = upload(error)
    assert out.job["status"] == "failed"
    assert out.job["error"] == message
    for field in _PREFILLED:
        assert out.job[field] is None, field
    assert out.status.status_code == 200
    body = out.status.json()
    assert body["status"] == "failed" and body["error"] == message
    assert body["redacted_url"] is None and body["tokenized_text"] is None
    audit = json.dumps(out.rules.get_audit_log(limit=50))
    for where in (json.dumps(out.job), out.status.text, audit, out.logs):
        assert MARKER not in where
        assert "ali.yilmaz" not in where


def test_the_audit_row_and_log_name_the_error_class_and_page(upload):
    out = upload(PageUnverifiable(2, MARKER))
    rows = out.rules.get_audit_log(limit=50)["rows"]
    assert any("page 3" in (r["reason"] or "") and "PageUnverifiable" in (r["reason"] or "")
               for r in rows)
    assert "PageUnverifiable" in out.logs
