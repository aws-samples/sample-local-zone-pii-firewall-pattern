# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""An unreadable page fails the upload; a readable page with no PII is published.

A page with no text layer, on which OCR read nothing and the vision model did not
run (or failed), is never published unredacted: ``redact_document`` raises
``PageUnverifiable`` for such a page and ``_process_upload`` fails the whole job with a clear reason. A page whose
text WAS read and simply contains no PII is not affected.
"""
from __future__ import annotations

import io
from types import SimpleNamespace

import pytest

import orchestrator.app as app_module
from upload_check_fakes import install_clean_bedrock
from rulesdb.client import RulesDBClient
from rulesdb.models import Action
from test_layer1_fail_closed import _RecordingStorage


def _text_layer_pdf() -> bytes:
    """A born-digital page with readable text and no personal data."""
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Clinic opening hours: Monday to Friday.")
    data = doc.tobytes()
    doc.close()
    return data


class _NoPii:
    configured = True

    def detect(self, text):
        return []

    def describe(self):
        return {"configured": True}


def _blank_png() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (400, 300), "white").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def upload(monkeypatch):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)
    rules = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", rules)
    monkeypatch.setattr(app_module, "layer1_rules",
                        app_module.Layer1RuleEngine(rules.load_layer1_rules))
    storage = _RecordingStorage()
    monkeypatch.setattr(app_module, "storage", storage)
    install_clean_bedrock(monkeypatch, app_module)
    monkeypatch.setattr(app_module, "job_store", app_module.JobStore())
    monkeypatch.setattr(app_module, "redaction_pipeline_store",
                        app_module.RedactionPipelineStore())
    monkeypatch.setattr(app_module, "session_store", None)
    monkeypatch.setattr(app_module, "detector", _NoPii())
    monkeypatch.setattr(app_module, "_build_region_verifier", lambda: None)
    state = SimpleNamespace(ocr=lambda _img: [], visual=None)
    monkeypatch.setattr(app_module, "_get_ocr_engine", lambda: state.ocr)
    monkeypatch.setattr(app_module, "_build_visual_detector", lambda: state.visual)

    def run(data, content_type, name):
        app_module.job_store.create("job-pages")
        app_module._process_upload("job-pages", data, name, content_type, "", "hybrid")
        return app_module.job_store.get("job-pages")

    return SimpleNamespace(run=run, storage=storage, rules=rules, state=state)


def _published(storage) -> bool:
    return any("/redacted/" in key for key in storage.keys)


def test_an_unreadable_page_with_no_vision_fails_the_job(upload):
    job = upload.run(_blank_png(), "image/png", "scan.png")
    assert job["status"] == "failed"
    assert "could not be checked for PII" in job["error"] and "page 1" in job["error"]
    assert not _published(upload.storage)
    assert not job.get("redacted_url") and not job.get("tokenized_text")
    rows = upload.rules.get_audit_log(limit=10)["rows"]
    assert any(r["action"] == Action.BLOCK and "could not examine" in r["reason"] for r in rows)


def test_an_unreadable_page_whose_vision_call_fails_fails_the_job(upload):
    def failing(_img, _pictures=None):
        raise RuntimeError("vision host down")

    upload.state.visual = failing
    job = upload.run(_blank_png(), "image/png", "scan.png")
    assert job["status"] == "failed"
    assert job["error"] == ("The document was not published: page 1 could not be checked "
                            "for PII. Upload a copy with selectable text or a clearer scan.")
    assert not _published(upload.storage)


def test_an_unreadable_page_that_vision_examined_is_published(upload):
    upload.state.visual = lambda _img, _pictures=None: []
    job = upload.run(_blank_png(), "image/png", "photo.png")
    assert job["status"] == "complete", job.get("error")
    assert _published(upload.storage)


def test_a_readable_page_with_no_pii_is_published_normally(upload):
    job = upload.run(_text_layer_pdf(), "application/pdf", "letter.pdf")
    assert job["status"] == "complete", job.get("error")
    assert job["pii_summary"] == {}
    assert _published(upload.storage)
