# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""An error of a type no handler lists still ends every request path closed.

app.py catches only the concrete error types each call can raise (DB_ERRORS, the AWS
SDK errors, PyJWT errors, ...). These tests raise ``AttributeError``, which none of
those tuples lists, from inside each path and check the outcome:

* ``/chat``: an error response, Bedrock is never called and no turn is stored;
* the upload job: it ends ``failed`` and publishes no rendition and no text, also
  when the error comes after the job was marked complete;
* ``/upload/{job_id}/redacted`` and ``/upload/{job_id}/rescan``: an error response,
  nothing is served and the job is left as it was.
"""
from __future__ import annotations

import secrets
import uuid
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import orchestrator.app as app_module
from upload_check_fakes import install_clean_bedrock
from gliner_test_support import make_detector
from orchestrator.tokenizer import PIITokenizer
from rulesdb.client import RulesDBClient
from sessionsdb import SessionStore
from sessionsdb.client import _MemorySessionsBackend

SENTENCE = "Martha Rivera called from +90 555 012 3456."


def _unexpected(*_args, **_kwargs):
    raise AttributeError("an attribute the code expected is not there")


class _CountingBedrock:
    def __init__(self):
        self.prompts = []

    def invoke(self, prompt, system_prompt=None, **_):
        self.prompts.append(prompt)
        return prompt


class _BrokenDetector:
    configured = True

    def detect(self, text):
        return _unexpected(text)


class _BrokenRulesBackend:
    """Every Rules DB backend call raises an error type DB_ERRORS does not list."""

    persistent = True

    def __getattr__(self, _name):
        return _unexpected


# --------------------------------------------------------------------------- #
# /chat
# --------------------------------------------------------------------------- #
@pytest.fixture
def chat(monkeypatch):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module.settings, "chat_system_prompt", None)
    monkeypatch.setattr(app_module, "rulesdb", RulesDBClient())
    bedrock = _CountingBedrock()
    monkeypatch.setattr(app_module, "bedrock", bedrock)
    monkeypatch.setattr(app_module, "tokenizer", PIITokenizer(secret_key=secrets.token_hex(16)))
    sessions = SessionStore(backend=_MemorySessionsBackend())
    monkeypatch.setattr(app_module, "session_store", sessions)
    session_id = str(uuid.uuid4())

    def post():
        client = TestClient(app_module.app, raise_server_exceptions=False)
        return client.post("/chat", json={"message": SENTENCE, "session_id": session_id})

    return SimpleNamespace(post=post, bedrock=bedrock, sessions=sessions,
                           session_id=session_id)


@pytest.mark.parametrize("source", ["detector", "rules_db"])
def test_an_unexpected_error_in_chat_is_an_error_response_without_bedrock(
        chat, monkeypatch, source):
    if source == "detector":
        monkeypatch.setattr(app_module, "detector", _BrokenDetector())
    else:
        monkeypatch.setattr(app_module, "detector", make_detector()[0])
        monkeypatch.setattr(app_module, "rulesdb", RulesDBClient(backend=_BrokenRulesBackend()))
    resp = chat.post()
    assert resp.status_code in (500, 503)
    assert chat.bedrock.prompts == []
    assert chat.sessions.get_messages(chat.session_id) == []
    assert "Martha" not in resp.text


# --------------------------------------------------------------------------- #
# The upload job
# --------------------------------------------------------------------------- #
class _ConfiguredDetector:
    configured = True

    def detect(self, text):
        return []


@pytest.fixture
def upload(monkeypatch):
    """Run _process_upload with the pipeline stubbed; returns (run, storage writes)."""
    writes = []
    result = SimpleNamespace(
        text="", entities=[], page_images=[object()], boxes_redacted=0, pages_ocred=0,
        pages_vision_scanned=0, page_boxes=[], verification={}, pictures=[],
    )
    import redactor.redact as redact_mod

    monkeypatch.setattr(redact_mod, "redact_document", lambda *a, **k: result)
    monkeypatch.setattr(app_module, "_serialize_pages",
                        lambda images, ct: (b"out", "application/pdf", "pdf"))
    monkeypatch.setattr(app_module, "storage", SimpleNamespace(
        put_bytes=lambda key, *a, **k: writes.append(key) or key,
        s3_uri=lambda k: "s3://amzn-s3-demo-bucket/" + k,
        presigned_url=lambda k, expires=3600: "https://example.invalid/" + k,
    ))
    install_clean_bedrock(monkeypatch, app_module, stub_images=True)
    monkeypatch.setattr(app_module, "job_store", app_module.JobStore())
    monkeypatch.setattr(app_module, "_get_ocr_engine", lambda: None)
    monkeypatch.setattr(app_module, "_build_visual_detector", lambda: None)
    monkeypatch.setattr(app_module, "_build_region_verifier", lambda: None)
    monkeypatch.setattr(app_module, "_vision_safety_check_enabled", lambda: False)
    monkeypatch.setattr(app_module, "detector", _ConfiguredDetector())

    def run():
        app_module.job_store.create("job-1", status="processing")
        with pytest.raises(AttributeError):
            app_module._process_upload("job-1", b"%PDF-1.4", "d.pdf", "application/pdf",
                                       "", "ocr_only")
        return app_module.job_store.get("job-1")

    return SimpleNamespace(run=run, result=result, writes=writes, redact=redact_mod)


def test_an_unexpected_error_in_redaction_fails_the_job(upload, monkeypatch):
    monkeypatch.setattr(upload.redact, "redact_document", _unexpected)
    job = upload.run()
    assert job["status"] == "failed"
    assert job["error"] == "Upload processing failed; nothing was published."
    assert not job.get("redacted_url") and not job.get("tokenized_text")
    # Only the original was stored; no rendition was written.
    assert all("/redacted/" not in key for key in upload.writes)


def test_an_unexpected_error_after_completion_unpublishes_the_job(upload, monkeypatch):
    upload.result.pictures = [{"page": 0, "types": ["FACE"], "description": ""}]
    monkeypatch.setattr(app_module, "_record_picture_items", _unexpected)
    job = upload.run()
    assert job["status"] == "failed"
    assert job["redacted_url"] is None and job["redacted_key"] is None
    assert job["tokenized_text"] is None
    resp = app_module._upload_status_response(job)
    assert resp.redacted_url is None and resp.tokenized_text is None


# --------------------------------------------------------------------------- #
# /upload/{job_id}/redacted and /upload/{job_id}/rescan
# --------------------------------------------------------------------------- #
_JOB = "job-complete"


@pytest.fixture
def completed(monkeypatch):
    monkeypatch.setattr(app_module, "authenticator", None)  # dev: admin allowed
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    writes = []
    monkeypatch.setattr(app_module, "storage", SimpleNamespace(
        get_bytes=_unexpected,
        put_bytes=lambda key, *a, **k: writes.append(key) or key,
        presigned_url=lambda k, expires=3600: "https://example.invalid/" + k,
        s3_uri=lambda k: "s3://amzn-s3-demo-bucket/" + k,
    ))
    install_clean_bedrock(monkeypatch, app_module, stub_images=True)
    monkeypatch.setattr(app_module, "job_store", app_module.JobStore())
    app_module.job_store.create(
        _JOB, status="complete", original_key="orig/doc.png",
        source_content_type="image/png", redacted_key="red/doc.png",
        redacted_content_type="image/png",
        page_boxes=[{"box": [[10.0, 10.0, 20.0, 20.0]], "blur": []}],
        boxes_redacted=1, page_count=1, rescans=[],
    )
    monkeypatch.setattr(app_module, "_build_visual_detector",
                        lambda: (lambda image, pictures=None: []))
    client = TestClient(app_module.app, raise_server_exceptions=False)
    return SimpleNamespace(client=client, writes=writes)


def test_an_unexpected_error_reading_the_rendition_serves_nothing(completed):
    resp = completed.client.get(f"/upload/{_JOB}/redacted")
    assert resp.status_code == 500
    assert resp.text == "Internal Server Error"


@pytest.mark.parametrize("stage", ["read_original", "rescan"])
def test_an_unexpected_error_in_a_rescan_changes_nothing(completed, monkeypatch, stage):
    if stage == "rescan":
        monkeypatch.setattr(app_module.storage, "get_bytes", lambda key: b"original")
        import redactor.redact as redact_mod

        monkeypatch.setattr(redact_mod, "rescan_region", _unexpected)
    before = app_module.job_store.get(_JOB)
    resp = completed.client.post(f"/upload/{_JOB}/rescan",
                                 json={"page": 0, "region": [1, 1, 50, 50]})
    assert resp.status_code == 500
    assert completed.writes == []
    after = app_module.job_store.get(_JOB)
    assert after["rescans"] == [] and after["page_boxes"] == before["page_boxes"]
