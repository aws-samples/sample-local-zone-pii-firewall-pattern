# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Tests for Option A: /upload writes the document's token mappings to the session
vault so the post-upload /chat auto-analysis can de-hydrate the model's response.

What this guards: document tokens minted in ``_process_upload`` are written to the
session vault, so when the auto-analysis sends the tokenized text to /chat, the
response is de-hydrated (no ``<PII:NAME:...>`` left in the answer).

Covered here:
  * ``_process_upload`` captures token mappings (``tokenize_capturing``) and writes
    them into the owning session's vault, so the tokenized text de-hydrates back to
    the real values (exactly what /chat does to the model's response).
  * an empty ``session_id`` is a safe no-op: the upload still completes and is
    tokenized, but nothing is written to a vault.
  * the ``POST /upload`` endpoint threads the optional ``session_id`` form field
    through to the background ``_process_upload`` task, defaulting it to "".

The redaction pipeline (PyMuPDF/Pillow) and PII detection (Bedrock) are mocked, so
these run without the heavy/optional deps. Skipped cleanly when web deps are absent.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from fastapi.testclient import TestClient

import orchestrator.app as app_module
from upload_check_fakes import install_clean_bedrock
from orchestrator.app import JobStore
from orchestrator.token_vault import MemoryTokenVault
from orchestrator.tokenizer import PIITokenizer, find_tokens
from sessionsdb import SessionStore
from sessionsdb.client import _MemorySessionsBackend


# A document whose extracted text carries two reversible-policy PII values.
_DOC_TEXT = "Patient Ali Yilmaz, email ali@example.com, please review."
_DOC_ENTITIES = [
    {"type": "NAME", "text": "Ali Yilmaz"},
    {"type": "EMAIL", "text": "ali@example.com"},
]


class _FakeStorage:
    """No-op storage stand-in so a unit test touches no S3 / filesystem."""

    def put_bytes(self, key, data, content_type):
        return "s3://amzn-s3-demo-bucket/" + key

    def s3_uri(self, key):
        return "s3://amzn-s3-demo-bucket/" + key

    def presigned_url(self, key, expires=3600):
        return "https://fake/" + key


class _ConfiguredDetector:
    configured = True

    def detect(self, text):
        return []


@pytest.fixture
def app_ctx(monkeypatch):
    """Wire the app with in-memory stores, a fresh tokenizer, and a mocked pipeline."""
    for var in ("RULESDB_URL", "VECTORDB_URL", "SESSIONSDB_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)  # dev mode: no auth gate
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)

    store = SessionStore(backend=_MemorySessionsBackend())
    import os
    tok = PIITokenizer(secret_key=os.environ.get("TEST_SECRET_KEY", "unit-test-secret"))
    jobs = JobStore()
    vault = MemoryTokenVault()
    monkeypatch.setattr(app_module, "session_store", store)
    monkeypatch.setattr(app_module, "token_vault", vault)
    monkeypatch.setattr(app_module, "tokenizer", tok)
    monkeypatch.setattr(app_module, "job_store", jobs)
    monkeypatch.setattr(app_module, "storage", _FakeStorage())
    install_clean_bedrock(monkeypatch, app_module, stub_images=True)
    # Serialize is exercised elsewhere; here we only care about tokenization + the
    # vault write, so stub it out to avoid a PIL dependency.
    monkeypatch.setattr(
        app_module,
        "_serialize_pages",
        lambda images, ct: (b"redacted-bytes", "application/pdf", "pdf"),
    )
    # Mock the (heavy) redaction pipeline: it just returns known text + entities.
    # Mirrors every field of RedactionResult that _process_upload reads, including the
    # QA-loop additions (page_boxes feeds the admin re-scan, verification the status API).
    fake_result = SimpleNamespace(
        text=_DOC_TEXT,
        entities=_DOC_ENTITIES,
        page_images=[object()],
        boxes_redacted=2,
        pages_ocred=0,
        pages_vision_scanned=0,
        page_boxes=[{"box": [(1.0, 2.0, 3.0, 4.0)], "blur": []}],
        verification={"low_confidence": 0, "checked": 0, "confirmed": 0,
                      "rejected": 0, "indeterminate": 0},
        pictures=[],
    )
    import redactor.redact as redact_mod

    monkeypatch.setattr(redact_mod, "redact_document", lambda *a, **k: fake_result)
    # A configured Layer 1 detector (never called: redact_document is mocked). Without
    # one, /upload and _process_upload fail closed before reaching the pipeline.
    monkeypatch.setattr(app_module, "detector", _ConfiguredDetector())

    return SimpleNamespace(app=app_module, store=store, tok=tok, jobs=jobs, vault=vault)


def test_process_upload_writes_tokens_to_session_vault(app_ctx):
    # A real, owned session — as POST /sessions creates before an upload.
    sess = app_ctx.store.create_session("user-1")
    sid = sess["id"]

    job_id = uuid.uuid4().hex
    app_ctx.jobs.create(job_id, filename="doc.pdf", content_type="application/pdf")
    app_ctx.app._process_upload(job_id, b"%PDF-1.4 fake", "doc.pdf", "application/pdf", sid)

    job = app_ctx.jobs.get(job_id)
    assert job["status"] == "complete", job.get("error")

    # The surfaced/extracted text is tokenized (PII-free).
    tokenized = job["tokenized_text"]
    assert "Ali Yilmaz" not in tokenized
    assert "ali@example.com" not in tokenized
    assert "<PII:NAME:" in tokenized
    assert "<PII:EMAIL:" in tokenized

    # The document's token -> original mappings landed in THIS session's token map
    # (HashiCorp Vault in production; the in-memory store here)...
    vault = app_ctx.vault.lookup(sid, find_tokens(tokenized))
    assert "Ali Yilmaz" in vault.values()
    assert "ali@example.com" in vault.values()

    # ...so the tokenized text de-hydrates back to the real values. This is exactly
    # what /chat does to the model's response after the auto-analysis round-trip:
    # without the vault write, these tokens would have stayed as <PII:...>.
    rehydrated = app_ctx.tok.detokenize_with(tokenized, vault)
    assert "Ali Yilmaz" in rehydrated
    assert "ali@example.com" in rehydrated


def test_process_upload_without_session_is_a_safe_noop(app_ctx):
    job_id = uuid.uuid4().hex
    app_ctx.jobs.create(job_id, filename="doc.pdf", content_type="application/pdf")
    # Empty session_id: still tokenizes + completes, but writes nothing to a vault.
    app_ctx.app._process_upload(job_id, b"%PDF-1.4 fake", "doc.pdf", "application/pdf", "")

    job = app_ctx.jobs.get(job_id)
    assert job["status"] == "complete", job.get("error")
    assert "<PII:NAME:" in job["tokenized_text"]
    # No session id -> nothing is written to the token map.
    assert app_ctx.vault._maps == {}


def test_upload_endpoint_threads_session_id_to_background_task(app_ctx, monkeypatch):
    captured = {}

    def fake_process(job_id, data, filename, content_type, session_id="",
                     mode_override=""):
        captured["session_id"] = session_id
        captured["content_type"] = content_type
        captured["mode_override"] = mode_override

    monkeypatch.setattr(app_module, "_process_upload", fake_process)
    client = TestClient(app_module.app)

    # The session id supplied by the chat UI is forwarded to the worker verbatim,
    # once it is confirmed to belong to the caller (the dev user here).
    sid = str(uuid.uuid4())
    app_ctx.store.create_session(app_module._DEV_USER_ID, session_id=sid)
    resp = client.post(
        "/upload",
        files={"file": ("doc.pdf", b"%PDF-1.4 fake", "application/pdf")},
        data={"session_id": sid},
    )
    assert resp.status_code == 202
    assert resp.json()["status"] == "processing"
    assert captured["session_id"] == sid

    # Omitting the field falls back to the Form("") default rather than erroring.
    captured.clear()
    resp2 = client.post(
        "/upload",
        files={"file": ("doc.pdf", b"%PDF-1.4 fake", "application/pdf")},
    )
    assert resp2.status_code == 202
    assert captured["session_id"] == ""


# --------------------------------------------------------------------------- #
# Session ownership: /upload writes token mappings into the
# session it is given, so that session must belong to the caller.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("owner", ["someone-else", None])
def test_upload_into_a_session_the_caller_does_not_own_is_404(app_ctx, monkeypatch, owner):
    called = []
    monkeypatch.setattr(app_module, "_process_upload", lambda *a, **k: called.append(a))
    sid = str(uuid.uuid4())
    if owner:
        app_ctx.store.create_session(owner, session_id=sid)
    client = TestClient(app_module.app)
    resp = client.post(
        "/upload",
        files={"file": ("doc.pdf", b"%PDF-1.4 fake", "application/pdf")},
        data={"session_id": sid},
    )
    assert resp.status_code == 404
    assert called == []
    assert app_ctx.vault._maps == {}


def test_upload_checks_ownership_against_the_authenticated_user(app_ctx, monkeypatch):
    """With Cognito on, the owner is the verified token's sub, as for /chat."""
    seen = {}

    def fake_process(job_id, data, filename, content_type, session_id="", mode_override=""):
        seen["session_id"] = session_id

    monkeypatch.setattr(app_module, "_process_upload", fake_process)
    sid = str(uuid.uuid4())
    app_ctx.store.create_session("user-a", session_id=sid)
    app_module.app.dependency_overrides[app_module.require_user] = lambda: "user-b"
    try:
        client = TestClient(app_module.app)
        files = {"file": ("doc.pdf", b"%PDF-1.4 fake", "application/pdf")}
        assert client.post("/upload", files=files, data={"session_id": sid}).status_code == 404
        app_module.app.dependency_overrides[app_module.require_user] = lambda: "user-a"
        assert client.post("/upload", files=files, data={"session_id": sid}).status_code == 202
        assert seen["session_id"] == sid
    finally:
        app_module.app.dependency_overrides.clear()
