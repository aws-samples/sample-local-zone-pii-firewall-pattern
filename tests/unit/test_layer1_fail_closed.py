# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Layer 1 fails closed on every request path that would otherwise reach Bedrock.

The app is driven in-process with the REAL ``GlinerDetector`` (its HTTP transport
faked by ``gliner_test_support``) or the ``UnconfiguredDetector`` it falls back to when
``PII_DETECT_URL`` is unset, and a fake Bedrock that counts its calls.

* ``/chat``: detection failure -> 503, zero Bedrock calls, an audit row; on success
  Bedrock sees tokens, never the raw name or phone number.
* ``/upload``: detection failure on any page -> job ``failed``, no redacted rendition
  stored or linked, no extracted text returned, an audit row.
* ``/admin/semantic-rules/improve``: seeds carrying PII are withheld from the in-zone
  paraphrase model, and nothing is sent when detection is unavailable.
"""
from __future__ import annotations

import json
import secrets
from types import SimpleNamespace

import pytest

import requests
from fastapi.testclient import TestClient

import orchestrator.app as app_module
from upload_check_fakes import install_clean_bedrock
from gliner_test_support import FakeGlinerTransport, FakeResponse, make_detector
from orchestrator.gliner_detector import UNAVAILABLE_DETAIL, UnconfiguredDetector
from orchestrator.tokenizer import PIITokenizer
from rulesdb.client import RulesDBClient
from rulesdb.models import Action


SENTENCE = "Martha Rivera called from +90 555 012 3456."


class _CountingBedrock:
    def __init__(self, reply=None):
        self.prompts = []
        self._reply = reply

    def invoke(self, prompt, system_prompt=None, **_):
        self.prompts.append(prompt)
        return self._reply if self._reply is not None else prompt


class _CountingParaphraser:
    def __init__(self, variations):
        self.prompts = []
        self._variations = variations

    def paraphrase(self, example, intent="", count=4):
        self.prompts.append(f"{example}\n{intent}")
        return list(self._variations)


def _timeout(_chunk):
    raise requests.Timeout("GLiNER did not answer")


@pytest.fixture
def chat(monkeypatch):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module.settings, "chat_system_prompt", None)
    rules = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", rules)
    bedrock = _CountingBedrock()
    monkeypatch.setattr(app_module, "bedrock", bedrock)
    monkeypatch.setattr(app_module, "tokenizer", PIITokenizer(secret_key=secrets.token_hex(16)))

    def post(detector, message=SENTENCE):
        monkeypatch.setattr(app_module, "detector", detector)
        client = TestClient(app_module.app)
        return client.post("/chat", json={"message": message, "session_id": "sess-l1"})

    return SimpleNamespace(post=post, bedrock=bedrock, rules=rules)


def _layer1_blocks(rules):
    return [r for r in rules.get_audit_log(limit=50)["rows"]
            if r["layer"] == 1 and r["action"] == Action.BLOCK]


# --------------------------------------------------------------------------- #
# /chat
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("make", [
    pytest.param(lambda: make_detector(FakeGlinerTransport(_timeout))[0], id="timeout"),
    pytest.param(lambda: make_detector(
        FakeGlinerTransport(lambda _t: FakeResponse(500, None)))[0], id="http-500"),
    pytest.param(lambda: make_detector(
        FakeGlinerTransport(lambda _t: FakeResponse(302, None)))[0], id="redirect"),
    pytest.param(lambda: make_detector(token_provider=lambda: None)[0], id="no-token"),
    pytest.param(lambda: UnconfiguredDetector("PII_DETECT_URL is not set."), id="unset"),
])
def test_chat_detection_failure_is_503_and_bedrock_is_never_called(chat, make):
    resp = chat.post(make())
    assert resp.status_code == 503
    assert resp.json()["detail"] == UNAVAILABLE_DETAIL
    assert chat.bedrock.prompts == []
    rows = _layer1_blocks(chat.rules)
    assert rows and "unavailable" in rows[-1]["reason"]
    # The audit row records why, never what was said.
    assert "Martha" not in json.dumps(rows)


def test_chat_over_the_detection_cap_is_413_and_bedrock_is_never_called(chat):
    detector, transport, _ = make_detector(max_total_chars=200)
    resp = chat.post(detector, message="word " * 100)
    assert resp.status_code == 413
    assert chat.bedrock.prompts == []
    assert transport.calls == []
    assert _layer1_blocks(chat.rules)


def test_chat_happy_path_sends_only_tokens_to_bedrock(chat):
    detector, transport, _ = make_detector()
    resp = chat.post(detector)
    assert resp.status_code == 200, resp.text
    assert len(chat.bedrock.prompts) == 1
    outbound = chat.bedrock.prompts[0]
    assert "Martha" not in outbound and "Rivera" not in outbound
    assert "555 012 3456" not in outbound
    assert "<PII:NAME:" in outbound and "<PII:PHONE:" in outbound
    # GLiNER saw the raw text; Bedrock did not.
    assert transport.texts == [SENTENCE]
    body = resp.json()
    assert {d["type"] for d in body["pii_detected"]} == {"NAME", "PHONE"}
    # The echoed tokens are re-hydrated for the owner.
    assert "Martha Rivera" in body["response"]


# --------------------------------------------------------------------------- #
# /upload
# --------------------------------------------------------------------------- #
class _RecordingStorage:
    def __init__(self):
        self.keys = []

    def put_bytes(self, key, data, content_type):
        self.keys.append(key)
        return "s3://amzn-s3-demo-bucket/" + key

    def s3_uri(self, key):
        return "s3://amzn-s3-demo-bucket/" + key

    def presigned_url(self, key, expires=3600):
        return "https://fake/" + key


def _text_layer_pdf() -> bytes:
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), SENTENCE)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def upload(monkeypatch):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    rules = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", rules)
    storage = _RecordingStorage()
    monkeypatch.setattr(app_module, "storage", storage)
    install_clean_bedrock(monkeypatch, app_module)
    monkeypatch.setattr(app_module, "job_store", app_module.JobStore())
    monkeypatch.setattr(app_module, "redaction_pipeline_store",
                        app_module.RedactionPipelineStore())
    monkeypatch.setattr(app_module, "session_store", None)
    # Text-layer page: no OCR and no vision involved, only the text detector.
    monkeypatch.setattr(app_module, "_get_ocr_engine", lambda: None)
    monkeypatch.setattr(app_module, "_build_visual_detector", lambda: None)
    monkeypatch.setattr(app_module, "_build_region_verifier", lambda: None)

    def run(detector, mode="hybrid"):
        monkeypatch.setattr(app_module, "detector", detector)
        app_module.job_store.create("job-l1")
        app_module._process_upload("job-l1", _text_layer_pdf(), "doc.pdf",
                                   "application/pdf", "", mode)
        return app_module.job_store.get("job-l1")

    return SimpleNamespace(run=run, storage=storage, rules=rules)


@pytest.mark.parametrize("mode", ["hybrid", "ocr_only"])
def test_upload_detection_failure_fails_the_job_with_no_rendition(upload, mode):
    pytest.importorskip("PIL")
    detector, transport, _ = make_detector(FakeGlinerTransport(_timeout))
    job = upload.run(detector, mode)
    assert transport.calls, "the page text must have reached the detector"
    assert job["status"] == "failed"
    assert "PII detection is unavailable" in job["error"]
    assert not job.get("redacted_key") and not job.get("redacted_url")
    assert not job.get("tokenized_text")
    assert not any("/redacted/" in k for k in upload.storage.keys)
    status = app_module._upload_status_response(job)
    assert status.redacted_url is None and status.tokenized_text is None
    assert any("unavailable" in r["reason"] for r in _layer1_blocks(upload.rules))


def test_upload_with_no_detector_configured_fails_before_storing_anything(upload):
    job = upload.run(UnconfiguredDetector("PII_DETECT_URL is not set."))
    assert job["status"] == "failed"
    assert upload.storage.keys == []


def test_upload_happy_path_uses_gliner_for_the_text_layer(upload):
    pytest.importorskip("PIL")
    detector, transport, _ = make_detector()
    job = upload.run(detector)
    assert job["status"] == "complete", job.get("error")
    assert transport.texts and "Martha Rivera" in transport.texts[0]
    assert job["pii_summary"] == {"NAME": 1, "PHONE": 1}
    assert "Martha" not in job["tokenized_text"]


def test_upload_endpoint_refuses_with_503_when_detection_is_not_configured(upload, monkeypatch):
    monkeypatch.setattr(app_module, "detector", UnconfiguredDetector("unset"))
    scheduled = []
    monkeypatch.setattr(app_module, "_process_upload", lambda *a, **k: scheduled.append(a))
    client = TestClient(app_module.app)
    resp = client.post("/upload",
                       files={"file": ("d.pdf", b"%PDF-1.4 x", "application/pdf")})
    assert resp.status_code == 503
    assert scheduled == []
    assert _layer1_blocks(upload.rules)


# --------------------------------------------------------------------------- #
# /admin/semantic-rules/improve (rule text goes to the paraphrase model untokenized)
# --------------------------------------------------------------------------- #
@pytest.fixture
def improve(monkeypatch):
    from orchestrator.semantic_rules import SemanticRuleEngine
    from vectordb.client import VectorDBClient

    monkeypatch.delenv("VECTORDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.setattr(app_module, "rulesdb", RulesDBClient())
    paraphraser = _CountingParaphraser(["variation one", "variation two"])
    engine = SemanticRuleEngine(VectorDBClient(dim=3, rules_dim=3),
                                embed_fn=lambda t: [1.0, 0.0, 0.0], paraphraser=paraphraser)
    monkeypatch.setattr(app_module, "semantic_engine", engine)
    engine.add_rule("physical description near a location", "BLOCK", "appearance")
    engine.add_rule(SENTENCE, "BLOCK", "a call record")

    def post(detector):
        monkeypatch.setattr(app_module, "detector", detector)
        return TestClient(app_module.app).post("/admin/semantic-rules/improve")

    return SimpleNamespace(post=post, paraphraser=paraphraser)


def test_improve_withholds_seeds_that_contain_pii(improve):
    resp = improve.post(make_detector()[0])
    assert resp.status_code == 200
    assert resp.json()["withheld_for_pii"] == 1
    assert len(improve.paraphraser.prompts) == 1
    assert not any("Martha" in p for p in improve.paraphraser.prompts)


def test_improve_sends_nothing_when_detection_is_unavailable(improve):
    resp = improve.post(UnconfiguredDetector("unset"))
    assert resp.status_code == 503
    assert improve.paraphraser.prompts == []
