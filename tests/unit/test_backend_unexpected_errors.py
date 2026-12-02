# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""An error of a type no handler lists still ends each security control closed.

Every module below catches only the concrete errors its calls raise. Each test raises
``AttributeError``, which none of those tuples lists, inside the control and checks
the closed result:

* GLiNER detection: DetectionUnavailable (so /chat is blocked and the upload fails);
* Layer 1 rules: the error reaches /chat, which answers an error without Bedrock;
* the vision call: VisionUnavailable; the safety check: PageUnverifiable; a visual
  detector or local OCR error: redact_document raises, never "no PII found";
* the remote OCR client: OcrUnavailable;
* the result cache: never a hit, and the cache turns itself off;
* Bedrock: no answer without the guardrail;
* the auth proxy: the request is not proxied;
* the review queue: the description is never stored unmasked;
* admin alerts: the block is recorded before the alert, so an alert error keeps it;
* the database start-up thread: the database is marked unavailable at once.
"""
from __future__ import annotations

import io
import logging
import secrets
import sys
import threading
import uuid
from types import SimpleNamespace

import pytest
import requests
from fastapi.testclient import TestClient
from PIL import Image

import auth_middleware as mw
import log_safety
import orchestrator.app as app_module
from gliner_test_support import FakeGlinerTransport, make_detector
from orchestrator import admin_alerts, review_queue
from orchestrator.bedrock_client import ALLOWED_MODELS, BedrockClient, GuardrailInterventionError
from orchestrator.db_startup import UNAVAILABLE, DatabaseStartup
from orchestrator.gliner_detector import DetectionUnavailable
from orchestrator.layer1_rules import Layer1RuleEngine
from orchestrator.litellm_client import LiteLLMClient
from orchestrator.result_cache import ResultCache
from orchestrator.tokenizer import PIITokenizer
from redactor import redact
from redactor.redact import OcrUnavailable, PageUnverifiable
from redactor.remote_ocr import RemoteOcrEngine
from redactor.visual_pii import VisionUnavailable
from rulesdb.client import RulesDBClient
from test_auth_middleware_proxy import _auth, _middleware, _stub_upstream

SENTENCE = "Martha Rivera called from +90 555 012 3456."


def _unexpected(*_args, **_kwargs):
    raise AttributeError("an attribute the code expected is not there")


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 32), "white").save(buf, format="PNG")
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# GLiNER detection
# --------------------------------------------------------------------------- #
def test_an_unexpected_token_error_is_detection_unavailable():
    detector, _transport, _ = make_detector(token_provider=_unexpected)
    with pytest.raises(DetectionUnavailable, match="AttributeError"):
        detector.detect(SENTENCE)


def test_an_unexpected_response_parse_error_is_detection_unavailable():
    response = SimpleNamespace(status_code=200, json=_unexpected)
    detector, _transport, _ = make_detector(FakeGlinerTransport(lambda _text: response))
    with pytest.raises(DetectionUnavailable):
        detector.detect(SENTENCE)


# --------------------------------------------------------------------------- #
# /chat with Layer 1 rules, and the block-before-alert order
# --------------------------------------------------------------------------- #
class _Bedrock:
    def __init__(self, raise_intervention: bool = False):
        self.prompts = []
        self._raise = raise_intervention

    def invoke(self, prompt, system_prompt=None, **_):
        self.prompts.append(prompt)
        if self._raise:
            raise GuardrailInterventionError("blocked", source="INPUT")
        return prompt


@pytest.fixture
def chat(monkeypatch):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module.settings, "chat_system_prompt", None)
    rules = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", rules)
    monkeypatch.setattr(app_module, "tokenizer",
                        PIITokenizer(secret_key=secrets.token_hex(16)))
    monkeypatch.setattr(app_module, "detector", make_detector()[0])

    def post(bedrock):
        monkeypatch.setattr(app_module, "bedrock", bedrock)
        client = TestClient(app_module.app, raise_server_exceptions=False)
        return client.post("/chat", json={"message": SENTENCE,
                                          "session_id": str(uuid.uuid4())})

    return SimpleNamespace(post=post, rules=rules)


def test_an_unexpected_layer1_rules_error_refuses_the_chat(chat, monkeypatch):
    engine = Layer1RuleEngine(_unexpected, ttl=0)
    monkeypatch.setattr(app_module, "layer1_rules", engine)
    bedrock = _Bedrock()
    resp = chat.post(bedrock)
    assert resp.status_code >= 500
    assert bedrock.prompts == []


def test_an_alert_error_keeps_the_recorded_layer2_block(chat, monkeypatch):
    monkeypatch.setattr(app_module, "_notify_admin", _unexpected)
    resp = chat.post(_Bedrock(raise_intervention=True))
    assert resp.status_code >= 500  # the alert error, after the block was recorded
    rows = chat.rules.get_audit_log(limit=50)["rows"]
    assert any(r["layer"] == 2 and r["action"] == "BLOCK" for r in rows)


def test_an_unexpected_sns_error_reaches_the_caller():
    sns = SimpleNamespace(publish=_unexpected,
                          list_subscriptions_by_topic=lambda **_: {"Subscriptions": []})
    alerter = admin_alerts.AdminAlerter("arn:aws:sns:eu-central-1:111122223333:t",
                                        client=sns)
    with pytest.raises(AttributeError):
        alerter.publish_to({"event": "layer2_block"}, ["a@example.com"])


# --------------------------------------------------------------------------- #
# Vision, safety check, visual detector and local OCR
# --------------------------------------------------------------------------- #
def test_an_unexpected_vision_call_error_is_vision_unavailable():
    client = LiteLLMClient(base_url="http://127.0.0.1:4000/v1",
                           api_key=secrets.token_urlsafe(16), completion_fn=_unexpected)
    with pytest.raises(VisionUnavailable, match="AttributeError"):
        client.classify_picture(_png())


def test_an_unexpected_verification_error_reaches_the_caller():
    client = LiteLLMClient(base_url="http://127.0.0.1:4000/v1",
                           api_key=secrets.token_urlsafe(16), completion_fn=_unexpected)
    with pytest.raises(AttributeError):
        client.verify_pii("Ada", [{"type": "NAME", "text": "Ada"}])


def test_an_unexpected_safety_check_error_makes_the_page_unverifiable():
    with pytest.raises(PageUnverifiable, match="AttributeError"):
        redact._run_safety_check(_unexpected, Image.new("RGB", (8, 8)), 0)


def test_an_unexpected_visual_detector_error_is_never_a_clean_page():
    with pytest.raises(AttributeError):
        redact._call_visual_detector_checked(_unexpected, Image.new("RGB", (8, 8)), 0)


def test_an_unexpected_local_ocr_error_fails_the_document():
    with pytest.raises(AttributeError):
        redact.redact_document(_png(), "image/png", lambda _text: [], ocr=_unexpected)


# --------------------------------------------------------------------------- #
# Remote OCR client
# --------------------------------------------------------------------------- #
def test_an_unexpected_ocr_token_error_is_ocr_unavailable():
    engine = RemoteOcrEngine("http://127.0.0.1:8002", token_provider=_unexpected)
    with pytest.raises(OcrUnavailable, match="AttributeError"):
        engine._credential()


def test_an_unexpected_ocr_response_error_is_ocr_unavailable():
    response = SimpleNamespace(status_code=200, json=_unexpected)
    engine = RemoteOcrEngine("http://127.0.0.1:8002", token_provider=lambda: "t",
                             post_fn=lambda *a, **k: response)
    with pytest.raises(OcrUnavailable, match="AttributeError"):
        engine._request(b"png", "t")


# --------------------------------------------------------------------------- #
# Result cache
# --------------------------------------------------------------------------- #
def test_an_unexpected_cache_error_is_never_a_hit_and_turns_the_cache_off():
    calls = []

    def cache_get(kind, key):
        calls.append(kind)
        return _unexpected()

    store = SimpleNamespace(supports_cache=True, enabled=True, cache_get=cache_get,
                            get_cache_settings=lambda: {"enabled": True, "version": 1})
    cache = ResultCache(lambda: store, b"k" * 32)
    with pytest.raises(AttributeError):
        cache.lookup_detection("user", SENTENCE, rules_fp="r", detector_fp="d")
    # Off now: the next lookup is a miss without asking the store.
    assert cache.lookup_detection("user", SENTENCE, rules_fp="r", detector_fp="d") is None
    assert calls == ["detection"]


# --------------------------------------------------------------------------- #
# Bedrock
# --------------------------------------------------------------------------- #
def test_an_unexpected_bedrock_error_produces_no_answer():
    client = BedrockClient(model_id=next(iter(ALLOWED_MODELS)), region="eu-central-1",
                           guardrail_id="gr-1", guardrail_version="1",
                           client=SimpleNamespace(converse=_unexpected))
    with pytest.raises(AttributeError):
        client.invoke("hello")


# --------------------------------------------------------------------------- #
# Auth proxy
# --------------------------------------------------------------------------- #
def test_an_unexpected_token_check_error_is_not_proxied(monkeypatch):
    upstream = _stub_upstream()
    server = _middleware(upstream.url, monkeypatch)
    mw.AuthProxyHandler.validator._jwks = SimpleNamespace(get_signing_key_from_jwt=_unexpected)
    try:
        try:
            resp = requests.get(f"{server.url}/echo", headers=_auth(), timeout=10)
        except requests.ConnectionError:
            resp = None  # the connection was closed without a response
    finally:
        server.close()
        upstream.close()
    if resp is not None:
        assert resp.status_code != 200
        assert "X-Upstream-Marker" not in resp.headers


# --------------------------------------------------------------------------- #
# Review queue
# --------------------------------------------------------------------------- #
def test_an_unexpected_detector_error_never_stores_the_description_unmasked():
    with pytest.raises(AttributeError):
        review_queue.mask_description("Ahmet Kaya, 0532 111 2233", _unexpected)


# --------------------------------------------------------------------------- #
# Database start-up thread
# --------------------------------------------------------------------------- #
def test_an_unexpected_startup_error_marks_the_database_unavailable(caplog):
    startup = DatabaseStartup(_unexpected, enabled=True, wait_s=5.0, retry_s=0.01)
    with caplog.at_level(logging.ERROR):
        startup.start()
        assert startup.wait() == UNAVAILABLE
    assert "an attribute the code expected" not in caplog.text


# --------------------------------------------------------------------------- #
# Threads and the app's optional redactor import
# --------------------------------------------------------------------------- #
def test_an_error_ending_a_thread_is_logged_by_class_only(caplog):
    log_safety.install()

    def boom():
        raise ValueError("MARKER-thread")

    with caplog.at_level(logging.ERROR):
        thread = threading.Thread(target=boom, name="unit-thread")
        thread.start()
        thread.join()
    assert threading.excepthook is log_safety.thread_excepthook
    assert "Unhandled error ended thread unit-thread (ValueError)." in caplog.text
    assert "MARKER" not in caplog.text


def test_confidence_summary_without_the_redactor_counts_no_low_confidence(monkeypatch):
    monkeypatch.setitem(sys.modules, "redactor.redact", None)  # import raises ImportError
    summary = app_module._summarize_confidence(
        [{"type": "NAME", "confidence": {"ocr": 0.1, "detector": 0.2}}])
    assert summary["NAME"]["count"] == 1
    assert summary["NAME"]["low_confidence"] == 0
