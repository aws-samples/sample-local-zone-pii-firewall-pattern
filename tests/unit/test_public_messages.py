# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""No exception text leaves the service in an HTTP response.

Each response that used to carry an exception's text is driven by an error whose
message holds a marker string (with a URL and an e-mail address in it, the kind of
value a library error can echo). The response must carry its fixed or reviewed text
and never the marker. ``describe_failure`` and the reviewed ``public_message`` paths
are checked the same way.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import requests
from fastapi.testclient import TestClient

import auth_middleware as mw
import ocr_service as svc
import orchestrator.app as app_module
from log_safety import AdminInputError
from orchestrator.layer1_rules import PatternRejected, validate_admin_regex
from orchestrator.semantic_rules import SemanticRuleError
from rulesdb.client import RulesDBClient
from test_auth_middleware_proxy import _auth, _middleware

MARKER = "MARKER-ali.yilmaz@example.com-http://10.0.0.5:8000/embed"


def _raises(error):
    def fail(*_args, **_kwargs):
        raise error
    return fail


@pytest.fixture
def admin(monkeypatch):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)  # dev: admin allowed
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module, "rulesdb", RulesDBClient())
    return TestClient(app_module.app, raise_server_exceptions=False)


def _assert_clean(resp, status, detail):
    assert resp.status_code == status, resp.text
    assert resp.json()["detail"] == detail
    assert "MARKER" not in resp.text and "ali.yilmaz" not in resp.text
    assert "10.0.0.5" not in resp.text


def test_a_system_prompt_write_error_has_a_fixed_detail(admin, monkeypatch):
    monkeypatch.setattr(app_module, "system_prompt_store",
                        SimpleNamespace(save=_raises(OSError(MARKER))))
    resp = admin.put("/admin/system-prompt",
                     json={"content": "Refuse with PII_DETECTED when you see raw PII."})
    _assert_clean(resp, 500, "The system prompt could not be saved.")


@pytest.mark.parametrize("error,status,detail", [
    (AdminInputError("example_text is required."), 422, "example_text is required."),
    (ValueError(MARKER), 422, "The semantic rule request is not valid."),
    (SemanticRuleError(MARKER), 502, "The embedding service did not answer."),
], ids=["reviewed", "library-value-error", "embedding"])
def test_a_semantic_rule_error_has_a_fixed_or_reviewed_detail(admin, monkeypatch,
                                                                error, status, detail):
    monkeypatch.setattr(app_module, "semantic_engine",
                        SimpleNamespace(configured=True, add_rule=_raises(error)))
    resp = admin.post("/admin/semantic-rules",
                      json={"example_text": "x", "action": "BLOCK"})
    _assert_clean(resp, status, detail)


def test_a_semantic_improve_error_has_a_fixed_detail(admin, monkeypatch):
    monkeypatch.setattr(app_module, "semantic_engine", SimpleNamespace(
        configured=True, list_rules=lambda: [], improve=_raises(SemanticRuleError(MARKER))))
    resp = admin.post("/admin/semantic-rules/improve")
    _assert_clean(resp, 502, "Semantic rule could not be processed.")


def test_an_invalid_action_is_named_without_echoing_the_value():
    from orchestrator.semantic_rules import SemanticRuleEngine

    with pytest.raises(AdminInputError) as info:
        SemanticRuleEngine._normalize_action(MARKER)
    assert "MARKER" not in info.value.public_message
    assert info.value.public_message.startswith("action must be one of ")


def test_a_review_queue_value_error_has_a_fixed_detail(admin, monkeypatch):
    monkeypatch.setattr(app_module.rulesdb, "list_review_items", _raises(ValueError(MARKER)))
    _assert_clean(admin.get("/admin/review-queue"), 400,
                  "The review queue request is not valid.")


def test_an_unknown_review_status_is_named_without_echoing_it(admin):
    resp = admin.get("/admin/review-queue", params={"status": MARKER})
    assert resp.status_code == 400
    assert resp.json()["detail"].startswith("unknown review status; use one of ")
    assert "MARKER" not in resp.text


def test_a_pattern_that_does_not_compile_reports_its_position_only(admin):
    pattern = f"({MARKER}"
    with pytest.raises(PatternRejected) as info:
        validate_admin_regex(pattern)
    assert info.value.public_message.startswith("the pattern does not compile (invalid syntax")
    assert "MARKER" not in info.value.public_message
    resp = admin.post("/admin/custom-patterns",
                      json={"entity_type": "EMAIL", "kind": "regex", "value": pattern})
    assert resp.status_code == 422
    assert resp.json()["detail"].startswith("Pattern rejected: the pattern does not compile")
    assert "MARKER" not in resp.text


def test_a_rescan_value_error_has_a_fixed_detail(admin, monkeypatch):
    monkeypatch.setattr(app_module, "storage", SimpleNamespace(get_bytes=lambda key: b"x"))
    monkeypatch.setattr(app_module, "job_store", app_module.JobStore())
    app_module.job_store.create("job-r", status="complete", original_key="orig/doc.png",
                                source_content_type="image/png")
    monkeypatch.setattr(app_module, "_build_visual_detector",
                        lambda: (lambda image, pictures=None: []))
    import redactor.redact as redact_mod

    monkeypatch.setattr(redact_mod, "rescan_region", _raises(ValueError(MARKER)))
    resp = admin.post("/upload/job-r/rescan", json={"page": 0})
    _assert_clean(resp, 400, "The page or region in the request is not valid.")


def test_an_unreachable_upstream_body_carries_no_error_text(monkeypatch):
    server = _middleware("http://127.0.0.1:9", monkeypatch)
    monkeypatch.setattr(mw.requests, "request",
                        _raises(requests.ConnectionError(MARKER)))
    try:
        resp = requests.get(f"{server.url}/echo", headers=_auth(), timeout=10)
    finally:
        server.close()
    assert resp.status_code == 502
    assert resp.json() == {"error": "upstream unavailable"}


def test_describe_failure_never_carries_the_message():
    try:
        raise RuntimeError(f"(PreconditionNotMet) {MARKER}")
    except RuntimeError as exc:
        text = svc.describe_failure(exc)
    assert "paddle PreconditionNotMet" in text
    assert "MARKER" not in text and "ali.yilmaz" not in text and "10.0.0.5" not in text
