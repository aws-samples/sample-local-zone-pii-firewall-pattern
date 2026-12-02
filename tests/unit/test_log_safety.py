# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""backend/log_safety.py: a record with a traceback keeps only the exception class.

uvicorn logs an error that escapes an ASGI app as ``logger.error("Exception in ASGI
application\\n", exc_info=exc)`` on ``uvicorn.error``; the test app below reproduces
that call around a FastAPI route, so the filter is checked on the same record shape.
"""
from __future__ import annotations

import io
import logging

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import auth_middleware
import log_safety
import ocr_service
import orchestrator.app as app_module

MARKER = "MARKER-ali.yilmaz@example.com"


@pytest.fixture
def captured():
    """A handler on a fresh logger with the default formatter (which renders a
    traceback when the record still carries one)."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    logger = logging.getLogger("uvicorn.error")
    logger.addHandler(handler)
    log_safety.install(["uvicorn.error"])
    yield logger, stream
    logger.removeHandler(handler)


def test_a_record_with_exc_info_keeps_the_class_name_only(captured):
    logger, stream = captured
    logger.error("x", exc_info=ValueError(MARKER))
    out = stream.getvalue()
    assert "x (ValueError)" in out
    assert MARKER not in out and "Traceback" not in out


def test_a_record_without_exc_info_is_unchanged(captured):
    logger, stream = captured
    logger.warning("plain %s", "message")
    assert stream.getvalue().strip() == "WARNING uvicorn.error: plain message"


def test_an_unhandled_route_error_is_logged_without_its_text(captured):
    _logger, stream = captured
    api = FastAPI()

    @api.get("/boom")
    def boom():
        raise ValueError(MARKER)

    async def server(scope, receive, send):
        # What uvicorn does when the app raises (uvicorn/protocols/http/*_impl.py).
        try:
            await api(scope, receive, send)
        except ValueError as exc:
            logging.getLogger("uvicorn.error").error(
                "Exception in ASGI application\n", exc_info=exc)
            raise

    resp = TestClient(server, raise_server_exceptions=False).get("/boom")
    assert resp.status_code == 500
    out = stream.getvalue()
    assert "Exception in ASGI application" in out and "(ValueError)" in out
    assert MARKER not in out and "Traceback" not in out


def test_install_is_idempotent_and_covers_the_server_loggers():
    log_safety.install(log_safety.SERVER_LOGGERS)
    log_safety.install(log_safety.SERVER_LOGGERS)
    for name in ("", *log_safety.SERVER_LOGGERS):
        logger = logging.getLogger(name or None)
        assert logger.filters.count(log_safety._FILTER) == 1, name
    assert app_module.log_safety is log_safety


@pytest.mark.parametrize("module", [auth_middleware, ocr_service],
                         ids=["auth_middleware", "ocr_service"])
def test_the_standalone_servers_log_request_errors_by_class(module, caplog):
    server = module._Server.__new__(module._Server)
    with caplog.at_level(logging.ERROR):
        try:
            raise ValueError(MARKER)
        except ValueError:
            server.handle_error(None, ("127.0.0.1", 0))
    assert "(ValueError)" in caplog.text
    assert MARKER not in caplog.text


def test_layer2_findings_inside_tokens_are_logged_as_counts_and_types_only(caplog):
    """A finding not counted because it lies inside a token is logged by type and
    count; neither the matched text nor the token appears in the log."""
    import secrets

    from orchestrator.bedrock_client import BedrockClient
    from orchestrator.tokenizer import PIITokenizer

    token = PIITokenizer(secret_key=secrets.token_hex(16)).token_for("ADDRESS", MARKER)
    fragment = token[14:21]

    class _Runtime:
        def converse(self, **_kwargs):
            return {"stopReason": "end_turn",
                    "output": {"message": {"content": [{"text": f"Sent to {token}."}]}}}

        def apply_guardrail(self, **kwargs):
            return {"action": "GUARDRAIL_INTERVENED", "outputs": [{"text": "blocked"}],
                    "assessments": [{"sensitiveInformationPolicy": {"piiEntities": [
                        {"type": "MAC_ADDRESS", "match": fragment, "action": "BLOCKED"},
                        {"type": "ADDRESS", "match": token, "action": "BLOCKED"}]}}]}

    client = BedrockClient(model_id="eu.anthropic.claude-opus-4-8", region="eu-central-1",
                           guardrail_id="gr-log", client=_Runtime())
    with caplog.at_level(logging.DEBUG, logger="orchestrator.bedrock_client"):
        client.invoke(f"Address {token}", known_tokens={token})
    lines = [r.getMessage() for r in caplog.records
             if r.name == "orchestrator.bedrock_client"]
    assert any("INPUT" in line and "2 finding(s)" in line
               and "ADDRESS=1" in line and "MAC_ADDRESS=1" in line for line in lines)
    assert any("OUTPUT" in line and "2 finding(s)" in line for line in lines)
    assert fragment not in caplog.text and token not in caplog.text
    assert MARKER not in caplog.text
