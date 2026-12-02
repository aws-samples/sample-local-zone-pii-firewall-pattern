# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Layer 2 checks a long text in windows (bedrock_client.layer2_parts).

A text longer than LAYER2_WINDOW_CHARS goes to ApplyGuardrail in windows cut at
whitespace (a token is never split); every character is in a window, a block in any
window blocks the call, and a short text is one call as before. Fake clients only.
"""
from __future__ import annotations

import secrets

import pytest

from orchestrator import bedrock_client as bc
from orchestrator.bedrock_client import BedrockClient, GuardrailInterventionError
from orchestrator.tokenizer import PIITokenizer

_TOKENIZER = PIITokenizer(secret_key=secrets.token_hex(16))
TOKEN = _TOKENIZER.token_for("NAME", "Ayse Kaya")


class _Runtime:
    def __init__(self, block_if=None):
        self.block_if = block_if
        self.inputs = []

    def converse(self, **kwargs):
        return {"stopReason": "end_turn",
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}}}

    def apply_guardrail(self, **kwargs):
        text = "".join(b["text"]["text"] for b in kwargs["content"] if "text" in b)
        if kwargs["source"] == "INPUT":
            self.inputs.append(text)
        if self.block_if and self.block_if in text and kwargs["source"] == "INPUT":
            return {"action": "GUARDRAIL_INTERVENED", "outputs": [{"text": "blocked"}],
                    "assessments": [{"sensitiveInformationPolicy": {"piiEntities": [
                        {"type": "PHONE", "match": self.block_if, "action": "BLOCKED"}],
                        "regexes": []}}]}
        return {"action": "NONE", "outputs": [], "assessments": [{}]}


@pytest.fixture(autouse=True)
def _no_pause(monkeypatch):
    monkeypatch.setattr(bc, "LAYER2_WINDOW_PAUSE_S", 0)
    monkeypatch.setattr(bc, "LAYER2_WINDOW_CHARS", 2_000)


def _client(runtime):
    return BedrockClient(model_id="eu.anthropic.claude-opus-4-8", region="eu-central-1",
                         guardrail_id="gr", guardrail_version="1", client=runtime)


def _long_text():
    words = [f"{TOKEN} visited the clinic on day {i}." if i % 7 == 0 else f"line {i} of the report"
             for i in range(400)]
    return " ".join(words)


def test_a_long_text_is_checked_in_windows_that_cover_it_and_keep_tokens_whole():
    runtime = _Runtime()
    text = _long_text()
    assert _client(runtime).invoke("summarize", guard_text=text, known_tokens={TOKEN}) == "ok"
    assert len(runtime.inputs) > 1
    assert all(len(w) <= 2_000 for w in runtime.inputs)
    # The guardrail sees each token of the request without its code (<PII:NAME:x>).
    view = text.replace(TOKEN, "<PII:NAME:x>")
    joined = " ".join(runtime.inputs)
    for word in view.split(" "):
        assert word in joined
    for window in runtime.inputs:
        assert TOKEN not in window
        assert window.count("<PII:") == window.count("<PII:NAME:x>")


def test_a_block_in_any_window_blocks_the_call():
    text = _long_text() + " call me on 0532 111 22 33"
    runtime = _Runtime(block_if="0532 111 22 33")
    with pytest.raises(GuardrailInterventionError):
        _client(runtime).invoke("summarize", guard_text=text, known_tokens={TOKEN})


def test_a_short_text_is_one_call():
    runtime = _Runtime()
    _client(runtime).invoke("hello", known_tokens=())
    assert len(runtime.inputs) == 1
