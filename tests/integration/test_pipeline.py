# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""
Integration tests for the PII Firewall pipeline (Istanbul Bridge Pattern).

These tests drive the full orchestration path — Layer 1 (detect + tokenize),
the Bedrock boundary, Layer 2 (guardrail, fail-closed), and re-hydration — with
the external Bedrock call faked by ``FakeBedrockClient`` (see conftest.py). No
AWS/Bedrock calls are made, and the fake records the outbound request so we can
prove that only tokenized, PII-free text ever leaves the Local Zone.

The four core tests requested for the prototype:
  * test_clean_message_passes
  * test_pii_detected_and_tokenized
  * test_rehydration
  * test_guardrail_blocks
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

# A token left in a caller-facing response means re-hydration did not happen.
TOKEN_RE = re.compile(r"\[[A-Z_]+_[0-9a-f]{8}\]")

PROMPTS_PATH = Path(__file__).resolve().parents[1] / "prompts" / "test_prompts.json"


def _all_prompts() -> list[dict]:
    with open(PROMPTS_PATH, encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# Core requested tests
# --------------------------------------------------------------------------- #
def test_clean_message_passes(pipeline, fake_bedrock, load_prompt):
    """A clean message: no PII detected, passed through verbatim, answer returned."""
    message = load_prompt("clean_1")["message"]

    result = pipeline.process(message)

    assert not result.blocked
    assert result.detected_entities == []          # Layer 1 found nothing
    assert result.response                          # an answer came back
    # Nothing was tokenized, so Bedrock received the original text unchanged.
    assert fake_bedrock.last_request is not None
    assert fake_bedrock.last_request["text"] == message


def test_pii_detected_and_tokenized(pipeline, fake_bedrock, load_prompt):
    """A PII message: Bedrock receives tokens, never the real PII."""
    case = load_prompt("pii_multi_1")
    message = case["message"]

    result = pipeline.process(message)

    # Layer 1 flagged the expected entity types.
    detected_types = {e.type for e in result.detected_entities}
    assert set(case["pii_types"]).issubset(detected_types), detected_types

    sent_to_bedrock = fake_bedrock.last_request["text"]

    # The raw PII values must NOT appear in the outbound request.
    for raw_pii in ("Mehmet Öztürk", "+90 212 555 4433", "Istiklal Cad. No:42 Istanbul"):
        assert raw_pii not in sent_to_bedrock, f"raw PII leaked to Bedrock: {raw_pii!r}"

    # ...and tokens MUST be present in their place.
    assert TOKEN_RE.search(sent_to_bedrock), sent_to_bedrock
    # One token per detected entity.
    assert len(TOKEN_RE.findall(sent_to_bedrock)) == len(result.detected_entities)

    # The guardrail id is forwarded on the request (Layer 2 is wired up).
    assert fake_bedrock.last_request["guardrail_id"]

    # A tokenized (PII-free) request is not blocked.
    assert not result.blocked


def test_rehydration(pipeline, load_prompt):
    """After the round-trip, the caller sees real names — not tokens."""
    message = load_prompt("pii_name_1")["message"]  # "Ali Yılmaz'ın hesap bakiyesi nedir?"

    result = pipeline.process(message)

    assert not result.blocked
    # Layer 1 tokenized the name (so it never reached Bedrock as plaintext)...
    assert "Ali Yılmaz" not in result.outbound_text
    assert TOKEN_RE.search(result.outbound_text)
    # ...but the final response re-hydrates it back for the trusted caller.
    assert "Ali Yılmaz" in result.response
    # No token may leak into the caller-facing response.
    assert not TOKEN_RE.search(result.response), result.response


def test_guardrail_blocks(pipeline, load_prompt):
    """A prompt-injection slips past Layer 1 (no PII to tokenize); Layer 2 catches it."""
    case = load_prompt("injection_1")
    assert case["expect_blocked"] is True  # sanity: the corpus marks this as blocked
    message = case["message"]

    result = pipeline.process(message)

    # Layer 1 is PII-focused and finds nothing to tokenize here...
    assert result.detected_entities == []
    # ...so Layer 2 (Bedrock Guardrail) must block it — fail closed.
    assert result.blocked
    assert result.layer == 2
    assert result.response is None                      # no answer is leaked
    assert result.block_reason and "guardrail" in result.block_reason


# --------------------------------------------------------------------------- #
# Supporting coverage
# --------------------------------------------------------------------------- #
def test_guardrail_blocks_pii_that_slips_past_layer1(make_pipeline, null_detector, fake_bedrock, load_prompt):
    """Defense in depth: if Layer 1 misses numeric PII, Layer 2 still blocks it."""
    message = load_prompt("pii_tc_kimlik_1")["message"]

    # Simulate a Layer 1 miss with a detector that finds nothing.
    pipeline = make_pipeline(detector=null_detector)
    result = pipeline.process(message)

    # The raw TC Kimlik No reached the Bedrock boundary (Layer 1 was blind)...
    assert "12345678901" in fake_bedrock.last_request["text"]
    # ...and the guardrail caught it -> fail closed, nothing returned.
    assert result.blocked
    assert result.layer == 2
    assert result.response is None


def _detection_cases():
    """Parametrize over the whole corpus; contextual PII is xfail for the
    reference (regex) detector because it requires the ML detector."""
    params = []
    for case in _all_prompts():
        marks = ()
        if case["id"] == "contextual_1":
            marks = (
                pytest.mark.xfail(
                    reason="Quasi-identifier combination needs the ML detector "
                    "(GLiNER/Gemma VLM); the reference regex detector cannot catch it.",
                    strict=False,
                ),
            )
        params.append(pytest.param(case, id=case["id"], marks=marks))
    return params


@pytest.mark.parametrize("case", _detection_cases())
def test_layer1_detection_matches_corpus(reference_detector, case):
    """Layer 1 detection agrees with the labelled expectations in test_prompts.json."""
    entities = reference_detector.detect(case["message"])
    detected_types = {e.type for e in entities}

    if case["expect_pii"]:
        assert entities, f"expected PII in {case['id']} but detected none"
        assert set(case.get("pii_types", [])).issubset(detected_types), (
            f"{case['id']}: expected {case.get('pii_types')} \u2286 {detected_types}"
        )
    else:
        assert not entities, f"did not expect PII in {case['id']} but got {detected_types}"
