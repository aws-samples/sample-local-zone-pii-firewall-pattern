# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Layer 2 as ``ApplyGuardrail`` checks that do not count findings inside known tokens.

``BedrockClient.invoke`` runs the guardrail on the input before the Converse call and
on the reply after it; the Converse call carries no ``guardrailConfig``. A
sensitive-information finding whose match lies, at every occurrence, inside a
``<PII:TYPE:code>`` token in ``known_tokens`` is not counted. Everything else blocks.
Fake Converse and ApplyGuardrail clients, synthetic values only.
"""
from __future__ import annotations

import secrets

import botocore.exceptions
import pytest

from orchestrator import review_queue
from orchestrator.bedrock_client import (
    BedrockClient,
    BedrockError,
    GuardrailInterventionError,
)
from orchestrator.tokenizer import PIITokenizer

GID, VERSION = "gr-layer2", "7"
_TOKENIZER = PIITokenizer(secret_key=secrets.token_hex(16))
ADDRESS_TOKEN = _TOKENIZER.token_for("ADDRESS", "Example Street 1, Testville")
IP_TOKEN = _TOKENIZER.token_for("IP_ADDRESS", "192.0.2.10")
# Characters of the token's code that the guardrail can read as a MAC address.
FRAGMENT = ADDRESS_TOKEN[14:21]


def _pii(etype, match, action="BLOCKED"):
    return {"type": etype, "match": match, "action": action, "detected": True}


def _si(*entities, regexes=()):
    return {"sensitiveInformationPolicy": {"piiEntities": list(entities),
                                           "regexes": list(regexes)},
            "invocationMetrics": {"guardrailProcessingLatency": 40}}


def _intervened(*assessments):
    return {"action": "GUARDRAIL_INTERVENED",
            "outputs": [{"text": "Request blocked by the guardrail."}],
            "assessments": list(assessments)}


_PASS = {"action": "NONE", "outputs": [], "assessments": [{}]}


class _Runtime:
    """``converse`` returns ``reply``; ``apply_guardrail`` returns ``results[source]``
    (or raises ``errors[source]``). Every call is recorded."""

    def __init__(self, reply="Done."):
        self.reply = reply
        self.results = {}
        self.errors = {}
        self.converse_calls = []
        self.guardrail_calls = []

    def converse(self, **kwargs):
        self.converse_calls.append(kwargs)
        return {"stopReason": "end_turn",
                "output": {"message": {"role": "assistant",
                                       "content": [{"text": self.reply}]}}}

    def apply_guardrail(self, **kwargs):
        self.guardrail_calls.append(kwargs)
        source = kwargs["source"]
        if source in self.errors:
            raise self.errors[source]
        return self.results.get(source, _PASS)


def _client(runtime, guardrail_id=GID):
    return BedrockClient(model_id="eu.anthropic.claude-opus-4-8", region="eu-central-1",
                         guardrail_id=guardrail_id, guardrail_version=VERSION,
                         client=runtime)


# --------------------------------------------------------------------------
# Call shape
# --------------------------------------------------------------------------
def test_converse_carries_no_guardrail_config_and_both_sides_are_checked():
    runtime = _Runtime(reply="All good.")
    assert _client(runtime).invoke("hello", history=[
        {"role": "user", "content": "earlier"}, {"role": "assistant", "content": "ok"}]) \
        == "All good."
    (call,) = runtime.converse_calls
    assert "guardrailConfig" not in call
    first, second = runtime.guardrail_calls
    assert (first["guardrailIdentifier"], first["guardrailVersion"], first["source"]) == \
        (GID, VERSION, "INPUT")
    assert first["content"] == [{"text": {"text": t}} for t in ("earlier", "ok", "hello")]
    assert (second["guardrailIdentifier"], second["guardrailVersion"], second["source"]) == \
        (GID, VERSION, "OUTPUT")
    assert second["content"] == [{"text": {"text": "All good."}}]


def test_without_a_guardrail_nothing_is_checked_and_converse_is_unchanged():
    runtime = _Runtime()
    client = _client(runtime)
    client.invoke("variations please", guardrail_id=None, include_system_policy=False)
    (call,) = runtime.converse_calls
    assert "guardrailConfig" not in call
    assert call["messages"] == [{"role": "user", "content": [{"text": "variations please"}]}]
    assert runtime.guardrail_calls == []


def test_the_guarded_text_goes_to_the_guardrail_and_not_the_whole_prompt():
    runtime = _Runtime(reply="CLEAN")
    _client(runtime).invoke("fixed instruction", guard_text="document chunk")
    assert runtime.guardrail_calls[0]["content"] == [{"text": {"text": "document chunk"}}]
    assert "fixed instruction" not in str(runtime.guardrail_calls)


def test_an_input_block_stops_before_the_model_call():
    runtime = _Runtime()
    runtime.results["INPUT"] = _intervened(_si(_pii("EMAIL", "ali@example.test")))
    with pytest.raises(GuardrailInterventionError) as caught:
        _client(runtime).invoke("write to ali@example.test")
    err = caught.value
    assert err.source == "INPUT" and err.model_output is None
    assert err.blocked_text == "Request blocked by the guardrail."
    assert review_queue.guardrail_findings(err.assessments) == [("EMAIL", "ali@example.test")]
    assert GID in err.assessments
    assert runtime.converse_calls == []


def test_an_output_block_carries_the_withheld_reply():
    reply = "Your e-mail is ali@example.test."
    runtime = _Runtime(reply=reply)
    runtime.results["OUTPUT"] = _intervened(_si(_pii("EMAIL", "ali@example.test")))
    with pytest.raises(GuardrailInterventionError) as caught:
        _client(runtime).invoke("what is my e-mail?")
    err = caught.value
    assert err.source == "OUTPUT" and err.model_output == reply
    assert isinstance(err.assessments[GID], list)
    assert review_queue.guardrail_findings(err.assessments) == [("EMAIL", "ali@example.test")]


# --------------------------------------------------------------------------
# Findings inside this request's tokens
# --------------------------------------------------------------------------
def test_an_input_finding_inside_a_known_token_is_not_counted():
    runtime = _Runtime(reply="Noted.")
    runtime.results["INPUT"] = _intervened(_si(_pii("MAC_ADDRESS", FRAGMENT)))
    reply = _client(runtime).invoke(f"Modem MAC\n{ADDRESS_TOKEN}\nFiber",
                                    known_tokens={ADDRESS_TOKEN})
    assert reply == "Noted." and len(runtime.converse_calls) == 1


def test_an_output_finding_inside_a_known_token_is_not_counted():
    reply = f"The device at {IP_TOKEN} is offline; the parcel goes to {ADDRESS_TOKEN}."
    runtime = _Runtime(reply=reply)
    runtime.results["OUTPUT"] = _intervened(
        _si(_pii("IP_ADDRESS", IP_TOKEN[17:27]), _pii("ADDRESS", ADDRESS_TOKEN)))
    assert _client(runtime).invoke(
        "status?", known_tokens=frozenset({IP_TOKEN, ADDRESS_TOKEN})) == reply


def test_a_regex_finding_inside_a_known_token_is_not_counted():
    runtime = _Runtime()
    runtime.results["INPUT"] = _intervened(_si(regexes=[
        {"name": "turkish-tc-kimlik", "match": FRAGMENT, "action": "BLOCKED"}]))
    assert _client(runtime).invoke(f"see {ADDRESS_TOKEN}",
                                   known_tokens=[ADDRESS_TOKEN]) == "Done."


def test_the_same_match_also_outside_a_token_blocks():
    runtime = _Runtime()
    runtime.results["INPUT"] = _intervened(_si(_pii("MAC_ADDRESS", FRAGMENT)))
    with pytest.raises(GuardrailInterventionError) as caught:
        _client(runtime).invoke(f"Address {ADDRESS_TOKEN}, device {FRAGMENT}",
                                known_tokens={ADDRESS_TOKEN})
    assert review_queue.guardrail_findings(caught.value.assessments) == \
        [("MAC_ADDRESS", FRAGMENT)]
    assert runtime.converse_calls == []


def test_a_match_that_reaches_past_the_token_edge_blocks():
    match = ADDRESS_TOKEN[-6:] + " 0532"
    runtime = _Runtime()
    runtime.results["INPUT"] = _intervened(_si(_pii("PHONE", match)))
    with pytest.raises(GuardrailInterventionError):
        _client(runtime).invoke(f"{ADDRESS_TOKEN} 0532 123 45 67",
                                known_tokens={ADDRESS_TOKEN})


def test_clear_pii_next_to_a_token_blocks_and_the_token_finding_is_dropped():
    runtime = _Runtime()
    runtime.results["INPUT"] = _intervened(
        _si(_pii("MAC_ADDRESS", FRAGMENT), _pii("PHONE", "0532 123 45 67")))
    with pytest.raises(GuardrailInterventionError) as caught:
        _client(runtime).invoke(f"Name {ADDRESS_TOKEN}\nPhone: 0532 123 45 67",
                                known_tokens={ADDRESS_TOKEN})
    # Only what blocks reaches the review queue.
    assert review_queue.guardrail_findings(caught.value.assessments) == \
        [("PHONE", "0532 123 45 67")]


def test_a_token_not_issued_for_this_request_blocks():
    other = PIITokenizer(secret_key=secrets.token_hex(16)).token_for("ADDRESS", "x")
    runtime = _Runtime()
    runtime.results["INPUT"] = _intervened(_si(_pii("MAC_ADDRESS", other[14:21])))
    with pytest.raises(GuardrailInterventionError):
        _client(runtime).invoke(f"see {other}", known_tokens={ADDRESS_TOKEN})
    with pytest.raises(GuardrailInterventionError):
        _client(runtime).invoke(f"see {other}")


@pytest.mark.parametrize("forged, match", [
    ("<PII:NAME:ahmetyilmaz05321234567>", "ahmetyilmaz"),
    ("<PII:IBAN:tr330006100519786457841326>", "tr330006100519786457841326"),
    ("<PII:EMAIL:" + "a" * 64 + ">", "a" * 12),
])
def test_a_forged_token_blocks(forged, match):
    runtime = _Runtime()
    runtime.results["INPUT"] = _intervened(_si(_pii("NAME", match)))
    with pytest.raises(GuardrailInterventionError):
        _client(runtime).invoke(f"Record {forged} updated.", known_tokens={ADDRESS_TOKEN})


def test_an_anonymized_finding_outside_a_token_blocks():
    runtime = _Runtime()
    runtime.results["OUTPUT"] = _intervened(
        _si(_pii("EMAIL", "ali@example.test", action="ANONYMIZED")))
    runtime.reply = "Write to ali@example.test."
    with pytest.raises(GuardrailInterventionError):
        _client(runtime).invoke("contact?", known_tokens={ADDRESS_TOKEN})


def test_a_finding_without_a_match_blocks():
    runtime = _Runtime()
    runtime.results["INPUT"] = _intervened(_si({"type": "NAME", "action": "BLOCKED"}))
    with pytest.raises(GuardrailInterventionError):
        _client(runtime).invoke(f"see {ADDRESS_TOKEN}", known_tokens={ADDRESS_TOKEN})


@pytest.mark.parametrize("policy", [
    {"contentPolicy": {"filters": [
        {"type": "PROMPT_ATTACK", "confidence": "HIGH", "action": "BLOCKED"}]}},
    {"topicPolicy": {"topics": [{"name": "denied", "type": "DENY", "action": "BLOCKED"}]}},
    {"wordPolicy": {"customWords": [{"match": "word", "action": "BLOCKED"}]}},
    {"automatedReasoningPolicy": {"findings": [{"invalid": {}}]}},
], ids=["content-filter", "denied-topic", "word-filter", "other-policy"])
def test_any_other_policy_blocks_even_when_the_pii_finding_is_inside_a_token(policy):
    runtime = _Runtime()
    runtime.results["INPUT"] = _intervened({**_si(_pii("MAC_ADDRESS", FRAGMENT)), **policy})
    with pytest.raises(GuardrailInterventionError) as caught:
        _client(runtime).invoke(f"see {ADDRESS_TOKEN}", known_tokens={ADDRESS_TOKEN})
    assert review_queue.guardrail_findings(caught.value.assessments) == []
    if "contentPolicy" in policy:
        assert review_queue.content_filter_findings(caught.value.assessments) == \
            [("PROMPT_ATTACK", None)]


def test_an_intervention_without_an_identifiable_finding_blocks():
    runtime = _Runtime()
    runtime.results["INPUT"] = _intervened({"invocationMetrics": {}})
    with pytest.raises(GuardrailInterventionError):
        _client(runtime).invoke(f"see {ADDRESS_TOKEN}", known_tokens={ADDRESS_TOKEN})


# --------------------------------------------------------------------------
# Fail closed on an ApplyGuardrail error
# --------------------------------------------------------------------------
def _client_error():
    return botocore.exceptions.ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "denied"}}, "ApplyGuardrail")


@pytest.mark.parametrize("source", ["INPUT", "OUTPUT"])
@pytest.mark.parametrize("error", [
    _client_error(), botocore.exceptions.EndpointConnectionError(endpoint_url="https://x"),
    OSError("unreachable"),
], ids=["client-error", "endpoint", "os-error"])
def test_an_apply_guardrail_error_is_a_bedrock_error(source, error):
    runtime = _Runtime()
    runtime.errors[source] = error
    with pytest.raises(BedrockError) as caught:
        _client(runtime).invoke("hello")
    assert not isinstance(caught.value, GuardrailInterventionError)
    assert len(runtime.converse_calls) == (0 if source == "INPUT" else 1)


def test_an_unexpected_guardrail_action_is_a_bedrock_error():
    runtime = _Runtime()
    runtime.results["INPUT"] = {"action": "SOMETHING_ELSE", "assessments": []}
    with pytest.raises(BedrockError):
        _client(runtime).invoke("hello")
    assert runtime.converse_calls == []



def test_the_guardrail_sees_known_tokens_without_their_codes_and_other_tokens_as_written():
    forged = "<PII:NAME:" + "ab" * 32 + ">"
    runtime = _Runtime()
    _client(runtime).invoke(f"Ship to {ADDRESS_TOKEN}; also {forged}", known_tokens={ADDRESS_TOKEN})
    sent = [b["text"]["text"] for call in runtime.guardrail_calls if call["source"] == "INPUT"
            for b in call["content"] if "text" in b]
    assert sent and all(ADDRESS_TOKEN not in t and "<PII:ADDRESS:x>" in t for t in sent)
    assert all(forged in t for t in sent)
    model_text = str(runtime.converse_calls[0]["messages"])
    assert ADDRESS_TOKEN in model_text


EMAIL_TOKEN = _TOKENIZER.token_for("EMAIL", "support-team@example.com")


def test_an_email_finding_on_the_word_before_an_email_token_is_not_counted():
    runtime = _Runtime(reply="Noted.")
    runtime.results["INPUT"] = _intervened(_si(_pii("EMAIL", "QAgentApp")))
    reply = _client(runtime).invoke(f"Requester: app:QAgentApp {EMAIL_TOKEN} -P14",
                                    known_tokens={EMAIL_TOKEN})
    assert reply == "Noted." and len(runtime.converse_calls) == 1


@pytest.mark.parametrize("text, match", [
    # the same word also elsewhere, not before an e-mail token
    (f"app:QAgentApp {EMAIL_TOKEN} and QAgentApp again", "QAgentApp"),
    # a real address in the clear
    (f"jdoe@example.com {EMAIL_TOKEN}", "jdoe@example.com"),
    # not directly before the token
    (f"QAgentApp wrote to {EMAIL_TOKEN}", "QAgentApp"),
])
def test_other_email_findings_next_to_an_email_token_block(text, match):
    runtime = _Runtime(reply="Noted.")
    runtime.results["INPUT"] = _intervened(_si(_pii("EMAIL", match)))
    with pytest.raises(GuardrailInterventionError):
        _client(runtime).invoke(text, known_tokens={EMAIL_TOKEN})
    assert runtime.converse_calls == []


def test_a_name_finding_before_an_email_token_blocks():
    runtime = _Runtime(reply="Noted.")
    runtime.results["INPUT"] = _intervened(_si(_pii("NAME", "Jane")))
    with pytest.raises(GuardrailInterventionError):
        _client(runtime).invoke(f"Jane {EMAIL_TOKEN}", known_tokens={EMAIL_TOKEN})
