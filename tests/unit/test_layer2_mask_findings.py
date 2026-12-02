# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Layer 2 does not count a finding whose match is only mask characters.

The ``MASK`` action of a Layer 1 policy replaces a value with asterisks and keeps no
mapping back (``orchestrator.masker``), so what is left carries no personal data. The
guardrail reads a mask as a value of its own in some sentences (``*****`` as a
PASSWORD), and a finding whose match holds no letter and no digit is not counted,
whatever its type. A mask that keeps a character (``a**@example.com``) still blocks.
Fake Converse and ApplyGuardrail clients, synthetic values only.
"""
from __future__ import annotations

import pytest

from orchestrator import review_queue
from orchestrator.bedrock_client import BedrockClient, GuardrailInterventionError
from orchestrator.masker import mask_entity, only_mask_characters

GID, VERSION = "gr-mask", "5"

SENTENCE = "Hastamız ***** bugün kontrole geldi, ona iyi dileklerimi ilet."


def _pii(etype, match):
    return {"type": etype, "match": match, "action": "BLOCKED", "detected": True}


def _intervened(*entities, regexes=()):
    return {"action": "GUARDRAIL_INTERVENED", "outputs": [{"text": "blocked"}],
            "assessments": [{"sensitiveInformationPolicy": {
                "piiEntities": list(entities), "regexes": list(regexes)}}]}


class _Runtime:
    def __init__(self, result):
        self.result = result
        self.converse_calls = []

    def converse(self, **kwargs):
        self.converse_calls.append(kwargs)
        return {"stopReason": "end_turn",
                "output": {"message": {"role": "assistant", "content": [{"text": "CLEAN"}]}}}

    def apply_guardrail(self, **kwargs):
        if kwargs["source"] == "INPUT":
            return self.result
        return {"action": "NONE", "outputs": [], "assessments": [{}]}


def _invoke(text, *entities, regexes=()):
    runtime = _Runtime(_intervened(*entities, regexes=regexes))
    client = BedrockClient(model_id="eu.anthropic.claude-opus-4-8", region="eu-central-1",
                           guardrail_id=GID, guardrail_version=VERSION, client=runtime)
    return client.invoke(text), runtime


@pytest.mark.parametrize("etype", ["PASSWORD", "NAME", "PIN", "USERNAME"])
def test_a_finding_of_mask_characters_only_is_not_counted(etype):
    reply, runtime = _invoke(SENTENCE, _pii(etype, "*****"))
    assert reply == "CLEAN" and len(runtime.converse_calls) == 1


@pytest.mark.parametrize("value, etype", [
    ("Ali Yılmaz", "NAME"), ("1990-05-21", "DATE_OF_BIRTH"),
    ("12345678901", "TC_KIMLIK"), ("AA:BB:CC:DD:EE:FF", "MAC_ADDRESS"),
])
def test_the_mask_of_a_fully_masked_type_is_not_counted(value, etype):
    """Every mask that keeps no letter and no digit passes the same way."""
    mask = mask_entity(value, etype)
    assert only_mask_characters(mask)
    reply, runtime = _invoke(f"Kayıt: {mask}", _pii("PASSWORD", mask))
    assert reply == "CLEAN" and len(runtime.converse_calls) == 1


def test_a_regex_finding_of_mask_characters_only_is_not_counted():
    reply, runtime = _invoke(SENTENCE,
                             regexes=[{"name": "tc-kimlik", "match": "*****",
                                       "action": "BLOCKED"}])
    assert reply == "CLEAN" and len(runtime.converse_calls) == 1


@pytest.mark.parametrize("text, match, etype, reported", [
    ("Posta a**@example.com adresine gönder.", "a**@example.com", "EMAIL", "EMAIL"),
    ("Kart 999* **** **** *999 ile ödendi.", "999* **** **** *999",
     "CREDIT_DEBIT_CARD_NUMBER", "CREDIT_CARD"),
    ("IBAN TR** **** 1326", "TR** **** 1326",
     "INTERNATIONAL_BANK_ACCOUNT_NUMBER", "IBAN"),
    ("Adres B***** C**. No:12", "B***** C**. No:12", "ADDRESS", "ADDRESS"),
])
def test_a_mask_that_keeps_a_character_blocks(text, match, etype, reported):
    with pytest.raises(GuardrailInterventionError) as caught:
        _invoke(text, _pii(etype, match))
    assert review_queue.guardrail_findings(caught.value.assessments) == [(reported, match)]


def test_a_finding_beside_a_mask_still_blocks_on_its_own_value():
    text = "Hastamız ***** için telefon 0532 123 45 67"
    with pytest.raises(GuardrailInterventionError) as caught:
        _invoke(text, _pii("PASSWORD", "*****"), _pii("PHONE", "0532 123 45 67"))
    assert review_queue.guardrail_findings(caught.value.assessments) == \
        [("PHONE", "0532 123 45 67")]


@pytest.mark.parametrize("value", ["*", "*****", "****-**-**", "**:**:**", "*** *** ****"])
def test_mask_characters_only_accepts_a_value_without_a_letter_or_digit(value):
    assert only_mask_characters(value)


@pytest.mark.parametrize("value", ["", "Ali", "a**@x.com", "B*****", "999*999",
                                   "+90 *** *** ****", "-", "   "])
def test_mask_characters_only_rejects_anything_else(value):
    assert not only_mask_characters(value)
