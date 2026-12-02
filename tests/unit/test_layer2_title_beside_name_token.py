# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Layer 2 does not count a NAME finding of a title directly beside a name token.

A title or credential (``Dr.``, ``Prof``, ``Sayın``, ``MD``) is not a value, so Layer 1
keeps it outside the NAME span it tokenizes (``orchestrator.layer1_filters``). On a
page where the name next to it is a token the guardrail reads the title itself as a
name (``Hekim Dr. <PII:NAME:...>``). Such a finding is not counted when every
occurrence of the match is title words only and directly beside a person-name token; a
title next to a name in the clear, a title on its own and a finding with any other
word still block. Fake Converse and ApplyGuardrail clients, synthetic values only.
"""
from __future__ import annotations

import secrets

import pytest

from orchestrator import layer1_filters, review_queue
from orchestrator.bedrock_client import BedrockClient, GuardrailInterventionError
from orchestrator.tokenizer import PIITokenizer

GID, VERSION = "gr-titles", "4"
_TOKENIZER = PIITokenizer(secret_key=secrets.token_hex(16))
NAME_TOKEN = _TOKENIZER.token_for("NAME", "Ahmet Kaya")
EMAIL_TOKEN = _TOKENIZER.token_for("EMAIL", "dr.kaya@example.com.tr")

# The clinical fields of a tokenized report page, as Layer 2 evaluates them.
PAGE = ("KLINIK BILGILER Tanı Tip 2 Diyabet (ICD-10: E11.9) "
        f"Hekim Dr. {NAME_TOKEN}, Endokrinoloji "
        "Hastane Örnek Tıp Fakültesi Hastanesi")


def _pii(etype, match):
    return {"type": etype, "match": match, "action": "BLOCKED", "detected": True}


def _intervened(*entities):
    return {"action": "GUARDRAIL_INTERVENED", "outputs": [{"text": "blocked"}],
            "assessments": [{"sensitiveInformationPolicy": {"piiEntities": list(entities),
                                                            "regexes": []}}]}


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


def _invoke(text, *entities, known=(NAME_TOKEN,)):
    runtime = _Runtime(_intervened(*entities))
    client = BedrockClient(model_id="eu.anthropic.claude-opus-4-8", region="eu-central-1",
                           guardrail_id=GID, guardrail_version=VERSION, client=runtime)
    return client.invoke("Check the next block.", guard_text=text,
                         known_tokens=set(known)), runtime


@pytest.mark.parametrize("text, match", [
    (PAGE, "Dr."),
    (PAGE, "Dr"),
    (f"Hekim Prof. Dr. {NAME_TOKEN}", "Prof. Dr."),
    (f"Sayın {NAME_TOKEN}, kaydınız alındı.", "Sayın"),
    (f"{NAME_TOKEN}, MD, Endokrinoloji", "MD"),
    (f"Uzm. Dr.{NAME_TOKEN}", "Dr."),
])
def test_a_title_beside_a_name_token_is_not_counted(text, match):
    reply, runtime = _invoke(text, _pii("NAME", match))
    assert reply == "CLEAN" and len(runtime.converse_calls) == 1


@pytest.mark.parametrize("text, match", [
    ("Hekim Dr. Ahmet Kaya, Endokrinoloji", "Dr."),
    ("Hekim Dr. Ahmet Kaya, Endokrinoloji", "Dr. Ahmet Kaya"),
    (f"Dr. Ahmet Kaya ve {NAME_TOKEN} birlikte baktı.", "Dr."),
    (f"Raporu Dr. {NAME_TOKEN} yazdı, Dr. Ahmet Kaya onayladı.", "Dr."),
    (f"Hekim Dr. {NAME_TOKEN}", "Hekim Dr."),
    (f"Hekim Dr. {NAME_TOKEN}", f"Dr. {NAME_TOKEN[:14]}"),
    ("Hekim Dr. Kaya", "Kaya"),
])
def test_a_title_next_to_a_name_in_the_clear_blocks(text, match):
    with pytest.raises(GuardrailInterventionError) as caught:
        _invoke(text, _pii("NAME", match))
    assert review_queue.guardrail_findings(caught.value.assessments) == [("NAME", match)]


def test_a_title_beside_a_token_of_another_type_blocks():
    """The exception holds for a person-name token: the title belongs to that name."""
    with pytest.raises(GuardrailInterventionError):
        _invoke(f"İletişim Dr. {EMAIL_TOKEN}", _pii("NAME", "Dr."),
                known=(NAME_TOKEN, EMAIL_TOKEN))


def test_a_title_beside_a_name_token_of_another_type_of_finding_blocks():
    with pytest.raises(GuardrailInterventionError):
        _invoke(PAGE, _pii("ADDRESS", "Dr."))


def test_a_title_finding_beside_clear_pii_still_blocks_on_the_pii():
    text = f"Hekim Dr. {NAME_TOKEN}, telefon 0532 123 45 67"
    with pytest.raises(GuardrailInterventionError) as caught:
        _invoke(text, _pii("NAME", "Dr."), _pii("PHONE", "0532 123 45 67"))
    assert review_queue.guardrail_findings(caught.value.assessments) == \
        [("PHONE", "0532 123 45 67")]


def test_title_words_are_titles_credentials_and_report_words_only():
    for segment in ("Dr.", "Dr", "prof", "Prof. Dr.", "MD", "PhD", "Sayın", "Bay",
                    "Uzm", "Op"):
        assert layer1_filters.only_common_words(segment)
    for segment in ("", "Ahmet", "Kaya", "Hekim", "Hasta", "Doktor", "Dr. Ahmet",
                    "Dr 2", "Dr. <PII:NAME:x>"):
        assert not layer1_filters.only_common_words(segment)
