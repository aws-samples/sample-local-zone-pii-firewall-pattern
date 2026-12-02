# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Layer 2 does not count a NAME finding of field label words only.

A form label (``Öğrenci / Student``, ``Rehberlik Notu``, ``Patient Name``) names a
field; the value after it is the personal data. A NAME finding whose every occurrence,
grown to whole words, holds label words only is not counted; a finding with any other
word, a digit or a token blocks, and so does a finding of another type. Fake
Converse and ApplyGuardrail clients, synthetic values only.
"""
from __future__ import annotations

import secrets

import pytest

from orchestrator import field_labels, review_queue
from orchestrator.bedrock_client import BedrockClient, GuardrailInterventionError
from orchestrator.tokenizer import PIITokenizer

GID, VERSION = "gr-labels", "3"
_TOKENIZER = PIITokenizer(secret_key=secrets.token_hex(16))
NAME_TOKEN = _TOKENIZER.token_for("NAME", "Ali Demir")

PAGE = (f"ÖĞRENCI BILGILERI Öğrenci / Student {NAME_TOKEN} VELI VE İLETIŞIM Kayıt Yılı 2021 "
        "Okul Örnek Anadolu Lisesi "
        "Rehberlik Notu Öğrenci akademik olarak başarılıdır.")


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


def _invoke(text, *entities):
    runtime = _Runtime(_intervened(*entities))
    client = BedrockClient(model_id="eu.anthropic.claude-opus-4-8", region="eu-central-1",
                           guardrail_id=GID, guardrail_version=VERSION, client=runtime)
    return client.invoke("Check the next block.", guard_text=text,
                         known_tokens={NAME_TOKEN}), runtime


@pytest.mark.parametrize("match", ["tu Öğrenci", "Öğrenci", "Öğrenci / Student",
                                   "Notu Öğrenci", "ÖĞRENCI BILGILERI", "İLETIŞIM",
                                   "Kayıt Y"])
def test_a_name_finding_of_label_words_only_is_not_counted(match):
    reply, runtime = _invoke(PAGE, _pii("NAME", match))
    assert reply == "CLEAN" and len(runtime.converse_calls) == 1


@pytest.mark.parametrize("text, match", [
    ("Rehberlik Notu Öğrenci Ali Demir akademik olarak başarılıdır.", "Öğrenci Ali Demir"),
    ("Öğrenci / Student Ali Demir", "Student Ali"),
    ("Patient Name: Martha Rivera", "Name: Martha Rivera"),
    ("Veli Ayşe Demir aradı.", "Veli"),
    ("Anne Adı: Ayşe", "Anne"),
    ("Öğrenci 2024-IST-12345", "Öğrenci 2024"),
    (f"Öğrenci {NAME_TOKEN[:-3]}", f"Öğrenci {NAME_TOKEN[:12]}"),
])
def test_a_name_finding_with_any_other_word_blocks(text, match):
    with pytest.raises(GuardrailInterventionError) as caught:
        _invoke(text, _pii("NAME", match))
    assert review_queue.guardrail_findings(caught.value.assessments) == [("NAME", match)]


def test_the_same_label_word_also_inside_a_name_blocks():
    """Every occurrence counts: 'Hasta' as a label and inside 'Hastaoğlu' (grown to the
    whole word, not a label) blocks."""
    with pytest.raises(GuardrailInterventionError):
        _invoke("Hasta bilgileri: Mehmet Hastaoğlu", _pii("NAME", "Hasta"))


def test_a_label_finding_of_another_type_blocks():
    with pytest.raises(GuardrailInterventionError):
        _invoke(PAGE, _pii("ADDRESS", "Öğrenci"))


def test_a_label_finding_next_to_clear_pii_still_blocks_on_the_pii():
    text = "Rehberlik Notu Öğrenci akademik. Telefon 0532 123 45 67"
    with pytest.raises(GuardrailInterventionError) as caught:
        _invoke(text, _pii("NAME", "tu Öğrenci"), _pii("PHONE", "0532 123 45 67"))
    assert review_queue.guardrail_findings(caught.value.assessments) == \
        [("PHONE", "0532 123 45 67")]


def test_label_words_leave_out_given_names_and_surnames():
    for word in ("Anne", "Veli", "Uzman", "Ali", "Demir", "Kaya"):
        assert not field_labels.is_label_word(word)
    for word in ("Öğrenci", "ÖĞRENCI", "Adı", "Soyadı", "Patient", "Name", "Notu"):
        assert field_labels.is_label_word(word)
    assert not field_labels.only_label_words("")
    assert not field_labels.only_label_words("Name 12")


@pytest.mark.parametrize("text, match", [
    ("Gross Description: 1 (A) Paraffin Block", "Gross"),
    ("Specimen Information\nGross Description: 1 (A) Paraffin Block", "Gross Description"),
    ("Pathologic Diagnosis: Left breast", "Pathologic"),
    ("Makroskopi Açıklaması: 2 parça doku", "Makroskopi"),
])
def test_a_name_finding_inside_a_colon_label_of_field_words_is_not_counted(text, match):
    reply, runtime = _invoke(text, _pii("NAME", match))
    assert reply == "CLEAN" and len(runtime.converse_calls) == 1


@pytest.mark.parametrize("text, match", [
    ("Report reviewed by Dr. Gross today.", "Gross"),
    ("Gross Description: 1 (A). Seen by Dr. Gross.", "Gross"),
    ("Martha Rivera Notes: stable", "Martha Rivera"),
    ("Gross Martha Description: none", "Gross Martha"),
    ("Gross\nDescription: none", "Gross"),
])
def test_a_field_word_outside_a_colon_label_blocks(text, match):
    with pytest.raises(GuardrailInterventionError):
        _invoke(text, _pii("NAME", match))


@pytest.mark.parametrize("text, match", [
    ("Fax: <PII:PHONE:ab12> CLIA 05D2047316 • CAP 8264013", "05"),
    ("CLIA 05D2047316 • CAP 8264013 • ISO 15189:2012", "8264013"),
    ("ISO 15189:2012 accredited", "15189"),
])
def test_a_finding_inside_an_accreditation_number_is_not_counted(text, match):
    reply, runtime = _invoke(text, _pii("PHONE", match))
    assert reply == "CLEAN" and len(runtime.converse_calls) == 1


@pytest.mark.parametrize("text, match", [
    ("CLIA 05D2047316, call 0532 111 22 33", "0532 111 22 33"),
    ("CAP 8264013 and patient phone 8264013", "8264013"),
    ("Phone 03 444 55 66", "03"),
])
def test_a_finding_outside_an_accreditation_number_blocks(text, match):
    with pytest.raises(GuardrailInterventionError):
        _invoke(text, _pii("PHONE", match))
