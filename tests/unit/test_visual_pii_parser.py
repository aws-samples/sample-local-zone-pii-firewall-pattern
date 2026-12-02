# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Reading the vision model's picture and safety-check answers.

Picture answers: ``{"labels": [...], "description": "..."}``, a bare label list, a word
list, or NONE / []. Labels are mapped leniently; labels that name no personal-data
class do not redact; anything that cannot be read redacts the picture (fail closed).

Safety answers: only a schema-valid {"leak": false} is clean.
"""
from __future__ import annotations

import pytest

from redactor.visual_pii import (
    STATUS_NONE,
    STATUS_OK,
    STATUS_OTHER,
    STATUS_UNREADABLE,
    clean_description,
    label_of,
    parse_picture_answer,
    parse_safety_answer,
)


def _approx(box, expected, tol=1e-6):
    return all(abs(a - b) <= tol for a, b in zip(box, expected))


@pytest.mark.parametrize("raw, labels", [
    ('{"labels": ["FACE"], "description": "small portrait photo"}', {"FACE"}),
    ('{"labels": ["SIGNATURE", "STAMP"], "description": "signed and stamped"}',
     {"SIGNATURE", "STAMP"}),
    ('{"labels": "PHI", "description": "x-ray"}', {"PHI"}),
    ('```json\n{"labels": ["FACE"], "description": "photo"}\n```', {"FACE"}),
    ('Here you go: {"labels": ["photo of a person"], "description": "portrait"}', {"FACE"}),
    ('["handwritten initials", "official seal"]', {"SIGNATURE", "STAMP"}),
    ("FACE and SIGNATURE", {"FACE", "SIGNATURE"}),
    ('{"labels": ["medical image"], "description": "scan"}', {"PHI"}),
])
def test_labelled_answers_are_read(raw, labels):
    answer = parse_picture_answer(raw)
    assert answer.status == STATUS_OK and set(answer.labels) == labels
    assert answer.redact is True


@pytest.mark.parametrize("raw", ["[]", "NONE", "none.", "No", "nothing",
                                 '{"labels": [], "description": "company logo"}'])
def test_none_answers_do_not_redact(raw):
    answer = parse_picture_answer(raw)
    assert answer.status == STATUS_NONE and not answer.labels and answer.redact is False


def test_labels_naming_no_personal_data_class_do_not_redact():
    answer = parse_picture_answer('{"labels": ["LOGO"], "description": "logo"}')
    assert answer.status == STATUS_OTHER and answer.redact is False


@pytest.mark.parametrize("raw", ["", "   ", "I can see something.", '{"labels": 3}',
                                 '{"description": "a face"}', "[1, 2]",
                                 '{"labels": ["FA'])
def test_unreadable_answers_redact_the_picture(raw):
    answer = parse_picture_answer(raw)
    assert answer.status == STATUS_UNREADABLE and answer.redact is True


def test_the_description_is_kept_cleaned_and_capped():
    answer = parse_picture_answer('{"labels": ["FACE"], "description": "a\\u0000b\\n c"}')
    assert answer.description == "a b c"
    assert clean_description("x" * 500) == "x" * 300
    assert clean_description("   ") is None and clean_description(5) is None


def test_an_unreadable_answer_keeps_its_description():
    answer = parse_picture_answer('{"labels": 7, "description": "badge"}')
    assert answer.status == STATUS_UNREADABLE and answer.description == "badge"


@pytest.mark.parametrize("label, expected", [
    ("face", "FACE"), ("Photograph", "FACE"), ("person", "FACE"),
    ("signature", "SIGNATURE"), ("initials", "SIGNATURE"), ("stamp", "STAMP"),
    ("SEAL", "STAMP"), ("phi", "PHI"), ("health data", "PHI"), ("logo", None),
])
def test_labels_are_mapped_leniently(label, expected):
    assert label_of(label) == expected


# --------------------------------------------------------------------------- #
# Safety-check answers
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw", ['{"leak": false}', '{"leak": false, "types": []}',
                                 ' {"leak": false} ', '```json\n{"leak": false}\n```'])
def test_only_a_schema_valid_no_leak_answer_is_clean(raw):
    assert parse_safety_answer(raw).clean is True


@pytest.mark.parametrize("raw", [
    "", "no", "false", "{}", "[]",
    '{"leak": "no"}', '{"leak": 0}', '{"leak": null}',
    'Sure. {"leak": false}', '{"leak": false} Nothing visible.',
    '{"leak": false, "note": "ok"}', '{"leak": false, "types": ["NAME"]}',
    '{"leak": false, "types": "NAME"}', '[{"leak": false}]',
    '{"leak": true, "types": ["FACE"]}',
])
def test_every_other_answer_blocks_the_page(raw):
    assert parse_safety_answer(raw).clean is False


def test_a_reported_leak_carries_its_types_and_box():
    verdict = parse_safety_answer('{"leak": true, "types": ["face", "phone number"], '
                                  '"box": [0.1, 0.2, 0.3, 0.4]}')
    assert not verdict.clean and verdict.reason == "the safety check reported a leak"
    assert verdict.types == ["FACE", "PHONE_NUMBER"]
    assert _approx(verdict.box, (0.1, 0.2, 0.3, 0.4))


def test_a_leak_with_an_unusable_box_still_blocks():
    verdict = parse_safety_answer('{"leak": true, "types": [], "box": [5, 5, 1, 1]}')
    assert not verdict.clean and verdict.box is None
