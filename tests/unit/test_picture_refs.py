# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Picture references (orchestrator.picture_refs): a redacted picture as a token plus
its description in the document text, shown as the redacted crop when the model puts
the token in its answer. Synthetic images and values only."""
from __future__ import annotations

import io

import pytest

from PIL import Image

from orchestrator import picture_refs as pr
from orchestrator.tokenizer import PIITokenizer
from throwaway import _throwaway_secret

TOKENIZER = PIITokenizer(secret_key=_throwaway_secret())


def _page(width=200, height=100):
    image = Image.new("RGB", (width, height), "white")
    image.paste((10, 20, 30), (50, 20, 90, 60))
    return image


PICTURES = [{"page": 0, "types": ["FACE"], "description": "headshot of a person in a suit.",
             "box": [50.0, 20, 90.0, 60.0]},
            {"page": 0, "types": ["FACE"], "description": "same picture again",
             "box": [50.0, 20, 90.0, 60.0]},
            {"page": 1, "types": ["SIGNATURE", "STAMP"], "description": "", "box": [0, 0, 30, 30]}]


def test_one_reference_per_distinct_picture_with_the_redacted_crop():
    refs = pr.references(PICTURES, [_page(), _page()],
                         lambda t: "blur" if t == "FACE" else "box")
    assert [r["number"] for r in refs] == [0, 1]
    assert refs[0]["redacted"] == "FACE (blurred)"
    assert refs[1]["redacted"] == "SIGNATURE (blacked out), STAMP (blacked out)"
    assert refs[0]["description"] == "headshot of a person in a suit"
    crop = Image.open(io.BytesIO(refs[0]["png"]))
    assert crop.size == (40 + 2 * pr.CROP_MARGIN_PX, 40 + 2 * pr.CROP_MARGIN_PX)


def test_the_lines_carry_the_token_page_description_and_redaction():
    refs = pr.references(PICTURES[:1], [_page()], lambda t: "blur")
    token = TOKENIZER.token_for(pr.IMAGE_TYPE, pr.value_for("job1", 0))
    line = pr.reference_lines(refs, [token])
    assert line == (f"[Picture {token} on page 1: headshot of a person in a suit. "
                    "Redacted in the Local Zone: FACE (blurred).]")
    assert token.startswith("<PII:IMAGE:")


def test_a_reply_token_becomes_a_marker_and_a_same_origin_url():
    token = TOKENIZER.token_for(pr.IMAGE_TYPE, pr.value_for("job1", 3))
    name = TOKENIZER.token_for("NAME", "Ayse Kaya")
    mapping = {token: pr.value_for("job1", 3), name: "Ayse Kaya"}
    sid = "8f1c2e4a-1111-4222-8333-944455556666"
    text, images = pr.split_reply(f"Here {token} shows {name}; again {token}.", mapping, sid)
    assert text == f"Here [[image:0]] shows {name}; again [[image:0]]."
    code = token[len("<PII:IMAGE:"):-1]
    assert images == [{"key": 0, "url": f"/sessions/{sid}/pictures/{code}"}]
    assert pr.token_from_code(code) == token
    unknown = TOKENIZER.token_for(pr.IMAGE_TYPE, "picture:other:1")
    assert pr.split_reply(f"x {unknown}", mapping, sid) == (f"x {unknown}", [])
    assert pr.split_reply(f"x {token}", mapping, None) == (f"x {token}", [])


def test_every_picture_gets_its_own_token():
    tokens = {TOKENIZER.token_for(pr.IMAGE_TYPE, pr.value_for(job, n))
              for job in ("job1", "job2") for n in range(5)}
    assert len(tokens) == 10
    assert pr.token_from_code("../x") is None


def test_a_picture_token_is_shown_as_picture_outside_the_answer():
    token = TOKENIZER.token_for(pr.IMAGE_TYPE, pr.value_for("job1", 0))
    name = TOKENIZER.token_for("NAME", "Ayse Kaya")
    shown = pr.display_map({token: pr.value_for("job1", 0), name: "Ayse Kaya"})
    assert shown[token] == "[picture]" and shown[name] == "Ayse Kaya"


@pytest.mark.parametrize("value, parsed", [
    ("picture:abc-123:4", ("abc-123", 4)),
    ("picture:abc:x", None),
    ("picture:../etc:1", None),
    ("Ayse Kaya", None),
])
def test_only_well_formed_references_resolve(value, parsed):
    assert pr.parse_value(value) == parsed


def test_a_number_in_a_description_is_masked():
    refs = pr.references([{"page": 0, "types": ["STAMP"], "description": "seal with 1234 5678",
                           "box": [50, 20, 90, 60]}], [_page()], lambda t: "box")
    assert refs[0]["description"] == "seal with [NUMBER]"
