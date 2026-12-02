# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The token hash format: 64 hex characters with no run of more than three digits.

Bedrock Guardrails read a 16-character hash as an e-mail, user name, phone or
password often enough to block a clean document, and a long digit run in a hash as
a card number. These tests pin the format the tokenizer mints and its round trip.
"""
from __future__ import annotations

import re
import secrets

import pytest

from orchestrator import tokenizer as tok
from orchestrator.tokenizer import PIITokenizer, TOKEN_RE, break_digit_runs
from sessionsdb.client import _preview
from throwaway import _throwaway_secret

KEY = _throwaway_secret()
OTHER_KEY = _throwaway_secret()

_RUN = re.compile(r"\d{%d,}" % (tok.MAX_DIGIT_RUN + 1))


def test_a_token_has_a_64_character_hash_without_a_long_digit_run():
    t = PIITokenizer(secret_key=secrets.token_hex(16))
    for i in range(500):
        token = t.token_for("EMAIL", f"user{i}@example.com")
        match = TOKEN_RE.fullmatch(token)
        assert match and match.group(1) == "EMAIL"
        digest = match.group(2)
        assert len(digest) == tok.DEFAULT_TOKEN_LENGTH == 64
        assert not _RUN.search(digest), digest


def test_tokens_stay_deterministic_distinct_and_rehydratable():
    t = PIITokenizer(secret_key=KEY)
    a = t.token_for("NAME", "Ayse Kaya")
    assert a == t.token_for("NAME", "Ayse Kaya") == \
        PIITokenizer(secret_key=KEY).token_for("NAME", "Ayse Kaya")
    assert a != t.token_for("NAME", "Ayse Kayа")  # a Cyrillic "а"
    assert a != t.token_for("EMAIL", "Ayse Kaya")
    text, mappings = t.tokenize_capturing(
        "Ayse Kaya wrote", [{"type": "NAME", "start": 0, "end": 9, "text": "Ayse Kaya"}])
    assert text == f"{a} wrote"
    assert t.detokenize_with(text, {tok_: value for tok_, _t, value in mappings}) == \
        "Ayse Kaya wrote"


@pytest.mark.parametrize("digest, expected", [
    ("1234abcd", "123eabcd"),        # the 4th digit of a run becomes a letter
    ("0000000", "000a000"),          # and the run counts again from there
    ("12a3456789", "12a345a789"),
    ("abcdef", "abcdef"),
    ("987", "987"),
])
def test_break_digit_runs(digest, expected):
    out = break_digit_runs(digest)
    assert out == expected
    assert len(out) == len(digest) and re.fullmatch(r"[0-9a-f]*", out)
    assert not _RUN.search(out)


def test_a_shorter_token_length_still_works():
    token = PIITokenizer(secret_key=OTHER_KEY, token_length=16).token_for("PHONE", "+90 532 000 0000")
    assert len(TOKEN_RE.fullmatch(token).group(2)) == 16


def test_a_title_preview_keeps_a_straddling_token_whole():
    token = PIITokenizer(secret_key=OTHER_KEY).token_for("EMAIL", "ali@example.com")
    title = _preview(f"reach me at {token} today please, and more words follow here")
    assert token in title and title.endswith("\u2026")
    short = _preview("word " * 40)
    assert len(short) == 80 and short.endswith("\u2026")
