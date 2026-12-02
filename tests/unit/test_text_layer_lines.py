# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Text-layer page text keeps the page's lines (redactor.redact._build_page_text)."""
from redactor import redact as rd
from orchestrator import layer1_patterns as lp

# (x0, y0, x1, y1, word, block_no, line_no, word_no), as fitz page.get_text("words")
_WORDS = [
    (0, 0, 10, 5, "Name:", 0, 0, 0), (11, 0, 30, 5, "PATIENT", 0, 0, 1),
    (31, 0, 45, 5, "TEST", 0, 0, 2),
    (0, 6, 10, 11, "Date", 0, 1, 0), (11, 6, 15, 11, "of", 0, 1, 1),
    (16, 6, 30, 11, "Birth:", 0, 1, 2),
    (0, 20, 30, 25, "PATIENT:", 1, 0, 0), (31, 20, 50, 25, "PATIENT", 1, 0, 1),
    (51, 20, 60, 25, "TEST", 1, 0, 2),
]


def test_lines_are_joined_with_line_breaks_and_offsets_hold():
    words, text = rd._build_page_text(_WORDS, 2.0)
    assert text == "Name: PATIENT TEST\nDate of Birth:\nPATIENT: PATIENT TEST"
    assert [w.text for w in words] == [w[4] for w in _WORDS]
    for word in words:
        assert text[word.start:word.end] == word.text
    assert words[1].bbox == (22.0, 0.0, 60.0, 10.0)


def test_the_label_pattern_sees_each_field_on_its_own_line():
    _words, text = rd._build_page_text(_WORDS, 1.0)
    names = [e["text"] for e in lp.detect(text) if e["type"] == "NAME"]
    assert names == ["PATIENT TEST", "PATIENT TEST"]


def test_words_without_line_numbers_are_joined_with_spaces():
    words, text = rd._build_page_text([(0, 0, 1, 1, "a"), (2, 0, 3, 1, "b")], 1.0)
    assert text == "a b" and [w.start for w in words] == [0, 2]
