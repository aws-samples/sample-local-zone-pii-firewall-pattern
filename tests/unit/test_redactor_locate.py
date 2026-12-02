# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Unit tests for the redactor's vision-value locator (pure; no PIL/network)."""
from __future__ import annotations

from redactor.redact import _locate_values


def test_locates_values_with_offsets():
    text = "Contact Ada Lovelace at ada@example.com or +90 212 555 1122."
    findings = [
        {"type": "NAME", "text": "Ada Lovelace"},
        {"type": "EMAIL", "text": "ada@example.com"},
    ]
    out = _locate_values(text, findings, used=[])
    by_type = {e["type"]: e for e in out}
    assert text[by_type["NAME"]["start"]:by_type["NAME"]["end"]] == "Ada Lovelace"
    assert text[by_type["EMAIL"]["start"]:by_type["EMAIL"]["end"]] == "ada@example.com"


def test_respects_used_spans():
    text = "Ada and Ada"
    used = [(0, 3)]  # first "Ada" already covered by a text-detector entity
    out = _locate_values(text, [{"type": "NAME", "text": "Ada"}], used)
    assert len(out) == 1
    assert out[0]["start"] == 8  # only the second occurrence is located


def test_drops_absent_values():
    # A value the vision model reports but which is not present in the OCR text
    # cannot be mapped to a word box, so it is dropped.
    out = _locate_values("no pii here", [{"type": "NAME", "text": "Bob Smith"}], [])
    assert out == []


def test_longest_first_prevents_substring_theft():
    text = "John Smith"
    findings = [{"type": "NAME", "text": "John"}, {"type": "NAME", "text": "John Smith"}]
    out = _locate_values(text, findings, [])
    assert len(out) == 1
    assert out[0]["text"] == "John Smith"
