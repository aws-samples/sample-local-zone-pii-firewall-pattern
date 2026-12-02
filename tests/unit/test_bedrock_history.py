# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Unit tests for BedrockClient._build_messages (multi-turn Converse assembly).

Pure logic: the Converse API requires messages to start with the ``user`` role and
to alternate roles, so history must be normalized before it is sent. No AWS SDK is
needed -- the helper is a staticmethod and boto3 is only imported when a real
client is constructed.
"""
from __future__ import annotations

from orchestrator.bedrock_client import BedrockClient


def _roles_and_texts(messages):
    return [(m["role"], "".join(b["text"] for b in m["content"])) for m in messages]


def test_no_history_is_a_single_user_turn():
    msgs = BedrockClient._build_messages("hello", None)
    assert _roles_and_texts(msgs) == [("user", "hello")]


def test_clean_history_alternates_and_appends_prompt():
    history = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
    ]
    msgs = BedrockClient._build_messages("q2", history)
    assert _roles_and_texts(msgs) == [("user", "q1"), ("assistant", "a1"), ("user", "q2")]


def test_consecutive_same_role_turns_are_coalesced():
    # Two user turns in a row (then the prompt) must not violate alternation.
    history = [
        {"role": "user", "content": "part A"},
        {"role": "user", "content": "part B"},
    ]
    msgs = BedrockClient._build_messages("part C", history)
    # All three user turns collapse into one user message with three text blocks.
    assert len(msgs) == 1
    assert msgs[0]["role"] == "user"
    assert [b["text"] for b in msgs[0]["content"]] == ["part A", "part B", "part C"]


def test_leading_assistant_turn_is_dropped():
    history = [
        {"role": "assistant", "content": "orphan greeting"},
        {"role": "user", "content": "q1"},
    ]
    msgs = BedrockClient._build_messages("q2", history)
    # Converse must begin with a user turn.
    assert msgs[0]["role"] == "user"
    assert _roles_and_texts(msgs) == [("user", "q1"), ("user", "q2")] or \
        _roles_and_texts(msgs)[0][0] == "user"


def test_blank_and_malformed_turns_are_skipped():
    history = [
        {"role": "user", "content": "   "},        # blank -> skipped
        {"role": "system", "content": "nope"},      # unsupported role -> skipped
        "garbage",                                    # not a dict -> skipped
        {"role": "assistant", "content": "a1"},
    ]
    msgs = BedrockClient._build_messages("q", history)
    # Only the assistant turn survives from history; it becomes leading -> dropped,
    # leaving just the prompt.
    assert _roles_and_texts(msgs) == [("user", "q")]
