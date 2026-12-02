# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""A span whose text policy is IGNORE never shadows an overlapping redacted span.

``tokenizer.resolve_spans`` keeps one of two overlapping spans (the earliest, then the
longest). The upload text path (``_apply_text_policies``) and the /chat path
(``_enforce_layer1_policies``) therefore resolve the ignored spans apart from the
others: an ORGANIZATION (IGNORE by default) around a person's name leaves the NAME
tokenized, and the ignored span is still counted.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from orchestrator import app as app_module
from orchestrator import entity_policy as ep
from rulesdb.client import RulesDBClient
from rulesdb.models import Action

TEXT = "Referred to Ahmet Yılmaz Hospital for review."
NAME = "Ahmet Yılmaz"
ORG = "Ahmet Yılmaz Hospital"


@pytest.fixture()
def policies(monkeypatch):
    """Isolated in-memory Rules DB wired into the app module."""
    monkeypatch.delenv("RULESDB_URL", raising=False)
    client = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", client)
    return SimpleNamespace(rulesdb=client, app=app_module)


def _span(etype, value, text=TEXT):
    start = text.index(value)
    return {"type": etype, "text": value, "start": start, "end": start + len(value)}


def _entities():
    # The ORGANIZATION starts at the same offset and is longer, so it is the span
    # overlap resolution would keep.
    return [_span("ORGANIZATION", ORG), _span("NAME", NAME)]


def test_upload_text_tokenizes_a_name_inside_an_ignored_organization(policies):
    out, mappings, counts = policies.app._apply_text_policies(TEXT, _entities())
    assert NAME not in out
    assert out.endswith(" Hospital for review.")
    assert [(etype, value) for _token, etype, value in mappings] == [("NAME", NAME)]
    assert counts == {ep.PSEUDONYMIZE: 1, ep.IGNORE: 1}


def test_upload_text_reports_edits_for_the_name_only(policies):
    edits = []
    out, _mappings, _counts = policies.app._apply_text_policies(TEXT, _entities(), edits)
    assert len(edits) == 1
    start, end, length = edits[0]
    assert TEXT[start:end] == NAME
    assert out[start:start + length].startswith("<PII:NAME:")


def test_upload_text_masks_a_name_inside_an_ignored_organization(policies):
    policies.rulesdb.add_rule("NAME", action=Action.MASK)
    out, mappings, counts = policies.app._apply_text_policies(TEXT, _entities())
    assert NAME not in out
    assert mappings == []
    assert counts == {ep.MASK: 1, ep.IGNORE: 1}


def test_upload_text_leaves_an_ignored_span_alone_when_nothing_overlaps_it(policies):
    text = "Seen at Acme Clinic."
    out, mappings, counts = policies.app._apply_text_policies(
        text, [_span("ORGANIZATION", "Acme Clinic", text)])
    assert out == text
    assert mappings == []
    assert counts == {ep.IGNORE: 1}


def test_chat_tokenizes_a_name_inside_an_ignored_organization(policies):
    decision = policies.app._enforce_layer1_policies(TEXT, _entities())
    assert decision.blocked is False
    assert NAME not in decision.outbound_text
    assert decision.outbound_text.endswith(" Hospital for review.")
    assert [(etype, value) for _token, etype, value in decision.token_mappings] == [
        ("NAME", NAME)]
    assert decision.applied[Action.TOKENIZE] == 1
    assert decision.applied[Action.IGNORE] == 1
    assert decision.actions == {"ORGANIZATION": Action.IGNORE, "NAME": Action.TOKENIZE}


def test_chat_counts_an_allowed_span_as_allow_and_still_tokenizes_the_name(policies):
    policies.rulesdb.add_rule("ORGANIZATION", action=Action.ALLOW)
    decision = policies.app._enforce_layer1_policies(TEXT, _entities())
    assert NAME not in decision.outbound_text
    assert decision.applied[Action.TOKENIZE] == 1
    assert decision.applied[Action.ALLOW] == 1
    assert decision.applied[Action.IGNORE] == 0


def test_chat_keeps_a_lowercase_name_inside_an_ignored_organization_tokenized(policies):
    text = "referred to ahmet yılmaz hospital today"
    decision = policies.app._enforce_layer1_policies(
        text, [_span("ORGANIZATION", "ahmet yılmaz hospital", text),
               _span("NAME", "ahmet yılmaz", text)])
    assert "ahmet yılmaz" not in decision.outbound_text
    assert decision.applied[Action.TOKENIZE] == 1
    assert decision.applied[Action.IGNORE] == 1
