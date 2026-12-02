# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Per-entity-type policy on the /upload path.

Before this wiring, ``/upload`` ignored per-type policy completely: ``redact_document``
boxed every text entity and blurred a fixed set of visual types, then the extracted
text was tokenized unconditionally. ``rulesdb.get_action`` was reached only from
``_resolve_action``, which only ``/chat`` called -- so a policy configured in the admin
console had no effect whatsoever on documents.

Two surfaces are covered here:
  * the page IMAGE, via the resolver handed to ``redact_document``
  * the extracted TEXT, via ``_apply_text_policies`` -- the only surface on which
    ``mask`` and ``pseudonymize`` differ
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from orchestrator import app as app_module
from orchestrator import entity_policy as ep
from rulesdb.client import RulesDBClient
from rulesdb.models import Action


@pytest.fixture()
def policies(monkeypatch):
    """Isolated in-memory Rules DB wired into the app module."""
    monkeypatch.delenv("RULESDB_URL", raising=False)
    client = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", client)
    return SimpleNamespace(rulesdb=client, app=app_module)


# --------------------------------------------------------------------------
# The page image surface
# --------------------------------------------------------------------------
def test_taxonomy_defaults_drive_the_image_when_nothing_is_configured(policies):
    resolve = policies.app._build_image_policy_resolver()
    # Visual categories blur.
    assert resolve("FACE") == "blur"
    assert resolve("SIGNATURE") == "blur"
    # Identifiers are boxed.
    assert resolve("TC_KIMLIK") == "box"
    # pseudonymize collapses to a box: it cannot be drawn onto pixels.
    assert resolve("NAME") == "box"
    assert resolve("EMAIL") == "box"
    # 'ignore' types are left alone.
    assert resolve("COUNTRY") == "skip"
    assert resolve("AGE") == "skip"
    # CITY is pseudonymized on text, so it is boxed on the image.
    assert resolve("CITY") == "box"


def test_a_configured_policy_changes_the_image_treatment(policies):
    policies.rulesdb.add_rule("COUNTRY", action=Action.BLOCK)
    policies.rulesdb.add_rule("FACE", action=Action.IGNORE)
    resolve = policies.app._build_image_policy_resolver()
    assert resolve("COUNTRY") == "box"  # was skip by default
    assert resolve("FACE") == "skip"    # was blur by default


def test_the_resolver_normalizes_aliases(policies):
    """A policy saved for IBAN must apply to the name the detector actually emits."""
    policies.rulesdb.add_rule("IBAN", action=Action.IGNORE)
    resolve = policies.app._build_image_policy_resolver()
    assert resolve("IBAN") == "skip"
    assert resolve("INTERNATIONAL_BANK_ACCOUNT_NUMBER") == "skip"
    assert resolve("IBAN_TR") == "skip"


def test_unknown_types_are_boxed_on_the_image(policies):
    """Fail safe: an unclassified value is covered opaquely rather than left readable.

    Note this differs from the TEXT surface deliberately -- see
    ``_UNKNOWN_TYPE_TEXT_ACTION``.
    """
    resolve = policies.app._build_image_policy_resolver()
    assert resolve("OTHER") == "box"
    assert resolve("SOMETHING_NEW") == "box"


def test_the_resolver_memoizes_per_upload(policies, monkeypatch):
    """A document can carry hundreds of spans; the policy must be read once per type."""
    calls = []
    real = policies.rulesdb.get_image_action

    def counting(entity_type, department=None, *, default=None):
        calls.append(entity_type)
        return real(entity_type, department, default=default)

    # The page image reads the IMAGE action only.
    monkeypatch.setattr(policies.app.rulesdb, "get_image_action", counting)
    resolve = policies.app._build_image_policy_resolver()
    for _ in range(25):
        resolve("NAME")
        resolve("TR_PHONE")   # an alias of PHONE
        resolve("PHONE")
    # NAME and PHONE -- the two DISTINCT canonical types, once each.
    assert sorted(calls) == ["NAME", "PHONE"]


def test_each_upload_gets_a_fresh_resolver(policies):
    """Memoization must not outlive the upload, or a policy change would need a
    restart to take effect."""
    first = policies.app._build_image_policy_resolver()
    assert first("COUNTRY") == "skip"

    policies.rulesdb.add_rule("COUNTRY", action=Action.BLOCK)
    assert first("COUNTRY") == "skip"                               # cached, as designed
    assert policies.app._build_image_policy_resolver()("COUNTRY") == "box"  # next upload


# --------------------------------------------------------------------------
# The extracted text surface
# --------------------------------------------------------------------------
def test_pseudonymize_yields_a_reversible_token(policies):
    text = "Patient Orkun Tor was seen today."
    entities = [{"type": "NAME", "text": "Orkun Tor", "start": 8, "end": 17}]
    out, mappings, counts = policies.app._apply_text_policies(text, entities)
    assert "Orkun Tor" not in out
    assert "<PII:NAME:" in out
    assert len(mappings) == 1
    token, etype, value = mappings[0]
    assert etype == "NAME" and value == "Orkun Tor" and token in out
    assert counts == {ep.PSEUDONYMIZE: 1}


def test_mask_is_irreversible_and_leaves_no_mapping(policies):
    policies.rulesdb.add_rule("NAME", action=Action.MASK)
    text = "Patient Orkun Tor was seen today."
    entities = [{"type": "NAME", "text": "Orkun Tor", "start": 8, "end": 17}]
    out, mappings, counts = policies.app._apply_text_policies(text, entities)
    assert "Orkun Tor" not in out
    assert "<PII:" not in out
    assert mappings == []          # nothing to re-hydrate: the value is gone
    assert "*" in out
    assert counts == {ep.MASK: 1}


def test_ignore_passes_the_value_through_untouched(policies):
    text = "The clinic is in Türkiye."
    entities = [{"type": "COUNTRY", "text": "Türkiye", "start": 17, "end": 24}]
    out, mappings, counts = policies.app._apply_text_policies(text, entities)
    assert out == text             # COUNTRY defaults to ignore
    assert mappings == []
    assert counts == {ep.IGNORE: 1}


def test_block_masks_the_text_rather_than_failing_the_document(policies):
    """A document is not rejected on a BLOCK type: the rendition is already correct and
    the value is destroyed irreversibly here instead."""
    text = "TC 12345678901 on file."
    entities = [{"type": "TC_KIMLIK", "text": "12345678901", "start": 3, "end": 14}]
    out, mappings, counts = policies.app._apply_text_policies(text, entities)
    assert "12345678901" not in out
    assert "<PII:" not in out      # NOT a reversible token
    assert mappings == []
    assert counts == {ep.BLOCK: 1}


def test_blur_type_reported_as_text_is_masked_not_passed_through(policies):
    """BLUR has no text form. Folding it to a pass-through would leak the raw value
    whenever the vision model reported a visual type as a text span."""
    text = "Signature: Orkun Tor"
    entities = [{"type": "SIGNATURE", "text": "Orkun Tor", "start": 11, "end": 20}]
    out, mappings, counts = policies.app._apply_text_policies(text, entities)
    assert "Orkun Tor" not in out
    assert mappings == []
    assert counts == {ep.MASK: 1}


def test_mixed_policies_in_one_document_stay_offset_safe(policies):
    """Right-to-left application over resolved spans: every value must be replaced
    correctly even though each replacement changes the string length."""
    policies.rulesdb.add_rule("ADDRESS", action=Action.MASK)
    text = "Orkun Tor, ali@example.com, Türkiye, Bagdat Caddesi 5"
    entities = [
        {"type": "NAME", "text": "Orkun Tor", "start": 0, "end": 9},
        {"type": "EMAIL", "text": "ali@example.com", "start": 11, "end": 26},
        {"type": "COUNTRY", "text": "Türkiye", "start": 28, "end": 35},
        {"type": "ADDRESS", "text": "Bagdat Caddesi 5", "start": 37, "end": 53},
    ]
    out, mappings, counts = policies.app._apply_text_policies(text, entities)
    assert "Orkun Tor" not in out
    assert "ali@example.com" not in out
    assert "Bagdat Caddesi 5" not in out
    assert "Türkiye" in out                      # ignored, so preserved
    assert counts[ep.PSEUDONYMIZE] == 2          # NAME + EMAIL
    assert counts[ep.MASK] == 1                  # ADDRESS
    assert counts[ep.IGNORE] == 1                # COUNTRY
    assert len(mappings) == 2


def test_no_entities_is_a_no_op(policies):
    out, mappings, counts = policies.app._apply_text_policies("nothing here", [])
    assert out == "nothing here"
    assert mappings == [] and counts == {}
