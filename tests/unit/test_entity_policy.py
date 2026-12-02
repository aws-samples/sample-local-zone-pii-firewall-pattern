# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Per-entity-type redaction policy: taxonomy, alias normalization, and the routing
of each policy onto the two enforcement surfaces (page image / extracted text).

The alias map is the point of these tests. Policy lookups key on the detected type
string, and before the map existed four console rows keyed names no detector emits --
``IBAN``, ``CREDIT_CARD``, ``VERGI_KIMLIK``, ``HEALTH_RECORD`` -- so each was dead
config that fell through to the default. A row configured BLOCK enforced TOKENIZE.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from orchestrator import entity_policy as ep


# --------------------------------------------------------------------------
# Taxonomy shape
# --------------------------------------------------------------------------
def test_every_canonical_type_is_unique():
    types = [t for t, _, _, _ in ep.TAXONOMY]
    assert len(types) == len(set(types))


def test_every_type_has_a_label_category_and_valid_default():
    for etype, label, category, default in ep.TAXONOMY:
        assert label and isinstance(label, str), etype
        assert category in ep.CATEGORY_ORDER, etype
        if etype in ep.VISUAL_ONLY_TYPES:
            assert default is None, f"{etype} is image-only and has no text default"
        else:
            assert default in ep.POLICIES, f"{etype} has an unknown default {default!r}"
        assert ep.DEFAULT_IMAGE_ACTIONS[etype] in ep.IMAGE_ACTIONS, etype


def test_visual_categories_are_image_only_and_default_to_blur():
    """Blur is the point of these types: a blurred face is unrecognisable while the
    page stays legible, which an opaque box does not preserve. They have no text
    setting. A stamp is boxed: a blur may leave its name or number readable."""
    assert set(ep.VISUAL_ONLY_TYPES) == {"FACE", "PHOTO", "SIGNATURE", "BIOMETRIC", "STAMP"}
    for etype in ("FACE", "PHOTO", "SIGNATURE", "BIOMETRIC"):
        assert ep.DEFAULT_POLICIES[etype] is None
        assert ep.DEFAULT_IMAGE_ACTIONS[etype] == ep.IMAGE_BLUR
        assert ep.media_for(etype) == ("image",)
    assert ep.DEFAULT_POLICIES["STAMP"] is None
    assert ep.DEFAULT_IMAGE_ACTIONS["STAMP"] == ep.IMAGE_BOX
    assert ep.media_for("seal") == ("image",)


def test_picture_labels_stamp_and_phi_default_to_a_black_box():
    assert ep.default_image_action_for("STAMP") == ep.IMAGE_BOX
    assert ep.normalize_type("PHI") == "HEALTH_RECORD"
    assert ep.default_image_action_for("PHI") == ep.IMAGE_BOX


def test_blur_is_not_a_text_policy_and_text_actions_are_not_image_actions():
    assert "blur" not in ep.POLICIES and "blur" not in ep.TEXT_POLICIES
    assert ep.IMAGE_ACTIONS == ("BOX", "BLUR", "IGNORE")
    assert not {"BLOCK", "MASK", "TOKENIZE"} & set(ep.IMAGE_ACTIONS)


def test_default_image_actions_follow_the_text_defaults():
    """Image default: BOX for text-bearing types, IGNORE where text is IGNORE."""
    for etype, text_default in ep.DEFAULT_POLICIES.items():
        if text_default is None:
            continue
        expected = ep.IMAGE_IGNORE if text_default == ep.IGNORE else ep.IMAGE_BOX
        assert ep.DEFAULT_IMAGE_ACTIONS[etype] == expected, etype
        assert ep.media_for(etype) == ("text", "image"), etype
    assert ep.default_image_action_for("SOMETHING_NEW") == ep.IMAGE_BOX


def test_rulesdb_visual_type_keys_cover_every_alias():
    """``rulesdb.models`` cannot import the taxonomy, so it carries its own list of
    visual-only keys for the migration. It must cover every alias that folds onto a
    visual type, or a legacy alias row would keep a text action."""
    from rulesdb.models import VISUAL_ONLY_TYPES as DB_VISUAL

    expected = set(ep.VISUAL_ONLY_TYPES) | {
        alias for alias, target in ep.TYPE_ALIASES.items() if target in ep.VISUAL_ONLY_TYPES
    }
    assert set(DB_VISUAL) == expected


def test_national_and_financial_identifiers_default_to_block():
    for etype in (
        "TC_KIMLIK", "NATIONAL_ID", "SSN", "PASSPORT_NUMBER", "DRIVER_ID",
        "TR_TAX_ID", "IBAN", "CREDIT_CARD", "BANK_ACCOUNT", "PASSWORD", "PIN",
    ):
        assert ep.DEFAULT_POLICIES[etype] == ep.BLOCK, etype


def test_non_identifying_types_default_to_ignore():
    for etype in ("COUNTRY", "AGE", "GENDER", "URL", "ORGANIZATION"):
        assert ep.DEFAULT_POLICIES[etype] == ep.IGNORE, etype


def test_city_and_state_default_to_pseudonymize():
    for etype in ("CITY", "STATE"):
        assert ep.DEFAULT_POLICIES[etype] == ep.PSEUDONYMIZE, etype
        assert ep.DEFAULT_IMAGE_ACTIONS[etype] == ep.IMAGE_BOX, etype


def test_grouped_taxonomy_covers_every_type_exactly_once():
    grouped = ep.grouped_taxonomy()
    assert [g["category"] for g in grouped] == list(ep.CATEGORY_ORDER)
    flat = [t["entity_type"] for g in grouped for t in g["types"]]
    assert sorted(flat) == sorted(ep.CANONICAL_TYPES)


# --------------------------------------------------------------------------
# Alias normalization -- the four dead policies
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "emitted, canonical",
    [
        # The four rows that were dead config, keyed by what the detectors emit.
        ("INTERNATIONAL_BANK_ACCOUNT_NUMBER", "IBAN"),   # detector.PII_TYPES
        ("IBAN_TR", "IBAN"),                             # masker's alias
        ("CREDIT_DEBIT_CARD_NUMBER", "CREDIT_CARD"),     # detector.PII_TYPES
        ("CREDIT_CARD_NUMBER", "CREDIT_CARD"),           # GLINER_LABELS
        ("VERGI_KIMLIK", "TR_TAX_ID"),                   # the old console key
        ("MEDICAL_RECORD_NUMBER", "PATIENT_ID"),         # GLINER_LABELS
        ("MRN", "PATIENT_ID"),
        ("PHI", "HEALTH_RECORD"),
    ],
)
def test_detector_labels_normalize_onto_console_keys(emitted, canonical):
    assert ep.normalize_type(emitted) == canonical


@pytest.mark.parametrize(
    "emitted, canonical",
    [
        ("PERSON", "NAME"),                  # GLiNER says person, console says NAME
        ("PHONE_NUMBER", "PHONE"),           # GLiNER
        ("TR_PHONE", "PHONE"),               # detector.PII_TYPES
        ("PHONE_TR", "PHONE"),               # masker's alias
        ("PASSPORT", "PASSPORT_NUMBER"),
        ("DRIVER_LICENSE", "DRIVER_ID"),
        ("VEHICLE_IDENTIFICATION_NUMBER", "VEHICLE_ID"),
        ("POSTAL_CODE", "ZIP_CODE"),
        ("PORTRAIT", "PHOTO"),               # redact._BLUR_TYPES
        ("SOCIAL_SECURITY_NUMBER", "SSN"),
        ("CREDIT_DEBIT_CARD_CVV", "CREDIT_CARD_CVV"),
    ],
)
def test_detector_names_fold_onto_canonical_types(emitted, canonical):
    assert ep.normalize_type(emitted) == canonical
    # And the canonical type must be a real taxonomy row, or the fold is pointless.
    assert canonical in ep.DEFAULT_POLICIES


def test_normalization_is_case_and_separator_insensitive():
    """The GLiNER host emits natural-language labels with spaces uppercased; the
    Bedrock and vision prompts emit SCREAMING_SNAKE. Both must land in one place."""
    for variant in ("phone number", "Phone Number", "PHONE-NUMBER", "phone_number",
                    "  PHONE   NUMBER  "):
        assert ep.normalize_type(variant) == "PHONE", variant


def test_unknown_type_is_returned_unmapped_and_defaults_to_block():
    assert ep.normalize_type("OTHER") == "OTHER"
    assert ep.normalize_type("WHAT_IS_THIS") == "WHAT_IS_THIS"
    assert ep.default_policy_for("OTHER") == ep.BLOCK
    assert ep.default_policy_for("WHAT_IS_THIS") == ep.BLOCK


def test_empty_type_is_safe():
    assert ep.normalize_type(None) == "OTHER"
    assert ep.normalize_type("") == "OTHER"
    assert ep.default_policy_for(None) == ep.BLOCK


def test_no_alias_shadows_a_canonical_type():
    """An alias that is itself a canonical key would make one type unreachable."""
    overlap = set(ep.TYPE_ALIASES) & set(ep.DEFAULT_POLICIES)
    assert not overlap, f"aliases collide with canonical types: {sorted(overlap)}"


def test_every_alias_target_is_a_real_canonical_type():
    unknown = {
        target for target in ep.TYPE_ALIASES.values()
        if target not in ep.DEFAULT_POLICIES
    }
    assert not unknown, f"aliases point at unknown types: {sorted(unknown)}"


# --------------------------------------------------------------------------
# Surface routing
# --------------------------------------------------------------------------
def test_image_actions_map_onto_what_the_redactor_draws():
    assert ep.image_treatment("BOX") == "box"
    assert ep.image_treatment("BLUR") == "blur"
    assert ep.image_treatment("IGNORE") == "skip"
    assert ep.image_treatment("ALLOW") == "skip"     # a disabled row draws nothing


def test_unknown_image_action_falls_back_to_a_box():
    assert ep.image_treatment("nonsense") == "box"
    assert ep.image_treatment("") == "box"
    assert ep.image_treatment("MASK") == "box"        # a text action is not drawable


def test_blur_is_not_a_text_treatment():
    """A stray "blur" on the text medium is outside the vocabulary and fails safe."""
    assert ep.text_treatment("blur") == ep.BLOCK


def test_text_treatment_preserves_the_distinction_that_matters():
    assert ep.text_treatment(ep.MASK) == ep.MASK
    assert ep.text_treatment(ep.PSEUDONYMIZE) == ep.PSEUDONYMIZE
    assert ep.text_treatment(ep.IGNORE) == ep.IGNORE
    assert ep.text_treatment(ep.BLOCK) == ep.BLOCK


def test_unknown_policy_fails_safe_to_block_on_text():
    assert ep.text_treatment("nonsense") == ep.BLOCK


# --------------------------------------------------------------------------
# Consistency with the deployed GLiNER label set
# --------------------------------------------------------------------------
def test_gliner_output_types_resolve_to_the_expected_policy_keys():
    """The types the GLiNER host emits are what Layer 1 policy is keyed on. The server's
    built-in fallback label list must match ``DEFAULT_GLINER_LABELS``, and the
    identifiers the policy depends on most must land on their canonical keys."""
    import re

    deploy = _load_deploy_module()
    labels = [x.strip() for x in deploy.DEFAULT_GLINER_LABELS.split(",") if x.strip()]
    fallback = re.search(r'"GLINER_LABELS",\s*(.*?)\)\.split\(","\)',
                         deploy._GLINER_SERVER_PY, re.S)
    assert fallback, "GLiNER server fallback label list not found"
    fallback_labels = "".join(re.findall(r'"([^"]*)"', fallback.group(1))).split(",")
    assert sorted(labels) == sorted(x.strip() for x in fallback_labels if x.strip())

    emitted = {label.upper().replace(" ", "_") for label in labels}
    expected = {
        "PERSON": "NAME",
        "PHONE_NUMBER": "PHONE",
        "TURKISH_IDENTIFICATION_NUMBER": "TC_KIMLIK",
        "IBAN": "IBAN",
        "DATE_OF_BIRTH": "DATE_OF_BIRTH",
        "STREET_ADDRESS": "STREET_ADDRESS",
        "ZIP_CODE": "ZIP_CODE",
        "MEDICAL_RECORD_NUMBER": "PATIENT_ID",
        "ORGANIZATION": "ORGANIZATION",
        "TAX_IDENTIFICATION_NUMBER": "TR_TAX_ID",
        "CREDIT_CARD_NUMBER": "CREDIT_CARD",
        "DRIVER_LICENSE_NUMBER": "DRIVER_ID",
    }
    for raw, canonical in expected.items():
        assert raw in emitted, raw
        assert ep.normalize_type(raw) == canonical, raw


def test_every_visual_blur_type_maps_onto_a_taxonomy_row():
    """The vision path's categories must resolve, or a face falls to the unknown
    default (a box) instead of the blur these types exist for."""
    from redactor.redact import _BLUR_TYPES

    for etype in _BLUR_TYPES:
        canonical = ep.normalize_type(etype)
        assert canonical in ep.DEFAULT_POLICIES, etype
        assert ep.DEFAULT_IMAGE_ACTIONS[canonical] == ep.IMAGE_BLUR, etype


def test_every_gliner_label_maps_onto_a_taxonomy_row():
    """A label the model is asked for that has no policy row would be detected and
    then redacted under the unknown-type default, invisible to the operator."""
    deploy = _load_deploy_module()
    labels = [x.strip() for x in deploy.DEFAULT_GLINER_LABELS.split(",") if x.strip()]
    assert labels, "DEFAULT_GLINER_LABELS is empty"

    unmapped = []
    for label in labels:
        # Mirror what the GLiNER server does to a label on the way out.
        emitted = label.upper().replace(" ", "_")
        if ep.normalize_type(emitted) not in ep.DEFAULT_POLICIES:
            unmapped.append(label)
    assert not unmapped, f"GLiNER labels with no policy row: {unmapped}"


def test_gliner_labels_are_natural_language_not_screaming_snake():
    """GLiNER's label encoder was trained on natural language; "zip code" measurably
    outperforms "ZIP_CODE"."""
    deploy = _load_deploy_module()
    labels = [x.strip() for x in deploy.DEFAULT_GLINER_LABELS.split(",") if x.strip()]
    offenders = [x for x in labels if x != x.lower() or "_" in x]
    assert not offenders, f"labels should be lower-case, space-separated: {offenders}"


def _load_deploy_module():
    """Import scripts/deploy.py without executing its CLI."""
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "scripts" / "deploy.py"
    spec = importlib.util.spec_from_file_location("_deploy_for_policy_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------
# Consistency with the admin console's offline fallback
# --------------------------------------------------------------------------
def _seed_policies_from_ui():
    """Parse ``SEED_POLICIES`` out of admin_ui.html.

    That list is what the console renders when ``/admin`` is unreachable. If it drifts
    from the taxonomy, the offline console shows policies the backend does not have.
    """
    import re

    html_path = (
        Path(__file__).resolve().parents[2]
        / "backend" / "orchestrator" / "admin_ui.html"
    )
    html = html_path.read_text(encoding="utf-8")
    block = re.search(r"const SEED_POLICIES = \[(.*?)\n\];", html, re.DOTALL)
    assert block, "SEED_POLICIES not found in admin_ui.html"
    value = r"(null|'\w+')"
    rows = re.findall(
        r"entity_type:\s*'([A-Z_]+)'.*?"
        r"category:\s*'([^']+)'.*?"
        rf"text_action:\s*{value},\s*image_action:\s*{value},\s*"
        rf"default_text_action:\s*{value},\s*default_image_action:\s*{value}",
        block.group(1),
    )
    assert rows, "could not parse any SEED_POLICIES rows"

    def unquote(v):
        return None if v == "null" else v.strip("'")

    return [(t, c, tuple(unquote(v) for v in rest)) for t, c, *rest in rows]


def test_ui_seed_covers_exactly_the_canonical_taxonomy():
    rows = _seed_policies_from_ui()
    seed_types = [t for t, _, _ in rows]
    assert len(seed_types) == len(set(seed_types)), "duplicate row in SEED_POLICIES"
    assert set(seed_types) == set(ep.CANONICAL_TYPES)


def test_ui_seed_defaults_match_the_backend():
    ui_to_db = {"block": "BLOCK", "mask": "MASK", "pseudonymize": "TOKENIZE", "ignore": "IGNORE"}
    for etype, category, (text, image, default_text, default_image) in _seed_policies_from_ui():
        expected_text = ui_to_db.get(ep.DEFAULT_POLICIES[etype])
        assert default_text == expected_text, etype
        assert default_image == ep.DEFAULT_IMAGE_ACTIONS[etype], etype
        # The offline console should open on the default, not on a stale override.
        assert (text, image) == (default_text, default_image), etype
        assert category == ep.CATEGORIES[etype], etype


def test_ip_and_mac_addresses_default_to_a_mask_without_any_character_kept():
    """A token after an IP or MAC field label reads as the address to the guardrail,
    so these two types are masked by default and the mask keeps separators only."""
    from orchestrator.masker import mask_entity

    for etype, value in (("IP_ADDRESS", "10.20.30.40"), ("MAC_ADDRESS", "AA:BB:CC:DD:EE:FF")):
        assert ep.DEFAULT_POLICIES[etype] == ep.MASK
        assert not any(ch.isalnum() for ch in mask_entity(value, etype))
