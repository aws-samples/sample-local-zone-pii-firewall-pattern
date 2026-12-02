# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Endpoint tests for the admin control-plane API (backend/orchestrator/app.py).

These drive the FastAPI app in-process with a fresh in-memory Rules DB and
temp-file system-prompt store per test (so nothing touches the real policy file).
Cognito is disabled, matching the unset-env dev posture, so ``require_admin``
allows the request (its group-enforcement path is exercised separately in prod).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from fastapi.testclient import TestClient

import orchestrator.app as app_module
from orchestrator.app import SystemPromptStore
from rulesdb.client import RulesDBClient


_PROMPT_SEED = (
    "MANDATORY POLICY.\n"
    "If you receive raw PII, respond ONLY with:\n"
    "PII_DETECTED: request refused under data-sovereignty policy.\n"
    "Otherwise use <PII:TYPE:HASH> tokens naturally."
)


@pytest.fixture
def admin(monkeypatch, tmp_path):
    """A TestClient with isolated, in-memory admin state (no Cognito)."""
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    monkeypatch.delenv("RULESDB_AUDIT_RAW", raising=False)

    # Dev mode: no Cognito -> require_admin is a no-op (allows the request).
    monkeypatch.setattr(app_module, "authenticator", None)
    # Fresh, isolated stores per test.
    monkeypatch.setattr(app_module, "rulesdb", RulesDBClient())
    prompt_file = tmp_path / "system_prompt.txt"
    prompt_file.write_text(_PROMPT_SEED, encoding="utf-8")
    monkeypatch.setattr(app_module, "system_prompt_store", SystemPromptStore(prompt_file))

    return SimpleNamespace(client=TestClient(app_module.app), app=app_module)


# --------------------------------------------------------------------------
# policies
# --------------------------------------------------------------------------
def test_get_policies_returns_full_taxonomy(admin):
    resp = admin.client.get("/admin/policies")
    assert resp.status_code == 200
    data = resp.json()
    # The taxonomy is the union of every type any detector can emit (GLINER_LABELS +
    # the vision path's visual categories + legacy type names), so it grew from the
    # original hand-maintained 11. Asserted against the module rather than a literal
    # so adding a type does not mean editing a magic number here.
    from orchestrator import entity_policy

    assert isinstance(data, list) and len(data) == len(entity_policy.TAXONOMY)
    by_type = {p["entity_type"]: p for p in data}
    # A national identifier defaults to block, not to a reversible token.
    assert by_type["TC_KIMLIK"]["action"] == "block"
    assert by_type["EMAIL"]["action"] == "pseudonymize"
    assert by_type["ADDRESS"]["action"] == "pseudonymize"
    # Visual categories have no text setting and blur on the image; a country passes
    # through on both media, and a city is pseudonymized (text) and boxed (image).
    for visual in ("FACE", "SIGNATURE"):
        assert by_type[visual]["text_action"] is None
        assert by_type[visual]["image_action"] == "BLUR"
        assert by_type[visual]["media"] == ["image"]
    assert by_type["COUNTRY"]["action"] == "ignore"
    assert (by_type["COUNTRY"]["text_action"], by_type["COUNTRY"]["image_action"]) == \
        ("IGNORE", "IGNORE")
    assert by_type["CITY"]["action"] == "pseudonymize"
    assert (by_type["CITY"]["text_action"], by_type["CITY"]["image_action"]) == ("TOKENIZE", "BOX")
    assert (by_type["EMAIL"]["text_action"], by_type["EMAIL"]["image_action"]) == ("TOKENIZE", "BOX")
    assert by_type["EMAIL"]["media"] == ["text", "image"]
    assert all(p["enabled"] is True for p in data)
    assert {
        "entity_type", "label", "category", "action", "default_action",
        "enabled", "threshold", "text_action", "image_action", "media",
        "default_text_action", "default_image_action",
    } <= set(data[0])


def test_get_policies_exposes_every_canonical_type_once(admin):
    """No duplicates and no gaps: the console must offer a row per canonical type."""
    from orchestrator import entity_policy

    data = admin.client.get("/admin/policies").json()
    types = [p["entity_type"] for p in data]
    assert len(types) == len(set(types))
    assert set(types) == set(entity_policy.CANONICAL_TYPES)
    # Every row carries a category the console knows how to group under.
    assert {p["category"] for p in data} <= set(entity_policy.CATEGORY_ORDER)


def test_policy_options_lists_actions_and_categories(admin):
    from orchestrator import entity_policy

    body = admin.client.get("/admin/policy-options").json()
    assert body["text_actions"] == ["BLOCK", "MASK", "TOKENIZE", "IGNORE"]
    assert body["image_actions"] == ["BOX", "BLUR", "IGNORE"]
    assert set(body["visual_only_types"]) == {"FACE", "PHOTO", "SIGNATURE", "BIOMETRIC", "STAMP"}
    assert body["actions"] == list(entity_policy.POLICIES)
    assert "blur" not in body["actions"]
    assert body["categories"] == list(entity_policy.CATEGORY_ORDER)
    assert body["default_action"] == "block"
    assert body["image_treatment"] == {"BOX": "box", "BLUR": "blur", "IGNORE": "skip"}


def test_put_policy_updates_and_is_reflected(admin):
    resp = admin.client.put("/admin/policies/EMAIL", json={"action": "BLOCK", "enabled": False})
    assert resp.status_code == 200
    assert resp.json()["action"] == "block"

    by_type = {p["entity_type"]: p for p in admin.client.get("/admin/policies").json()}
    assert by_type["EMAIL"]["action"] == "block"
    assert by_type["EMAIL"]["enabled"] is False


def test_put_policy_mask_maps_to_ui_mask(admin):
    resp = admin.client.put("/admin/policies/ADDRESS", json={"action": "MASK", "enabled": True})
    assert resp.status_code == 200
    assert resp.json()["action"] == "mask"


def test_put_policy_unknown_type_is_404(admin):
    resp = admin.client.put("/admin/policies/NOT_A_TYPE", json={"action": "BLOCK", "enabled": True})
    assert resp.status_code == 404


def test_put_policy_invalid_action_is_422(admin):
    resp = admin.client.put("/admin/policies/EMAIL", json={"action": "NUKE", "enabled": True})
    assert resp.status_code == 422


def test_put_policy_accepts_blur_on_the_image_and_ignore(admin):
    """BLUR is an image action; IGNORE is valid on both media."""
    resp = admin.client.put("/admin/policies/FACE", json={"image_action": "BLUR", "enabled": True})
    assert resp.status_code == 200, resp.text
    assert (resp.json()["text_action"], resp.json()["image_action"]) == (None, "BLUR")

    resp = admin.client.put("/admin/policies/CITY",
                            json={"text_action": "IGNORE", "image_action": "IGNORE"})
    assert resp.status_code == 200
    assert resp.json()["action"] == "ignore"

    by_type = {p["entity_type"]: p for p in admin.client.get("/admin/policies").json()}
    assert by_type["FACE"]["image_action"] == "BLUR"
    assert by_type["FACE"]["text_action"] is None
    assert by_type["CITY"]["text_action"] == "IGNORE"


def test_put_policy_accepts_legacy_alias_and_stores_canonical(admin):
    """A policy saved under the old console key must bind to the canonical type.

    ``VERGI_KIMLIK`` was one of four rows that were dead config: the console stored
    that key while the detector emitted ``TR_TAX_ID``, so the lookup missed and
    enforcement silently fell back to the default.
    """
    resp = admin.client.put(
        "/admin/policies/VERGI_KIMLIK", json={"action": "MASK", "enabled": True}
    )
    assert resp.status_code == 200
    assert resp.json()["entity_type"] == "TR_TAX_ID"

    by_type = {p["entity_type"]: p for p in admin.client.get("/admin/policies").json()}
    assert by_type["TR_TAX_ID"]["action"] == "mask"
    # The alias must NOT appear as a row of its own.
    assert "VERGI_KIMLIK" not in by_type


def test_put_policy_binds_to_the_type_the_detector_emits(admin):
    """What the alias map is for, asserted end to end.

    Saving IBAN=BLOCK must make the action the /chat path resolves for the type the
    detector actually emits (``INTERNATIONAL_BANK_ACCOUNT_NUMBER``) be BLOCK, not a
    TOKENIZE fallback for an unknown key.
    """
    resp = admin.client.put("/admin/policies/IBAN", json={"action": "BLOCK", "enabled": True})
    assert resp.status_code == 200

    resolve = admin.app._resolve_action
    assert resolve("IBAN") == "BLOCK"
    assert resolve("INTERNATIONAL_BANK_ACCOUNT_NUMBER") == "BLOCK"
    assert resolve("IBAN_TR") == "BLOCK"


# --------------------------------------------------------------------------
# email alerts (see tests/unit/test_alert_settings.py for the full behaviour)
# --------------------------------------------------------------------------
def test_alert_settings_default_off_and_empty(admin):
    got = admin.client.get("/admin/alert-settings").json()
    assert got["email_enabled"] is False and got["recipients"] == []


def test_alert_settings_test_endpoint_without_a_topic(admin):
    # No ADMIN_ALERT_TOPIC_ARN in the unit-test environment: the endpoint says so
    # instead of claiming a send (tests/unit/test_alert_settings.py covers a real send).
    resp = admin.client.post("/admin/alert-settings/test")
    assert resp.status_code == 200
    assert resp.json()["status"] == "not_configured"


# --------------------------------------------------------------------------
# system prompt
# --------------------------------------------------------------------------
def test_get_system_prompt_returns_live_content(admin):
    data = admin.client.get("/admin/system-prompt").json()
    assert "PII_DETECTED" in data["content"]
    assert data["version"] == 1
    assert isinstance(data["history"], list) and data["history"]


def test_put_system_prompt_bumps_version_and_persists(admin):
    new = (
        "New policy. Use <PII:TYPE:HASH> tokens naturally. Refuse raw PII with "
        "PII_DETECTED: request refused under data-sovereignty policy."
    )
    resp = admin.client.put("/admin/system-prompt", json={"content": new})
    assert resp.status_code == 200
    data = resp.json()
    assert data["content"] == new
    assert data["version"] == 2
    assert data["history"][0]["content"] == new
    # A subsequent GET reflects the saved content.
    assert admin.client.get("/admin/system-prompt").json()["content"] == new


def test_put_system_prompt_missing_sentinel_is_422(admin):
    resp = admin.client.put("/admin/system-prompt", json={"content": "Be helpful. No sentinel."})
    assert resp.status_code == 422
    # The original prompt is unchanged.
    assert "PII_DETECTED" in admin.client.get("/admin/system-prompt").json()["content"]


def test_put_system_prompt_blank_is_422(admin):
    resp = admin.client.put("/admin/system-prompt", json={"content": "   "})
    assert resp.status_code == 422


# --------------------------------------------------------------------------
# audit + alerts (seed the isolated Rules DB directly)
# --------------------------------------------------------------------------
def test_audit_endpoint_paginates_seeded_rows(admin):
    admin.app.rulesdb.log_detection(
        "sess-x", entities=[{"type": "EMAIL"}], action="TOKENIZE", layer=1
    )
    data = admin.client.get("/admin/audit?page=1&page_size=25").json()
    assert data["page"] == 1 and data["page_size"] == 25
    assert data["total"] >= 1
    assert any(row["request_id"] == "sess-x" for row in data["rows"])
    # ts must be epoch milliseconds (an int) for the UI's Date() rendering.
    assert all(isinstance(row["ts"], int) for row in data["rows"])


def test_alerts_endpoint_surfaces_layer3_block(admin):
    admin.app.rulesdb.log_detection(
        "sess-blk", entities=[{"type": "TC_KIMLIK"}], action="BLOCK", layer=3
    )
    alerts = admin.client.get("/admin/alerts").json()
    assert isinstance(alerts, list)
    match = [a for a in alerts if a["session_id"] == "sess-blk"]
    assert match, "seeded layer-3 block should appear as an alert"
    alert = match[0]
    assert alert["layer"] == 3
    assert alert["entities"] == [{"type": "TC_KIMLIK", "count": 1}]
    assert "TC_KIMLIK" in alert["snippet_masked"]
