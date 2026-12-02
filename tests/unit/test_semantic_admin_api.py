# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Endpoint tests for the semantic-rules admin API (backend/orchestrator/app.py).

Drives the FastAPI app in-process with a configured SemanticRuleEngine (embeddings
injected, the in-zone paraphraser faked) swapped in for the module-level one. Cognito is disabled,
so require_admin allows the request.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from fastapi.testclient import TestClient

import orchestrator.app as app_module
from orchestrator.semantic_rules import SemanticRuleEngine
from vectordb.client import VectorDBClient


class _FakeParaphraser:
    def paraphrase(self, example, intent="", count=4):
        return ["variation one", "variation two"]


class _NoPIIDetector:
    configured = True

    def detect(self, text):
        return []


@pytest.fixture
def admin(monkeypatch):
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)  # dev mode: no auth gate
    engine = SemanticRuleEngine(
        VectorDBClient(dim=3, rules_dim=3),
        embed_fn=lambda t: [1.0, 0.0, 0.0],
        paraphraser=_FakeParaphraser(),
    )
    monkeypatch.setattr(app_module, "semantic_engine", engine)
    # /improve screens each seed and each variation with the Layer 1 detector; this
    # stand-in finds nothing in the synthetic seeds used below.
    monkeypatch.setattr(app_module, "detector", _NoPIIDetector())
    return SimpleNamespace(client=TestClient(app_module.app), engine=engine, app=app_module)


def test_get_settings_and_empty_rules(admin):
    data = admin.client.get("/admin/semantic-rules").json()
    assert data["configured"] is True
    assert data["enabled"] is True
    assert data["count"] == 0
    assert data["rules"] == []
    assert data["model"] == "nomic-embed-text-v1.5"


def test_add_list_delete_rule(admin):
    resp = admin.client.post(
        "/admin/semantic-rules",
        json={"example_text": "appearance near a place", "action": "BLOCK", "description": "d"},
    )
    assert resp.status_code == 200
    rid = resp.json()["rule_id"]
    assert resp.json()["action"] == "BLOCK"

    listing = admin.client.get("/admin/semantic-rules").json()
    assert listing["count"] == 1
    assert listing["rules"][0]["rule_id"] == rid

    deleted = admin.client.delete(f"/admin/semantic-rules/{rid}")
    assert deleted.status_code == 200
    assert admin.client.get("/admin/semantic-rules").json()["count"] == 0


def test_add_invalid_action_is_422(admin):
    resp = admin.client.post(
        "/admin/semantic-rules",
        json={"example_text": "x", "action": "NUKE", "description": ""},
    )
    assert resp.status_code == 422


def test_delete_unknown_is_404(admin):
    assert admin.client.delete("/admin/semantic-rules/does-not-exist").status_code == 404


def test_settings_toggle_and_threshold(admin):
    resp = admin.client.put(
        "/admin/semantic-rules/settings", json={"enabled": False, "threshold": 0.6}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["enabled"] is False
    assert body["threshold"] == pytest.approx(0.6)
    assert body["configured"] is True


def test_improve_creates_variations(admin):
    admin.client.post(
        "/admin/semantic-rules",
        json={"example_text": "seed rule", "action": "BLOCK", "description": "d"},
    )
    resp = admin.client.post("/admin/semantic-rules/improve")
    assert resp.status_code == 200
    assert resp.json()["created"] == 2
    assert admin.client.get("/admin/semantic-rules").json()["count"] == 3


def test_add_when_unconfigured_is_503(monkeypatch):
    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.delenv("GEMMA_API_BASE", raising=False)
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    unconfigured = SemanticRuleEngine(VectorDBClient(dim=3, rules_dim=3))
    monkeypatch.setattr(app_module, "semantic_engine", unconfigured)
    client = TestClient(app_module.app)
    resp = client.post(
        "/admin/semantic-rules",
        json={"example_text": "x", "action": "BLOCK", "description": ""},
    )
    assert resp.status_code == 503
