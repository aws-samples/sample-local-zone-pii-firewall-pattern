# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The admin "Vision safety check" setting and what an upload does with it.

* Default off; GET/PUT are admin-only (403 otherwise) in both identity-provider modes.
* A change is stored in the Rules DB, audit-logged and bumps the cache version.
* With the setting on, an upload whose redacted page the model does not clear is
  failed, nothing is published, and one VISION_CHECK review item per reported type is
  created with no matched text. With it off, the check is never built.
"""
from __future__ import annotations

import io
import secrets
from types import SimpleNamespace

import pytest

from fastapi.testclient import TestClient

import orchestrator.app as app_module
from upload_check_fakes import install_clean_bedrock
from orchestrator.result_cache import ResultCache
from rulesdb import models
from rulesdb.client import RulesDBClient, _MemoryRulesBackend
from test_layer1_fail_closed import _RecordingStorage


USER = secrets.token_urlsafe(16)
ADMIN = secrets.token_urlsafe(16)
IDP_MODES = {"cognito": "cognito:groups", "keycloak": "groups"}


class _Auth:
    issuer = "https://idp.example.test"

    def __init__(self, groups_claim):
        self.claims = {
            USER: {"sub": "user-sub", "email": "user@example.test", groups_claim: []},
            ADMIN: {"sub": "admin-sub", "email": "admin@example.test",
                    groups_claim: ["pii-firewall-admins"]},
        }

    def authenticate(self, *, authorization, oidc_data, session_token=None):
        value = (authorization or "").removeprefix("Bearer ").strip()
        if value in self.claims:
            return self.claims[value]
        raise app_module.AuthError("unknown test credential")

    def login_url(self, state=None):
        return "https://login.example.test/"

    def can_complete_login(self):
        return False


@pytest.fixture(params=sorted(IDP_MODES))
def env(request, monkeypatch):
    groups_claim = IDP_MODES[request.param]
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", _Auth(groups_claim))
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module.settings, "admin_group", "pii-firewall-admins")
    monkeypatch.setattr(app_module.settings, "groups_claim", groups_claim)
    backend = _MemoryRulesBackend()
    rules = RulesDBClient(backend=backend)
    monkeypatch.setattr(app_module, "rulesdb", rules)
    cache = ResultCache(lambda: app_module.rulesdb, secrets.token_bytes(32),
                        require_persistent=False, settings_ttl=0.0, retry_after=0.0)
    monkeypatch.setattr(app_module, "result_cache", cache)
    monkeypatch.setattr(app_module, "_vision_settings_last", {"safety_check": False})
    return SimpleNamespace(client=TestClient(app_module.app, follow_redirects=False),
                           rules=rules, backend=backend)


def _h(who):
    return {"Authorization": f"Bearer {who}"}


def _version(env):
    return (env.rules.get_cache_settings() or {"version": 0})["version"]


def test_the_safety_check_is_off_by_default(env):
    resp = env.client.get("/admin/vision-settings", headers=_h(ADMIN))
    assert resp.status_code == 200
    body = resp.json()
    assert body["safety_check"] is False
    assert body["seconds_per_page"] > 0 and body["description"]
    assert app_module._vision_safety_check_enabled() is False


@pytest.mark.parametrize("method, body", [("GET", None), ("PUT", {"safety_check": True})])
def test_the_setting_is_admin_only(env, method, body):
    resp = env.client.request(method, "/admin/vision-settings", headers=_h(USER), json=body)
    assert resp.status_code == 403
    assert env.rules.get_vision_settings()["safety_check"] is False


def test_turning_it_on_is_stored_audited_and_bumps_the_cache_version(env):
    before = _version(env)
    resp = env.client.put("/admin/vision-settings", headers=_h(ADMIN),
                          json={"safety_check": True})
    assert resp.status_code == 200 and resp.json()["safety_check"] is True
    assert env.rules.get_vision_settings()["safety_check"] is True
    assert app_module._vision_safety_check_enabled() is True
    assert _version(env) == before + 1
    audit = [e for e in env.backend._audit if e.action == "SETTINGS_CHANGED"]
    assert audit and "vision safety check on" in audit[-1].reason


def test_a_database_outage_on_save_is_503(env, monkeypatch):
    def down(*_a, **_k):
        raise ConnectionError("rules db unreachable")

    monkeypatch.setattr(env.backend, "save_vision_settings", down)
    resp = env.client.put("/admin/vision-settings", headers=_h(ADMIN),
                          json={"safety_check": True})
    assert resp.status_code == 503


def test_an_unreadable_setting_uses_the_last_value_read(env, monkeypatch):
    env.rules.save_vision_settings(safety_check=True, updated_by="t")
    assert app_module._vision_safety_check_enabled() is True

    def down(*_a, **_k):
        raise ConnectionError("rules db unreachable")

    monkeypatch.setattr(env.backend, "get_vision_settings", down)
    assert app_module._vision_safety_check_enabled() is True


def test_the_schema_has_the_vision_settings_table_and_the_review_layer():
    sql = models.create_all_sql()
    assert "CREATE TABLE IF NOT EXISTS vision_settings" in sql
    assert "safety_check  BOOLEAN NOT NULL DEFAULT FALSE" in sql
    assert "'VISION_CHECK'" in sql
    assert "DROP CONSTRAINT IF EXISTS layer_review_items_layer_check" in sql
    assert "VISION_CHECK" in models.REVIEW_LAYERS


# --------------------------------------------------------------------------- #
# Uploads
# --------------------------------------------------------------------------- #
class _NoPii:
    configured = True

    def detect(self, text):
        return []

    def describe(self):
        return {"configured": True}


def _png() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (400, 300), "white").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def upload(monkeypatch):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    rules = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", rules)
    monkeypatch.setattr(app_module, "layer1_rules",
                        app_module.Layer1RuleEngine(rules.load_layer1_rules))
    storage = _RecordingStorage()
    monkeypatch.setattr(app_module, "storage", storage)
    install_clean_bedrock(monkeypatch, app_module)
    monkeypatch.setattr(app_module, "job_store", app_module.JobStore())
    monkeypatch.setattr(app_module, "redaction_pipeline_store",
                        app_module.RedactionPipelineStore())
    monkeypatch.setattr(app_module, "session_store", None)
    monkeypatch.setattr(app_module, "detector", _NoPii())
    monkeypatch.setattr(app_module, "_build_region_verifier", lambda: None)
    monkeypatch.setattr(app_module, "_get_ocr_engine",
                        lambda: (lambda _img: [("Randevu saati 14:30", (10, 10, 200, 40))]))
    monkeypatch.setattr(app_module, "_build_visual_detector",
                        lambda: (lambda _img, _pictures=None: []))
    monkeypatch.setattr(app_module, "_vision_settings_last", {"safety_check": False})
    state = SimpleNamespace(answer='{"leak": false}', built=0, shown=[])

    def build_checker():
        from redactor.visual_pii import parse_safety_answer

        state.built += 1

        def check(image):
            state.shown.append(image)
            return parse_safety_answer(state.answer)

        return check

    monkeypatch.setattr(app_module, "_build_safety_checker", build_checker)

    def run(session_id="sess-1"):
        app_module.job_store.create("job-vc")
        app_module._process_upload("job-vc", _png(), "scan.png", "image/png", session_id,
                                   "hybrid")
        return app_module.job_store.get("job-vc")

    return SimpleNamespace(run=run, rules=rules, storage=storage, state=state)


def _published(storage) -> bool:
    return any("/redacted/" in key for key in storage.keys)


def test_with_the_setting_off_the_check_is_never_built(upload):
    job = upload.run()
    assert job["status"] == "complete" and job["vision_safety_check"] is False
    assert upload.state.built == 0 and _published(upload.storage)


def test_with_the_setting_on_a_clean_answer_publishes(upload):
    upload.rules.save_vision_settings(safety_check=True, updated_by="t")
    job = upload.run()
    assert job["status"] == "complete" and job["vision_safety_check"] is True
    assert len(upload.state.shown) == 1 and _published(upload.storage)


def test_a_reported_leak_fails_the_upload_and_creates_review_items(upload):
    upload.rules.save_vision_settings(safety_check=True, updated_by="t")
    upload.state.answer = ('{"leak": true, "types": ["FACE", "SIGNATURE"], '
                           '"box": [0.1, 0.2, 0.3, 0.4]}')
    job = upload.run()
    assert job["status"] == "failed" and "not published" in job["error"]
    assert not _published(upload.storage)
    items = upload.rules.list_review_items()
    assert sorted(i["entity_type"] for i in items) == ["FACE", "SIGNATURE"]
    for item in items:
        assert item["layer"] == "VISION_CHECK" and item["source"] == "OUTPUT"
        assert item["matched_text"] is None
        assert item["session_id"] == "sess-1"
        assert "page 1 of upload job-vc" in item["context_excerpt"]
        assert "[0.10, 0.20, 0.30, 0.40]" in item["context_excerpt"]


def test_an_unreadable_answer_fails_the_upload_with_an_unknown_review_item(upload):
    upload.rules.save_vision_settings(safety_check=True, updated_by="t")
    upload.state.answer = "Everything looks redacted to me."
    job = upload.run()
    assert job["status"] == "failed" and not _published(upload.storage)
    assert [i["entity_type"] for i in upload.rules.list_review_items()] == ["UNKNOWN"]
