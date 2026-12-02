# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The admin control plane requires the pii-firewall-admins Cognito group.

Detection policy, the Layer 3 prompt and the Layer 1 rules are admin-only: the
verified token's ``cognito:groups`` claim must contain ``settings.admin_group``;
everything else gets 403. The test walks every registered
``/admin*`` route, so a new admin endpoint without the dependency fails here.
"""
from __future__ import annotations

import re
import secrets
from types import SimpleNamespace

import pytest

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

import orchestrator.app as app_module
from deploy_test_support import OUTPUTS, FakeSession, SsmRecorder, load_deploy, make_args
from rulesdb.client import RulesDBClient


ADMIN = secrets.token_urlsafe(16)
USER = secrets.token_urlsafe(16)
OTHER_GROUP = secrets.token_urlsafe(16)


class _Auth:
    """Stands in for CognitoAuthenticator: maps a bearer value to verified claims."""

    issuer = "https://cognito-idp.eu-central-1.amazonaws.com/eu-central-1_Test"

    def __init__(self):
        self.claims = {
            ADMIN: {"sub": "admin-sub", "email": "admin@example.test",
                    "cognito:groups": ["pii-firewall-admins"]},
            USER: {"sub": "user-sub", "email": "user@example.test"},
            OTHER_GROUP: {"sub": "other-sub", "cognito:groups": ["readers"]},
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


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", _Auth())
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module.settings, "admin_group", "pii-firewall-admins")
    rules = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", rules)
    monkeypatch.setattr(app_module, "layer1_rules",
                        app_module.Layer1RuleEngine(rules.load_layer1_rules))
    return TestClient(app_module.app)


def _admin_routes():
    out = []
    for route in app_module.app.routes:
        if isinstance(route, APIRoute) and route.path.startswith("/admin"):
            path = re.sub(r"\{[^}]+\}", "1", route.path)
            for method in sorted(route.methods - {"HEAD", "OPTIONS"}):
                out.append((method, path))
    return out


def test_the_route_walk_sees_the_new_endpoints():
    paths = {p for _, p in _admin_routes()}
    for expected in ("/admin/review-queue", "/admin/review-queue/1/reveal",
                     "/admin/review-queue/1/approve", "/admin/review-queue/1/allowlist",
                     "/admin/review-queue/1/dismiss", "/admin/custom-patterns",
                     "/admin/custom-patterns/1", "/admin/allowlist", "/admin/allowlist/1",
                     "/admin", "/admin/policies", "/admin/system-prompt"):
        assert expected in paths, expected
    # Every new endpoint is in the 403 sweep below.
    routes = set(_admin_routes())
    for expected in (("PATCH", "/admin/custom-patterns/1"), ("POST", "/admin/custom-patterns"),
                     ("PATCH", "/admin/allowlist/1"), ("POST", "/admin/allowlist"),
                     ("PATCH", "/admin/semantic-rules/1"), ("GET", "/admin/type-labels"),
                     ("GET", "/admin/unmapped-labels"), ("POST", "/admin/type-aliases"),
                     ("DELETE", "/admin/type-aliases/1")):
        assert expected in routes, expected


@pytest.mark.parametrize("who", [USER, OTHER_GROUP])
@pytest.mark.parametrize("method, path", _admin_routes())
def test_every_admin_route_is_403_for_a_non_admin(client, who, method, path):
    resp = client.request(method, path, headers={"Authorization": f"Bearer {who}"},
                          json={"kind": "literal", "content": "x"})
    assert resp.status_code == 403, (method, path, resp.status_code, resp.text[:200])


def test_an_admin_gets_through(client):
    headers = {"Authorization": f"Bearer {ADMIN}"}
    assert client.get("/admin/review-queue", headers=headers).status_code == 200
    assert client.get("/admin/policies", headers=headers).status_code == 200
    assert client.get("/admin", headers=headers).status_code in (200, 404)


def test_the_admin_page_refuses_a_non_admin_with_a_readable_page(client):
    resp = client.get("/admin", headers={"Authorization": f"Bearer {USER}"})
    assert resp.status_code == 403
    assert "text/html" in resp.headers["content-type"]
    assert "Administrators only" in resp.text and 'href="/"' in resp.text


def test_the_chat_ui_is_told_whether_to_show_the_admin_link(client):
    def config_for(value):
        req = SimpleNamespace(state=SimpleNamespace(
            auth_claims=app_module.authenticator.claims[value]))
        return app_module._ui_runtime_config(req)

    assert config_for(ADMIN)["isAdmin"] is True
    assert config_for(USER)["isAdmin"] is False
    html = (app_module._CHAT_UI_FILE).read_text(encoding="utf-8")
    assert 'id="adminNavLink"' in html and "CFG.isAdmin === false" in html


def test_dev_mode_without_cognito_stays_a_no_op(monkeypatch):
    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.setattr(app_module, "rulesdb", RulesDBClient())
    assert TestClient(app_module.app).get("/admin/review-queue").status_code == 200


def test_the_admin_group_check_is_always_on_in_the_source():
    from pathlib import Path
    source = Path(app_module.__file__).read_text(encoding="utf-8")
    assert "ADMIN GROUP CHECK DISABLED" not in source


def test_template_app_and_deploy_agree_on_the_group_and_the_test_user_joins_it(monkeypatch):
    from test_review_queue import _template

    group = _template()["Resources"]["CognitoAdminGroup"]
    assert group["Type"] == "AWS::Cognito::UserPoolGroup"
    assert group["Properties"]["GroupName"] == app_module.DEFAULT_ADMIN_GROUP
    deploy = load_deploy("pii_fw_deploy_admin_group")
    assert deploy.ADMIN_GROUP == app_module.DEFAULT_ADMIN_GROUP
    SsmRecorder(deploy, monkeypatch)
    session = FakeSession()
    deploy.create_test_user(session, make_args(deploy), dict(OUTPUTS))
    assert f"admin_add_user_to_group:{app_module.DEFAULT_ADMIN_GROUP}" in session.cognito.calls
