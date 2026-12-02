# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Route tests for the same-origin UI pages (chat / admin / architecture).

Verifies each page is served through the FastAPI app, that the shared top-nav is
present with the correct active tab, that the server-side ``__PIIFW_CONFIG_JSON__``
placeholder is substituted, and that the architecture view renders its diagram
scaffolding.

Mirrors tests/unit/test_admin_api.py: Cognito is disabled (dev posture), so the
auth middleware and ``require_admin`` allow the request. Skipped cleanly when the
web/runtime deps are absent.
"""
from __future__ import annotations

import pytest

from fastapi.testclient import TestClient

import orchestrator.app as app_module


_CONFIG_PLACEHOLDER = "__PIIFW_CONFIG_JSON__"
_NAV_TABS = ('href="/"', 'href="/admin"', 'href="/architecture"', 'href="/use-cases"')


@pytest.fixture
def client(monkeypatch):
    """A TestClient in dev posture (no Cognito -> every route is allowed)."""
    monkeypatch.setattr(app_module, "authenticator", None)
    return TestClient(app_module.app)


def test_chat_ui_served_with_nav(client):
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.text
    assert 'class="top-nav"' in body
    for tab in _NAV_TABS:
        assert tab in body, f"chat UI missing nav tab {tab}"
    # Chat is the active tab on the chat page.
    assert 'href="/" class="active"' in body
    # The server injected the runtime config (placeholder fully substituted).
    assert _CONFIG_PLACEHOLDER not in body


def test_admin_ui_served_with_nav(client):
    resp = client.get("/admin")
    assert resp.status_code == 200
    body = resp.text
    assert 'class="top-nav"' in body
    for tab in _NAV_TABS:
        assert tab in body, f"admin UI missing nav tab {tab}"
    assert 'href="/admin" class="active"' in body
    assert _CONFIG_PLACEHOLDER not in body
    # The standalone "Chat UI" link was folded into the shared nav.
    assert 'id="chatLink"' not in body


def test_architecture_ui_served_with_nav_and_diagram(client):
    resp = client.get("/architecture")
    assert resp.status_code == 200
    body = resp.text
    assert 'class="top-nav"' in body
    for tab in _NAV_TABS:
        assert tab in body, f"architecture UI missing nav tab {tab}"
    assert 'href="/architecture" class="active"' in body
    assert _CONFIG_PLACEHOLDER not in body
    # Diagram scaffolding + a couple of anchor facts from the real architecture.
    assert 'id="diagram"' in body
    assert "AWS Local Zone" in body
    assert "eu-central-1-ist-1a" in body
    assert 'data-node="backend"' in body
    assert 'data-node="bedrock"' in body
    # The diagram PNG is fetched SAME-ORIGIN (no CDN/external origin is injected).
    assert "/architecture-diagram.png" in body
    assert "cloudfront" not in body.lower()


def test_architecture_diagram_served_same_origin(client, monkeypatch, tmp_path):
    png = tmp_path / "architecture_diagram.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n fake-diagram")
    monkeypatch.setattr(app_module, "_ARCH_DIAGRAM_CANDIDATES", [png])

    resp = client.get("/architecture-diagram.png")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    assert resp.content == png.read_bytes()


def test_architecture_diagram_missing_returns_404(client, monkeypatch, tmp_path):
    monkeypatch.setattr(
        app_module, "_ARCH_DIAGRAM_CANDIDATES", [tmp_path / "absent.png"]
    )
    assert client.get("/architecture-diagram.png").status_code == 404


def test_all_pages_share_identical_nav_tabs(client):
    for path in ("/", "/admin", "/architecture", "/use-cases"):
        body = client.get(path).text
        for tab in _NAV_TABS:
            assert tab in body, f"{path} missing shared nav tab {tab}"


def test_usecases_ui_served_with_nav_and_demos(client):
    resp = client.get("/use-cases")
    assert resp.status_code == 200
    body = resp.text
    assert 'class="top-nav"' in body
    for tab in _NAV_TABS:
        assert tab in body, f"use-cases UI missing nav tab {tab}"
    assert 'href="/use-cases" class="active"' in body
    assert _CONFIG_PLACEHOLDER not in body
    # The three industry demos + their tab scaffolding are present.
    assert 'id="ucTabs"' in body
    for demo in ("Digital Twin", "Healthcare", "Education"):
        assert demo in body, f"use-cases UI missing demo {demo!r}"
    # The page now drives the REAL document pipeline: a sample dropdown -> Process
    # -> POST /upload -> the same-origin redacted proxy, with a before/after view.
    assert 'id="processBtn"' in body
    assert 'id="beforeView"' in body
    assert 'id="afterView"' in body
    assert "/use-cases/samples/" in body
    assert "/upload" in body


# --------------------------------------------------------------------------
# Use Cases sample documents (GET /use-cases/samples/{name}) — real PDFs served
# same-origin so the page can render them with PDF.js and re-POST to /upload.
# --------------------------------------------------------------------------
def test_usecases_sample_pdf_served(client):
    resp = client.get("/use-cases/samples/healthcare_patient.pdf")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.content[:5] == b"%PDF-"  # real PDF bytes with a text layer


def test_usecases_sample_unknown_returns_404(client):
    resp = client.get("/use-cases/samples/no_such_sample.pdf")
    assert resp.status_code == 404


def test_usecases_sample_non_pdf_name_rejected(client):
    # The route only serves .pdf names (allowlist), so a non-pdf name is a 400.
    resp = client.get("/use-cases/samples/passwd.txt")
    assert resp.status_code == 400


# --------------------------------------------------------------------------
# Redacted-document proxy (GET /upload/{job_id}/redacted) — streams the redacted
# rendition SAME-ORIGIN so PDF.js can read its bytes (the presigned S3 URL is
# cross-origin without CORS).
# --------------------------------------------------------------------------
def test_upload_redacted_unknown_job_returns_404(client):
    resp = client.get("/upload/deadbeefdeadbeef/redacted")
    assert resp.status_code == 404


def test_upload_redacted_streams_bytes_same_origin(client, monkeypatch, tmp_path):
    # Force the module storage into local mode rooted at a temp dir.
    monkeypatch.setattr(app_module.storage, "bucket", None)
    monkeypatch.setattr(app_module.storage, "local_dir", tmp_path)

    job_id = "usecasetestjob"
    key = f"{job_id}/redacted/doc.pdf"
    payload = b"%PDF-1.4 redacted-rendition"
    app_module.storage.put_bytes(key, payload, "application/pdf")
    app_module.job_store.create(job_id, status="processing")
    app_module.job_store.update(
        job_id, status="complete", redacted_key=key, redacted_content_type="application/pdf"
    )

    resp = client.get(f"/upload/{job_id}/redacted")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.content == payload


def test_upload_redacted_not_complete_returns_409(client):
    app_module.job_store.create("pendingjob", status="processing")
    resp = client.get("/upload/pendingjob/redacted")
    assert resp.status_code == 409


# --------------------------------------------------------------------------
# Logout route (GET /logout) — expires the ALB session cookies, then 302s to
# the Cognito hosted-UI logout. Reached via the ALB LogoutListenerRule (a plain
# forward, no authenticate-cognito), so the app-layer middleware must exempt it.
# --------------------------------------------------------------------------
def _set_cookie_headers(resp):
    """All Set-Cookie header values on the response (httpx keeps them separate)."""
    return [v for (k, v) in resp.headers.multi_items() if k.lower() == "set-cookie"]


def test_logout_redirects_to_cognito_and_expires_alb_cookies(client, monkeypatch):
    logout_url = (
        "https://pf.auth.eu-central-1.amazoncognito.com/logout"
        "?client_id=abc123&logout_uri=https%3A%2F%2Falb%2F"
    )
    monkeypatch.setattr(app_module, "_cognito_logout_url", lambda: logout_url)

    resp = client.get("/logout", follow_redirects=False)

    assert resp.status_code == 302
    assert resp.headers["location"] == logout_url
    # Both ALB session cookie shards are expired via an expired Set-Cookie.
    joined = " ".join(_set_cookie_headers(resp))
    assert "AWSELBAuthSessionCookie-0=" in joined
    assert "AWSELBAuthSessionCookie-1=" in joined
    assert "max-age=0" in joined.lower()


def test_logout_falls_back_to_root_when_cognito_unset(client, monkeypatch):
    # Dev/prototype: no Cognito configured -> _cognito_logout_url() is empty.
    monkeypatch.setattr(app_module, "_cognito_logout_url", lambda: "")

    resp = client.get("/logout", follow_redirects=False)

    assert resp.status_code == 302
    assert resp.headers["location"] == "/"
    joined = " ".join(_set_cookie_headers(resp))
    assert "AWSELBAuthSessionCookie-0=" in joined
    assert "AWSELBAuthSessionCookie-1=" in joined


def test_logout_is_exempt_from_cognito_auth_middleware(monkeypatch):
    """With Cognito ENABLED, GET /logout must still be served without a credential
    (not 302'd to the login page), or the sign-out could never reach the backend."""

    class _DummyAuth:
        # Signature mirrors CognitoAuthenticator.login_url, which takes the CSRF
        # state the app-layer login flow mints before redirecting.
        def login_url(self, state=None):
            return "https://LOGIN.example/oauth2/authorize"

        def authenticate(self, **_):
            raise app_module.AuthError("no credential")

    monkeypatch.setattr(app_module, "authenticator", _DummyAuth())
    monkeypatch.setattr(app_module, "_cognito_logout_url", lambda: "https://LOGOUT.example/logout")

    resp = TestClient(app_module.app).get("/logout", follow_redirects=False)

    assert resp.status_code == 302
    # It reached the route and 302'd to the logout target -- NOT the login page.
    assert resp.headers["location"] == "https://LOGOUT.example/logout"


def test_non_exempt_path_still_requires_auth_when_cognito_enabled(monkeypatch):
    """Sanity check on the exemption: a NON-exempt path (GET /) with no credential
    is still 302'd to the Cognito login when Cognito is enabled."""

    class _DummyAuth:
        # Signature mirrors CognitoAuthenticator.login_url, which takes the CSRF
        # state the app-layer login flow mints before redirecting.
        def login_url(self, state=None):
            return "https://LOGIN.example/oauth2/authorize"

        def authenticate(self, **_):
            raise app_module.AuthError("no credential")

    monkeypatch.setattr(app_module, "authenticator", _DummyAuth())

    resp = TestClient(app_module.app).get("/", follow_redirects=False)

    assert resp.status_code == 302
    assert resp.headers["location"] == "https://LOGIN.example/oauth2/authorize"
