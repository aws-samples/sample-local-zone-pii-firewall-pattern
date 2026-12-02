# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Tests for the app-layer hosted-UI login (authorization-code flow).

WHY THIS FILE EXISTS
--------------------
A Local Zone Application Load Balancer rejects the ``authenticate-cognito`` listener
action, so in that mode the ALB is a plain forwarder and this app owns the whole
OIDC login instead of only verifying what the ALB handed it. The first attempt
shipped the redirect half without the callback half, which produced a textbook
redirect loop in a browser: app 302s to the hosted UI, Cognito returns to
``/oauth2/idpresponse?code=...``, the middleware finds no credential on THAT request
and 302s it to the hosted UI, which - the user now having a Cognito session -
immediately returns another code.

The loop is invisible to every test that checks "unauthenticated requests are
redirected", because that behaviour was correct. What was missing was an exemption
and an exchange. So the first test here asserts the callback path is NOT redirected,
and the rest cover the exchange, the CSRF state, the session cookie, and the
open-redirect surface that a "return to where you were" feature introduces.

No network: the Cognito token endpoint and the token verifier are stubbed.
"""
from __future__ import annotations

from typing import Optional

import pytest

from throwaway import _throwaway_secret

from fastapi.testclient import TestClient

import orchestrator.app as app_module


_CLAIMS = {"sub": "11111111-2222-3333-4444-555555555555", "username": "testuser"}


GOOD_TOKEN = _throwaway_secret()

class _FakeAuthenticator:
    """Stands in for CognitoAuthenticator with the network parts stubbed.

    Mirrors the real class's contract: ``authenticate`` accepts the same three
    credential sources, and ``exchange_code`` returns the same shape.
    """

    def __init__(self, *, complete_login: bool = True, valid_token: Optional[str] = None):
        self.issuer = "https://cognito-idp.eu-central-1.amazonaws.com/eu-central-1_test"
        self._complete = complete_login
        self._valid = valid_token or GOOD_TOKEN
        self.exchanged_codes: list[str] = []

    def can_complete_login(self) -> bool:
        return self._complete

    def login_url(self, state=None):
        base = "https://example.auth.eu-central-1.amazoncognito.com/oauth2/authorize"
        return f"{base}?state={state}" if state else base

    def authenticate(self, *, authorization, oidc_data, session_token=None):
        for candidate in (
            authorization.split(" ", 1)[1] if authorization and " " in authorization else None,
            session_token,
        ):
            if candidate and candidate == self._valid:
                return dict(_CLAIMS)
        raise app_module.AuthError("no valid credential")

    def exchange_code(self, code):
        self.exchanged_codes.append(code)
        if code != "valid-code":
            raise app_module.AuthError("invalid grant")
        return {"access_token": self._valid, "claims": dict(_CLAIMS), "expires_in": 3600}


@pytest.fixture
def auth(monkeypatch) -> _FakeAuthenticator:
    fake = _FakeAuthenticator()
    monkeypatch.setattr(app_module, "authenticator", fake)
    return fake


@pytest.fixture
def client(auth) -> TestClient:
    # base_url must be https: the session and state cookies are Secure, and a
    # TestClient on http:// would silently drop them.
    return TestClient(app_module.app, base_url="https://testserver", follow_redirects=False)


# --------------------------------------------------------------------------- #
# The loop
# --------------------------------------------------------------------------- #
def test_the_callback_path_is_not_itself_redirected_to_the_login(client):
    """The callback arrives with no credential by definition.

    If the auth middleware gates it, the login is redirected to the login and the
    browser bounces until it gives up with "too many redirects".
    """
    resp = client.get(f"{app_module._CALLBACK_PATH}?code=valid-code&state=s")
    assert resp.status_code != 302 or "oauth2/authorize" not in resp.headers.get(
        "location", ""
    ), "the callback was redirected back to the hosted UI: the loop is back"


def test_a_full_login_round_trip_lands_on_the_app(client, auth):
    """Walk the exact sequence a browser performs, and end up authenticated."""
    # 1. Unauthenticated page load -> 302 to the hosted UI, state cookie set.
    first = client.get("/")
    assert first.status_code == 302
    assert "oauth2/authorize" in first.headers["location"]
    state_cookie = client.cookies.get(app_module._LOGIN_STATE_COOKIE)
    assert state_cookie, "no login state cookie was set"
    state = state_cookie.split("|")[0]

    # 2. Cognito returns to the callback with a code and the same state.
    second = client.get(f"{app_module._CALLBACK_PATH}?code=valid-code&state={state}")
    assert second.status_code == 302
    assert second.headers["location"] == "/"
    assert auth.exchanged_codes == ["valid-code"]
    assert client.cookies.get(app_module._SESSION_COOKIE) == GOOD_TOKEN

    # 3. The retried page load now carries the session cookie and is served.
    third = client.get("/")
    assert third.status_code == 200


def test_the_session_cookie_authenticates_subsequent_requests(client):
    client.cookies.set(app_module._SESSION_COOKIE, GOOD_TOKEN)
    assert client.get("/").status_code == 200


def test_a_bad_session_cookie_is_not_accepted(client):
    client.cookies.set(app_module._SESSION_COOKIE, "forged-token")
    resp = client.get("/")
    assert resp.status_code == 302
    assert "oauth2/authorize" in resp.headers["location"]


# --------------------------------------------------------------------------- #
# Callback hardening
# --------------------------------------------------------------------------- #
def test_state_mismatch_is_rejected_without_redirecting(client):
    """CSRF check. A 400 also keeps a failure from becoming a loop."""
    client.cookies.set(app_module._LOGIN_STATE_COOKIE, "expected-state|/")
    resp = client.get(f"{app_module._CALLBACK_PATH}?code=valid-code&state=attacker-state")
    assert resp.status_code == 400
    assert app_module._SESSION_COOKIE not in resp.cookies


def test_a_callback_with_no_state_cookie_is_rejected(client):
    resp = client.get(f"{app_module._CALLBACK_PATH}?code=valid-code&state=whatever")
    assert resp.status_code == 400


def test_missing_code_is_rejected(client):
    client.cookies.set(app_module._LOGIN_STATE_COOKIE, "s|/")
    assert client.get(f"{app_module._CALLBACK_PATH}?state=s").status_code == 400


def test_a_cognito_error_is_surfaced_not_retried(client):
    client.cookies.set(app_module._LOGIN_STATE_COOKIE, "s|/")
    resp = client.get(f"{app_module._CALLBACK_PATH}?error=access_denied&state=s")
    assert resp.status_code == 400
    assert "access_denied" in resp.text


def test_a_failed_exchange_does_not_issue_a_session(client):
    client.cookies.set(app_module._LOGIN_STATE_COOKIE, "s|/")
    resp = client.get(f"{app_module._CALLBACK_PATH}?code=bogus-code&state=s")
    assert resp.status_code == 400
    assert app_module._SESSION_COOKIE not in resp.cookies


def test_an_unconfigured_exchange_says_so_instead_of_looping(monkeypatch):
    """Missing client secret is a config error, not a reason to bounce forever."""
    monkeypatch.setattr(
        app_module, "authenticator", _FakeAuthenticator(complete_login=False)
    )
    client = TestClient(app_module.app, base_url="https://testserver", follow_redirects=False)
    client.cookies.set(app_module._LOGIN_STATE_COOKIE, "s|/")
    resp = client.get(f"{app_module._CALLBACK_PATH}?code=valid-code&state=s")
    assert resp.status_code == 503
    assert "oauth2/authorize" not in resp.headers.get("location", "")


# --------------------------------------------------------------------------- #
# Open redirect
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "stored, expected",
    [
        ("/admin", "/admin"),
        ("/upload?job=1", "/upload?job=1"),
        ("https://evil.example/", "/"),      # absolute URL
        ("//evil.example/", "/"),            # scheme-relative
        ("/\\evil.example/", "/"),           # backslash variant
        ("", "/"),
        (None, "/"),
    ],
)
def test_the_post_login_destination_cannot_leave_this_origin(stored, expected):
    assert app_module._safe_return_path(stored) == expected


def test_the_original_path_is_restored_after_login(client):
    deep = client.get("/admin")
    assert deep.status_code == 302
    state = client.cookies.get(app_module._LOGIN_STATE_COOKIE).split("|")[0]
    resp = client.get(f"{app_module._CALLBACK_PATH}?code=valid-code&state={state}")
    assert resp.headers["location"] == "/admin"


# --------------------------------------------------------------------------- #
# Cookie flags and logout
# --------------------------------------------------------------------------- #
def test_both_cookies_are_httponly_and_secure(client):
    """The session cookie carries a live access token; JS must not reach it."""
    login = client.get("/")
    state_header = login.headers["set-cookie"]
    assert "httponly" in state_header.lower()
    assert "secure" in state_header.lower()
    # SameSite=Lax, not Strict: the browser returns from Cognito on a cross-site
    # top-level navigation, which Strict would strip the cookie from.
    assert "samesite=lax" in state_header.lower()

    state = client.cookies.get(app_module._LOGIN_STATE_COOKIE).split("|")[0]
    cb = client.get(f"{app_module._CALLBACK_PATH}?code=valid-code&state={state}")
    session_header = cb.headers["set-cookie"].lower()
    assert "httponly" in session_header and "secure" in session_header


def test_logout_clears_the_app_session(client):
    client.cookies.set(app_module._SESSION_COOKIE, GOOD_TOKEN)
    resp = client.get("/logout")
    assert resp.status_code == 302
    # An expired Set-Cookie for our session must be present, or the browser stays
    # signed in to the app until the access token expires on its own.
    assert app_module._SESSION_COOKIE in resp.headers["set-cookie"]


def test_health_stays_open(client):
    assert client.get("/health").status_code == 200
