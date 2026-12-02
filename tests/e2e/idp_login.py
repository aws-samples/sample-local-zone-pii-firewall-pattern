# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Sign a user in to a deployed stack, for the E2E suite (no process creation).

Two ways, one per identity provider:

* **Cognito**: SRP with ``pycognito`` against the browser app client (it allows only
  USER_SRP_AUTH and has a secret, which is read with DescribeUserPoolClient). The
  result is the user's access token.
* **Keycloak**: the browser's authorization-code flow, done with ``requests`` over
  HTTPS with the entry point's certificate verified (tests/e2e/alb_tls.py): the
  app's login redirect, the Keycloak login form, the app's ``/oauth2/idpresponse``
  callback. The app's session cookie IS the access token (see
  backend/orchestrator/app.py, ``oauth_callback``), so that value is returned.

Either token is accepted by the app as ``Authorization: Bearer`` and by the inference
auth middleware. Nothing here prints a password or a token.
"""
from __future__ import annotations

import html
import re
from typing import Any, Dict, Optional
from urllib.parse import urljoin

from botocore.exceptions import BotoCoreError, ClientError

SESSION_COOKIE = "pii_fw_session"
_FORM_RE = re.compile(r"<form\b[^>]*\bid=[\"']kc-form-login[\"'][^>]*>", re.IGNORECASE)
_ACTION_RE = re.compile(r"\baction=[\"']([^\"']+)[\"']", re.IGNORECASE)


class LoginError(RuntimeError):
    """A sign-in did not produce a token (the message names the step, never a value)."""


def identity_provider(outputs: Dict[str, str]) -> str:
    """``keycloak`` when the stack has a Keycloak host, else ``cognito``."""
    if outputs.get("KeycloakInstanceId") or outputs.get("KeycloakIssuer"):
        return "keycloak"
    return "cognito"


def cognito_access_token(session, region: str, user_pool_id: str, client_id: str,
                         username: str, password: str) -> str:
    try:
        from pycognito import Cognito
        from pycognito.exceptions import WarrantException
    except ImportError as exc:
        raise LoginError("pycognito is required (pip install -r "
                         f"tests/e2e/requirements-e2e.txt): {type(exc).__name__}") from exc
    try:
        desc = session.client("cognito-idp").describe_user_pool_client(
            UserPoolId=user_pool_id, ClientId=client_id)
        client_secret = desc["UserPoolClient"].get("ClientSecret")
    except (ClientError, BotoCoreError, KeyError) as exc:
        raise LoginError(f"describe_user_pool_client failed ({type(exc).__name__})") from exc
    kwargs: Dict[str, Any] = dict(user_pool_id=user_pool_id, client_id=client_id,
                                  user_pool_region=region, username=username)
    if client_secret:
        kwargs["client_secret"] = client_secret
    try:
        try:
            user = Cognito(**kwargs, session=session)
        except TypeError:
            frozen = session.get_credentials().get_frozen_credentials()
            user = Cognito(**kwargs, access_key=frozen.access_key, secret_key=frozen.secret_key)
        user.authenticate(password=password)
    # Cognito's answer (ClientError), the SDK (BotoCoreError), pycognito's own
    # challenges and token checks (WarrantException) and SRP values it cannot use
    # (ValueError, TypeError, KeyError). Any other type propagates and fails the test.
    except (ClientError, BotoCoreError, WarrantException, ValueError, TypeError,
            KeyError) as exc:
        raise LoginError(f"SRP sign-in failed ({type(exc).__name__})") from exc
    token = getattr(user, "access_token", None)
    if not token:
        raise LoginError("SRP sign-in returned no access token")
    return token


def keycloak_access_token(app_url: str, username: str, password: str,
                          http=None, timeout: float = 30.0) -> str:
    """The app session token after a Keycloak form login through the public entry point.

    ``http`` is a fresh ``requests.Session`` that verifies the entry point's
    certificate (tests/e2e/alb_tls.py); by default one is built from the environment.
    """
    if http is None:
        from alb_tls import https_session_from_env

        http = https_session_from_env()
    base = app_url.rstrip("/")
    first = http.get(f"{base}/", allow_redirects=False, timeout=timeout)
    if first.status_code != 302 or "openid-connect/auth" not in first.headers.get("Location", ""):
        raise LoginError(f"the app did not redirect to Keycloak (HTTP {first.status_code})")
    page = http.get(first.headers["Location"], allow_redirects=True, timeout=timeout)
    form = _FORM_RE.search(page.text or "")
    action = _ACTION_RE.search(form.group(0)) if form else None
    if page.status_code != 200 or not action:
        raise LoginError(f"no Keycloak login form (HTTP {page.status_code})")
    target = urljoin(page.url, html.unescape(action.group(1)))
    posted = http.post(target, data={"username": username, "password": password,
                                     "credentialId": ""},
                       allow_redirects=False, timeout=timeout)
    callback = posted.headers.get("Location", "")
    if posted.status_code not in (302, 303) or "/oauth2/idpresponse" not in callback:
        raise LoginError(f"Keycloak did not accept the sign-in (HTTP {posted.status_code})")
    done = http.get(callback, allow_redirects=False, timeout=timeout)
    token = http.cookies.get(SESSION_COOKIE)
    if done.status_code != 302 or not token:
        raise LoginError(f"the app callback did not set a session (HTTP {done.status_code})")
    return token


def access_token(session, outputs: Dict[str, str], region: str, username: str,
                 password: str, mode: Optional[str] = None, http=None) -> str:
    """Sign ``username`` in with the stack's identity provider; returns the token.

    ``http`` (Keycloak only) is the verifying HTTPS session for the entry point.
    """
    mode = mode or identity_provider(outputs)
    if mode == "keycloak":
        app_url = outputs.get("AppUrl") or ""
        if not app_url:
            raise LoginError("no AppUrl stack output")
        return keycloak_access_token(app_url, username, password, http=http)
    pool, client = outputs.get("CognitoUserPoolId"), outputs.get("CognitoUserPoolClientId")
    if not (pool and client):
        raise LoginError("CognitoUserPoolId / CognitoUserPoolClientId are not in the stack outputs")
    return cognito_access_token(session, region, pool, client, username, password)
