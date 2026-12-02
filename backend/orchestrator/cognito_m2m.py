#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""PII Firewall - OIDC machine-to-machine (M2M) access tokens (Cognito or Keycloak).

Every internal hop the Backend makes - to the inference tier (GLiNER, the vision
models, OCR) and to HashiCorp Vault - is authenticated with a short-lived access
token from the configured identity provider (Amazon Cognito or the self-managed
Keycloak, see ``orchestrator.oidc_config``) obtained through the OAuth 2.0
``client_credentials`` grant. PostgreSQL credentials are issued by Vault's database
secrets engine to the Vault-authenticated Backend (``backend/db_connection.py``).

Why client_credentials rather than a shared key
-----------------------------------------------
An M2M access token is asymmetrically signed (RS256), carries its own expiry (one
hour by default), names the client that asked for it (``client_id``) and the
operations it is good for (``scope``), and is verifiable by the receiver against the
IdP's public JWKS with no shared state at all. The long-lived credential (the app
client's secret) is held in exactly one place - the Backend - and is never sent to a
peer.

Scopes (least privilege per hop)
--------------------------------
The resource server ``pii-firewall`` declares two scopes and each hop gets only its
own, so a token captured on the inference path cannot log in to Vault:

  ``pii-firewall/inference``  Backend -> GLiNER / OCR / vision auth middleware.
  ``pii-firewall/vault``      Backend -> HashiCorp Vault JWT login (token map,
                              HMAC key, database credentials, the Backend's LUKS
                              key at boot).

Tokens are therefore cached PER SCOPE, not globally.

Caching
-------
A token is reused until ``refresh_margin`` seconds before its expiry (default 120)
so an in-flight request can never be rejected for an expiry that passed between
"get the token" and "the receiver validates it". Fetches happen under a lock, which
also collapses a thundering herd of worker threads into one token request.

Configuration (environment variables)
-------------------------------------
The token endpoint and the M2M client id come from ``orchestrator.oidc_config``:

  Cognito   COGNITO_DOMAIN (token endpoint ``{domain}/oauth2/token``) and
            COGNITO_M2M_CLIENT_ID.
  Keycloak  OIDC_TOKEN_URL (or OIDC_BACKCHANNEL_URL / OIDC_ISSUER), OIDC_M2M_CLIENT_ID
            and OIDC_CA_FILE (the in-VPC endpoint presents a per-deploy CA cert).

  COGNITO_M2M_CLIENT_SECRET   LOCAL DEV ONLY. On a deployed Backend the secret is not
                              in the environment: it is held in memory by
                              ``orchestrator.cognito_secrets``, which this module
                              reads first. Cognito: fetched at startup with
                              cognito-idp:DescribeUserPoolClient. Keycloak: read at
                              startup from HashiCorp Vault (``orchestrator.idp_secrets``).
  COGNITO_M2M_TIMEOUT         Token-endpoint timeout in seconds (default 10).
  COGNITO_M2M_REFRESH_MARGIN  Renew this many seconds before expiry (default 120).

Usage
-----
    from orchestrator.cognito_m2m import SCOPE_INFERENCE, get_token

    headers = {"Authorization": f"Bearer {get_token(SCOPE_INFERENCE)}"}
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Dict, Optional, Tuple

import requests

from orchestrator import cognito_secrets
from orchestrator.oidc_config import OidcConfig, OidcConfigError

LOG = logging.getLogger("pii_firewall.cognito_m2m")

# The resource-server identifier declared in infra/pii-firewall-stack.yaml. Scope
# strings are "<resource server identifier>/<scope name>".
RESOURCE_SERVER = "pii-firewall"
SCOPE_INFERENCE = f"{RESOURCE_SERVER}/inference"
SCOPE_VAULT = f"{RESOURCE_SERVER}/vault"

_DEFAULT_TIMEOUT = 10.0
# Renew two minutes early: long enough to cover the slowest inference call's own
# clock skew against Cognito and the receiver, short enough that a token is still
# used for ~58 of its 60 minutes.
_DEFAULT_REFRESH_MARGIN = 120.0


class M2MTokenError(RuntimeError):
    """The token endpoint could not be reached, or refused the grant."""


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "")
    try:
        return float(raw) if raw.strip() else default
    except (TypeError, ValueError):
        LOG.warning("Ignoring non-numeric %s=%r; using %s", name, raw, default)
        return default


def _normalize_domain(domain: str) -> str:
    domain = (domain or "").strip()
    if domain and not domain.startswith(("http://", "https://")):
        domain = f"https://{domain}"
    return domain.rstrip("/")


def _mask(secret: Optional[str]) -> str:
    """Describe a credential for logs without reproducing ANY of its characters.

    Only the length is reported, matching ``auth_middleware._mask``: a prefix or
    suffix in a log line is still real key material in every sink that ingests
    this process' stdout, and the length alone distinguishes "configured" from
    "truncated/empty", which is all these lines are for.
    """
    if not secret:
        return "<unset>"
    return f"*** (len={len(secret)})"


def _oidc_from_env() -> Optional[OidcConfig]:
    try:
        return OidcConfig.from_env()
    except OidcConfigError as exc:
        LOG.error("Identity provider configuration rejected: %s (%s)", exc.public_message,
                  type(exc).__name__)
        return None


class OidcM2MTokenProvider:
    """Fetches and caches ``client_credentials`` access tokens per scope.

    Works against any OAuth 2.0 token endpoint that accepts HTTP Basic client
    authentication (Cognito and Keycloak both do). Thread-safe: concurrent callers
    asking for the same scope block on one lock, so exactly one HTTP request is made
    and the rest read the result from cache.

    ``domain`` keeps the original Cognito-only constructor working (token endpoint
    ``{domain}/oauth2/token``); ``token_url`` names any endpoint directly. With
    neither, both come from the environment via ``OidcConfig``.
    """

    def __init__(
        self,
        *,
        domain: Optional[str] = None,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        timeout: Optional[float] = None,
        refresh_margin: Optional[float] = None,
        post_fn=None,
        token_url: Optional[str] = None,
        ca_file: Optional[str] = None,
    ) -> None:
        oidc = None
        if (token_url is None and domain is None) or client_id is None:
            oidc = _oidc_from_env()
        if token_url is not None:
            self.domain = ""
            self._token_url = token_url.strip()
        elif domain is not None:
            self.domain = _normalize_domain(domain)
            self._token_url = f"{self.domain}/oauth2/token" if self.domain else ""
        else:
            self.domain = ""
            self._token_url = oidc.token_url if oidc else ""
        self.client_id = (
            client_id if client_id is not None
            else (oidc.m2m_client_id if oidc else "")
        ).strip()
        # TLS trust for the token endpoint: the system store for Cognito, the
        # per-deploy CA for Keycloak's in-VPC address. Passed to requests only when
        # set, so the Cognito request is byte-for-byte what it always was.
        self.ca_file = ca_file if ca_file is not None else (oidc.ca_file if oidc else None)
        # Used only as HTTP Basic auth against the IdP. It is never placed on an
        # outbound request to the inference tier or Vault - those receive the
        # short-lived access token instead. When not passed explicitly it is looked
        # up on every use (see _client_secret) so a provider built before the
        # startup fetch still sees the in-memory secret.
        self._explicit_secret = client_secret.strip() if client_secret is not None else None
        self.timeout = (
            timeout if timeout is not None else _env_float("COGNITO_M2M_TIMEOUT", _DEFAULT_TIMEOUT)
        )
        self.refresh_margin = (
            refresh_margin
            if refresh_margin is not None
            else _env_float("COGNITO_M2M_REFRESH_MARGIN", _DEFAULT_REFRESH_MARGIN)
        )
        # Injection point for tests: anything with the signature of requests.post.
        self._post = post_fn if post_fn is not None else requests.post
        self._lock = threading.Lock()
        # scope -> (access_token, monotonic deadline after which it must be renewed)
        self._cache: Dict[str, Tuple[str, float]] = {}

    @property
    def _client_secret(self) -> str:
        if self._explicit_secret is not None:
            return self._explicit_secret
        # Deployed Backend: the secret fetched at startup into process memory.
        stored = cognito_secrets.get(self.client_id)
        if stored:
            return stored
        # Local development only; deploy.py removes this line from the env file.
        return _env("COGNITO_M2M_CLIENT_SECRET").strip()

    # -- status -------------------------------------------------------------
    @property
    def configured(self) -> bool:
        """True when a token could actually be requested."""
        return bool(self.token_url and self.client_id and self._client_secret)

    @property
    def token_url(self) -> str:
        return self._token_url

    def redacted(self) -> dict:
        """Configuration for logging, with the client secret masked."""
        return {
            "token_url": self.token_url or "<none>",
            "client_id": self.client_id or "<unset>",
            "client_secret": _mask(self._client_secret),
            "timeout": self.timeout,
            "refresh_margin": self.refresh_margin,
            "cached_scopes": sorted(self._cache),
        }

    # -- tokens -------------------------------------------------------------
    def token(self, scope: str) -> str:
        """A currently-valid access token for ``scope``, fetching one if needed.

        Raises :class:`M2MTokenError` if the provider is unconfigured or Cognito
        refuses the grant. Callers treat that as "no credential", which the
        receiving end answers with a 302/401 - the path fails closed.
        """
        if not scope:
            raise M2MTokenError("a scope is required to request an M2M token.")
        if not self.configured:
            raise M2MTokenError(
                "M2M is not configured (need the IdP token endpoint - COGNITO_DOMAIN "
                "or OIDC_TOKEN_URL - the M2M client id, and that client's secret, "
                "which a deployed Backend loads into memory at startup)."
            )
        with self._lock:
            cached = self._cache.get(scope)
            if cached is not None and time.monotonic() < cached[1]:
                return cached[0]
            access_token, lifetime = self._request(scope)
            # Never let the margin push the deadline into the past: a token with a
            # lifetime shorter than the margin is still used, just not cached long.
            deadline = time.monotonic() + max(lifetime - self.refresh_margin, 1.0)
            self._cache[scope] = (access_token, deadline)
            LOG.info(
                "Scope %s: fetched an M2M token (expires in %ds, renewing %ds early).",
                scope,
                int(lifetime),
                int(self.refresh_margin),
            )
            return access_token

    def invalidate(self, scope: Optional[str] = None) -> None:
        """Drop the cached token for ``scope`` (or all of them), forcing a refetch.

        Called when a peer rejects a token we believed was valid - for example
        after the pool's app client is rotated - so the next attempt gets a new one
        instead of replaying the stale token until its own expiry.
        """
        with self._lock:
            if scope is None:
                self._cache.clear()
            else:
                self._cache.pop(scope, None)

    def _request(self, scope: str) -> Tuple[str, float]:
        """POST the client_credentials grant. Returns (access_token, expires_in)."""
        extra = {"verify": self.ca_file} if self.ca_file else {}
        try:
            resp = self._post(
                self.token_url,
                data={"grant_type": "client_credentials", "scope": scope},
                # HTTP Basic client authentication (RFC 6749 s2.3.1): what Cognito
                # expects for a client created with GenerateSecret: true, and what
                # Keycloak's "client-secret" authenticator accepts.
                auth=(self.client_id, self._client_secret),
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=self.timeout,
                **extra,
            )
        except (requests.RequestException, OSError) as exc:
            raise M2MTokenError(f"IdP token endpoint unreachable: {exc}") from exc

        status = getattr(resp, "status_code", 0)
        if status != 200:
            # Cognito returns {"error": "invalid_client"} and friends. The body is
            # an error code, not a credential, so it is safe to surface.
            detail = ""
            try:
                body = resp.json()
            except ValueError:  # a non-JSON error body is still an error
                body = None
            if isinstance(body, dict):
                detail = str(body.get("error", ""))
            raise M2MTokenError(
                f"The IdP refused the client_credentials grant for scope {scope} "
                f"(HTTP {status}{': ' + detail if detail else ''})."
            )

        try:
            payload = resp.json()
        except ValueError as exc:  # malformed body => no token (JSONDecodeError)
            raise M2MTokenError(f"Cognito token response was not JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise M2MTokenError("Cognito token response was not a JSON object.")

        access_token = payload.get("access_token") or ""
        if not isinstance(access_token, str) or not access_token:
            raise M2MTokenError("Cognito token response carried no access_token.")
        try:
            lifetime = float(payload.get("expires_in", 0) or 0)
        except (TypeError, ValueError):
            lifetime = 0.0
        if lifetime <= 0:
            # Cognito always sends expires_in; if it ever does not, treat the token
            # as good for one minute rather than caching it indefinitely.
            LOG.warning("Cognito token response had no usable expires_in; caching 60s.")
            lifetime = 60.0
        return access_token, lifetime


# The original name: every caller and test that builds a provider directly keeps
# working, and the Cognito behaviour is unchanged.
CognitoM2MTokenProvider = OidcM2MTokenProvider


# --------------------------------------------------------------------------- #
# Process-wide default provider
# --------------------------------------------------------------------------- #
_default_lock = threading.Lock()
_default_provider: Optional[OidcM2MTokenProvider] = None


def get_provider() -> OidcM2MTokenProvider:
    """The process-wide provider, built from the environment on first use."""
    global _default_provider
    with _default_lock:
        if _default_provider is None:
            _default_provider = OidcM2MTokenProvider()
            LOG.info("M2M client configuration: %s", _default_provider.redacted())
        return _default_provider


def reset_provider(provider: Optional[OidcM2MTokenProvider] = None) -> None:
    """Replace (or clear) the process-wide provider. For tests and re-config."""
    global _default_provider
    with _default_lock:
        _default_provider = provider


def get_token(scope: str) -> str:
    """A currently-valid M2M access token for ``scope`` from the default provider."""
    return get_provider().token(scope)


def get_token_or_none(scope: str) -> Optional[str]:
    """Like :func:`get_token`, but returns ``None`` instead of raising.

    For call sites that must build a request even when no credential is available
    (the receiver then answers 302/401, which is the behaviour we want) and whose
    own error path is more informative than a token exception.
    """
    try:
        return get_token(scope)
    except M2MTokenError as exc:
        LOG.error("Scope %s (%s): no M2M token.", scope, type(exc).__name__)
        return None


def configured() -> bool:
    """True when the default provider could request a token."""
    return get_provider().configured
