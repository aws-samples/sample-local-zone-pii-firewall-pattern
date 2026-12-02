#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""PII Firewall - reusable authentication middleware for the inference tier.

A small, self-contained reverse proxy that fronts a backend inference server
(GLiNER NER or Gemma-VL) and enforces authentication on EVERY request before it
reaches the model. It is deployed identically on both inference instances; all
behaviour is driven by environment variables.

    [ Backend SG ] --> :LISTEN_PORT (this middleware) --> BACKEND_URL (real server)
                          public-facing, auth-checked        127.0.0.1:8001, private

Every request must carry ``Authorization: Bearer <jwt>``, and the token is proxied
only if its RS256 signature, issuer and expiry verify against the pool's JWKS AND
it is one of two accepted kinds:

  * a **user** token - ``aud`` or ``client_id`` equal to the app client the
    browser logged in with (the human / ALB-authenticated path); or
  * a **machine-to-machine** token - ``token_use == "access"``, ``client_id``
    equal to the Backend's M2M app client, and ``scope`` containing
    ``pii-firewall/inference``. The Backend mints these through the Cognito
    ``client_credentials`` grant (see ``orchestrator/cognito_m2m.py``).

Anything else is answered with a ``302`` redirect to the Cognito hosted-UI login
(or ``401`` when no login URL can be constructed). No request is ever forwarded
unauthenticated - the proxy fails closed.

Why an M2M token and no shared key
----------------------------------
The only accepted credential is a signed token. The M2M token is signed by the IdP,
expires in an hour, names the client that requested it and the scope it is good
for, and is verified here with the same code path as a human token, so there is no
shared secret between the Backend and this host to store, leak or rotate.

Fail-closed by design
---------------------
The real inference server must bind to ``127.0.0.1`` only (see ``BACKEND_URL``),
so it is unreachable from the network except through this gate. If this process
is not running, ``LISTEN_PORT`` simply refuses connections - there is no
unauthenticated path to the model. (This is why, unlike the reference
``tier_bootstrap.sh`` unit, the systemd unit shipped for this middleware does
NOT power the instance off on failure: binding the model to localhost already
provides the fail-closed guarantee without risking an inference-host outage.)

Security note (deviation from the reference pattern)
---------------------------------------------------
The reference ``infra/scripts/tier_bootstrap.sh`` middleware only base64-decodes
the JWT and checks ``exp``/``iss``/``kid`` presence - it does NOT verify the
signature, so a token can be forged. This implementation instead performs full
RS256 signature verification with PyJWT + the pool JWKS, mirroring the
already-audited orchestrator (``src/orchestrator/app.py``). PyJWT and
cryptography are already pinned in ``requirements.txt``.

Identity provider: Cognito OR Keycloak
--------------------------------------
The stack is deployed with one IdP. The COGNITO_* variables below configure Cognito
mode exactly as before. Keycloak mode (or any OIDC issuer) sets the OIDC_* variables
instead; each OIDC_* value, when set, overrides what would be derived from COGNITO_*:

  OIDC_ISSUER            ``iss`` to require (Keycloak: the public realm URL).
  OIDC_JWKS_URL          JWKS to verify against (Keycloak: the realm's certs
                         endpoint on its in-VPC address).
  OIDC_CA_FILE           CA bundle for HTTPS to OIDC_JWKS_URL (the deploy CA).
  OIDC_AUTHORIZE_URL     login URL for the 302 (Keycloak: .../openid-connect/auth).
  OIDC_CLIENT_ID / OIDC_M2M_CLIENT_ID / OIDC_M2M_SCOPE
  OIDC_CLIENT_ID_CLAIM   claim naming the OAuth client (client_id | azp).
  OIDC_TOKEN_TYPE_CLAIM / OIDC_TOKEN_TYPE_VALUE
                         what marks an ACCESS token (token_use=access | typ=Bearer).

Configuration (environment variables)
-------------------------------------
  COGNITO_REGION         AWS region of the user pool, e.g. ``eu-central-1``.
  COGNITO_USER_POOL_ID   Cognito user pool id, e.g. ``eu-central-1_ABC123``.
  COGNITO_CLIENT_ID      Browser app client id; verified against a user token's
                         aud/client_id.
  COGNITO_DOMAIN         Hosted-UI host (``https://`` optional) for the redirect.
  COGNITO_REDIRECT_URI   OAuth ``redirect_uri`` placed on the login URL (optional).
  COGNITO_M2M_CLIENT_ID  App client id of the Backend's machine-to-machine client;
                         verified against an access token's ``client_id``. Empty
                         -> the M2M path is DISABLED (user tokens only).
  COGNITO_M2M_SCOPE      Scope an M2M token must carry (default
                         ``pii-firewall/inference``).
  LISTEN_HOST            Bind host (default ``0.0.0.0`` - the SG restricts callers).
  LISTEN_PORT            Bind port (default ``8000`` - the port the SG exposes).
  BACKEND_URL            Real inference server (default ``http://127.0.0.1:8001``).
  PROXY_TIMEOUT          Upstream read timeout in seconds (default ``300``).
  JWKS_TTL               JWKS cache lifetime in seconds (default ``3600``).
  PUBLIC_PATHS           Comma-separated exact paths served WITHOUT auth
                         (default empty - every endpoint requires auth).
  UPSTREAM_ROUTES        Comma-separated ``<path>=<loopback URL>`` pairs that send a
                         path (exact, or as a ``<path>/`` prefix) to another local
                         server instead of BACKEND_URL. The PII-Detection host uses
                         ``/ocr=http://127.0.0.1:8002`` for the OCR service; the VL
                         host uses ``/v1/embeddings=http://127.0.0.1:8003`` for the
                         embedding server (BACKEND_URL is the Gemma server there).
                         Only http:// to 127.0.0.1, localhost or [::1] is accepted.
                         A routed path takes the same token check as every other
                         path unless it is also listed in M2M_ONLY_PATHS.
  M2M_ONLY_PATHS         Comma-separated paths (exact, or as a ``<path>/`` prefix)
                         that accept ONLY the machine-to-machine token with the
                         M2M scope; a user token is refused there (401, no login
                         redirect). The PII-Detection host sets ``/ocr``.

Every request path is checked before auth: a dot segment (``/./``, ``/../``), an
empty segment (``//``), a backslash, or a percent-encoded dot, slash or backslash
(``%2e``, ``%2f``, ``%5c``) is answered with 400 and never proxied, so a path cannot
be dressed up to reach one upstream while being matched against another's rule.

Usage
-----
    LISTEN_PORT=8000 BACKEND_URL=http://127.0.0.1:8001 \
    COGNITO_REGION=eu-central-1 COGNITO_USER_POOL_ID=... COGNITO_CLIENT_ID=... \
    COGNITO_DOMAIN=my-pool.auth.eu-central-1.amazoncognito.com \
    COGNITO_M2M_CLIENT_ID=... python3 auth_middleware.py
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import urlencode

# PyJWT verifies every token. scripts/inference-auth/install.sh pins it in the venv
# this service runs in; without it the process does not start.
import jwt
import requests
from jwt import PyJWKClient

import log_safety

LOG = logging.getLogger("pii_firewall.auth_middleware")

# What verifying a token can raise: PyJWT's errors (PyJWKClientError and every token
# error are PyJWTError), a malformed token or key (ValueError, TypeError, KeyError) and
# fetching the JWKS (OSError). Any other type reaches _handle's caller: the request is
# not proxied.
_JWT_ERRORS = (jwt.PyJWTError, ValueError, TypeError, KeyError, OSError)
# What handling one request can raise outside the proxied call itself: the socket
# (OSError) and a malformed request (ValueError, TypeError, KeyError). Any other type
# reaches _Server.handle_error, which logs its class name; the request is not proxied.
_HANDLER_ERRORS = (OSError, ValueError, TypeError, KeyError)

# Scope an M2M access token must carry to reach the inference tier. Mirrors
# ``orchestrator.cognito_m2m.SCOPE_INFERENCE``; this file is deployed standalone to
# the inference hosts (no backend package on their PYTHONPATH), so the string is
# repeated here rather than imported. ``tests/unit/test_cognito_m2m.py`` asserts the
# two stay equal.
DEFAULT_M2M_SCOPE = "pii-firewall/inference"

# Hop-by-hop headers must not be forwarded across a proxy (RFC 7230 s6.1).
# Content-Length and Host are recomputed per hop, so drop them here too.
_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "content-length",
        "host",
    }
)

# A header field-name is a token; a field-value must not contain CR, LF or NUL
# (RFC 9110 s5.1/s5.5). The upstream inference server is a separate process whose
# response headers we relay verbatim, so treat them as untrusted: a CR/LF smuggled
# into a name or value would terminate our header block early and let the upstream
# inject extra headers or a second response body into OUR response to the client
# (HTTP response splitting). Names are matched against the token grammar and
# dropped if they do not conform; values have the offending bytes removed.
_HEADER_NAME_TOKEN = re.compile(r"\A[!#$%&'*+\-.^_`|~0-9A-Za-z]+\Z")
_FORBIDDEN_IN_HEADER = ("\r", "\n", "\x00")


def _strip_header_control_bytes(text: str) -> str:
    """Remove every byte that could terminate a header line or field.

    The three calls are written out with literal arguments (rather than looping
    over ``_FORBIDDEN_IN_HEADER``) because this is the one place the CR/LF removal
    actually happens: keeping it explicit means the returned string is provably
    free of them by reading this line alone, and static analysers can see the
    same thing. Every value handed to ``send_header`` goes through here.
    """
    return text.replace("\r", "").replace("\x00", "").replace("\n", "")


def _safe_header_name(name: str) -> str:
    """Return ``name`` if it is a valid header token, else '' (meaning: drop it).

    A name carrying CR/LF/NUL is malformed, so it is dropped rather than stripped:
    silently splicing ``X-A\\r\\nX-B`` into the single header ``X-AX-B`` would
    invent a header the upstream never sent. The strip still runs so the value
    handed to ``send_header`` cannot contain those bytes by construction.
    """
    if any(bad in name for bad in _FORBIDDEN_IN_HEADER):
        return ""
    cleaned = _strip_header_control_bytes(name)
    return cleaned if _HEADER_NAME_TOKEN.match(cleaned) else ""


def _safe_header_value(value: str) -> str:
    """Strip CR/LF/NUL so a relayed value cannot terminate the header block."""
    return _strip_header_control_bytes(value).strip()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


class Config:
    """Immutable-ish view of the middleware configuration, loaded from env."""

    def __init__(self) -> None:
        self.region = _env("COGNITO_REGION")
        self.user_pool_id = _env("COGNITO_USER_POOL_ID")
        self.client_id = (_env("OIDC_CLIENT_ID") or _env("COGNITO_CLIENT_ID")).strip()
        # Store the hosted-UI base with a scheme; accept a bare host too.
        domain = _env("COGNITO_DOMAIN").strip()
        if domain and not domain.startswith(("http://", "https://")):
            domain = f"https://{domain}"
        self.domain = domain.rstrip("/")
        self.redirect_uri = _env("COGNITO_REDIRECT_URI")

        self.m2m_client_id = (_env("OIDC_M2M_CLIENT_ID")
                              or _env("COGNITO_M2M_CLIENT_ID")).strip()
        self.m2m_scope = (_env("OIDC_M2M_SCOPE")
                          or _env("COGNITO_M2M_SCOPE", DEFAULT_M2M_SCOPE)).strip()

        # Generic OIDC overrides (Keycloak mode). Unset -> the Cognito derivation.
        self.oidc_issuer = _env("OIDC_ISSUER").strip().rstrip("/")
        self.oidc_jwks_url = _env("OIDC_JWKS_URL").strip()
        self.oidc_authorize_url = _env("OIDC_AUTHORIZE_URL").strip()
        self.ca_file = _env("OIDC_CA_FILE").strip() or None
        self.client_id_claim = _env("OIDC_CLIENT_ID_CLAIM", "client_id").strip() or "client_id"
        self.token_type_claim = _env("OIDC_TOKEN_TYPE_CLAIM", "token_use").strip() or "token_use"
        self.token_type_value = _env("OIDC_TOKEN_TYPE_VALUE", "access").strip() or "access"

        _default_bind = os.environ.get("BIND_HOST", "")
        self.listen_host = _env("LISTEN_HOST", _default_bind)
        self.listen_port = int(_env("LISTEN_PORT", "8000"))
        self.backend_url = _env("BACKEND_URL", "http://127.0.0.1:8001").rstrip("/")
        self.proxy_timeout = float(_env("PROXY_TIMEOUT", "300"))
        self.jwks_ttl = int(_env("JWKS_TTL", "3600"))
        self.public_paths = frozenset(
            p.strip() for p in _env("PUBLIC_PATHS").split(",") if p.strip()
        )
        self.config_errors: list = []
        self.routes = self._parse_routes(_env("UPSTREAM_ROUTES"))
        self.m2m_only_paths = tuple(sorted(
            p.strip().rstrip("/") for p in _env("M2M_ONLY_PATHS").split(",")
            if p.strip().rstrip("/")
        ))
        for path in self.m2m_only_paths:
            if not _ROUTE_PATH.match(path) or not _safe_path(path):
                self.config_errors.append(f"M2M_ONLY_PATHS entry {path!r} is not a path")

    def _parse_routes(self, raw: str) -> tuple:
        """``/ocr=http://127.0.0.1:8002,...`` -> ((path, url), ...), longest first."""
        routes = []
        for item in (part.strip() for part in raw.split(",")):
            if not item:
                continue
            path, sep, url = item.partition("=")
            path, url = path.strip().rstrip("/"), url.strip().rstrip("/")
            if not sep or not _ROUTE_PATH.match(path) or not _safe_path(path):
                self.config_errors.append(f"UPSTREAM_ROUTES entry {item!r} has no valid path")
                continue
            if not _LOOPBACK_URL.match(url):
                self.config_errors.append(
                    f"UPSTREAM_ROUTES target for {path} must be http:// on a loopback "
                    "address with a port")
                continue
            routes.append((path, url))
        return tuple(sorted(routes, key=lambda r: len(r[0]), reverse=True))

    def upstream_for(self, path: str) -> str:
        """The base URL that serves ``path``: a matching route, else BACKEND_URL."""
        for prefix, url in self.routes:
            if _path_matches(path, prefix):
                return url
        return self.backend_url

    def requires_m2m(self, path: str) -> bool:
        return any(_path_matches(path, prefix) for prefix in self.m2m_only_paths)

    @property
    def jwt_enabled(self) -> bool:
        return bool(self.oidc_issuer or (self.region and self.user_pool_id))

    @property
    def m2m_enabled(self) -> bool:
        """True when a machine-to-machine access token can be accepted."""
        return bool(self.m2m_client_id and self.m2m_scope)

    @property
    def issuer(self) -> str:
        if self.oidc_issuer:
            return self.oidc_issuer
        return f"https://cognito-idp.{self.region}.amazonaws.com/{self.user_pool_id}"

    @property
    def jwks_url(self) -> str:
        return self.oidc_jwks_url or f"{self.issuer}/.well-known/jwks.json"

    def login_url(self) -> str:
        """IdP login URL (Cognito hosted UI / Keycloak), or '' if not configured."""
        if self.oidc_authorize_url and self.client_id:
            params = {"response_type": "code", "client_id": self.client_id,
                      "scope": "openid email profile"}
            if self.redirect_uri:
                params["redirect_uri"] = self.redirect_uri
            return f"{self.oidc_authorize_url}?{urlencode(params)}"
        if not (self.domain and self.client_id):
            return ""
        params = {
            "response_type": "code",
            "client_id": self.client_id,
            "scope": "openid email profile",
        }
        if self.redirect_uri:
            params["redirect_uri"] = self.redirect_uri
        return f"{self.domain}/login?{urlencode(params)}"

    def redacted(self) -> dict:
        """Config for logging, with secrets masked."""
        return {
            "region": self.region,
            "user_pool_id": self.user_pool_id,
            "client_id": self.client_id,
            "domain": self.domain,
            "redirect_uri": self.redirect_uri or "<none>",
            "m2m_client_id": self.m2m_client_id or "<unset>",
            "m2m_scope": self.m2m_scope or "<unset>",
            "issuer": self.issuer if self.jwt_enabled else "<unset>",
            "jwks_url": self.jwks_url if self.jwt_enabled else "<unset>",
            "ca_file": self.ca_file or "<system>",
            "client_id_claim": self.client_id_claim,
            "access_claim": f"{self.token_type_claim}={self.token_type_value}",
            "listen": f"{self.listen_host}:{self.listen_port}",
            "backend_url": self.backend_url,
            "proxy_timeout": self.proxy_timeout,
            "jwks_ttl": self.jwks_ttl,
            "public_paths": sorted(self.public_paths) or "<none>",
            "routes": [f"{p}={u}" for p, u in self.routes] or "<none>",
            "m2m_only_paths": list(self.m2m_only_paths) or "<none>",
            "jwt_enabled": self.jwt_enabled,
        }


# A route or M2M-only path: absolute, plain segments only.
_ROUTE_PATH = re.compile(r"\A(/[A-Za-z0-9._~-]+)+\Z")
# Route targets: plain http to this host's loopback interface, with a port.
_LOOPBACK_URL = re.compile(r"\Ahttp://(127\.0\.0\.1|localhost|\[::1\]):[0-9]{1,5}\Z")
# Rejected anywhere in a request path (see the module docstring).
_UNSAFE_PATH = re.compile(r"(^|/)\.{1,2}(/|$)|//|\\|%2e|%2f|%5c", re.IGNORECASE)


def _path_matches(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix + "/")


def _safe_path(path: str) -> bool:
    return path.startswith("/") and not _UNSAFE_PATH.search(path)


def _scopes(claims: dict) -> frozenset:
    """The scopes carried by an access token, as a set.

    Cognito puts them in a single space-delimited ``scope`` string (RFC 6749
    s3.3). A malformed or missing claim yields the empty set, which fails every
    scope check below.
    """
    raw = claims.get("scope")
    if not isinstance(raw, str):
        return frozenset()
    return frozenset(tok for tok in raw.split(" ") if tok)


# ---------------------------------------------------------------------------
# Cognito JWT verification (RS256, full signature check)
# ---------------------------------------------------------------------------
class CognitoValidator:
    """Verifies Cognito tokens against the pool's JWKS, for two kinds of caller.

    Signature (RS256), issuer and expiry are checked for both; what differs is the
    claim that says *who* the token belongs to:

      * a **user** token is accepted when ``aud`` or ``client_id`` is the browser
        app client (``COGNITO_CLIENT_ID``) - mirrors
        ``CognitoAuthenticator._verify_bearer`` in the orchestrator;
      * an **M2M** token is accepted when ``token_use`` is ``access``,
        ``client_id`` is the Backend's M2M app client
        (``COGNITO_M2M_CLIENT_ID``) and ``scope`` contains the required scope
        (``COGNITO_M2M_SCOPE``).

    ``token_use`` is required on the M2M path so an *id* token - which Cognito also
    issues to a client and which carries no scopes - can never stand in for an
    access token granted the inference scope.

    Returns a boolean rather than raising, because the caller only needs allow/deny.
    """

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        self._issuer = cfg.issuer
        self._client_id = cfg.client_id
        self._m2m_client_id = cfg.m2m_client_id
        self._m2m_scope = cfg.m2m_scope
        self._client_id_claim = cfg.client_id_claim
        self._type_claim = cfg.token_type_claim
        self._type_value = cfg.token_type_value
        self._jwks: Optional[PyJWKClient] = None
        if cfg.jwt_enabled:
            extra = {}
            if cfg.ca_file:
                import ssl

                extra["ssl_context"] = ssl.create_default_context(cafile=cfg.ca_file)
            # cache_keys keeps fetched signing keys in memory; lifespan bounds
            # how long the JWKS document itself is trusted before a refetch.
            self._jwks = PyJWKClient(
                cfg.jwks_url,
                cache_keys=True,
                lifespan=cfg.jwks_ttl,
                **extra,
            )

    def is_valid(self, token: str, m2m_only: bool = False) -> bool:
        """True for a verified token of an accepted kind. ``m2m_only`` accepts only
        the M2M access token with the required scope (no user token)."""
        if not token:
            return False
        if self._jwks is None:
            LOG.error("JWT verification requested but COGNITO_REGION/USER_POOL_ID unset.")
            return False
        try:
            signing_key = self._jwks.get_signing_key_from_jwt(token).key
            claims = jwt.decode(
                token,
                signing_key,
                algorithms=["RS256"],
                issuer=self._issuer,
                # Cognito access tokens carry client_id (not aud); id tokens carry
                # aud. We check both ourselves below, so skip PyJWT's aud check.
                options={"verify_aud": False, "require": ["exp", "iss"]},
            )
        except _JWT_ERRORS as exc:  # a verification failure => not valid
            LOG.info("JWT rejected: %s", type(exc).__name__)
            return False

        if self._accepts_m2m(claims) or (not m2m_only and self._accepts_user(claims)):
            return True
        LOG.info(
            "JWT rejected: neither a user token for this app client nor an M2M "
            "token with the %s scope (%s=%r sub=%r)",
            self._m2m_scope or "<m2m disabled>",
            self._type_claim,
            claims.get(self._type_claim),
            claims.get("sub"),
        )
        return False

    def _accepts_user(self, claims: dict) -> bool:
        """A browser/ALB-authenticated token for the user-facing app client."""
        if not self._client_id:
            return False
        aud = claims.get("aud")
        audiences = aud if isinstance(aud, list) else [aud]
        return self._client_id in (*audiences, claims.get(self._client_id_claim))

    def _accepts_m2m(self, claims: dict) -> bool:
        """A client_credentials access token for the Backend, scoped to inference."""
        if not (self._m2m_client_id and self._m2m_scope):
            return False
        if claims.get(self._type_claim) != self._type_value:
            return False
        if claims.get(self._client_id_claim) != self._m2m_client_id:
            return False
        return self._m2m_scope in _scopes(claims)


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------
class AuthProxyHandler(BaseHTTPRequestHandler):
    # HTTP/1.1 so we can keep connections alive; we always send Content-Length.
    protocol_version = "HTTP/1.1"
    server_version = "pii-firewall-auth/1.0"

    # Injected by main() before the server starts.
    cfg: Config
    validator: CognitoValidator

    # -- auth ---------------------------------------------------------------
    def _authorized(self, m2m_only: bool = False) -> bool:
        """True only for a verified Cognito Bearer token (user or M2M; with
        ``m2m_only`` the M2M token with the required scope only).

        There is deliberately no second, non-JWT credential: every credential this
        accepts expires, so a captured one is useless within the hour.
        """
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return False
        return self.validator.is_valid(auth[7:].strip(), m2m_only=m2m_only)

    def _path_only(self) -> str:
        return self.path.split("?", 1)[0]

    # -- responses ----------------------------------------------------------
    def _send_bytes(self, status: int, body: bytes, headers: Optional[dict] = None) -> None:
        self.send_response(status)
        # These call sites all pass literals today, but they are routed through the
        # same sanitizers as the proxy path so that every send_header call in this
        # file has exactly one, auditable, CR/LF-free source of header text.
        for key, val in (headers or {}).items():
            safe_key = _safe_header_name(key)
            if not safe_key:
                LOG.warning("Dropping malformed response header name %r", key)
                continue
            self.send_header(safe_key, _safe_header_value(val))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _deny(self, machine_path: bool = False) -> None:
        """302 -> Cognito login when possible, else 401. Never proxies.

        ``machine_path``: an M2M-only path, where a login redirect cannot help; 401.
        """
        # We deliberately do NOT read the request body on the deny path (it could
        # be a large unauthenticated upload). On an HTTP/1.1 keep-alive socket that
        # unread body would corrupt the next request, so close the connection.
        self.close_connection = True
        login = "" if machine_path else self.cfg.login_url()
        if login:
            LOG.warning("BLOCKED unauthenticated %s %s -> 302 login", self.command, self._path_only())
            self._send_bytes(
                302,
                b"",
                {
                    "Location": login,
                    "WWW-Authenticate": 'Bearer realm="pii-firewall"',
                    "Cache-Control": "no-store",
                    "Connection": "close",
                },
            )
        else:
            LOG.warning("BLOCKED unauthenticated %s %s -> 401", self.command, self._path_only())
            body = b'{"error":"authentication required"}'
            self._send_bytes(
                401,
                body,
                {
                    "WWW-Authenticate": 'Bearer realm="pii-firewall"',
                    "Content-Type": "application/json",
                    "Connection": "close",
                },
            )

    # -- proxying -----------------------------------------------------------
    def _proxy(self) -> None:
        length = int(self.headers.get("Content-Length", 0) or 0)
        body = self.rfile.read(length) if length > 0 else None

        base = self.cfg.upstream_for(self._path_only())
        url = base + self.path
        if not url.startswith(("http://", "https://")):
            raise ValueError(f"Unsupported URL scheme: {url}")
        # Forward all client headers verbatim except hop-by-hop ones. This
        # preserves Content-Type (critical for Gemma's multipart /detect-image
        # upload) and any Authorization header the backend may want to inspect.
        headers = {
            key: val
            for key, val in self.headers.items()
            if key.lower() not in _HOP_BY_HOP
        }
        # requests would otherwise advertise gzip/deflate on behalf of a client
        # that never asked for it. Only fill it in when the client sent nothing.
        headers.setdefault("Accept-Encoding", "identity")

        try:
            # requests (not urllib) so only http/https can ever be dispatched;
            # redirects are relayed to the client rather than followed here, and
            # a non-2xx upstream status is a normal response to pass through.
            resp = requests.request(
                self.command,
                url,
                data=body,
                headers=headers,
                timeout=self.cfg.proxy_timeout,
                allow_redirects=False,
                stream=True,
            )
        except requests.RequestException as exc:
            LOG.error("Upstream %s unreachable: %s", base, type(exc).__name__)
            body = json.dumps({"error": "upstream unavailable"}).encode()
            self._send_bytes(502, body, {"Content-Type": "application/json"})
            return

        try:
            # decode_content=False keeps the body exactly as the upstream sent it,
            # so a relayed Content-Encoding header still describes these bytes. If
            # requests were allowed to transparently decompress, the header and the
            # payload would disagree and the client could not decode the response.
            data = resp.raw.read(decode_content=False)
            status = resp.status_code
            resp_headers = list(resp.headers.items())
        finally:
            resp.close()

        self.send_response(status)
        for key, val in resp_headers:
            if key.lower() in _HOP_BY_HOP:
                continue
            safe_key = _safe_header_name(key)
            if not safe_key:
                LOG.warning("Dropping malformed upstream header name %r", key)
                continue
            self.send_header(safe_key, _safe_header_value(val))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    # -- dispatch -----------------------------------------------------------
    def _handle(self) -> None:
        try:
            path = self._path_only()
            if not _safe_path(path):
                LOG.warning("BLOCKED %s with an unsafe path -> 400", self.command)
                self.close_connection = True
                self._send_bytes(400, b'{"error":"bad request path"}',
                                 {"Content-Type": "application/json",
                                  "Connection": "close"})
            elif self.cfg.requires_m2m(path):
                if self._authorized(m2m_only=True):
                    self._proxy()
                else:
                    self._deny(machine_path=True)
            elif path in self.cfg.public_paths or self._authorized():
                self._proxy()
            else:
                self._deny()
        except BrokenPipeError:  # client hung up mid-response; nothing to do
            pass
        except _HANDLER_ERRORS as exc:  # never leak a stack trace to the client
            LOG.error("Unhandled error proxying %s %s (%s)", self.command, self.path,
                      type(exc).__name__)
            try:
                self.close_connection = True
                self._send_bytes(
                    500,
                    b'{"error":"internal proxy error"}',
                    {"Content-Type": "application/json", "Connection": "close"},
                )
            except OSError as send_exc:  # the response was already partly sent
                LOG.debug("Could not send the 500 response (%s).", type(send_exc).__name__)

    # All methods funnel through the same auth + proxy path. OPTIONS is included
    # deliberately: "every endpoint requires auth" (see PUBLIC_PATHS to exempt).
    do_GET = _handle
    do_POST = _handle
    do_PUT = _handle
    do_PATCH = _handle
    do_DELETE = _handle
    do_HEAD = _handle
    do_OPTIONS = _handle

    # Route access logs through logging instead of stderr's default format.
    def log_message(self, fmt: str, *args) -> None:
        LOG.info("%s - %s", self.address_string(), fmt % args)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
class _Server(ThreadingHTTPServer):
    """``ThreadingHTTPServer`` whose unhandled request errors are logged by class
    name. The default ``handle_error`` prints the traceback to stderr."""

    def handle_error(self, request, client_address) -> None:
        error = sys.exc_info()[1]
        LOG.error("Unhandled error while serving a request (%s).", type(error).__name__)


def build_server(cfg: Optional[Config] = None) -> ThreadingHTTPServer:
    cfg = cfg or Config()
    AuthProxyHandler.cfg = cfg
    AuthProxyHandler.validator = CognitoValidator(cfg)
    # ThreadingHTTPServer: inference calls are long-running; one blocked request
    # must not stall the others. daemon_threads lets the process exit cleanly.
    httpd = _Server((cfg.listen_host, cfg.listen_port), AuthProxyHandler)
    httpd.daemon_threads = True
    return httpd


def main(argv: Optional[list] = None) -> int:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s [auth] %(message)s",
    )
    log_safety.install()
    cfg = Config()

    if not cfg.jwt_enabled:
        LOG.error(
            "Refusing to start: JWT verification is not configured "
            "(COGNITO_REGION + COGNITO_USER_POOL_ID, or OIDC_ISSUER), so no request could ever "
            "authenticate. There is no shared-key fallback by design."
        )
        return 2
    if cfg.config_errors:
        for problem in cfg.config_errors:
            LOG.error("Refusing to start: %s", problem)
        return 2
    if not cfg.m2m_enabled:
        LOG.warning(
            "COGNITO_M2M_CLIENT_ID unset: machine-to-machine access tokens are "
            "rejected, so the Backend cannot reach this inference server."
        )
    if not cfg.client_id:
        LOG.warning(
            "COGNITO_CLIENT_ID unset: user tokens are rejected and no hosted-UI "
            "login URL can be built (denials will be 401, not 302)."
        )

    LOG.info("auth middleware config: %s", json.dumps(cfg.redacted(), default=str))
    httpd = build_server(cfg)
    LOG.info(
        "listening on %s:%s -> proxying authenticated traffic to %s (routes: %s)",
        cfg.listen_host,
        cfg.listen_port,
        cfg.backend_url,
        ", ".join(f"{p}->{u}" for p, u in cfg.routes) or "none",
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        LOG.info("shutting down")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
