# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""
Localhost-integration tests for ``backend/auth_middleware.py``'s reverse proxy.

No AWS and no Cognito pool, but the token check is REAL: tokens are signed RS256
with a local key and the middleware's ``jwt.decode`` runs unmodified against a
fake JWKS fetch (see ``cognito_test_support``), so signature, issuer and expiry
are genuinely enforced. The upstream is a tiny stub, so the relay itself --
status codes, headers, bodies, HEAD handling and the unreachable-upstream path --
is exercised end to end. Everything binds 127.0.0.1 on ephemeral ports.

The middleware accepts exactly one credential: ``Authorization: Bearer`` with
either a user token for the browser app client or a machine-to-machine access
token scoped ``pii-firewall/inference``. A valid token in any other header is
refused.

WHY THESE EXIST
---------------
``_proxy`` relays with ``requests``, which returns a non-2xx upstream response as a
normal response (one relay branch for every status). It also advertises gzip by
default and transparently decompresses, which would leave a relayed
``Content-Encoding`` header describing bytes the proxy does not hold. These tests pin
down the relay behaviour.
"""
from __future__ import annotations

from typing import Optional

import gzip
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests
from cryptography.hazmat.primitives.asymmetric import rsa

import auth_middleware as mw
from cognito_test_support import (
    FakeJwksClient,
    M2M_CLIENT_ID,
    REGION,
    USER_CLIENT_ID,
    USER_POOL_ID,
    USE_ID,
    m2m_claims,
    new_m2m_token,
    sign_token,
    user_claims,
)


INFERENCE_SCOPE = mw.DEFAULT_M2M_SCOPE

# A signed, correctly-scoped service token - the credential the Backend actually
# sends. Minted per module load, never a literal.
_SERVICE_TOKEN = new_m2m_token(INFERENCE_SCOPE)


# --------------------------------------------------------------------------- #
# Stub upstream
# --------------------------------------------------------------------------- #
class _UpstreamHandler(BaseHTTPRequestHandler):
    """Echoes request details back, or reproduces whatever the path asks for."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *_a) -> None:  # keep test output quiet
        pass

    def _respond(self) -> None:
        path = self.path
        length = int(self.headers.get("Content-Length", 0) or 0)
        body_in = self.rfile.read(length) if length > 0 else b""

        if path.startswith("/status/"):
            code = int(path.rsplit("/", 1)[-1])
            payload = json.dumps({"upstream_status": code}).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            # Hop-by-hop headers the proxy must not forward.
            self.send_header("Connection", "keep-alive")
            self.send_header("Transfer-Encoding", "identity")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(payload)
            return

        if path == "/gzip":
            raw = b'{"compressed": true}'
            payload = gzip.compress(raw)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        payload = json.dumps(
            {
                "method": self.command,
                "path": path,
                "body": body_in.decode("utf-8", "replace"),
                "content_type": self.headers.get("Content-Type", ""),
                "accept_encoding": self.headers.get("Accept-Encoding", ""),
                "saw_authorization": "Authorization" in self.headers,
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("X-Upstream-Marker", "hit")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    do_GET = _respond
    do_POST = _respond
    do_PUT = _respond
    do_DELETE = _respond
    do_HEAD = _respond


class _Server:
    def __init__(self, httpd) -> None:
        self.httpd = httpd
        self.port = httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def _stub_upstream() -> _Server:
    return _Server(ThreadingHTTPServer(("127.0.0.1", 0), _UpstreamHandler))


def _configure(monkeypatch, backend_url: str, **overrides) -> None:
    """Point the middleware at ``backend_url`` with a full Cognito configuration."""
    env = {
        "BACKEND_URL": backend_url,
        "LISTEN_HOST": "127.0.0.1",
        "LISTEN_PORT": "0",  # ephemeral
        "COGNITO_REGION": REGION,
        "COGNITO_USER_POOL_ID": USER_POOL_ID,
        "COGNITO_CLIENT_ID": USER_CLIENT_ID,
        "COGNITO_M2M_CLIENT_ID": M2M_CLIENT_ID,
        "COGNITO_DOMAIN": "pii-firewall-test.auth.eu-central-1.amazoncognito.com",
        "COGNITO_REDIRECT_URI": "",
    }
    env.update(overrides)
    for name, value in env.items():
        monkeypatch.setenv(name, value)


def _middleware(backend_url: str, monkeypatch, **overrides) -> _Server:
    """The real middleware (via build_server, so cfg AND validator are wired).

    Only the JWKS *fetch* is replaced, so ``CognitoValidator.is_valid`` runs its
    real PyJWT verification: a test that passes here would not pass against an
    unsigned, expired or wrongly-issued token.
    """
    _configure(monkeypatch, backend_url, **overrides)
    server = mw.build_server()
    mw.AuthProxyHandler.validator._jwks = FakeJwksClient()
    return _Server(server)


@pytest.fixture()
def upstream():
    server = _stub_upstream()
    yield server
    server.close()


@pytest.fixture()
def proxy(upstream, monkeypatch):
    server = _middleware(upstream.url, monkeypatch)
    yield server
    server.close()


def _auth(token: Optional[str] = None) -> dict:
    return {"Authorization": f"Bearer {token or _SERVICE_TOKEN}"}


def _get(proxy, path, **kwargs):
    return requests.get(
        f"{proxy.url}{path}",
        headers={**_auth(), **kwargs.pop("headers", {})},
        timeout=10,
        **kwargs,
    )


# --------------------------------------------------------------------------- #
# Happy path
# --------------------------------------------------------------------------- #
def test_get_is_relayed_with_status_headers_and_body(proxy):
    resp = _get(proxy, "/echo")
    assert resp.status_code == 200
    assert resp.headers["X-Upstream-Marker"] == "hit"
    body = resp.json()
    assert body["method"] == "GET"
    assert body["path"] == "/echo"


def test_post_body_and_content_type_survive_the_relay(proxy):
    resp = requests.post(
        f"{proxy.url}/echo",
        headers={**_auth(), "Content-Type": "application/json"},
        data=b'{"hello": "world"}',
        timeout=10,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["method"] == "POST"
    assert body["body"] == '{"hello": "world"}'
    assert body["content_type"] == "application/json"


def test_head_returns_headers_without_a_body(proxy):
    resp = requests.head(
        f"{proxy.url}/echo", headers=_auth(), timeout=10
    )
    assert resp.status_code == 200
    assert resp.content == b""


# --------------------------------------------------------------------------- #
# Non-2xx: urllib raised HTTPError here, requests does not
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("code", [400, 404, 409, 500, 503])
def test_upstream_error_statuses_are_relayed_not_swallowed(proxy, code):
    resp = _get(proxy, f"/status/{code}")
    assert resp.status_code == code
    assert resp.json() == {"upstream_status": code}


def test_hop_by_hop_headers_are_not_forwarded(proxy):
    resp = _get(proxy, "/status/200")
    assert "transfer-encoding" not in {k.lower() for k in resp.headers}
    # Content-Length is recomputed by the proxy from the body it actually sends.
    assert int(resp.headers["Content-Length"]) == len(resp.content)


# --------------------------------------------------------------------------- #
# Encoding fidelity
# --------------------------------------------------------------------------- #
def test_client_accept_encoding_is_forwarded_verbatim(proxy):
    resp = _get(proxy, "/echo", headers={"Accept-Encoding": "gzip"})
    assert resp.json()["accept_encoding"] == "gzip"


def test_identity_is_used_when_the_client_asks_for_no_encoding(proxy):
    """requests must not advertise gzip for a client that never asked for it."""
    session = requests.Session()
    # Session default is "gzip, deflate"; None removes the header entirely.
    session.headers["Accept-Encoding"] = None
    resp = session.get(
        f"{proxy.url}/echo", headers=_auth(), timeout=10
    )
    assert resp.json()["accept_encoding"] == "identity"


def test_encoded_upstream_body_is_relayed_without_being_decoded(proxy):
    """Content-Encoding and the body must still agree after the relay."""
    resp = _get(proxy, "/gzip", headers={"Accept-Encoding": "gzip"})
    assert resp.status_code == 200
    assert resp.headers["Content-Encoding"] == "gzip"
    # requests decodes it here; it could not if the proxy had already done so.
    assert resp.json() == {"compressed": True}
    # Content-Length describes the encoded bytes actually on the wire.
    assert int(resp.headers["Content-Length"]) == len(gzip.compress(b'{"compressed": true}'))


# --------------------------------------------------------------------------- #
# Failure + auth posture
# --------------------------------------------------------------------------- #
def test_unreachable_upstream_returns_502(upstream, monkeypatch):
    dead_port = upstream.port
    upstream.close()  # nothing is listening on dead_port now
    server = _middleware(f"http://127.0.0.1:{dead_port}", monkeypatch)
    try:
        resp = requests.get(
            f"{server.url}/echo",
            headers=_auth(),
            timeout=10,
        )
        assert resp.status_code == 502
        assert resp.json()["error"] == "upstream unavailable"
    finally:
        server.close()


def test_unauthenticated_request_never_reaches_the_upstream(proxy):
    # allow_redirects=False: the 302 points at the real Cognito hosted UI, and
    # following it would turn this into a DNS-dependent test.
    resp = requests.get(f"{proxy.url}/echo", timeout=10, allow_redirects=False)
    assert resp.status_code == 302
    assert "X-Upstream-Marker" not in resp.headers


# --------------------------------------------------------------------------- #
# Relayed-header sanitisation (HTTP response splitting)
# --------------------------------------------------------------------------- #
# The upstream inference server is a separate process, so its response headers are
# untrusted input. A CR/LF smuggled into a relayed name or value would close our
# header block early and let the upstream inject headers or a whole second response
# into what the client receives. _proxy sanitises both halves before send_header.
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("plain", "plain"),
        ("has\rcarriage", "hascarriage"),
        ("has\nnewline", "hasnewline"),
        ("split\r\nX-Injected: evil", "splitX-Injected: evil"),
        ("nul\x00byte", "nulbyte"),
        ("  padded  ", "padded"),
    ],
)
def test_safe_header_value_strips_control_characters(raw, expected):
    cleaned = mw._safe_header_value(raw)
    assert cleaned == expected
    assert "\r" not in cleaned and "\n" not in cleaned and "\x00" not in cleaned


@pytest.mark.parametrize(
    "raw",
    ["X-Normal", "Content-Type", "x_custom", "X-With-Digits9"],
)
def test_safe_header_name_keeps_valid_tokens(raw):
    assert mw._safe_header_name(raw) == raw


@pytest.mark.parametrize(
    "raw",
    [
        "X-Bad\r\nX-Injected",   # would split the header block
        "X-Bad Name",            # space is not a token character
        "X-Bad:Colon",           # colon terminates the name
        "",                      # empty name
        "\r\n",                  # nothing left after stripping
    ],
)
def test_safe_header_name_rejects_non_token_names(raw):
    """A name that is not a valid token is dropped ('') rather than relayed."""
    assert mw._safe_header_name(raw) == ""


def test_relayed_upstream_headers_reach_the_client_intact(proxy):
    """Sanitisation must not damage ordinary headers."""
    resp = _get(proxy, "/echo")
    assert resp.headers["X-Upstream-Marker"] == "hit"
    assert resp.headers["Content-Type"] == "application/json"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("clean", "clean"),
        ("a\rb", "ab"),
        ("a\nb", "ab"),
        ("a\r\nb", "ab"),
        ("a\x00b", "ab"),
        ("\r\n\r\n", ""),
        ("mixed\r\n\x00end", "mixedend"),
    ],
)
def test_strip_header_control_bytes_removes_every_terminator(raw, expected):
    """The single choke point through which all header text passes.

    Both `_safe_header_name` and `_safe_header_value` delegate here, so this is
    the one function that has to be exhaustively correct: whatever it returns is
    what reaches `send_header`.
    """
    cleaned = mw._strip_header_control_bytes(raw)
    assert cleaned == expected
    assert not set(cleaned) & {"\r", "\n", "\x00"}


def test_deny_path_headers_survive_sanitisation(proxy):
    """`_send_bytes` routes its headers through the sanitisers too; the 302's
    own headers must still arrive unchanged."""
    resp = requests.get(f"{proxy.url}/private", timeout=10, allow_redirects=False)
    assert resp.status_code == 302
    assert "amazoncognito.com/login" in resp.headers["Location"]
    assert resp.headers["WWW-Authenticate"] == 'Bearer realm="pii-firewall"'
    assert resp.headers["Cache-Control"] == "no-store"
    assert resp.headers["Connection"] == "close"


def test_denials_fall_back_to_401_without_a_login_url(upstream, monkeypatch):
    """With no hosted-UI domain there is nowhere to redirect, so deny with 401."""
    server = _middleware(upstream.url, monkeypatch, COGNITO_DOMAIN="")
    try:
        resp = requests.get(f"{server.url}/private", timeout=10, allow_redirects=False)
        assert resp.status_code == 401
        assert resp.headers["WWW-Authenticate"] == 'Bearer realm="pii-firewall"'
        assert resp.headers["Content-Type"] == "application/json"
        assert resp.headers["Connection"] == "close"
        assert resp.json()["error"] == "authentication required"
    finally:
        server.close()


# --------------------------------------------------------------------------- #
# Which credentials are accepted
# --------------------------------------------------------------------------- #
def test_a_scoped_service_token_is_accepted(proxy):
    """The credential the Backend sends: client_credentials, inference scope."""
    resp = requests.get(f"{proxy.url}/health", headers=_auth(), timeout=10,
                        allow_redirects=False)
    assert resp.status_code == 200


def test_a_user_token_for_the_browser_client_is_accepted(proxy):
    """The human path still works: aud/client_id is the browser app client."""
    token = sign_token(user_claims(client_id=USER_CLIENT_ID))
    resp = requests.get(f"{proxy.url}/health", headers=_auth(token), timeout=10,
                        allow_redirects=False)
    assert resp.status_code == 200


def test_a_user_id_token_is_accepted_by_audience(proxy):
    token = sign_token(user_claims(client_id="", audience=USER_CLIENT_ID))
    resp = requests.get(f"{proxy.url}/health", headers=_auth(token), timeout=10,
                        allow_redirects=False)
    assert resp.status_code == 200


@pytest.mark.parametrize(
    "token_factory, reason",
    [
        (lambda: new_m2m_token(INFERENCE_SCOPE, client_id="some-other-client"),
         "a token minted by a different app client"),
        (lambda: new_m2m_token("pii-firewall/vault"),
         "the vault scope, not the inference scope"),
        (lambda: new_m2m_token(INFERENCE_SCOPE, expires_in=-60), "an expired token"),
        (lambda: new_m2m_token(INFERENCE_SCOPE, token_use=USE_ID),
         "an id token (no scopes) standing in for an access token"),
        (lambda: new_m2m_token(INFERENCE_SCOPE, issuer="https://evil.example/pool"),
         "a token from another issuer"),
        (lambda: "not.a.jwt", "a value that is not a token at all"),
    ],
)
def test_unauthorized_tokens_are_denied(proxy, token_factory, reason):
    resp = requests.get(f"{proxy.url}/health", headers=_auth(token_factory()),
                        timeout=10, allow_redirects=False)
    assert resp.status_code == 302, reason
    assert "amazoncognito.com/login" in resp.headers.get("Location", "")


def test_a_token_signed_by_another_key_is_denied(proxy):
    """The RS256 signature is really verified, not just the claims compared."""
    other_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    forged = sign_token(m2m_claims(scope=INFERENCE_SCOPE), key=other_key)
    resp = requests.get(f"{proxy.url}/health", headers=_auth(forged), timeout=10,
                        allow_redirects=False)
    assert resp.status_code == 302


def test_a_valid_token_in_another_header_is_not_a_credential(proxy):
    """Only ``Authorization`` is read: a perfectly valid token sent under any other
    header is refused."""
    resp = requests.get(
        f"{proxy.url}/health",
        headers={"X-Api-Key": _SERVICE_TOKEN},
        timeout=10,
        allow_redirects=False,
    )
    assert resp.status_code == 302


def test_a_token_without_the_bearer_scheme_is_denied(proxy):
    resp = requests.get(f"{proxy.url}/health",
                        headers={"Authorization": _SERVICE_TOKEN},
                        timeout=10, allow_redirects=False)
    assert resp.status_code == 302


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def test_the_m2m_path_is_disabled_without_a_client_id(upstream, monkeypatch):
    """Fail closed: no pinned client id means no service token is accepted."""
    server = _middleware(upstream.url, monkeypatch, COGNITO_M2M_CLIENT_ID="")
    try:
        assert mw.AuthProxyHandler.cfg.m2m_enabled is False
        resp = requests.get(f"{server.url}/health", headers=_auth(), timeout=10,
                            allow_redirects=False)
        assert resp.status_code == 302
    finally:
        server.close()


def test_the_rendered_config_holds_no_credential(monkeypatch):
    """There is nothing left to mask, and that is the property worth pinning.

    Every value the middleware logs is a public identifier (pool id, client ids,
    scope, ports). If a secret-bearing field is ever added
    back, this fails and whoever added it has to say why.
    """
    _configure(monkeypatch, "http://127.0.0.1:1")
    rendered = mw.Config().redacted()
    assert set(rendered) == {
        "region", "user_pool_id", "client_id", "domain", "redirect_uri",
        "m2m_client_id", "m2m_scope", "listen", "backend_url", "proxy_timeout",
        "jwks_ttl", "public_paths", "jwt_enabled",
        # Cognito OR Keycloak: the issuer and JWKS URLs, the CA
        # bundle PATH and the claim names - all public configuration.
        "issuer", "jwks_url", "ca_file", "client_id_claim", "access_claim",
        # OCR on the PII-Detection host: per-path upstreams and the
        # paths that take only the M2M token - paths and loopback URLs.
        "routes", "m2m_only_paths",
    }
    # No field name suggests a credential, and no value is one.
    for name in rendered:
        assert not any(
            marker in name for marker in ("secret", "password", "key", "token")
        ) or name in {"m2m_client_id"}, name
    assert rendered["m2m_scope"] == INFERENCE_SCOPE
    assert rendered["jwt_enabled"] is True
