# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The auth middleware's /ocr route on the PII-Detection host.

The middleware sends ``/ocr`` to the OCR service (UPSTREAM_ROUTES) and accepts there
ONLY the Backend's M2M access token with the ``pii-firewall/inference`` scope
(M2M_ONLY_PATHS); every other path still goes to GLiNER with the old rules. Tested end
to end over localhost with real RS256 tokens, in BOTH identity-provider modes:

* Cognito: ``token_use=access``, ``client_id`` claim;
* Keycloak: ``typ=Bearer``, ``azp`` claim, the realm issuer.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

import auth_middleware as mw
from cognito_test_support import (
    FakeJwksClient,
    M2M_CLIENT_ID,
    REGION,
    USER_CLIENT_ID,
    USER_POOL_ID,
    new_m2m_token,
    sign_token,
    user_claims,
)

INFERENCE = "pii-firewall/inference"
KC_ISSUER = "https://alb.example.test/auth/realms/pii-firewall"
KC_WEB, KC_M2M = "pii-firewall-web", "pii-firewall-m2m"
# What marks a Keycloak access token: (claim, value).
_KC_ACCESS = ("typ", "Bearer")


class _Tagged(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    tag = "?"

    def log_message(self, *_a):
        pass

    def _respond(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length:
            self.rfile.read(length)
        body = json.dumps({"upstream": self.tag, "path": self.path}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = _respond


def _serve(httpd):
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


@pytest.fixture
def upstreams():
    gliner = type("G", (_Tagged,), {"tag": "gliner"})
    ocr = type("O", (_Tagged,), {"tag": "ocr"})
    servers = [_serve(ThreadingHTTPServer(("127.0.0.1", 0), h)) for h in (gliner, ocr)]
    yield [f"http://127.0.0.1:{s.server_address[1]}" for s in servers]
    for s in servers:
        s.shutdown()
        s.server_close()


def _kc_m2m(scope, **over):
    now = int(time.time())
    claims = {"iss": KC_ISSUER, "sub": "svc", "typ": "Bearer", "azp": KC_M2M,
              "scope": scope, "iat": now, "exp": now + 3600}
    claims.update(over)
    return sign_token(claims)


def _kc_user():
    now = int(time.time())
    return sign_token({"iss": KC_ISSUER, "sub": "u", "typ": "Bearer", "azp": KC_WEB,
                       "aud": "account", "iat": now, "exp": now + 3600})


_MODES = {
    "cognito": dict(
        env={"COGNITO_REGION": REGION, "COGNITO_USER_POOL_ID": USER_POOL_ID,
             "COGNITO_CLIENT_ID": USER_CLIENT_ID, "COGNITO_M2M_CLIENT_ID": M2M_CLIENT_ID,
             "COGNITO_DOMAIN": "pool.auth.eu-central-1.amazoncognito.com"},
        good=lambda: new_m2m_token(INFERENCE),
        wrong_scope=lambda: new_m2m_token("pii-firewall/vault"),
        wrong_client=lambda: new_m2m_token(INFERENCE, client_id="another-client"),
        user=lambda: sign_token(user_claims(client_id=USER_CLIENT_ID)),
    ),
    "keycloak": dict(
        env={"OIDC_ISSUER": KC_ISSUER, "OIDC_JWKS_URL": f"{KC_ISSUER}/certs",
             "OIDC_AUTHORIZE_URL": f"{KC_ISSUER}/protocol/openid-connect/auth",
             "OIDC_CLIENT_ID": KC_WEB, "OIDC_M2M_CLIENT_ID": KC_M2M,
             "OIDC_CLIENT_ID_CLAIM": "azp", "OIDC_TOKEN_TYPE_CLAIM": _KC_ACCESS[0],
             "OIDC_TOKEN_TYPE_VALUE": _KC_ACCESS[1]},
        good=lambda: _kc_m2m(INFERENCE),
        wrong_scope=lambda: _kc_m2m("pii-firewall/vault"),
        wrong_client=lambda: _kc_m2m(INFERENCE, azp="someone-else"),
        user=_kc_user,
    ),
}


@pytest.fixture(params=sorted(_MODES))
def mode(request, upstreams, monkeypatch):
    spec = _MODES[request.param]
    for name in ("COGNITO_REGION", "COGNITO_USER_POOL_ID", "COGNITO_CLIENT_ID",
                 "COGNITO_M2M_CLIENT_ID", "COGNITO_DOMAIN", "COGNITO_REDIRECT_URI",
                 "OIDC_ISSUER", "OIDC_JWKS_URL", "OIDC_AUTHORIZE_URL", "OIDC_CLIENT_ID",
                 "OIDC_M2M_CLIENT_ID", "OIDC_CLIENT_ID_CLAIM", "OIDC_TOKEN_TYPE_CLAIM",
                 "OIDC_TOKEN_TYPE_VALUE", "OIDC_CA_FILE", "PUBLIC_PATHS"):
        monkeypatch.delenv(name, raising=False)
    gliner_url, ocr_url = upstreams
    env = {**spec["env"], "BACKEND_URL": gliner_url, "LISTEN_HOST": "127.0.0.1",
           "LISTEN_PORT": "0", "UPSTREAM_ROUTES": f"/ocr={ocr_url}",
           "M2M_ONLY_PATHS": "/ocr"}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    httpd = mw.build_server()
    mw.AuthProxyHandler.validator._jwks = FakeJwksClient()
    _serve(httpd)
    spec = dict(spec, url=f"http://127.0.0.1:{httpd.server_address[1]}")
    yield spec
    httpd.shutdown()
    httpd.server_close()


def _post(mode, path, token=None):
    headers = {"Content-Type": "image/png"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return requests.post(mode["url"] + path, data=b"\x89PNG\r\n\x1a\nxx", headers=headers,
                         timeout=10, allow_redirects=False)


def test_the_inference_m2m_token_reaches_the_ocr_service(mode):
    resp = _post(mode, "/ocr", mode["good"]())
    assert resp.status_code == 200
    assert resp.json() == {"upstream": "ocr", "path": "/ocr"}


def test_other_paths_still_go_to_gliner(mode):
    resp = _post(mode, "/detect", mode["good"]())
    assert resp.status_code == 200 and resp.json()["upstream"] == "gliner"


@pytest.mark.parametrize("kind", ["missing", "wrong_scope", "wrong_client", "user",
                                  "garbage"])
def test_the_ocr_route_refuses_everything_else_with_401(mode, kind):
    token = {"missing": None, "garbage": "not.a.jwt"}.get(kind)
    if kind in ("wrong_scope", "wrong_client", "user"):
        token = mode[kind]()
    resp = _post(mode, "/ocr", token)
    # A machine path: no login redirect, just 401, and nothing proxied.
    assert resp.status_code == 401, kind
    assert "Location" not in resp.headers


def test_a_user_token_still_works_on_the_gliner_paths(mode):
    """The M2M-only rule is scoped to /ocr; the browser path is unchanged elsewhere."""
    assert _post(mode, "/detect", mode["user"]()).status_code == 200


@pytest.mark.parametrize("path", ["/detect/../ocr", "/x/%2e%2e/ocr", "/ocr/..",
                                  "/x//ocr", "/ocr%2fx", "/a\\b"])
def test_dressed_up_paths_are_refused_before_auth(mode, path):
    # http.client sends the path verbatim (requests would normalise the dot segments).
    import http.client
    from urllib.parse import urlparse

    target = urlparse(mode["url"])
    conn = http.client.HTTPConnection(target.hostname, target.port, timeout=10)
    try:
        conn.request("POST", path, body=b"x",
                     headers={"Authorization": f"Bearer {mode['user']()}"})
        assert conn.getresponse().status == 400
    finally:
        conn.close()


def test_a_sub_path_of_ocr_is_also_m2m_only(mode):
    assert _post(mode, "/ocr/extra", mode["user"]()).status_code == 401


@pytest.mark.parametrize("routes", [
    "/ocr=http://10.0.0.5:8002",          # not loopback
    "/ocr=https://127.0.0.1:8002",        # not plain http
    "/ocr=http://127.0.0.1",              # no port
    "ocr=http://127.0.0.1:8002",          # not a path
    "/o/../cr=http://127.0.0.1:8002",
])
def test_unsafe_routes_are_configuration_errors(monkeypatch, routes):
    monkeypatch.setenv("UPSTREAM_ROUTES", routes)
    assert mw.Config().config_errors


def test_routes_and_m2m_paths_parse(monkeypatch):
    monkeypatch.setenv("UPSTREAM_ROUTES", "/ocr=http://127.0.0.1:8002")
    monkeypatch.setenv("M2M_ONLY_PATHS", "/ocr")
    monkeypatch.setenv("BACKEND_URL", "http://127.0.0.1:8001")
    cfg = mw.Config()
    assert not cfg.config_errors
    assert cfg.upstream_for("/ocr") == "http://127.0.0.1:8002"
    assert cfg.upstream_for("/ocrx") == "http://127.0.0.1:8001"
    assert cfg.requires_m2m("/ocr") and not cfg.requires_m2m("/detect")
