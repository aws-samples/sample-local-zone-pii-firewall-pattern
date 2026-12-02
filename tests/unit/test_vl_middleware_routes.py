# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The auth middleware's two upstreams on the VL host.

UPSTREAM_ROUTES (scripts/deploy.py VL_UPSTREAM_ROUTES) sends ``/v1/embeddings`` to the
embedding server; every other path goes to BACKEND_URL, the Gemma 4 E2B server (which
also answers the span check). Both take the same token check and scopes. Tested over
localhost with real RS256 tokens: what goes where, that the embedding server is
reached by no other path (including dressed-up paths), and that the token rules are
the same on both upstreams.
"""
from __future__ import annotations

import json
import threading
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
from deploy_test_support import load_deploy

INFERENCE = "pii-firewall/inference"


class _Tagged(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    tag = "?"
    seen: list = []

    def log_message(self, *_a):
        pass

    def _respond(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length:
            self.rfile.read(length)
        type(self).seen.append(self.path)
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
def vl(monkeypatch):
    gemma = type("Gemma", (_Tagged,), {"tag": "gemma", "seen": []})
    embed = type("Embed", (_Tagged,), {"tag": "embed", "seen": []})
    servers = [_serve(ThreadingHTTPServer(("127.0.0.1", 0), h)) for h in (gemma, embed)]
    gemma_url, embed_url = (f"http://127.0.0.1:{s.server_address[1]}" for s in servers)
    for name in ("OIDC_ISSUER", "OIDC_JWKS_URL", "OIDC_CLIENT_ID", "OIDC_M2M_CLIENT_ID",
                 "PUBLIC_PATHS", "M2M_ONLY_PATHS", "COGNITO_REDIRECT_URI"):
        monkeypatch.delenv(name, raising=False)
    env = {"COGNITO_REGION": REGION, "COGNITO_USER_POOL_ID": USER_POOL_ID,
           "COGNITO_CLIENT_ID": USER_CLIENT_ID, "COGNITO_M2M_CLIENT_ID": M2M_CLIENT_ID,
           "COGNITO_DOMAIN": "pool.auth.eu-central-1.amazoncognito.com",
           "BACKEND_URL": gemma_url, "LISTEN_HOST": "127.0.0.1", "LISTEN_PORT": "0",
           "UPSTREAM_ROUTES": f"/v1/embeddings={embed_url}"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    httpd = mw.build_server()
    mw.AuthProxyHandler.validator._jwks = FakeJwksClient()
    _serve(httpd)
    yield {"url": f"http://127.0.0.1:{httpd.server_address[1]}", "gemma": gemma,
           "embed": embed}
    for server in (httpd, *servers):
        server.shutdown()
        server.server_close()


def _post(vl, path, token=None, raw=False):
    token = token if token is not None else new_m2m_token(INFERENCE)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    if raw:  # send the path exactly as written (no client-side normalisation)
        session = requests.Session()
        req = requests.Request("POST", vl["url"] + "/", headers=headers, json={}).prepare()
        req.url = vl["url"] + path
        return session.send(req, timeout=10, allow_redirects=False)
    return requests.post(vl["url"] + path, json={}, headers=headers, timeout=10,
                         allow_redirects=False)


def test_the_deployed_route_is_the_one_tested():
    deploy = load_deploy("pii_fw_deploy_vl_routes")
    assert deploy.VL_UPSTREAM_ROUTES == f"/v1/embeddings=http://127.0.0.1:{deploy.VL_EMBED_PORT}"
    assert deploy.VL_EMBED_PORT == 8003
    assert deploy.VL_SERVERS["gemma"]["port"] == 8001 == deploy.INFERENCE_BACKEND_PORT
    assert sorted(deploy.VL_SERVERS) == ["embed", "gemma"]


@pytest.mark.parametrize("path, upstream", [
    ("/v1/embeddings", "embed"),
    ("/v1/embeddings?encoding_format=float", "embed"),
    ("/v1/chat/completions", "gemma"),
    ("/v1/models", "gemma"),
    ("/health", "gemma"),
    ("/v1/embeddingsx", "gemma"),
    ("/v1/embedding", "gemma"),
    ("/v2/embeddings", "gemma"),
    ("/embeddings", "gemma"),
])
def test_only_the_embeddings_path_reaches_the_embedding_server(vl, path, upstream):
    resp = _post(vl, path)
    assert resp.status_code == 200, path
    assert resp.json()["upstream"] == upstream, path


def test_a_path_is_forwarded_as_it_came(vl):
    resp = _post(vl, "/v1/chat/completions?x=1")
    assert resp.json() == {"upstream": "gemma", "path": "/v1/chat/completions?x=1"}


@pytest.mark.parametrize("path", [
    "/v1/chat/completions/../../v1/embeddings",
    "/v1/./embeddings",
    "/v1//embeddings",
    "/v1%2fembeddings",
    "/v1/%2e%2e/v1/embeddings",
    "/v1\\embeddings",
])
def test_a_dressed_up_path_reaches_no_upstream(vl, path):
    resp = _post(vl, path, raw=True)
    assert resp.status_code == 400, path
    assert vl["embed"].seen == [] and vl["gemma"].seen == []


@pytest.mark.parametrize("path", ["/v1/embeddings", "/v1/chat/completions"])
def test_every_upstream_takes_the_same_token_check(vl, path):
    assert _post(vl, path).status_code == 200
    assert _post(vl, path, token=sign_token(user_claims(client_id=USER_CLIENT_ID))
                 ).status_code == 200
    for token in ("", new_m2m_token("pii-firewall/vault"),
                  new_m2m_token(INFERENCE, client_id="another-client"), "not-a-token"):
        assert _post(vl, path, token=token).status_code in (302, 401), (path, token[:8])
    assert vl["embed"].seen == (["/v1/embeddings"] * 2 if path == "/v1/embeddings" else [])
    assert vl["gemma"].seen == (["/v1/chat/completions"] * 2
                                if path == "/v1/chat/completions" else [])


def test_leading_slashes_are_collapsed_before_routing_and_forwarding(vl):
    """http.server collapses leading slashes, so the path that is routed is the path
    that is forwarded."""
    resp = _post(vl, "//v1/embeddings", raw=True)
    assert resp.status_code == 200 and resp.json() == {"upstream": "embed",
                                                       "path": "/v1/embeddings"}

