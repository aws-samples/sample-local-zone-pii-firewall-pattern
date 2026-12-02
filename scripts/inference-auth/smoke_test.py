#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Offline smoke test for ../../backend/auth_middleware.py (no AWS, no Cognito).

Starts a fake upstream + the middleware and asserts the auth/proxy behaviour:
deny without auth, deny with an unverifiable Bearer token, deny when the accepted
value arrives in any header other than Authorization, allow with a verified token,
and multipart Content-Type passthrough.

Signature verification is the one thing that cannot run offline - it needs a real
pool JWKS - so the validator is replaced with a stub that accepts exactly one
token value generated for this run. Everything else is the real middleware,
wired by the real build_server(). The claim checks that stub stands in for
(token_use, client_id, scope) are covered in tests/unit/test_auth_middleware_proxy.py.

Run:  python3 scripts/inference-auth/smoke_test.py
"""
import http.client
import importlib.util
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
MW_PATH = os.path.normpath(os.path.join(HERE, "..", "..", "backend", "auth_middleware.py"))

BACKEND_PORT = 8971
FRONT_PORT = 8970

# Generated per run, never a literal: this stands in for a Cognito access token
# that the stub validator below will accept.
ACCEPTED_TOKEN = secrets.token_urlsafe(24)


class Upstream(BaseHTTPRequestHandler):
    def _reply(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        body = self.rfile.read(length) if length else b""
        payload = b'{"ok":true,"path":"%s","ct":"%s","len":%d}' % (
            self.path.encode(), self.headers.get("Content-Type", "").encode(), len(body),
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)
    do_GET = _reply
    do_POST = _reply

    def log_message(self, *a):  # silence
        pass


def load_middleware():
    spec = importlib.util.spec_from_file_location("auth_middleware", MW_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def req(method, path, headers=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", FRONT_PORT, timeout=5)
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, dict(resp.getheaders()), data


def main():
    os.environ.update({
        "LISTEN_HOST": "127.0.0.1",
        "LISTEN_PORT": str(FRONT_PORT),
        "BACKEND_URL": f"http://127.0.0.1:{BACKEND_PORT}",
        "COGNITO_REGION": "eu-central-1",
        "COGNITO_USER_POOL_ID": "eu-central-1_TESTPOOL",
        "COGNITO_CLIENT_ID": "testclient",
        "COGNITO_M2M_CLIENT_ID": "testm2mclient",
        "COGNITO_DOMAIN": "pii-firewall-test.auth.eu-central-1.amazoncognito.com",
        "COGNITO_REDIRECT_URI": "https://example/callback",
        "LOG_LEVEL": "WARNING",
    })

    up = ThreadingHTTPServer(("127.0.0.1", BACKEND_PORT), Upstream)
    up.daemon_threads = True
    threading.Thread(target=up.serve_forever, daemon=True).start()

    mw = load_middleware()

    class _StubValidator:
        """Stands in for JWKS verification; accepts one token value."""

        def __init__(self, cfg):
            self.cfg = cfg

        def is_valid(self, token):
            return token == ACCEPTED_TOKEN

    mw.CognitoValidator = _StubValidator

    cfg = mw.Config()
    httpd = mw.build_server(cfg)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    time.sleep(0.4)

    failures = []

    def check(name, cond, detail=""):
        print(("PASS" if cond else "FAIL"), "-", name, detail)
        if not cond:
            failures.append(name)

    lu = cfg.login_url()
    check("login_url is hosted-UI /login with client_id",
          "/login?" in lu and "client_id=testclient" in lu and lu.startswith("https://"), lu)
    check("the M2M path is enabled from COGNITO_M2M_CLIENT_ID",
          cfg.m2m_enabled is True and cfg.m2m_scope == "pii-firewall/inference",
          f"{cfg.m2m_client_id} {cfg.m2m_scope}")

    s, h, _ = req("GET", "/health")
    check("no-auth GET -> 302", s == 302, f"status={s}")
    check("302 Location -> cognito login", "amazoncognito.com/login" in h.get("Location", ""),
          h.get("Location", ""))

    s, _, _ = req("GET", "/x", {"Authorization": "Bearer not.a.real.jwt"})
    check("unverifiable Bearer -> 302", s == 302, f"status={s}")

    # The accepted value in another header must NOT work: Authorization is the only
    # credential.
    s, _, _ = req("POST", "/detect", {"X-Api-Key": ACCEPTED_TOKEN})
    check("a token in another header -> 302", s == 302, f"status={s}")

    s, _, body = req("POST", "/detect",
                     {"Authorization": f"Bearer {ACCEPTED_TOKEN}",
                      "Content-Type": "application/json"}, b'{"text":"hi"}')
    check("verified Bearer token -> 200 proxied", s == 200, f"status={s}")
    check("proxied to upstream path", b'"path":"/detect"' in body, body.decode(errors="replace"))

    mp = "multipart/form-data; boundary=XYZ"
    s, _, body = req("POST", "/detect-image",
                     {"Authorization": f"Bearer {ACCEPTED_TOKEN}",
                      "Content-Type": mp}, b"--XYZ--\r\n")
    check("multipart Content-Type preserved to upstream",
          s == 200 and b'"ct":"multipart/form-data; boundary=XYZ"' in body,
          body.decode(errors="replace"))

    s, _, _ = req("GET", "/x", {"X-Wrong-Header": ACCEPTED_TOKEN})
    check("token under a non-Authorization header -> 302", s == 302, f"status={s}")

    httpd.shutdown()
    up.shutdown()
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        raise SystemExit(1)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
