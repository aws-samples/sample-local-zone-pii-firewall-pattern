#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Prove an inference host answers through its auth middleware, run ON THE BACKEND.

Usage: inference_health_check.py <base-url> <path>
       e.g. inference_health_check.py http://10.0.2.17:8000 /health

No token travels through SSM: this check runs on the Backend, which is also the real
caller: it fetches the M2M client secret with the Backend's instance role, mints its
own token, and calls ``GET <base-url><path>`` across the security group exactly the
way the app does. The SSM command carries only the URL and the path.

Output: one line, ``INFERENCE_HEALTH=PASS http=200`` or
``INFERENCE_HEALTH=FAIL reason=...``. Exit status 0 only on PASS.
"""
from __future__ import annotations

import re
import sys

from check_common import prepare_backend, run_check


_PATH_RE = re.compile(r"^/[A-Za-z0-9/_.-]*$")
TIMEOUT = 15.0


def fail(reason: str) -> int:
    print(f"INFERENCE_HEALTH=FAIL reason={reason}")
    return 1


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        return fail("usage: inference_health_check.py <base-url> <path>")
    base, path = args[0].strip().rstrip("/"), args[1].strip()
    if not _PATH_RE.match(path):
        return fail("path must be a plain absolute path")
    problem = prepare_backend()
    if problem:
        return fail(problem)
    try:
        import requests

        from orchestrator.cognito_m2m import SCOPE_INFERENCE, M2MTokenError, get_token
    except ImportError as exc:
        return fail(f"cannot import the Backend app modules ({type(exc).__name__})")
    try:
        bearer = get_token(SCOPE_INFERENCE)
    except M2MTokenError as exc:
        return fail(f"no Cognito M2M access token for the inference scope ({type(exc).__name__})")
    header_value = bearer.replace("\r", "").replace("\n", "").replace("\x00", "").strip()
    url = f"{base}{path}"
    if not url.startswith(("http://", "https://")):
        return fail("base URL must be http(s)")
    try:
        resp = requests.get(
            url,
            headers={"Authorization": f"Bearer {header_value}"},
            timeout=TIMEOUT,
            allow_redirects=False,
        )
    except requests.RequestException as exc:
        return fail(f"GET {path} failed ({type(exc).__name__})")
    if resp.status_code != 200:
        return fail(f"GET {path} returned HTTP {resp.status_code}")
    print("INFERENCE_HEALTH=PASS http=200")
    return 0


if __name__ == "__main__":
    sys.exit(run_check(main, fail))
