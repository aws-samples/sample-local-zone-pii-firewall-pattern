#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""End-to-end check of the Layer 1 detection hop, run ON THE BACKEND.

scripts/deploy.py ships this file (and check_common.py next to it) to the Backend over
SSM and runs it. The script loads the Backend's environment from ``$PII_FW_ENV_FILE``
(/etc/pii-firewall.env) with the same rules systemd's EnvironmentFile= applies for
pii-firewall.service, so it sees exactly what the service sees. (Sourcing the file in
bash would not: the DB URLs contain "&".) It then fetches the Cognito client secrets
the way the app does at startup, with DescribeUserPoolClient under the Backend's
instance role, into memory. The M2M access token is minted here from that secret, and
nothing secret travels in the SSM command or sits in the env file.

Two checks, both required:

1. A raw ``POST $PII_DETECT_URL/detect`` of a synthetic sentence with a fresh M2M
   token must return 200 and contain a person entity and a phone entity.
2. The app's own client, ``orchestrator.gliner_detector.GlinerDetector``, must find
   the same two types in the same sentence (windowing, offset checks and type
   normalisation included).

Output is one line, ``GLINER_E2E=PASS ...`` or ``GLINER_E2E=FAIL reason=...``. It
lists entity TYPES only. Exit status is 0 only on PASS.
"""
from __future__ import annotations

import os
import sys

from check_common import load_env_file, prepare_backend, run_check


# Synthetic: no real person or number.
SENTENCE = "Martha Rivera called from +90 555 012 3456."
REQUIRED = ("NAME", "PHONE")
# What reading a /detect body can raise: not JSON (ValueError), not an object or a
# list of objects (TypeError), no "entities" or "type" key (KeyError).
_BODY_ERRORS = (ValueError, TypeError, KeyError)
# The first /detect after a model restart may load the weights.
RAW_TIMEOUT = 120.0

__all__ = ["load_env_file", "main"]


def fail(reason: str) -> int:
    print(f"GLINER_E2E=FAIL reason={reason}")
    return 1


def main() -> int:
    problem = prepare_backend()
    if problem:
        return fail(problem)
    base = (os.environ.get("PII_DETECT_URL") or "").strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        return fail("PII_DETECT_URL is unset or not http(s) in /etc/pii-firewall.env")
    try:
        import requests

        from orchestrator.cognito_m2m import SCOPE_INFERENCE, M2MTokenError, get_token
        from orchestrator.entity_policy import normalize_type
        from orchestrator.gliner_detector import DetectionUnavailable, GlinerDetector
    except ImportError as exc:
        return fail(f"cannot import the Backend app modules ({type(exc).__name__})")

    try:
        bearer = get_token(SCOPE_INFERENCE)
    except M2MTokenError as exc:
        return fail(f"no Cognito M2M access token for the inference scope ({type(exc).__name__})")
    header_value = bearer.replace("\r", "").replace("\n", "").replace("\x00", "").strip()

    url = f"{base}/detect"
    if not url.startswith(("http://", "https://")):
        return fail("detect URL has an unsupported scheme")
    try:
        resp = requests.post(
            url,
            json={"text": SENTENCE, "labels": None, "threshold": None},
            headers={"Authorization": f"Bearer {header_value}"},
            timeout=RAW_TIMEOUT,
            allow_redirects=False,
        )
    except requests.RequestException as exc:
        return fail(f"POST /detect failed ({type(exc).__name__})")
    if resp.status_code != 200:
        return fail(f"POST /detect returned HTTP {resp.status_code}")
    try:
        entities = resp.json()["entities"]
        raw_types = sorted({str(e["type"]) for e in entities})
    except _BODY_ERRORS:
        return fail("POST /detect body is not {entities: [...]}")
    raw_canonical = {normalize_type(t) for t in raw_types}
    missing = [t for t in REQUIRED if t not in raw_canonical]
    if missing:
        return fail(f"raw /detect found {raw_types}, missing {missing}")

    try:
        found = GlinerDetector(timeout=RAW_TIMEOUT).detect(SENTENCE)
    except (DetectionUnavailable, ValueError) as exc:
        return fail(f"GlinerDetector failed ({type(exc).__name__})")
    client_types = sorted({str(e["type"]) for e in found})
    missing = [t for t in REQUIRED if t not in client_types]
    if missing:
        return fail(f"GlinerDetector found {client_types}, missing {missing}")

    print(f"GLINER_E2E=PASS raw_types={','.join(raw_types)} "
          f"detector_types={','.join(client_types)}")
    return 0


if __name__ == "__main__":
    sys.exit(run_check(main, fail))
