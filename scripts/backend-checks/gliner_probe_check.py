#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Layer 1 GLiNER detection called directly, run ON THE BACKEND by the E2E suite.

scripts/e2e.sh runs this through scripts/host/e2e-check.sh (``gliner``). With the
Backend's own M2M access token (minted here from the client secret the instance role
reads, exactly as the app does) it calls the PII-Detection host's middleware:

* ``GET /health``: the model is loaded, and which serving runtime it uses;
* ``POST /detect`` for each synthetic probe below, reporting the entity TYPES found
  and whether some entity's text covers the probe's value (never the value);
* the best of three ``/detect`` round trips for a short probe, in milliseconds;
* the types the Backend's checksum-validated Turkish patterns find in each probe
  (``orchestrator.turkish_patterns``), the other half of Layer 1.

Output, one line: ``E2E_CHECK name=gliner status=PASS|FAIL runtime=... loaded=0|1
latency_ms=<n> types_<probe>=<t1+t2|-> covered_<probe>=0|1 patterns_<probe>=<t|-> ...``. PASS means every
call answered 200 and the model is loaded; the suite asserts what was detected.
"""
from __future__ import annotations

import os
import re
import sys
import time

import check_common


# Synthetic values only (the same probes the E2E suite has always used).
PROBES = {
    "name": ("Müşterimiz Mehmet Öztürk bugün aradı.", "Mehmet Öztürk"),
    "tckn": ("TC Kimlik No: 12345678950", "12345678950"),
    "phone": ("Call me at +90 532 111 2233 tomorrow.", "+90 532 111 2233"),
    "email": ("Reach out at test@example.com please.", "test@example.com"),
    "address": ("Ofis adresi: İstiklal Cad. No:42 Istanbul", "İstiklal Cad. No:42 Istanbul"),
    "iban": ("Transfer to TR330006100519786457841326", "TR330006100519786457841326"),
    "clean": ("AWS Local Zones are cool", ""),
}
LATENCY_PROBE = "Ahmet Yilmaz lives in Istanbul."
TIMEOUT = 120.0
_TYPE_RE = re.compile(r"[^a-z0-9_]")


def emit(status: str, fields: dict) -> int:
    body = " ".join(f"{k}={v}" for k, v in fields.items())
    print(f"E2E_CHECK name=gliner status={status} {body}".rstrip())
    return 0 if status == "PASS" else 1


def fail(reason: str) -> int:
    return emit("FAIL", {"reason": reason})


def _covered(text: str, value: str, entities: list) -> int:
    if not value:
        return 0
    start = text.find(value)
    end = start + len(value)
    for ent in entities:
        s, e = ent.get("start"), ent.get("end")
        if isinstance(s, int) and isinstance(e, int) and s < end and e > start:
            return 1
        if value.lower() in str(ent.get("text", "")).lower():
            return 1
    return 0


def main() -> int:
    problem = check_common.prepare_backend()
    if problem:
        return emit("FAIL", {"reason": _TYPE_RE.sub("-", problem.lower())[:80]})
    base = (os.environ.get("PII_DETECT_URL") or "").strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        return emit("FAIL", {"reason": "PII_DETECT_URL-not-set"})
    try:
        import requests

        from orchestrator.cognito_m2m import SCOPE_INFERENCE, get_token
        from orchestrator.turkish_patterns import detect as pattern_detect
        bearer = get_token(SCOPE_INFERENCE)
    except (ImportError, RuntimeError) as exc:  # M2MTokenError is a RuntimeError
        return emit("FAIL", {"reason": f"no-m2m-token-{type(exc).__name__}"})
    headers = {"Authorization": "Bearer " + bearer.replace("\r", "").replace("\n", "").strip()}
    fields: dict = {}
    try:
        health = requests.get(f"{base}/health", headers=headers, timeout=60,
                              allow_redirects=False)
        body = health.json() if health.status_code == 200 else {}
        fields["health_http"] = health.status_code
        fields["runtime"] = _TYPE_RE.sub("-", str(body.get("runtime") or "none").lower())
        fields["loaded"] = int(body.get("loaded") is True)
        ok = health.status_code == 200
        for probe, (text, value) in PROBES.items():
            resp = requests.post(f"{base}/detect", json={"text": text}, headers=headers,
                                 timeout=TIMEOUT, allow_redirects=False)
            if resp.status_code != 200:
                fields[f"types_{probe}"] = f"http-{resp.status_code}"
                ok = False
                continue
            entities = resp.json().get("entities") or []
            types = sorted({_TYPE_RE.sub("_", str(e.get("type", "")).lower()) for e in entities})
            fields[f"types_{probe}"] = "+".join(t for t in types if t) or "-"
            fields[f"covered_{probe}"] = _covered(text, value, entities)
            found = sorted({_TYPE_RE.sub("_", str(e.get("type", "")).lower())
                            for e in pattern_detect(text)})
            fields[f"patterns_{probe}"] = "+".join(t for t in found if t) or "-"
        samples = []
        for _ in range(3):
            started = time.perf_counter()
            resp = requests.post(f"{base}/detect", json={"text": LATENCY_PROBE},
                                 headers=headers, timeout=60, allow_redirects=False)
            samples.append((time.perf_counter() - started) * 1000.0)
            ok = ok and resp.status_code == 200
        fields["latency_ms"] = int(min(samples))
    except requests.RequestException as exc:
        fields["reason"] = f"request-{type(exc).__name__}"
        return emit("FAIL", fields)
    except ValueError:
        fields["reason"] = "body-is-not-json"
        return emit("FAIL", fields)
    return emit("PASS" if ok and fields.get("loaded") == 1 else "FAIL", fields)


if __name__ == "__main__":
    sys.exit(check_common.run_check(main, fail))
