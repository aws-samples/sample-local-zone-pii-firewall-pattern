# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Gemma 4's image budget is a vision server setting, never a request field.

The pinned vLLM 0.32.0 refuses a per-request ``mm_processor_kwargs`` unless the server
runs with ``--trust-request-mm-kwargs``, which this deploy does not set. The budget is
set once at server start (``--mm-processor-kwargs`` from VL_GEMMA_SERVING in
scripts/deploy.py), so no vision request the Backend sends carries the field.
"""
from __future__ import annotations

import io

from deploy_test_support import REPO_ROOT
from orchestrator.litellm_client import LiteLLMClient
from PIL import Image
from throwaway import _throwaway_secret


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 32), "white").save(buf, format="PNG")
    return buf.getvalue()


def _client():
    sent = []

    def transport(payload):
        sent.append(payload)
        return '{"labels": [], "description": "logo"}' if "labels" in str(payload) else "YES"

    client = LiteLLMClient(base_url="http://127.0.0.1:4000/v1", api_key=_throwaway_secret(),
                           verify_model="gemma-4-e2b-it", completion_fn=transport)
    return client, sent


def test_a_picture_request_never_carries_mm_processor_kwargs():
    client, sent = _client()
    png = _png()
    client.classify_picture(png)
    client.classify_picture(png)
    assert len(sent) == 2
    assert all("mm_processor_kwargs" not in p for p in sent)
    assert "mm_processor_kwargs" not in client._picture_payload(png, "image/png")
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_no_vision_request_carries_mm_processor_kwargs():
    client, sent = _client()
    client.check_redacted_page(_png())
    client.verify_region_pii(_png(), "NAME", "Ada")
    assert sent and all("mm_processor_kwargs" not in p for p in sent)


def test_the_vl_smoke_check_builds_the_same_picture_request():
    client, sent = _client()
    png = _png()
    client.classify_picture(png)
    assert client._picture_payload(png, "image/png") == sent[0]
    smoke = REPO_ROOT / "scripts" / "backend-checks" / "vl_smoke_check.py"
    assert "client._picture_payload(" in smoke.read_text(encoding="utf-8")
