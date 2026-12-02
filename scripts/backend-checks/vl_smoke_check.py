#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Smoke check of the VL host's two vLLM servers through its auth middleware, run ON
THE BACKEND by scripts/deploy.py (step 12).

Usage: vl_smoke_check.py <base-url> <vision model> <embedding model>
       e.g. vl_smoke_check.py http://10.0.2.30:8000 gemma-4-e2b-it nomic-embed-text-v1.5

With the Backend's own M2M access token (no token travels through SSM):

* ONE picture classification with the app's own client and prompt
  (``LiteLLMClient``, ``<base-url>/v1/chat/completions``, thinking off) on a
  generated picture of shapes: the answer must be a JSON object with a ``labels``
  list, and the app's parser must read it;
* ONE embedding with the app's own semantic rules client
  (``SemanticRuleEngine.embed``, ``<base-url>/v1/embeddings``): 768 floats.

Output: one line, ``VL_SMOKE=PASS picture_labels=<n> embedding_dim=768`` or
``VL_SMOKE=FAIL reason=...``. Exit status 0 only on PASS. Reasons name what failed
and an exception TYPE, never a value.
"""
from __future__ import annotations

import io
import json
import re
import sys

from check_common import prepare_backend, run_check

EMBEDDING_DIM = 768
TIMEOUT = 300.0
_MODEL_RE = re.compile(r"\A[A-Za-z0-9._-]+\Z")
_FENCE = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\Z", re.IGNORECASE | re.DOTALL)
# What building a client, drawing the picture and reading an answer can raise: the
# clients' own errors (RuntimeError), the network and the image library (OSError), bad
# values or settings (ValueError, TypeError) and a reply of the wrong shape (KeyError,
# IndexError). Any other type stops the check as a FAIL (check_common.run_check).
_CALL_ERRORS = (RuntimeError, OSError, ValueError, TypeError, KeyError, IndexError)


class _RulesWidth:
    """Stands in for the Vector DB: the semantic engine reads only ``rules_dim``."""

    rules_dim = EMBEDDING_DIM


def fail(reason: str) -> int:
    print(f"VL_SMOKE=FAIL reason={reason}")
    return 1


def _picture() -> bytes:
    """A 448x448 picture of two coloured shapes: no person, no text."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (448, 448), (240, 240, 236))
    draw = ImageDraw.Draw(image)
    draw.rectangle([40, 60, 260, 300], fill=(70, 90, 140))
    draw.ellipse([220, 200, 420, 400], fill=(180, 120, 60))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 3:
        return fail("usage")
    base, vision_model, embed_model = args[0].strip().rstrip("/"), args[1], args[2]
    if not base.startswith(("http://", "https://")):
        return fail("base-url-not-http")
    if not (_MODEL_RE.match(vision_model) and _MODEL_RE.match(embed_model)):
        return fail("model-name")
    problem = prepare_backend()
    if problem:
        return fail("backend-setup")
    try:
        from orchestrator.litellm_client import LiteLLMClient
        from orchestrator.semantic_rules import SemanticRuleEngine, SemanticRuleError
        from redactor.visual_pii import (STATUS_UNREADABLE, VisionUnavailable,
                                         parse_picture_answer)
    except ImportError as exc:  # reported as a type, never a value
        return fail(f"import-{type(exc).__name__}")

    client = LiteLLMClient(base_url=f"{base}/v1", vision_model=vision_model,
                           timeout=TIMEOUT)
    if not client.enabled:
        return fail("no-m2m-client")
    # The same request classify_picture() sends, with the raw answer kept so the
    # check can require JSON rather than the parser's lenient forms.
    try:
        payload = client._picture_payload(_picture(), "image/png")
        raw = client._vision_answer(payload, "picture classification")
    except VisionUnavailable:
        return fail("picture-call-failed")
    except _CALL_ERRORS as exc:  # reported as a type, never a value
        return fail(f"picture-{type(exc).__name__}")
    text = raw.strip()
    fenced = _FENCE.match(text)
    try:
        data = json.loads(fenced.group(1) if fenced else text)
    except ValueError:
        return fail("picture-answer-not-json")
    if not isinstance(data, dict) or not isinstance(data.get("labels"), list):
        return fail("picture-answer-without-labels")
    answer = parse_picture_answer(raw)
    if answer.status == STATUS_UNREADABLE:
        return fail("picture-answer-unreadable")

    engine = SemanticRuleEngine(_RulesWidth(), embed_url=base, model=embed_model,
                                timeout=TIMEOUT)
    try:
        vector = engine.embed("ping")
    except SemanticRuleError:
        return fail("embedding-call-failed")
    except _CALL_ERRORS as exc:  # reported as a type, never a value
        return fail(f"embedding-{type(exc).__name__}")
    if len(vector) != EMBEDDING_DIM:
        return fail(f"embedding-dim-{len(vector)}")
    print(f"VL_SMOKE=PASS picture_labels={len(answer.labels)} embedding_dim={len(vector)}")
    return 0


if __name__ == "__main__":
    sys.exit(run_check(main, fail))
