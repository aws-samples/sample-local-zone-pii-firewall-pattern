#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The VL host's models called directly, run ON THE BACKEND by the E2E suite.

Usage: vision_probe_check.py <vision_enabled 0|1>

scripts/host/e2e-check.sh (``vision``) reads from the Backend's journal whether the
service started with image/document detection enabled and passes that in. With the
Backend's own M2M access token this script then calls each vLLM server on the VL host
through its middleware. Each server serves one model:

* vision server: ``GET $LITELLM_BASE_URL/models`` must list exactly
  ``$LITELLM_VISION_MODEL`` (gemma-4-e2b-it);
* embedding server: the middleware routes only ``/v1/embeddings`` there, so one
  ``POST $GEMMA_API_BASE/v1/embeddings`` must answer with ``model`` equal to
  ``$SEMANTIC_EMBED_MODEL`` (nomic-embed-text-v1.5) and one vector;
* span checker (required): ``$LITELLM_VERIFY_MODEL`` must equal the vision model
  (the vision server does the low-confidence span check), and ONE span check with the
  app's own client (``LiteLLMClient.verify_region_pii``: the span-check prompt on a
  small generated crop with a synthetic name, thinking off) must come back as a
  readable YES or NO. An empty ``$LITELLM_VERIFY_MODEL`` reports ``checker=off`` and
  the check FAILS;
* ``POST /chat/completions`` with a one-word prompt to the vision model, thinking off:
  a well-formed OpenAI reply;
* ONE picture classification with the app's own client
  (``LiteLLMClient.classify_picture``) on a generated page with shapes only, no person
  and no text: the answer must be readable and carry no label.

Output, one line: ``E2E_CHECK name=vision status=PASS|FAIL vision_enabled=0|1
vision_models=<n> vision_served=0|1 embed_served=0|1 checker=on|off
checker_model=vision|other|none checker_answer=yes|no|<reason> pong=0|1
picture_answer=ok|<reason> picture_labels=<n>``. PASS needs vision enabled, each
server serving its model, the span checker on the vision model with a readable
answer, the reply, a readable picture answer and no label.
"""
from __future__ import annotations

import io
import os
import sys

import check_common


WIDTH, HEIGHT = 1240, 1754
# The span-check crop: a synthetic name on a plain background, about the size of the
# crop the redactor sends for one span.
CROP_WIDTH, CROP_HEIGHT = 480, 96
CROP_TEXT = "Ayse Yilmaz"
CROP_TYPE = "PERSON"
TIMEOUT = float(os.environ.get("E2E_GEMMA_TIMEOUT", "300"))
# What building the client, drawing the page and reading its answer can raise: the
# client's and the vision path's own errors (RuntimeError), the image library and the
# network (OSError), bad values or settings (ValueError, TypeError) and a reply of
# the wrong shape (KeyError, IndexError). Any other type stops the check as a FAIL
# (check_common.run_check).
_PICTURE_ERRORS = (RuntimeError, OSError, ValueError, TypeError, KeyError, IndexError)


def emit(status: str, fields: dict) -> int:
    body = " ".join(f"{k}={v}" for k, v in fields.items())
    print(f"E2E_CHECK name=vision status={status} {body}".rstrip())
    return 0 if status == "PASS" else 1


def fail(reason: str) -> int:
    return emit("FAIL", {"reason": reason})


def _page_without_visual_pii() -> bytes:
    """A page of grey bands and blue rectangles: no person, no signature, no text."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (WIDTH, HEIGHT), (238, 238, 232))
    draw = ImageDraw.Draw(image)
    for y in range(0, HEIGHT, 40):
        draw.rectangle([0, y, WIDTH, y + 18], fill=(222, 222, 216))
    draw.rectangle([120, 200, 1120, 700], fill=(70, 90, 140))
    draw.rectangle([120, 900, 600, 1500], fill=(110, 130, 170))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _content(body: dict) -> str:
    choices = body.get("choices") or []
    if not choices:
        return ""
    content = (choices[0].get("message") or {}).get("content", "")
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def _listed(requests, url: str, headers: dict) -> tuple:
    """``(HTTP status, served model ids)`` from one vLLM ``GET /models``."""
    listed = requests.get(url, headers=headers, timeout=60, allow_redirects=False)
    served = ([str(m.get("id", "")) for m in listed.json().get("data", [])]
              if listed.status_code == 200 else [])
    return listed.status_code, served


def _embedding_model(requests, base: str, model: str, headers: dict) -> str:
    """The ``model`` the embedding server answers one embedding with ('' on failure)."""
    resp = requests.post(f"{base}/v1/embeddings", headers=headers, timeout=60,
                         allow_redirects=False, json={"model": model, "input": "probe"})
    if resp.status_code != 200:
        return ""
    body = resp.json()
    if len(body.get("data") or []) != 1:
        return ""
    return str(body.get("model", ""))


def _span_crop() -> bytes:
    """A small crop with one synthetic name written on it."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (CROP_WIDTH, CROP_HEIGHT), (250, 250, 250))
    ImageDraw.Draw(image).text((24, 36), CROP_TEXT, fill=(20, 20, 20))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _span_check() -> str:
    """"yes" or "no" from one span check with the app's own client, else a reason.
    The client returns None for a transport failure or an answer that is not one
    clean YES/NO word (it logs only the error type)."""
    try:
        from orchestrator.litellm_client import LiteLLMClient
    except ImportError as exc:  # reported as a type, never a value
        return f"import-{type(exc).__name__}"
    try:
        verdict = LiteLLMClient().verify_region_pii(_span_crop(), CROP_TYPE, CROP_TEXT,
                                                    "image/png")
    except _PICTURE_ERRORS as exc:  # reported as a type, never a value
        return f"error-{type(exc).__name__}"
    if verdict is None:
        return "unreadable"
    return "yes" if verdict else "no"


def _picture_classification():
    """("ok", number of labels) from the app's own client, or (reason, -1)."""
    try:
        from orchestrator.litellm_client import LiteLLMClient
        from redactor.visual_pii import STATUS_UNREADABLE, VisionUnavailable
    except ImportError as exc:  # reported as a type, never a value
        return f"import-{type(exc).__name__}", -1
    try:
        answer = LiteLLMClient().classify_picture(_page_without_visual_pii(), "image/png")
    except VisionUnavailable:
        return "unavailable", -1
    except _PICTURE_ERRORS as exc:  # reported as a type, never a value
        return f"error-{type(exc).__name__}", -1
    if answer.status == STATUS_UNREADABLE:
        return "unreadable", -1
    return "ok", len(answer.labels)


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    fields: dict = {"vision_enabled": 1 if args[:1] == ["1"] else 0}
    problem = check_common.prepare_backend()
    if problem:
        fields["reason"] = "backend-setup"
        return emit("FAIL", fields)
    base = (os.environ.get("LITELLM_BASE_URL") or "").strip().rstrip("/")
    model = (os.environ.get("LITELLM_VISION_MODEL") or "").strip()
    verify_model = (os.environ.get("LITELLM_VERIFY_MODEL") or "").strip()
    embed_base = (os.environ.get("GEMMA_API_BASE") or "").strip().rstrip("/")
    embed_model = (os.environ.get("SEMANTIC_EMBED_MODEL") or "").strip()
    if not base.startswith(("http://", "https://")) or not model:
        fields["reason"] = "vision-not-configured"
        return emit("FAIL", fields)
    if not embed_base.startswith(("http://", "https://")) or not embed_model:
        fields["reason"] = "embeddings-not-configured"
        return emit("FAIL", fields)
    try:
        import requests

        from orchestrator.cognito_m2m import SCOPE_INFERENCE, get_token
        bearer = get_token(SCOPE_INFERENCE)
    except (ImportError, RuntimeError) as exc:  # M2MTokenError is a RuntimeError
        fields["reason"] = f"no-m2m-token-{type(exc).__name__}"
        return emit("FAIL", fields)
    headers = {"Authorization": "Bearer " + bearer.replace("\r", "").replace("\n", "").strip()}
    try:
        fields["models_http"], served = _listed(requests, f"{base}/models", headers)
        fields["vision_models"] = len(served)
        fields["vision_served"] = int(served == [model])
        fields["embed_served"] = int(
            _embedding_model(requests, embed_base, embed_model, headers) == embed_model)
        fields["checker"] = "on" if verify_model else "off"
        fields["checker_model"] = ("none" if not verify_model
                                   else "vision" if verify_model == model else "other")
        fields["checker_answer"] = _span_check() if verify_model else "off"

        pong = requests.post(f"{base}/chat/completions", headers=headers, timeout=TIMEOUT,
                             allow_redirects=False, json={
                                 "model": model, "temperature": 0.0, "max_tokens": 16,
                                 "chat_template_kwargs": {"enable_thinking": False},
                                 "messages": [{"role": "user",
                                               "content": "Reply with exactly one word: pong"}]})
        fields["pong"] = int(pong.status_code == 200 and bool(_content(pong.json()).strip()))

        fields["picture_answer"], fields["picture_labels"] = _picture_classification()
    except requests.RequestException as exc:
        fields["reason"] = f"request-{type(exc).__name__}"
        return emit("FAIL", fields)
    except (ValueError, ImportError) as exc:
        fields["reason"] = f"{type(exc).__name__}"
        return emit("FAIL", fields)
    ok = (fields["vision_enabled"] == 1 and fields["vision_served"] == 1
          and fields["embed_served"] == 1
          and fields["checker"] == "on" and fields["checker_model"] == "vision"
          and fields["checker_answer"] in ("yes", "no")
          and fields["pong"] == 1
          and fields["picture_answer"] == "ok" and fields["picture_labels"] == 0)
    return emit("PASS" if ok else "FAIL", fields)


if __name__ == "__main__":
    sys.exit(check_common.run_check(main, fail))
