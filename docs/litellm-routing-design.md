# LiteLLM and the model hops — PII Firewall design

> Istanbul Bridge Pattern · Layer 1 orchestration · how the orchestrator reaches each model

## Summary

1. **The orchestrator is the router.** The API a client uses is the orchestrator's `/chat` and
   `/upload`. Detection, tokenization and generation are ordered stages of one pipeline that the
   orchestrator runs end to end; no gateway can host the tokenization step between detection and
   generation.
2. **Detection hosts are called directly**, each behind `backend/auth_middleware.py`: GLiNER
   (`/detect`), the OCR service (`/ocr`) and vLLM on the VL host (OpenAI-compatible
   `/v1/chat/completions` and `/v1/embeddings`). Their outputs (character offsets, word boxes, picture labels) drive
   tokenization and redaction, so the orchestrator needs them exactly as returned.
3. **Chat generation calls Amazon Bedrock directly** (boto3 Converse over the Bedrock interface
   endpoint) with the Layer 2 guardrail and the Layer 3 system prompt attached.
4. **LiteLLM is optional.** `backend/litellm_config.yaml` describes a co-located LiteLLM proxy on
   `127.0.0.1:4000` with aliases for the same models. `scripts/deploy.py` does not start it.

---

## 1. The pipeline

```
/chat   :  GLiNER /detect ──► HMAC tokenize (Vault token map) ──► Bedrock Converse ──► detokenize ──► reply
              (spans)              (in orchestrator)               (Layer 2 + 3)        (in orchestrator)

/upload :  rasterize ──► text: text layer or PaddleOCR /ocr ──► GLiNER /detect ──► box words
                     └─► pictures: find without a model ──► one vision call per picture ──► redact whole picture
           ──► store the redacted rendition; tokenize the extracted text
```

The text and picture paths of `/upload` run concurrently on each page that may hold pictures
(no text layer, an image upload, or an embedded image).

| Plane | What it is | Who owns it |
|-------|------------|-------------|
| **North–south** (client-facing) | `POST /chat`, `POST /upload`, the admin API | **Orchestrator** (FastAPI), authenticated at the ALB and in the app (Cognito or Keycloak) |
| **East–west** (egress) | Calls the orchestrator makes to models | GLiNER, OCR and vLLM (direct, M2M token), Bedrock (direct, instance role) |

---

## 2. The hops

### 2.1 GLiNER (PII-Detection host, `127.0.0.1:8001` behind `:8000`)

```
POST /detect     { "text": "...", "labels?": [...], "threshold?": 0.5 }
              ->  { "entities": [ {type, text, start, end, score}, ... ] }
GET  /health
```

A token-classification contract: `start` / `end` are exact character offsets, which tokenization
and the word-box redaction rely on (`backend/orchestrator/gliner_detector.py`).

### 2.2 OCR (PII-Detection host, `127.0.0.1:8002` behind `:8000/ocr`)

PaddleOCR (`backend/ocr_service.py`) returns words with boxes and confidences
(`backend/redactor/remote_ocr.py`, `backend/redactor/ocr_wire.py`). A page whose OCR call fails
is not published.

### 2.3 vLLM on the VL host (`127.0.0.1:8001` and `:8003` behind `:8000`)

Two vLLM servers (CPU backend), each in its own Docker container started by its own systemd
unit. Their weights are downloaded at pinned Hugging Face revisions; neither model is gated, so
no token is needed:

| Server | Model (served name) | Env var | Used for |
|---|---|---|---|
| `vl-gemma`, `127.0.0.1:8001` | `google/gemma-4-E2B-it` in BF16 (`gemma-4-e2b-it`) | `LITELLM_VISION_MODEL` | One classification per candidate picture (`PICTURE_PROMPT`: FACE, SIGNATURE, STAMP, PHI, plus a short description); the optional safety check on a redacted page |
| (same) | (same) | `LITELLM_VISION_MODEL` | The /chat second opinion (`verify_pii`, text only) for types with "Verify with Gemma" on |
| (same) | (same) | `LITELLM_VERIFY_MODEL` (= `gemma-4-e2b-it`) | The yes/no check on a low-confidence text span (page crop, `verify_region_pii`) |
| `vl-embed`, `127.0.0.1:8003` | `nomic-ai/nomic-embed-text-v1.5` (`nomic-embed-text-v1.5`) | `SEMANTIC_EMBED_MODEL` | 768-dim embeddings of the semantic rules (`backend/orchestrator/semantic_rules.py`, `POST /v1/embeddings`) |

The span check goes to the same base URL as the other Gemma 4 E2B calls. An empty
`LITELLM_VERIFY_MODEL` on the Backend turns the check off, and then every low-confidence span
stays redacted. A span with a checksum-valid value, a span from a deterministic detector and a
span whose type defaults to Block are never sent to a model
(`backend/orchestrator/span_guard.py`).

`backend/orchestrator/litellm_client.py` calls the OpenAI-compatible chat route, image first,
temperature 0, with `chat_template_kwargs: {"enable_thinking": false}`: Gemma 4 is a thinking
model and returns an empty answer otherwise, and `enable_thinking` is the variable its chat
template reads. The auth middleware sends `/v1/embeddings` to `:8003` and every other path to
`:8001` (`UPSTREAM_ROUTES`), with the same token check on both.

Pictures are found without a model (`backend/redactor/picture_candidates.py`): embedded-image
placements on a PDF page with a text layer, classical image processing on a raster page. A
picture with any label is redacted whole (`backend/redactor/visual_pii.py`). Measured on a
synthetic test set with Gemma 4 E2B in BF16 on vLLM (image budget 140): 100% of faces, 98% of
signatures and 100% of stamps covered.

### 2.4 Inference-tier auth (`backend/auth_middleware.py`)

A small reverse proxy deployed identically on each detection host. It listens on the
SG-exposed `:8000` and proxies to the model on `127.0.0.1` only if the request carries an RS256
token it can verify against the IdP's JWKS: either a user token for the browser client, or a
machine-to-machine access token whose client id is the Backend's M2M client and whose scope
contains `pii-firewall/inference`. Otherwise it answers `302` to the IdP login (or `401`). The
model has no unauthenticated network path because it binds to localhost.

The Backend gets the M2M token through `backend/orchestrator/cognito_m2m.py`, which caches it
per scope until two minutes before expiry. The token is the only credential on these hops.

### 2.5 Chat generation (Bedrock, direct)

`backend/orchestrator/bedrock_client.py` calls Bedrock Converse with boto3 over the PrivateLink
interface endpoint. It sends the Layer 3 system prompt and attaches the Layer 2 guardrail
(`guardrailConfig`); a guardrail intervention becomes `GuardrailInterventionError` (fail closed:
`was_blocked=True`, review items, admin alert).

---

## 3. The optional LiteLLM proxy

`backend/litellm_config.yaml` defines three aliases for a proxy co-located on the Backend and
bound to `127.0.0.1:4000`:

| Alias | Upstream |
|---|---|
| `chat-default` | `bedrock/eu.anthropic.claude-opus-4-8` (instance role) |
| `pii-detect-vision` | `hosted_vllm/gemma-4-e2b-it` on the VL host's auth middleware (`VL_OPENAI_API_BASE`, with `/v1`) |
| `pii-verify` | `hosted_vllm/gemma-4-e2b-it` on the same middleware (`VL_OPENAI_API_BASE`): the low-confidence span check |

To route the orchestrator's vision calls through it, set `LITELLM_BASE_URL` to the proxy,
`LITELLM_MASTER_KEY` to its key, `LITELLM_VISION_MODEL=pii-detect-vision`,
and `LITELLM_VERIFY_MODEL=pii-verify`. The proxy authenticates the orchestrator with its master key
on loopback, and the pre-call hook `backend/litellm_m2m_hook.py` sets a fresh
`Authorization: Bearer <M2M token>` on each upstream call (a header resolved from the
environment once at proxy start would stop working when the token expires).

If LiteLLM ran on its own host behind `auth_middleware.py`, the `Authorization` header could
carry only the M2M token, so LiteLLM's own key would move to `x-litellm-api-key`, which LiteLLM
also accepts.

### Preserving Layers 2 and 3

Routing chat through LiteLLM must keep both defense layers:

- **Layer 3:** the orchestrator sends the system prompt as the `system` message on every call.
- **Layer 2:** attach the guardrail in LiteLLM's configuration, and map a guardrail block back to
  `GuardrailInterventionError` so `/chat` still fails closed. A blocked response must never look
  like a normal completion.

---

## 4. References

- vLLM OpenAI-compatible server (`chat_template_kwargs`): https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html
- vLLM CPU installation and Docker image: https://docs.vllm.ai/en/latest/getting_started/installation/cpu.html
- Gemma prompt structure (image before text): https://ai.google.dev/gemma/docs/core/prompt-structure
- LiteLLM proxy configuration: https://docs.litellm.ai/docs/proxy/configs
- Amazon Bedrock Converse API: https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html
