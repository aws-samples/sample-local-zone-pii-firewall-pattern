# PII Firewall — Istanbul Bridge Pattern

> Using the AWS Local Zone in Istanbul as a PII firewall for generative AI workloads

A reference architecture that detects, tokenizes, and stores PII inside the Istanbul Local Zone (`eu-central-1-ist-1a`), sending only sanitized payloads to Amazon Bedrock in the Europe (Frankfurt) Region over the AWS private network backbone.

## Quick Start

```bash
# Deploy to the Istanbul Local Zone (creates or updates the stack, launches the
# vision host, installs every host and runs the in-zone checks). The ALB accepts
# HTTPS only from this machine's public IPv4 address; add --allowed-cidr <range>
# to let a wider network in.
python3 scripts/deploy.py --profile yourprofile --region eu-central-1 --stack-name pii-firewall -y

# Run unit tests
python -m pytest tests/unit/ -v

# Run E2E tests against a deployed stack (see below)
TEST_USER_PASSWORD=... ./scripts/e2e.sh pii-firewall --profile yourprofile --region eu-central-1

# Remove everything and check that nothing is left
python3 scripts/undeploy.py --profile yourprofile --region eu-central-1 --stack-name pii-firewall
```

## Architecture

All compute runs in the Istanbul Local Zone. PII is detected and tokenized in-zone before anything leaves it, so PII never leaves Türkiye. Bedrock inference runs in the parent Region on the already-sanitized payload, reached over the AWS private network backbone through a Bedrock interface endpoint (AWS PrivateLink) in a parent-Region subnet.

![PII Firewall Architecture — Istanbul Bridge Pattern](docs/pii-firewall-architecture.png)

The architecture implements a six-stage lifecycle: request, detect, tokenize, infer, re-hydrate, respond. Authenticated requests enter through an ALB in the Istanbul Local Zone public subnet — all client traffic terminates within Türkiye. The backend orchestrator detects and tokenizes PII, stores originals in Amazon S3 One Zone-IA, and sends only sanitized payloads over the AWS network backbone to Amazon Bedrock. Responses return over the AWS network backbone, the orchestrator re-hydrates tokens to real values, and the response is delivered to the client.

### PII Detection Pipeline (Three Tiers)

| Tier | Model | Purpose | Instance | Latency |
|------|-------|---------|----------|---------|
| 1 | GLiNER multi-PII (ONNX, or PyTorch if ONNX differs; decided on the host at deploy) | Real-time text PII detection | C7i.2xlarge | measured at deploy (`GLINER_LATENCY_MS`) |
| 2 | PaddleOCR (service on the PII-Detection host) → GLiNER | Document text extraction + PII detection | C7i.2xlarge | about 3 s per page on the c7i.2xlarge (measured) |
| 3 | Picture finding (OpenCV, no model) → Gemma 4 E2B on vLLM (CPU backend), one question per picture | Visual PII (faces, signatures, stamps, medical images) | M7i.4xlarge | about 6 s per scanned page and 4 s per PDF page for one document; about 95 pictures per minute at full load (measured on the 108-page test set) |

Tiers 2 and 3 run concurrently on each document page that may hold pictures (no text layer, an image upload, or an embedded image). Text PII is boxed word by word from the text layer or OCR. Visual PII is handled per picture:

1. **Find the pictures without a model** (`backend/redactor/picture_candidates.py`): on a PDF page with a text layer, the placement rectangles of its embedded images; on a raster page, classical image processing (ink, colour and tone regions, with rules and text-sized marks removed), plus the whole page when the page is mostly picture.
2. **Classify each picture** with one Gemma 4 E2B call (`backend/orchestrator/litellm_client.py`, `PICTURE_PROMPT`): the crop is sent first, then the question "FACE, SIGNATURE, STAMP or PHI?", with thinking off and temperature 0. The answer is JSON `{"labels": [...], "description": "..."}`; instructions written in the picture are ignored.
3. **Redact the whole picture** when any label is present, with the image action of its type (FACE and SIGNATURE blur by default; STAMP and PHI, which maps to `HEALTH_RECORD`, get a black box). An answer that cannot be read redacts the whole picture with a black box. A failed call or an unreachable vision host fails the page as unverifiable.
4. **Descriptions** are never logged. Each redacted picture becomes a `VISION` review item whose excerpt holds the description with the PII the Layer 1 detector finds masked, so an admin can spot recurring descriptions.

Measured on a synthetic test set with the deployed configuration (Gemma 4 E2B in BF16 on vLLM, image budget 140): 100% of faces, 98% of signatures and 100% of stamps fell inside a picture that was classified and redacted; on PDFs with embedded images, 100% of faces and signatures. The same set showed over-redaction from text blocks labelled SIGNATURE or STAMP. The VL host serves Gemma 4 E2B in BF16 with vLLM (CPU backend); the same model also answers the optional safety check, the /chat second opinion and the low-confidence span check, and a second vLLM server on the host embeds the semantic rules with nomic-embed-text-v1.5. The variations of a semantic rule (Improve on the admin console) are generated by the vision model in the Local Zone, never by Bedrock: only the rule example and intent are sent, after the Layer 1 detector finds no PII in them, and a variation in which it finds PII is dropped. Both models come from Hugging Face at pinned revisions, are not gated and need no access token.

The low-confidence span check asks Gemma 4 E2B one YES/NO question about a page crop around the span. A span whose value passes a checksum (TC Kimlik, TR IBAN, VKN, a Luhn-valid card number), a span from the Turkish patterns or a custom pattern, and a span whose type defaults to Block (national IDs, financial values, credentials, health records) are never sent to a model and always stay redacted (`backend/orchestrator/span_guard.py`).

### Three-Layer Defense

| Layer | Location | Scope | Action on PII |
|-------|----------|-------|---------------|
| 1 | Local Zone | Multimodal (text + images) | Tokenize + redact locally |
| 2 | Bedrock Guardrails | Text only | Block request + notify admin |
| 3 | Model system prompt | Multimodal (best-effort) | Reject + flag + notify admin |

Fail-closed: if any layer detects PII, the request fails, the admin is notified, and the detection pattern feeds back to Layer 1.

Chat messages and uploads go through the same layers, on the same Bedrock path (`bedrock.invoke` with the guardrail and the Layer 3 system prompt):

- **Layer 2 on every model call**: the Backend runs the guardrail with `ApplyGuardrail` on the text sent to the model, before the call (`source=INPUT`), and on the reply, after it (`source=OUTPUT`); the Converse call itself carries no guardrail. A sensitive-information finding whose matched text lies, at every occurrence, entirely inside a token that Layer 1 minted for that request is not treated as personal data, because the token is the de-identified value. A token string the request did not mint does not count. A few narrow cases are treated the same way, because none of them is a value: a match of mask characters only (`*****`, all an irreversible Layer 1 mask leaves), an accreditation or facility number after its label (`CLIA 05D2047316`), an EMAIL finding of the word directly before an e-mail token, and a NAME finding that holds only form label words (`Öğrenci / Student`) or only a title directly beside a person-name token (`Dr.` in `Hekim Dr. <PII:NAME:…>`). Every other finding, a content filter (including PROMPT_ATTACK), a denied topic or a failed `ApplyGuardrail` call blocks. Each model call therefore makes two guardrail calls. Only the counts and types of the findings not counted are logged, never a matched value.
- **Upload text**: Layers 1, 2 and 3. After Layer 1 has redacted and tokenized the document, each page's tokenized text is sent in chunks of up to 10,000 characters (`UPLOAD_CHECK_CHUNK_CHARS`; consecutive chunks overlap by 200 characters) with a fixed check instruction. The input check evaluates the chunk and not the instruction (the guardrail's PROMPT_ATTACK filter rates an instruction about how to answer as a prompt attack); the output check evaluates the reply. Each chunk takes one model call and its two guardrail calls. The model must answer `CLEAN`.
- **Upload page images**: Layers 1 and 3. Each redacted page, the image that will be published and never the original, is sent in one call with a fixed check instruction (a visible face, a signature, a stamp with a name or number, or readable personal data must be refused). The input check evaluates the page image and not the instruction, and the output check the reply; the guardrail's PII filters do not read images. A model that does not accept images fails the page.
- While an upload runs, its status reports a stage (`reading`, `text`, `pictures`, `checks`, `publishing`) and a percentage from 0 to 100 that never goes down; the chat shows both as a progress bar.
- A guardrail intervention, the model's refusal, any answer other than `CLEAN`, a Bedrock error or timeout, or the per-upload deadline (`UPLOAD_CHECK_DEADLINE_S`, default 900 s) fails the job: nothing is stored, linked or written to the vault. A block writes an audit row and a review item (layer `L2` or `L3`, source `UPLOAD` for text or `UPLOAD_IMAGE` for an image, with the upload id and page number in the excerpt; an image item holds entity types only) and then alerts the admin. Approving such an item creates a Layer 1 rule, as for chat items.
- Only post-Layer-1 content reaches the Region: the tokenized text and the redacted page renditions.
- Layer 1 output is shaped so the guardrail does not read it as a value: a masked identifier keeps no digit (`***********` for a TC Kimlik No, `TR** **** ...` for an IBAN, `**** **** **** ****` for a card), and IP and MAC addresses are masked by default (`**:**:**:**:**:**`), because any token after an IP or MAC field label reads as the address. A deterministic pattern finds Turkish street addresses (a street marker such as `Mah.`, `Cad.` or `Sok.` plus a building number), which GLiNER can miss. An ADDRESS span also covers the place part that directly follows it, after a comma, bullet, dash, slash or one line break: a US city, two-letter state code and ZIP code, or a Turkish postcode, district and province (one of the 81 province names). A date after a `Date of Birth`, `DOB` or `Doğum Tarihi` label becomes DATE_OF_BIRTH, and the value after a `Patient ID`, `MRN`, `Medical Record No`, `Case Number`, `Hasta No`, `Protokol No` or `Dosya No` label becomes PATIENT_ID (Pseudonymize by default).
- A Turkish pattern, an administrator rule or a custom pattern wins any overlap with a GLiNER span: the merged span keeps the rule's type and score, so it is never sent to the low-confidence checker. Every span the checker clears becomes an `L1_CHECK` review item (type, GLiNER score, masked excerpt), so an admin can confirm the decision or turn the value into a rule.

The system prompt treats health information in the clear as personal data. A medical document whose text or page image still shows health information next to a readable identifier is refused by Layer 3, by design.

Each layer has its own rules, and the admin console's Entity Policies page sets only Layer 1. The page shows a read-only notice with the same three points:

- **Layer 1** (the Entity Policies page): how each entity type is redacted in the Local Zone before anything leaves it.
- **Layer 2, Amazon Bedrock Guardrails**: the page shows the guardrail id and version the Backend calls Bedrock with (`BEDROCK_GUARDRAIL_ID`, `BEDROCK_GUARDRAIL_VERSION`) and the types it blocks. The guardrail blocks the PII types NAME, ADDRESS, EMAIL, PHONE, USERNAME, PASSWORD, DRIVER_ID, LICENSE_PLATE, VEHICLE_IDENTIFICATION_NUMBER, CREDIT_DEBIT_CARD_NUMBER, CREDIT_DEBIT_CARD_CVV, CREDIT_DEBIT_CARD_EXPIRY, INTERNATIONAL_BANK_ACCOUNT_NUMBER, PIN and SWIFT_CODE, plus the custom patterns `turkish-tc-kimlik`, `turkish-phone`, `mac-address`, `ipv4-address` and `ipv6-address`. IP and MAC addresses are matched by these strict patterns instead of the built-in IP_ADDRESS and MAC_ADDRESS types, which also matched gene variant notation and hex-like lab IDs. These rules are set in the stack template (`infra/pii-firewall-stack.yaml`, the `Guardrail` resource) or in the Amazon Bedrock console. Review them separately from the Layer 1 settings.
- **Layer 3, the model's system prompt**: its own instructions, in `backend/config/system_prompt.txt` on the Backend (editable on the console's System Prompt page). Review them separately from the Layer 1 settings. The prompt carries a table of what each token TYPE means and how to refer to it. The Backend generates the table from the policy list (`TYPE_DESCRIPTIONS` in `backend/orchestrator/entity_policy.py`) and puts it in place of the `{{TOKEN_TYPE_TABLE}}` line, so the prompt and the policy list stay in step; the meaning comes from the type, never from the value. A term an admin defines (a custom pattern or a type alias) carries a description that reaches the prompt only after an admin accepts it. The console prefills a suggestion from Gemma 4 E2B on the vision host in the Local Zone, never from Bedrock; its input is the type name, the admin's label or rule intent and the field label, never the matched value or the example.

The Layer 1 defaults and the guardrail's list follow one mapping (`GUARDRAIL_PII_TO_CANONICAL` in `backend/orchestrator/entity_policy.py`), checked by a unit test against the template: a type the guardrail blocks is never Ignore by default in Layer 1, so Layer 1 redacts it first and the guardrail is a backstop; a type Layer 1 ignores by default (AGE, GENDER, COUNTRY, URL, ORGANIZATION) is not a guardrail type. The guardrail's ADDRESS type also matches a city or state named on its own, so CITY and STATE default to Pseudonymize. AGE is not a guardrail type, because ages and counts such as "12 ay" are too ambiguous to block. A default change applies to every type without a saved policy row, and to rows saved with the default actions; a value an admin chose is never changed.

The console's Word Lists page holds the words Layers 1 and 2 use to tell field labels, roles and headings from names: the name field labels whose value is always redacted as a name (`Name:`, `Patient:`, `Hasta / Patient`), the user name labels whose lowercase values are always redacted as user names (`Current oncall: jrivera mkaya`, `On behalf of jdoe`), role words and titles that are trimmed off a detected name, values after a label that are not names (`Unknown`), heading words, and the form label words and report field words a guardrail NAME finding may consist of without blocking (`Öğrenci / Student`, `Gross Description:`). For the Layer 2 lists, every word of a finding must be on the list; a finding with any other word, a digit or a token still blocks. The default words are part of the code, so every deployment starts with them. An admin can turn a default word off, add a word or reset a list; the change is stored in the rules database (`word_list_entries`) and applies from the next request. A word added to a Layer 2 list relaxes the guardrail check for findings made only of such words, so given names and surnames do not belong there.

### Bedrock Inference

The default model is Claude Opus 4.8 (`eu.anthropic.claude-opus-4-8`). The UI supports model switching across Claude Opus 5, Opus 4.8–4.5, Sonnet 5–4, Haiku 4.5, Fable 5, Amazon Nova Pro/Lite, and OpenAI GPT-5.6 variants. Set `BEDROCK_MODEL_ID` to override the default.

Cross-region inference profiles (`eu.*` / `global.*`) route requests automatically — the architecture works with any model available on Amazon Bedrock regardless of its home Region.

### Infrastructure

On-demand Linux prices for the Istanbul Local Zone (interface endpoints at Europe (Frankfurt) prices), 730 hours per month, stack defaults with Amazon Cognito as the identity provider.

| Component | Instance or size | Monthly estimate |
|-----------|------------------|-----------------|
| PII Detection host (GLiNER + PaddleOCR) | C7i.2xlarge | ~$312 |
| Vision host (vLLM CPU: Gemma 4 E2B + nomic-embed-text) | M7i.4xlarge | ~$740 |
| Backend Orchestrator | C7i.large | ~$78 |
| Vault host (HashiCorp Vault + PostgreSQL) | M7i.large | ~$93 |
| NAT instance | C7i.large | ~$78 |
| EBS gp3 | 490 GiB across all hosts | ~$68 |
| Application Load Balancer | 1 LCU | ~$68 |
| Interface VPC endpoints (Bedrock runtime, SNS) | 2 | ~$18 |
| Public IPv4 addresses (NAT instance, ALB) | 2 | ~$7 |
| S3 One Zone-IA, documents | 100 GB | ~$2 |
| **Total (Amazon Cognito)** | | **~$1,464/month** |
| Keycloak host, when `IdentityProvider=keycloak` | M7i.large + 50 GiB gp3 | +~$99 |

Excludes Bedrock inference, data transfer, and Amazon Cognito usage charges (monthly active users above the free tier, and machine-to-machine token requests). The vision host is about half of the total. Its two BF16 vLLM servers are sized for 16 vCPUs and 64 GiB, so the deploy refuses a smaller host. The vision settings live in one place in `scripts/deploy.py`: `VL_GEMMA_SERVING` (vLLM on 7 of the 8 cores, image budget 140 tokens per picture) and `BACKEND_VISION_SETTINGS` (up to 8 pictures of a page at once, one page at a time). One host handles about 95 pictures per minute; for more, add vision hosts behind a load balancer in the Local Zone (not set up by this sample).

## Project Structure

```
pii-firewall/
├── backend/           # FastAPI orchestrator + auth + UI (chat, architecture, admin, use cases)
├── infra/             # CloudFormation (Istanbul Local Zone)
├── scripts/           # Deploy automation + inference auth
├── tests/             # Unit + E2E test suite
└── static/samples/    # Sample PDF documents for demo
```

Python dependencies are pinned per role: `backend/requirements.txt` for the Backend, `scripts/pii-detect/ocr-requirements.txt` for the OCR service, `scripts/requirements-dev.txt` for the operator tooling and `tests/e2e/requirements-e2e.txt` for the E2E suite. Updates arrive as weekly Dependabot pull requests (`.github/dependabot.yml`), with the minor and patch versions of a directory grouped into one pull request. `paddlepaddle` stays on the 3.2 line on purpose: PaddleOCR runs with oneDNN enabled, which that line supports.

## Entry Point

The orchestrator serves the UI same-origin with the API behind the ALB in the Istanbul Local Zone. Authentication is handled at the application layer through Amazon Cognito OAuth middleware (Local Zone ALBs do not support the `authenticate-cognito` listener action).

The ALB in the Local Zone is the only entry point, with ingress governed by `AllowedIngressCidr`. The parameter has no default: `scripts/deploy.py` sets it on every run to the public IPv4 address of the machine that runs the deploy (a /32, read from checkip.amazonaws.com), so only that machine can open the app. To let a team or office network in, pass its range, for example `python3 scripts/deploy.py ... --allowed-cidr 198.51.100.0/24`; an update without the option follows the deploying machine's current address again. All client traffic terminates in the Istanbul Local Zone. The sample puts no global edge service in front of the ALB, because an edge location can be outside Türkiye and TLS would terminate there. For additional protection without leaving Türkiye, consider a reverse proxy or WAF appliance deployed within the Local Zone. ALB access logs are off, because an ALB can deliver its access logs only to an S3 bucket in the Region, outside the Local Zone; a deployment that needs request logs inside the Local Zone can add a request logger on the Backend that writes one record per request (time, client IP, method, path, status, latency; never request bodies, token-bearing headers or PII) to an S3 directory bucket in the same Local Zone.

```
Browser ──HTTPS──► ALB (TLS) ──► Backend :8000 (Cognito OAuth middleware)
```

## Networking

Local Zones have constraints that shape the architecture:

- **No NAT Gateway** — a NAT instance (C7i.large) in the public subnet handles outbound internet
- **No VPC endpoints in LZ subnets** — Bedrock PrivateLink ENIs reside in a parent Region AZ subnet; DNS resolves across the VPC
- **Single-subnet ALB** — the ALB runs in the Local Zone public subnet only

## End-to-End Tests

`tests/e2e/` validates a deployed stack, and `scripts/e2e.sh <stack-name>` runs it in one go. Every instance is in a private subnet with no public IP, so the suite is split by where each test naturally runs, and needs only the AWS CLI v2:

- **User-facing tests run on the operator machine against the public entry point (`AppUrl`) over HTTPS**, as a user does: health and authorization (including a temporary non-admin user, created and deleted through the identity provider's admin API), Layer 1 on a Turkish message, history, the admin settings, the cache, the review queue, and documents (every sample, every sample scanned with every known value boxed, two scanned uploads in a row, faces and signatures redacted from openly licensed images in `tests/fixtures/vision/`), and the shipped defaults on generated documents (a name after a field label on every page, report words that are not names, a result gauge with a number in it, a question about an uploaded document answered with its values, the word lists).
- **Host-internal checks run on the hosts through SSM Run Command** (`aws ssm send-command` from `scripts/e2e.sh`): the Backend, PII-Detection and VL listeners refusing a request without a token, GLiNER and the VL host's models called directly with the Backend's own M2M token (one picture classification on a page with no person must return no label), the OCR runtime, the per-page OCR and vision times from the Backend journal (median OCR at or below `E2E_OCR_MAX_MS_PER_PAGE`, default 5000), Vault, PostgreSQL with a Vault-issued credential (`SELECT 1` over TLS), LUKS, no secret values in the env files, and Bedrock through and outside its endpoint. The vision fail-closed tests switch the Backend's `LITELLM_BASE_URL` to a closed port on the host, upload through the ALB, and switch it back.

Each host check is one command built by `scripts/e2e_host.py` and run by `scripts/host/e2e-check.sh` on the host; it prints one `E2E_CHECK name=... status=PASS|FAIL key=value ...` line, and pytest reads the result files (`tests/e2e/host_checks.py`). Python in the suite starts no process and never calls SSM. The files a check runs travel like the deploy's files: uploaded to the stack's artifacts directory bucket with an S3-checked SHA-256, fetched with the instance role, installed only when size and SHA-256 match, and checked again right before they run. No password, token or session cookie is sent in a command or stored in S3; checks that need a credential use the host's own role or mint the Backend's own M2M token.

A test deploy's ALB serves the self-signed certificate `scripts/deploy.py` imported into ACM. `scripts/e2e.sh` reads its public body from ACM into a 0600 file, and the suite trusts that certificate only and pins its SHA-256 fingerprint (`tests/e2e/alb_tls.py`); certificate verification is never turned off. Without that file the suite builds no HTTPS session.

The script signs the test user in (Cognito or Keycloak, from `TEST_USER_PASSWORD`), creates a throwaway non-admin user (Cognito `AdminCreateUser`, or `keycloak-setup.sh e2e-user` on the Keycloak host; its password is generated for the run and Keycloak receives only its PBKDF2 hash), runs `pytest tests/e2e` with unavailable prerequisites counted as failures, and writes a JUnit report and a summary with counts. On exit, also after a failure, Ctrl-C or TERM, it puts the Backend's env file back if the vision switch was not undone, deletes the non-admin user and its uploads, and removes its work directory; an interrupted earlier run's switch is undone before any check. The whole run has a deadline (`--deadline-min`, default 20), every SSM command has an `executionTimeout` and is cancelled when it overruns, and a step that reaches the deadline is stopped and named. Every PII value is synthetic; failure messages show fingerprints, not values.

Operator permissions a run needs: `cloudformation:DescribeStacks`, `acm:GetCertificate`, `ssm:SendCommand`, `ssm:GetCommandInvocation`, `ssm:CancelCommand`, `s3express:CreateSession` (ReadWrite) with `s3:PutObject` and `s3:DeleteObject` on the artifacts bucket, and in Cognito mode `cognito-idp:DescribeUserPoolClient`, `AdminCreateUser`, `AdminSetUserPassword` and `AdminDeleteUser` on the user pool.

`bash tests/shell/e2e-restore-test.sh` checks the restore path with a fake `aws` on `PATH` (no AWS call).

```bash
TEST_USER_PASSWORD=... ./scripts/e2e.sh pii-firewall --profile myprofile --region eu-central-1
```

## Identity provider (Amazon Cognito or Keycloak)

The identity provider is a deploy-time choice: `scripts/deploy.py --identity-provider cognito|keycloak` (stack parameter `IdentityProvider`, default `cognito`). Exactly one is created. Every verifier (the Backend's login and admin check, the inference middleware, Vault's JWT role) reads the issuer, JWKS, client ids and claim names from configuration (`backend/orchestrator/oidc_config.py`), so the code path is the same for both.

| | Cognito (default) | Keycloak |
|---|---|---|
| Where | managed service (Region) | `KeycloakInstance` (m7i.large) in the Local Zone private subnet, behind the ALB under `/auth` |
| Install | stack resources | official Keycloak 26.8.1 release, SHA-256 pinned, on Amazon Corretto 21 + PostgreSQL 16 on 127.0.0.1 (`scripts/keycloak/keycloak-setup.sh`) |
| Issuer | `https://cognito-idp.<region>.amazonaws.com/<pool>` | `<AppUrl>/auth/realms/pii-firewall` (in-VPC callers use `https://<keycloak-ip>:8443/...`) |
| Admin group claim | `cognito:groups` | `groups` (group-membership mapper) |
| Client secrets | read by the Backend with `DescribeUserPoolClient` | generated by Keycloak, written from its host into Vault `kv/pii-firewall/idp/clients` |

Keycloak mode, the parts worth knowing:

- The ALB forwards only `/auth/realms/pii-firewall/*` and `/auth/resources/*` to Keycloak. `/auth/admin*`, the master realm, client registration, dot-segment paths and every other `/auth` path get a fixed 404 at the ALB.
- **Bootstrap.** The Backend's Vault login needs an M2M token, the M2M token needs the M2M client secret, and that secret is in Vault. The Backend therefore has one more Vault credential: a TLS client certificate (key generated on the Backend, CSR signed by the per-deploy CA; CN `pii-firewall-backend`; Vault role `backend-bootstrap`, token bound to the Backend's IP, 2-minute TTL) whose policy reads `kv/pii-firewall/idp/clients` and nothing else. Everything else in Vault still needs the JWT login. The Keycloak host uses the same mechanism (CN `pii-firewall-keycloak`) to write the secrets and read its LUKS key; it cannot read any secret back.
- Vault's JWT role for Keycloak binds `aud = pii-firewall-vault` (added only by the `pii-firewall/vault` client scope), `azp` = the M2M client and `typ = Bearer`. Keycloak puts `aud` in access tokens, and Vault then requires `bound_audiences`.
- The Keycloak bootstrap admin is generated on the host (root `0600`) and copied into Vault `kv/pii-firewall/idp/keycloak-admin`, which no Vault role can read (operators: a root token generated from the unseal key).
- The test user's password reaches the Keycloak host only as a salted PBKDF2-SHA512 hash.

**Switching an existing stack** (`--allow-identity-provider-switch` is required): the other provider's resources are deleted by the template conditions. Cognito → Keycloak deletes the user pool, so every Cognito user (including the test user) is gone; Keycloak → Cognito terminates the Keycloak host and its data volume. Every browser session ends (the issuer changes), the Backend and PII-Detection instances are stopped and started (their UserData placeholders change), and the rest of the deploy re-points every host at the new issuer. The token map, the HMAC key and the LUKS volumes in Vault are kept.

## Internal Authentication (machine-to-machine)

Every internal hop the Backend makes is authenticated with a short-lived access token from the configured identity provider (Amazon Cognito or Keycloak), obtained through the OAuth 2.0 `client_credentials` grant. There is no shared secret between tiers. The stack declares a resource server (`pii-firewall`) with one scope per hop, so a token captured on the inference path cannot log in to Vault:

| Scope | Hop | Verified by |
|---|---|---|
| `pii-firewall/inference` | Backend → GLiNER / OCR / vision models | `backend/auth_middleware.py` |
| `pii-firewall/vault` | Backend → HashiCorp Vault (JWT auth), which also issues the PostgreSQL credentials | Vault's `auth/jwt` role `pii-firewall-backend` |

The M2M app client's secret is held only in the Backend's memory (Cognito: read at startup with `DescribeUserPoolClient`; Keycloak: read from Vault). Each receiver gets just the client **id** and verifies tokens against the IdP's public JWKS — signature, issuer, expiry, token type, `client_id`, and scope. `backend/orchestrator/cognito_m2m.py` caches a token per scope until two minutes before it expires.

## Inference-Tier Authentication

Both inference servers sit behind an auth middleware — no endpoint is reachable without a token the host can verify:

```
Backend ──►  :8000 auth_middleware.py  ──►  127.0.0.1:8001  (GLiNER / vLLM Gemma 4 E2B)
                                       └─►  127.0.0.1:8003  (VL host: /v1/embeddings, vLLM nomic-embed-text)
             RS256: a user token, or an M2M access token with
             scope pii-firewall/inference. Else 302 → IdP login.
```

See `scripts/inference-auth/README.md` for per-instance deploy and rollback steps.

## Database-Tier Authentication

PostgreSQL 16 runs on the Vault host. The Backend holds no database password: it logs in with a short-lived credential from HashiCorp Vault's database secrets engine.

```
Backend ──JWT login (M2M token, scope pii-firewall/vault)──►  Vault :8200
        ◄── GET database/creds/piifw-app: a new PostgreSQL login role ──
            (default_ttl 1 h, max_ttl 24 h; when the lease ends Vault ends the role's
             sessions and drops the role)
Backend ═TLS verify-full (deploy CA)═► <vault private ip>:5432 PostgreSQL
            pg_hba: hostssl + scram-sha-256 only, from the Backend's IP only
```

- **PostgreSQL** listens on the Vault host's private IP and on `127.0.0.1` (for Vault), with `ssl = on` and its per-deploy certificate. `pg_hba.conf` has TLS-only lines: the app database from the Backend's IP, and Vault's own role from `127.0.0.1`. The security group admits 5432 from the Backend security group only.
- **Vault** (`scripts/vault/vault-setup.sh configure-database`) connects to PostgreSQL locally over TLS as a dedicated role whose password Vault rotates right after setup, so only Vault knows it. The role `piifw-app` creates login roles that are members of the `pii_firewall` group role and run as it, so every table stays owned by the group role.
- **The Backend** (`backend/db_connection.py`) reads the credential after its Vault login, supplies it to every new pooled connection, reads a new one once two thirds of the lease has passed, retries once with a new credential when a login is refused, and revokes its lease on shutdown. The connection URL holds no user and no password.
- **Startup** waits at most `DB_STARTUP_WAIT_S` (default 20 s) for the database (`backend/orchestrator/db_startup.py`). When it does not answer in time, the Backend serves with the database marked unavailable: `/health` reports `"database": "unavailable"`, requests that need the database answer 503, and the connection check and schema setup are retried in the background until they succeed.

`scripts/deploy.py` sets this up in step 6g, before step 7 switches the Backend to a new release: PostgreSQL (TLS certificate, listen addresses, `pg_hba`), the group role and the database, the Backend's Vault policy, the database secrets engine, and the Backend's CA certificate and `RULESDB_URL`. The step 7 check reads one credential from `database/creds/piifw-app` and runs `SELECT 1` over TLS (`sslmode=verify-full`) with it. Step 10 adds pgvector, the RulesDB schema (including the semantic table), and the Backend → database check.

This works the same in both identity-provider modes: only the Vault JWT login differs.

## HashiCorp Vault (token map and keys)

`scripts/deploy.py` step 6b installs HashiCorp Vault on the Vault host (m7i.large) with `scripts/vault/vault-setup.sh`: the pinned RPM from HashiCorp's Amazon Linux repository (package-signing key fingerprint pinned and checked), Raft integrated storage on the host, a TLS listener on `:8200` (certificate from the per-deploy CA), UI off, and a file audit device. Port 8200 is open to the Backend security group only.

| Path (KV v2 mount `kv`) | Holds | Who can use it |
|---|---|---|
| `pii-firewall/tokens/<session_id>/<TYPE>-<hash>` | one reversible token → original value | Backend: create, read, list, delete |
| `pii-firewall/hmac` | the HMAC tokenization key (32 random bytes) | Backend: read, at startup, into memory |
| `pii-firewall/luks/backend`, `pii-firewall/luks/vault` | LUKS volume keys | each host its own, at boot |

- **Authentication** is Vault's JWT method: the Backend logs in with its Cognito M2M access token (scope `pii-firewall/vault`); the role pins the issuer, the client id, `token_use` and the scope, and binds the Vault token to the Backend subnet. Vault tokens last 15 minutes (1 hour maximum) and are renewed by the Backend (`backend/orchestrator/vault_client.py`).
- **Token map** (`backend/orchestrator/token_vault.py`): `/chat` writes a turn's mappings to Vault *before* calling Bedrock; if that fails the turn gets a 503 and nothing is sent. Re-hydration reads only the tokens present in the text; a token Vault cannot return stays as `<PII:...>`. Deleting a session deletes its mappings. There is no PostgreSQL copy.
- **Keys** are generated on the Vault host straight into Vault, with create-only writes, so a redeploy never replaces them.
- **Init and unseal** happen on the host: one Shamir share, written root-only (`0600`) under `/etc/pii-firewall/vault/` and used by a systemd drop-in to unseal Vault on every start. The root token is revoked after configuration; later deploys generate a short-lived one from the unseal key and revoke it again.
- **Production note:** a single unseal share on the same host means root on that host can unseal Vault. For production, use split-knowledge Shamir unseal held by several key custodians, or an HSM-backed seal.
- **Licensing:** Vault is licensed under BUSL 1.1. It is downloaded from HashiCorp's repository at deploy time; this repository does not redistribute it.

## Encryption at rest

Data volumes are encrypted twice:

- **LUKS2/dm-crypt** (aes-xts-plain64, argon2id) on a dedicated gp3 data volume per host that keeps data, mapped at `/dev/sdf` in the instance's own block device mappings (it is deleted with the instance, so a replaced host gets a new blank volume): the Backend's `/var/lib/pii-firewall` (deploy staging and the app's `TMPDIR`) and the Vault host's `/var/lib/pgsql` (PostgreSQL). The key comes from Vault at boot and is piped into `cryptsetup`; it never touches disk. If Vault is unreachable the volume stays locked and the service that needs it (the app, PostgreSQL) does not start. See `scripts/luks/luks-volume.sh`.
- **EBS encryption** stays on for every volume (`Encrypted: true`, AWS-managed key). The account's scanners require it. It is the layer underneath LUKS, so the stack does depend on AWS KMS for EBS.

Not on LUKS: Vault's own Raft data (Vault cannot hold the key to its own storage; it is protected by Vault's barrier encryption), and the inference hosts, which hold model weights only.

## Lifecycle and more than one stack

`scripts/deploy.py` creates the stack if it does not exist and updates it if it does. `scripts/undeploy.py` removes everything. Every deploy step converges from any state. That includes an update that **replaces** hosts because Amazon published a newer AL2023 AMI (instances use the stock SSM parameter, and nothing is pinned). When that happens:

- **Vault host:** it is initialised afresh, with a new HMAC key and an empty token map. Tokens from sessions before the replacement cannot be re-hydrated.
- **Data volumes:** a LUKS header that the key in Vault no longer opens is reformatted, with one `WARN` naming the volume (its data is discarded). A volume the key opens is never reformatted. A volume is also left untouched when Vault is unreachable or has no key at all, and when it holds a non-LUKS file system. The rules are in `scripts/luks/luks_decide.py`.
- **Keycloak host:** it rebuilds its realm and writes new client secrets into Vault.

Physical names derive from `--stack-name`, so a second stack (for example `--stack-name pii-firewall-kc`) can live in the same account and Environment. The stack `pii-firewall` keeps its original names. Stack names must be lowercase, start with a letter and have at most 23 characters (`scripts/stack_names.py`). The Gemma-VL instance is found by its `pii-firewall-stack=<stack>` tag, never by name, and each stack has its own state file. `undeploy.py` turns off the deletion protections that `--environment prod` sets on its own stack's resources before deleting them.

### Verified delivery and deadlines

Every file `deploy.py` installs on a host (the app archive, host and check scripts, model env files, systemd units, the deploy CA certificate) goes to the stack's artifacts bucket under `<stack>/<run id>/`: an S3 directory bucket in the same Local Zone as the hosts (`ArtifactsBucket`, separate from the documents bucket; public access blocked and SSE-S3 by default, a bucket policy for this account over TLS 1.2 or later). The host fetches it with a ReadOnly session of its instance role through the s3express gateway endpoint and checks its size and SHA-256 before it is used; a file that does not match is deleted and the step fails. Files are installed by rename, and the Backend app switches to a new release and venv only after both are complete, so a failed step leaves the previous version running. The next deploy removes old run prefixes, and `undeploy.py` empties the bucket before the stack delete. The CloudFormation template itself goes to a small private, TLS-only, SSE-S3 bucket in the Region only for the duration of each stack operation (CloudFormation reads `TemplateURL` from an S3 bucket, and the template is over the 51,200-byte `TemplateBody` limit).

Every wait has a timeout (`TIMEOUTS` in `deploy.py` and `undeploy.py`) and the whole run has a deadline (`--deadline-min`, 90 for a deploy, 60 for an undeploy). Each step prints its start time, and the run ends with every step's duration.

### Proving a clean teardown

`undeploy.py` ends with an inventory of everything that could remain of the stack and fails if anything does; `scripts/verify-clean.sh <stack-name>` runs the same inventory on its own. `scripts/lifecycle-test.sh <stack-name> --profile <p> [--refresh-cmd "<command>"]` runs undeploy (when needed), verify-clean, deploy, E2E, undeploy, verify-clean, deploy and E2E, stops at the first failure, keeps one log per step and leaves the stack deployed. All three take `--identity-provider cognito|keycloak`.

## Clean Up

```bash
# Empty the S3 documents bucket
aws s3 rm s3://YOUR-BUCKET-NAME --recursive

# Delete the stack
aws cloudformation delete-stack --stack-name pii-firewall --region eu-central-1
aws cloudformation wait stack-delete-complete --stack-name pii-firewall --region eu-central-1
```

## License

MIT-0. See [LICENSE](LICENSE).
