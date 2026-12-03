#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""
PII Firewall — Full Deployment Script
Deploys all components in order with status tracking.
Usage: python scripts/deploy.py --profile my-profile --region eu-central-1
       [--identity-provider cognito|keycloak]

Lifecycle: create the stack if it does not exist, update it if it does (a
ROLLBACK_COMPLETE stack is deleted and recreated). Every step converges, also when an
update REPLACES hosts because a newer AL2023 AMI was published: a replaced Vault
host is initialised afresh (new keys, empty token map), data volumes keyed by the old
Vault are reformatted with one WARN each (scripts/luks/luks_decide.py), a replaced
Keycloak host rebuilds its realm. A second run with no changes changes nothing.

Stack names: every physical name derives from --stack-name (lowercase, at most 23
characters, see scripts/stack_names.py); the stack "pii-firewall" keeps its original
Environment-based names. State is kept per stack (~/.pii-firewall/deployment.json for
pii-firewall, deployment-<stack>.json otherwise).

Identity provider (stack parameter IdentityProvider, default cognito): Amazon
Cognito OR a self-managed Keycloak host in the Local Zone. They are alternatives;
exactly one is deployed. Steps marked (keycloak) run only in keycloak mode; an
existing stack's provider is never switched without --allow-identity-provider-switch.

Steps (in order):
  1.  Create/import a self-signed ACM certificate (test only) — or reuse one.
  2.  The regional template bucket (created if needed; public access blocked,
      TLS-only policy, SSE-S3). It holds the CloudFormation template only, and only
      while a stack operation runs.
  3.  Upload the CloudFormation template under <stack>/<run id>/. Step 4 deletes it
      when the stack operation ends, on success and on failure.
  4.  Deploy the CloudFormation stack (default: pii-firewall-test): a Local Zone
      deployment with a NAT instance, a single-subnet ALB and the interface
      endpoints in the parent Region AZ. On an EC2
      capacity error (InsufficientInstanceCapacity or similar), delete the
      rolled-back stack and retry with a larger / alternative instance type
      following INSTANCE_FALLBACK_CHAIN (max 3 retries).
  5.  Wait for CREATE_COMPLETE / UPDATE_COMPLETE.
  6.  Read stack outputs (entry-point URL, ALB, Cognito, buckets, instances), then this
      run's prefix in the stack's artifacts S3 directory bucket in the Local Zone
      (ArtifactsBucket): earlier runs are removed and the app archive is uploaded.
      Every file later installed on a host goes there first (scripts/artifacts.py):
      the host fetches it with a ReadOnly session of its instance role through the
      s3express gateway endpoint, checks size and SHA-256, and installs it by rename
      (scripts/host/artifact_install.py). A file that does not match is deleted and
      the step fails.
  6a. (keycloak) A TLS key + CSR on the Keycloak host (its HTTPS and its Vault login)
      and on the Backend (its Vault bootstrap login). Keys stay on their hosts.
  6b. HashiCorp Vault on the Vault host (scripts/vault/vault-setup.sh): issue the
      per-deploy TLS material there (scripts/vault/tls.sh), install the pinned Vault
      RPM from HashiCorp's repo (signing-key fingerprint pinned), Raft storage, TLS
      listener :8200, UI off, file audit device; Shamir init + unseal ON the host
      (unseal key root 0600, auto-unseal on every start); JWT auth bound to the
      Cognito pool and the Backend's M2M client + scope pii-firewall/vault; the
      Backend policy; create-only random keys (HMAC, LUKS); root token revoked.
      Live check from the host (health over TLS, unauthenticated read refused).
      Then the CA certificate and VAULT_ADDR/VAULT_CACERT go to the Backend.
      (keycloak) The same TLS run signs the 6a CSRs; configure creates the two
      certificate logins (keycloak-host, backend-bootstrap) and the Keycloak host's
      LUKS key instead of the JWT role; the signed certs are installed on their hosts.
  6c. LUKS data volume on the Vault host: /var/lib/pgsql (PostgreSQL data) on the
      Vault host's own /dev/sdf data volume (part of the instance), key from Vault
      via a loopback-only AppRole. An existing data
      directory is migrated onto it. Check: dm-crypt LUKS2 mounted.
  6d. (keycloak) Keycloak on its own host: the official release (pinned, SHA-256
      checked) on Corretto 21, PostgreSQL on 127.0.0.1 with its data on a LUKS volume
      (key from Vault, certificate login), realm pii-firewall (clients, the three
      scopes, the admin group + groups mapper); the client secrets and the bootstrap
      admin are written from the host into Vault. Check: public issuer on the private
      address, JWKS, master realm unreachable, loopback-only DB, secrets in Vault.
  6e. (keycloak) Vault JWT auth bound to the Keycloak issuer (JWKS on the private
      address, deploy CA; audience pii-firewall-vault, azp, typ=Bearer). Vault
      fetches the JWKS while writing the config, so this is also its live check.
  6f. Backend identity-provider settings (public values). Keycloak: the COGNITO_*
      lines become IDP_PROVIDER=keycloak + OIDC_*; Cognito: unchanged.
  6g. PostgreSQL on the Vault instance with Vault-issued credentials, before the app
      (step 7) starts: reuse the TLS material from 6b (or, with --skip-vault, issue
      it ON the Vault host with scripts/vault/tls.sh); stop and remove a database
      gate service that holds 5432; install PostgreSQL 16 listening on the host's
      private IP and 127.0.0.1:5432 with ssl = on and pg_hba hostssl scram-sha-256
      for the Backend's IP and Vault's role only; create the NOLOGIN group role and
      the piifw database it owns; write the Backend's Vault policy and configure
      Vault's database secrets engine (scripts/vault/vault-setup.sh
      configure-database: role piifw-app, default_ttl 1h, max_ttl 24h,
      pg_signal_backend, rotate-root); ship the CA certificate to the Backend and
      write its RULESDB_URL/VECTORDB_URL (sslmode=verify-full, no credential in the
      URL). The Backend reads its credential from database/creds/piifw-app after its
      Vault JWT login.
  7.  Deploy the full app to the Backend: the archive is delivered verified, extracted
      into releases/<content hash>, its venv built in venvs/<requirements hash>, and
      only then are /opt/pii-firewall/backend and /opt/pii-firewall/venv switched to
      them (symlink rename) and the service restarted; an unhealthy start switches
      back to the previous release. The app's startup waits at most
      DB_STARTUP_WAIT_S (20 s) for the database and then retries it in the
      background, so /health answers even when the database does not.
      No OCR engine is installed there (OCR runs on the PII-Detection host, step 11);
      OCR engines and weight caches found in the venv are removed.
      The app reads its HMAC key from Vault at startup; a host key file
      (/etc/pii-firewall/hmac.key) is deleted if present. Check: scripts/backend-checks/
      vault_e2e_check.py ON THE BACKEND (key valid, token map round trip, policy
      denies the Vault host's LUKS key, and, unless --skip-postgres, one credential
      from database/creds/piifw-app and SELECT 1 with it over TLS verify-full).
  7b. LUKS data volume on the Backend: /var/lib/pii-firewall (staging, the app's
      TMPDIR) on the Backend's /dev/sdf data volume, key from Vault with the Backend's M2M token;
      pii-firewall.service then requires it. Check: dm-crypt LUKS2 mounted, app up.
  8.  Deploy the inference-tier auth middleware to each inference instance
      (GLiNER + Gemma-VL): the model is moved to 127.0.0.1:8001 and the Cognito-token
      auth proxy (backend/auth_middleware.py) is exposed on :8000. On the PII-Detect
      host it also routes /ocr to the OCR service (127.0.0.1:8002) and accepts only the
      Backend's M2M token (scope pii-firewall/inference) on that path. On the VL
      host it routes /v1/embeddings to the embedding server (127.0.0.1:8003), with
      the same token check and scopes as every other path.
  9.  Write the Cognito machine-to-machine (M2M) app-client ID (public) into the
      Backend's /etc/pii-firewall.env, delete every secret-bearing line from it
      (client secrets, an HMAC_SECRET placeholder, a key-file pointer), and restart
      it. The app fetches both Cognito client
      secrets at startup with DescribeUserPoolClient under its own role.
  10. The database parts that follow the app: pgvector (scripts/postgres/pgvector.sh,
      fail-soft) and the vector extension, the RulesDB schema (from
      backend/rulesdb/models.py, owned by the group role, including the semantic
      table when pgvector is there), a Backend restart, and the Backend -> DB check
      ON THE BACKEND (scripts/backend-checks/db_e2e_check.py: Vault credential,
      ensure_schema, SELECT 1 over TLS).
  11. Deploy the GLiNER PII detection model on the PII-Detect instance (127.0.0.1:8001).
      scripts/pii-detect/gliner-runtime.sh exports it to ONNX and compares ONNX with
      PyTorch on the fixed sample set (scripts/pii-detect/gliner_samples.json): ONNX
      serves only if every sample gives the same entities (type + span), else PyTorch
      and one WARN line; FP16 only if identical and not slower. Cached on its inputs.
      Then scripts/pii-detect/ocr-setup.sh converges the PaddleOCR service
      (backend/ocr_service.py, lang=tr) on 127.0.0.1:8002 with its weights cached.
      Verify /health through the auth middleware FROM THE BACKEND, which mints
      its own M2M access token (scripts/backend-checks/inference_health_check.py).
  11b. Write PII_DETECT_URL=http://<pii-detect IP>:8000 into the Backend env, restart
      it, and run scripts/backend-checks/gliner_e2e_check.py ON THE BACKEND: it mints
      its own M2M token there and must get a person and a phone entity back from
      /detect. A failure aborts the deploy (the Backend has no fallback detector).
      The same env write sets OCR_SERVICE_URL (same middleware), OCR_MODE=remote and
      PII_DETECT_MODEL_ID / PII_DETECT_RUNTIME (part of the detection-cache key).
  11c. Run scripts/backend-checks/ocr_e2e_check.py ON THE BACKEND: a page generated
      there with a fixed Turkish name and phone number must come back from /ocr with
      those words and their boxes; /ocr without a token and with a db-scope token must
      be refused. scripts/pii-detect/host-usage.sh reports the measured memory and CPU
      of both services and the OCR runtime (OCR_RUNTIME paddle=<version>
      mkldnn=<0|1> threads=<n>, from the host env). A failure aborts the deploy (no
      local OCR on the Backend).
  12. Serve Gemma 4 E2B (picture labels, safety check, /chat second opinion and the
      low-confidence span check) on 127.0.0.1:8001 and nomic-embed-text-v1.5
      (semantic rules) on 127.0.0.1:8003 with vLLM (CPU backend) on the VL instance:
      launch the host if it is not there (found by its tag pii-firewall-stack=<stack>;
      the stack pii-firewall also adopts its older untagged
      pii-firewall-vl-model-<env>), remove any other model server install the host
      carries (scripts/vl-host/vl-setup.sh prepare), install Docker, pull the vLLM CPU
      image by digest, download both models at pinned Hugging Face revisions, and
      start one systemd unit per container (vl-gemma.service, vl-embed.service). Both
      models are public (not gated), so no Hugging Face token is used. vl-setup.sh
      prepare also removes a separate span checker server and its weights directory
      if the host carries one. The Backend gets LITELLM_VERIFY_MODEL=gemma-4-e2b-it
      (the vision model at the same base URL). The auth middleware routes
      /v1/embeddings to :8003 and everything else to :8001. Then /health and a smoke
      check (one picture classification, one embedding) through the middleware with
      the Backend's M2M token.
  13. Create the test user (testuser@pii-firewall.local) and add it to the
      pii-firewall-admins group (the admin console requires that group); its
      password is taken from $TEST_USER_PASSWORD or, if unset, auto-generated for the run.
      The password itself is never printed — only where it came from. Cognito:
      AdminCreateUser/AdminSetUserPassword. Keycloak: a partial import on the
      Keycloak host of a user carrying a PBKDF2-SHA512 hash computed here (the
      password itself never reaches SSM).
  14. Health check (GET /health on the backend via SSM), and the E2E suite's on-host
      checks staged on the Backend (scripts/backend-checks/).
  15. Print all URLs and the test user name (never a secret).

Every wait has a timeout (TIMEOUTS below) capped by the whole-deploy deadline
(--deadline-min, default 90). Every step prints its start time; the run ends with
each step's duration. Every boto3 client has connect/read timeouts and bounded
retries (scripts/deadlines.py).

Internal credentials are IdP M2M access tokens and Vault-issued database
credentials, not shared secrets. The stack creates a resource server (`pii-firewall`,
scopes `inference` and `vault`) and a dedicated app client for the Backend. The
Backend reads that client's secret itself, at startup, with
cognito-idp:DescribeUserPoolClient (BackendRole may call it on this user pool only)
and keeps it in memory. The inference hosts and Vault are given the client ID (public)
so they can pin a token's `client_id`, and they verify every token against the IdP's
JWKS. PostgreSQL credentials come from Vault's database secrets engine.

No secret value passes through this machine or appears in an SSM command parameter:
every secret is generated or fetched on the host that uses it (see "Secrets: none of
them pass through this machine or through SSM" below).

The deployment state is written to ~/.pii-firewall/deployment.json (override with
PII_FW_STATE_FILE) so that
undeploy.py can tear everything down (including the imported cert, temp bucket, and
the standalone Gemma-VL instance this script may launch — it is NOT in the stack).

NOTE: This provisions BILLABLE infrastructure (large EC2 instances incl. a launched
Gemma-VL host, NAT Gateway, ALB, EBS, Cognito, Bedrock Guardrail). Run
scripts/undeploy.py when done. For cost estimates, use the AWS Pricing Calculator —
this script does not estimate cost.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import ipaddress
import json
import os
import re
import secrets
import socket
import string
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

# Sibling modules in scripts/ (Python puts a script's own directory on sys.path).
import artifacts
import deadlines
import inventory
import stack_names


try:
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError, WaiterError
except ImportError:
    sys.stderr.write(
        "ERROR: boto3 is required. Install it with:\n"
        "    python3 -m pip install boto3\n"
    )
    sys.exit(2)


# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_FILE = REPO_ROOT / "infra" / "pii-firewall-stack.yaml"
SRC_DIR = REPO_ROOT / "backend"
REQUIREMENTS_FILE = REPO_ROOT / "backend" / "requirements.txt"

# Deployment state lives in a private, user-owned directory rather than a shared
# temp dir: on a multi-user machine any local user can pre-create a predictable
# /tmp path (as a symlink or a file they own) and so redirect or read the state we
# write (CWE-377 / CWE-59). ~/.pii-firewall is created 0700 and is still a stable,
# predictable location for undeploy.py and the e2e suite to find.
DEFAULT_STATE_DIR = Path.home() / ".pii-firewall"
STATE_FILE = Path(
    os.environ.get("PII_FW_STATE_FILE", DEFAULT_STATE_DIR / "deployment.json")
)


def state_file_for(stack_name: str) -> Path:
    """One state file per stack (the live pii-firewall stack keeps deployment.json),
    so a second stack never overwrites the first one's record. PII_FW_STATE_FILE
    still overrides."""
    explicit = os.environ.get("PII_FW_STATE_FILE")
    if explicit:
        return Path(explicit)
    return DEFAULT_STATE_DIR / stack_names.state_file_name(stack_name)

# Staging area for files we push to instances over SSM. /var/lib is root-owned and
# NOT world-writable, so an unprivileged process on the instance cannot pre-create
# or swap these paths between the moment root writes them and the moment root
# executes them (a TOCTOU that would otherwise mean root code execution, since the
# installers below are run with `bash <staged path>`). The directory is 0755 rather
# than 0700 because `sudo -u postgres psql -f` has to read the staged schema file.
REMOTE_STAGE_DIR = "/var/lib/pii-firewall/stage"

# Inference-tier auth middleware assets (single source of truth lives in backend/ and
# scripts/inference-auth/; deploy.py ships them to the inference hosts via SSM).
AUTH_MIDDLEWARE_SRC = SRC_DIR / "auth_middleware.py"
# Imported by auth_middleware.py and ocr_service.py; ships next to each of them.
LOG_SAFETY_SRC = SRC_DIR / "log_safety.py"
INFERENCE_AUTH_DIR = REPO_ROOT / "scripts" / "inference-auth"
INSTALL_SCRIPT = INFERENCE_AUTH_DIR / "install.sh"

DEFAULT_STACK_NAME = "pii-firewall-test"
CERT_CN = "pii-firewall-test.local"
# The self-signed test certificate is valid for CERT_VALID_DAYS. Every deploy re-imports
# a fresh one into the same ACM ARN (so the ALB listener keeps it) when fewer than
# CERT_RENEW_DAYS remain.
CERT_VALID_DAYS = 30
CERT_RENEW_DAYS = 7
TEST_USER_EMAIL = "testuser@pii-firewall.local"

# Identity provider (stack parameter IdentityProvider): one of two alternatives.
IDP_COGNITO = "cognito"
IDP_KEYCLOAK = "keycloak"


def idp_mode(args) -> str:
    """The identity provider this run deploys (cognito unless --identity-provider)."""
    return getattr(args, "identity_provider", None) or IDP_COGNITO
# Cognito group the app requires for /admin (template: CognitoAdminGroup; app:
# DEFAULT_ADMIN_GROUP). Step 13 puts the test user in it.
ADMIN_GROUP = "pii-firewall-admins"


def _generate_test_password(length: int = 20) -> str:
    """Random password satisfying the Cognito pool policy (>= 12 chars with at
    least one lower, upper, digit, and symbol). Used as a secure fallback when the
    TEST_USER_PASSWORD environment variable is not provided."""
    symbols = "!@#$%^&*()-_=+"
    alphabet = string.ascii_letters + string.digits + symbols
    while True:
        candidate = "".join(secrets.choice(alphabet) for _ in range(length))
        if (
            any(c.islower() for c in candidate)
            and any(c.isupper() for c in candidate)
            and any(c.isdigit() for c in candidate)
            and any(c in symbols for c in candidate)
        ):
            return candidate


# The Cognito test user's password is taken from the TEST_USER_PASSWORD env var;
# when unset, a strong random one is generated for this run so no password is ever
# hardcoded in the repo. The value is NEVER printed (stdout lands in terminal
# scrollback, CI job logs and log aggregators) — steps 13/15 report only where it
# came from. Export TEST_USER_PASSWORD before deploying if you need to log in as
# the test user or run the e2e suite, which reads the same variable.
_TEST_USER_PW_ENV = os.environ.get("TEST_USER_PASSWORD")
TEST_USER_PASSWORD = _TEST_USER_PW_ENV or _generate_test_password()

# Everything below this line is operator-facing text. It is deliberately kept in
# variables whose names have nothing to do with the secret, and whose values are
# fixed literals selected by a branch: no expression that could ever hold, or be
# derived from, the password is assigned to a name that is printed. That keeps the
# password out of stdout by construction rather than by masking it at each call
# site (a mask can be forgotten; there is nothing here left to forget).
TEST_USER_LOGIN_FROM_ENV = _TEST_USER_PW_ENV is not None and _TEST_USER_PW_ENV != ""

# How to describe the test password's origin in operator-facing output. Both
# branches assign a constant string; neither mentions the value itself.
if TEST_USER_LOGIN_FROM_ENV:
    TEST_USER_LOGIN_HINT = "from $TEST_USER_PASSWORD"
else:
    TEST_USER_LOGIN_HINT = "generated for this run, not displayed"

# Backend app install layout (must match the template's Backend UserData).
BACKEND_APP_DIR = "/opt/pii-firewall/backend"
BACKEND_VENV = "/opt/pii-firewall/venv"
BACKEND_SERVICE = "pii-firewall.service"
BACKEND_ENV_FILE = "/etc/pii-firewall.env"
# A host-local tokenization key file that must not exist on the Backend: the key
# lives in HashiCorp Vault (kv/pii-firewall/hmac, generated on the Vault host). The
# file and any env line pointing at it are deleted on every deploy.
RETIRED_BACKEND_HMAC_KEY_FILE = "/etc/pii-firewall/hmac.key"
# Env lines that must not exist on the Backend because they would carry a secret
# value or point at one. Removed on every deploy: the HMAC key is read from Vault and
# the IdP client secrets are fetched at runtime with the Backend's own role.
BACKEND_RETIRED_SECRET_VARS = (
    "HMAC_SECRET",
    "HMAC_SECRET_FILE",
    "COGNITO_M2M_CLIENT_SECRET",
    "COGNITO_CLIENT_SECRET",
    "INTERNAL_API_KEY",
    "INTERNAL_KEY_HEADER",
)

# -- Inference tier (GLiNER + Gemma-VL) ------------------------------------
# The auth middleware exposes :8000 (SG-visible) and proxies to the real model
# on 127.0.0.1:8001. Each host has its own app dir, model venv, and systemd units.
INFERENCE_AUTH_SERVICE = "pii-firewall-auth.service"
INFERENCE_LISTEN_PORT = 8000        # middleware, SG-exposed
INFERENCE_BACKEND_PORT = 8001       # real model server, localhost-only

# GLiNER (PII-Detect) instance — comes from the stack output PIIDetectionInstanceId.
GLINER_APP_DIR = "/opt/pii-detect"
GLINER_MODEL_SERVICE = "pii-detect.service"
GLINER_MODEL_ENV_FILE = "/etc/pii-detect-model.env"
DEFAULT_GLINER_MODEL_ID = "urchade/gliner_multi_pii-v1"
# Pinned because the deploy-time ONNX export and comparison
# (scripts/pii-detect/gliner_runtime_check.py) use GLiNER.export_to_onnx and ONNX
# Runtime's float16 converter; this combination was run against the model above.
GLINER_SPEC = "gliner==0.2.30"
ONNXRUNTIME_SPEC = "onnxruntime==1.24.4"
ONNX_SPEC = "onnx==1.20.1"
# Runtimes the comparison can choose (GLINER_SERVING_RUNTIME on the host).
GLINER_RUNTIMES = ("torch", "onnx-fp32", "onnx-fp16")

# Tier 2 OCR on the SAME host: PaddleOCR (backend/ocr_service.py) on 127.0.0.1:8002,
# reached through the host's auth middleware at /ocr with the Backend's M2M token only.
PII_DETECT_SCRIPTS_DIR = REPO_ROOT / "scripts" / "pii-detect"
PII_DETECT_STAGE = f"{REMOTE_STAGE_DIR}/pii-detect"
OCR_SERVICE_SRC = SRC_DIR / "ocr_service.py"
OCR_SERVICE_PORT = 8002
OCR_SERVICE_PATH = "/ocr"
OCR_SERVICE_UNIT = "pii-detect-ocr.service"
# Written into the OCR service's env file by ocr-setup.sh. oneDNN is enabled; it is
# supported with paddlepaddle 3.2.2, which the service pins. 4 CPU threads per page:
# GLiNER shares the c7i.2xlarge's 8 vCPUs, and the Backend sends at most 2 pages at a
# time (OCR_SERVICE_MAX_CONCURRENCY), which the service reads one after the other
# (its predictor is not thread-safe). 4 threads leave half the host to GLiNER, and one
# page is about 7% slower than with 8 threads. About 3 s per page on the c7i.2xlarge
# (measured). 0 threads would mean paddle's default.
OCR_CPU_THREADS = 4
OCR_ENABLE_MKLDNN = 1
# The middleware on the PII-Detection host: /ocr goes to the OCR service and takes
# only the M2M token; everything else goes to GLiNER as before.
PII_DETECT_UPSTREAM_ROUTES = f"{OCR_SERVICE_PATH}=http://127.0.0.1:{OCR_SERVICE_PORT}"
PII_DETECT_M2M_ONLY_PATHS = OCR_SERVICE_PATH
# OCR engines (and their weight caches) that must not be installed on the Backend:
# OCR runs on the PII-Detection host. Uninstalled when found in the venv. The
# headless OpenCV wheel stays: picture finding (redactor/picture_candidates.py) uses it.
BACKEND_RETIRED_OCR_PACKAGES = (
    "paddleocr", "paddlex", "paddlepaddle", "easyocr", "torch", "torchvision",
    "opencv-python", "opencv-contrib-python",
)
BACKEND_RETIRED_OCR_CACHES = ("/root/.paddlex", "/root/.EasyOCR")

# Labels GLiNER is asked for. GLiNER is ZERO-SHOT: it has no fixed label set, and
# these are passed per request (``predict_entities(text, labels, threshold)``), so this
# list -- not the model -- decides what can be detected at all. A policy in the admin
# console for a type that is not requested here is inert config.
#
# Natural-language phrases, lower case, because that is what the label encoder was
# trained on: "zip code" measurably outperforms "ZIP_CODE". The server uppercases and
# underscores them on the way out ("phone number" -> PHONE_NUMBER), and
# ``orchestrator.entity_policy.TYPE_ALIASES`` folds those onto canonical policy keys.
#
# Kept in step with ``entity_policy.TAXONOMY``. The visual categories (face, photo,
# signature, biometric) are deliberately ABSENT: they come from the vision model
# reading pixels, not from GLiNER reading text.
DEFAULT_GLINER_LABELS = ",".join([
    # Personal identity
    "person", "first name", "last name", "middle name", "username",
    "date of birth", "age", "gender",
    # National identifiers
    "national id", "turkish identification number", "social security number",
    "passport number", "driver license number", "tax identification number",
    # Contact
    "email", "phone number", "address", "street address", "zip code",
    "city", "state", "country", "url",
    # Financial
    "iban", "credit card number", "cvv", "card expiration date",
    "bank account number", "swift code",
    # Credentials
    "password", "pin",
    # Device / network
    "ip address", "mac address",
    # Vehicle
    "license plate", "vehicle identification number",
    # Health / organisation
    "medical record number", "organization",
])

# Gemma-VL instance — NOT in CloudFormation; discovered by tag (launched if absent).
# It serves two models with vLLM (CPU backend), each in its own Docker container
# started by its own systemd unit. Every server binds 127.0.0.1 only (--network host,
# no published port); the auth middleware on :8000 is the only network path and
# routes /v1/embeddings to the embedding server and everything else to Gemma 4 E2B.
GEMMA_APP_DIR = "/opt/vl-model"
# Weights in Hugging Face hub layout, mounted read-only into the containers (which run
# with HF_HUB_OFFLINE=1 and no token). The deploy downloads both models at their
# pinned revisions, without a token (both are public).
VL_HF_DIR = f"{GEMMA_APP_DIR}/hf"
VL_MODELS_MOUNT = "/models"
VL_SCRIPTS_DIR = REPO_ROOT / "scripts" / "vl-host"
VL_STAGE = f"{REMOTE_STAGE_DIR}/vl-host"
VL_SETUP_REMOTE = f"{VL_STAGE}/vl-setup.sh"

# Official vLLM CPU image, pinned by digest (single-platform linux/amd64 manifest of
# the tag below, read from the Docker Hub registry API).
VLLM_IMAGE_TAG = "vllm/vllm-openai-cpu:v0.32.0-x86_64"
VLLM_IMAGE_DIGEST = "sha256:827ef38187f9b52f2bb838695ef815ec5b65f4bf3e4c061b002b2b0a19cb0701"
VLLM_IMAGE = f"vllm/vllm-openai-cpu@{VLLM_IMAGE_DIGEST}"

# Gemma 4 E2B (Apache-2.0, not gated) answers picture classification, the optional
# safety check, the /chat second opinion and the low-confidence span check (one
# yes/no question about a page crop around a low-confidence text span). Gemma 4 is a
# thinking model; every call sends chat_template_kwargs {"enable_thinking": false}
# (orchestrator/litellm_client.py).
# nomic-embed-text-v1.5 (Apache-2.0, not gated, NomicBertModel, 768-dim) embeds the
# semantic rules (orchestrator/semantic_rules.py).
DEFAULT_VISION_MODEL_ID = "gemma-4-e2b-it"            # served model name
DEFAULT_EMBEDDING_MODEL_ID = "nomic-embed-text-v1.5"  # served model name
# The span checker is the vision model (LITELLM_VERIFY_MODEL on the Backend).
DEFAULT_VERIFY_MODEL_ID = DEFAULT_VISION_MODEL_ID
VL_EMBED_PORT = 8003
VL_EMBED_PATH = "/v1/embeddings"

# CPU and memory split on the m7i.4xlarge (16 vCPUs = 8 cores x 2 threads, 64 GiB).
# vCPU n and n+8 are the two threads of core n, so each server gets whole cores
# (vl_cpu_split): with VL_GEMMA_SERVING["cores"] = 7,
#   vl-gemma  cores 0-6 (vCPUs 0-6, 8-14), OpenMP threads bound to 0-6 (one per core);
#             BF16 weights 10.2 GB + KV cache 8 GiB + runtime, measured peak 31 GiB;
#             container limit 36 GiB
#   vl-embed  core 7 (vCPUs 7, 15), OpenMP threads bound to 7;
#             BF16 weights 0.3 GB + KV cache 1 GiB + runtime; container limit 6 GiB
# The two limits add up to 42 GiB, which leaves about 20 GiB for the OS, Docker, the
# auth middleware and the page cache. The sibling threads in each cpuset run the API
# server and request processing. vl-gemma serves every page with pictures and every
# low-confidence span check, so it gets most of the cores.
# vl-setup.sh refuses a host with fewer than 16 vCPUs or 60 GiB.
VL_HOST_CORES = 8

# The serving settings of vl-gemma, in one place: vl_servers() turns them into the
# container's cpuset, environment and vLLM flags, and every other tool that starts
# this server takes them from here. None leaves a flag out, so vLLM's own default
# applies.
VL_GEMMA_SERVING = {
    # Physical cores for vl-gemma (cores 0..n-1); vl-embed gets the rest. 7 measured
    # fastest on the m7i.4xlarge (vLLM follow-up bench, 2026-11-06).
    "cores": 7,
    # VLLM_CPU_KVCACHE_SPACE, GiB of KV cache.
    "kv_cache_gib": 8,
    # --max-model-len: 8192 tokens hold a picture or a span crop with its prompt and
    # answer, and the /chat second opinion with a long message.
    "max_model_len": 8192,
    # --max-num-seqs, sequences scheduled at once. vLLM's default on CPU for the
    # OpenAI server is 128 (EngineArgs.get_batch_defaults).
    "max_num_seqs": None,
    # --max-num-batched-tokens, tokens per scheduler step. vLLM's default on CPU for
    # the OpenAI server is 2048, raised when one image needs more.
    "max_num_batched_tokens": None,
    # --mm-processor-kwargs {"max_soft_tokens": N}: the image budget of every image
    # request (70, 140, 280, 560 or 1120). Gemma 4's own default is 280. The budget is
    # set here at server start only: vLLM 0.32.0 refuses a per-request budget unless
    # the server runs with --trust-request-mm-kwargs, which this deploy does not set.
    # 140 measured as accurate as 280 with fewer harmless pictures flagged and about
    # 1.6 times the throughput (vLLM follow-up bench, 2026-11-06).
    "max_soft_tokens": 140,
}
# Gemma 4 image budgets vLLM accepts (gemma4_mm.py, vLLM 0.32.0).
VL_SUPPORTED_MAX_SOFT_TOKENS = (70, 140, 280, 560, 1120)
# vLLM's --max-num-seqs on CPU for its OpenAI server when the flag is left out
# (EngineArgs.get_batch_defaults, vLLM 0.32.0).
VLLM_CPU_DEFAULT_MAX_NUM_SEQS = 128

# How the Backend uses the vision server, in one place; set_backend_vision_endpoint
# writes these to the Backend env file (orchestrator/app.py documents each). None
# writes no line, so the Backend's own default applies.
BACKEND_VISION_SETTINGS = {
    # Picture classification calls of one page in flight at once.
    "VISION_PICTURE_CONCURRENCY": 8,
    # Pages of one document whose visual detection runs at once (1: one by one).
    "VISION_PAGE_CONCURRENCY": 1,
}


def backend_vision_env(settings: dict | None = None, serving: dict | None = None) -> dict:
    """``{name: value or None}`` for the Backend env file: BACKEND_VISION_SETTINGS
    (with ``settings`` over it) and VISION_MAX_INFLIGHT, the process-wide cap on vision
    calls in flight, which always equals what vl-gemma schedules at once (its
    --max-num-seqs, or vLLM's default when the flag is left out)."""
    values = {**BACKEND_VISION_SETTINGS, **(settings or {})}
    serving = {**VL_GEMMA_SERVING, **(serving or {})}
    for name in ("VISION_PICTURE_CONCURRENCY", "VISION_PAGE_CONCURRENCY"):
        if int(values[name]) < 1:
            raise ValueError(f"{name} must be at least 1")
    out = {name: (None if value is None else str(int(value))) for name, value in values.items()}
    out["VISION_MAX_INFLIGHT"] = str(int(serving.get("max_num_seqs") or VLLM_CPU_DEFAULT_MAX_NUM_SEQS))
    return out


def vl_cpu_split(gemma_cores: int, host_cores: int = VL_HOST_CORES) -> dict:
    """``{"gemma": (cpuset, omp_bind), "embed": (cpuset, omp_bind)}`` for whole cores:
    vl-gemma gets cores 0..gemma_cores-1 with both threads of each, vl-embed the rest.
    OpenMP threads are bound one per core."""
    if not 1 <= gemma_cores < host_cores:
        raise ValueError(f"vl-gemma needs 1 to {host_cores - 1} of the {host_cores} cores")

    def span(first: int, last: int) -> str:
        return str(first) if first == last else f"{first}-{last}"

    out = {}
    for name, (first, last) in (("gemma", (0, gemma_cores - 1)),
                                ("embed", (gemma_cores, host_cores - 1))):
        cores = span(first, last)
        threads = span(first + host_cores, last + host_cores)
        out[name] = (f"{cores},{threads}", cores)
    return out


def vl_gemma_args(serving: dict) -> list:
    """The vLLM flags of vl-gemma for ``serving`` (see VL_GEMMA_SERVING)."""
    args = ["--dtype", "bfloat16", "--max-model-len", str(int(serving["max_model_len"])),
            # One image and no audio or video per request.
            "--limit-mm-per-prompt", '{"image":1,"audio":0,"video":0}']
    for key, flag in (("max_num_seqs", "--max-num-seqs"),
                      ("max_num_batched_tokens", "--max-num-batched-tokens")):
        if serving.get(key) is not None:
            args += [flag, str(int(serving[key]))]
    soft = serving.get("max_soft_tokens")
    if soft is not None:
        if soft not in VL_SUPPORTED_MAX_SOFT_TOKENS:
            raise ValueError(f"max_soft_tokens must be one of {VL_SUPPORTED_MAX_SOFT_TOKENS}")
        args += ["--mm-processor-kwargs", json.dumps({"max_soft_tokens": soft},
                                                     separators=(",", ":"))]
    return args


# Container flags: --cap-add SYS_NICE because vLLM's CPU backend binds its OpenMP
# threads and memory with the NUMA calls (set_mempolicy, mbind, migrate_pages) that
# Docker's default seccomp profile allows only with that capability, so the default
# seccomp profile stays on. --shm-size because PyTorch shares tensors between vLLM's
# API server process and its engine process through /dev/shm, and Docker's 64 MiB
# default is too small for page images. No --privileged.
def vl_servers(serving: dict | None = None) -> dict:
    """The two vLLM servers of the VL host for ``serving`` (VL_GEMMA_SERVING when
    None): unit, container, model, port, cpuset, OpenMP binding, KV cache, memory
    limit and vLLM flags of each."""
    serving = {**VL_GEMMA_SERVING, **(serving or {})}
    cpus = vl_cpu_split(int(serving["cores"]))
    return {
        "gemma": {
            "unit": "vl-gemma.service",
            "container": "vl-gemma",
            "description": "PII Firewall vision model: vLLM (CPU) serving Gemma 4 E2B on 127.0.0.1:8001",
            "hf_repo": "google/gemma-4-E2B-it",
            "hf_revision": "4adf15748de9e1a0097b6274cee9c15836c41c37",
            "hf_patterns": [],
            "download_gb": 10.3,
            "served_name": DEFAULT_VISION_MODEL_ID,
            "port": INFERENCE_BACKEND_PORT,
            "cpuset": cpus["gemma"][0],
            "omp_bind": cpus["gemma"][1],
            "kv_cache_gib": int(serving["kv_cache_gib"]),
            "memory": "36g",
            "shm_size": "4g",
            "args": vl_gemma_args(serving),
        },
        "embed": {
            "unit": "vl-embed.service",
            "container": "vl-embed",
            "description": "PII Firewall embedding model: vLLM (CPU) serving nomic-embed-text-v1.5 on 127.0.0.1:8003",
            "hf_repo": "nomic-ai/nomic-embed-text-v1.5",
            "hf_revision": "e9b6763023c676ca8431644204f50c2b100d9aab",
            # The safetensors weights, tokenizer and sentence-transformers pooling config;
            # not the ONNX exports in the same repository.
            "hf_patterns": ["*.json", "*.txt", "model.safetensors", "1_Pooling/*"],
            "download_gb": 0.6,
            "served_name": DEFAULT_EMBEDDING_MODEL_ID,
            "port": VL_EMBED_PORT,
            "cpuset": cpus["embed"][0],
            "omp_bind": cpus["embed"][1],
            "kv_cache_gib": 1,
            "memory": "6g",
            "shm_size": "1g",
            # NomicBertModel is a native vLLM pooling architecture, and transformers has
            # its configuration class, so no --trust-remote-code.
            "args": ["--runner", "pooling", "--dtype", "bfloat16", "--max-model-len", "2048"],
        },
    }


VL_SERVERS = vl_servers()
# The middleware's upstream map on the VL host (UPSTREAM_ROUTES in its env file):
# /v1/embeddings (and only that path, exact or as a prefix) goes to the embedding
# server; everything else goes to BACKEND_URL, the Gemma server. All take the same
# token check and scopes.
VL_UPSTREAM_ROUTES = f"{VL_EMBED_PATH}=http://127.0.0.1:{VL_EMBED_PORT}"

# 16 vCPU / 64 GiB. Picture classification and the low-confidence check run here, and
# their latency is felt directly in upload latency. The memory budget is two BF16
# vLLM servers (see VL_SERVERS), so a smaller type does not fit. The Istanbul Local
# Zone offers only c7i, m7i and r7i: CPU only.
DEFAULT_VL_INSTANCE_TYPE = "m7i.4xlarge"
# GiB: the vLLM image (about 1.7 GB compressed), the Gemma 4 E2B BF16 weights
# (10.2 GB), nomic-embed-text-v1.5 (0.6 GB) and Docker's layer store. Roomy on purpose:
# the same volume holds a larger model without resizing.
DEFAULT_VL_VOLUME_SIZE = 200

# torch CPU wheels, for GLiNER on the PII-Detect host only. The Backend runs no OCR,
# so it installs no torch, and the VL host runs its models in the vLLM image.
# This index matters: the default PyPI linux `torch` wheel bundles the CUDA runtime,
# ~2.5 GB of libraries a CPU-only host will never call.
DEFAULT_TORCH_INDEX = "https://download.pytorch.org/whl/cpu"

# -- Vault DB tier (PostgreSQL + Vault database secrets engine) -------------
# PostgreSQL 16 on the Vault host listens on the host's private IP (for the Backend)
# and 127.0.0.1 (for Vault itself) on DB_PORT, TLS only (hostssl + scram-sha-256),
# and accepts the Backend's IP only. The Backend logs in with a short-lived
# credential from Vault's database secrets engine (database/creds/piifw-app,
# scripts/vault/vault-setup.sh configure-database); it stores no database password.
# Both the RulesDB (policy engine) and the RAG VectorDB live in ONE database
# (DB_NAME): their tables never overlap (rules/whitelist/audit_log/... vs
# rag_documents/rag_chunks).
DB_NAME = "piifw"
# NOLOGIN group role that owns the database and every table. Each Vault-issued login
# role is a member and runs as it (SET role), so objects never belong to a login role
# that Vault later drops.
DB_USER = "pii_firewall"
# DB_NAME is interpolated into a psql heredoc (a shell command, not a DB-driver
# query), so validate it as a strict SQL identifier to guarantee no injection.
if not re.match(r"^[a-z_][a-z0-9_]*$", DB_NAME):
    raise ValueError(f"Unsafe DB_NAME: {DB_NAME!r}")
DB_PORT = 5432
DB_CREDS_ROLE = "piifw-app"
PGDATA = "/var/lib/pgsql/data"
PG_SERVICE = "postgresql"

# OAuth scopes declared by the template's Cognito resource server (and the Keycloak
# client scopes). These literals are the contract between the template, this script
# and backend/auth_middleware.py, so tests/unit/test_cognito_m2m.py asserts they agree.
INFERENCE_M2M_SCOPE = "pii-firewall/inference"
# pgvector: AL2023 has no package for PostgreSQL 16, so this host script builds a
# pinned, SHA-256-verified release tarball (the pin lives in the script).
PGVECTOR_SCRIPT = REPO_ROOT / "scripts" / "postgres" / "pgvector.sh"
PGVECTOR_REMOTE = f"{REMOTE_STAGE_DIR}/postgres/pgvector.sh"
# psycopg (v3) is installed into the Backend venv so RulesDBClient/VectorDBClient
# can use PostgreSQL; pinned to match backend/requirements.txt.
PSYCOPG_SPEC = "psycopg[binary]==3.3.9"
PSYCOPG_POOL_SPEC = "psycopg-pool==3.3.3"

TOTAL_STEPS = 16

# ---------------------------------------------------------------------------
# Timeouts (seconds). Every SSM command, wait loop and CloudFormation waiter uses one
# of these, and each is further capped by the whole-deploy deadline (--deadline-min,
# DEFAULT_DEADLINE_MIN). SendCommand gets the same value as its delivery timeout and
# as executionTimeout, so a command never keeps running on a host after the deploy
# stopped waiting for it.
# ---------------------------------------------------------------------------
DEFAULT_DEADLINE_MIN = 90
TIMEOUTS = {
    "ssm_registration": 600,       # a host's SSM agent reports Online
    "file_delivery": 300,          # download + verify + install of one file
    "short_command": 120,          # env-file edits, restarts, one-line checks
    "stack_create": 2700,          # CloudFormation create (or update) to *_COMPLETE
    "stack_delete": 1800,          # delete of a rolled-back stack before a retry
    "stack_settle": 1800,          # a rollback in progress finishes
    "instance_running": 600,       # the launched VL instance reaches 'running'
    "app_install": 1200,           # app release + venv build + restart (step 7)
    "luks_volume": 900,            # format/open/mount a LUKS volume (Vault answers)
    "middleware_install": 600,     # inference auth middleware install.sh
    "middleware_verify": 600,      # /health through the middleware, all attempts
    "gliner_deps": 1200,           # torch CPU + gliner + onnxruntime wheels
    "gliner_runtime": 1200,        # model download + ONNX export + comparison
    "ocr_setup": 1200,             # paddle wheels + OCR weights
    "detection_verify": 600,       # step 11b, all attempts
    "ocr_verify": 600,             # step 11c, all attempts
    # Step 12, VL host. The image and the weights come over the NAT instance.
    "vl_prepare": 600,             # other model server removal + dnf install docker
    "vllm_image_pull": 1800,       # vLLM CPU image, about 1.7 GB compressed
    "vl_weights": 2700,            # Gemma 4 E2B BF16, about 10.3 GB
    "embedding_weights": 600,      # nomic-embed-text-v1.5, about 0.6 GB
    "vl_ready": 1500,              # both servers load their weights and answer /health
    "vl_smoke": 600,               # picture classification + embedding via the middleware
    "postgres_install": 900,       # dnf + pgvector build
    "db_command": 300,             # role, database, schema, Vault database engine
    "vault_install": 900,
    "vault_command": 300,          # init, configure, configure-jwt
    "keycloak_install": 1200,
    "keycloak_command": 600,       # start, realm
    "health": 180,                 # step 14, all attempts
}


# ---------------------------------------------------------------------------
# Colored output
# ---------------------------------------------------------------------------
class Color:
    _enabled = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
    RED = "\033[31m" if _enabled else ""
    GREEN = "\033[32m" if _enabled else ""
    YELLOW = "\033[33m" if _enabled else ""
    BLUE = "\033[34m" if _enabled else ""
    BOLD = "\033[1m" if _enabled else ""
    DIM = "\033[2m" if _enabled else ""
    RESET = "\033[0m" if _enabled else ""


def info(msg: str) -> None:
    print(f"{Color.BLUE}[INFO]{Color.RESET}  {msg}")


def ok(msg: str) -> None:
    print(f"{Color.GREEN}{Color.BOLD}[ OK ]{Color.RESET}  {msg}")


def warn(msg: str) -> None:
    print(f"{Color.YELLOW}[WARN]{Color.RESET}  {msg}", file=sys.stderr)


def err(msg: str) -> None:
    print(f"{Color.RED}{Color.BOLD}[FAIL]{Color.RESET}  {msg}", file=sys.stderr)


class StepError(Exception):
    """Raised by a step on failure. Carries a human-readable remediation hint."""

    def __init__(self, message: str, suggestion: str | None = None):
        super().__init__(message)
        self.suggestion = suggestion


# Whole-deploy deadline (set in main from --deadline-min) and the per-step timings
# printed in the final summary.
DEADLINE: deadlines.Deadline = deadlines.UNBOUNDED
STEP_CLOCK = deadlines.StepClock()
# The step currently running, named in the failure summary.
CURRENT_STEP: dict = {"index": None, "title": None}


class DeadlineReached(StepError):
    """The whole-deploy deadline (--deadline-min) was reached."""


def bounded(what: str, timeout: float = 3600.0) -> float:
    """``timeout`` capped by the time left before the deploy deadline.

    Raises DeadlineReached (naming ``what``) once the deadline has passed.
    """
    try:
        return DEADLINE.bound(timeout, what)
    except deadlines.DeadlineExceeded as exc:
        raise DeadlineReached(
            str(exc),
            "Re-run deploy.py: every step converges from wherever the last run "
            "stopped. Pass a larger --deadline-min if a step needs longer.",
        ) from exc


class Step:
    """Context manager that prints a numbered header with its start time, times the
    body, and reports PASS/FAIL. On exception it prints FAIL + timing and re-raises.
    Every step is recorded in STEP_CLOCK for the final duration summary."""

    def __init__(self, index: int | str, title: str):
        self.index = index
        self.title = title
        self.record = None

    def __enter__(self):
        self.record = STEP_CLOCK.start(self.index, self.title)
        CURRENT_STEP.update(index=self.index, title=self.title)
        print(
            f"\n{Color.BOLD}==> [{self.index}/{TOTAL_STEPS}] {self.title}{Color.RESET}"
            f"  {Color.DIM}(started {self.record.started.strftime('%H:%M:%S')}){Color.RESET}"
        )
        try:
            bounded("starting this step")
        except DeadlineReached:
            STEP_CLOCK.finish(self.record, "FAILED")
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        elapsed = STEP_CLOCK.finish(self.record, "ok" if exc_type is None else "FAILED")
        took = deadlines.format_duration(elapsed)
        if exc_type is None:
            ok(f"{self.title} {Color.DIM}({took}){Color.RESET}")
        else:
            err(f"{self.title} — failed after {took}")
        return False  # never suppress


# ---------------------------------------------------------------------------
# Deployment state (persisted for undeploy.py)
# ---------------------------------------------------------------------------
state: dict = {
    "schema": 1,
    "stack_name": DEFAULT_STACK_NAME,
    "region": None,
    "profile": None,
    "environment": "dev",
    "certificate_arn": None,
    "certificate_managed": False,  # True only if this script imported it
    # Regional bucket that holds the CloudFormation template during a stack operation.
    "template_bucket": None,
    "template_bucket_created": False,
    # The stack's deploy-artifacts S3 directory bucket in the Local Zone (an output).
    "artifacts_bucket": None,
    "template_key": None,
    "outputs": {},
    "documents_bucket": None,
    "cognito_user_pool_id": None,
    "test_user": TEST_USER_EMAIL,
    # Inference tier. The GLiNER host is a stack resource (torn down with the
    # stack); the Gemma-VL host is standalone and recorded here so undeploy.py can
    # terminate it. No credential is ever stored in this file.
    "pii_detection_instance_id": None,
    "vl_instance_id": None,
    "vl_instance_name": None,
    "vl_instance_launched": False,
    "inference_auth_deployed": False,
    # Vault DB tier (PostgreSQL; credentials from Vault). No credential is ever
    # stored here.
    "vault_instance_id": None,
    "postgres_deployed": False,
    "backend_db_wired": False,
    "db_name": DB_NAME,
    "db_endpoint": None,  # "<vault-private-ip>:5432"
    "started_at": None,
    "updated_at": None,
}


def save_state() -> None:
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    try:
        # 0700 parent + 0600 file: the state file names live instance ids, bucket
        # names and endpoints, so keep it readable only by the operator.
        STATE_FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(state, indent=2, default=str))
        STATE_FILE.chmod(0o600)
    except OSError as exc:
        warn(f"Could not write state file {STATE_FILE}: {exc}")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def get_output(outputs: dict, key: str, default: str = "") -> str:
    return outputs.get(key, default) or default


def stack_status(cfn, stack_name: str) -> str | None:
    """Return the stack status, or None if the stack does not exist."""
    try:
        resp = cfn.describe_stacks(StackName=stack_name)
        return resp["Stacks"][0]["StackStatus"]
    except ClientError as exc:
        if "does not exist" in str(exc):
            return None
        raise


def recent_failure_events(cfn, stack_name: str, limit: int = 8) -> str:
    """Collect the most recent *_FAILED resource events for diagnostics."""
    try:
        events = cfn.describe_stack_events(StackName=stack_name)["StackEvents"]
    except ClientError:
        return ""
    lines = []
    for ev in events:
        if str(ev.get("ResourceStatus", "")).endswith("_FAILED"):
            reason = ev.get("ResourceStatusReason", "")
            lines.append(
                f"    - {ev.get('LogicalResourceId')} "
                f"({ev.get('ResourceType')}): {reason}"
            )
        if len(lines) >= limit:
            break
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Step 1 — self-signed ACM certificate
# ---------------------------------------------------------------------------
def _self_signed_cert_cryptography() -> tuple[bytes, bytes] | None:
    """Generate a throwaway self-signed cert with the `cryptography` lib."""
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
    except ImportError:
        return None
    import datetime as _dt

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, CERT_CN)])
    now = _dt.datetime.now(_dt.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - _dt.timedelta(minutes=5))
        .not_valid_after(now + _dt.timedelta(days=CERT_VALID_DAYS))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(CERT_CN)]), critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_pem = cert.public_bytes(serialization.Encoding.PEM)
    key_pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    )
    return cert_pem, key_pem


def _certificate_needs_renewal(cert: dict, now: datetime | None = None) -> bool:
    """True when an imported certificate has fewer than CERT_RENEW_DAYS left (or no end date)."""
    not_after = cert.get("NotAfter")
    if not isinstance(not_after, datetime):
        return True
    now = now or datetime.now(timezone.utc)
    if not_after.tzinfo is None:
        not_after = not_after.replace(tzinfo=timezone.utc)
    return (not_after - now).total_seconds() < CERT_RENEW_DAYS * 86400


def _new_certificate_material() -> tuple[bytes, bytes]:
    material = _self_signed_cert_cryptography()
    if material is None:
        raise StepError(
            "Could not generate a self-signed certificate.",
            "Install the 'cryptography' package (pip install -r scripts/requirements-dev.txt), "
            "or pass an existing cert with --certificate-arn.",
        )
    return material


def ensure_certificate(session, args) -> None:
    acm = session.client("acm")

    # 1) Explicit ARN provided → use it, do not manage/delete it.
    if args.certificate_arn:
        state["certificate_arn"] = args.certificate_arn
        state["certificate_managed"] = False
        info(f"Using provided certificate: {args.certificate_arn}")
        return

    # 2) Reuse a previously imported cert if it still exists in ACM; re-import fresh
    #    material into the same ARN when it is close to its end date.
    prior = state.get("certificate_arn")
    if prior:
        try:
            cert = acm.describe_certificate(CertificateArn=prior)["Certificate"]
        except ClientError:
            info("Previously recorded certificate no longer exists; importing a new one.")
        else:
            state["certificate_managed"] = True
            if not _certificate_needs_renewal(cert):
                info(f"Reusing previously imported certificate: {prior}")
                return
            cert_pem, key_pem = _new_certificate_material()
            try:
                acm.import_certificate(CertificateArn=prior,
                                       Certificate=cert_pem, PrivateKey=key_pem)
            except ClientError as exc:
                raise StepError(f"ACM re-import failed: {exc}",
                                "Verify the credentials have acm:ImportCertificate.") from exc
            info(f"Renewed the self-signed certificate in place ({CERT_VALID_DAYS} days): {prior}")
            return

    # 3) Generate + import a fresh self-signed cert.
    cert_pem, key_pem = _new_certificate_material()
    try:
        # Tagged with the stack so scripts/inventory.py can find it after undeploy.
        resp = acm.import_certificate(
            Certificate=cert_pem, PrivateKey=key_pem,
            Tags=[{"Key": stack_names.STACK_TAG, "Value": args.stack_name}])
    except ClientError as exc:
        raise StepError(f"ACM import failed: {exc}",
                        "Verify the credentials have acm:ImportCertificate.") from exc
    arn = resp["CertificateArn"]
    state["certificate_arn"] = arn
    state["certificate_managed"] = True
    info(f"Imported self-signed certificate: {arn}")
    info("(Test only; browsers will warn. undeploy.py will delete it.)")


# ---------------------------------------------------------------------------
# Step 2 — template bucket; deploy artifacts (directory bucket, after step 6)
# ---------------------------------------------------------------------------
# The stack's artifacts directory bucket (set after step 6) and the regional bucket
# that holds the template only while a stack operation runs (step 2).
ARTIFACTS: artifacts.ArtifactStore | None = None
TEMPLATE_STORE: artifacts.ArtifactStore | None = None
# The app archive, built once per run (uploaded in step 6, installed in step 7).
APP_ARCHIVE: bytes | None = None


def template_bucket_policy(bucket: str, partition: str = "aws") -> dict:
    """The template bucket's policy: every request must use TLS."""
    arn = f"arn:{partition}:s3:::{bucket}"
    return {
        "Version": "2012-10-17",
        "Statement": [{
            "Sid": TEMPLATE_TLS_SID,
            "Effect": "Deny",
            "Principal": "*",
            "Action": "s3:*",
            "Resource": [arn, f"{arn}/*"],
            "Condition": {"Bool": {"aws:SecureTransport": "false"}},
        }],
    }


TEMPLATE_TLS_SID = "DenyInsecureTransport"
TEMPLATE_PUBLIC_ACCESS_BLOCK = {
    "BlockPublicAcls": True,
    "IgnorePublicAcls": True,
    "BlockPublicPolicy": True,
    "RestrictPublicBuckets": True,
}
TEMPLATE_ENCRYPTION = {
    "Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"},
               "BucketKeyEnabled": False}],
}


def harden_template_bucket(s3, bucket: str) -> None:
    """Make the template bucket private, TLS-only and SSE-S3 encrypted.

    Runs on every deploy, so a bucket created earlier (or passed with
    --template-bucket) converges too. A policy the bucket already has is kept; only
    the TLS statement is added when the policy lacks it.
    """
    s3.put_public_access_block(Bucket=bucket,
                               PublicAccessBlockConfiguration=TEMPLATE_PUBLIC_ACCESS_BLOCK)
    s3.put_bucket_encryption(Bucket=bucket,
                             ServerSideEncryptionConfiguration=TEMPLATE_ENCRYPTION)
    wanted = template_bucket_policy(bucket)
    try:
        current = json.loads(s3.get_bucket_policy(Bucket=bucket)["Policy"])
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") != "NoSuchBucketPolicy":
            raise
        current = None
    if current is None:
        policy = wanted
    elif any(st.get("Sid") == TEMPLATE_TLS_SID for st in current.get("Statement", [])):
        return
    else:
        policy = dict(current)
        policy["Statement"] = list(current.get("Statement", [])) + wanted["Statement"]
    s3.put_bucket_policy(Bucket=bucket, Policy=json.dumps(policy))


def ensure_template_bucket(session, args) -> str:
    """Step 2: the regional bucket that holds the CloudFormation template.

    CloudFormation reads TemplateURL from "an Amazon S3 bucket"; the API reference
    does not say a directory bucket is accepted
    (https://docs.aws.amazon.com/AWSCloudFormation/latest/APIReference/API_CreateStack.html),
    and TemplateBody is limited to 51,200 bytes. So the template alone goes to a
    general-purpose bucket in the Region (private, TLS-only, SSE-S3), and only while a
    stack operation runs: step 4 deletes the object when the operation ends. The
    template holds no secret and no customer data. A bucket this run creates is
    tagged with the stack, so undeploy.py and scripts/inventory.py can find it.
    """
    global TEMPLATE_STORE
    s3 = session.client("s3")
    region = args.region
    account_id = session.client("sts").get_caller_identity()["Account"]
    bucket = (getattr(args, "template_bucket", None)
              or inventory.default_template_bucket(account_id, region))
    state["template_bucket"] = bucket

    exists = False
    try:
        s3.head_bucket(Bucket=bucket)
        exists = True
        info(f"Reusing the template bucket: {bucket}")
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in ("403", "Forbidden"):
            raise StepError(
                f"Template bucket name '{bucket}' exists but is not accessible.",
                "Pass a different bucket with --template-bucket.",
            ) from exc
        if code not in ("404", "NoSuchBucket", "NotFound"):
            raise StepError(f"Could not read the template bucket {bucket}: {exc}") from exc

    if not exists:
        create_kwargs = {"Bucket": bucket}
        if region != "us-east-1":
            create_kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
        try:
            s3.create_bucket(**create_kwargs)
            state["template_bucket_created"] = True
            info(f"Created the template bucket: {bucket}")
            s3.put_bucket_tagging(Bucket=bucket, Tagging={"TagSet": [
                {"Key": stack_names.STACK_TAG, "Value": args.stack_name}]})
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code != "BucketAlreadyOwnedByYou":
                raise StepError(f"Could not create the template bucket: {exc}",
                                "Pass --template-bucket with a globally unique name.") from exc
            info(f"Template bucket already owned by you: {bucket}")

    try:
        harden_template_bucket(s3, bucket)
    except ClientError as exc:
        raise StepError(
            f"Could not make the template bucket {bucket} private, TLS-only and "
            f"encrypted: {exc}",
            "The deploy credentials need s3:PutBucketPublicAccessBlock, "
            "s3:PutEncryptionConfiguration and s3:PutBucketPolicy on that bucket.",
        ) from exc
    ok(f"Template bucket {bucket}: public access blocked, TLS-only policy, SSE-S3.")
    TEMPLATE_STORE = artifacts.ArtifactStore(s3, bucket, args.stack_name, region)
    try:
        removed = TEMPLATE_STORE.prune_other_runs()
    except ClientError as exc:
        raise StepError(f"Could not remove earlier templates under "
                        f"s3://{bucket}/{TEMPLATE_STORE.stack_prefix}: {exc}") from exc
    if removed:
        info(f"Removed {removed} template object(s) left by earlier runs.")
    return bucket


def remove_template_object() -> None:
    """Delete this run's template object (step 4 calls this when the stack operation
    ends, success or failure). Best effort: a failure is reported, and the next
    deploy or undeploy.py removes the object."""
    key = state.get("template_key")
    if not key or TEMPLATE_STORE is None:
        return
    try:
        TEMPLATE_STORE.delete_object(key)
        info(f"Template object removed from s3://{TEMPLATE_STORE.bucket}/{key}.")
        state["template_key"] = None
    except ClientError as exc:
        warn(f"Could not remove the template object s3://{TEMPLATE_STORE.bucket}/{key}: "
             f"{exc}. The next deploy or undeploy.py removes it.")


def prepare_artifacts(session, args, outputs: dict) -> None:
    """Step 6, once the stack exists: this run's prefix in the stack's artifacts
    directory bucket. Earlier runs' prefixes are removed, and the app archive is
    uploaded; every other file is uploaded when it is first delivered, always after
    this point (ssm_put_file refuses to run before it)."""
    global ARTIFACTS, APP_ARCHIVE
    bucket = get_output(outputs, "ArtifactsBucketName")
    if not bucket or not artifacts.is_directory_bucket(bucket):
        raise StepError("No ArtifactsBucketName stack output (an S3 directory bucket).",
                        "Update the stack with this template (step 4).")
    state["artifacts_bucket"] = bucket
    ARTIFACTS = artifacts.ArtifactStore(session.client("s3"), bucket, args.stack_name,
                                        args.region)
    state["artifacts_run_prefix"] = ARTIFACTS.run_prefix
    try:
        removed = ARTIFACTS.prune_other_runs()
        if not args.skip_app_deploy:
            APP_ARCHIVE = _build_app_tarball()
            ARTIFACTS.artifact(f"{APP_STAGE}/app.tgz", APP_ARCHIVE, "0600",
                               name="app archive")
    except ClientError as exc:
        raise StepError(f"Could not use the artifacts bucket {bucket}: {exc}",
                        "The deploy credentials need s3express:CreateSession (ReadWrite) "
                        "on it; its bucket policy allows this account's principals.") from exc
    except artifacts.ArtifactError as exc:
        raise StepError(f"Could not upload the app archive: {exc}") from exc
    info(f"This run's artifacts go to s3://{bucket}/{ARTIFACTS.run_prefix}"
         + (f" ({removed} object(s) of earlier runs removed)." if removed else "."))


# ---------------------------------------------------------------------------
# Step 3 — upload template
# ---------------------------------------------------------------------------
def upload_template(session, args, bucket: str) -> str:
    if not TEMPLATE_FILE.is_file():
        raise StepError(f"Template not found: {TEMPLATE_FILE}",
                        "Run this script from the repository (scripts/ dir).")
    if TEMPLATE_STORE is None:
        raise StepError("The template bucket was not set up (step 2).")
    try:
        key = TEMPLATE_STORE.put_object("pii-firewall-stack.yaml", TEMPLATE_FILE.read_bytes(),
                                        "application/x-yaml")
    except ClientError as exc:
        raise StepError(f"Template upload failed: {exc}") from exc
    state["template_key"] = key
    # Path-style URL works as a CFN TemplateURL in all regions.
    url = f"https://s3.{args.region}.amazonaws.com/{bucket}/{key}"
    info(f"Uploaded template → s3://{bucket}/{key} (removed again after step 4)")
    return url


# ---------------------------------------------------------------------------
# Steps 4 & 5 — deploy stack and wait
# ---------------------------------------------------------------------------
# Instance-type capacity fallback. When CloudFormation fails to create an EC2
# instance because the requested type has no capacity in the target AZ
# (InsufficientInstanceCapacity or a similar EC2 capacity/availability error),
# _create_stack_with_fallback deletes the rolled-back stack and recreates it with
# the next candidate type. Each chain bumps SIZE first (same family, next size up)
# and THEN moves to a different family at a comparable size.
INSTANCE_FALLBACK_CHAIN: dict[str, list[str]] = {
    "c7i.large": ["c7i.xlarge", "m7i.large", "m7i.xlarge", "r7i.large"],
    "c7i.xlarge": ["c7i.2xlarge", "m7i.xlarge", "m7i.2xlarge", "r7i.xlarge"],
    "c7i.2xlarge": ["c7i.4xlarge", "m7i.2xlarge", "m7i.4xlarge", "r7i.2xlarge"],
    "m7i.large": ["m7i.xlarge", "m7i.2xlarge", "r7i.large", "r7i.xlarge"],
    "m7i.xlarge": ["m7i.2xlarge", "m7i.4xlarge", "r7i.xlarge", "r7i.2xlarge"],
    "m7i.2xlarge": ["m7i.4xlarge", "r7i.2xlarge", "r7i.4xlarge"],
    "m7i.4xlarge": ["m7i.8xlarge", "r7i.4xlarge", "m7i.2xlarge"],
}

# Map each EC2 instance *logical id* in the template to the stack *parameter* that
# sets its instance type, and that parameter's template default (the type used on
# the first create, since deploy.py does not otherwise override instance types).
# Keep these in sync with infra/pii-firewall-stack.yaml.
INSTANCE_PARAM_BY_RESOURCE: dict[str, str] = {
    "BackendInstance": "BackendInstanceType",
    "PIIDetectionInstance": "PIIDetectionInstanceType",
    "VaultInstance": "VaultInstanceType",
    "NatInstance": "NatInstanceType",
    # IdentityProvider=keycloak only.
    "KeycloakInstance": "KeycloakInstanceType",
}
TEMPLATE_DEFAULT_INSTANCE_TYPES: dict[str, str] = {
    "BackendInstanceType": "c7i.large",
    "PIIDetectionInstanceType": "c7i.2xlarge",
    "VaultInstanceType": "m7i.large",
    # The NAT instance only forwards outbound 443, so this is the smallest type
    # the Istanbul Local Zone offers rather than a sizing decision: that zone has
    # only the c7i/m7i/r7i families, so there is no t3.micro to fall back to.
    "NatInstanceType": "c7i.large",
    "KeycloakInstanceType": "m7i.large",
}

# Number of fallback recreations attempted after the first create fails.
MAX_INSTANCE_FALLBACK_RETRIES = 3

# Case-insensitive substrings that mark an EC2 capacity / availability failure.
_CAPACITY_ERROR_MARKERS = (
    "insufficientinstancecapacity",
    "insufficient instance capacity",
    "insufficient capacity",
    "do not have sufficient",
    "not have sufficient",
    "capacity is currently unavailable",
)

# Matches an EC2 instance-type token in a failure reason (e.g. m7i.xlarge,
# c7i.2xlarge, r7i.4xlarge).
_INSTANCE_TYPE_RE = re.compile(
    r"\b([a-z]+\d+[a-z]*\.(?:nano|micro|small|medium|large|metal|\d*xlarge))\b"
)
# Prefer the AZ named in "...you requested (eu-central-1a)"; fall back to the
# first AZ-shaped token anywhere in the reason.
_AZ_REQUESTED_RE = re.compile(r"requested\s*\(\s*([a-z0-9-]+)\s*\)", re.IGNORECASE)
_AZ_RE = re.compile(r"\b([a-z]{2}-[a-z]+-\d+(?:-[a-z0-9]+)*[a-z])\b")


def _stack_parameters(args, instance_overrides: dict[str, str] | None = None) -> list[dict]:
    """Build the CloudFormation parameter list. ``instance_overrides`` maps a stack
    instance-type parameter (e.g. BackendInstanceType) to a value that overrides the
    template default — set by the capacity-fallback retry loop."""
    parameters = [
        {"ParameterKey": "Environment", "ParameterValue": args.environment},
        {"ParameterKey": "CertificateArn", "ParameterValue": state["certificate_arn"]},
        # Always sent explicitly: an update without the flag keeps "cognito", the
        # template default and the value of every stack created before this choice.
        {"ParameterKey": "IdentityProvider", "ParameterValue": idp_mode(args)},
        # Always sent explicitly, so a run without --no-bedrock-source-vpce restores
        # the enforced default even after a fallback deploy.
        {"ParameterKey": "EnforceBedrockSourceVpce",
         "ParameterValue": "false" if getattr(args, "no_bedrock_source_vpce", False)
         else "true"},
    ]
    # Set by step 4 (resolve_allowed_cidr) on every run, so an update follows the
    # address of the machine that runs it unless --allowed-cidr names a range.
    allowed = getattr(args, "allowed_cidr", None)
    if allowed:
        parameters.append({"ParameterKey": "AllowedIngressCidr", "ParameterValue": allowed})

    for param, value in (instance_overrides or {}).items():
        parameters.append({"ParameterKey": param, "ParameterValue": value})
    return parameters


def _next_fallback_type(origin_type: str, tried: set[str]) -> str | None:
    """Return the next untried instance type in ``origin_type``'s fallback chain,
    or None if the chain is unknown / exhausted."""
    for candidate in INSTANCE_FALLBACK_CHAIN.get(origin_type, []):
        if candidate not in tried:
            return candidate
    return None


def _capacity_failure_event(
    cfn, stack_name: str
) -> tuple[str, str | None, str | None] | None:
    """Scan stack events for the most recent EC2 *capacity* failure. Returns
    (logical_id, failed_instance_type, availability_zone), with the type/AZ best
    effort (None if not parseable). Returns None if no capacity-related EC2
    instance failure is present."""
    try:
        events = cfn.describe_stack_events(StackName=stack_name)["StackEvents"]
    except ClientError:
        return None
    for ev in events:  # events are newest-first
        if not str(ev.get("ResourceStatus", "")).endswith("_FAILED"):
            continue
        if ev.get("ResourceType") != "AWS::EC2::Instance":
            continue
        reason = ev.get("ResourceStatusReason", "") or ""
        low = reason.lower()
        if not any(marker in low for marker in _CAPACITY_ERROR_MARKERS):
            continue
        type_match = _INSTANCE_TYPE_RE.search(reason)
        az_match = _AZ_REQUESTED_RE.search(reason) or _AZ_RE.search(reason)
        return (
            ev.get("LogicalResourceId", ""),
            type_match.group(1) if type_match else None,
            az_match.group(1) if az_match else None,
        )
    return None


def _wait_until_settled(cfn, stack_name: str,
                        timeout: int = TIMEOUTS["stack_settle"]) -> str | None:
    """Poll until the stack leaves any *_IN_PROGRESS state (e.g. ROLLBACK_IN_PROGRESS
    finishes) so it can be safely deleted. Returns the settled status (or None if the
    stack is deleted). Fails after ``timeout`` (capped by the deploy deadline)."""
    what = f"stack {stack_name} to leave *_IN_PROGRESS"
    deadline = time.monotonic() + bounded(what, timeout)
    while time.monotonic() < deadline:
        st = stack_status(cfn, stack_name)
        if st is None or not st.endswith("_IN_PROGRESS"):
            return st
        time.sleep(15)
    raise StepError(f"Timed out after {timeout}s waiting for {what}.")


# Where step 4 reads the public IPv4 address of the machine that runs the deploy; the
# ALB accepts HTTPS only from that address (/32) unless --allowed-cidr names a range.
PUBLIC_IP_URL = "https://checkip.amazonaws.com/"
PUBLIC_IP_TIMEOUT_S = 10


def _validated_cidr(value: str) -> str:
    """``value`` as a strict IPv4 network (host bits zero), else StepError."""
    try:
        net = ipaddress.ip_network(value.strip(), strict=True)
    except ValueError:
        raise StepError(f"--allowed-cidr {value!r} is not an IPv4 network in CIDR form.",
                        "Use a network address such as 203.0.113.0/24 or 203.0.113.7/32.")
    if net.version != 4:
        raise StepError(f"--allowed-cidr {value!r} is not IPv4; the ALB rule takes IPv4 only.")
    return str(net)


def public_ipv4() -> str:
    """The public IPv4 address of this machine as seen from AWS, else StepError."""
    import requests

    hint = "Pass --allowed-cidr with the address range that should reach the ALB."
    try:
        resp = requests.get(PUBLIC_IP_URL, timeout=PUBLIC_IP_TIMEOUT_S)
    except requests.RequestException:
        raise StepError(f"Could not read this machine's public IPv4 address from {PUBLIC_IP_URL}.",
                        hint)
    if resp.status_code != 200:
        raise StepError(f"{PUBLIC_IP_URL} answered HTTP {resp.status_code}.", hint)
    try:
        ip = ipaddress.IPv4Address(resp.text.strip())
    except ValueError:
        raise StepError(f"{PUBLIC_IP_URL} did not return an IPv4 address.", hint)
    if not ip.is_global:
        raise StepError(f"{PUBLIC_IP_URL} returned a non-public address.", hint)
    return str(ip)


# After the stack step, this machine must be able to open a TCP connection to the
# ALB on 443; a fresh ALB name can take a minute or two to resolve and accept.
ALB_REACH_TIMEOUT_S = 180
ALB_REACH_INTERVAL_S = 5
ALB_CONNECT_TIMEOUT_S = 5


def _tcp_reachable(host: str, port: int = 443) -> bool:
    """True when a TCP connection to ``host``:``port`` opens."""
    try:
        with socket.create_connection((host, port), timeout=ALB_CONNECT_TIMEOUT_S):
            return True
    except OSError:
        return False


def check_alb_reachable(alb_dns: str, allowed_cidr: str, probe=_tcp_reachable,
                        sleep=time.sleep, clock=time.monotonic) -> None:
    """StepError unless this machine reaches the ALB on 443 within ALB_REACH_TIMEOUT_S.

    The ALB accepts HTTPS only from AllowedIngressCidr. On a network whose public
    address differs per destination (some VPNs), the address read in step 4 is not the
    one the ALB sees, and every later check from this machine would time out."""
    if not alb_dns:
        raise StepError("The stack has no AlbDnsName output.")
    deadline = clock() + bounded("ALB reachability", ALB_REACH_TIMEOUT_S)
    while True:
        if probe(alb_dns):
            info(f"This machine reaches the ALB on 443 (ingress {allowed_cidr}).")
            return
        if clock() >= deadline:
            raise StepError(
                f"This machine cannot reach the ALB on 443 within {ALB_REACH_TIMEOUT_S} s; "
                f"the ALB accepts HTTPS only from {allowed_cidr}.",
                "The public address the ALB sees is probably different from the one "
                "read in step 4 (for example behind a VPN). Deploy from a network with "
                "one public address, or pass --allowed-cidr with the range to allow.")
        sleep(ALB_REACH_INTERVAL_S)


def resolve_allowed_cidr(args) -> str:
    """The AllowedIngressCidr for this run: --allowed-cidr when given, else this
    machine's public IPv4 address as a /32."""
    given = getattr(args, "allowed_cidr", None)
    if given:
        return _validated_cidr(given)
    return f"{public_ipv4()}/32"


def deploy_stack(session, args, template_url: str) -> None:
    """Create or update the stack; the template object is deleted from the template
    bucket as soon as the operation ends, on success and on failure."""
    try:
        _deploy_stack(session, args, template_url)
    finally:
        remove_template_object()


def _deploy_stack(session, args, template_url: str) -> None:
    cfn = session.client("cloudformation")

    status = stack_status(cfn, args.stack_name)

    # A stack stuck in ROLLBACK_COMPLETE / REVIEW_IN_PROGRESS cannot be updated;
    # it must be deleted and recreated.
    if status in ("ROLLBACK_COMPLETE", "REVIEW_IN_PROGRESS"):
        warn(f"Stack is in {status}; deleting it before recreating.")
        cfn.delete_stack(StackName=args.stack_name)
        _wait(cfn, "stack_delete_complete", args.stack_name)
        status = None

    if status is None:
        # Fresh create: attempt with the template's default instance types and, on
        # an EC2 capacity error, retry with the fallback chain (delete + recreate).
        _create_stack_with_fallback(cfn, args, template_url)
        return

    # Existing stack → in-place update (no instance-type fallback: capacity errors
    # here would trigger an update rollback, not a create rollback, and instance
    # replacement on update is uncommon; a fresh deploy exercises the fallback).
    check_identity_provider_switch(cfn, args)
    parameters = _stack_parameters(args)
    common = dict(
        TemplateURL=template_url,
        Parameters=parameters,
        Capabilities=["CAPABILITY_IAM"],
    )
    # One-time migration off the standalone data volumes: unmount them
    # first, so the detach in the update's cleanup phase cannot hang on a busy volume.
    closed = close_legacy_data_volumes(session, args.stack_name)
    info(f"Stack exists ({status}); updating ...")
    try:
        try:
            cfn.update_stack(StackName=args.stack_name, **common)
        except ClientError as exc:
            if "No updates are to be performed" in str(exc):
                info("No stack changes to apply.")
                reopen_legacy_data_volumes(session, closed)
                return
            raise StepError(f"update_stack failed: {exc}") from exc
        _wait(cfn, "stack_update_complete", args.stack_name)
    except (StepError, ClientError, WaiterError):
        # The update rolled back: the old hosts and their volumes are still in use.
        reopen_legacy_data_volumes(session, closed)
        raise
    ok("Stack updated.")


# Standalone data-volume attachments of older templates, and the instance
# each one attaches to. A host replacement failed live with them ("vol-... is already
# attached to an instance"): CloudFormation creates the replacement attachment before
# deleting the old one. The data volume is now part of each instance.
LEGACY_DATA_ATTACHMENTS = {
    "BackendDataVolumeAttachment": "BackendInstance",
    "VaultDataVolumeAttachment": "VaultInstance",
    "KeycloakDataVolumeAttachment": "KeycloakInstance",
}
_CLOSE_DATA_VOLUMES_CMDS = [
    "set -e",
    "for name in data pgsql; do",
    '  if [ -f "/etc/pii-firewall/luks/$name.conf" ]; then',
    # Stopping the unlock unit stops the service that Requires= it (the app or
    # PostgreSQL), then its ExecStop unmounts and closes the mapping. No key needed.
    '    systemctl stop "pii-firewall-luks@$name.service" || true',
    '    /usr/local/sbin/pii-firewall-luks close "$name" || true',
    "  fi",
    "done",
    "for m in /var/lib/pii-firewall /var/lib/pgsql; do",
    '  if findmnt -n -o SOURCE "$m" 2>/dev/null | grep -q "/dev/mapper/piifw-"; then',
    '    echo "STILL_MOUNTED=$m"; exit 1',
    "  fi",
    "done",
    "for d in /dev/mapper/piifw-*; do",
    '  if [ -e "$d" ]; then echo "STILL_OPEN=$d"; exit 1; fi',
    "done",
    "echo LUKS_CLOSED_FOR_MIGRATION",
]
_REOPEN_DATA_VOLUMES_CMDS = [
    "for name in data pgsql; do",
    '  if [ -f "/etc/pii-firewall/luks/$name.conf" ]; then',
    '    systemctl start "pii-firewall-luks@$name.service" || true',
    "  fi",
    "done",
    f"systemctl start {BACKEND_SERVICE} 2>/dev/null || true",
    "systemctl start postgresql.service 2>/dev/null || true",
    "systemctl start keycloak.service 2>/dev/null || true",
    "echo LUKS_REOPENED",
]


def close_legacy_data_volumes(session, stack_name: str) -> list[str]:
    """Before the update that REMOVES the old Volume/VolumeAttachment resources,
    unmount and close the LUKS volumes on the hosts that still have them.

    In that update CloudFormation deletes each old attachment in its cleanup phase,
    i.e. it detaches the volume from the OLD instance (which is terminated right
    after). The AWS::EC2::VolumeAttachment docs require the volume to be unmounted
    first, or it is "stuck in the busy state while it is trying to detach". So the
    data volumes are closed here, and the update is refused if that fails. The data
    on them is discarded by this update anyway (accepted). Returns the instance ids
    that were closed (reopened if the update does not go through).
    """
    cfn = session.client("cloudformation")
    try:
        resources = []
        for page in cfn.get_paginator("list_stack_resources").paginate(StackName=stack_name):
            resources += page.get("StackResourceSummaries", [])
    except ClientError as exc:
        raise StepError(f"Cannot list the stack's resources before the update: {exc}") from exc
    by_logical = {r.get("LogicalResourceId"): r for r in resources
                  if not str(r.get("ResourceStatus", "")).startswith("DELETE")}
    hosts = []
    for attachment, instance in LEGACY_DATA_ATTACHMENTS.items():
        if attachment in by_logical and instance in by_logical:
            hosts.append((instance, by_logical[instance].get("PhysicalResourceId")))
    if not hosts:
        return []
    warn("This update removes the standalone data volumes: each host gets "
         "its own data volume instead. Closing the old LUKS volumes on "
         f"{', '.join(f'{n} {i}' for n, i in hosts)} first, so CloudFormation can detach "
         "them cleanly. Their data (PostgreSQL, Backend work files) is DISCARDED, and "
         "the services on those hosts stop until the new hosts are configured.")
    ssm = session.client("ssm")
    closed = []
    for name, instance_id in hosts:
        wait_for_ssm(ssm, instance_id)
        status, out, serr = ssm_run(ssm, instance_id, _CLOSE_DATA_VOLUMES_CMDS, timeout=300,
                                    comment="pii-fw-luks-close-migration")
        if status != "Success" or "LUKS_CLOSED_FOR_MIGRATION" not in (out or ""):
            reopen_legacy_data_volumes(session, closed)
            raise StepError(
                f"Could not unmount the data volume on {name} {instance_id} ({status}).\n"
                f"{serr or out}",
                "The update would hang detaching a mounted volume. On that host: "
                "systemctl stop pii-firewall-luks@<name>.service, check `findmnt`, "
                "then re-run the deploy.",
            )
        closed.append(instance_id)
        ok(f"Data volume closed on {name} {instance_id}.")
    return closed


def reopen_legacy_data_volumes(session, instance_ids: list[str]) -> None:
    """Best effort, after an update that did not happen: reopen and restart."""
    if not instance_ids:
        return
    ssm = session.client("ssm")
    for instance_id in instance_ids:
        try:
            ssm_run(ssm, instance_id, _REOPEN_DATA_VOLUMES_CMDS, timeout=600,
                    comment="pii-fw-luks-reopen")
            info(f"Reopened the data volume and restarted the services on {instance_id}.")
        # Best effort (the caller raises its own StepError next): the SSM API
        # (ClientError, BotoCoreError) and the deploy deadline (DeadlineReached).
        except (ClientError, BotoCoreError, StepError) as exc:
            warn(f"Could not reopen the data volume on {instance_id}: {exc}. Reboot the "
                 "host or run: systemctl start pii-firewall-luks@<name>.service")


def deployed_identity_provider(cfn, stack_name: str) -> str:
    """The IdentityProvider the existing stack was deployed with. A stack created
    before the parameter existed is a Cognito stack."""
    try:
        stack = cfn.describe_stacks(StackName=stack_name)["Stacks"][0]
    except (ClientError, IndexError, KeyError):
        return IDP_COGNITO
    for param in stack.get("Parameters", []) or []:
        if param.get("ParameterKey") == "IdentityProvider":
            return param.get("ParameterValue") or IDP_COGNITO
    return IDP_COGNITO


def check_identity_provider_switch(cfn, args) -> None:
    """Refuse to switch an existing stack's identity provider unless asked to.

    Switching deletes the other provider's resources through the template
    conditions: cognito -> keycloak deletes the user pool (every Cognito user, and
    with it the test user) and creates the Keycloak host; keycloak -> cognito
    terminates the Keycloak host and its LUKS data volume. Every browser session is
    invalidated (the issuer changes), and the Backend instance is stopped and started
    because its UserData placeholders change. The rest of the deploy re-points every
    host at the new issuer, so the deploy does work - but it is destructive, so it
    needs --allow-identity-provider-switch.
    """
    current = deployed_identity_provider(cfn, args.stack_name)
    wanted = idp_mode(args)
    if current == wanted:
        return
    if not getattr(args, "allow_identity_provider_switch", False):
        raise StepError(
            f"Stack {args.stack_name} uses IdentityProvider={current}; this run asks for "
            f"{wanted}. Switching deletes the {current} users and sessions "
            f"({'the Cognito user pool' if current == IDP_COGNITO else 'the Keycloak host and its data volume'}) "
            "and stops/starts the Backend instance.",
            f"Re-run with --identity-provider {current} to keep it, or add "
            "--allow-identity-provider-switch to switch (see README, 'Identity provider').",
        )
    warn(f"Switching IdentityProvider {current} -> {wanted} on {args.stack_name}: the "
         f"{current} users and every session are deleted; the Backend instance restarts.")
    state["identity_provider_switched_from"] = current


def _create_stack_with_fallback(cfn, args, template_url: str) -> None:
    """Create the stack, retrying with progressively larger / alternative instance
    types when creation rolls back due to an EC2 capacity error. The rolled-back
    stack is deleted between attempts (CloudFormation cannot recreate over a
    ROLLBACK_COMPLETE stack). Gives up after MAX_INSTANCE_FALLBACK_RETRIES retries or
    once a failing parameter's fallback chain is exhausted."""
    overrides: dict[str, str] = {}          # param -> current override value
    origin_type: dict[str, str] = {}        # param -> first-attempted (anchor) type
    tried_types: dict[str, set[str]] = {}   # param -> types already attempted
    attempt = 0

    while True:
        attempt += 1
        common = dict(
            TemplateURL=template_url,
            Parameters=_stack_parameters(args, overrides),
            Capabilities=["CAPABILITY_IAM"],
        )
        if overrides:
            summary = ", ".join(f"{k}={v}" for k, v in sorted(overrides.items()))
            info(f"Creating stack {args.stack_name} "
                 f"(attempt {attempt}; instance-type overrides: {summary}) ...")
        else:
            info(f"Creating stack {args.stack_name} ...")

        cfn.create_stack(StackName=args.stack_name, **common)
        try:
            _wait(cfn, "stack_create_complete", args.stack_name)
        except StepError:
            cap = _capacity_failure_event(cfn, args.stack_name)
            if cap is None:
                # Not a capacity problem — surface the original (detailed) error.
                raise
            logical_id, failed_type, az = cap
            param = INSTANCE_PARAM_BY_RESOURCE.get(logical_id)
            if param is None:
                # Capacity failure on an instance we don't know how to remap.
                raise

            # Type that just failed: prefer the one named in the event, else the
            # current override, else the parameter's template default.
            failed_type = (
                failed_type
                or overrides.get(param)
                or TEMPLATE_DEFAULT_INSTANCE_TYPES.get(param, "")
            )
            origin_type.setdefault(param, failed_type)
            tried = tried_types.setdefault(param, set())
            if failed_type:
                tried.add(failed_type)

            az_label = az or "the requested AZ"
            next_type = _next_fallback_type(origin_type[param], tried)

            if attempt > MAX_INSTANCE_FALLBACK_RETRIES:
                raise StepError(
                    f"Instance-type capacity fallback exhausted after "
                    f"{MAX_INSTANCE_FALLBACK_RETRIES} retries "
                    f"({param} last tried {failed_type or 'unknown'} in {az_label}).",
                    "Try a different AZ/region, request an EC2 capacity/quota "
                    "increase, or extend INSTANCE_FALLBACK_CHAIN in deploy.py.",
                )
            if next_type is None:
                raise StepError(
                    f"No remaining instance-type fallbacks for {param}: the chain for "
                    f"{origin_type[param] or 'the requested type'} is exhausted "
                    f"(tried {', '.join(sorted(tried)) or 'none'}).",
                    "Try a different AZ/region or extend INSTANCE_FALLBACK_CHAIN "
                    "in deploy.py.",
                )

            warn(f"Instance type {failed_type or 'requested'} unavailable in AZ "
                 f"{az_label}. Trying fallback {next_type} ...")

            # CloudFormation cannot recreate over the ROLLBACK_COMPLETE stack; wait
            # for any in-flight rollback to finish, then delete it (to DELETE_COMPLETE)
            # before recreating with the new instance type.
            _wait_until_settled(cfn, args.stack_name)
            info(f"Deleting the rolled-back stack {args.stack_name} before retry ...")
            cfn.delete_stack(StackName=args.stack_name)
            _wait(cfn, "stack_delete_complete", args.stack_name)

            overrides[param] = next_type
            tried.add(next_type)
            continue  # recreate with the fallback instance type

        ok("Stack created.")
        return


def _wait(cfn, waiter_name: str, stack_name: str) -> None:
    """Wait on a CFN waiter, at most TIMEOUTS["stack_delete"] for a delete and
    TIMEOUTS["stack_create"] otherwise, capped by the deploy deadline."""
    timeout = TIMEOUTS["stack_delete" if "delete" in waiter_name else "stack_create"]
    what = f"{waiter_name.replace('_', ' ')} of {stack_name}"
    limit = bounded(what, timeout)
    info(f"Waiting for {waiter_name.replace('_', ' ')} (at most "
         f"{deadlines.format_duration(limit)}; this can take 15-30 min) ...")
    waiter = cfn.get_waiter(waiter_name)
    try:
        waiter.wait(StackName=stack_name, WaiterConfig=deadlines.waiter_config(limit, 15))
    except WaiterError as exc:
        details = recent_failure_events(cfn, stack_name)
        msg = f"Stack did not reach the expected state: {exc}"
        if details:
            msg += "\n  Recent failure events:\n" + details
        raise StepError(
            msg,
            "Inspect the stack events in the CloudFormation console. If the stack "
            "is in ROLLBACK_COMPLETE, re-run deploy.py (it will recreate it) or run "
            "undeploy.py to clean up.",
        ) from exc


# ---------------------------------------------------------------------------
# Step 6 — outputs
# ---------------------------------------------------------------------------
def fetch_outputs(session, args) -> dict:
    cfn = session.client("cloudformation")
    resp = cfn.describe_stacks(StackName=args.stack_name)
    outputs = {
        o["OutputKey"]: o["OutputValue"]
        for o in resp["Stacks"][0].get("Outputs", [])
    }
    state["outputs"] = outputs
    state["documents_bucket"] = outputs.get("DocumentsBucketName")
    state["cognito_user_pool_id"] = outputs.get("CognitoUserPoolId")

    for k in (
        "AppUrl", "AlbDnsName", "CognitoUserPoolId",
        "DocumentsBucketName", "BackendInstanceId",
    ):
        info(f"  {k:<22} {outputs.get(k, '<none>')}")
    return outputs


# ---------------------------------------------------------------------------
# SSM helpers
# ---------------------------------------------------------------------------
def wait_for_ssm(ssm, instance_id: str, timeout: int = TIMEOUTS["ssm_registration"]) -> None:
    info(f"Waiting for {instance_id} to register with SSM ...")
    deadline = time.monotonic() + bounded(f"{instance_id} to register with SSM", timeout)
    while time.monotonic() < deadline:
        try:
            resp = ssm.describe_instance_information(
                Filters=[{"Key": "InstanceIds", "Values": [instance_id]}]
            )
            infos = resp.get("InstanceInformationList", [])
            if infos and infos[0].get("PingStatus") == "Online":
                info(f"{instance_id} is Online in SSM.")
                return
        except ClientError:
            pass
        time.sleep(15)
    raise StepError(
        f"{instance_id} did not come Online in SSM within {timeout}s.",
        "Confirm the instance is running and its role includes "
        "AmazonSSMManagedInstanceCore, and that SSM VPC endpoints (or NAT) are reachable.",
    )


_SSM_DONE = ("Success", "Failed", "Cancelled", "TimedOut", "Cancelling",
             "DeliveryTimedOut", "ExecutionTimedOut", "Undeliverable", "Terminated")
SSM_POLL_GRACE_S = 60


def ssm_run(ssm, instance_id: str, commands: list[str], timeout: int,
            comment: str = "pii-firewall-deploy") -> tuple[str, str, str]:
    """Run a shell script (list of lines) on an instance; poll to completion.
    Returns (status, stdout, stderr).

    ``timeout`` (required; capped by the deploy deadline) is the command's
    executionTimeout AND its SendCommand delivery timeout. If the command has not
    finished ``timeout`` + SSM_POLL_GRACE_S seconds after it was sent, it is
    cancelled on the host and ("TimedOut", "", <what and where>) is returned.
    """
    what = f"SSM command {comment!r} on {instance_id}"
    limit = int(bounded(what, timeout))
    resp = ssm.send_command(
        InstanceIds=[instance_id],
        DocumentName="AWS-RunShellScript",
        Comment=comment[:100],
        Parameters={"commands": commands, "executionTimeout": [str(limit)]},
        TimeoutSeconds=max(30, limit),
    )
    command_id = resp["Command"]["CommandId"]
    started = time.monotonic()
    deadline = started + limit + SSM_POLL_GRACE_S
    while time.monotonic() < deadline:
        # Short polls first (most commands take seconds), then every 5 s.
        time.sleep(2 if time.monotonic() - started < 30 else 5)
        try:
            inv = ssm.get_command_invocation(
                CommandId=command_id, InstanceId=instance_id
            )
        except ClientError as exc:
            if "InvocationDoesNotExist" in str(exc):
                continue
            raise
        status = inv["Status"]
        if status in _SSM_DONE:
            if status not in ("Success", "Failed", "Cancelled"):
                status = "TimedOut"
            return status, inv.get("StandardOutputContent", ""), inv.get("StandardErrorContent", "")
    try:
        ssm.cancel_command(CommandId=command_id, InstanceIds=[instance_id])
    except ClientError:
        pass
    return ("TimedOut", "",
            f"timed out after {limit}s waiting for {what} (command {command_id} cancelled)")


# ---------------------------------------------------------------------------
# Step 7 — deploy full app to Backend via SSM (tar + base64 + send-command)
# ---------------------------------------------------------------------------
# Top-level modules under backend/ that the app packages import directly. These
# are NOT inside any of the package directories below, so they have to be listed:
# the tarball adds directories, and a module left off this list simply never
# reaches the host. rulesdb/vectordb/sessionsdb all do ``import db_connection`` at
# module scope, so omitting it does not degrade the DB path - it stops the
# orchestrator importing at all.
BACKEND_TOP_LEVEL_MODULES = (
    # Supplies a fresh Cognito M2M token as the libpq password per connection.
    "db_connection.py",
    # Keeps exception text and tracebacks out of the server logs.
    "log_safety.py",
    # Only used by the optional co-located LiteLLM proxy, but it belongs next to
    # litellm_config.yaml on the host rather than being fetched separately.
    "litellm_m2m_hook.py",
)


def _build_app_tarball() -> bytes:
    """tar.gz of the app packages (orchestrator + redactor + config + rulesdb +
    vectordb), each added relative to backend/ so they extract as siblings under
    BACKEND_APP_DIR — e.g. /opt/pii-firewall/backend/orchestrator/app.py. The app
    puts BACKEND_APP_DIR on sys.path, so ``import orchestrator``, ``import rulesdb``,
    ``import vectordb`` and ``import db_connection`` all resolve regardless of the
    launch CWD."""
    if not SRC_DIR.is_dir():
        raise StepError(f"Source directory not found: {SRC_DIR}")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for pkg in ("orchestrator", "redactor", "config", "rulesdb", "vectordb", "sessionsdb"):
            pkg_dir = SRC_DIR / pkg
            if pkg_dir.is_dir():
                tar.add(str(pkg_dir), arcname=pkg)
        for module in BACKEND_TOP_LEVEL_MODULES:
            module_path = SRC_DIR / module
            if not module_path.is_file():
                raise StepError(
                    f"Missing backend module {module_path}, which the app imports.",
                    "It is listed in BACKEND_TOP_LEVEL_MODULES; either restore the "
                    "file or remove it from that list.",
                )
            tar.add(str(module_path), arcname=module)
        # Ship the Use Cases sample PDFs so the backend can serve them same-origin
        # at GET /use-cases/samples/<name>. arcname "static/samples" extracts to
        # <BACKEND_APP_DIR>/static/samples, which orchestrator/app.py resolves.
        samples_dir = REPO_ROOT / "static" / "samples"
        if samples_dir.is_dir():
            tar.add(str(samples_dir), arcname="static/samples")
        # Architecture diagram for the architecture view (GET /architecture): served
        # SAME-ORIGIN by the backend at /architecture-diagram.png, so it ships in the
        # tarball as static/architecture_diagram.png (see orchestrator/app.py).
        arch_diagram = REPO_ROOT / "docs" / "pii-firewall-architecture.png"
        if arch_diagram.is_file():
            tar.add(str(arch_diagram), arcname="static/architecture_diagram.png")
    return buf.getvalue()


def _backend_retire_local_secrets_cmds() -> list[str]:
    """Shell lines that run ON the Backend: delete a host-local HMAC key file and
    every secret-bearing env line.

    The tokenization key is read from HashiCorp Vault; a second copy on the Backend's
    disk would defeat that. No secret value appears here.
    """
    retired = ";".join(f"/^{name}=/d" for name in BACKEND_RETIRED_SECRET_VARS)
    return [
        f"ENVF={_shq(BACKEND_ENV_FILE)}",
        f"OLDKEY={_shq(RETIRED_BACKEND_HMAC_KEY_FILE)}",
        'if [ -e "$OLDKEY" ]; then shred -u "$OLDKEY" 2>/dev/null || rm -f "$OLDKEY"; '
        'echo OLD_HMAC_KEY_FILE=removed; fi',
        'touch "$ENVF"',
        'chmod 600 "$ENVF"',
        'chown root:root "$ENVF"',
        f"sed -i '{retired}' \"$ENVF\"",
    ]


# Step 7 installs each app version into its own directory and each requirements set
# into its own venv, then switches two symlinks: BACKEND_APP_DIR -> releases/<id> and
# BACKEND_VENV -> venvs/<id>. Both ids are content hashes, so a re-run with the same
# code reuses them. A release or venv counts only once its completion marker exists.
BACKEND_ROOT = "/opt/pii-firewall"
BACKEND_RELEASES = f"{BACKEND_ROOT}/releases"
BACKEND_VENVS = f"{BACKEND_ROOT}/venvs"
APP_STAGE = f"{REMOTE_STAGE_DIR}/pfdeploy"
# Releases and venvs kept besides the current one (for a manual rollback).
KEEP_PREVIOUS_RELEASES = 1
# Written by the admin console (Layer 3 prompt history); carried into a new release.
APP_RUNTIME_FILES = ("config/system_prompt_history.json",)
APP_HEALTH_WAIT_S = 90


def _venv_inputs(requirements: bytes) -> bytes:
    """What the Backend venv is built from (its id is a hash of this)."""
    return requirements + f"\n{PSYCOPG_SPEC}\n{PSYCOPG_POOL_SPEC}\n".encode()


def _app_install_cmds(app_sha: str, req_sha: str, venv_id: str) -> list[str]:
    """Shell lines that install a verified app archive ON the Backend atomically.

    1. Re-check both staged files against their SHA-256 (they were verified on
       delivery; this guards the gap between the two commands).
    2. Extract into releases/.<id>.tmp, check it holds the app, rename it to
       releases/<id> (skipped when that release is already complete).
    3. Build venvs/<id> from requirements.txt + psycopg (skipped when complete).
    4. Only then switch the two symlinks (rename of a new link over the old one) and
       restart. If /health does not answer within APP_HEALTH_WAIT_S, switch back to
       the previous release and venv, restart that, and fail.
    A failure before step 4 leaves the running version untouched.
    """
    rel = app_sha[:16]
    carry = " ".join(_shq(f) for f in APP_RUNTIME_FILES)
    return [
        "set -euo pipefail",
        f"STAGE={_shq(APP_STAGE)}",
        f"RELEASES={_shq(BACKEND_RELEASES)}",
        f"VENVS={_shq(BACKEND_VENVS)}",
        f"APP_LINK={_shq(BACKEND_APP_DIR)}",
        f"VENV_LINK={_shq(BACKEND_VENV)}",
        f"REL={_shq(rel)}",
        f"VID={_shq(venv_id)}",
        f"SERVICE={_shq(BACKEND_SERVICE)}",
        # -- 1. verify what is about to be used ----------------------------------
        "verify() {",
        '  if ! printf \'%s  %s\\n\' "$2" "$1" | sha256sum -c --status; then',
        '    rm -f "$1"; echo "ARTIFACT_REJECTED name=$(basename "$1") reason=sha256"; exit 1',
        "  fi",
        "}",
        f'verify "$STAGE/app.tgz" {_shq(app_sha)}',
        f'verify "$STAGE/requirements.txt" {_shq(req_sha)}',
        'install -d -m 0755 "$RELEASES" "$VENVS"',
        # -- 2. the release directory ---------------------------------------------
        'if [ ! -f "$RELEASES/$REL/.piifw-release-ok" ]; then',
        '  TMP="$RELEASES/.$REL.tmp"',
        '  rm -rf "$TMP" && install -d -m 0755 "$TMP"',
        '  tar xzf "$STAGE/app.tgz" -C "$TMP" --no-same-owner',
        '  test -f "$TMP/orchestrator/app.py" || { echo "APP_ARCHIVE_INCOMPLETE"; exit 1; }',
        f'  printf \'%s\\n\' {_shq(app_sha)} > "$TMP/.piifw-release-ok"',
        '  rm -rf "${RELEASES:?}/$REL" && mv -T "$TMP" "$RELEASES/$REL"',
        "fi",
        # Files the running app wrote into its own directory move with it.
        f'for f in {carry}; do',
        '  if [ -f "$APP_LINK/$f" ] && [ ! -e "$RELEASES/$REL/$f" ]; then',
        '    cp -p "$APP_LINK/$f" "$RELEASES/$REL/$f"',
        "  fi",
        "done",
        # -- 3. the venv (venvs are not relocatable: built at their final path and
        #       used only once the marker exists) -----------------------------------
        "command -v python3.12 >/dev/null 2>&1 || dnf install -y -q python3.12 python3.12-pip",
        'if [ ! -f "$VENVS/$VID/.piifw-venv-ok" ]; then',
        '  rm -rf "${VENVS:?}/$VID"',
        '  python3.12 -m venv "$VENVS/$VID"',
        '  "$VENVS/$VID/bin/pip" install -q --upgrade pip',
        '  "$VENVS/$VID/bin/pip" install -q -r "$STAGE/requirements.txt"',
        f'  "$VENVS/$VID/bin/pip" install -q {_shq(PSYCOPG_SPEC)} {_shq(PSYCOPG_POOL_SPEC)}',
        '  touch "$VENVS/$VID/.piifw-venv-ok"',
        "fi",
        *_backend_retire_ocr_cmds(),
        # Secret-bearing env lines and a host-local key file go BEFORE the
        # restart. The app reads its tokenization key from Vault (6b wrote
        # VAULT_ADDR/VAULT_CACERT) and refuses to start without it.
        *_backend_retire_local_secrets_cmds(),
        # -- 4. switch, restart, roll back on failure -------------------------------
        'PREV_APP="$(readlink "$APP_LINK" 2>/dev/null || true)"',
        'PREV_VENV="$(readlink "$VENV_LINK" 2>/dev/null || true)"',
        "switch_link() {",
        # A directory left by the instance bootstrap is moved aside once.
        '  if [ -e "$1" ] && [ ! -L "$1" ]; then rm -rf "$1.bootstrap"; mv -T "$1" "$1.bootstrap"; fi',
        '  ln -sfn "$2" "$1.piifw-new" && mv -Tf "$1.piifw-new" "$1"',
        "}",
        'switch_link "$APP_LINK" "$RELEASES/$REL"',
        'switch_link "$VENV_LINK" "$VENVS/$VID"',
        "systemctl daemon-reload",
        'systemctl restart "$SERVICE" || true',
        "healthy() {",
        f"  for _ in $(seq 1 {APP_HEALTH_WAIT_S // 3}); do",
        "    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then",
        "      return 0",
        "    fi",
        "    sleep 3",
        "  done",
        "  return 1",
        "}",
        "if ! healthy; then",
        '  if [ -n "$PREV_APP" ] && [ -n "$PREV_VENV" ]; then',
        '    switch_link "$APP_LINK" "$PREV_APP"',
        '    switch_link "$VENV_LINK" "$PREV_VENV"',
        '    systemctl restart "$SERVICE" || true',
        '    echo "APP_ROLLED_BACK to=$(basename "$PREV_APP")"',
        "  fi",
        '  echo "APP_UNHEALTHY release=$REL"',
        '  journalctl -u "$SERVICE" --no-pager -n 30 | sed "s/^/    /" || true',
        "  exit 1",
        "fi",
        # -- prune: keep the current and KEEP_PREVIOUS_RELEASES earlier ones ---------
        "prune() {",
        '  local dir="$1" keep="$2" current n=0',
        '  current="$(basename "$(readlink "$3")")"',
        '  for d in $(ls -1t "$dir"); do',
        '    [ "$d" = "$current" ] && continue',
        "    n=$((n + 1))",
        '    if [ "$n" -gt "$keep" ]; then rm -rf "${dir:?}/$d"; fi',
        "  done",
        "}",
        f'prune "$RELEASES" {KEEP_PREVIOUS_RELEASES} "$APP_LINK"',
        f'prune "$VENVS" {KEEP_PREVIOUS_RELEASES} "$VENV_LINK"',
        'rm -rf "$APP_LINK.bootstrap" "$VENV_LINK.bootstrap"',
        'echo "APP_RELEASE=$REL VENV=$VID"',
        'systemctl is-active "$SERVICE"',
    ]


def deploy_app(session, args, backend_id: str) -> None:
    """Step 7: ship the app archive (verified) and install it atomically.

    See :func:`_app_install_cmds`: the new release and venv are complete before the
    service is switched to them, and an unhealthy start switches back.
    """
    if not backend_id or backend_id == "None":
        raise StepError("No Backend instance id in stack outputs.")
    ssm = session.client("ssm")
    wait_for_ssm(ssm, backend_id)

    tarball = APP_ARCHIVE if APP_ARCHIVE is not None else _build_app_tarball()
    requirements = REQUIREMENTS_FILE.read_bytes() if REQUIREMENTS_FILE.is_file() else b""
    app_sha = hashlib.sha256(tarball).hexdigest()
    req_sha = hashlib.sha256(requirements).hexdigest()
    venv_id = hashlib.sha256(_venv_inputs(requirements)).hexdigest()[:16]
    info(f"Packaged app: {len(tarball) / 1024:.0f} KiB tar.gz (sha256 {app_sha[:12]}), "
         f"release {app_sha[:16]}, venv {venv_id}.")
    ssm_put_file(ssm, backend_id, f"{APP_STAGE}/app.tgz", tarball, "0600",
                 comment="pii-firewall-app-archive")
    ssm_put_file(ssm, backend_id, f"{APP_STAGE}/requirements.txt", requirements, "0644",
                 comment="pii-firewall-app-requirements")

    # No OCR engine is installed here: PaddleOCR runs on the PII-Detection host and the
    # app calls it over HTTP (redactor/remote_ocr.py). backend/requirements.txt carries
    # no torch, paddle or EasyOCR; a venv built from it has none, and
    # _backend_retire_ocr_cmds removes them (and their weight caches) from a venv that
    # has them. The release venv is built with "pip install -q -r requirements.txt".
    info("Installing the release and its venv, then switching the service to them "
         "(a new venv takes a few minutes) ...")
    status, out, serr = ssm_run(ssm, backend_id,
                                _app_install_cmds(app_sha, req_sha, venv_id),
                                timeout=TIMEOUTS["app_install"],
                                comment="pii-firewall-app-install")
    for line in (out or "").strip().splitlines()[-4:]:
        print(f"    {line}")
    text = out or ""
    if status != "Success" or "APP_RELEASE=" not in text:
        rolled = next((ln for ln in text.splitlines() if ln.startswith("APP_ROLLED_BACK")), "")
        raise StepError(
            f"App deploy did not finish cleanly ({status}).\n{serr or out}",
            ("The Backend was switched back to the previous release "
             f"({rolled.split('=', 1)[-1]}); " if rolled else
             "The previous release (if any) is still the one in use; ")
            + f"inspect: journalctl -u {BACKEND_SERVICE} --no-pager -n 50",
        )
    state["backend_release"] = app_sha[:16]
    state["backend_venv"] = venv_id
    if "BACKEND_OCR_RETIRED=1" in text:
        ok("Removed OCR engines and their weight caches from the Backend "
           "(OCR runs on the PII-Detection host).")


def _backend_retire_ocr_cmds() -> list[str]:
    """Shell lines that run ON the Backend: uninstall OCR engines found in the venv and
    delete their weight caches. A no-op when there are none."""
    packages = " ".join(_shq(p) for p in BACKEND_RETIRED_OCR_PACKAGES)
    caches = " ".join(_shq(c) for c in BACKEND_RETIRED_OCR_CACHES)
    return [
        f"if {BACKEND_VENV}/bin/pip show -q paddleocr >/dev/null 2>&1 || "
        f"{BACKEND_VENV}/bin/pip show -q easyocr >/dev/null 2>&1; then "
        f"{BACKEND_VENV}/bin/pip uninstall -y -q {packages} >/dev/null 2>&1 || true; "
        f"rm -rf {caches}; echo BACKEND_OCR_RETIRED=1; fi",
    ]


# ---------------------------------------------------------------------------
# Inference tier helpers (Steps 8-11)
# ---------------------------------------------------------------------------
def _shq(value) -> str:
    """POSIX-safe single-quote for interpolating a value into a shell command
    (prevents word-splitting / injection when the value is a secret or user input)."""
    return "'" + str(value).replace("'", "'\"'\"'") + "'"


# ---------------------------------------------------------------------------
# Secrets: none of them pass through this machine or through SSM
# ---------------------------------------------------------------------------
# Every secret the stack needs is created or fetched ON the host that uses it:
#
#   Backend  HMAC key            read from Vault at startup into memory only (the
#                                old host file is deleted:
#                                _backend_retire_local_secrets_cmds())
#            LUKS key            read from Vault at boot by scripts/luks/luks_key.py
#                                and piped into cryptsetup; never on disk
#            Cognito client      fetched at app startup with DescribeUserPoolClient
#            secrets             under BackendRole, held in memory only
#                                (backend/orchestrator/cognito_secrets.py)
#            M2M access tokens   minted by the Backend itself, including for the
#                                deploy-time checks in scripts/backend-checks/
#   Vault    DB credentials      issued per request by Vault's database secrets
#                                engine; Vault's own PostgreSQL password is
#                                generated on the host and rotated by Vault
#                                (scripts/vault/vault-setup.sh configure-database)
#            TLS CA + keys       issued by scripts/vault/tls.sh on every deploy; the
#                                CA private key is deleted after signing
#            Vault unseal key,   generated by `vault operator init` ON the host
#            root token          (scripts/vault/vault-setup.sh); unseal key root
#                                0600, root token revoked after configuration
#            HMAC + LUKS keys    generated on the host straight into Vault
#                                (create-only, never overwritten)
#            AppRole secret id   loopback-only, for the host's own LUKS unlock
#
# The only values that travel from this machine through SSM are public: instance
# IPs, client IDs, URLs, file contents of code and scripts, and the Vault host's CA
# CERTIFICATE (read back from SSM output and forwarded to the Backend).
# tests/unit/test_deploy_no_secrets_in_ssm.py enforces this.
DB_TLS_DIR = "/etc/pii-firewall/tls"
DB_TLS_CA = f"{DB_TLS_DIR}/ca.crt"
DB_TLS_PG_CERT = f"{DB_TLS_DIR}/pg.crt"
DB_TLS_PG_KEY = f"{DB_TLS_DIR}/pg.key"
BACKEND_DB_CA = f"{DB_TLS_DIR}/db-ca.crt"
TLS_SCRIPT = REPO_ROOT / "scripts" / "vault" / "tls.sh"
TLS_REMOTE = f"{REMOTE_STAGE_DIR}/vault/tls.sh"
_CA_BEGIN = "PIIFW_CA_CERT_BEGIN"
_CA_END = "PIIFW_CA_CERT_END"


def _extract_ca_certificate(output: str) -> bytes:
    """The PEM CA certificate printed by ``tls.sh tls``, or a StepError.

    Only a single CERTIFICATE block is accepted; anything that looks like key
    material makes this fail rather than be forwarded.
    """
    text = output or ""
    if _CA_BEGIN not in text or _CA_END not in text:
        raise StepError("The Vault host did not print its CA certificate.")
    block = text.split(_CA_BEGIN, 1)[1].split(_CA_END, 1)[0].strip()
    if "PRIVATE KEY" in block:
        raise StepError("Refusing to forward Vault TLS output that contains key material.")
    if (block.count("-----BEGIN CERTIFICATE-----") != 1
            or not block.startswith("-----BEGIN CERTIFICATE-----")
            or not block.endswith("-----END CERTIFICATE-----")):
        raise StepError("The Vault host's CA output is not exactly one PEM certificate.")
    return (block + "\n").encode("ascii")


def ssm_put_file(ssm, instance_id: str, remote_path: str, data: bytes,
                 mode: str = "0644", comment: str = "pii-firewall-put",
                 inline: bool = False) -> None:
    """Deliver one file to an instance, verified and installed atomically.

    The bytes go to the stack's artifacts directory bucket (scripts/artifacts.py) and one SSM
    command fetches them with the instance role, checks size and SHA-256 against the
    values computed here, and renames a verified temporary copy over
    ``remote_path`` (scripts/host/artifact_install.py). A file that does not match is
    deleted on the host and this raises StepError; ``remote_path`` keeps its previous
    content. ``inline=True`` sends a small file inside the command instead of through
    S3 (same checks), for content that must not be stored in S3.
    """
    if ARTIFACTS is None:
        raise StepError("No artifacts bucket for this run (step 2 did not run).")
    label = f"{os.path.basename(remote_path)} -> {instance_id}"
    try:
        art = ARTIFACTS.artifact(remote_path, data, mode, name=remote_path, inline=inline)
    except artifacts.ArtifactError as exc:
        raise StepError(f"Cannot deliver {label}: {exc}") from exc
    except ClientError as exc:
        raise StepError(f"Uploading {label} to the artifacts bucket failed: {exc}") from exc
    cmd = artifacts.install_command([art], bucket=ARTIFACTS.bucket, region=ARTIFACTS.region,
                                    stage_dir=REMOTE_STAGE_DIR)
    status, out, serr = ssm_run(ssm, instance_id, cmd, timeout=TIMEOUTS["file_delivery"],
                                comment=f"{comment}-put")
    if status != "Success" or "ARTIFACTS_OK" not in (out or ""):
        reason = next((ln for ln in (out or "").splitlines()
                       if ln.startswith(("ARTIFACT_REJECTED", "ARTIFACT_FETCH_FAILED",
                                         "ARTIFACT_INSTALL_FAILED"))), "")
        raise StepError(
            f"Delivering {remote_path} to {instance_id} failed ({status}). "
            f"{reason or (serr or out or '').strip()[-400:]}",
            f"{remote_path} on {instance_id} keeps its previous content (files are "
            "installed only after their SHA-256 matches). Check that the instance role "
            f"may open a ReadOnly session on {ARTIFACTS.bucket} (deploy-artifacts-read "
            "policy), that the host reaches it through the s3express gateway endpoint, "
            "and re-run the deploy.",
        )


def _model_systemd_unit(description: str, env_file: str, working_dir: str,
                        exec_start: str) -> str:
    """Render a minimal, hardened systemd unit for a localhost-bound model server.

    ``exec_start`` is the full ExecStart command line. systemd parses it directly
    (it is NOT run through a shell), so pass an absolute binary followed by args.
    """
    return (
        "[Unit]\n"
        f"Description={description}\n"
        "After=network-online.target\n"
        "Wants=network-online.target\n"
        "StartLimitIntervalSec=300\n"
        "StartLimitBurst=5\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"EnvironmentFile={env_file}\n"
        f"WorkingDirectory={working_dir}\n"
        f"ExecStart={exec_start}\n"
        "Restart=on-failure\n"
        "RestartSec=10\n"
        # Model load (esp. Gemma weight download) can be slow; do not time out start.
        "TimeoutStartSec=0\n"
        "NoNewPrivileges=yes\n"
        "PrivateTmp=yes\n"
        # Per-unit accounting: step 11c reports measured memory and CPU per service.
        "CPUAccounting=yes\n"
        "MemoryAccounting=yes\n\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
    )


def install_auth_middleware(session, args, instance_id: str, *, app_dir: str,
                            inference_unit: str, outputs: dict, m2m_client_id: str,
                            label: str, keycloak: dict | None = None,
                            oidc_ca: bytes | None = None, routes: str = "",
                            m2m_only_paths: str = "") -> None:
    """Ship backend/auth_middleware.py + scripts/inference-auth/install.sh to an inference
    host and run the installer. The installer writes /etc/pii-firewall-auth.env,
    builds a venv (pyjwt+cryptography), creates pii-firewall-auth.service on :8000,
    flips the model unit to 127.0.0.1:8001 (if it already exists), and verifies that
    unauthenticated requests are rejected (302/401).

    ``routes`` / ``m2m_only_paths`` become UPSTREAM_ROUTES / M2M_ONLY_PATHS: on the
    PII-Detection host ``/ocr`` goes to the OCR service on 127.0.0.1:8002 and accepts
    only the Backend's M2M token (scope pii-firewall/inference); on the VL host
    ``/v1/embeddings`` goes to the embedding server on 127.0.0.1:8003 (VL_UPSTREAM_ROUTES).
    The VL host passes no ``inference_unit``: its vLLM units bind 127.0.0.1 as written
    by step 12."""
    if not AUTH_MIDDLEWARE_SRC.is_file():
        raise StepError(f"Missing auth middleware source: {AUTH_MIDDLEWARE_SRC}")
    if not INSTALL_SCRIPT.is_file():
        raise StepError(f"Missing installer: {INSTALL_SCRIPT}")

    ssm = session.client("ssm")
    wait_for_ssm(ssm, instance_id)

    info(f"[{label}] uploading auth middleware + installer to {instance_id} ...")
    ssm_put_file(ssm, instance_id, f"{REMOTE_STAGE_DIR}/inference-auth/auth_middleware.py",
                 AUTH_MIDDLEWARE_SRC.read_bytes(), "0644", comment="pii-fw-mw")
    ssm_put_file(ssm, instance_id, f"{REMOTE_STAGE_DIR}/inference-auth/log_safety.py",
                 LOG_SAFETY_SRC.read_bytes(), "0644", comment="pii-fw-mw-log")
    ssm_put_file(ssm, instance_id, f"{REMOTE_STAGE_DIR}/inference-auth/install.sh",
                 INSTALL_SCRIPT.read_bytes(), "0755", comment="pii-fw-installer")

    region = args.region
    pool = get_output(outputs, "CognitoUserPoolId")
    client = get_output(outputs, "CognitoUserPoolClientId")
    domain = get_output(outputs, "CognitoDomain")
    if keycloak is not None:
        # Keycloak mode: the middleware verifies against the realm JWKS on Keycloak's
        # private address, which presents a certificate from this deploy's CA.
        if not oidc_ca:
            raise StepError("No deploy CA certificate to verify Keycloak's JWKS with.")
        ssm_put_file(ssm, instance_id, INFERENCE_OIDC_CA, oidc_ca, "0644",
                     comment="pii-fw-oidc-ca")
        idp_exports = _keycloak_oidc_exports(keycloak, INFERENCE_OIDC_CA)
    elif not (pool and client and domain):
        raise StepError(
            "Missing Cognito outputs (UserPoolId/ClientId/Domain) needed for the middleware."
        )
    else:
        idp_exports = [
            f"export COGNITO_REGION={_shq(region)}",
            f"export COGNITO_USER_POOL_ID={_shq(pool)}",
            f"export COGNITO_CLIENT_ID={_shq(client)}",
            f"export COGNITO_DOMAIN={_shq(domain)}",
            # Public identifier, not a credential: the host uses it to pin the
            # client_id claim of a token it has already verified against the JWKS.
            f"export COGNITO_M2M_CLIENT_ID={_shq(m2m_client_id)}",
        ]
    if not m2m_client_id:
        raise StepError(
            "No Cognito M2M client id (stack output CognitoM2MClientId).",
            "The middleware pins a service token's client_id to it; without it the "
            "Backend cannot call this inference host at all.",
        )

    cmds = [
        "set -e",
        f"export APP_DIR={_shq(app_dir)}",
        f"export LISTEN_PORT={INFERENCE_LISTEN_PORT}",
        f"export BACKEND_PORT={INFERENCE_BACKEND_PORT}",
        *idp_exports,
        f"export INFERENCE_UNIT={_shq(inference_unit)}",
        f"export UPSTREAM_ROUTES={_shq(routes)}",
        f"export M2M_ONLY_PATHS={_shq(m2m_only_paths)}",
        f"export MIDDLEWARE_SRC={REMOTE_STAGE_DIR}/inference-auth/auth_middleware.py",
        f"bash {REMOTE_STAGE_DIR}/inference-auth/install.sh",
    ]
    info(f"[{label}] running install.sh (middleware -> :{INFERENCE_LISTEN_PORT}, "
         f"model -> 127.0.0.1:{INFERENCE_BACKEND_PORT}) ...")
    status, out, serr = ssm_run(ssm, instance_id, cmds,
                                timeout=TIMEOUTS["middleware_install"],
                                comment=f"pii-fw-auth-install-{label}")
    for line in (out or "").strip().splitlines()[-5:]:
        print(f"    {line}")
    if status != "Success":
        raise StepError(
            f"[{label}] auth middleware install failed ({status}).\n{serr or out}",
            f"SSM to {instance_id} and check: journalctl -u {INFERENCE_AUTH_SERVICE} -n 50",
        )
    ok(f"[{label}] auth middleware active on :{INFERENCE_LISTEN_PORT} ({instance_id}).")


BACKEND_CHECKS_DIR = REPO_ROOT / "scripts" / "backend-checks"
BACKEND_CHECKS_REMOTE = f"{REMOTE_STAGE_DIR}/checks"
INFERENCE_CHECK_REMOTE = f"{BACKEND_CHECKS_REMOTE}/inference_health_check.py"


def _ship_backend_check(ssm, backend_id: str, name: str) -> str:
    """Put scripts/backend-checks/<name> and its shared helper on the Backend.

    Returns the remote path. The files are code only; they mint their own Cognito
    token on the Backend, so nothing secret is ever an SSM parameter.
    """
    for module in ("check_common.py", name):
        src = BACKEND_CHECKS_DIR / module
        if not src.is_file():
            raise StepError(f"Missing check script: {src}")
        ssm_put_file(ssm, backend_id, f"{BACKEND_CHECKS_REMOTE}/{module}",
                     src.read_bytes(), "0700", comment=f"pii-fw-check-{module[:20]}")
    return f"{BACKEND_CHECKS_REMOTE}/{name}"


def _backend_check_cmd(remote_script: str, *args: str) -> list[str]:
    return [
        f"export PII_FW_ENV_FILE={_shq(BACKEND_ENV_FILE)}",
        f"export BACKEND_APP_DIR={_shq(BACKEND_APP_DIR)}",
        " ".join([f"{BACKEND_VENV}/bin/python3", _shq(remote_script)]
                 + [_shq(a) for a in args]),
    ]


def verify_through_middleware(session, instance_id: str, label: str, *,
                              backend_id: str | None, attempts: int = 30,
                              delay: int = 10, path: str = "/health",
                              budget: int = TIMEOUTS["middleware_verify"]) -> None:
    """Prove the inference host answers ``GET path`` through its auth middleware.

    The authenticated probe runs ON THE BACKEND (scripts/backend-checks/
    inference_health_check.py), which is the real caller: it fetches the M2M client
    secret with its instance role, mints its own token and crosses the security
    group to ``http://<host IP>:8000<path>``. A 200 proves the whole auth + model
    path with the credential the app uses. Only the URL and path are in the SSM
    command; no token is.

    With no deployed Backend app to run from (``backend_id`` is None, e.g.
    --skip-app-deploy) the check can only confirm, on the inference host itself,
    that the middleware is up and refusing anonymous callers (302/401). That is
    reported as a warning rather than passing silently.
    """
    ssm = session.client("ssm")
    if not backend_id:
        warn(f"[{label}] no deployed Backend app to probe from; verifying only that "
             "the middleware refuses unauthenticated requests.")
        cmd = [
            f"code=$(curl -s -o /dev/null -w '%{{http_code}}' --max-time 10 "
            f"http://127.0.0.1:{INFERENCE_LISTEN_PORT}{path} || echo 000)",
            'echo "DENY_HTTP=$code"',
        ]
        status, out, _ = ssm_run(ssm, instance_id, cmd, timeout=60,
                                 comment=f"pii-fw-model-deny-{label}")
        if status == "Success" and ("DENY_HTTP=302" in (out or "")
                                    or "DENY_HTTP=401" in (out or "")):
            warn(f"[{label}] middleware is up and denying anonymous requests, but the "
                 "model path behind it was NOT verified.")
            return
        raise StepError(
            f"[{label}] middleware did not answer an anonymous probe with 302/401 "
            f"({status}: {(out or '').strip()}).",
            f"On {instance_id}: journalctl -u {INFERENCE_AUTH_SERVICE} -n 50.",
        )
    ip = _instance_private_ip(session, instance_id, label)
    base = f"http://{ip}:{INFERENCE_LISTEN_PORT}"
    wait_for_ssm(ssm, backend_id)
    remote = _ship_backend_check(ssm, backend_id, "inference_health_check.py")
    cmd = _backend_check_cmd(remote, base, path)
    last = ""
    until = time.monotonic() + bounded(f"{label} {path} through the middleware", budget)
    for attempt in range(1, attempts + 1):
        if time.monotonic() >= until:
            last = f"{last} (gave up after {budget}s)"
            break
        status, out, serr = ssm_run(ssm, backend_id, cmd, timeout=120,
                                    comment=f"pii-fw-model-health-{label}")
        lines = [ln for ln in (out or "").splitlines() if ln.startswith("INFERENCE_HEALTH=")]
        last = lines[-1] if lines else (serr or out or "<no output>").strip()[-300:]
        if status == "Success" and last.startswith("INFERENCE_HEALTH=PASS"):
            ok(f"[{label}] {path} via the middleware returned 200 from the Backend "
               "(model reachable with the Backend's own token).")
            return
        info(f"    [{label}] attempt {attempt}/{attempts}: {last} (retrying) ...")
        time.sleep(delay)
    raise StepError(
        f"[{label}] {path} via the middleware on {instance_id} never returned 200 "
        f"(last: {last}).",
        f"On {instance_id} check both: journalctl -u {INFERENCE_AUTH_SERVICE} -n 50 "
        "and the model unit's journal. On the Backend check that the app started "
        "(it fetches its Cognito client secrets at startup).",
    )


_SNS_TOPIC_ARN_RE = re.compile(r"^arn:aws[a-z-]*:sns:[a-z0-9-]+:\d{12}:[A-Za-z0-9_-]{1,256}$")


def set_backend_cognito_config(session, backend_id: str, m2m_client_id: str,
                               alert_topic_arn: str = "",
                               m2m_env_var: str = "COGNITO_M2M_CLIENT_ID") -> None:
    """Settle the Backend's Cognito configuration and restart it. Writes NO secret.

    * ``COGNITO_M2M_CLIENT_ID`` (a public identifier) is (re)written.
    * ``ADMIN_ALERT_TOPIC_ARN`` (stack output, public) is (re)written so a host whose
      UserData predates the SNS topic still publishes admin alerts.
    * Every secret-bearing line is deleted: ``COGNITO_M2M_CLIENT_SECRET``,
      ``COGNITO_CLIENT_SECRET``, ``HMAC_SECRET``, the names listed in
      ``BACKEND_RETIRED_SECRET_VARS``, and the pointer to a host-local HMAC key
      file, which is deleted too (see :func:`_backend_retire_local_secrets_cmds`;
      the key lives in Vault).

    The client secrets themselves are fetched by the app at startup with
    ``cognito-idp:DescribeUserPoolClient`` under BackendRole and kept in memory, so
    this machine never reads them and no SSM parameter ever carries them. Keycloak
    mode passes ``m2m_env_var="OIDC_M2M_CLIENT_ID"``; there the app reads the secrets
    from Vault with its certificate login. A restart
    that fails to fetch them leaves the service inactive, which fails this step.
    """
    if not backend_id or backend_id == "None":
        raise StepError("No Backend instance id available to configure Cognito.")
    if not m2m_client_id:
        raise StepError(
            "No Cognito M2M client id (stack output CognitoM2MClientId).",
            "Without it the Backend cannot request a token for the inference tier or "
            "Vault.",
        )
    ssm = session.client("ssm")
    wait_for_ssm(ssm, backend_id)
    cmds = [
        "set -e",
        *_backend_retire_local_secrets_cmds(),
        f"MID={_shq(m2m_client_id)}",
        f"sed -i '/^{m2m_env_var}=/d;/^ADMIN_ALERT_TOPIC_ARN=/d' \"$ENVF\"",
        f'printf \'{m2m_env_var}=%s\\n\' "$MID" >> "$ENVF"',
    ]
    if alert_topic_arn:
        if not _SNS_TOPIC_ARN_RE.match(alert_topic_arn):
            raise StepError(f"AdminAlertTopicArn output is not an SNS topic ARN: "
                            f"{alert_topic_arn!r}")
        cmds += [
            f"TOPIC={_shq(alert_topic_arn)}",
            'printf \'ADMIN_ALERT_TOPIC_ARN=%s\\n\' "$TOPIC" >> "$ENVF"',
        ]
    else:
        warn("No AdminAlertTopicArn stack output; SNS admin alerts stay off.")
    cmds += [
        f"systemctl restart {BACKEND_SERVICE}",
        "sleep 5",
        f"systemctl is-active {BACKEND_SERVICE}",
    ]
    status, out, serr = ssm_run(ssm, backend_id, cmds, timeout=180,
                                comment="pii-fw-backend-cognito")
    if status != "Success" or "active" not in (out or ""):
        raise StepError(
            f"Configuring Cognito on the Backend failed ({status}).\n{serr or out}",
            f"Check: journalctl -u {BACKEND_SERVICE} -n 50 on {backend_id}. A "
            "'REFUSING TO START' line names the missing key or the failed "
            "DescribeUserPoolClient call.",
        )
    ok(f"Backend Cognito config set ({backend_id}): M2M client id written, no secret "
       "on disk; the app fetched its client secrets at startup.")


def set_backend_vision_endpoint(session, backend_id: str, vl_instance_id: str,
                                model: str,
                                embedding_model: str = DEFAULT_EMBEDDING_MODEL_ID,
                                verify_model: str = DEFAULT_VERIFY_MODEL_ID) -> None:
    """Point the Backend's vision client and its semantic rules engine at the VL
    host's inference endpoint.

    LITELLM_VISION_MODEL = ``model`` (picture classification, safety check, /chat
    second opinion) and LITELLM_VERIFY_MODEL = ``verify_model`` (the low-confidence
    span check, ``gemma-4-e2b-it``), both at LITELLM_BASE_URL =
    http://<vl-ip>:8000/v1. A LITELLM_VERIFY_BASE_URL line is deleted from the env
    file: the span check uses the same base URL.

    The semantic rules engine (orchestrator/semantic_rules.py) gets
    GEMMA_API_BASE=http://<vl-ip>:8000 (no /v1: the engine appends /v1/embeddings,
    which the same auth middleware routes to the embedding server, with an M2M token
    of the configured IdP, scope pii-firewall/inference) and SEMANTIC_EMBED_MODEL =
    the served name of the embedding model (nomic-embed-text-v1.5). Without
    GEMMA_API_BASE the engine stays NOT configured and semantic matching is off.

    The vision settings of :func:`backend_vision_env` (picture and page concurrency
    and the process-wide cap on vision calls in flight) are rewritten
    on every run, so applying new values is a change of BACKEND_VISION_SETTINGS or
    VL_GEMMA_SERVING only.

    Without these variables ``LiteLLMClient.enabled`` is False, the upload path gets
    no visual detector, and a page that needs it fails as unverifiable. The document
    path and the (optional) semantic rules are the only consumers, so this is
    best-effort: a failure warns rather than aborting a deploy.

    Note this bypasses the co-located LiteLLM gateway, which is not deployed by this
    script: it targets the VL host's auth_middleware.py on :8000, which already
    fronts vLLM's OpenAI-compatible API. No credential is written here. The
    middleware accepts only a verified Cognito token, and a token expires about every
    hour, so LiteLLMClient mints a fresh one per request from the M2M client secret
    the app holds in memory - there is nothing static to configure. LITELLM_MASTER_KEY is
    explicitly REMOVED from the env file, because setting it would tell the client to
    send that key instead of a token (the LiteLLM-proxy topology).
    """
    if not backend_id or backend_id == "None":
        warn("No Backend instance id; skipping vision endpoint wiring.")
        return
    if not vl_instance_id:
        warn("No VL instance; the vision path stays disabled and scanned pages "
             "cannot be redacted.")
        return
    ec2 = session.client("ec2")
    try:
        described = ec2.describe_instances(InstanceIds=[vl_instance_id])
        vl_ip = described["Reservations"][0]["Instances"][0].get("PrivateIpAddress")
    except (ClientError, IndexError, KeyError) as exc:
        warn(f"Could not resolve the VL host's private IP ({exc}); vision stays off.")
        return
    if not vl_ip:
        warn("VL host has no private IP yet; vision stays off.")
        return
    ssm = session.client("ssm")
    wait_for_ssm(ssm, backend_id)
    vision_env = backend_vision_env()
    cmds = [
        "set -e",
        f"ENVF={_shq(BACKEND_ENV_FILE)}",
        f"BASE={_shq(f'http://{vl_ip}:{INFERENCE_LISTEN_PORT}/v1')}",
        f"MODEL={_shq(model)}",
        f"VERIFY_MODEL={_shq(verify_model)}",
        f"EMBED_BASE={_shq(f'http://{vl_ip}:{INFERENCE_LISTEN_PORT}')}",
        f"EMBED_MODEL={_shq(embedding_model)}",
        'touch "$ENVF"',
        'chmod 600 "$ENVF"',
        # LITELLM_MASTER_KEY / LITELLM_KEY_HEADER are deleted and not rewritten: the
        # client must use a per-request Cognito M2M token for this endpoint.
        "for v in LITELLM_BASE_URL LITELLM_MASTER_KEY LITELLM_KEY_HEADER "
        "LITELLM_VISION_MODEL LITELLM_VERIFY_MODEL LITELLM_VERIFY_BASE_URL GEMMA_API_BASE "
        f"SEMANTIC_EMBED_MODEL {' '.join(sorted(vision_env))}; "
        "do sed -i \"/^$v=/d\" \"$ENVF\"; done",
        'printf \'LITELLM_BASE_URL=%s\\n\' "$BASE" >> "$ENVF"',
        'printf \'LITELLM_VISION_MODEL=%s\\n\' "$MODEL" >> "$ENVF"',
        'printf \'LITELLM_VERIFY_MODEL=%s\\n\' "$VERIFY_MODEL" >> "$ENVF"',
        'printf \'GEMMA_API_BASE=%s\\n\' "$EMBED_BASE" >> "$ENVF"',
        'printf \'SEMANTIC_EMBED_MODEL=%s\\n\' "$EMBED_MODEL" >> "$ENVF"',
        # The vision settings (BACKEND_VISION_SETTINGS); a None value writes no line.
        *(f"printf '{name}=%s\\n' {_shq(value)} >> \"$ENVF\""
          for name, value in sorted(vision_env.items()) if value is not None),
        f"systemctl restart {BACKEND_SERVICE}",
        "sleep 3",
        f"systemctl is-active {BACKEND_SERVICE}",
    ]
    status, out, serr = ssm_run(ssm, backend_id, cmds, timeout=180,
                               comment="pii-fw-backend-vision")
    if status != "Success" or "active" not in (out or ""):
        warn(f"Wiring the vision endpoint failed ({status}): {serr or out}")
        return
    ok(f"Vision endpoint set on the Backend -> {vl_ip}:{INFERENCE_LISTEN_PORT} "
       f"(model {model}); document redaction can now see page images. Semantic "
       f"rules embed with {embedding_model} through the same endpoint. Span checker: "
       f"{verify_model} at the same endpoint.")


# ---------------------------------------------------------------------------
# Step 11b — Layer 1 detection: Backend -> GLiNER (PII_DETECT_URL + e2e check)
# ---------------------------------------------------------------------------
GLINER_E2E_CHECK_SRC = REPO_ROOT / "scripts" / "backend-checks" / "gliner_e2e_check.py"
GLINER_E2E_CHECK_REMOTE = f"{REMOTE_STAGE_DIR}/checks/gliner_e2e_check.py"


def _instance_private_ip(session, instance_id: str, label: str) -> str:
    """Private IPv4 of ``instance_id``, or a StepError naming ``label``."""
    try:
        described = session.client("ec2").describe_instances(InstanceIds=[instance_id])
        ip = described["Reservations"][0]["Instances"][0].get("PrivateIpAddress")
    except (ClientError, IndexError, KeyError) as exc:
        raise StepError(f"Could not resolve the {label} host's private IP ({exc}).") from exc
    if not ip:
        raise StepError(f"The {label} host ({instance_id}) has no private IP yet.")
    return ip


_IDENTITY_TOKEN_RE = re.compile(r"^[A-Za-z0-9._:/@+-]{1,128}$")


def read_pii_detect_identity(session, gliner_id: str, default_model: str) -> dict:
    """The model id and serving runtime on the PII-Detection host, read from its env
    file (public values). Used for the Backend's detection-cache key; a host whose env
    predates the runtime decision serves PyTorch."""
    identity = {"model_id": default_model, "runtime": "torch"}
    ssm = session.client("ssm")
    wait_for_ssm(ssm, gliner_id)
    env = _shq(GLINER_MODEL_ENV_FILE)
    cmd = [f"sed -n 's/^MODEL_ID=/PD_MODEL_ID=/p;s/^GLINER_SERVING_RUNTIME=/PD_RUNTIME=/p' "
           f"{env} 2>/dev/null || true"]
    status, out, _ = ssm_run(ssm, gliner_id, cmd, timeout=60, comment="pii-fw-pd-identity")
    for line in (out or "").splitlines():
        key, _, value = line.strip().partition("=")
        if key == "PD_MODEL_ID" and _IDENTITY_TOKEN_RE.match(value):
            identity["model_id"] = value
        elif key == "PD_RUNTIME" and value in GLINER_RUNTIMES:
            identity["runtime"] = value
    if status != "Success":
        warn(f"Could not read the PII-Detect host's serving runtime ({status}); "
             "assuming PyTorch for the cache key.")
    return identity


def set_backend_detect_endpoint(session, backend_id: str, gliner_id: str,
                                identity: dict | None = None) -> str:
    """Write PII_DETECT_URL=http://<pii-detect private IP>:8000 into the Backend env
    and restart the service. Returns the URL.

    The same restart also writes the Tier 2 OCR settings: OCR_SERVICE_URL (the same
    middleware; the app POSTs page images to <url>/ocr) and OCR_MODE=remote, replacing
    any OCR_MODE line (a leftover OCR_MODE=local would run an engine in-process). With
    ``identity`` it writes PII_DETECT_MODEL_ID / PII_DETECT_RUNTIME, which are part of
    the detection-cache key.

    Unlike the vision endpoint this is NOT best-effort: PII_DETECT_URL is the Backend's
    only Layer 1 text detector, and without it /chat answers 503 and /upload fails.
    No credential is written: the Backend mints a Cognito M2M token per call from the
    client secret the app fetched into memory at startup.
    """
    if not backend_id or backend_id == "None":
        raise StepError("No Backend instance id; cannot wire Layer 1 detection.")
    if not gliner_id or gliner_id == "None":
        raise StepError("No PII-Detect (GLiNER) instance id; cannot wire Layer 1 detection.")
    gliner_ip = _instance_private_ip(session, gliner_id, "PII-Detect (GLiNER)")
    url = f"http://{gliner_ip}:{INFERENCE_LISTEN_PORT}"
    ssm = session.client("ssm")
    wait_for_ssm(ssm, backend_id)
    cmds = [
        "set -e",
        f"ENVF={_shq(BACKEND_ENV_FILE)}",
        f"URL={_shq(url)}",
        'touch "$ENVF"',
        'chmod 600 "$ENVF"',
        "sed -i '/^PII_DETECT_URL=/d;/^OCR_SERVICE_URL=/d;/^OCR_MODE=/d' \"$ENVF\"",
        'printf \'PII_DETECT_URL=%s\\n\' "$URL" >> "$ENVF"',
        'printf \'OCR_SERVICE_URL=%s\\n\' "$URL" >> "$ENVF"',
        "printf 'OCR_MODE=remote\\n' >> \"$ENVF\"",
    ]
    if identity:
        model_id, runtime = identity.get("model_id", ""), identity.get("runtime", "")
        if not _IDENTITY_TOKEN_RE.match(model_id or "") or runtime not in GLINER_RUNTIMES:
            raise StepError("The PII-Detect model id / runtime is not a plain value.")
        cmds += [
            f"PDM={_shq(model_id)}",
            f"PDR={_shq(runtime)}",
            "sed -i '/^PII_DETECT_MODEL_ID=/d;/^PII_DETECT_RUNTIME=/d' \"$ENVF\"",
            'printf \'PII_DETECT_MODEL_ID=%s\\n\' "$PDM" >> "$ENVF"',
            'printf \'PII_DETECT_RUNTIME=%s\\n\' "$PDR" >> "$ENVF"',
        ]
    cmds += [
        f"systemctl restart {BACKEND_SERVICE}",
        "sleep 3",
        f"systemctl is-active {BACKEND_SERVICE}",
    ]
    status, out, serr = ssm_run(ssm, backend_id, cmds, timeout=180,
                                comment="pii-fw-backend-detect-url")
    if status != "Success" or "active" not in (out or ""):
        raise StepError(
            f"Writing PII_DETECT_URL on the Backend failed ({status}).\n{serr or out}",
            f"Check: journalctl -u {BACKEND_SERVICE} -n 50 on {backend_id}.",
        )
    ok(f"PII_DETECT_URL and OCR_SERVICE_URL set on the Backend -> {url}"
       + (f" (GLiNER runtime {identity['runtime']})" if identity else "")
       + "; service restarted.")
    return url


def verify_backend_detection(session, backend_id: str, attempts: int = 5,
                             delay: int = 15,
                             budget: int = TIMEOUTS["detection_verify"]) -> None:
    """Prove the Backend can reach GLiNER with its own credentials. FAILS the deploy.

    Ships scripts/backend-checks/gliner_e2e_check.py to the Backend and runs it there
    with the Backend's environment loaded from /etc/pii-firewall.env. The script reads
    that file the way systemd's EnvironmentFile= does rather than having bash source
    it, because the DB URLs in it contain "&", which a shell would treat as an
    operator. It fetches the M2M client secret with the Backend's instance role and
    mints the token ON THE HOST, so no secret or token is ever placed in an SSM
    parameter from this machine, then POSTs a synthetic sentence to
    $PII_DETECT_URL/detect, requires a person entity and a phone entity, and repeats
    the check through the app's own GlinerDetector.
    """
    if not GLINER_E2E_CHECK_SRC.is_file():
        raise StepError(f"Missing check script: {GLINER_E2E_CHECK_SRC}")
    ssm = session.client("ssm")
    wait_for_ssm(ssm, backend_id)
    remote = _ship_backend_check(ssm, backend_id, GLINER_E2E_CHECK_SRC.name)
    cmd = _backend_check_cmd(remote)
    last = ""
    until = time.monotonic() + bounded("the Backend -> GLiNER detection check", budget)
    for attempt in range(1, attempts + 1):
        if time.monotonic() >= until:
            last = f"{last} (gave up after {budget}s)"
            break
        status, out, serr = ssm_run(ssm, backend_id, cmd, timeout=300,
                                    comment="pii-fw-gliner-e2e-check")
        lines = [ln for ln in (out or "").splitlines() if ln.startswith("GLINER_E2E=")]
        last = lines[-1] if lines else (serr or out or "<no output>").strip()[-300:]
        if status == "Success" and last.startswith("GLINER_E2E=PASS"):
            ok(f"Backend -> GLiNER end-to-end detection verified ({last}).")
            return
        info(f"    attempt {attempt}/{attempts}: {last} (retrying) ...")
        time.sleep(delay)
    raise StepError(
        f"Backend {backend_id} -> GLiNER end-to-end detection check failed (last: {last}).",
        "Every /chat would answer 503 and every /upload would fail. On the Backend "
        f"check PII_DETECT_URL in {BACKEND_ENV_FILE} and journalctl -u {BACKEND_SERVICE}; "
        f"on the PII-Detect host check journalctl -u {INFERENCE_AUTH_SERVICE} and "
        f"-u {GLINER_MODEL_SERVICE}.",
    )


# ---------------------------------------------------------------------------
# Step 11c — Tier 2 OCR: Backend -> PII-Detection host /ocr (live check + usage)
# ---------------------------------------------------------------------------
OCR_E2E_CHECK_SRC = REPO_ROOT / "scripts" / "backend-checks" / "ocr_e2e_check.py"
HOST_USAGE_SCRIPT = PII_DETECT_SCRIPTS_DIR / "host-usage.sh"
_HOST_USAGE_CPU_RE = re.compile(r"^HOST_USAGE unit=(\S+) .*cpu_seconds=([0-9.]+)")


def _host_usage(ssm, gliner_id: str) -> list[str]:
    """HOST_USAGE lines from scripts/pii-detect/host-usage.sh on the PII-Detect host."""
    cmd = [f"bash {_shq(PII_DETECT_STAGE + '/host-usage.sh')}"]
    status, out, _ = ssm_run(ssm, gliner_id, cmd, timeout=60, comment="pii-fw-host-usage")
    lines = [ln.strip() for ln in (out or "").splitlines()
             if ln.startswith(("HOST_USAGE", "OCR_RUNTIME "))]
    return lines if status == "Success" else []


def _cpu_by_unit(lines: list[str]) -> dict:
    out = {}
    for line in lines:
        match = _HOST_USAGE_CPU_RE.match(line)
        if match:
            out[match.group(1)] = float(match.group(2))
    return out


def verify_backend_ocr(session, backend_id: str, gliner_id: str, attempts: int = 5,
                       delay: int = 15, budget: int = TIMEOUTS["ocr_verify"]) -> None:
    """Prove the Backend can read a page through the remote OCR service. FAILS the deploy.

    Runs scripts/backend-checks/ocr_e2e_check.py ON THE BACKEND: it renders a sample
    page with a fixed Turkish name and phone number, proves /ocr refuses a request
    with no token and one with a db-scope token, and requires the name words and the
    phone digits back WITH boxes, both raw and through the app's RemoteOcrEngine. It
    mints its own token on the host; no secret is in the SSM command.

    Around the check, scripts/pii-detect/host-usage.sh reports measured memory (current
    and peak per service, host total/available) and the CPU seconds each service used
    during the check, so GLiNER + PaddleOCR sizing on one host rests on numbers. It
    also prints ``OCR_RUNTIME paddle=<version> mkldnn=<0|1> threads=<n>`` from the
    OCR service's env file and venv on that host.
    """
    for src in (OCR_E2E_CHECK_SRC, HOST_USAGE_SCRIPT):
        if not src.is_file():
            raise StepError(f"Missing check script: {src}")
    ssm = session.client("ssm")
    wait_for_ssm(ssm, gliner_id)
    ssm_put_file(ssm, gliner_id, f"{PII_DETECT_STAGE}/host-usage.sh",
                 HOST_USAGE_SCRIPT.read_bytes(), "0755", comment="pii-fw-host-usage")
    before = _host_usage(ssm, gliner_id)
    runtime = [ln for ln in before if ln.startswith("OCR_RUNTIME ")]
    if runtime:
        print(f"    {runtime[-1]}")
    else:
        warn("Could not read OCR_RUNTIME (paddle version, oneDNN, threads) from the "
             "PII-Detect host.")
    wait_for_ssm(ssm, backend_id)
    remote = _ship_backend_check(ssm, backend_id, OCR_E2E_CHECK_SRC.name)
    cmd = _backend_check_cmd(remote)
    last = ""
    passed = False
    until = time.monotonic() + bounded("the Backend -> OCR service check", budget)
    for attempt in range(1, attempts + 1):
        if time.monotonic() >= until:
            last = f"{last} (gave up after {budget}s)"
            break
        status, out, serr = ssm_run(ssm, backend_id, cmd, timeout=300,
                                    comment="pii-fw-ocr-e2e-check")
        lines = [ln for ln in (out or "").splitlines() if ln.startswith("OCR_E2E=")]
        last = lines[-1] if lines else (serr or out or "<no output>").strip()[-300:]
        if status == "Success" and last.startswith("OCR_E2E=PASS"):
            passed = True
            break
        info(f"    attempt {attempt}/{attempts}: {last} (retrying) ...")
        time.sleep(delay)
    if not passed:
        raise StepError(
            f"Backend {backend_id} -> OCR service check failed (last: {last}).",
            "Every page without a text layer would fail as unverifiable. On the Backend "
            f"check OCR_SERVICE_URL in {BACKEND_ENV_FILE}; on the PII-Detect host check "
            f"journalctl -u {INFERENCE_AUTH_SERVICE} and -u {OCR_SERVICE_UNIT}.",
        )
    ok(f"Backend -> OCR service verified ({last}).")
    after = _host_usage(ssm, gliner_id)
    if not after:
        warn("Could not read memory/CPU from the PII-Detect host.")
        return
    cpu_before, cpu_after = _cpu_by_unit(before), _cpu_by_unit(after)
    for line in after:
        if line.startswith("HOST_USAGE"):
            print(f"    {line}")
    for unit, total in cpu_after.items():
        if unit in cpu_before:
            print(f"    HOST_USAGE_DURING_CHECK unit={unit} "
                  f"cpu_seconds={max(0.0, total - cpu_before[unit]):.2f}")
    state["pii_detect_host_usage"] = after


def _gliner_runtime_mode(args) -> str:
    """auto (compare on the host, the default) or torch (skip the comparison)."""
    mode = getattr(args, "gliner_runtime", None) or "auto"
    if mode not in ("auto", "torch"):
        raise StepError(f"--gliner-runtime must be auto or torch, not {mode!r}.")
    return mode


def _ship_pii_detect_files(ssm, instance_id: str, files: list[tuple[Path, str, str]]) -> None:
    """Put each (local path, remote path under PII_DETECT_STAGE, mode) on the host."""
    for src, rel, mode in files:
        if not src.is_file():
            raise StepError(f"Missing file to ship to the PII-Detect host: {src}")
        ssm_put_file(ssm, instance_id, f"{PII_DETECT_STAGE}/{rel}", src.read_bytes(), mode,
                     comment=f"pii-fw-pd-{Path(rel).name[:24]}")


def deploy_gliner_model(session, args, instance_id: str,
                        backend_id: str | None) -> str:
    """Converge the PII-Detection host: GLiNER on 127.0.0.1:8001 with the runtime chosen
    by an on-host PyTorch/ONNX comparison, and the OCR service on 127.0.0.1:8002. Then
    verify /health through the auth middleware (from ``backend_id`` with the Backend's
    own token; see :func:`verify_through_middleware`). Returns the serving runtime.

    Both host scripts (scripts/pii-detect/gliner-runtime.sh and ocr-setup.sh) work on a
    blank host and are no-ops on a converged one: the comparison is cached on its
    inputs, files are replaced only when they differ, and each service restarts only
    when something it reads changed.
    """
    if not instance_id or instance_id == "None":
        raise StepError("No PII-Detect (GLiNER) instance id in stack outputs.")
    mode = _gliner_runtime_mode(args)
    ssm = session.client("ssm")
    wait_for_ssm(ssm, instance_id)

    venv = f"{GLINER_APP_DIR}/model-venv"
    server_path = f"{GLINER_APP_DIR}/server.py"
    base_env_path = f"{PII_DETECT_STAGE}/model.env.base"

    info("Uploading GLiNER server, model env, and systemd unit ...")
    ssm_put_file(ssm, instance_id, server_path, _GLINER_SERVER_PY.encode(), "0644",
                 comment="pii-fw-gliner-server")
    # The server imports it to keep tracebacks out of its log.
    ssm_put_file(ssm, instance_id, f"{GLINER_APP_DIR}/log_safety.py",
                 LOG_SAFETY_SRC.read_bytes(), "0644", comment="pii-fw-gliner-log-safety")
    model_env = "\n".join([
        f"MODEL_ID={args.gliner_model_id}",
        "LISTEN_HOST=127.0.0.1",
        f"LISTEN_PORT={INFERENCE_BACKEND_PORT}",
        f"HF_HOME={GLINER_APP_DIR}/hf-cache",
        # What the model is asked to find. Set explicitly rather than left to the
        # server's built-in default so the deployed label set matches the admin
        # console's taxonomy (see DEFAULT_GLINER_LABELS).
        f"GLINER_LABELS={DEFAULT_GLINER_LABELS}",
        "LOG_LEVEL=INFO",
        "",
    ])
    # The base env is staged; gliner-runtime.sh adds the runtime lines and installs it
    # as GLINER_MODEL_ENV_FILE only when the result differs.
    ssm_put_file(ssm, instance_id, base_env_path, model_env.encode(), "0644",
                 comment="pii-fw-gliner-env")
    unit = _model_systemd_unit(
        "PII Firewall GLiNER PII detection model (localhost:8001)",
        GLINER_MODEL_ENV_FILE, GLINER_APP_DIR, f"{venv}/bin/python3 {server_path}",
    )
    ssm_put_file(ssm, instance_id, f"/etc/systemd/system/{GLINER_MODEL_SERVICE}",
                 unit.encode(), "0644", comment="pii-fw-gliner-unit")

    info("Installing GLiNER deps (torch CPU + fastapi/uvicorn + gliner + onnxruntime); "
         "this can take a few minutes ...")
    install = [
        "set -e",
        "dnf install -y python3.12 python3.12-pip gcc-c++ >/dev/null 2>&1 || "
        "dnf install -y python3.12 python3.12-pip",
        f"mkdir -p {GLINER_APP_DIR}/hf-cache",
        f"test -x {venv}/bin/python3 || python3.12 -m venv {venv}",
        f"{venv}/bin/pip install -q --upgrade pip",
        f"{venv}/bin/pip install -q torch --index-url {_shq(args.torch_index)}",
        f"{venv}/bin/pip install -q fastapi 'uvicorn[standard]' pydantic "
        f"{_shq(GLINER_SPEC)} {_shq(ONNXRUNTIME_SPEC)} {_shq(ONNX_SPEC)}",
        f"{venv}/bin/python3 -c 'import gliner, onnxruntime, onnx' && echo GLINER_DEPS=ok",
    ]
    status, out, serr = ssm_run(ssm, instance_id, install, timeout=TIMEOUTS["gliner_deps"],
                                comment="pii-fw-gliner-install")
    if status != "Success" or "GLINER_DEPS=ok" not in (out or ""):
        raise StepError(
            f"GLiNER dependencies did not install cleanly ({status}).\n{serr or out}",
            f"SSM to {instance_id} and run {venv}/bin/pip install gliner by hand to see why.",
        )

    # -- GLiNER runtime: compare PyTorch and ONNX here, on the real host (C4) -------
    _ship_pii_detect_files(ssm, instance_id, [
        (PII_DETECT_SCRIPTS_DIR / "gliner-runtime.sh", "gliner-runtime.sh", "0755"),
        (PII_DETECT_SCRIPTS_DIR / "gliner_runtime_check.py", "gliner_runtime_check.py", "0644"),
        (PII_DETECT_SCRIPTS_DIR / "gliner_samples.json", "gliner_samples.json", "0644"),
    ])
    info(f"Choosing GLiNER's serving runtime on the host (--gliner-runtime {mode}); the "
         "first run exports ONNX and compares it with PyTorch on the sample set ...")
    cmd = [
        "set -e",
        f"export APP_DIR={_shq(GLINER_APP_DIR)}",
        f"export RUNTIME_MODE={_shq(mode)}",
        f"export ENV_FILE={_shq(GLINER_MODEL_ENV_FILE)}",
        f"export SERVICE={_shq(GLINER_MODEL_SERVICE)}",
        f"export BASE_ENV={_shq(base_env_path)}",
        f"export CHECK_PY={_shq(PII_DETECT_STAGE + '/gliner_runtime_check.py')}",
        f"export SAMPLES={_shq(PII_DETECT_STAGE + '/gliner_samples.json')}",
        f"bash {_shq(PII_DETECT_STAGE + '/gliner-runtime.sh')}",
    ]
    status, out, serr = ssm_run(ssm, instance_id, cmd, timeout=TIMEOUTS["gliner_runtime"],
                                comment="pii-fw-gliner-runtime")
    runtime = ""
    for line in (out or "").splitlines():
        if line.startswith("WARN GLINER_"):
            warn(line)
        elif line.startswith("GLINER_"):
            print(f"    {line}")
            if line.startswith("GLINER_SERVING_RUNTIME="):
                runtime = line.split("=", 1)[1].split(" ", 1)[0]
    if status != "Success" or runtime not in GLINER_RUNTIMES:
        raise StepError(
            f"Choosing/serving the GLiNER runtime failed ({status}).\n{serr or out}",
            f"Check: journalctl -u {GLINER_MODEL_SERVICE} -n 80 on {instance_id}, and "
            f"{GLINER_APP_DIR}/runtime/decision.json.",
        )
    state["gliner_serving_runtime"] = runtime
    ok(f"GLiNER active on 127.0.0.1:{INFERENCE_BACKEND_PORT} ({instance_id}), "
       f"serving runtime: {runtime}.")

    # -- Tier 2 OCR service on the same host (C3) -----------------------------------
    deploy_ocr_service(session, instance_id)

    info("Verifying /health through the auth middleware (from the Backend, with its "
         "own Cognito token) ...")
    verify_through_middleware(session, instance_id, "GLiNER", backend_id=backend_id)
    return runtime


def deploy_ocr_service(session, instance_id: str) -> None:
    """Install / converge the PaddleOCR service (backend/ocr_service.py) on the
    PII-Detection host with scripts/pii-detect/ocr-setup.sh. It binds 127.0.0.1:8002;
    the auth middleware routes /ocr to it (step 8). The script writes
    OCR_CPU_THREADS / OCR_ENABLE_MKLDNN into /etc/pii-detect-ocr.env, brings the venv's
    paddlepaddle to its pin, and removes the benchmark directory
    /var/lib/pii-detect-bench when present."""
    ssm = session.client("ssm")
    redactor = SRC_DIR / "redactor"
    _ship_pii_detect_files(ssm, instance_id, [
        (PII_DETECT_SCRIPTS_DIR / "ocr-setup.sh", "ocr-setup.sh", "0755"),
        (PII_DETECT_SCRIPTS_DIR / "ocr-requirements.txt", "ocr/ocr-requirements.txt", "0644"),
        (OCR_SERVICE_SRC, "ocr/ocr_service.py", "0644"),
        (LOG_SAFETY_SRC, "ocr/log_safety.py", "0644"),
        (redactor / "__init__.py", "ocr/redactor/__init__.py", "0644"),
        (redactor / "redact.py", "ocr/redactor/redact.py", "0644"),
        (redactor / "ocr_wire.py", "ocr/redactor/ocr_wire.py", "0644"),
    ])
    info("Converging the OCR service (PaddleOCR, lang=tr) on the PII-Detect host; a "
         "blank host downloads the paddle wheels and the model weights once ...")
    cmd = [
        "set -e",
        f"export STAGE={_shq(PII_DETECT_STAGE + '/ocr')}",
        f"export APP_DIR={_shq(GLINER_APP_DIR)}",
        f"export OCR_PORT={OCR_SERVICE_PORT}",
        "export OCR_LANG=tr",
        f"export OCR_CPU_THREADS={int(OCR_CPU_THREADS)}",
        f"export OCR_ENABLE_MKLDNN={int(OCR_ENABLE_MKLDNN)}",
        f"bash {_shq(PII_DETECT_STAGE + '/ocr-setup.sh')}",
    ]
    status, out, serr = ssm_run(ssm, instance_id, cmd, timeout=TIMEOUTS["ocr_setup"],
                                comment="pii-fw-ocr-setup")
    lines = [ln for ln in (out or "").splitlines() if ln.startswith("OCR_SETUP=")]
    last = lines[-1] if lines else (serr or out or "<no output>").strip()[-300:]
    if status != "Success" or not last.startswith("OCR_SETUP=PASS"):
        raise StepError(
            f"OCR service setup failed ({status}): {last}",
            f"Check: journalctl -u {OCR_SERVICE_UNIT} -n 80 on {instance_id}.",
        )
    ok(f"OCR service active on 127.0.0.1:{OCR_SERVICE_PORT} ({last}).")


def _instance_tags(inst: dict) -> dict:
    return {t.get("Key"): t.get("Value") for t in inst.get("Tags", []) or []}


def discover_vl_instance(session, args) -> str | None:
    """Find THIS stack's Gemma-VL instance (it is not a stack resource).

    By the ``pii-firewall-stack=<stack>`` tag only. The live stack's VL instance
    predates the tag: for the stack name ``pii-firewall`` alone, an UNTAGGED instance
    named ``pii-firewall-vl-model-<env>`` is adopted and tagged. An explicit
    ``--vl-instance-id`` is refused when it is tagged for another stack.
    """
    ec2 = session.client("ec2")
    live = {"Name": "instance-state-name",
            "Values": ["pending", "running", "stopping", "stopped"]}
    if args.vl_instance_id:
        try:
            res = ec2.describe_instances(InstanceIds=[args.vl_instance_id])["Reservations"]
            inst = res[0]["Instances"][0]
        except (ClientError, IndexError, KeyError) as exc:
            raise StepError(f"Cannot read --vl-instance-id {args.vl_instance_id}: {exc}")
        owner = _instance_tags(inst).get(stack_names.STACK_TAG)
        if owner not in (None, args.stack_name):
            raise StepError(f"{args.vl_instance_id} belongs to stack {owner!r}, not "
                            f"{args.stack_name!r}; refusing to use it.")
        return args.vl_instance_id
    try:
        resp = ec2.describe_instances(Filters=[
            {"Name": f"tag:{stack_names.STACK_TAG}", "Values": [args.stack_name]}, live])
        for reservation in resp.get("Reservations", []):
            for inst in reservation.get("Instances", []):
                return inst["InstanceId"]
        if not stack_names.is_legacy(args.stack_name):
            return None
        legacy = stack_names.vl_instance_name(args.stack_name, args.environment)
        resp = ec2.describe_instances(Filters=[{"Name": "tag:Name", "Values": [legacy]}, live])
    except ClientError as exc:
        warn(f"Could not query for the VL instance by tag: {exc}")
        return None
    for reservation in resp.get("Reservations", []):
        for inst in reservation.get("Instances", []):
            if not stack_names.owns_vl_instance(_instance_tags(inst), args.stack_name,
                                                args.environment):
                continue
            iid = inst["InstanceId"]
            try:
                ec2.create_tags(Resources=[iid], Tags=[
                    {"Key": stack_names.STACK_TAG, "Value": args.stack_name}])
                info(f"Adopted the existing VL instance {iid} ('{legacy}') and tagged it "
                     f"{stack_names.STACK_TAG}={args.stack_name}.")
            except ClientError as exc:
                warn(f"Could not tag the adopted VL instance {iid}: {exc}")
            return iid
    return None


def wait_for_instance_running(session, instance_id: str) -> None:
    ec2 = session.client("ec2")
    info(f"Waiting for {instance_id} to reach 'running' ...")
    limit = bounded(f"{instance_id} to reach 'running'", TIMEOUTS["instance_running"])
    try:
        ec2.get_waiter("instance_running").wait(
            InstanceIds=[instance_id], WaiterConfig=deadlines.waiter_config(limit, 15)
        )
    except WaiterError as exc:
        raise StepError(f"VL instance {instance_id} did not reach 'running': {exc}")


def launch_vl_instance(session, args, gliner_id: str) -> str:
    """Launch a standalone Gemma-VL instance, cloning the GLiNER instance's AMI, subnet,
    security groups, and IAM profile so it is SG-reachable from the Backend on :8000 and
    manageable via SSM. This instance is NOT part of the CloudFormation stack, so it is
    recorded in state and terminated by undeploy.py."""
    ec2 = session.client("ec2")
    try:
        d = ec2.describe_instances(InstanceIds=[gliner_id])["Reservations"][0]["Instances"][0]
    except (ClientError, IndexError, KeyError) as exc:
        raise StepError(
            f"Could not read the GLiNER instance {gliner_id} to clone its config: {exc}"
        )

    sg_ids = [g["GroupId"] for g in d.get("SecurityGroups", [])]
    root_dev = d.get("RootDeviceName", "/dev/xvda")
    iam_arn = (d.get("IamInstanceProfile") or {}).get("Arn")

    run_kwargs: dict = dict(
        ImageId=d["ImageId"],
        InstanceType=args.vl_instance_type,
        MinCount=1,
        MaxCount=1,
        SubnetId=d["SubnetId"],
        SecurityGroupIds=sg_ids,
        BlockDeviceMappings=[{
            "DeviceName": root_dev,
            "Ebs": {"VolumeSize": args.vl_volume_size, "VolumeType": "gp3",
                    "Encrypted": True, "DeleteOnTermination": True},
        }],
        TagSpecifications=[{
            "ResourceType": "instance",
            "Tags": [
                {"Key": "Name", "Value": args.vl_instance_name},
                # How deploy.py and undeploy.py find it: by stack, never by name.
                {"Key": stack_names.STACK_TAG, "Value": args.stack_name},
                {"Key": "Project", "Value": "pii-firewall"},
                {"Key": "Role", "Value": "vl-model"},
                {"Key": "Environment", "Value": args.environment},
                {"Key": "ManagedBy", "Value": "pii-firewall-deploy.py"},
            ],
        }],
    )
    if iam_arn:
        run_kwargs["IamInstanceProfile"] = {"Arn": iam_arn}

    warn(f"Launching a NEW billable {args.vl_instance_type} instance "
         f"'{args.vl_instance_name}' (Gemma-VL). undeploy.py will terminate it.")
    try:
        resp = ec2.run_instances(**run_kwargs)
    except ClientError as exc:
        raise StepError(
            f"run_instances for the VL host failed: {exc}",
            "Pass --skip-gemma to skip the Gemma tier, or --vl-instance-id to reuse an "
            "existing host.",
        )
    iid = resp["Instances"][0]["InstanceId"]
    state["vl_instance_launched"] = True
    state["vl_instance_id"] = iid
    save_state()
    info(f"Launched VL instance {iid}.")
    wait_for_instance_running(session, iid)
    return iid


_SYSTEMD_PLAIN_ARG = re.compile(r"\A[A-Za-z0-9_./:=,@+-]+\Z")


def _systemd_arg(arg: str) -> str:
    """One ExecStart argument: plain, or single-quoted (systemd's own quoting)."""
    if _SYSTEMD_PLAIN_ARG.match(arg):
        return arg
    if any(ch in arg for ch in "'\\%$\n"):
        raise ValueError(f"unsupported character in a unit argument: {arg!r}")
    return f"'{arg}'"


def vl_snapshot_path(server: dict) -> str:
    """The model directory inside the container: the pinned snapshot of the repo."""
    repo = server["hf_repo"].replace("/", "--")
    return f"{VL_MODELS_MOUNT}/hub/models--{repo}/snapshots/{server['hf_revision']}"


def vllm_docker_command(server: dict) -> list[str]:
    """The ``docker run`` command line of one vLLM server (see VL_SERVERS)."""
    return [
        "/usr/bin/docker", "run", "--rm", "--name", server["container"],
        "--network", "host", "--cap-add", "SYS_NICE",
        "--shm-size", server["shm_size"], "--cpuset-cpus", server["cpuset"],
        "--memory", server["memory"],
        "-e", "HF_HUB_OFFLINE=1",
        # vLLM reports usage statistics to its project by default; this host does not.
        "-e", "VLLM_NO_USAGE_STATS=1", "-e", "DO_NOT_TRACK=1",
        "-e", f"VLLM_CPU_KVCACHE_SPACE={server['kv_cache_gib']}",
        "-e", f"VLLM_CPU_OMP_THREADS_BIND={server['omp_bind']}",
        "-v", f"{VL_HF_DIR}:{VL_MODELS_MOUNT}:ro",
        VLLM_IMAGE,
        vl_snapshot_path(server),
        "--served-model-name", server["served_name"],
        "--host", "127.0.0.1", "--port", str(server["port"]),
        *server["args"],
    ]


def vllm_systemd_unit(server: dict) -> str:
    """systemd owns the container's lifecycle: ``docker run --rm`` in the foreground,
    restarted by systemd, stopped with ``docker stop``."""
    name = server["container"]
    exec_start = " ".join(_systemd_arg(a) for a in vllm_docker_command(server))
    return "\n".join([
        "[Unit]",
        f"Description={server['description']}",
        "After=docker.service network-online.target",
        "Requires=docker.service",
        "Wants=network-online.target",
        "",
        "[Service]",
        "Type=simple",
        f"ExecStartPre=-/usr/bin/docker rm -f {name}",
        f"ExecStart={exec_start}",
        f"ExecStop=/usr/bin/docker stop -t 30 {name}",
        "Restart=always",
        "RestartSec=10",
        "TimeoutStopSec=60",
        "",
        "[Install]",
        "WantedBy=multi-user.target",
        "",
    ])


def _vl_setup_cmd(subcommand: list[str], env: dict[str, str]) -> list[str]:
    exports = [f"export {key}={_shq(value)}" for key, value in env.items()]
    return [
        "set -e",
        f"export APP_DIR={_shq(GEMMA_APP_DIR)}",
        f"export IMAGE={_shq(VLLM_IMAGE)}",
        *exports,
        " ".join(["bash", _shq(VL_SETUP_REMOTE), *(_shq(a) for a in subcommand)]),
    ]


def _weights_env(server: dict) -> dict[str, str]:
    return {"HF_REPO": server["hf_repo"], "HF_REVISION": server["hf_revision"],
            "HF_PATTERNS": json.dumps(server["hf_patterns"])}


def _vl_line(out: str, prefix: str) -> str:
    lines = [ln.strip() for ln in (out or "").splitlines() if ln.startswith(prefix)]
    return lines[-1] if lines else ""


VL_JOB_POLL_S = 30


def _vl_wait_jobs(ssm, instance_id: str, jobs: list[tuple[str, str, dict, int]]) -> None:
    """Start each (label, job, env, budget) download in the background on the VL host,
    then poll until all are done, printing their progress. A job a previous deploy
    started is picked up rather than started twice; a finished one is skipped."""
    for label, job, env, _budget in jobs:
        status, out, serr = ssm_run(ssm, instance_id, _vl_setup_cmd(["start", job], env),
                                    timeout=TIMEOUTS["short_command"],
                                    comment=f"pii-fw-vl-start-{job}")
        line = _vl_line(out, "VL_JOB ")
        if status != "Success" or not line:
            raise StepError(f"Could not start the {label} download on {instance_id} "
                            f"({status}).\n{serr or out}")
        info(f"    {label}: {line.split(' ', 2)[1]}")
    for label, job, env, budget in jobs:
        until = time.monotonic() + bounded(f"{label} on {instance_id}", budget)
        last = ""
        while time.monotonic() < until:
            status, out, _ = ssm_run(ssm, instance_id, _vl_setup_cmd(["status", job], env),
                                     timeout=TIMEOUTS["short_command"],
                                     comment=f"pii-fw-vl-status-{job}")
            line = _vl_line(out, "VL_JOB ")
            if " state=done " in f"{line} ":
                ok(f"{label} on the VL host ({line.split('name=', 1)[-1]}).")
                break
            if " state=failed " in f"{line} ":
                raise StepError(
                    f"{label} failed on {instance_id} ({line}).",
                    f"On {instance_id} read {GEMMA_APP_DIR}/state/*.log; the next deploy "
                    "resumes the download.",
                )
            if line and line != last:
                info(f"    {label}: {line.split(' ', 2)[-1]}")
                last = line
            time.sleep(VL_JOB_POLL_S)
        else:
            raise StepError(
                f"{label} did not finish on {instance_id} within {budget}s (last: {last}).",
                "The download keeps running on the host; run the deploy again to pick "
                "it up where it is.",
            )


def deploy_gemma_model(session, instance_id: str, backend_id: str | None) -> None:
    """Serve Gemma 4 E2B and nomic-embed-text-v1.5 with vLLM (CPU backend) on the VL
    host, then prove the picture and embedding paths through the auth middleware with
    the Backend's M2M token.

    1. ``vl-setup.sh prepare``: host size check (16 vCPUs, 60 GiB), removal of any
       other model server install the host carries (its units, drop-ins, binary,
       service user and group, and model directory; the list is in vl-setup.sh),
       removal of a separate span checker server (unit, container and its weights
       directory, the only weights directory it deletes; see vl-setup.sh), Docker
       install.
    2. The vLLM CPU image, pulled by digest, then the weights of both models at their
       pinned revisions into VL_HF_DIR (downloaded inside the pinned image). These run
       in the background on the host; the deploy polls them and prints progress.
    3. ``vl-setup.sh units``: the systemd units (VL_SERVERS), restarted only when
       they changed or are not running, and a wait for each server's /health. A
       restart or a container that is not running fails the step at once.
    4. /health through the middleware from the Backend, then
       scripts/backend-checks/vl_smoke_check.py on the Backend: one picture
       classification (JSON with labels) and one embedding (768 floats) through the
       middleware.

    Every part is a no-op on a converged host.
    """
    ssm = session.client("ssm")
    wait_for_ssm(ssm, instance_id)
    gemma, embed = VL_SERVERS["gemma"], VL_SERVERS["embed"]

    info("Uploading vl-setup.sh and the vLLM systemd units ...")
    setup_src = VL_SCRIPTS_DIR / "vl-setup.sh"
    if not setup_src.is_file():
        raise StepError(f"Missing host script: {setup_src}")
    ssm_put_file(ssm, instance_id, VL_SETUP_REMOTE, setup_src.read_bytes(), "0755",
                 comment="pii-fw-vl-setup")
    for server in (gemma, embed):
        ssm_put_file(ssm, instance_id, f"{VL_STAGE}/{server['unit']}",
                     vllm_systemd_unit(server).encode(), "0644",
                     comment=f"pii-fw-vl-unit-{server['container']}")

    info("Preparing the VL host (other model server removal, Docker) ...")
    status, out, serr = ssm_run(ssm, instance_id, _vl_setup_cmd(["prepare"], {}),
                                timeout=TIMEOUTS["vl_prepare"], comment="pii-fw-vl-prepare")
    for line in (out or "").splitlines():
        if line.startswith("[vl-setup] removed"):
            print(f"    {line}")
    line = _vl_line(out, "VL_PREPARE=")
    if status != "Success" or not line.startswith("VL_PREPARE=PASS"):
        raise StepError(
            f"Preparing the VL host failed ({status}).\n{serr or out}",
            f"On {instance_id}: bash {VL_SETUP_REMOTE} prepare (as root) shows the reason.",
        )
    ok(f"VL host prepared: {line.split(' ', 1)[-1]}.")
    if "cpu0_siblings=0,8" not in line:
        warn("vCPU 0's sibling thread is not vCPU 8 on this host: the cpusets in "
             "VL_SERVERS assume that layout, so the two servers may share cores.")

    info(f"Pulling {VLLM_IMAGE_TAG} by digest ({VLLM_IMAGE_DIGEST[:19]}...) ...")
    _vl_wait_jobs(ssm, instance_id, [
        ("vLLM image", "image", {}, TIMEOUTS["vllm_image_pull"]),
    ])
    info(f"Downloading the weights at their pinned revisions: {gemma['hf_repo']} "
         f"(about {gemma['download_gb']} GB) and {embed['hf_repo']} "
         f"(about {embed['download_gb']} GB) ...")
    _vl_wait_jobs(ssm, instance_id, [
        (f"{gemma['hf_repo']}@{gemma['hf_revision'][:7]}", "weights", _weights_env(gemma),
         TIMEOUTS["vl_weights"]),
        (f"{embed['hf_repo']}@{embed['hf_revision'][:7]}", "weights", _weights_env(embed),
         TIMEOUTS["embedding_weights"]),
    ])

    running = (gemma, embed)

    info("Starting " + ", ".join(f"{s['unit']} (127.0.0.1:{s['port']})" for s in running)
         + ", then waiting for /health ...")
    servers = " ".join(f"{s['unit']}:{s['container']}:{s['port']}" for s in running)
    units_env = {"STAGE": VL_STAGE, "SERVERS": servers,
                 "HEALTH_TIMEOUT": str(TIMEOUTS["vl_ready"] - SSM_POLL_GRACE_S * 2)}
    status, out, serr = ssm_run(ssm, instance_id, _vl_setup_cmd(["units"], units_env),
                                timeout=TIMEOUTS["vl_ready"], comment="pii-fw-vl-units")
    for line in (out or "").splitlines():
        if line.startswith("[vl-setup]"):
            print(f"    {line}")
    line = _vl_line(out, "VL_UNITS=")
    if status != "Success" or not line.startswith("VL_UNITS=PASS"):
        raise StepError(
            f"The vLLM servers did not become ready ({line or status}).\n"
            f"{'' if line else (serr or out)}",
            f"On {instance_id}: "
            + " and ".join(f"journalctl -u {s['unit']} -n 80" for s in running) + ".",
        )
    ok(f"vLLM servers ready on {instance_id} ({line.split(' ', 1)[-1]}).")

    info("Verifying /health through the auth middleware (from the Backend, with its "
         "own M2M token) ...")
    verify_through_middleware(session, instance_id, "Gemma-VL", backend_id=backend_id,
                              path="/health", attempts=30, delay=10)
    smoke_vl_through_middleware(session, instance_id, backend_id)


def smoke_vl_through_middleware(session, instance_id: str, backend_id: str | None) -> None:
    """One picture classification and one embedding through the VL host's middleware,
    run ON THE BACKEND with its own M2M token (scripts/backend-checks/vl_smoke_check.py)."""
    if not backend_id:
        warn("[Gemma-VL] no deployed Backend app to run the smoke check from; the "
             "picture classification and embedding paths were NOT verified.")
        return
    ssm = session.client("ssm")
    ip = _instance_private_ip(session, instance_id, "Gemma-VL")
    base = f"http://{ip}:{INFERENCE_LISTEN_PORT}"
    wait_for_ssm(ssm, backend_id)
    remote = _ship_backend_check(ssm, backend_id, "vl_smoke_check.py")
    cmd = _backend_check_cmd(remote, base, DEFAULT_VISION_MODEL_ID, DEFAULT_EMBEDDING_MODEL_ID)
    info("Smoke check through the middleware (picture classification + embedding) ...")
    status, out, serr = ssm_run(ssm, backend_id, cmd, timeout=TIMEOUTS["vl_smoke"],
                                comment="pii-fw-vl-smoke")
    line = _vl_line(out, "VL_SMOKE=")
    if status != "Success" or not line.startswith("VL_SMOKE=PASS"):
        raise StepError(
            f"[Gemma-VL] smoke check through the middleware failed "
            f"({line or status}).",
            f"On {instance_id}: journalctl -u {VL_SERVERS['gemma']['unit']} -n 80, "
            f"journalctl -u {VL_SERVERS['embed']['unit']} -n 80 and "
            f"journalctl -u {INFERENCE_AUTH_SERVICE} -n 50.",
        )
    ok(f"[Gemma-VL] {line.split(' ', 1)[-1]} (through the middleware, Backend's token).")


# Inline inference model servers (pushed to the hosts via SSM). These are plain
# strings (NOT f-strings) so their braces are literal Python source.
_GLINER_SERVER_PY = '''#!/usr/bin/env python3
"""PII Firewall - GLiNER PII detection model server (binds 127.0.0.1:8001).

Fronted by backend/auth_middleware.py on :8000, so it is unreachable except through the
authenticated proxy. Deployed by scripts/deploy.py. Config comes from the environment
(see /etc/pii-detect-model.env)."""
import logging
import os
from typing import List, Optional

import uvicorn
from fastapi import FastAPI
from gliner import GLiNER
from pydantic import BaseModel

import log_safety

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO").upper())
# An error that escapes a request is answered 500 by Starlette and logged by uvicorn;
# log_safety (shipped next to this file) keeps only its class name in that record.
log_safety.install(log_safety.SERVER_LOGGERS)
log = logging.getLogger("pii_firewall.gliner")

# What loading or running a GLiNER model can raise: torch (RuntimeError), Hugging
# Face Hub and file access (OSError), a missing package (ImportError), bad shapes or
# settings (ValueError, TypeError, KeyError, IndexError), and ONNX Runtime's own
# classes, which derive from Exception directly.
MODEL_ERRORS = (RuntimeError, OSError, ImportError, ValueError, TypeError, KeyError,
                IndexError)
try:
    from onnxruntime.capi.onnxruntime_pybind11_state import (
        EngineError, EPFail, Fail, InvalidArgument, InvalidGraph, InvalidProtobuf,
        ModelLoaded, NoModel, NoSuchFile, RuntimeException,
    )
except ImportError:
    log.debug("ONNX Runtime error classes are not available.")
else:
    MODEL_ERRORS += (EngineError, EPFail, Fail, InvalidArgument, InvalidGraph,
                     InvalidProtobuf, ModelLoaded, NoModel, NoSuchFile, RuntimeException)

MODEL_ID = os.environ.get("MODEL_ID", "urchade/gliner_multi_pii-v1")
LISTEN_HOST = os.environ.get("LISTEN_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("LISTEN_PORT", "8001"))
DEFAULT_THRESHOLD = float(os.environ.get("GLINER_THRESHOLD", "0.5"))
# Which runtime serves, decided on this host at deploy time by
# scripts/pii-detect/gliner_runtime_check.py (torch | onnx-fp32 | onnx-fp16).
REQUESTED_RUNTIME = (os.environ.get("GLINER_SERVING_RUNTIME") or "torch").strip().lower()
ONNX_DIR = os.environ.get("GLINER_ONNX_DIR", "")
ONNX_FILE = os.environ.get("GLINER_ONNX_FILE", "model.onnx")
DEFAULT_LABELS = [x.strip() for x in os.environ.get(
    "GLINER_LABELS",
    # Fallback only: deploy.py always sets GLINER_LABELS explicitly from
    # DEFAULT_GLINER_LABELS. Kept in step with it so a hand-started server still
    # covers the taxonomy the admin console offers policies for.
    "person,first name,last name,middle name,username,date of birth,age,gender,"
    "national id,turkish identification number,social security number,"
    "passport number,driver license number,tax identification number,"
    "email,phone number,address,street address,zip code,city,state,country,url,"
    "iban,credit card number,cvv,card expiration date,bank account number,"
    "swift code,password,pin,ip address,mac address,license plate,"
    "vehicle identification number,medical record number,organization",
).split(",") if x.strip()]

app = FastAPI(title="PII Firewall GLiNER", version="1.0")
_model: Optional[GLiNER] = None
# The runtime actually serving. It differs from REQUESTED_RUNTIME only if the ONNX
# graph failed to load here; every response reports it, and the Backend keys its
# detection cache on it, so a fallback can never serve results cached for the other.
_serving_runtime = "torch"


def get_model() -> GLiNER:
    global _model, _serving_runtime
    if _model is None:
        if REQUESTED_RUNTIME.startswith("onnx") and ONNX_DIR:
            try:
                log.info("loading GLiNER %s from ONNX (%s) ...", MODEL_ID, REQUESTED_RUNTIME)
                _model = GLiNER.from_pretrained(ONNX_DIR, load_onnx_model=True,
                                                onnx_model_file=ONNX_FILE,
                                                load_tokenizer=True)
                _serving_runtime = REQUESTED_RUNTIME
            except MODEL_ERRORS as exc:
                log.error("ONNX model failed to load; serving PyTorch instead (%s).",
                          type(exc).__name__)
        if _model is None:
            log.info("loading GLiNER model %s (PyTorch) ...", MODEL_ID)
            _model = GLiNER.from_pretrained(MODEL_ID)
            _serving_runtime = "torch"
        log.info("GLiNER model loaded (runtime=%s).", _serving_runtime)
    return _model


class DetectRequest(BaseModel):
    text: str
    labels: Optional[List[str]] = None
    threshold: Optional[float] = None


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID, "loaded": _model is not None,
            "runtime": _serving_runtime if _model is not None else None}


@app.post("/detect")
def detect(req: DetectRequest):
    text = req.text or ""
    model = get_model()
    if not text.strip():
        return {"entities": [], "model": MODEL_ID, "runtime": _serving_runtime}
    labels = req.labels or DEFAULT_LABELS
    threshold = req.threshold if req.threshold is not None else DEFAULT_THRESHOLD
    spans = model.predict_entities(text, labels, threshold=threshold)
    entities = [
        {
            "type": str(s.get("label", "OTHER")).upper().replace(" ", "_"),
            "text": s.get("text", ""),
            "start": s.get("start"),
            "end": s.get("end"),
            "score": round(float(s.get("score", 0.0)), 4),
        }
        for s in spans
    ]
    entities.sort(key=lambda e: e["start"] if e["start"] is not None else 0)
    return {"entities": entities, "model": MODEL_ID, "runtime": _serving_runtime}


if __name__ == "__main__":
    if os.environ.get("GLINER_PRELOAD", "1").lower() in ("1", "true", "yes"):
        try:
            get_model()
        except MODEL_ERRORS as exc:
            log.error("GLiNER preload failed; will retry on first request (%s).",
                      type(exc).__name__)
    uvicorn.run(app, host=LISTEN_HOST, port=LISTEN_PORT, log_level="info")
'''


# ---------------------------------------------------------------------------
# Steps 6g and 10 — PostgreSQL on the Vault instance, credentials from Vault
#
#   PostgreSQL 16   listens on <vault private ip>:5432 and 127.0.0.1:5432, ssl = on
#                   with this deploy's certificate, pg_hba hostssl + scram-sha-256
#                   only: the Backend's IP for the app database, 127.0.0.1 for
#                   Vault's own role. No non-TLS TCP line. The security group admits
#                   5432 from the Backend security group only.
#   Vault           database secrets engine (vault-setup.sh configure-database):
#                   database/creds/piifw-app creates a login role, default_ttl 1h,
#                   max_ttl 24h.
#   Backend         reads the credential after its Vault JWT login and connects with
#                   sslmode=verify-full and the deploy CA (backend/db_connection.py).
# ---------------------------------------------------------------------------
def _rulesdb_schema_sql() -> str:
    """Load the RulesDB DDL from backend/rulesdb/models.py (the single source of
    truth) as a SQL script, without importing the whole package (which would pull
    in the client). Uses create_all_sql(), the same DDL RulesDBClient.ensure_schema
    runs."""
    import importlib.util

    models_path = SRC_DIR / "rulesdb" / "models.py"
    if not models_path.is_file():
        raise StepError(f"RulesDB models not found: {models_path}")
    spec = importlib.util.spec_from_file_location("_pf_rulesdb_models", models_path)
    if spec is None or spec.loader is None:
        raise StepError(f"Could not load RulesDB DDL from {models_path}: no module loader")
    module = importlib.util.module_from_spec(spec)
    try:
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module.create_all_sql()
    # What executing models.py and calling create_all_sql() can raise: a missing or
    # unreadable import (ImportError, OSError), a syntax problem (SyntaxError) and a
    # missing or changed function (AttributeError, TypeError, ValueError, KeyError).
    except (ImportError, OSError, SyntaxError, AttributeError, TypeError, ValueError,
            KeyError) as exc:
        raise StepError(f"Could not load RulesDB DDL from {models_path}: {exc}") from exc


def resolve_backend_subnet_cidr(session, args, outputs: dict, backend_id: str) -> str:
    """The private subnet that hosts the Backend (Vault's token_bound_cidrs).
    Resolved from the PrivateSubnetId output, then the Backend instance's own subnet,
    then (last resort) the VPC CIDR."""
    ec2 = session.client("ec2")
    subnet_id = get_output(outputs, "PrivateSubnetId")
    if not subnet_id and backend_id and backend_id != "None":
        try:
            d = ec2.describe_instances(InstanceIds=[backend_id])
            subnet_id = d["Reservations"][0]["Instances"][0]["SubnetId"]
        except (ClientError, IndexError, KeyError):
            subnet_id = ""
    if subnet_id:
        try:
            resp = ec2.describe_subnets(SubnetIds=[subnet_id])
            cidr = resp["Subnets"][0]["CidrBlock"]
            info(f"Backend subnet {subnet_id} CIDR {cidr}.")
            return cidr
        except (ClientError, IndexError, KeyError) as exc:
            warn(f"Could not resolve subnet {subnet_id} CIDR ({exc}); trying the VPC CIDR.")
    try:
        vpc_id = get_output(outputs, "VpcId")
        if vpc_id:
            resp = ec2.describe_vpcs(VpcIds=[vpc_id])
            cidr = resp["Vpcs"][0]["CidrBlock"]
            warn(f"Falling back to the VPC CIDR {cidr} (broader than the Backend "
                 "subnet, still in-VPC only).")
            return cidr
    except (ClientError, IndexError, KeyError):
        pass
    raise StepError(
        "Could not determine the Backend subnet CIDR (private subnet / VPC).",
        "Check the stack outputs (PrivateSubnetId / VpcId) and the deploy "
        "credentials' ec2:Describe* permissions.",
    )


def _vault_private_ip(session, vault_id: str) -> str:
    return _instance_private_ip(session, vault_id, "Vault")


def _db_url(vault_ip: str) -> str:
    """libpq URL the Backend uses to reach PostgreSQL on the Vault host.

    No user and no password: both are a Vault-issued credential that
    ``backend/db_connection.py`` supplies for every new connection, so the URL holds
    no secret and is safe to print. ``sslmode=verify-full`` with an explicit
    ``sslrootcert`` checks the certificate chain AND that the SAN matches
    ``vault_ip`` before the password is sent.
    """
    return (f"postgresql://{vault_ip}:{DB_PORT}/{DB_NAME}"
            f"?sslmode=verify-full&sslrootcert={BACKEND_DB_CA}")


def _print_db_wiring_hint(vault_ip: str) -> None:
    """Tell the operator how to wire the Backend by hand (the URL carries no secret)."""
    url = _db_url(vault_ip)
    warn("Backend NOT auto-wired. To use PostgreSQL, set on /etc/pii-firewall.env "
         f"and restart {BACKEND_SERVICE} (also install psycopg into the venv: "
         f"{BACKEND_VENV}/bin/pip install '{PSYCOPG_SPEC}' '{PSYCOPG_POOL_SPEC}'):")
    print(f"    RULESDB_URL={url}")
    print(f"    VECTORDB_URL={url}")
    warn(f"Copy the Vault host's CA certificate to {BACKEND_DB_CA} on the Backend and "
         "make sure VAULT_ADDR is set there: the Backend reads its database credential "
         f"from Vault (database/creds/{DB_CREDS_ROLE}).")


def _report_pgvector(out: str | None) -> None:
    """Echo pgvector.sh's own lines (build-log tail, psql error; never secrets) and
    turn its PGVECTOR_WARN marker into a deploy warning. Never raises: pgvector is
    optional (semantic rules), so a failure must not stop the deploy."""
    lines = [ln for ln in (out or "").splitlines()
             if ln.startswith(("pgvector:", "PGVECTOR_"))]
    for line in lines:
        print(f"    {line}")
    if any(ln.startswith("PGVECTOR_WARN") for ln in lines):
        warn("pgvector is not available on the Vault host; the semantic rules engine "
             "stays off (see the lines above). The policy DB is unaffected.")


def _pg_hba(backend_ip: str) -> list[str]:
    """pg_hba.conf lines: local peer for the postgres admin, TLS + scram-sha-256 for
    the Backend's IP (app database) and for Vault's own role on 127.0.0.1. No non-TLS
    TCP line."""
    if not re.match(r"^(\d{1,3}\.){3}\d{1,3}$", backend_ip):
        raise StepError(f"Unsafe Backend IP for pg_hba: {backend_ip!r}")
    return [
        "# Managed by pii-firewall scripts/deploy.py (original: pg_hba.conf.pii-firewall.bak)",
        "local   all             postgres                                peer",
        f"hostssl {DB_NAME}           all             {backend_ip}/32       scram-sha-256",
        f"hostssl {DB_NAME}           {VAULT_DB_ADMIN_ROLE}     127.0.0.1/32            scram-sha-256",
    ]


# Vault's own PostgreSQL role (vault-setup.sh configure-database creates it).
VAULT_DB_ADMIN_ROLE = "piifw_vault"
# A database gate service that a stack may still run on the Vault host's 5432;
# step 6g stops and removes it before PostgreSQL is restarted there.
DB_GATE_SERVICE = "pii-firewall-db-proxy.service"


def deploy_database_credentials(session, args, vault_id: str, backend_id: str,
                                outputs: dict,
                                tls: tuple[str, bytes] | None = None,
                                keycloak: dict | None = None) -> tuple[str, bytes]:
    """Step 6g: everything the Backend needs from the database side before step 7
    switches it to a new release, whose startup reads ``database/creds/piifw-app``.

    Order matters: the certificates are issued FIRST (1/6), because PostgreSQL will
    not start with ``ssl = on`` until its certificate and key are on disk.

    1/6 the per-deploy CA + server certificates: ``tls`` = ``(vault_ip, ca_cert)``
        from step 6b, which issued them; otherwise (--skip-vault) issued here ON the
        Vault host (scripts/vault/tls.sh); only the public CA cert comes back
    2/6 install PostgreSQL 16 and initdb
    3/6 stop and remove a database gate service that holds 5432, then ssl = on,
        listen on the private IP + 127.0.0.1:5432, pg_hba hostssl scram-sha-256 for
        the Backend's IP and Vault's role only
    4/6 restart and wait for it
    5/6 the NOLOGIN group role and the piifw database it owns
    6/6 the Backend's Vault policy and the Vault database secrets engine
        (vault-setup.sh configure-database: connection, role piifw-app,
        pg_signal_backend, rotate-root); then the CA on the Backend and (unless
        --skip-app-deploy) RULESDB_URL/VECTORDB_URL with sslmode=verify-full and no
        credential. No restart: step 7 starts the app with these settings.

    pgvector, the RulesDB schema and the Backend -> DB end-to-end check are step 10
    (:func:`deploy_database_schema`). Runs the same on a blank host and on a
    configured one (a replaced Vault host comes up with a fresh Vault and an empty
    PostgreSQL). Returns ``(vault_ip, ca_cert)`` for step 10.
    """
    # DB_NAME is interpolated into the psql heredoc below (a shell command, not a
    # driver query); re-assert it is a strict SQL identifier right before use.
    if not re.match(r"^[a-z_][a-z0-9_]*$", DB_NAME):
        raise StepError(f"Unsafe DB_NAME: {DB_NAME!r}")
    if not vault_id or vault_id == "None":
        raise StepError(
            "No Vault instance id in stack outputs (VaultInstanceId).",
            "Confirm the stack created the Vault instance and exposes VaultInstanceId.",
        )
    if not backend_id or backend_id == "None":
        raise StepError("No Backend instance id: pg_hba.conf admits the Backend's IP only.")
    for script in (TLS_SCRIPT, VAULT_SETUP_SCRIPT):
        if not script.is_file():
            raise StepError(f"Missing host script: {script}")

    ssm = session.client("ssm")
    wait_for_ssm(ssm, vault_id)
    backend_ip = _instance_private_ip(session, backend_id, "Backend")

    # -- 1/6 the TLS material ON the Vault host ------------------------------
    # Needed before anything touches PostgreSQL: ssl = on is a start-up requirement,
    # not a runtime toggle, so the files have to be there first. Every private key
    # is generated on the host; the CA key is deleted after signing. The output
    # carries the public CA certificate and nothing else.
    if tls is None:
        vault_ip, ca_cert = _issue_vault_host_tls(session, ssm, vault_id)
    else:
        vault_ip, ca_cert = tls
        info(f"Reusing this deploy's TLS material from step 6b ({vault_ip}).")

    # -- 2/6 install PostgreSQL 16 + initdb -----------------------------------
    info("Installing PostgreSQL 16 and initializing the data dir ...")
    install_pg = [
        "set -e",
        "dnf install -y postgresql16-server postgresql16-contrib",
        # /var/lib/pgsql may be the LUKS mount from step 6c, created before the
        # postgres user existed; it is PostgreSQL's home and must be its own, 0700.
        f"chown postgres:postgres {_shq(os.path.dirname(PGDATA))}",
        f"chmod 0700 {_shq(os.path.dirname(PGDATA))}",
        f"if [ ! -f {PGDATA}/PG_VERSION ]; then postgresql-setup --initdb; fi",
    ]
    status, out, serr = ssm_run(ssm, vault_id, install_pg, timeout=TIMEOUTS["postgres_install"],
                                comment="pii-fw-pg-install")
    for line in (out or "").strip().splitlines()[-4:]:
        print(f"    {line}")
    if status != "Success":
        raise StepError(
            f"PostgreSQL install/init failed ({status}).\n{serr or out}",
            f"SSM to {vault_id} and check the dnf output / journalctl -u {PG_SERVICE}.",
        )

    # -- 3/6 configure pg_hba.conf + postgresql.conf ------------------------
    info(f"Configuring TLS, hostssl scram-sha-256 for {backend_ip} only, and listening "
         f"on {vault_ip}:{DB_PORT} + 127.0.0.1:{DB_PORT} ...")
    configure = [
        "set -e",
        # PostgreSQL owns port 5432 on this host; no other unit may hold it. A stack
        # set up with the database gate service has it running there: stop and
        # remove it before PostgreSQL is restarted on 5432 (4/6).
        f"if systemctl list-unit-files {DB_GATE_SERVICE} >/dev/null 2>&1; then "
        f"systemctl disable --now {DB_GATE_SERVICE} >/dev/null 2>&1 || true; "
        f"rm -f /etc/systemd/system/{DB_GATE_SERVICE}; "
        "systemctl daemon-reload; echo DB_GATE_REMOVED; fi",
        "rm -rf /opt/pii-firewall-db /etc/pii-firewall/db",
        f"HBA={PGDATA}/pg_hba.conf",
        f"CONF={PGDATA}/postgresql.conf",
        '[ -f "$HBA.pii-firewall.bak" ] || cp -a "$HBA" "$HBA.pii-firewall.bak"',
        '[ -f "$CONF.pii-firewall.bak" ] || cp -a "$CONF" "$CONF.pii-firewall.bak"',
        # Minimal pg_hba: peer for the postgres admin over the local socket (so
        # deploy.py's own psql calls keep working and the host can never be locked
        # out), then TLS-only TCP lines. "hostssl" rather than "host" makes an
        # unencrypted TCP connection impossible.
        "cat > \"$HBA\" <<'HBA_EOF'",
        *_pg_hba(backend_ip),
        "HBA_EOF",
        'chmod 600 "$HBA"',
        'chown postgres:postgres "$HBA" 2>/dev/null || true',
        # PostgreSQL will not start unless its TLS key is owned by the postgres user.
        # The user exists now (2/6), so this must succeed.
        f"chown postgres:postgres {_shq(DB_TLS_PG_KEY)} {_shq(DB_TLS_PG_CERT)}",
        f"chmod 0600 {_shq(DB_TLS_PG_KEY)}",
        # Managed block (idempotent; a later occurrence in postgresql.conf overrides
        # earlier defaults).
        "sed -i '/# BEGIN pii-firewall/,/# END pii-firewall/d' \"$CONF\"",
        "cat >> \"$CONF\" <<'CONF_EOF'",
        "# BEGIN pii-firewall",
        f"listen_addresses = '{vault_ip},127.0.0.1'",
        f"port = {DB_PORT}",
        "password_encryption = 'scram-sha-256'",
        # The certificate's SAN carries the private IP (the Backend's verify-full)
        # and 127.0.0.1 (Vault's own verify-full connection on this host).
        "ssl = on",
        f"ssl_cert_file = '{DB_TLS_PG_CERT}'",
        f"ssl_key_file = '{DB_TLS_PG_KEY}'",
        "ssl_min_protocol_version = 'TLSv1.2'",
        "# END pii-firewall",
        "CONF_EOF",
    ]
    status, out, serr = ssm_run(ssm, vault_id, configure, timeout=180,
                                comment="pii-fw-pg-configure")
    if status != "Success":
        raise StepError(f"PostgreSQL configuration failed ({status}).\n{serr or out}")
    if "DB_GATE_REMOVED" in (out or ""):
        info(f"Stopped and removed {DB_GATE_SERVICE} (PostgreSQL listens on {DB_PORT}).")

    # -- 4/6 (re)start PostgreSQL and wait for it ----------------------------
    info(f"Enabling + (re)starting {PG_SERVICE} ...")
    start_pg = [
        "set -e",
        "systemctl daemon-reload",
        f"systemctl enable {PG_SERVICE} >/dev/null 2>&1 || true",
        # restart (not just start) so config changes apply on re-runs too.
        f"systemctl restart {PG_SERVICE}",
        f"for i in $(seq 1 30); do sudo -u postgres psql -p {DB_PORT} "
        "-tAqc 'SELECT 1;' >/dev/null 2>&1 && { echo READY; break; }; sleep 1; done",
        f"sudo -u postgres psql -p {DB_PORT} -tAqc 'SELECT 1;' >/dev/null 2>&1",
        f"systemctl is-active {PG_SERVICE}",
        f"ss -ltn | grep -q '{vault_ip}:{DB_PORT} ' || "
        f"{{ echo 'PostgreSQL not listening on {vault_ip}:{DB_PORT}'; exit 1; }}",
        f"ss -ltn | grep -q '127.0.0.1:{DB_PORT} ' || "
        f"{{ echo 'PostgreSQL not listening on 127.0.0.1:{DB_PORT}'; exit 1; }}",
    ]
    status, out, serr = ssm_run(ssm, vault_id, start_pg, timeout=300,
                                comment="pii-fw-pg-start")
    if status != "Success" or "active" not in (out or ""):
        raise StepError(
            f"PostgreSQL did not come up on {vault_ip}:{DB_PORT} ({status}).\n{serr or out}",
            f"Check: journalctl -u {PG_SERVICE} -n 50 on {vault_id}.",
        )
    ok(f"PostgreSQL active on {vault_ip}:{DB_PORT} and 127.0.0.1:{DB_PORT} (TLS only) "
       f"({vault_id}).")

    # -- 5/6 group role + database ---------------------------------------------
    info(f"Creating the NOLOGIN group role {DB_USER} and the database {DB_NAME} ...")
    create_db = [
        "set -e",
        # Role and database names travel as psql variables and are quoted by
        # format('%I'), so no identifier is interpolated into the SQL text.
        f"sudo -u postgres psql -p {DB_PORT} -X -v ON_ERROR_STOP=1 "
        f"-v role={_shq(DB_USER)} -v db={_shq(DB_NAME)} <<'SQL'",
        "SELECT format('CREATE ROLE %I NOLOGIN', :'role')",
        "WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'role')",
        "\\gexec",
        "SELECT format('ALTER ROLE %I NOLOGIN PASSWORD NULL', :'role')",
        "\\gexec",
        "SELECT format('CREATE DATABASE %I OWNER %I', :'db', :'role')",
        "WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = :'db')",
        "\\gexec",
        "SQL",
        # The group role can create objects in the public schema (PG15+ safe).
        f"sudo -u postgres psql -p {DB_PORT} -d {DB_NAME} -v ON_ERROR_STOP=1 "
        f"-c 'GRANT ALL ON SCHEMA public TO {DB_USER};'",
    ]
    status, out, serr = ssm_run(ssm, vault_id, create_db, timeout=TIMEOUTS["db_command"],
                                comment="pii-fw-pg-createdb")
    for line in (out or "").strip().splitlines()[-6:]:
        print(f"    {line}")
    if status != "Success":
        raise StepError(
            f"Creating the {DB_NAME} database/role failed ({status}).\n{serr or out}",
            f"Check: journalctl -u {PG_SERVICE} -n 50 on {vault_id}.",
        )
    ok(f"Database {DB_NAME} owned by group role {DB_USER} (NOLOGIN).")
    state["postgres_deployed"] = True
    save_state()

    # -- 6/6 the Backend's Vault policy + the database secrets engine ----------
    info(f"Configuring Vault's database secrets engine (role {DB_CREDS_ROLE}: "
         "default_ttl 1h, max_ttl 24h) and the Backend's policy for "
         f"database/creds/{DB_CREDS_ROLE} ...")
    ssm_put_file(ssm, vault_id, VAULT_SETUP_REMOTE, VAULT_SETUP_SCRIPT.read_bytes(), "0700",
                 comment="pii-fw-vault-setup-script")
    status, out, serr = ssm_run(ssm, vault_id, [
        "set -e",
        f"export DB_NAME={_shq(DB_NAME)}",
        f"export DB_GROUP_ROLE={_shq(DB_USER)}",
        f"export PG_PORT={DB_PORT}",
        f"bash {_shq(VAULT_SETUP_REMOTE)} configure-database",
    ], timeout=TIMEOUTS["db_command"], comment="pii-fw-vault-database")
    for line in (out or "").strip().splitlines()[-4:]:
        print(f"    {line}")
    if (status != "Success" or "VAULT_DB_CONFIGURED" not in (out or "")
            or "ROOT_TOKEN_REVOKED" not in (out or "")):
        raise StepError(
            f"Vault database secrets engine configuration failed ({status}).\n{serr or out}",
            f"On {vault_id}: journalctl -u vault -n 50 and journalctl -u {PG_SERVICE} -n 50.",
        )
    state["db_endpoint"] = f"{vault_ip}:{DB_PORT}"
    save_state()
    ok(f"Vault issues PostgreSQL credentials at database/creds/{DB_CREDS_ROLE}.")

    # -- the Backend's settings: the CA + RULESDB_URL/VECTORDB_URL --------------
    if args.skip_app_deploy:
        warn("--skip-app-deploy set: not wiring the Backend DB URLs (the bootstrap "
             "app ships no rulesdb/vectordb packages).")
        _print_db_wiring_hint(vault_ip)
        return vault_ip, ca_cert
    # The Backend verifies PostgreSQL's certificate, so it needs the CA - and ONLY
    # the CA. No private key and no database password ever reach this host.
    info(f"Shipping the deploy CA certificate to the Backend ({BACKEND_DB_CA}) ...")
    wait_for_ssm(ssm, backend_id)
    _ship_backend_ca(ssm, backend_id, ca_cert)
    _write_backend_db_env(ssm, backend_id, vault_ip)
    return vault_ip, ca_cert


def _write_backend_db_env(ssm, backend_id: str, vault_ip: str) -> None:
    """RULESDB_URL/VECTORDB_URL (sslmode=verify-full, no credential) and DB_CREDS_ROLE
    in the Backend env file. No restart: step 7 (re)starts the app."""
    db_url = _db_url(vault_ip)
    info("Writing RULESDB_URL/VECTORDB_URL/DB_CREDS_ROLE on the Backend (applied when "
         "step 7 starts the app) ...")
    cmds = [
        "set -e",
        f"ENVF={_shq(BACKEND_ENV_FILE)}",
        f"URL={_shq(db_url)}",
        'touch "$ENVF"',
        'chmod 600 "$ENVF"',
        "sed -i '/^RULESDB_URL=/d;/^VECTORDB_URL=/d;/^DB_CREDS_ROLE=/d' \"$ENVF\"",
        'printf \'RULESDB_URL=%s\\n\' "$URL" >> "$ENVF"',
        'printf \'VECTORDB_URL=%s\\n\' "$URL" >> "$ENVF"',
        f"printf 'DB_CREDS_ROLE=%s\\n' {_shq(DB_CREDS_ROLE)} >> \"$ENVF\"",
        "echo DB_ENV_WIRED",
    ]
    status, out, serr = ssm_run(ssm, backend_id, cmds, timeout=TIMEOUTS["short_command"],
                                comment="pii-fw-backend-db-env")
    if status != "Success" or "DB_ENV_WIRED" not in (out or ""):
        raise StepError(f"Writing the Backend DB URLs failed ({status}).\n{serr or out}")
    ok(f"Backend DB settings written (RULESDB_URL/VECTORDB_URL -> "
       f"{vault_ip}:{DB_PORT}/{DB_NAME}, sslmode=verify-full, Vault credentials).")


def deploy_database_schema(session, args, vault_id: str, backend_id: str,
                           vault_ip: str) -> None:
    """Step 10, after the app (step 7): pgvector, the RulesDB schema from the app's
    code, and the Backend -> DB end-to-end check.

    1/3 pgvector (scripts/postgres/pgvector.sh: build + install the pinned release,
        then CREATE/ALTER EXTENSION in the database). Fail-soft: only the semantic
        rules and the vector DB need it, never the policy DB.
    2/3 the RulesDB schema (backend/rulesdb/models.py, including the semantic table
        when pgvector is there), owned by the group role. IF NOT EXISTS DDL.
    3/3 (unless --skip-app-deploy) restart the Backend so its startup schema init
        sees pgvector, then the end-to-end check ON THE BACKEND (Vault JWT login ->
        database/creds -> TLS verify-full -> ensure_schema + SELECT 1).
    """
    # DB_NAME reaches psql's -d argument below; it must be a strict SQL identifier.
    if not re.match(r"^[a-z_][a-z0-9_]*$", DB_NAME):
        raise StepError(f"Unsafe DB_NAME: {DB_NAME!r}")
    if not vault_id or vault_id == "None":
        raise StepError("No Vault instance id in stack outputs (VaultInstanceId).")
    if not PGVECTOR_SCRIPT.is_file():
        raise StepError(f"Host script not found: {PGVECTOR_SCRIPT}")
    ssm = session.client("ssm")
    wait_for_ssm(ssm, vault_id)

    # -- 1/3 pgvector (best-effort) --------------------------------------------
    info("Installing pgvector and the vector extension (optional: semantic rules) ...")
    ssm_put_file(ssm, vault_id, PGVECTOR_REMOTE, PGVECTOR_SCRIPT.read_bytes(), "0700",
                 comment="pii-fw-pgvector-script")
    pgvector = [
        "set -e",
        # Build + install the pinned release, or a no-op when that version is
        # already installed. Fail-soft: it prints the real error and a
        # PGVECTOR_WARN line but exits 0.
        f"bash {_shq(PGVECTOR_REMOTE)} install",
        # CREATE EXTENSION IF NOT EXISTS + ALTER ... UPDATE (needs superuser).
        f"PG_PORT={DB_PORT} DB_NAME={_shq(DB_NAME)} "
        f"bash {_shq(PGVECTOR_REMOTE)} extension",
    ]
    status, out, serr = ssm_run(ssm, vault_id, pgvector, timeout=TIMEOUTS["postgres_install"],
                                comment="pii-fw-pgvector")
    _report_pgvector(out)
    if status != "Success":
        # pgvector.sh exits 0 on its own failures; a non-zero status is SSM/host level.
        warn(f"pgvector setup did not run cleanly ({status}); the semantic rules engine "
             f"stays off. {(serr or out or '')[-300:]}")

    # -- 2/3 the RulesDB schema (owned by the group role) -----------------------
    info("Creating the RulesDB schema (from backend/rulesdb/models.py) ...")
    # Run as postgres but SET ROLE to the group role first, so every table/index is
    # OWNED by pii_firewall; the Vault-issued login roles run as it. The DDL itself is
    # IF-NOT-EXISTS, so this is idempotent.
    schema_sql = f"SET ROLE {DB_USER};\n{_rulesdb_schema_sql()}\n"
    remote_sql = f"{REMOTE_STAGE_DIR}/rulesdb-schema.sql"
    ssm_put_file(ssm, vault_id, remote_sql, schema_sql.encode("utf-8"), "0644",
                 comment="pii-fw-pg-schema-file")
    run_schema = [
        "set -e",
        f"sudo -u postgres psql -p {DB_PORT} -d {DB_NAME} -v ON_ERROR_STOP=1 "
        f"-f {remote_sql}",
        f"rm -f {remote_sql}",
    ]
    status, out, serr = ssm_run(ssm, vault_id, run_schema, timeout=TIMEOUTS["db_command"],
                                comment="pii-fw-pg-schema")
    if status != "Success":
        raise StepError(
            f"RulesDB schema creation failed ({status}).\n{serr or out}",
            "The DDL comes from backend/rulesdb/models.py::create_all_sql().",
        )
    ok(f"RulesDB schema created in {DB_NAME} (owned by {DB_USER}).")

    # -- 3/3 the Backend -> DB end-to-end check ----------------------------------
    if args.skip_app_deploy:
        warn("--skip-app-deploy set: the Backend -> PostgreSQL path was NOT verified.")
        return
    verify_backend_db(session, backend_id, vault_ip)


def verify_backend_db(session, backend_id: str, vault_ip: str) -> None:
    """Restart the Backend and prove, ON THE BACKEND with the deployed client, the full
    path Vault JWT login -> database/creds -> TLS verify-full -> SELECT 1."""
    ssm = session.client("ssm")
    wait_for_ssm(ssm, backend_id)
    info(f"Restarting {BACKEND_SERVICE} (its startup schema init now sees pgvector) ...")
    restart = [
        "set -e",
        f"systemctl restart {BACKEND_SERVICE}",
        # Startup waits at most DB_STARTUP_WAIT_S (20 s) for the database.
        f"for _ in $(seq 1 {APP_HEALTH_WAIT_S // 3}); do "
        "curl -fsS --max-time 3 http://127.0.0.1:8000/health && break; sleep 3; done",
        "echo",
        f"systemctl is-active {BACKEND_SERVICE}",
    ]
    status, out, serr = ssm_run(ssm, backend_id, restart, timeout=TIMEOUTS["short_command"] + 60,
                                comment="pii-fw-backend-db-restart")
    if status != "Success" or "active" not in (out or ""):
        raise StepError(
            f"The Backend did not come back after the restart ({status}).\n{serr or out}",
            f"Check: journalctl -u {BACKEND_SERVICE} -n 50 on {backend_id}.",
        )

    # "DB_CREDS=vault" proves Vault issued a credential to this host's Vault token,
    # and "RULESDB_CONN_OK" proves a real SELECT 1 round-trips over TLS with it.
    info("Verifying the Backend reaches PostgreSQL with a Vault-issued credential "
         "(SELECT 1 over TLS) ...")
    remote = _ship_backend_check(ssm, backend_id, "db_e2e_check.py")
    verify = _backend_check_cmd(remote)
    status, out, serr = ssm_run(ssm, backend_id, verify, timeout=180,
                                comment="pii-fw-backend-db-verify")
    if (status != "Success"
            or "DB_CREDS=vault" not in (out or "")
            or "RULESDB_ENABLED True" not in (out or "")
            or "RULESDB_CONN_OK" not in (out or "")):
        raise StepError(
            f"Backend could not reach PostgreSQL with a Vault credential.\n"
            f"{(serr or out)[-800:]}",
            "Check, in order: the Backend can log in to Vault (VAULT_ADDR in "
            f"{BACKEND_ENV_FILE}); Vault issues database/creds/{DB_CREDS_ROLE} "
            "(journalctl -u vault on the Vault host); PostgreSQL listens on "
            f"{vault_ip}:{DB_PORT} and pg_hba.conf admits the Backend's IP; "
            f"{BACKEND_DB_CA} matches PostgreSQL's certificate. On {backend_id}: "
            f"journalctl -u {BACKEND_SERVICE} -n 50.",
        )
    state["backend_db_wired"] = True
    save_state()
    ok(f"Backend -> PostgreSQL verified ({vault_ip}:{DB_PORT}/{DB_NAME}, Vault "
       "credentials); policy + audit persist.")


# ---------------------------------------------------------------------------
# Step 6b — HashiCorp Vault on the Vault host
# ---------------------------------------------------------------------------
# Everything secret Vault needs is generated ON the Vault host by
# scripts/vault/vault-setup.sh: the unseal key and root token (`operator init`), the
# HMAC key and the LUKS keys (create-only writes from /dev/urandom), the AppRole
# secret id. The SSM commands below carry only public values (IPs, the pool's issuer
# URL, the M2M client id, a CIDR) and the script reports PASS/FAIL markers only.
VAULT_SETUP_SCRIPT = REPO_ROOT / "scripts" / "vault" / "vault-setup.sh"
VAULT_SETUP_REMOTE = f"{REMOTE_STAGE_DIR}/vault/vault-setup.sh"
# Pinned HashiCorp Vault release (installed from HashiCorp's Amazon Linux repo at
# deploy time; Vault is BUSL 1.1 and is not redistributed in this repository).
VAULT_VERSION = "2.2.1"
VAULT_PORT = 8200
VAULT_ROLE = "pii-firewall-backend"
VAULT_M2M_SCOPE = "pii-firewall/vault"
_COGNITO_POOL_ID_RE = re.compile(r"^[a-z]{2}-[a-z]+-\d_[A-Za-z0-9]+$")


def _issue_vault_host_tls(session, ssm, vault_id: str, *, csrs: dict | None = None,
                          keycloak_ip: str = "",
                          signed_out: dict | None = None) -> tuple[str, bytes]:
    """Issue this deploy's CA + server certificates ON the Vault host; return
    ``(vault_private_ip, public CA certificate)``.

    One issuance per deploy run: step 6b calls this and hands the result to step 6g
    (which only issues them itself under --skip-vault). Services already running
    with the previous deploy's certificates are reloaded so they serve the new ones
    (Vault and PostgreSQL re-read them on SIGHUP). The CA
    certificate is the only thing that comes back; every key stays on the host.

    Keycloak mode passes ``csrs`` (name -> PEM request, public) and ``keycloak_ip``:
    the same run signs them with the same CA (the CA key never outlives this call)
    and the signed certificates are returned in ``signed_out``.
    """
    if not TLS_SCRIPT.is_file():
        raise StepError(f"Missing TLS script: {TLS_SCRIPT}")
    ssm_put_file(ssm, vault_id, TLS_REMOTE, TLS_SCRIPT.read_bytes(),
                 "0700", comment="pii-fw-vault-tls-script")
    for name, csr in (csrs or {}).items():
        ssm_put_file(ssm, vault_id, f"{REMOTE_STAGE_DIR}/csr/{name}.csr", csr, "0644",
                     comment=f"pii-fw-csr-{name}")
    vault_ip = _vault_private_ip(session, vault_id)
    info(f"Issuing a per-deploy CA and server certificates ON the Vault host for "
         f"{vault_ip} (Vault, PostgreSQL) ...")
    tls_cmd = [
        "set -e",
        f"export TLS_DIR={_shq(DB_TLS_DIR)}",
        f"export STAGE_DIR={_shq(REMOTE_STAGE_DIR)}",
        *([f"export KEYCLOAK_IP={_shq(keycloak_ip)}"]
          if csrs and KEYCLOAK_CERT_NAME in csrs else []),
        *(["export SIGN_BACKEND_CLIENT=1"]
          if csrs and BACKEND_VAULT_CERT_NAME in csrs else []),
        f"bash {_shq(TLS_REMOTE)} tls {_shq(vault_ip)}",
        # Running services pick up the new certificates (no-ops on a first deploy).
        "if systemctl is-active --quiet vault.service; then systemctl reload vault.service; fi",
        "if systemctl is-active --quiet postgresql.service; then "
        "systemctl reload postgresql.service; fi",
    ]
    status, out, serr = ssm_run(ssm, vault_id, tls_cmd, timeout=180,
                                comment="pii-fw-vault-tls")
    if status != "Success" or "TLS_OK" not in (out or ""):
        raise StepError(
            f"Could not issue the TLS material on {vault_id} ({status}).\n{serr or out}",
            f"Check {DB_TLS_DIR} and that openssl is installed on the Vault host.",
        )
    ca_cert = _extract_ca_certificate(out)
    if csrs:
        signed = _extract_signed_certificates(out, set(csrs))
        if signed_out is not None:
            signed_out.update(signed)
        ok(f"Signed {', '.join(sorted(signed))} with the same CA (their keys never left "
           "their hosts).")
    ok(f"TLS material issued on the Vault host under {DB_TLS_DIR} (keys 0600, CA key "
       "discarded); public CA certificate read back.")
    return vault_ip, ca_cert


def _ship_backend_ca(ssm, backend_id: str, ca_cert: bytes) -> None:
    """Put the deploy CA certificate (public) on the Backend. It verifies both
    PostgreSQL and the Vault listener with it."""
    ssm_run(ssm, backend_id, ["set -e", f"install -d -m 0755 {_shq(DB_TLS_DIR)}"],
            timeout=120, comment="pii-fw-backend-tls-dir")
    ssm_put_file(ssm, backend_id, BACKEND_DB_CA, ca_cert, "0644",
                 comment="pii-fw-backend-ca")


def read_deploy_ca(session, vault_id: str) -> bytes:
    """The current deploy CA certificate (public) from the Vault host, for runs that
    skipped step 6b (--skip-vault) but still need it (keycloak mode)."""
    ssm = session.client("ssm")
    wait_for_ssm(ssm, vault_id)
    status, out, serr = ssm_run(ssm, vault_id, [
        "set -e",
        f"echo {_CA_BEGIN}",
        f"openssl x509 -in {_shq(DB_TLS_CA)}",
        f"echo {_CA_END}",
    ], timeout=60, comment="pii-fw-read-ca")
    if status != "Success":
        raise StepError(f"Could not read the deploy CA from {vault_id} ({status}).\n"
                        f"{serr or out}")
    return _extract_ca_certificate(out or "")


def _vault_step(ssm, vault_id: str, label: str, cmd: list[str], marker: str,
                timeout: int, hint: str) -> str:
    status, out, serr = ssm_run(ssm, vault_id, cmd, timeout=timeout,
                                comment=f"pii-fw-vault-{label}")
    for line in (out or "").strip().splitlines()[-4:]:
        print(f"    {line}")
    if status != "Success" or marker not in (out or ""):
        raise StepError(f"Vault {label} failed on {vault_id} ({status}).\n{serr or out}",
                        hint)
    return out or ""


def deploy_vault(session, args, vault_id: str, backend_id: str,
                 outputs: dict, *, keycloak: dict | None = None,
                 csrs: dict | None = None) -> tuple[str, bytes]:
    """Install, initialise, unseal and configure HashiCorp Vault on the Vault host,
    then point the Backend at it. Returns ``(vault_ip, ca_cert)`` for step 6g.

    Keycloak mode (``keycloak`` = :func:`keycloak_endpoints`, ``csrs`` from step 6a):
    the same TLS run signs the Keycloak and Backend requests, ``configure`` adds the
    certificate logins instead of the JWT role (that is step 6e, once Keycloak serves
    its JWKS), and the signed certificates are installed on their hosts."""
    if not vault_id or vault_id == "None":
        raise StepError("No Vault instance id in stack outputs (VaultInstanceId).")
    if not VAULT_SETUP_SCRIPT.is_file():
        raise StepError(f"Missing Vault setup script: {VAULT_SETUP_SCRIPT}")
    pool_id = get_output(outputs, "CognitoUserPoolId")
    m2m_client_id = get_output(outputs, "CognitoM2MClientId")
    if keycloak is None and not (_COGNITO_POOL_ID_RE.match(pool_id or "") and m2m_client_id):
        raise StepError(
            "Missing Cognito outputs (CognitoUserPoolId / CognitoM2MClientId) needed by "
            "Vault's JWT auth role.",
            "Vault accepts only the Backend's M2M access token; it needs the pool's "
            "issuer and the client id to verify it.",
        )
    ssm = session.client("ssm")
    wait_for_ssm(ssm, vault_id)
    signed: dict = {}
    vault_ip, ca_cert = _issue_vault_host_tls(
        session, ssm, vault_id, csrs=csrs,
        keycloak_ip=(keycloak or {}).get("ip", ""), signed_out=signed)
    ssm_put_file(ssm, vault_id, VAULT_SETUP_REMOTE, VAULT_SETUP_SCRIPT.read_bytes(), "0700",
                 comment="pii-fw-vault-setup")
    setup = _shq(VAULT_SETUP_REMOTE)
    base = [
        "set -e",
        f"export VAULT_VERSION={_shq(VAULT_VERSION)}",
        f"export TLS_DIR={_shq(DB_TLS_DIR)}",
        f"export VAULT_IP={_shq(vault_ip)}",
    ]

    info(f"Installing HashiCorp Vault {VAULT_VERSION} from HashiCorp's signed Amazon "
         "Linux repo (Raft storage, TLS :8200, UI off) ...")
    _vault_step(ssm, vault_id, "install", [*base, f"bash {setup} install"],
                "VAULT_INSTALLED", TIMEOUTS["vault_install"],
                f"On {vault_id}: journalctl -u vault -n 50; check outbound HTTPS to "
                "rpm.releases.hashicorp.com through the NAT instance.")

    info("Initialising (once) and unsealing Vault ON the host; the unseal key stays "
         "there, root 0600 ...")
    init_out = _vault_step(ssm, vault_id, "init", [*base, f"bash {setup} init"],
                           "VAULT_UNSEALED", TIMEOUTS["vault_command"],
                           f"On {vault_id}: vault status (VAULT_ADDR=https://127.0.0.1:8200).")
    if "VAULT_INIT=new" in init_out:
        # A first deploy, or a REPLACED Vault host (e.g. a new AL2023 AMI): its Raft
        # data and unseal key were on the old root volume. Everything converges from
        # here, but the stores start empty.
        warn("Vault was initialised fresh on this run (new stack or replaced Vault "
             "host): new HMAC key and an empty token map; earlier sessions keep their "
             "tokens un-rehydrated, and data volumes keyed by the old Vault are "
             "reformatted in the LUKS steps.")
        state["vault_initialised_at"] = datetime.now(timezone.utc).isoformat()

    cidr = resolve_backend_subnet_cidr(session, args, outputs, backend_id)
    if keycloak is None:
        issuer = f"https://cognito-idp.{args.region}.amazonaws.com/{pool_id}"
        info(f"Configuring Vault: KV v2, file audit, JWT auth (issuer {issuer}, client "
             f"{m2m_client_id}, scope {VAULT_M2M_SCOPE}, bound to {cidr}), Backend "
             "policy, create-only keys; then revoking the root token ...")
        idp_cmds = [
            f"export OIDC_ISSUER={_shq(issuer)}",
            f"export OIDC_JWKS_URL={_shq(issuer + '/.well-known/jwks.json')}",
            f"export M2M_CLIENT_ID={_shq(m2m_client_id)}",
            f"export VAULT_SCOPE={_shq(VAULT_M2M_SCOPE)}",
        ]
    else:
        backend_ip = _instance_private_ip(session, backend_id, "Backend")
        info("Configuring Vault: KV v2, file audit, Backend policy, create-only keys, "
             f"and the certificate logins for the Keycloak host ({keycloak['ip']}) and "
             f"the Backend's bootstrap read ({backend_ip}); the JWT role follows in "
             "step 6e. Then revoking the root token ...")
        idp_cmds = [
            "export IDP_PROVIDER=keycloak",
            f"export KEYCLOAK_IP={_shq(keycloak['ip'])}",
            f"export BACKEND_IP={_shq(backend_ip)}",
        ]
    out = _vault_step(ssm, vault_id, "configure", [
        *base,
        f"export BACKEND_CIDR={_shq(cidr)}",
        *idp_cmds,
        f"bash {setup} configure",
    ], "ROOT_TOKEN_REVOKED", TIMEOUTS["vault_command"],
        f"On {vault_id}: journalctl -u vault -n 50. A failed configure revokes its root "
        "token; re-running this step generates a new one from the on-host unseal key.")
    if "VAULT_CONFIGURED" not in out:
        raise StepError("Vault configure did not report VAULT_CONFIGURED.")
    if keycloak is not None and "VAULT_CERT_AUTH_CONFIGURED" not in out:
        raise StepError("Vault configure did not set up the certificate logins "
                        "(VAULT_CERT_AUTH_CONFIGURED missing).")

    info("Checking Vault from the host: health over TLS at the private IP, an "
         "unauthenticated read refused, UI off, no root token on disk ...")
    _vault_step(ssm, vault_id, "check", [*base, f"bash {setup} check"], "VAULT_CHECK_OK", 120,
                f"On {vault_id}: bash {VAULT_SETUP_REMOTE} check (as root).")
    state["vault_deployed"] = True
    state["vault_endpoint"] = f"{vault_ip}:{VAULT_PORT}"
    save_state()
    ok(f"HashiCorp Vault {VAULT_VERSION} unsealed and configured on {vault_ip}:{VAULT_PORT}; "
       "root token revoked.")

    if backend_id and backend_id != "None":
        _wire_backend_vault(session, backend_id, vault_ip, ca_cert)
    else:
        warn("No Backend instance id; the Backend was not pointed at Vault.")
    if keycloak is not None:
        install_signed_certificates(session, keycloak["instance_id"], backend_id,
                                    ca_cert, signed)
    return vault_ip, ca_cert


def _wire_backend_vault(session, backend_id: str, vault_ip: str, ca_cert: bytes) -> None:
    """Ship the CA and write VAULT_ADDR / VAULT_CACERT / VAULT_ROLE (public values) to
    the Backend env file. No restart here: step 7 (re)starts the app, which reads its
    HMAC key from Vault at startup."""
    ssm = session.client("ssm")
    wait_for_ssm(ssm, backend_id)
    _ship_backend_ca(ssm, backend_id, ca_cert)
    cmds = [
        "set -e",
        f"ENVF={_shq(BACKEND_ENV_FILE)}",
        f"ADDR={_shq(f'https://{vault_ip}:{VAULT_PORT}')}",
        f"CA={_shq(BACKEND_DB_CA)}",
        f"ROLE={_shq(VAULT_ROLE)}",
        'touch "$ENVF"',
        'chmod 600 "$ENVF"',
        "sed -i '/^VAULT_ADDR=/d;/^VAULT_CACERT=/d;/^VAULT_ROLE=/d' \"$ENVF\"",
        'printf \'VAULT_ADDR=%s\\nVAULT_CACERT=%s\\nVAULT_ROLE=%s\\n\' "$ADDR" "$CA" "$ROLE" '
        '>> "$ENVF"',
        "echo VAULT_WIRED",
    ]
    status, out, serr = ssm_run(ssm, backend_id, cmds, timeout=120,
                                comment="pii-fw-backend-vault-wire")
    if status != "Success" or "VAULT_WIRED" not in (out or ""):
        raise StepError(f"Writing the Vault settings on the Backend failed ({status}).\n"
                        f"{serr or out}")
    ok(f"Backend pointed at Vault (VAULT_ADDR=https://{vault_ip}:{VAULT_PORT}, "
       f"VAULT_CACERT={BACKEND_DB_CA}).")


def verify_backend_vault(session, backend_id: str, *, database: bool = True) -> None:
    """Step 7's live check, run ON THE BACKEND with the deployed modules: the HMAC key
    in Vault is valid, a canary token mapping round-trips and is purged, and the
    Backend's policy refuses the Vault host's LUKS key. With ``database`` (unless
    --skip-postgres) it also reads one credential from database/creds/piifw-app and
    runs SELECT 1 with it over TLS (sslmode=verify-full)."""
    ssm = session.client("ssm")
    remote = _ship_backend_check(ssm, backend_id, "vault_e2e_check.py")
    cmd = _backend_check_cmd(remote, "--database") if database else _backend_check_cmd(remote)
    status, out, serr = ssm_run(ssm, backend_id, cmd, timeout=180,
                                comment="pii-fw-backend-vault-verify")
    for line in (out or "").strip().splitlines()[-6:]:
        print(f"    {line}")
    text = out or ""
    reason = next((ln.split("reason=", 1)[1] for ln in text.splitlines()
                   if ln.startswith("VAULT_E2E=FAIL reason=")), "")
    passed = status == "Success" and "VAULT_E2E=PASS" in text
    if passed and database and not ("DB_CREDS_OK" in text and "DB_SELECT1_TLS_OK" in text):
        passed = False
        reason = "database: the check did not report DB_CREDS_OK and DB_SELECT1_TLS_OK"
    if not passed and reason.startswith("database"):
        raise StepError(
            f"The Backend cannot use a Vault database credential: {reason}",
            f"Step 6g configures this (PostgreSQL TLS + pg_hba, the Vault database "
            f"engine, role {DB_CREDS_ROLE}, the Backend policy, RULESDB_URL in "
            f"{BACKEND_ENV_FILE}); re-run deploy.py. On the Vault host: "
            f"vault-setup.sh configure-database output, journalctl -u vault and "
            f"journalctl -u {PG_SERVICE}.",
        )
    if not passed:
        raise StepError(
            f"The Backend cannot use Vault.\n{(serr or out)[-800:]}",
            "Check, in order: step 6b passed; VAULT_ADDR/VAULT_CACERT are in "
            f"{BACKEND_ENV_FILE}; the M2M client allows scope {VAULT_M2M_SCOPE} (stack "
            "updated); journalctl -u vault on the Vault host and the audit log "
            "/var/log/vault/audit.log for the refused request.",
        )
    state["backend_vault_verified"] = True
    ok("Backend -> Vault verified: HMAC key valid, token map round trip, policy denies "
       "other keys" + ("; database credential issued, SELECT 1 over TLS." if database
                       else "."))


# ---------------------------------------------------------------------------
# Steps 6c / 7b — LUKS/dm-crypt data volumes (keys in Vault)
# ---------------------------------------------------------------------------
LUKS_SCRIPT = REPO_ROOT / "scripts" / "luks" / "luks-volume.sh"
LUKS_KEY_HELPER = REPO_ROOT / "scripts" / "luks" / "luks_key.py"
LUKS_SBIN = "/usr/local/sbin/pii-firewall-luks"
LUKS_KEY_HELPER_REMOTE = "/usr/local/lib/pii-firewall/luks_key.py"
# The decision table of luks-volume.sh setup (format / open / reformat / refuse).
LUKS_DECIDE = REPO_ROOT / "scripts" / "luks" / "luks_decide.py"
LUKS_DECIDE_REMOTE = "/usr/local/lib/pii-firewall/luks_decide.py"
LUKS_CONF_DIR = "/etc/pii-firewall/luks"
LUKS_UNIT_PATH = "/etc/systemd/system/pii-firewall-luks@.service"
BACKEND_DATA_DIR = "/var/lib/pii-firewall"
BACKEND_WORK_DIR = f"{BACKEND_DATA_DIR}/work"
_VOLUME_ID_RE = re.compile(r"^vol-[0-9a-f]{8,17}$")
# The data volume is the instance's second block device mapping (template:
# BlockDeviceMappings, DeleteOnTermination). Its id is read from the instance at
# deploy time; there is no volume resource or stack output any more.
DATA_VOLUME_DEVICE = "/dev/sdf"


def data_volume_id(session, instance_id: str, device: str = DATA_VOLUME_DEVICE) -> str:
    """The EBS volume id mapped at ``device`` on ``instance_id`` (DescribeInstances).

    Refuses (StepError) when the mapping is missing, is not an EBS volume, or is
    the root device: formatting the root volume must be impossible.
    """
    try:
        inst = session.client("ec2").describe_instances(
            InstanceIds=[instance_id])["Reservations"][0]["Instances"][0]
    except (ClientError, IndexError, KeyError) as exc:
        raise StepError(f"Cannot read the block devices of {instance_id}: {exc}") from exc
    root = inst.get("RootDeviceName", "")
    mappings = {m.get("DeviceName"): (m.get("Ebs") or {}).get("VolumeId")
                for m in inst.get("BlockDeviceMappings", []) or []}
    volume_id = mappings.get(device)
    if device == root or volume_id is None:
        raise StepError(
            f"{instance_id} has no {device} data volume (block devices: "
            f"{sorted(k for k in mappings if k)}; root {root or '?'}).",
            "The instance predates the data volume in its BlockDeviceMappings; "
            "re-run step 4 (stack update) with this template, or pass --skip-luks.",
        )
    if not _VOLUME_ID_RE.match(volume_id) or volume_id == mappings.get(root):
        raise StepError(f"Refusing {device} on {instance_id}: {volume_id!r} is not a "
                        "separate EBS data volume.")
    return volume_id

# One entry per host role. The inference hosts have none: they hold model weights
# only, no PII at rest.
LUKS_VOLUMES = {
    "vault": {
        "name": "pgsql",
        "device": DATA_VOLUME_DEVICE,
        "mountpoint": "/var/lib/pgsql",
        "key_source": "vault-approle",
        "vault_key_path": "pii-firewall/luks/vault",
        "owner": "postgres:postgres",
        "dir_mode": "0700",
        "service": "postgresql.service",
        "label": "Vault host PostgreSQL data",
    },
    "backend": {
        "name": "data",
        "device": DATA_VOLUME_DEVICE,
        "mountpoint": BACKEND_DATA_DIR,
        "key_source": "backend-m2m",
        "vault_key_path": "pii-firewall/luks/backend",
        "owner": "",
        "dir_mode": "0755",
        "service": BACKEND_SERVICE,
        "label": "Backend data",
    },
    # IdentityProvider=keycloak only: Keycloak's PostgreSQL data directory. The key is
    # read with the host's Vault certificate login (CN pii-firewall-keycloak).
    "keycloak": {
        "name": "pgsql",
        "device": DATA_VOLUME_DEVICE,
        "mountpoint": "/var/lib/pgsql",
        "key_source": "vault-cert",
        "vault_key_path": "pii-firewall/luks/keycloak",
        "owner": "postgres:postgres",
        "dir_mode": "0700",
        "service": "postgresql.service",
        "label": "Keycloak host PostgreSQL data",
        "conf": {"CERT_NAME": "keycloak", "CERT_ROLE": "keycloak-host"},
    },
}


def _luks_unit() -> str:
    return (
        "# Managed by pii-firewall scripts/deploy.py\n"
        "[Unit]\n"
        "Description=PII Firewall LUKS data volume %i (key from HashiCorp Vault)\n"
        "Wants=network-online.target\n"
        # On the Vault host the key comes from the local Vault, which unseals itself
        # in its ExecStartPost; elsewhere vault.service does not exist (no-op).
        "After=network-online.target vault.service\n\n"
        "[Service]\n"
        "Type=oneshot\n"
        "RemainAfterExit=yes\n"
        f"ExecStart={LUKS_SBIN} open %i\n"
        f"ExecStop={LUKS_SBIN} close %i\n"
        # open retries until Vault answers (OPEN_TIMEOUT, 900 s by default).
        "TimeoutStartSec=20min\n\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
    )


def _luks_dropin(spec: dict) -> str:
    unit = f"pii-firewall-luks@{spec['name']}.service"
    text = (
        "# Managed by pii-firewall scripts/deploy.py: this service needs its LUKS data\n"
        "# volume. If the volume cannot be unlocked (Vault unreachable) it does not start.\n"
        "[Unit]\n"
        f"Requires={unit}\n"
        f"After={unit}\n"
    )
    if spec["service"] == BACKEND_SERVICE:
        # Library temp files (document pages, OCR scratch) land on the encrypted volume.
        text += (
            "\n[Service]\n"
            f"Environment=TMPDIR={BACKEND_WORK_DIR}\n"
            f"ExecStartPre=/usr/bin/install -d -m 0700 {BACKEND_WORK_DIR}\n"
        )
    return text


def setup_luks_volume(session, instance_id: str, outputs: dict, role: str,
                      extra_conf: dict | None = None) -> None:
    """Format (first time), open and mount the host's LUKS data volume, and make the
    service that uses it require it at boot. The key is read from Vault ON the host
    and piped into cryptsetup; it never reaches this machine or an SSM parameter."""
    spec = LUKS_VOLUMES[role]
    if not instance_id or instance_id == "None":
        raise StepError(f"No instance id for the {spec['label']} volume.")
    volume_id = data_volume_id(session, instance_id, spec["device"])
    for path in (LUKS_SCRIPT, LUKS_KEY_HELPER, LUKS_DECIDE):
        if not path.is_file():
            raise StepError(f"Missing LUKS script: {path}")
    name, mountpoint, service = spec["name"], spec["mountpoint"], spec["service"]
    ssm = session.client("ssm")
    wait_for_ssm(ssm, instance_id)
    ssm_put_file(ssm, instance_id, LUKS_SBIN, LUKS_SCRIPT.read_bytes(), "0700",
                 comment="pii-fw-luks-script")
    ssm_put_file(ssm, instance_id, LUKS_DECIDE_REMOTE, LUKS_DECIDE.read_bytes(), "0644",
                 comment="pii-fw-luks-decide")
    if spec["key_source"] == "backend-m2m":
        ssm_put_file(ssm, instance_id, LUKS_KEY_HELPER_REMOTE, LUKS_KEY_HELPER.read_bytes(),
                     "0700", comment="pii-fw-luks-key-helper")
    conf = "".join(f"{k}={v}\n" for k, v in (
        ("VOLUME_ID", volume_id), ("MOUNTPOINT", mountpoint),
        ("KEY_SOURCE", spec["key_source"]), ("VAULT_KEY_PATH", spec["vault_key_path"]),
        ("OWNER", spec["owner"]), ("DIR_MODE", spec["dir_mode"]), ("SERVICE", service),
        *sorted({**spec.get("conf", {}), **(extra_conf or {})}.items()),
    ))
    ssm_put_file(ssm, instance_id, f"{LUKS_CONF_DIR}/{name}.conf",
                 ("# Managed by pii-firewall scripts/deploy.py (public values only)\n"
                  + conf).encode(), "0600", comment="pii-fw-luks-conf")
    ssm_put_file(ssm, instance_id, LUKS_UNIT_PATH, _luks_unit().encode(), "0644",
                 comment="pii-fw-luks-unit")
    ssm_put_file(ssm, instance_id, f"/etc/systemd/system/{service}.d/pii-firewall-luks.conf",
                 _luks_dropin(spec).encode(), "0644", comment="pii-fw-luks-dropin")

    unit = f"pii-firewall-luks@{name}.service"
    info(f"Opening the {spec['label']} volume {volume_id} at {mountpoint} with LUKS2 "
         f"(key: Vault kv/{spec['vault_key_path']}, read on the host) ...")
    cmds = [
        "set -e",
        "command -v cryptsetup >/dev/null 2>&1 || dnf install -y cryptsetup >/dev/null",
        "systemctl daemon-reload",
        f"{LUKS_SBIN} setup {_shq(name)}",
        f"systemctl enable {_shq(unit)} >/dev/null 2>&1",
        f"systemctl start {_shq(unit)}",
    ]
    if service == BACKEND_SERVICE:
        # Pick up the drop-in (TMPDIR on the volume, Requires= the unlock unit).
        cmds += [f"systemctl restart {BACKEND_SERVICE}", "sleep 5",
                 f"systemctl is-active {BACKEND_SERVICE}"]
    cmds += [
        f"{LUKS_SBIN} status {_shq(name)}",
        f"echo FS=$(findmnt -n -o FSTYPE,SOURCE {_shq(mountpoint)})",
    ]
    status, out, serr = ssm_run(ssm, instance_id, cmds, timeout=TIMEOUTS["luks_volume"],
                                comment=f"pii-fw-luks-{name}")
    for line in (out or "").strip().splitlines()[-6:]:
        print(f"    {line}")
    text = out or ""
    healthy = (status == "Success"
               and "LUKS_STATUS=open" in text and "type=LUKS2" in text
               and f"mounted={mountpoint}" in text
               and f"FS=xfs /dev/mapper/piifw-{name}" in text)
    if not healthy:
        raise StepError(
            f"The {spec['label']} LUKS volume is not open and mounted ({status}).\n"
            f"{serr or out}",
            f"On {instance_id}: journalctl -u {unit} -n 50; {LUKS_SBIN} status {name}. "
            "A volume that already carries data is never formatted; a locked volume "
            "means the key could not be read from Vault.",
        )
    if "LUKS_REFORMATTED" in text:
        warn(f"The {spec['label']} volume {volume_id} had a LUKS header that the key in "
             "Vault does not open (the Vault that keyed it was replaced). It was "
             "reformatted with the current key: its OLD DATA IS DISCARDED.")
        state[f"luks_{role}_reformatted_at"] = datetime.now(timezone.utc).isoformat()
    if "LUKS_MIGRATED" in text:
        backup = next((ln.split("from=", 1)[1] for ln in text.splitlines()
                       if "LUKS_MIGRATED from=" in ln), f"{mountpoint}.pre-luks.*")
        warn(f"The existing {mountpoint} was copied onto the encrypted volume. The "
             f"original is kept unencrypted (EBS encryption only) at {backup} on "
             f"{instance_id}; delete it once you have checked the service "
             f"(rm -rf {backup}).")
    state[f"luks_{role}"] = True
    save_state()
    ok(f"{spec['label']} on dm-crypt LUKS2 at {mountpoint} ({instance_id}); {service} "
       f"requires {unit}.")


# ---------------------------------------------------------------------------
# Identity provider = Keycloak (steps 6a, 6d, 6e, 6f; --identity-provider keycloak)
# ---------------------------------------------------------------------------
KEYCLOAK_SETUP_SCRIPT = REPO_ROOT / "scripts" / "keycloak" / "keycloak-setup.sh"
KEYCLOAK_SETUP_REMOTE = f"{REMOTE_STAGE_DIR}/keycloak/keycloak-setup.sh"
CLIENT_CERT_SCRIPT = REPO_ROOT / "scripts" / "vault" / "client-cert.sh"
CLIENT_CERT_REMOTE = f"{REMOTE_STAGE_DIR}/vault/client-cert.sh"
# The OFFICIAL Keycloak release, pinned and SHA-256 checked on the host (the Bitnami
# Marketplace AMI is not used: it needs a manual Marketplace subscription).
KEYCLOAK_VERSION = "26.8.1"
KEYCLOAK_SHA256 = "4e2740b181faa2ea623a1c2ecf00855935311e546046e2f857615a47ed24cbe8"
KEYCLOAK_PORT = 8443
KEYCLOAK_REALM = "pii-firewall"
KEYCLOAK_USER_CLIENT_ID = "pii-firewall-web"
KEYCLOAK_M2M_CLIENT_ID = "pii-firewall-m2m"
# The audience the pii-firewall/vault client scope adds; Vault's JWT role binds it.
KEYCLOAK_VAULT_AUDIENCE = "pii-firewall-vault"
KEYCLOAK_CERT_NAME = "keycloak"
BACKEND_VAULT_CERT_NAME = "vault-client"
KEYCLOAK_HOST_CA = f"{DB_TLS_DIR}/ca.crt"
INFERENCE_OIDC_CA = f"{DB_TLS_DIR}/oidc-ca.crt"
BACKEND_VAULT_CLIENT_CERT = f"{DB_TLS_DIR}/{BACKEND_VAULT_CERT_NAME}.crt"
BACKEND_VAULT_CLIENT_KEY = f"{DB_TLS_DIR}/{BACKEND_VAULT_CERT_NAME}.key"
VAULT_BOOTSTRAP_CERT_ROLE = "backend-bootstrap"
# Keycloak's PBKDF2 provider (pbkdf2-sha512): 210,000 iterations, 512-bit key. The
# test user's password is hashed HERE; only the salted hash travels to the host.
_KC_PBKDF2_ALGORITHM = "pbkdf2-sha512"
_KC_PBKDF2_ITERATIONS = 210_000
_CSR_BEGIN, _CSR_END = "PIIFW_CSR_BEGIN", "PIIFW_CSR_END"
_CERT_BEGIN, _CERT_END = "PIIFW_CERT_BEGIN", "PIIFW_CERT_END"
# Backend env lines that belong to exactly one provider (rewritten on a switch).
_COGNITO_ENV_KEYS = ("COGNITO_USER_POOL_ID", "COGNITO_CLIENT_ID", "COGNITO_DOMAIN",
                     "COGNITO_M2M_CLIENT_ID")
_KEYCLOAK_ENV_KEYS = ("IDP_PROVIDER", "OIDC_ISSUER", "OIDC_BACKCHANNEL_URL", "OIDC_CA_FILE",
                      "OIDC_CLIENT_ID", "OIDC_M2M_CLIENT_ID", "OIDC_GROUPS_CLAIM",
                      "OIDC_CLIENT_ID_CLAIM", "OIDC_TOKEN_TYPE_CLAIM",
                      "OIDC_TOKEN_TYPE_VALUE", "OIDC_LOGOUT_REDIRECT_PARAM",
                      "VAULT_CLIENT_CERT", "VAULT_CLIENT_KEY", "VAULT_CERT_ROLE")


def keycloak_endpoints(session, outputs: dict) -> dict:
    """Public and in-VPC URLs of the Keycloak realm (all public values)."""
    instance_id = get_output(outputs, "KeycloakInstanceId")
    if not instance_id or instance_id == "None":
        raise StepError(
            "No KeycloakInstanceId stack output.",
            "The stack was not deployed with IdentityProvider=keycloak; re-run step 4 "
            "with --identity-provider keycloak.",
        )
    app_url = (get_output(outputs, "AppUrl") or "").rstrip("/")
    if not app_url.startswith("https://"):
        raise StepError("No https AppUrl stack output; Keycloak's hostname needs it.")
    ip = _instance_private_ip(session, instance_id, "Keycloak")
    public_url = f"{app_url}/auth"
    issuer = get_output(outputs, "KeycloakIssuer") or f"{public_url}/realms/{KEYCLOAK_REALM}"
    backchannel = f"https://{ip}:{KEYCLOAK_PORT}/auth/realms/{KEYCLOAK_REALM}"
    return {
        "instance_id": instance_id,
        "ip": ip,
        "public_url": public_url,
        "issuer": issuer,
        "backchannel": backchannel,
        "jwks_url": f"{backchannel}/protocol/openid-connect/certs",
        "authorize_url": f"{issuer}/protocol/openid-connect/auth",
    }


def _keycloak_oidc_exports(kc: dict, ca_file: str) -> list[str]:
    """``export`` lines for the inference middleware installer (public values)."""
    return [
        f"export OIDC_ISSUER={_shq(kc['issuer'])}",
        f"export OIDC_JWKS_URL={_shq(kc['jwks_url'])}",
        f"export OIDC_CA_FILE={_shq(ca_file)}",
        f"export OIDC_AUTHORIZE_URL={_shq(kc['authorize_url'])}",
        f"export OIDC_CLIENT_ID={_shq(KEYCLOAK_USER_CLIENT_ID)}",
        f"export OIDC_M2M_CLIENT_ID={_shq(KEYCLOAK_M2M_CLIENT_ID)}",
        "export OIDC_CLIENT_ID_CLAIM=azp",
        "export OIDC_TOKEN_TYPE_CLAIM=typ",
        "export OIDC_TOKEN_TYPE_VALUE=Bearer",
    ]


def _extract_block(text: str, begin: str, end: str, kind: str) -> bytes:
    if begin not in text or end not in text:
        raise StepError(f"The host did not print its {kind}.")
    block = text.split(begin, 1)[1].split(end, 1)[0].strip()
    if "PRIVATE KEY" in block:
        raise StepError(f"Refusing to forward {kind} output that contains key material.")
    header = {"certificate request": "-----BEGIN CERTIFICATE REQUEST-----",
              "certificate": "-----BEGIN CERTIFICATE-----"}[kind]
    if not block.startswith(header) or block.count("-----BEGIN") != 1:
        raise StepError(f"The {kind} output is not exactly one PEM block.")
    return (block + "\n").encode("ascii")


def _extract_signed_certificates(output: str, names: set) -> dict:
    """``PIIFW_CERT_BEGIN <name>`` ... ``PIIFW_CERT_END <name>`` blocks (public)."""
    text = output or ""
    return {name: _extract_block(text, f"{_CERT_BEGIN} {name}", f"{_CERT_END} {name}",
                                 "certificate")
            for name in sorted(names)}


def request_keycloak_mode_certificates(session, keycloak_id: str,
                                       backend_id: str) -> dict:
    """Step 6a: a key + CSR on the Keycloak host (its HTTPS and Vault login) and on
    the Backend (its Vault bootstrap login). Returns name -> CSR; keys stay put."""
    if not CLIENT_CERT_SCRIPT.is_file():
        raise StepError(f"Missing script: {CLIENT_CERT_SCRIPT}")
    ssm = session.client("ssm")
    csrs = {}
    for instance_id, name, cn in (
        (keycloak_id, KEYCLOAK_CERT_NAME, "pii-firewall-keycloak"),
        (backend_id, BACKEND_VAULT_CERT_NAME, "pii-firewall-backend"),
    ):
        wait_for_ssm(ssm, instance_id)
        ssm_put_file(ssm, instance_id, CLIENT_CERT_REMOTE, CLIENT_CERT_SCRIPT.read_bytes(),
                     "0700", comment="pii-fw-client-cert")
        status, out, serr = ssm_run(ssm, instance_id, [
            "set -e",
            f"export TLS_DIR={_shq(DB_TLS_DIR)}",
            f"export STAGE_DIR={_shq(REMOTE_STAGE_DIR)}",
            f"bash {_shq(CLIENT_CERT_REMOTE)} csr {_shq(name)} {_shq(cn)}",
        ], timeout=120, comment=f"pii-fw-csr-{name}")
        if status != "Success":
            raise StepError(f"Creating the {name} key/CSR on {instance_id} failed "
                            f"({status}).\n{serr or out}")
        csrs[name] = _extract_block(out or "", _CSR_BEGIN, _CSR_END, "certificate request")
    ok("Keys created on the Keycloak host and the Backend (they stay there); CSRs read back.")
    return csrs


def install_signed_certificates(session, keycloak_id: str, backend_id: str,
                                ca_cert: bytes, signed: dict) -> None:
    """Put each signed certificate (public) next to its key, after the host checks
    that it chains to this deploy's CA and matches the key."""
    missing = {KEYCLOAK_CERT_NAME, BACKEND_VAULT_CERT_NAME} - set(signed)
    if missing:
        raise StepError(f"The Vault host did not sign: {', '.join(sorted(missing))}.")
    ssm = session.client("ssm")
    for instance_id, name, ca_path in (
        (keycloak_id, KEYCLOAK_CERT_NAME, KEYCLOAK_HOST_CA),
        (backend_id, BACKEND_VAULT_CERT_NAME, BACKEND_DB_CA),
    ):
        if ca_path == KEYCLOAK_HOST_CA:
            ssm_put_file(ssm, instance_id, KEYCLOAK_HOST_CA, ca_cert, "0644",
                         comment="pii-fw-keycloak-ca")
        ssm_put_file(ssm, instance_id, f"{REMOTE_STAGE_DIR}/certs/{name}.crt",
                     signed[name], "0644", comment=f"pii-fw-cert-{name}")
        status, out, serr = ssm_run(ssm, instance_id, [
            "set -e",
            f"export TLS_DIR={_shq(DB_TLS_DIR)}",
            f"export STAGE_DIR={_shq(REMOTE_STAGE_DIR)}",
            f"bash {_shq(CLIENT_CERT_REMOTE)} install {_shq(name)} {_shq(ca_path)}",
        ], timeout=120, comment=f"pii-fw-cert-install-{name}")
        if status != "Success" or f"CERT_INSTALLED name={name}" not in (out or ""):
            raise StepError(f"Installing the {name} certificate on {instance_id} failed "
                            f"({status}).\n{serr or out}")
    ok("Signed certificates installed: Keycloak (HTTPS + Vault login) and the "
       "Backend's Vault client certificate.")


def _public_subnet_cidr(session, outputs: dict) -> str:
    subnet = get_output(outputs, "PublicSubnetId")
    try:
        cidr = session.client("ec2").describe_subnets(
            SubnetIds=[subnet])["Subnets"][0]["CidrBlock"]
    except (ClientError, IndexError, KeyError) as exc:
        raise StepError(f"Could not read the public (ALB) subnet CIDR: {exc}") from exc
    if not re.match(r"^\d{1,3}(\.\d{1,3}){3}/\d{1,2}$", cidr or ""):
        raise StepError(f"Unexpected public subnet CIDR {cidr!r}.")
    return cidr


def _keycloak_step(ssm, instance_id: str, label: str, cmd: list[str], marker: str,
                   timeout: int, hint: str) -> str:
    status, out, serr = ssm_run(ssm, instance_id, cmd, timeout=timeout,
                                comment=f"pii-fw-keycloak-{label}")
    for line in (out or "").strip().splitlines()[-4:]:
        print(f"    {line}")
    if status != "Success" or marker not in (out or ""):
        raise StepError(f"Keycloak {label} failed on {instance_id} ({status}).\n"
                        f"{serr or out}", hint)
    return out or ""


def deploy_keycloak(session, args, outputs: dict, kc: dict, vault_ip: str) -> None:
    """Step 6d: Keycloak on its own host, its LUKS-backed PostgreSQL, the realm, and
    the client secrets written into Vault by the host. Ends with a live check."""
    if not KEYCLOAK_SETUP_SCRIPT.is_file():
        raise StepError(f"Missing script: {KEYCLOAK_SETUP_SCRIPT}")
    instance_id = kc["instance_id"]
    ssm = session.client("ssm")
    wait_for_ssm(ssm, instance_id)
    ssm_put_file(ssm, instance_id, KEYCLOAK_SETUP_REMOTE, KEYCLOAK_SETUP_SCRIPT.read_bytes(),
                 "0700", comment="pii-fw-keycloak-setup")
    app_url = (get_output(outputs, "AppUrl") or "").rstrip("/")
    alb = get_output(outputs, "AlbDnsName")
    origins = [app_url] + ([f"https://{alb}"] if alb and f"https://{alb}" != app_url else [])
    setup = _shq(KEYCLOAK_SETUP_REMOTE)
    base = [
        "set -e",
        f"export KEYCLOAK_VERSION={_shq(KEYCLOAK_VERSION)}",
        f"export KEYCLOAK_SHA256={_shq(KEYCLOAK_SHA256)}",
        f"export TLS_DIR={_shq(DB_TLS_DIR)}",
        f"export STAGE_DIR={_shq(REMOTE_STAGE_DIR)}",
        f"export PUBLIC_URL={_shq(kc['public_url'])}",
        f"export KEYCLOAK_IP={_shq(kc['ip'])}",
        f"export VAULT_ADDR={_shq(f'https://{vault_ip}:{VAULT_PORT}')}",
        f"export REALM={_shq(KEYCLOAK_REALM)}",
        f"export USER_CLIENT_ID={_shq(KEYCLOAK_USER_CLIENT_ID)}",
        f"export M2M_CLIENT_ID={_shq(KEYCLOAK_M2M_CLIENT_ID)}",
        f"export ADMIN_GROUP={_shq(ADMIN_GROUP)}",
    ]
    journal = f"On {instance_id}: journalctl -u keycloak -n 80"

    info(f"Installing Keycloak {KEYCLOAK_VERSION} (official release, SHA-256 pinned) on "
         f"Corretto 21 with a local PostgreSQL; hostname {kc['public_url']} ...")
    _keycloak_step(ssm, instance_id, "install", [
        *base, f"export TRUSTED_PROXY_CIDR={_shq(_public_subnet_cidr(session, outputs))}",
        f"bash {setup} install"], "KEYCLOAK_INSTALLED", TIMEOUTS["keycloak_install"],
        f"{journal}; check outbound HTTPS to github.com through the NAT instance.")
    setup_luks_volume(session, instance_id, outputs, "keycloak",
                      extra_conf={"VAULT_URL": f"https://{vault_ip}:{VAULT_PORT}"})
    db_out = _keycloak_step(ssm, instance_id, "db", [*base, f"bash {setup} db"],
                            "KEYCLOAK_DB_OK", 300,
                            f"On {instance_id}: journalctl -u postgresql -n 50")
    if "KEYCLOAK_DB_RECREATED" in db_out:
        warn("The Keycloak host is new; the previous host's Keycloak database was "
             "dropped and the realm is rebuilt (new client secrets go into Vault).")
    _keycloak_step(ssm, instance_id, "start", [*base, f"bash {setup} start"],
                   "KEYCLOAK_STARTED", TIMEOUTS["keycloak_command"], journal)
    redirects = " ".join(f"{o}/oauth2/idpresponse" for o in origins)
    logouts = " ".join(f"{o}/" for o in origins)
    info(f"Configuring realm {KEYCLOAK_REALM} (clients, scopes, group); the client "
         "secrets go from the host straight into Vault ...")
    _keycloak_step(ssm, instance_id, "realm", [
        *base, f"export REDIRECT_URIS={_shq(redirects)}",
        f"export POST_LOGOUT_URIS={_shq(logouts)}", f"bash {setup} realm"],
        "IDP_SECRETS_IN_VAULT", TIMEOUTS["keycloak_command"],
        f"{journal}; for the Vault write, the audit log on the Vault host.")
    info("Checking Keycloak from its host: public issuer on the private address, JWKS, "
         "master realm unreachable by path tricks, PostgreSQL loopback-only, secrets in "
         "Vault ...")
    _keycloak_step(ssm, instance_id, "check", [*base, f"bash {setup} check"],
                   "KEYCLOAK_CHECK_OK", 180, f"On {instance_id}: bash {KEYCLOAK_SETUP_REMOTE} check")
    state["keycloak_deployed"] = True
    state["keycloak_instance_id"] = instance_id
    state["keycloak_issuer"] = kc["issuer"]
    save_state()
    ok(f"Keycloak {KEYCLOAK_VERSION} serving realm {KEYCLOAK_REALM} (issuer {kc['issuer']}); "
       "client secrets in Vault kv/pii-firewall/idp/clients.")


def configure_vault_jwt_for_keycloak(session, args, vault_id: str, backend_id: str,
                                     outputs: dict, kc: dict) -> None:
    """Step 6e: Vault's JWT auth bound to the Keycloak issuer. Runs after step 6d:
    Vault fetches the JWKS (private address, deploy CA) when the config is written,
    so a success here is also the Vault -> Keycloak connectivity check."""
    ssm = session.client("ssm")
    wait_for_ssm(ssm, vault_id)
    ssm_put_file(ssm, vault_id, VAULT_SETUP_REMOTE, VAULT_SETUP_SCRIPT.read_bytes(), "0700",
                 comment="pii-fw-vault-setup")
    vault_ip = _vault_private_ip(session, vault_id)
    cidr = resolve_backend_subnet_cidr(session, args, outputs, backend_id)
    info(f"Binding Vault JWT auth to {kc['issuer']} (JWKS {kc['jwks_url']}, audience "
         f"{KEYCLOAK_VAULT_AUDIENCE}, azp {KEYCLOAK_M2M_CLIENT_ID}, bound to {cidr}) ...")
    _vault_step(ssm, vault_id, "configure-jwt", [
        "set -e",
        f"export VAULT_VERSION={_shq(VAULT_VERSION)}",
        f"export TLS_DIR={_shq(DB_TLS_DIR)}",
        f"export VAULT_IP={_shq(vault_ip)}",
        "export IDP_PROVIDER=keycloak",
        f"export BACKEND_CIDR={_shq(cidr)}",
        f"export OIDC_ISSUER={_shq(kc['issuer'])}",
        f"export OIDC_JWKS_URL={_shq(kc['jwks_url'])}",
        f"export OIDC_JWKS_CA_FILE={_shq(DB_TLS_CA)}",
        f"export M2M_CLIENT_ID={_shq(KEYCLOAK_M2M_CLIENT_ID)}",
        f"export VAULT_AUDIENCE={_shq(KEYCLOAK_VAULT_AUDIENCE)}",
        f"bash {_shq(VAULT_SETUP_REMOTE)} configure-jwt",
    ], "ROOT_TOKEN_REVOKED", 300,
        f"On {vault_id}: journalctl -u vault -n 50 (a JWKS fetch error means Vault cannot "
        "reach Keycloak on 8443 or does not trust its certificate).")
    state["vault_jwt_issuer"] = kc["issuer"]
    save_state()
    ok("Vault JWT auth now accepts the Keycloak M2M token (audience "
       f"{KEYCLOAK_VAULT_AUDIENCE}); root token revoked.")


def set_backend_idp_config(session, backend_id: str, args, outputs: dict,
                           kc: dict | None) -> None:
    """Step 6f: the Backend env file names the configured issuer (public values only).

    Keycloak: the COGNITO_* lines from UserData are replaced by IDP_PROVIDER=keycloak
    and the OIDC_* / Vault-certificate settings. Cognito: nothing changes - unless the
    file still says IDP_PROVIDER=keycloak (a switch back), in which case the Cognito
    lines are rewritten from the stack outputs. No restart here; step 7 starts the app.
    """
    if not backend_id or backend_id == "None":
        raise StepError("No Backend instance id to configure the identity provider on.")
    ssm = session.client("ssm")
    wait_for_ssm(ssm, backend_id)
    drop = "|".join(_COGNITO_ENV_KEYS + _KEYCLOAK_ENV_KEYS)
    cmds = ["set -e", f"ENVF={_shq(BACKEND_ENV_FILE)}", 'touch "$ENVF"', 'chmod 600 "$ENVF"']
    if kc is not None:
        lines = [
            ("IDP_PROVIDER", IDP_KEYCLOAK),
            ("OIDC_ISSUER", kc["issuer"]),
            ("OIDC_BACKCHANNEL_URL", kc["backchannel"]),
            ("OIDC_CA_FILE", BACKEND_DB_CA),
            ("OIDC_CLIENT_ID", KEYCLOAK_USER_CLIENT_ID),
            ("OIDC_M2M_CLIENT_ID", KEYCLOAK_M2M_CLIENT_ID),
            ("OIDC_GROUPS_CLAIM", "groups"),
            ("OIDC_CLIENT_ID_CLAIM", "azp"),
            ("OIDC_TOKEN_TYPE_CLAIM", "typ"),
            ("OIDC_TOKEN_TYPE_VALUE", "Bearer"),
            ("OIDC_LOGOUT_REDIRECT_PARAM", "post_logout_redirect_uri"),
            ("VAULT_CLIENT_CERT", BACKEND_VAULT_CLIENT_CERT),
            ("VAULT_CLIENT_KEY", BACKEND_VAULT_CLIENT_KEY),
            ("VAULT_CERT_ROLE", VAULT_BOOTSTRAP_CERT_ROLE),
        ]
        cmds.append(f"sed -i -E '/^({drop})=/d' \"$ENVF\"")
        cmds += [f"printf '%s=%s\\n' {_shq(k)} {_shq(v)} >> \"$ENVF\"" for k, v in lines]
        what = f"Keycloak issuer {kc['issuer']}"
    else:
        domain = re.sub(r"^https://", "", get_output(outputs, "CognitoDomain") or "")
        lines = {
            "COGNITO_USER_POOL_ID": get_output(outputs, "CognitoUserPoolId"),
            "COGNITO_CLIENT_ID": get_output(outputs, "CognitoUserPoolClientId"),
            "COGNITO_DOMAIN": domain,
            "COGNITO_M2M_CLIENT_ID": get_output(outputs, "CognitoM2MClientId"),
        }
        if not all(lines.values()):
            raise StepError("Missing Cognito stack outputs for the Backend env file.")
        rewrite = [f"sed -i -E '/^({drop})=/d' \"$ENVF\""]
        rewrite += [f"printf '%s=%s\\n' {_shq(k)} {_shq(v)} >> \"$ENVF\""
                    for k, v in lines.items()]
        cmds += ["if grep -q '^IDP_PROVIDER=keycloak' \"$ENVF\"; then",
                 *[f"  {c}" for c in rewrite], "  echo IDP_REWRITTEN", "fi"]
        what = "Cognito (unchanged unless it was switched from Keycloak)"
    cmds.append("echo IDP_ENV_OK")
    status, out, serr = ssm_run(ssm, backend_id, cmds, timeout=120,
                                comment="pii-fw-backend-idp")
    if status != "Success" or "IDP_ENV_OK" not in (out or ""):
        raise StepError(f"Writing the identity-provider settings on the Backend failed "
                        f"({status}).\n{serr or out}")
    if "IDP_REWRITTEN" in (out or ""):
        warn("The Backend env file was switched back from Keycloak to Cognito.")
    ok(f"Backend identity provider: {what}.")


def _keycloak_password_credential(password: str) -> dict:
    """A Keycloak password credential carrying a salted PBKDF2 hash, not the password.

    Keycloak verifies it with its pbkdf2-sha512 provider and re-hashes it with the
    realm's policy on the first login. Only this hash reaches SSM.
    """
    # A salt is public (it is stored next to the hash); os.urandom keeps it visibly
    # apart from the secret values this script generates with ``secrets``.
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha512", password.encode("utf-8"), salt,
                                 _KC_PBKDF2_ITERATIONS, dklen=64)
    return {
        "type": "password",
        "temporary": False,
        "secretData": json.dumps({"value": base64.b64encode(digest).decode("ascii"),
                                  "salt": base64.b64encode(salt).decode("ascii"),
                                  "additionalParameters": {}}),
        "credentialData": json.dumps({"hashIterations": _KC_PBKDF2_ITERATIONS,
                                      "algorithm": _KC_PBKDF2_ALGORITHM,
                                      "additionalParameters": {}}),
    }


def create_keycloak_test_user(session, outputs: dict, kc: dict) -> None:
    """Step 13 in keycloak mode: the test user in realm pii-firewall, member of
    pii-firewall-admins, with TEST_USER_PASSWORD (or a generated one) - sent to the
    host as a PBKDF2 hash in a 0600 staged file that the host deletes after import."""
    instance_id = kc["instance_id"]
    user = {
        "username": TEST_USER_EMAIL,
        "email": TEST_USER_EMAIL,
        "emailVerified": True,
        "enabled": True,
        "firstName": "Test",
        "lastName": "User",
        "groups": [f"/{ADMIN_GROUP}"],
        "requiredActions": [],
        "credentials": [_keycloak_password_credential(TEST_USER_PASSWORD)],
    }
    ssm = session.client("ssm")
    wait_for_ssm(ssm, instance_id)
    staged = f"{REMOTE_STAGE_DIR}/keycloak/test-user.json"
    # Inline (inside the SSM command, SHA-256 checked) rather than through S3: the
    # file carries the password's PBKDF2 hash, which is not stored in the bucket.
    ssm_put_file(ssm, instance_id, staged, json.dumps(user).encode("utf-8"), "0600",
                 comment="pii-fw-keycloak-test-user", inline=True)
    _keycloak_step(ssm, instance_id, "test-user", [
        "set -e",
        f"export STAGE_DIR={_shq(REMOTE_STAGE_DIR)}",
        f"export TLS_DIR={_shq(DB_TLS_DIR)}",
        f"export REALM={_shq(KEYCLOAK_REALM)}",
        f"export ADMIN_GROUP={_shq(ADMIN_GROUP)}",
        f"bash {_shq(KEYCLOAK_SETUP_REMOTE)} test-user {_shq(staged)}",
    ], "TEST_USER_OK", 300, f"On {instance_id}: journalctl -u keycloak -n 80")
    ok(f"Test user ready: {TEST_USER_EMAIL} in realm {KEYCLOAK_REALM} "
       f"(password {TEST_USER_LOGIN_HINT}; member of {ADMIN_GROUP}).")
    if not TEST_USER_LOGIN_FROM_ENV:
        warn("The test user's password was generated for this run and is not shown. "
             "Export TEST_USER_PASSWORD and re-run to set a password you know.")


# ---------------------------------------------------------------------------
# Step 13 — Cognito test user
# ---------------------------------------------------------------------------
def create_test_user(session, args, outputs: dict) -> None:
    if idp_mode(args) == IDP_KEYCLOAK:
        create_keycloak_test_user(session, outputs, keycloak_endpoints(session, outputs))
        return
    pool_id = state.get("cognito_user_pool_id") or get_output(outputs, "CognitoUserPoolId")
    if not pool_id:
        raise StepError("No Cognito User Pool id in stack outputs.")
    idp = session.client("cognito-idp")
    try:
        idp.admin_create_user(
            UserPoolId=pool_id,
            Username=TEST_USER_EMAIL,
            UserAttributes=[
                {"Name": "email", "Value": TEST_USER_EMAIL},
                {"Name": "email_verified", "Value": "true"},
            ],
            MessageAction="SUPPRESS",
        )
        info(f"Created Cognito user {TEST_USER_EMAIL}.")
    except idp.exceptions.UsernameExistsException:
        info(f"Cognito user {TEST_USER_EMAIL} already exists; resetting password.")
    except ClientError as exc:
        raise StepError(f"admin_create_user failed: {exc}") from exc

    try:
        idp.admin_set_user_password(
            UserPoolId=pool_id,
            Username=TEST_USER_EMAIL,
            Password=TEST_USER_PASSWORD,
            Permanent=True,
        )
    except ClientError as exc:
        raise StepError(
            f"admin_set_user_password failed: {exc}",
            "The password must satisfy the pool policy (>=12 chars, upper, lower, number, symbol).",
        ) from exc
    # Admin console access is a group membership, not a property of being signed in.
    # Idempotent: adding an existing member is a no-op. A session token issued before
    # this call does not carry the group; the user has to sign in again.
    try:
        idp.admin_add_user_to_group(
            UserPoolId=pool_id, Username=TEST_USER_EMAIL, GroupName=ADMIN_GROUP,
        )
    except ClientError as exc:
        raise StepError(
            f"admin_add_user_to_group failed: {exc}",
            f"Check that the stack created the Cognito group {ADMIN_GROUP!r} "
            "(CognitoAdminGroup) and that the deploy role may call "
            "cognito-idp:AdminAddUserToGroup.",
        ) from exc
    ok(f"Test user ready: {TEST_USER_EMAIL} "
       f"(password {TEST_USER_LOGIN_HINT}; member of {ADMIN_GROUP}).")
    if not TEST_USER_LOGIN_FROM_ENV:
        warn("The test user's password was generated for this run and is not "
             "shown. Export TEST_USER_PASSWORD and re-run this step to set a "
             "password you know, or reset it with: aws cognito-idp "
             f"admin-set-user-password --user-pool-id {pool_id} "
             f"--username {TEST_USER_EMAIL} --password <new> --permanent")


# ---------------------------------------------------------------------------
# Step 14 — health check via SSM
# ---------------------------------------------------------------------------
def health_check(session, args, backend_id: str) -> None:
    if not backend_id:
        warn("No backend instance id; skipping health check.")
        return
    ssm = session.client("ssm")
    cmd = [
        'code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 8 http://localhost:8000/health || echo 000)',
        'echo "HEALTH_HTTP=$code"',
    ]
    last = ""
    until = time.monotonic() + bounded("the Backend /health check", TIMEOUTS["health"])
    for attempt in range(1, 7):
        if time.monotonic() >= until:
            break
        status, out, _ = ssm_run(ssm, backend_id, cmd, timeout=60,
                                 comment="pii-firewall-health")
        last = (out or "").strip()
        if "HEALTH_HTTP=200" in last:
            ok("Backend /health returned 200.")
            return
        info(f"  attempt {attempt}: {last or '<no output>'} (retrying) ...")
        time.sleep(10)
    raise StepError(
        f"Backend {backend_id} /health did not return 200 (last: {last}).",
        f"Check the service: journalctl -u {BACKEND_SERVICE} --no-pager -n 50 on the backend.",
    )


# Check scripts the E2E suite (tests/e2e, scripts/e2e.sh) runs on the Backend over SSM.
E2E_BACKEND_CHECKS = ("vault_e2e_check.py", "bedrock_endpoint_check.py",
                      "gliner_probe_check.py", "vision_probe_check.py")


def ship_e2e_host_checks(session, backend_id: str) -> None:
    """Put the E2E suite's on-host checks on the Backend (verified, like every file)."""
    ssm = session.client("ssm")
    for name in E2E_BACKEND_CHECKS:
        _ship_backend_check(ssm, backend_id, name)
    ok(f"E2E host checks staged on the Backend under {BACKEND_CHECKS_REMOTE}.")


# ---------------------------------------------------------------------------
# Step 15 — summary
# ---------------------------------------------------------------------------
def print_summary(outputs: dict, kc: dict | None = None) -> None:
    b = Color.BOLD
    r = Color.RESET
    print(f"\n{b}================= PII FIREWALL — DEPLOYMENT COMPLETE ================={r}")
    print(f"  {b}Stack{r}              {state['stack_name']}  ({state['region']})")
    print(f"  {b}App URL{r}            {get_output(outputs, 'AppUrl', '<none>')}")
    print(f"  {b}ALB{r}                https://{get_output(outputs, 'AlbDnsName', '<none>')}")
    print(f"  {b}ALB ingress{r}        {state.get('allowed_ingress_cidr') or '<unknown>'}"
          " (deploy.py --allowed-cidr changes it)")
    if kc is None:
        print(f"  {b}Identity provider{r}  Amazon Cognito")
        print(f"  {b}Cognito login (ALB){r}  {get_output(outputs, 'CognitoHostedUIUrl', '<none>')}")
        print(f"  {b}Cognito domain{r}     {get_output(outputs, 'CognitoDomain', '<none>')}")
    else:
        print(f"  {b}Identity provider{r}  Keycloak {KEYCLOAK_VERSION} on {kc['instance_id']}"
              f"  {Color.DIM}(issuer {kc['issuer']}; admin console not routed){r}")
    print(f"  {b}Documents bucket{r}   {get_output(outputs, 'DocumentsBucketName', '<none>')}")
    print(f"  {b}Backend instance{r}   {get_output(outputs, 'BackendInstanceId', '<none>')}")
    print(f"  {b}PII-Detect instance{r}  {get_output(outputs, 'PIIDetectionInstanceId', '<none>')}"
          f"  {Color.DIM}(GLiNER model :8001 behind auth middleware :8000){r}")
    print(f"  {b}NAT instance{r}         {get_output(outputs, 'NatInstanceId', '<none>')}"
          f"  {Color.DIM}(outbound internet for the Local Zone private subnet){r}")
    vl = state.get("vl_instance_id") or "<not deployed>"
    vl_note = " (launched by deploy.py)" if state.get("vl_instance_launched") else ""
    print(f"  {b}VL model instance{r}    {vl}{vl_note}"
          f"  {Color.DIM}(vLLM: Gemma 4 E2B :8001 + nomic-embed-text :8003 behind auth "
          f"middleware :8000){r}")
    if state.get("vault_deployed"):
        print(f"  {b}HashiCorp Vault{r}    https://{state.get('vault_endpoint') or '<vault>:8200'}"
              f"  {Color.DIM}(token map + HMAC/LUKS keys; JWT auth with the M2M token; "
              f"root token revoked){r}")
    luks = [label for role, label in (("vault", "Vault host /var/lib/pgsql"),
                                      ("backend", "Backend /var/lib/pii-firewall"),
                                      ("keycloak", "Keycloak host /var/lib/pgsql"))
            if state.get(f"luks_{role}")]
    if luks:
        print(f"  {b}LUKS volumes{r}       {', '.join(luks)}"
              f"  {Color.DIM}(LUKS2 on EBS-encrypted gp3; keys in Vault){r}")
    if state.get("postgres_deployed"):
        ep = state.get("db_endpoint") or f"<vault>:{DB_PORT}"
        wired = "Backend wired" if state.get("backend_db_wired") else "Backend NOT wired"
        print(f"  {b}Vault PostgreSQL{r}   {ep}"
              f"  {Color.DIM}(db {DB_NAME}; TLS; Vault-issued credentials; {wired}){r}")
    if state.get("inference_auth_deployed"):
        print(f"  {b}Inference auth{r}      enabled — Backend calls the inference tier with "
              "an IdP M2M token; each host verifies it against the IdP JWKS on :8000.")
    print(f"\n  {b}Test user{r}          {TEST_USER_EMAIL}"
          f"  {Color.DIM}(password {TEST_USER_LOGIN_HINT}){r}")
    print(f"\n  {Color.DIM}State saved to {STATE_FILE}{r}")
    print(f"  {Color.DIM}Tear down with: python scripts/undeploy.py "
          f"--profile <p> --region {state['region']}{r}")
    print(f"{b}====================================================================={r}\n")


# ---------------------------------------------------------------------------
# Confirmation gate (billable resources)
# ---------------------------------------------------------------------------
def confirm(args) -> None:
    if args.yes:
        return
    warn(f"About to deploy '{args.stack_name}' to {args.region}. This creates "
         "BILLABLE resources (large EC2, NAT instance, ALB, EBS, "
         f"{'Cognito' if idp_mode(args) == IDP_COGNITO else 'a Keycloak m7i.large host'}, "
         "Bedrock Guardrail).")
    # Worth saying out loud: the NAT is an instance because the Istanbul Local Zone
    # has no NAT gateway, and it cannot be a cheap burstable one because that zone
    # offers only the c7i/m7i/r7i families.
    warn("Outbound internet for the private subnet is a NAT instance "
         f"({TEMPLATE_DEFAULT_INSTANCE_TYPES['NatInstanceType']} by default): this "
         "Local Zone has no NAT gateway and no t3/t4g to fall back to.")
    if not args.skip_inference_auth and not args.skip_gemma and not args.no_launch_vl:
        warn(f"It may also LAUNCH a standalone {args.vl_instance_type} Gemma-VL instance "
             f"('{args.vl_instance_name}', NOT in the stack) if one is not already present. "
             "undeploy.py terminates it via its Name tag.")
    if not sys.stdin.isatty():
        warn("Non-interactive shell detected; proceeding (pass --yes to silence this).")
        return
    reply = input("Type 'deploy' to continue: ").strip()
    if reply != "deploy":
        err("Aborted by user.")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Deploy the full PII Firewall prototype (all components).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--profile", help="AWS profile name (from ~/.aws/credentials).")
    p.add_argument("--region", default="eu-central-1", help="AWS region.")
    p.add_argument("--stack-name", default=DEFAULT_STACK_NAME, help="CloudFormation stack name.")
    p.add_argument("--environment", default="dev", choices=["dev", "prod"],
                   help="Environment parameter passed to the template.")
    p.add_argument("--certificate-arn", help="Reuse an existing ACM cert instead of importing one.")
    p.add_argument(
        "--identity-provider", choices=[IDP_COGNITO, IDP_KEYCLOAK], default=IDP_COGNITO,
        help=("Who authenticates users and issues the M2M tokens: Amazon Cognito "
              "(default) or a self-managed Keycloak host in the Local Zone (stack "
              "parameter IdentityProvider). The two are alternatives; exactly one is "
              "deployed."),
    )
    p.add_argument(
        "--allowed-cidr", default=None,
        help=("IPv4 CIDR allowed to reach the ALB on 443 (stack parameter "
              "AllowedIngressCidr). Default: the public IPv4 address of this machine as "
              "a /32, read on every run, so an update follows a changed address."),
    )
    p.add_argument(
        "--allow-identity-provider-switch", action="store_true",
        help=("Allow --identity-provider to differ from the existing stack's. "
              "Destructive: the other provider's users and all sessions are deleted."),
    )
    p.add_argument(
        "--no-bedrock-source-vpce", action="store_true",
        help=("Fallback only: deploy EnforceBedrockSourceVpce=false, i.e. the Backend's "
              "Bedrock permissions without the aws:SourceVpce / "
              "bedrock:InferenceProfileArn conditions and the default Bedrock "
              "endpoint policy. Use it if live verification shows the conditions "
              "block invocation."),
    )
    p.add_argument("--template-bucket", "--artifacts-bucket", dest="template_bucket",
                   help="Override the name of the regional bucket that holds the "
                        "CloudFormation template during a stack operation.")

    p.add_argument("--skip-app-deploy", action="store_true",
                   help="Skip step 7 (deploy full app to the backend).")
    p.add_argument("--skip-postgres", action="store_true",
                   help="Skip steps 6g and 10 (PostgreSQL and the Vault database "
                        "credentials on the Vault instance, the Backend "
                        "RULESDB_URL/VECTORDB_URL settings, pgvector and the schema) and "
                        "the database part of the step 7 check.")
    p.add_argument("--skip-vault", action="store_true",
                   help="Skip step 6b (HashiCorp Vault install/configure) and step 6c. "
                        "Only for a re-run on a stack whose Vault is already set up: the "
                        "app reads its HMAC key from Vault and will not start without it.")
    p.add_argument("--skip-luks", action="store_true",
                   help="Skip steps 6c and 7b (LUKS data volumes on the Vault host and "
                        "the Backend). Keycloak mode always sets up the Keycloak host's "
                        "volume in step 6d: its PostgreSQL refuses to start without it.")

    # -- Inference tier (steps 8-9 auth + 11-12 models) --------------------
    infer = p.add_argument_group(
        "inference tier (auth middleware + GLiNER + Gemma-VL models)"
    )
    infer.add_argument("--skip-inference-auth", action="store_true",
                       help="Skip the inference auth middleware (steps 8-9) and both "
                            "inference models (steps 11-12).")
    infer.add_argument("--skip-gliner-model", action="store_true",
                       help="Skip step 11 (GLiNER model install on the PII-Detect host).")
    infer.add_argument("--skip-gemma", action="store_true",
                       help="Skip step 12 (Gemma-VL model + launching the VL instance).")
    infer.add_argument("--no-launch-vl", action="store_true",
                       help="In step 12, do not launch a VL instance if none is found "
                            "(only deploy onto an existing/discovered host).")
    infer.add_argument("--vl-instance-id",
                       help="Explicit Gemma-VL instance id (skips tag discovery).")
    infer.add_argument("--vl-instance-name", default=None,
                       help="Name tag used to discover/launch the VL instance "
                            "(default: <stack>-vl-model; pii-firewall-vl-model-"
                            "<environment> for the stack pii-firewall). The instance "
                            "is FOUND by its pii-firewall-stack tag, not by this name.")
    infer.add_argument("--vl-instance-type", default=DEFAULT_VL_INSTANCE_TYPE,
                       help="Instance type used when launching the VL host.")
    infer.add_argument("--vl-volume-size", type=int, default=DEFAULT_VL_VOLUME_SIZE,
                       help="Root EBS size (GiB) for a launched VL host (Gemma weights).")
    infer.add_argument("--gliner-model-id", default=DEFAULT_GLINER_MODEL_ID,
                       help="HuggingFace model id for GLiNER PII detection.")
    infer.add_argument("--gliner-runtime", choices=("auto", "torch"), default="auto",
                       help="auto (default): export GLiNER to ONNX on the host and serve "
                            "it only if it gives the same entities as PyTorch on the "
                            "fixed sample set (scripts/pii-detect/gliner_samples.json); "
                            "torch: skip the comparison and serve PyTorch.")
    # Retired: ONNX is now chosen by the on-host comparison. Accepted so an old
    # command line still parses; it changes nothing.
    infer.add_argument("--gliner-onnx", action="store_true", help=argparse.SUPPRESS)
    infer.add_argument("--torch-index", default=DEFAULT_TORCH_INDEX,
                       help="pip index URL for the GLiNER torch CPU wheels.")

    p.add_argument("--deadline-min", type=int, default=DEFAULT_DEADLINE_MIN,
                   help="Hard limit for the whole deploy, in minutes. Every wait is "
                        "capped by the time left; when it is reached the current step "
                        "fails and names what it was waiting for.")
    p.add_argument("-y", "--yes", action="store_true", help="Skip the confirmation prompt.")
    return p


def print_step_durations() -> None:
    """Every step's start time and duration, so a slow step stands out."""
    if not STEP_CLOCK.records:
        return
    print(f"\n{Color.BOLD}Step durations{Color.RESET}")
    for line in STEP_CLOCK.summary_lines():
        print(line)


def _failure_host_note() -> None:
    """Where the hosts stand after a failed step."""
    step = CURRENT_STEP.get("index")
    print(f"{Color.DIM}  Failed in step {step} ({CURRENT_STEP.get('title')}). Files reach "
          "the hosts only after their SHA-256 matches and are renamed into place, and "
          "the Backend app switches release only after the new one is fully installed, "
          "so no host runs a partial file. The steps after this one did not run; "
          "re-run deploy.py to converge.{Color.RESET}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    global STATE_FILE, DEADLINE, STEP_CLOCK
    args = build_parser().parse_args(argv)
    if args.deadline_min < 1:
        err("--deadline-min must be at least 1.")
        return 2
    DEADLINE = deadlines.Deadline(args.deadline_min * 60, label="deploy")
    STEP_CLOCK = deadlines.StepClock()
    try:
        stack_names.validate_stack_name(args.stack_name)
    except stack_names.StackNameError as exc:
        err(f"Invalid --stack-name: {exc}")
        return 2
    STATE_FILE = state_file_for(args.stack_name)

    # Seed state for undeploy.
    state["stack_name"] = args.stack_name
    state["region"] = args.region
    state["profile"] = args.profile
    state["environment"] = args.environment
    state["started_at"] = datetime.now(timezone.utc).isoformat()

    # Default the Gemma-VL Name tag from the environment when not supplied.
    if not args.vl_instance_name:
        args.vl_instance_name = stack_names.vl_instance_name(args.stack_name,
                                                             args.environment)
    state["vl_instance_name"] = args.vl_instance_name

    # Reuse a prior cert ARN recorded for this same stack/region (avoids leaks).
    if STATE_FILE.is_file():
        try:
            prior = json.loads(STATE_FILE.read_text())
            if (prior.get("stack_name") == args.stack_name
                    and prior.get("region") == args.region
                    and prior.get("certificate_managed")):
                state["certificate_arn"] = prior.get("certificate_arn")
        except (json.JSONDecodeError, OSError):
            pass

    try:
        # Every client gets explicit connect/read timeouts and bounded retries.
        session = deadlines.BoundedSession(
            boto3.Session(profile_name=args.profile, region_name=args.region))
        ident = session.client("sts").get_caller_identity()
        info(f"Authenticated as {ident['Arn']}")
        info(f"Deploy deadline: {args.deadline_min} min (--deadline-min).")
    # A profile, credential or endpoint problem (BotoCoreError), a refusal
    # (ClientError), the deadline (a RuntimeError) or an answer without an Arn
    # (KeyError).
    except (BotoCoreError, ClientError, RuntimeError, KeyError) as exc:
        err(f"Could not establish an AWS session: {exc}")
        err("Configure credentials (e.g. --profile) and try again.")
        return 1

    confirm(args)

    # An error of a type _run_steps does not handle still fails the step (Step prints
    # FAIL) and the run: the partial state is saved, the error is named and the
    # exit status is 1.
    finished = False
    try:
        status = _run_steps(session, args)
        finished = True
    finally:
        if not finished:
            error = sys.exc_info()[1]
            if isinstance(error, Exception):
                save_state()
                err(f"Unexpected error ({type(error).__name__}): {error}")
                _failure_host_note()
                print(f"{Color.DIM}  Partial state saved to {STATE_FILE}; "
                      f"run undeploy.py to clean up.{Color.RESET}", file=sys.stderr)
                print_step_durations()
                raise SystemExit(1)
    return status


# What a step can raise besides StepError, reported as an unexpected error with exit
# status 1: the AWS API (ClientError, BotoCoreError, WaiterError), the deploy deadline
# and other runtime errors (RuntimeError), files and the network (OSError) and an
# answer of an unexpected shape (ValueError, KeyError, TypeError, IndexError). Any
# other type is handled the same way by main().
DEPLOY_ERRORS = (ClientError, BotoCoreError, WaiterError, RuntimeError, OSError,
                 ValueError, KeyError, TypeError, IndexError)


def _run_steps(session, args) -> int:
    """Steps 1 to 15. Returns the exit status."""
    try:
        with Step(1, "Self-signed ACM certificate"):
            ensure_certificate(session, args)
        save_state()

        with Step(2, "Template bucket in the Region (private, TLS-only, SSE-S3)"):
            bucket = ensure_template_bucket(session, args)
        save_state()

        with Step(3, "Upload CloudFormation template"):
            template_url = upload_template(session, args, bucket)
        save_state()

        with Step(4, "Deploy CloudFormation stack (template object removed afterwards)"):
            args.allowed_cidr = resolve_allowed_cidr(args)
            state["allowed_ingress_cidr"] = args.allowed_cidr
            info(f"ALB ingress (AllowedIngressCidr): {args.allowed_cidr}")
            deploy_stack(session, args, template_url)
        save_state()

        with Step(5, "Confirm stack status"):
            st = stack_status(session.client("cloudformation"), args.stack_name)
            if st not in ("CREATE_COMPLETE", "UPDATE_COMPLETE"):
                raise StepError(f"Unexpected stack status: {st}")
            info(f"Stack status: {st}")

        with Step(6, "Read stack outputs + this run's prefix in the artifacts bucket"):
            outputs = fetch_outputs(session, args)
            # Before any step that delivers a file to a host.
            prepare_artifacts(session, args, outputs)
            check_alb_reachable(get_output(outputs, "AlbDnsName"), args.allowed_cidr)
        save_state()

        backend_id = get_output(outputs, "BackendInstanceId")
        gliner_id = get_output(outputs, "PIIDetectionInstanceId")
        state["pii_detection_instance_id"] = gliner_id
        vault_id = get_output(outputs, "VaultInstanceId")
        state["vault_instance_id"] = vault_id
        mode = idp_mode(args)
        state["identity_provider"] = mode
        # Keycloak mode: the realm's public and in-VPC URLs (public values).
        kc = keycloak_endpoints(session, outputs) if mode == IDP_KEYCLOAK else None

        # -- Step 6a (keycloak): keys + CSRs on the Keycloak host and the Backend ---
        csrs = None
        if kc is None or args.skip_vault:
            with Step("6a", "Keycloak-mode TLS keys and CSRs (skipped)"):
                info("Cognito mode: nothing to do." if kc is None else
                     "--skip-vault set: the certificates from the last deploy are kept "
                     "(the CA was not rotated).")
        else:
            with Step("6a", "Keycloak-mode TLS keys and CSRs (Keycloak host + Backend)"):
                csrs = request_keycloak_mode_certificates(session, kc["instance_id"],
                                                          backend_id)

        # -- Steps 6b-6c: HashiCorp Vault + the Vault host's LUKS volume --------
        # Before the app (step 7): the app reads its HMAC key from Vault at startup
        # and refuses to start without it.
        vault_tls = None
        if args.skip_vault:
            with Step("6b", "HashiCorp Vault on the Vault host (skipped)"):
                warn("--skip-vault set: Vault is assumed to be installed, unsealed and "
                     "configured already; the Backend will not start otherwise.")
        else:
            with Step("6b", "HashiCorp Vault on the Vault host (install, init, "
                            f"{'JWT auth' if kc is None else 'certificate logins'}, keys)"):
                vault_tls = deploy_vault(session, args, vault_id, backend_id, outputs,
                                         keycloak=kc, csrs=csrs)
            save_state()

        if args.skip_luks or args.skip_vault:
            with Step("6c", "LUKS data volume on the Vault host (skipped)"):
                info("--skip-luks/--skip-vault set; /var/lib/pgsql left as it is.")
        else:
            with Step("6c", "LUKS data volume on the Vault host (/var/lib/pgsql)"):
                setup_luks_volume(session, vault_id, outputs, "vault")

        # -- Steps 6d-6f: the identity provider ---------------------------------
        # Keycloak must serve its JWKS before Vault's JWT config is written (6e), and
        # both before the app starts (step 7): its startup reads the client secrets
        # (certificate login) and then logs in to Vault with a Keycloak M2M token.
        if kc is None:
            with Step("6d", "Keycloak (skipped: IdentityProvider=cognito)"):
                info("Cognito mode: the user pool and app clients are stack resources.")
            with Step("6e", "Vault JWT auth bound to Keycloak (skipped)"):
                info("Cognito mode: step 6b bound Vault's JWT auth to the user pool.")
        else:
            with Step("6d", "Keycloak on its own host (install, LUKS, PostgreSQL, realm, "
                            "client secrets -> Vault)"):
                deploy_keycloak(session, args, outputs, kc,
                                vault_tls[0] if vault_tls else _vault_private_ip(session, vault_id))
            if args.skip_vault:
                with Step("6e", "Vault JWT auth bound to Keycloak (skipped)"):
                    info("--skip-vault set.")
            else:
                with Step("6e", "Vault JWT auth bound to Keycloak"):
                    configure_vault_jwt_for_keycloak(session, args, vault_id, backend_id,
                                                     outputs, kc)
        with Step("6f", "Backend identity-provider settings (public values only)"):
            set_backend_idp_config(session, backend_id, args, outputs, kc)
        save_state()

        # -- Step 6g: PostgreSQL + Vault database credentials -------------------
        # Before the app (step 7): its startup reads database/creds/piifw-app, and the
        # step-7 check reads one and runs SELECT 1 over TLS with it.
        db_endpoint = None
        if args.skip_postgres:
            with Step("6g", "PostgreSQL + Vault database credentials (skipped)"):
                info("--skip-postgres set; leaving the Vault DB tier untouched.")
        else:
            with Step("6g", "PostgreSQL + Vault database credentials (TLS, pg_hba, "
                            "group role, database engine, Backend DB settings)"):
                db_endpoint = deploy_database_credentials(
                    session, args, vault_id, backend_id, outputs, tls=vault_tls,
                    keycloak=kc)
            save_state()

        if args.skip_app_deploy:
            with Step(7, "Deploy full app to Backend (skipped)"):
                info("--skip-app-deploy set; leaving the backend bootstrap app in place.")
        else:
            with Step(7, "Deploy full app to Backend via SSM (+ verify Backend -> Vault "
                         "and a database credential over TLS)"):
                deploy_app(session, args, backend_id)
                verify_backend_vault(session, backend_id, database=not args.skip_postgres)
        save_state()

        if args.skip_luks:
            with Step("7b", "LUKS data volume on the Backend (skipped)"):
                info("--skip-luks set; /var/lib/pii-firewall left as it is.")
        else:
            with Step("7b", "LUKS data volume on the Backend (/var/lib/pii-firewall)"):
                setup_luks_volume(session, backend_id, outputs, "backend")

        # -- Steps 8-9: inference auth middleware + Backend Cognito config ------
        # The M2M client id is a stack output (public). Its secret, and the browser
        # client's, are never read here: the Backend fetches both at startup with
        # its own role. Deploy-time checks that need a token run ON the Backend and
        # mint it there (scripts/backend-checks/).
        m2m_client_id = (get_output(outputs, "CognitoM2MClientId") if kc is None
                         else KEYCLOAK_M2M_CLIENT_ID)
        # Keycloak mode: the inference hosts verify tokens against Keycloak's private
        # address, so they need this deploy's CA certificate (public).
        oidc_ca = None
        if kc is not None:
            oidc_ca = vault_tls[1] if vault_tls else read_deploy_ca(session, vault_id)
        # Where authenticated inference probes run from. None when the full app was
        # not deployed (--skip-app-deploy): the bootstrap app has no check helpers.
        check_host = None if args.skip_app_deploy else backend_id

        vl_id = None
        vl_middleware_done = False
        if args.skip_inference_auth:
            with Step(8, "Deploy auth middleware to inference instances (skipped)"):
                info("--skip-inference-auth set; skipping the inference auth tier.")
            with Step(9, "Backend IdP config (skipped)"):
                info("--skip-inference-auth set.")
        else:
            with Step(8, "Deploy auth middleware to inference instances"):
                # GLiNER host is always present as a stack resource.
                install_auth_middleware(
                    session, args, gliner_id, app_dir=GLINER_APP_DIR,
                    inference_unit=GLINER_MODEL_SERVICE, outputs=outputs,
                    m2m_client_id=m2m_client_id, label="GLiNER",
                    keycloak=kc, oidc_ca=oidc_ca,
                    routes=PII_DETECT_UPSTREAM_ROUTES,
                    m2m_only_paths=PII_DETECT_M2M_ONLY_PATHS,
                )
                # Gemma-VL host: set it up here if it already exists; otherwise
                # step 12 launches it and installs the middleware then.
                if args.skip_gemma:
                    info("--skip-gemma set; not touching a VL host in step 8.")
                else:
                    vl_id = discover_vl_instance(session, args)
                    if vl_id:
                        info(f"Found existing VL instance {vl_id}; installing middleware.")
                        install_auth_middleware(
                            session, args, vl_id, app_dir=GEMMA_APP_DIR,
                            inference_unit="", outputs=outputs,
                            m2m_client_id=m2m_client_id, label="Gemma-VL",
                            keycloak=kc, oidc_ca=oidc_ca, routes=VL_UPSTREAM_ROUTES,
                        )
                        vl_middleware_done = True
                        state["vl_instance_id"] = vl_id
                    else:
                        info("No VL instance found yet; it is launched and set up in step 12.")
                state["inference_auth_deployed"] = True
            save_state()

            with Step(9, "Backend IdP config (client id only; secrets fetched at runtime)"):
                set_backend_cognito_config(
                    session, backend_id, m2m_client_id,
                    get_output(outputs, "AdminAlertTopicArn"),
                    m2m_env_var=("COGNITO_M2M_CLIENT_ID" if kc is None
                                 else "OIDC_M2M_CLIENT_ID"))

        # -- Step 10: pgvector, RulesDB schema, Backend -> DB check ---------------
        # Needs the app's code on the Backend (step 7). Independent of the inference
        # tier: runs even with --skip-inference-auth.
        if db_endpoint is None:
            with Step(10, "pgvector + RulesDB schema + Backend -> DB check (skipped)"):
                info("--skip-postgres set; leaving the Vault DB tier untouched.")
        else:
            with Step(10, "pgvector + RulesDB schema + verify Backend -> DB"):
                deploy_database_schema(session, args, vault_id, backend_id,
                                       db_endpoint[0])
            save_state()

        # -- Steps 11-12: inference models (GLiNER + Gemma-VL) -----------------
        if args.skip_inference_auth:
            with Step(11, "Deploy GLiNER model on PII-Detect (skipped)"):
                info("--skip-inference-auth set.")
            with Step("11b", "Wire + verify Layer 1 detection (skipped)"):
                warn("--skip-inference-auth set: PII_DETECT_URL was not written and the "
                     "Backend -> GLiNER path was NOT verified. If the Backend has no "
                     "working PII_DETECT_URL, every /chat answers 503 and every /upload "
                     "fails (by design: there is no fallback detector).")
            with Step("11c", "Verify Tier 2 OCR (skipped)"):
                warn("--skip-inference-auth set: OCR_SERVICE_URL was not written or "
                     "verified. Without it every page with no text layer fails as "
                     "unverifiable (there is no local OCR engine on the Backend).")
            with Step(12, "Deploy the vision models on the VL instance (skipped)"):
                info("--skip-inference-auth set.")
        else:
            if args.skip_gliner_model:
                with Step(11, "Deploy GLiNER model on PII-Detect (skipped)"):
                    info("--skip-gliner-model set; leaving the PII-Detect model as-is.")
            else:
                with Step(11, "Deploy GLiNER model on the PII-Detect instance"):
                    deploy_gliner_model(session, args, gliner_id, check_host)

            # Runs even with --skip-gliner-model: the Backend must know where its Layer 1
            # detector is, and the check must pass, or /chat and /upload fail closed.
            # Ordered after step 9 (Backend Cognito config; the check fetches the M2M
            # secret with the Backend's role to mint its token) and step 11 (the model behind the middleware).
            with Step("11b", "Wire + verify Layer 1 detection (Backend -> GLiNER)"):
                identity = read_pii_detect_identity(session, gliner_id,
                                                    args.gliner_model_id)
                set_backend_detect_endpoint(session, backend_id, gliner_id, identity)
                verify_backend_detection(session, backend_id)
            save_state()

            # Tier 2 OCR runs on the same host. The Backend has no local engine, so
            # this check must pass or every scanned page fails as unverifiable.
            if args.skip_app_deploy:
                with Step("11c", "Verify Tier 2 OCR (Backend -> /ocr) (skipped)"):
                    warn("--skip-app-deploy set: the Backend has no check helpers; the "
                         "OCR path was NOT verified.")
            else:
                with Step("11c", "Verify Tier 2 OCR (Backend -> PII-Detect /ocr) + "
                                 "measured host usage"):
                    verify_backend_ocr(session, backend_id, gliner_id)
            save_state()

            if args.skip_gemma:
                with Step(12, "Deploy the vision models on the VL instance (skipped)"):
                    info("--skip-gemma set; not deploying the Gemma-VL tier.")
            else:
                with Step(12, "Serve Gemma 4 E2B and nomic-embed-text with vLLM on the VL instance"):
                    if not vl_id:
                        vl_id = discover_vl_instance(session, args)
                    if not vl_id:
                        if args.no_launch_vl:
                            raise StepError(
                                "No VL instance found and --no-launch-vl was set.",
                                f"Tag a host as '{args.vl_instance_name}', pass "
                                "--vl-instance-id, or drop --no-launch-vl to launch one.",
                            )
                        vl_id = launch_vl_instance(session, args, gliner_id)
                    state["vl_instance_id"] = vl_id
                    if not vl_middleware_done:
                        install_auth_middleware(
                            session, args, vl_id, app_dir=GEMMA_APP_DIR,
                            inference_unit="", outputs=outputs,
                            m2m_client_id=m2m_client_id, label="Gemma-VL",
                            keycloak=kc, oidc_ca=oidc_ca, routes=VL_UPSTREAM_ROUTES,
                        )
                    deploy_gemma_model(session, vl_id, check_host)
                    # The VL host is only useful to the document pipeline once the
                    # Backend knows how to reach it. Do this here rather than in
                    # step 9: the host's IP is not known until it has been launched.
                    set_backend_vision_endpoint(
                        session, backend_id, vl_id, DEFAULT_VISION_MODEL_ID,
                        DEFAULT_EMBEDDING_MODEL_ID, verify_model=DEFAULT_VERIFY_MODEL_ID,
                    )
                save_state()

        with Step(13, f"Create the test user ({'Cognito' if kc is None else 'Keycloak'})"):
            create_test_user(session, args, outputs)
        save_state()

        if args.skip_app_deploy:
            with Step(14, "Backend health check (skipped)"):
                info("--skip-app-deploy set; skipping /health check.")
        else:
            with Step(14, "Backend health check (/health via SSM) + E2E host checks"):
                health_check(session, args, backend_id)
                ship_e2e_host_checks(session, backend_id)

        with Step(15, "Summary"):
            print_summary(outputs, kc)

    except StepError as exc:
        save_state()
        err(str(exc))
        if exc.suggestion:
            print(f"{Color.YELLOW}  Next step:{Color.RESET} {exc.suggestion}", file=sys.stderr)
        _failure_host_note()
        print(f"{Color.DIM}  Partial state saved to {STATE_FILE}; "
              f"run undeploy.py to clean up.{Color.RESET}", file=sys.stderr)
        print_step_durations()
        return 1
    except KeyboardInterrupt:
        save_state()
        err("Interrupted. Partial state saved; run undeploy.py to clean up.")
        print_step_durations()
        return 130
    except DEPLOY_ERRORS as exc:
        save_state()
        err(f"Unexpected error: {exc}")
        _failure_host_note()
        print(f"{Color.DIM}  Partial state saved to {STATE_FILE}; "
              f"run undeploy.py to clean up.{Color.RESET}", file=sys.stderr)
        print_step_durations()
        return 1

    save_state()
    print_step_durations()
    return 0


if __name__ == "__main__":
    sys.exit(main())
