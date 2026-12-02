#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# =============================================================================
# install.sh - deploy the PII Firewall auth middleware onto ONE inference host.
#
# Run this ON the inference instance (via SSM RunShellScript, user-data, or an
# interactive session). It is idempotent and reversible. Deploy it identically
# to BOTH inference hosts:
#     GLiNER   -> i-0123456789abcdef0
#     Gemma-VL -> i-0abcdef1234567890
#
# What it does
#   1. Installs auth_middleware.py to $APP_DIR (default /opt/pii-detect).
#   2. Creates a venv there with pinned pyjwt + cryptography.
#   3. Writes /etc/pii-firewall-auth.env (chmod 600) from the env vars below.
#   4. Installs + starts the pii-firewall-auth.service systemd unit on
#      $LISTEN_PORT (default 8000 - the port the security group exposes).
#   5. If $INFERENCE_UNIT is given, flips that service to bind 127.0.0.1:$BACKEND_PORT
#      (default 8001) so the model is reachable ONLY through the middleware.
#   6. Verifies both services and that unauthenticated requests are rejected.
#
# Required env
#   COGNITO_USER_POOL_ID    e.g. eu-central-1_ABC123 (the JWKS issuer)
#   COGNITO_CLIENT_ID       browser app client id (verified against a user token)
#   COGNITO_M2M_CLIENT_ID   the Backend's machine-to-machine app client id. An
#                           access token's client_id is pinned to it. This is a
#                           PUBLIC identifier - the client SECRET stays on the
#                           Backend and is never deployed here.
#   COGNITO_DOMAIN          hosted-UI host (scheme optional)
#
# Keycloak mode (or any OIDC issuer) instead of Cognito: set OIDC_ISSUER and
# OIDC_M2M_CLIENT_ID (COGNITO_USER_POOL_ID / COGNITO_M2M_CLIENT_ID may then be
# empty), plus OIDC_JWKS_URL, OIDC_CA_FILE, OIDC_CLIENT_ID, OIDC_AUTHORIZE_URL,
# OIDC_CLIENT_ID_CLAIM (azp), OIDC_TOKEN_TYPE_CLAIM (typ) and OIDC_TOKEN_TYPE_VALUE
# (Bearer). They are appended to the env file only when set, so a Cognito host's
# env file is unchanged.
#
# There is deliberately no shared-secret variable: the middleware accepts only an
# IdP token it can verify against the IdP's JWKS.
#
# Optional env (defaults shown)
#   APP_DIR=/opt/pii-detect
#   LISTEN_PORT=8000            # public-facing, auth-checked (SG-exposed)
#   BACKEND_PORT=8001           # internal, localhost-only (real model server)
#   COGNITO_REGION=eu-central-1
#   COGNITO_M2M_SCOPE=pii-firewall/inference
#   COGNITO_REDIRECT_URI=       # optional redirect_uri on the login URL
#   INFERENCE_UNIT=             # systemd unit of the existing model server to flip
#                               # (e.g. gliner.service / gemma.service). If unset,
#                               # the flip is skipped and you must move the model
#                               # to 127.0.0.1:$BACKEND_PORT yourself.
#   MIDDLEWARE_SRC=<script dir>/auth_middleware.py   # source to install
#   LOG_SAFETY_SRC=<dir of MIDDLEWARE_SRC>/log_safety.py  # module it imports
#   UPSTREAM_ROUTES=            # path=loopback-URL pairs routed past BACKEND_URL
#                               # (PII-Detection host: /ocr=http://127.0.0.1:8002,
#                               #  VL host: /v1/embeddings=http://127.0.0.1:8003)
#   M2M_ONLY_PATHS=             # paths that take only the M2M token (/ocr)
#
# Usage (example, on the GLiNER host)
#   sudo COGNITO_USER_POOL_ID=... COGNITO_CLIENT_ID=... COGNITO_M2M_CLIENT_ID=... \
#        COGNITO_DOMAIN=pool.auth.eu-central-1.amazoncognito.com \
#        INFERENCE_UNIT=gliner.service ./install.sh
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- config (env with defaults) ---------------------------------------------
APP_DIR="${APP_DIR:-/opt/pii-detect}"
LISTEN_HOST="${LISTEN_HOST:-0.0.0.0}"
LISTEN_PORT="${LISTEN_PORT:-8000}"
BACKEND_PORT="${BACKEND_PORT:-8001}"
BACKEND_URL="${BACKEND_URL:-http://127.0.0.1:${BACKEND_PORT}}"
COGNITO_REGION="${COGNITO_REGION:-eu-central-1}"
COGNITO_USER_POOL_ID="${COGNITO_USER_POOL_ID:-}"
COGNITO_CLIENT_ID="${COGNITO_CLIENT_ID:-}"
COGNITO_DOMAIN="${COGNITO_DOMAIN:-}"
COGNITO_REDIRECT_URI="${COGNITO_REDIRECT_URI:-}"
COGNITO_M2M_CLIENT_ID="${COGNITO_M2M_CLIENT_ID:-}"
COGNITO_M2M_SCOPE="${COGNITO_M2M_SCOPE:-pii-firewall/inference}"
PROXY_TIMEOUT="${PROXY_TIMEOUT:-300}"
JWKS_TTL="${JWKS_TTL:-3600}"
PUBLIC_PATHS="${PUBLIC_PATHS:-}"
UPSTREAM_ROUTES="${UPSTREAM_ROUTES:-}"
M2M_ONLY_PATHS="${M2M_ONLY_PATHS:-}"
LOG_LEVEL="${LOG_LEVEL:-INFO}"
INFERENCE_UNIT="${INFERENCE_UNIT:-}"
MIDDLEWARE_SRC="${MIDDLEWARE_SRC:-$SCRIPT_DIR/auth_middleware.py}"
LOG_SAFETY_SRC="${LOG_SAFETY_SRC:-$(dirname "$MIDDLEWARE_SRC")/log_safety.py}"

# Pinned to match backend/requirements.txt: a Cognito token is now the ONLY
# accepted credential, so the middleware refuses to start without these.
PYJWT_VERSION="${PYJWT_VERSION:-2.15.1}"
CRYPTOGRAPHY_VERSION="${CRYPTOGRAPHY_VERSION:-50.0.1}"

ENV_FILE=/etc/pii-firewall-auth.env
UNIT_FILE=/etc/systemd/system/pii-firewall-auth.service

log()  { printf '[install] %s\n' "$*"; }
die()  { printf '[install][ERROR] %s\n' "$*" >&2; exit 1; }

# Generic OIDC settings (Keycloak mode), appended only when set. Values are public
# (URLs, ids, claim names, a file path) and must be single tokens.
append_oidc_env() {
  local name value
  for name in OIDC_ISSUER OIDC_JWKS_URL OIDC_CA_FILE OIDC_AUTHORIZE_URL OIDC_CLIENT_ID OIDC_M2M_CLIENT_ID OIDC_CLIENT_ID_CLAIM OIDC_TOKEN_TYPE_CLAIM OIDC_TOKEN_TYPE_VALUE; do
    value="${!name:-}"
    [[ -z "$value" ]] && continue
    [[ "$value" =~ ^[A-Za-z0-9._:/@%+=~-]+$ ]] || die "$name has an unexpected value"
    printf '%s=%s\n' "$name" "$value" >> "$ENV_FILE"
  done
}

[[ "${EUID:-$(id -u)}" -eq 0 ]] || die "must run as root (sudo)."

# --- validate required inputs ------------------------------------------------
if [[ -n "${OIDC_ISSUER:-}" ]]; then
  # Keycloak mode: the issuer, its JWKS and the M2M client id come from OIDC_*.
  [[ "${OIDC_ISSUER}" == https://* ]] || die "OIDC_ISSUER must be an https URL."
  [[ -n "${OIDC_M2M_CLIENT_ID:-}" ]] \
    || die "OIDC_M2M_CLIENT_ID is required: without it the Backend's service token is rejected and the model is unreachable."
  [[ -n "${OIDC_CLIENT_ID:-}" ]] || die "OIDC_CLIENT_ID is required."
else
  [[ -n "$COGNITO_USER_POOL_ID" ]] || die "COGNITO_USER_POOL_ID is required (the JWKS issuer)."
  [[ -n "$COGNITO_CLIENT_ID" ]]    || die "COGNITO_CLIENT_ID is required."
  [[ -n "$COGNITO_M2M_CLIENT_ID" ]] \
    || die "COGNITO_M2M_CLIENT_ID is required: without it the Backend's service token is rejected and the model is unreachable."
  [[ -n "$COGNITO_DOMAIN" ]]       || die "COGNITO_DOMAIN is required (for the login redirect)."
fi
[[ -f "$MIDDLEWARE_SRC" ]]       || die "middleware source not found: $MIDDLEWARE_SRC"
[[ -f "$LOG_SAFETY_SRC" ]]       || die "log_safety.py not found: $LOG_SAFETY_SRC"
# Paths and loopback URLs only; the middleware validates them again at start.
[[ "$UPSTREAM_ROUTES" =~ ^[A-Za-z0-9/._:=,~-]*$ ]] || die "UPSTREAM_ROUTES has an unexpected value"
[[ "$M2M_ONLY_PATHS" =~ ^[A-Za-z0-9/._,~-]*$ ]]   || die "M2M_ONLY_PATHS has an unexpected value"

# --- 1. install the middleware source ---------------------------------------
log "installing middleware -> $APP_DIR/auth_middleware.py"
install -d -m 0755 "$APP_DIR"
install -m 0644 "$MIDDLEWARE_SRC" "$APP_DIR/auth_middleware.py"
install -m 0644 "$LOG_SAFETY_SRC" "$APP_DIR/log_safety.py"

# --- 2. venv with pinned deps ------------------------------------------------
PY="$(command -v python3.12 || command -v python3 || true)"
[[ -n "$PY" ]] || die "python3 not found."
if [[ ! -x "$APP_DIR/venv/bin/python3" ]]; then
  log "creating venv with $PY"
  "$PY" -m venv "$APP_DIR/venv"
fi
log "installing pyjwt==$PYJWT_VERSION cryptography==$CRYPTOGRAPHY_VERSION"
"$APP_DIR/venv/bin/pip" install -q --upgrade pip
"$APP_DIR/venv/bin/pip" install -q "pyjwt==$PYJWT_VERSION" "cryptography==$CRYPTOGRAPHY_VERSION" "requests>=2.28"

# --- 3. env file (secret-bearing, 0600) --------------------------------------
log "writing $ENV_FILE (0600)"
umask 077
cat > "$ENV_FILE" <<ENV
LISTEN_HOST=$LISTEN_HOST
LISTEN_PORT=$LISTEN_PORT
BACKEND_URL=$BACKEND_URL
COGNITO_REGION=$COGNITO_REGION
COGNITO_USER_POOL_ID=$COGNITO_USER_POOL_ID
COGNITO_CLIENT_ID=$COGNITO_CLIENT_ID
COGNITO_DOMAIN=$COGNITO_DOMAIN
COGNITO_REDIRECT_URI=$COGNITO_REDIRECT_URI
COGNITO_M2M_CLIENT_ID=$COGNITO_M2M_CLIENT_ID
COGNITO_M2M_SCOPE=$COGNITO_M2M_SCOPE
PROXY_TIMEOUT=$PROXY_TIMEOUT
JWKS_TTL=$JWKS_TTL
PUBLIC_PATHS=$PUBLIC_PATHS
UPSTREAM_ROUTES=$UPSTREAM_ROUTES
M2M_ONLY_PATHS=$M2M_ONLY_PATHS
LOG_LEVEL=$LOG_LEVEL
ENV
append_oidc_env
chmod 600 "$ENV_FILE"
umask 022

# --- 4. systemd unit for the middleware --------------------------------------
log "writing $UNIT_FILE"
cat > "$UNIT_FILE" <<UNIT
[Unit]
Description=PII Firewall inference auth middleware (IdP token only)
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=300
StartLimitBurst=5

[Service]
Type=simple
EnvironmentFile=$ENV_FILE
ExecStart=$APP_DIR/venv/bin/python3 $APP_DIR/auth_middleware.py
Restart=on-failure
RestartSec=5
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=full
ProtectHome=yes
# No FailureAction=poweroff by design: the model binds to 127.0.0.1:$BACKEND_PORT,
# so a stopped middleware means port $LISTEN_PORT refuses connections (fail-closed)
# without taking the whole inference host down.

[Install]
WantedBy=multi-user.target
UNIT

# --- 5. flip the existing model server to 127.0.0.1:$BACKEND_PORT ------------
flip_inference_unit() {
  local unit="$1"
  local path="/etc/systemd/system/${unit}"
  [[ -f "$path" ]] || path="/usr/lib/systemd/system/${unit}"
  [[ -f "$path" ]] || { log "WARN: unit '$unit' not found; skipping model flip."; return 1; }

  # If we run as a systemd drop-in target instead, editing in place is simplest
  # and reversible via the .bak we keep.
  if [[ ! -f "${path}.pii-firewall.bak" ]]; then
    cp -a "$path" "${path}.pii-firewall.bak"
    log "backed up $path -> ${path}.pii-firewall.bak"
  fi

  # Rewrite the common uvicorn/gunicorn bind forms:
  #   --host 0.0.0.0        -> --host 127.0.0.1
  #   --port <LISTEN_PORT>  -> --port <BACKEND_PORT>
  #   0.0.0.0:<LISTEN_PORT> -> 127.0.0.1:<BACKEND_PORT>
  sed -E -i \
    -e "s/(--host[= ])0\.0\.0\.0/\1127.0.0.1/g" \
    -e "s/(--port[= ])${LISTEN_PORT}\b/\1${BACKEND_PORT}/g" \
    -e "s/0\.0\.0\.0:${LISTEN_PORT}\b/127.0.0.1:${BACKEND_PORT}/g" \
    "$path"

  log "rewrote $path to bind 127.0.0.1:${BACKEND_PORT}; diff:"
  diff -u "${path}.pii-firewall.bak" "$path" || true

  if ! grep -Eq "127\.0\.0\.1(:| .*)?${BACKEND_PORT}\b|--host[= ]127\.0\.0\.1" "$path"; then
    log "WARN: could not confirm the model unit now binds 127.0.0.1:${BACKEND_PORT}."
    log "WARN: edit '$path' by hand so the model listens on 127.0.0.1:${BACKEND_PORT}, then:"
    log "WARN:   systemctl daemon-reload && systemctl restart $unit"
  fi
  systemctl daemon-reload
  systemctl restart "$unit"
}

if [[ -n "$INFERENCE_UNIT" ]]; then
  log "flipping model service '$INFERENCE_UNIT' to 127.0.0.1:${BACKEND_PORT}"
  flip_inference_unit "$INFERENCE_UNIT" || true
else
  log "INFERENCE_UNIT not set: NOT touching the model server."
  log "  -> Ensure the real GLiNER/Gemma server listens on 127.0.0.1:${BACKEND_PORT}"
  log "     (localhost only) before relying on the middleware for isolation."
fi

# --- 6. start the middleware + verify ----------------------------------------
log "enabling + starting pii-firewall-auth.service"
systemctl daemon-reload
systemctl enable pii-firewall-auth.service >/dev/null 2>&1 || true
systemctl restart pii-firewall-auth.service
sleep 3

systemctl is-active --quiet pii-firewall-auth.service \
  || die "pii-firewall-auth.service failed to start. Check: journalctl -u pii-firewall-auth -n 50"
log "pii-firewall-auth.service is active on :${LISTEN_PORT}"

# Verification probes (best-effort; require curl).
if command -v curl >/dev/null 2>&1; then
  log "verify 1/2: unauthenticated request should be rejected (302 or 401)"
  code_noauth="$(curl -s -o /dev/null -w '%{http_code}' --max-time 8 "http://127.0.0.1:${LISTEN_PORT}/health" || echo 000)"
  log "  unauthenticated -> HTTP $code_noauth  (expected 302 or 401)"
  [[ "$code_noauth" == "302" || "$code_noauth" == "401" ]] \
    || log "  WARN: expected 302/401 for an unauthenticated request, got $code_noauth"

  log "verify 2/2: a bogus Bearer token must also be rejected (no shared-key bypass)"
  code_bogus="$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 \
      -H "Authorization: Bearer not-a-real-token" \
      "http://127.0.0.1:${LISTEN_PORT}/health" || echo 000)"
  log "  bogus Bearer -> HTTP $code_bogus  (expected 302 or 401)"
  [[ "$code_bogus" == "302" || "$code_bogus" == "401" ]] \
    || log "  WARN: expected 302/401 for an unverifiable token, got $code_bogus"
  log "  NOTE: the authorized path cannot be checked from here - it needs a real"
  log "        Cognito token minted with the M2M client secret, which lives only on"
  log "        the Backend. scripts/deploy.py does that check (step 11/12)."
else
  log "curl not found; skipping verification probes."
fi

cat <<DONE

[install] DONE on $(hostname).
  middleware : http://${LISTEN_HOST}:${LISTEN_PORT}   (Cognito token required, SG-exposed)
  model      : ${BACKEND_URL}                          (localhost-only)
  routes     : ${UPSTREAM_ROUTES:-none}   (M2M token only on: ${M2M_ONLY_PATHS:-none})
  accepts    : a user token for ${COGNITO_CLIENT_ID}, or an access token from
               ${COGNITO_M2M_CLIENT_ID} carrying the ${COGNITO_M2M_SCOPE} scope
  env        : ${ENV_FILE}
  unit       : ${UNIT_FILE}

  Logs:      journalctl -u pii-firewall-auth -f
  Rollback:  systemctl stop pii-firewall-auth && systemctl disable pii-firewall-auth
             # restore the model unit if it was flipped:
             #   mv <unit>.pii-firewall.bak <unit> && systemctl daemon-reload && systemctl restart <unit>
DONE
