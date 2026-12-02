#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# =============================================================================
# e2e-check.sh - one host-internal check of the E2E suite, run ON a stack host.
#
#   e2e-check.sh <check> [argument]
#
# scripts/e2e.sh stages this file (artifacts bucket, SHA-256 and size checked on
# the host) under /var/lib/pii-firewall/stage/checks and runs it through SSM Run
# Command after checking its SHA-256 again. It prints exactly one result line:
#
#   E2E_CHECK name=<check> status=PASS|FAIL [key=value ...]
#
# Values are reduced to [A-Za-z0-9._,:/@+-]; no secret value, token or PII is ever
# printed (env-file scans print variable names only). Exit status 0 only on PASS.
#
# Checks (host):
#   listeners (Backend)       the Backend, PII-Detection and VL :8000
#                             listeners refuse a request without a token
#   gliner (Backend)          scripts/backend-checks/gliner_probe_check.py
#   vision (Backend)          the Backend started with vision enabled, then
#                             scripts/backend-checks/vision_probe_check.py
#   vault_roundtrip (Backend) scripts/backend-checks/vault_e2e_check.py
#   db (Backend)              scripts/backend-checks/db_e2e_check.py: a PostgreSQL
#                             credential from Vault, then SELECT 1 over TLS
#   bedrock (Backend)         scripts/backend-checks/bedrock_endpoint_check.py
#   journal_times <since> (Backend)  per-page OCR and vision times since <epoch>
#   vision_off (Backend)      LITELLM_BASE_URL -> a closed port, restart
#   vision_restore (Backend)  put the saved env file back, restart if it changed
#   ocr_runtime (PII-Detection)  paddlepaddle version, oneDNN, threads
#   vault_health (Vault)      Vault initialized and unsealed
#   luks <name> (Backend: data, Vault: pgsql)  the LUKS volume is open and mounted
#   env_secrets (Backend, PII-Detection)  no secret value in the env files
# =============================================================================
set -uo pipefail

STAGE_DIR="${STAGE_DIR:-/var/lib/pii-firewall/stage}"
CHECKS_DIR="$STAGE_DIR/checks"
ENV_FILE="${PII_FW_ENV_FILE:-/etc/pii-firewall.env}"
ENV_BACKUP="${ENV_FILE}.e2e-vision-off"
BACKEND_PY="${BACKEND_PY:-/opt/pii-firewall/venv/bin/python3}"
BACKEND_SERVICE="pii-firewall.service"
LUKS="/usr/local/sbin/pii-firewall-luks"
CLOSED_PORT_URL="http://127.0.0.1:9/v1"
CURL=(curl -sS -o /dev/null --connect-timeout 5 --max-time 20)
export PII_FW_ENV_FILE="$ENV_FILE" BACKEND_APP_DIR="${BACKEND_APP_DIR:-/opt/pii-firewall/backend}"

CHECK="${1:-}"
ARG="${2:-}"

clean() { printf '%s' "${1:-}" | tr -c 'A-Za-z0-9._,:/@+-' '_'; }

# result <PASS|FAIL> [key=value ...]: the one result line, then exit.
result() {
  local status="$1" field out
  shift
  out="E2E_CHECK name=$(clean "$CHECK") status=$status"
  for field in "$@"; do
    out+=" $(clean "${field%%=*}")=$(clean "${field#*=}")"
  done
  printf '%s\n' "$out"
  [[ "$status" == PASS ]] && exit 0
  exit 1
}

# env_get KEY: the last value of KEY in the Backend env file (no shell expansion).
env_get() {
  awk -v k="$1" 'index($0, k "=") == 1 { v = substr($0, length(k) + 2) } END { print v }' \
    "$ENV_FILE" 2>/dev/null | sed -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'$/\1/"
}

# marker_to_result <prefix> <output>: turn a deploy check's "PREFIX=PASS k=v" line
# into the result line.
marker_to_result() {
  local line rest
  line="$(printf '%s\n' "$2" | grep -E "^$1=" | tail -n 1)"
  [[ -n "$line" ]] || result FAIL reason=no-result-line
  rest="${line#"$1"=}"
  if [[ "$rest" == PASS* ]]; then
    local fields=()
    read -r -a fields <<<"${rest#PASS}"
    result PASS ${fields[@]+"${fields[@]}"}
  fi
  result FAIL "reason=$(printf '%s' "${rest#FAIL}" | sed 's/^ *reason=//' | cut -c1-120)"
}

wait_healthy() {
  local _
  for _ in $(seq 1 60); do
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  return 1
}

refused() { [[ "$1" == 302 || "$1" == 401 ]]; }

check_listeners() {
  local detect ocr vl backend login=0 location
  detect="$(env_get PII_DETECT_URL)"; ocr="$(env_get OCR_SERVICE_URL)"; vl="$(env_get LITELLM_BASE_URL)"
  [[ "$detect" =~ ^https?:// && "$ocr" =~ ^https?:// && "$vl" =~ ^https?:// ]] \
    || result FAIL reason=service-urls-not-set
  read -r backend location < <("${CURL[@]}" -w '%{http_code} %{redirect_url}\n' \
    http://127.0.0.1:8000/ 2>/dev/null || echo "000 -")
  [[ "$location" == *amazoncognito.com* || "$location" == */protocol/openid-connect/auth* ]] && login=1
  local d o v
  d="$("${CURL[@]}" -w '%{http_code}' -X POST -H 'Content-Type: application/json' \
    --data '{"text":"hello"}' "${detect%/}/detect" 2>/dev/null || echo 000)"
  o="$("${CURL[@]}" -w '%{http_code}' -X POST -H 'Content-Type: image/png' \
    --data-binary 'PNG' "${ocr%/}/ocr" 2>/dev/null || echo 000)"
  v="$("${CURL[@]}" -w '%{http_code}' "${vl%/}/models" 2>/dev/null || echo 000)"
  local fields=("backend=$backend" "backend_login=$login" "detect=$d" "ocr=$o" "vl=$v")
  if [[ "$backend" == 302 && "$login" == 1 ]] && refused "$d" && refused "$v" && [[ "$o" == 401 ]]; then
    result PASS "${fields[@]}"
  fi
  result FAIL "${fields[@]}"
}

check_vision() {
  local enabled=0
  if journalctl -u "$BACKEND_SERVICE" -o cat --no-pager 2>/dev/null \
      | grep -E 'Image/document PII detection (ENABLED|falls back)|LiteLLM is not configured' \
      | tail -n 1 | grep -q 'detection ENABLED'; then
    enabled=1
  fi
  "$BACKEND_PY" "$CHECKS_DIR/vision_probe_check.py" "$enabled"
  exit $?
}

# db: the Backend reads a PostgreSQL credential from Vault and runs SELECT 1 over TLS
# (sslmode=verify-full). Only the markers are read; no credential is printed.
check_db() {
  local out reason
  out="$("$BACKEND_PY" "$CHECKS_DIR/db_e2e_check.py" 2>/dev/null)"
  if [[ "$out" == *"DB_CREDS=vault"* && "$out" == *"RULESDB_CONN_OK"* ]]; then
    result PASS vault_creds=1 select1=1
  fi
  reason="$(printf '%s\n' "$out" | sed -n 's/^RULESDB_CONN_FAIL reason=//p' | head -n 1)"
  result FAIL "vault_creds=$([[ "$out" == *"DB_CREDS=vault"* ]] && echo 1 || echo 0)" \
    "reason=${reason:-no-marker}"
}

check_journal_times() {
  [[ "$ARG" =~ ^[0-9]{10}$ ]] || result FAIL reason=since-must-be-an-epoch
  local log ocr vision
  if ! log="$(journalctl -u "$BACKEND_SERVICE" --since "@$ARG" -o cat --no-pager 2>/dev/null)"; then
    result FAIL reason=journal-unreadable
  fi
  ocr="$(printf '%s\n' "$log" | sed -n 's/^.*Remote OCR: .* in \([0-9][0-9]*\) ms.*$/\1/p' | paste -sd, -)"
  vision="$(printf '%s\n' "$log" | sed -n 's/^.*Page [0-9][0-9]*: picture classification ran in \([0-9.][0-9.]*\)s .*$/\1/p' | paste -sd, -)"
  result PASS "ocr_ms=${ocr:--}" "vision_s=${vision:--}"
}

check_vision_off() {
  local restored=0
  # A backup left by an interrupted run is the real configuration: put it back first.
  if [[ -f "$ENV_BACKUP" ]]; then
    mv -f "$ENV_BACKUP" "$ENV_FILE" || result FAIL reason=earlier-backup-not-restored
    restored=1
  fi
  grep -q '^LITELLM_BASE_URL=' "$ENV_FILE" || result FAIL reason=vision-not-configured
  cp -p "$ENV_FILE" "$ENV_BACKUP" || result FAIL reason=backup-failed
  sed -i "s|^LITELLM_BASE_URL=.*|LITELLM_BASE_URL=$CLOSED_PORT_URL|" "$ENV_FILE" \
    || result FAIL reason=env-edit-failed
  systemctl restart "$BACKEND_SERVICE" || result FAIL reason=restart-failed "earlier_backup_restored=$restored"
  wait_healthy || result FAIL reason=not-healthy-after-restart "earlier_backup_restored=$restored"
  result PASS "earlier_backup_restored=$restored" healthy=1
}

check_vision_restore() {
  local restored=0
  if [[ -f "$ENV_BACKUP" ]]; then
    mv -f "$ENV_BACKUP" "$ENV_FILE" || result FAIL reason=restore-failed
    restored=1
    systemctl restart "$BACKEND_SERVICE" || result FAIL reason=restart-failed restored=1
  fi
  wait_healthy || result FAIL reason=not-healthy "restored=$restored"
  if grep -q "^LITELLM_BASE_URL=$CLOSED_PORT_URL" "$ENV_FILE"; then
    result FAIL reason=closed-port-still-configured "restored=$restored"
  fi
  result PASS "restored=$restored" healthy=1
}

check_ocr_runtime() {
  local line
  line="$(bash "$STAGE_DIR/pii-detect/host-usage.sh" 2>/dev/null | grep '^OCR_RUNTIME ' | tail -n 1)"
  [[ -n "$line" ]] || result FAIL reason=no-OCR_RUNTIME-line
  local fields=()
  read -r -a fields <<<"${line#OCR_RUNTIME }"
  [[ "$line" == *"paddle=n/a"* ]] && result FAIL "${fields[@]}"
  result PASS "${fields[@]}"
}

check_vault_health() {
  local body sealed initialized
  body="$(curl -sS --connect-timeout 5 --max-time 15 --cacert /etc/pii-firewall/tls/ca.crt \
    https://127.0.0.1:8200/v1/sys/health 2>/dev/null)" || result FAIL reason=vault-unreachable
  sealed="$(printf '%s' "$body" | jq -r '.sealed | tostring' 2>/dev/null)"
  initialized="$(printf '%s' "$body" | jq -r '.initialized | tostring' 2>/dev/null)"
  if [[ "$sealed" == false && "$initialized" == true ]]; then
    result PASS sealed=false initialized=true
  fi
  result FAIL "sealed=${sealed:-unknown}" "initialized=${initialized:-unknown}"
}

check_luks() {
  [[ "$ARG" =~ ^[a-z][a-z0-9-]{0,30}$ ]] || result FAIL reason=bad-volume-name
  local line
  line="$("$LUKS" status "$ARG" 2>/dev/null | grep '^LUKS_STATUS=' | tail -n 1)"
  [[ -n "$line" ]] || result FAIL "volume=$ARG" reason=no-status-line
  local state="${line#LUKS_STATUS=}"; state="${state%% *}"
  local type mounted
  type="$(printf '%s\n' "$line" | sed -n 's/.* type=\([^ ]*\).*/\1/p')"
  mounted="$(printf '%s\n' "$line" | sed -n 's/.* mounted=\([^ ]*\).*/\1/p')"
  local fields=("volume=$ARG" "state=$state" "type=${type:-none}" "mounted=${mounted:-none}")
  [[ "$state" == open ]] && result PASS "${fields[@]}"
  result FAIL "${fields[@]}"
}

check_env_secrets() {
  local files=() f names="" n
  case "$ARG" in
    backend) files=(/etc/pii-firewall.env) ;;
    pii_detect) files=(/etc/pii-firewall-auth.env /etc/pii-detect-model.env /etc/pii-detect-ocr.env) ;;
    *) result FAIL reason=unknown-host-role ;;
  esac
  local scanned=0
  for f in "${files[@]}"; do
    [[ -f "$f" ]] || continue
    scanned=$((scanned + 1))
    # A NAME that looks secret with a value that is not a path, a URL or empty
    # (OIDC_TOKEN_TYPE_CLAIM / _VALUE name a claim, not a token). Names only.
    while IFS= read -r n; do
      names+="${names:+,}$(basename "$f"):$n"
    done < <(grep -E '^[A-Z0-9_]*(SECRET|PASSWORD|PASSWD|TOKEN|PRIVATE|API_KEY)[A-Z0-9_]*=' "$f" \
      | grep -vE '=(/|https?://|$)' | grep -vE '^[A-Z0-9_]*TOKEN_TYPE_[A-Z]+=' | cut -d= -f1)
  done
  (( scanned > 0 )) || result FAIL reason=no-env-file-found
  [[ -z "$names" ]] && result PASS "files=$scanned" secret_names=-
  result FAIL "files=$scanned" "secret_names=$names"
}

case "$CHECK" in
  listeners) check_listeners ;;
  gliner) "$BACKEND_PY" "$CHECKS_DIR/gliner_probe_check.py"; exit $? ;;
  vision) check_vision ;;
  vault_roundtrip) marker_to_result VAULT_E2E "$("$BACKEND_PY" "$CHECKS_DIR/vault_e2e_check.py" 2>/dev/null)" ;;
  db) check_db ;;
  bedrock)
    line="$("$BACKEND_PY" "$CHECKS_DIR/bedrock_endpoint_check.py" 2>/dev/null | grep '^BEDROCK_ENDPOINT ' | tail -n 1)"
    [[ -n "$line" ]] || result FAIL reason=no-BEDROCK_ENDPOINT-line
    read -r -a fields <<<"${line#BEDROCK_ENDPOINT }"
    [[ "$line" == *"through=ok"* && "$line" != *"outside=unknown"* ]] && result PASS "${fields[@]}"
    result FAIL "${fields[@]}"
    ;;
  journal_times) check_journal_times ;;
  vision_off) check_vision_off ;;
  vision_restore) check_vision_restore ;;
  ocr_runtime) check_ocr_runtime ;;
  vault_health) check_vault_health ;;
  luks) check_luks ;;
  env_secrets) check_env_secrets ;;
  *) CHECK="${CHECK:-none}"; result FAIL reason=unknown-check ;;
esac
