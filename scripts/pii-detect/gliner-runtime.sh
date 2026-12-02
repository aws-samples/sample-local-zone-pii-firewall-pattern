#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# =============================================================================
# gliner-runtime.sh - choose GLiNER's serving runtime on this host and converge
# pii-detect.service to it.
#
# Run ON the PII-Detection instance as root (scripts/deploy.py step 11, via SSM),
# after the GLiNER venv, server.py and unit are in place.
#
#   1. RUNTIME_MODE=auto (default): run gliner_runtime_check.py in the GLiNER venv.
#      It compares PyTorch and ONNX on the fixed sample set and writes
#      $APP_DIR/runtime/decision.json; a cached decision with the same inputs is
#      reused without loading a model. RUNTIME_MODE=torch skips the comparison.
#   2. Compose $ENV_FILE = the staged base env + GLINER_SERVING_RUNTIME (and the ONNX
#      path when ONNX serves). Replaced only when its content differs.
#   3. Restart pii-detect.service only when the env, server.py, log_safety.py, the
#      unit or the venv's packages changed since the last converged run, or it is not active.
#
# Required env
#   BASE_ENV      staged model env written by deploy.py (no runtime lines)
#   CHECK_PY      staged gliner_runtime_check.py
#   SAMPLES       staged gliner_samples.json
# Optional env (defaults shown)
#   APP_DIR=/opt/pii-detect  RUNTIME_MODE=auto  ENV_FILE=/etc/pii-detect-model.env
#   SERVICE=pii-detect.service
#
# Prints the check's GLINER_* lines (and its WARN line, if any), then
#   GLINER_SERVING_RUNTIME=<torch|onnx-fp32|onnx-fp16> restarted=<0|1>
# =============================================================================
set -euo pipefail

BASE_ENV="${BASE_ENV:?BASE_ENV is required}"
CHECK_PY="${CHECK_PY:?CHECK_PY is required}"
SAMPLES="${SAMPLES:?SAMPLES is required}"
APP_DIR="${APP_DIR:-/opt/pii-detect}"
RUNTIME_MODE="${RUNTIME_MODE:-auto}"
ENV_FILE="${ENV_FILE:-/etc/pii-detect-model.env}"
SERVICE="${SERVICE:-pii-detect.service}"

VENV="$APP_DIR/model-venv"
RUNTIME_DIR="$APP_DIR/runtime"
CHECK_DIR="$APP_DIR/runtime-check"
STAMP="$RUNTIME_DIR/serving.sha256"

log() { printf '[gliner-runtime] %s\n' "$*"; }
die() { printf '[gliner-runtime][ERROR] %s\n' "$*" >&2; printf 'GLINER_SERVING_RUNTIME=FAIL reason=%s\n' "$*"; exit 1; }

[[ "${EUID:-$(id -u)}" -eq 0 ]] || die "must run as root"
[[ "$APP_DIR" =~ ^/[A-Za-z0-9/._-]+$ ]] || die "APP_DIR is not a plain absolute path"
[[ "$RUNTIME_MODE" == auto || "$RUNTIME_MODE" == torch ]] || die "RUNTIME_MODE must be auto or torch"
for f in "$BASE_ENV" "$CHECK_PY" "$SAMPLES"; do [[ -f "$f" ]] || die "missing $f"; done
[[ -x "$VENV/bin/python3" ]] || die "GLiNER venv $VENV is missing"

install -d -m 0755 "$RUNTIME_DIR" "$CHECK_DIR"
install -m 0644 "$CHECK_PY" "$CHECK_DIR/gliner_runtime_check.py"
install -m 0644 "$SAMPLES" "$CHECK_DIR/gliner_samples.json"

# --- 1. decide --------------------------------------------------------------------
runtime=torch
onnx_file=""
if [[ "$RUNTIME_MODE" == auto ]]; then
  log "comparing PyTorch and ONNX on the fixed sample set (cached when unchanged) ..."
  set +e
  out="$("$VENV/bin/python3" "$CHECK_DIR/gliner_runtime_check.py" \
      --env-file "$BASE_ENV" --runtime-dir "$RUNTIME_DIR" \
      --samples "$CHECK_DIR/gliner_samples.json" 2>&1)"
  rc=$?
  set -e
  # Only the check's own summary lines: they hold counts, types and timings, never
  # sample text.
  printf '%s\n' "$out" | grep -E '^(GLINER_|WARN GLINER_)' || true
  [[ "$rc" -eq 0 ]] || die "the runtime check failed (exit $rc); see the GLINER_ line above"
  runtime="$(printf '%s\n' "$out" | sed -n 's/^GLINER_RUNTIME_DECISION=\([a-z0-9-]*\) .*/\1/p' | tail -n 1)"
else
  log "RUNTIME_MODE=torch: comparison skipped, PyTorch serves"
  printf 'GLINER_RUNTIME_DECISION=torch forced=1\n'
fi
case "$runtime" in
  torch) ;;
  onnx-fp32) onnx_file=model.onnx ;;
  onnx-fp16) onnx_file=model_fp16.onnx ;;
  *) die "unexpected runtime '$runtime'" ;;
esac
if [[ -n "$onnx_file" && ! -f "$RUNTIME_DIR/onnx/$onnx_file" ]]; then
  die "decision is $runtime but $RUNTIME_DIR/onnx/$onnx_file is missing"
fi

# --- 2. env file ------------------------------------------------------------------
work="$(mktemp -d "$APP_DIR/.gliner-runtime.XXXXXX")"
trap 'rm -rf "$work"' EXIT
{
  grep -vE '^(GLINER_SERVING_RUNTIME|GLINER_ONNX_DIR|GLINER_ONNX_FILE|GLINER_ONNX)=' "$BASE_ENV" || true
  printf 'GLINER_SERVING_RUNTIME=%s\n' "$runtime"
  if [[ -n "$onnx_file" ]]; then
    printf 'GLINER_ONNX_DIR=%s\n' "$RUNTIME_DIR/onnx"
    printf 'GLINER_ONNX_FILE=%s\n' "$onnx_file"
  fi
} > "$work/env"
if ! cmp -s "$work/env" "$ENV_FILE"; then
  install -m 0644 "$work/env" "$ENV_FILE"
  log "updated $ENV_FILE (GLINER_SERVING_RUNTIME=$runtime)"
fi

# --- 3. restart only on change ----------------------------------------------------
unit_file="/etc/systemd/system/$SERVICE"
server_py="$APP_DIR/server.py"
log_safety_py="$APP_DIR/log_safety.py"
want="$( { sha256sum "$ENV_FILE" "$server_py" "$log_safety_py" "$unit_file" 2>/dev/null; \
           "$VENV/bin/pip" freeze 2>/dev/null; } | sha256sum | cut -d' ' -f1)"
have="$(cat "$STAMP" 2>/dev/null || true)"
restarted=0
if [[ "$want" != "$have" ]] || ! systemctl is-active --quiet "$SERVICE"; then
  systemctl daemon-reload
  systemctl enable "$SERVICE" >/dev/null 2>&1
  systemctl restart "$SERVICE"
  restarted=1
  for _ in $(seq 1 60); do
    systemctl is-active --quiet "$SERVICE" && break
    sleep 2
  done
  systemctl is-active --quiet "$SERVICE" || die "$SERVICE is not active after restart"
  printf '%s\n' "$want" > "$STAMP"
fi
printf 'GLINER_SERVING_RUNTIME=%s restarted=%s\n' "$runtime" "$restarted"
