#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# =============================================================================
# ocr-setup.sh - converge the OCR service on the PII-Detection host.
#
# Run ON the PII-Detection instance as root (scripts/deploy.py step 11, via SSM).
# Works on a blank host and is a no-op on a configured one: files are replaced only
# when their content differs, pip runs only when the pinned requirements changed or
# the installed paddlepaddle differs from its pin (a venv with another paddlepaddle
# version is brought to the pin), and the service restarts only when something it
# reads changed or it is not running.
#
# What it converges
#   /opt/pii-detect/ocr/              ocr_service.py + log_safety.py + the redactor modules it imports
#   /opt/pii-detect/ocr-venv/         python3.12 venv with ocr-requirements.txt
#   /opt/pii-detect/ocr-cache/        PaddleX model weights (downloaded once, kept)
#   /etc/pii-detect-ocr.env           service settings (no secrets)
#   pii-detect-ocr.service            binds 127.0.0.1:$OCR_PORT (default 8002) only
#
# The service is reachable only through the auth middleware on :8000, which routes
# /ocr here and accepts only the Backend's M2M token there (scripts/inference-auth/
# install.sh, UPSTREAM_ROUTES + M2M_ONLY_PATHS).
#
# Required env
#   STAGE       directory holding ocr_service.py, log_safety.py, redactor/{__init__,redact,ocr_wire}.py
#               and ocr-requirements.txt (staged by deploy.py)
# Optional env (defaults shown)
#   APP_DIR=/opt/pii-detect  OCR_PORT=8002  OCR_LANG=tr  HEALTH_TIMEOUT=900
#   OCR_CPU_THREADS=4        paddle CPU threads per page (0 = paddle's default). GLiNER
#                            shares the host's 8 vCPUs; with 4 threads a page is about
#                            7% slower than with 8 and half the host stays free.
#   OCR_ENABLE_MKLDNN=1      oneDNN on (supported with the pinned paddlepaddle 3.2.2)
#
# Last line on success:
#   OCR_SETUP=PASS changed=<0|1> port=<port> cache=<size> paddle=<version>
# =============================================================================
set -euo pipefail

STAGE="${STAGE:?STAGE (the staged OCR files) is required}"
APP_DIR="${APP_DIR:-/opt/pii-detect}"
OCR_PORT="${OCR_PORT:-8002}"
OCR_LANG="${OCR_LANG:-tr}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-900}"
OCR_CPU_THREADS="${OCR_CPU_THREADS:-4}"
OCR_ENABLE_MKLDNN="${OCR_ENABLE_MKLDNN:-1}"

OCR_DIR="$APP_DIR/ocr"
VENV="$APP_DIR/ocr-venv"
CACHE_DIR="$APP_DIR/ocr-cache"
UNIT=pii-detect-ocr.service
UNIT_FILE="/etc/systemd/system/$UNIT"
ENV_FILE=/etc/pii-detect-ocr.env
# Working directory of the OCR benchmark (paddlepaddle versions, oneDNN, thread counts):
# a venv and a results file. The service does not use it.
BENCH_DIR=/var/lib/pii-detect-bench

log() { printf '[ocr-setup] %s\n' "$*"; }
die() { printf '[ocr-setup][ERROR] %s\n' "$*" >&2; printf 'OCR_SETUP=FAIL reason=%s\n' "$*"; exit 1; }

[[ "${EUID:-$(id -u)}" -eq 0 ]] || die "must run as root"
[[ "$OCR_PORT" =~ ^[0-9]{2,5}$ ]] || die "OCR_PORT is not a port number"
[[ "$OCR_LANG" =~ ^[a-z_]{2,16}$ ]] || die "OCR_LANG is not a language code"
[[ "$HEALTH_TIMEOUT" =~ ^[0-9]+$ ]] || die "HEALTH_TIMEOUT is not a number"
[[ "$OCR_CPU_THREADS" =~ ^[0-9]{1,3}$ ]] || die "OCR_CPU_THREADS is not a number"
[[ "$OCR_ENABLE_MKLDNN" =~ ^[01]$ ]] || die "OCR_ENABLE_MKLDNN is not 0 or 1"
[[ "$APP_DIR" =~ ^/[A-Za-z0-9/._-]+$ ]] || die "APP_DIR is not a plain absolute path"
for f in ocr_service.py log_safety.py ocr-requirements.txt redactor/__init__.py redactor/redact.py redactor/ocr_wire.py; do
  [[ -f "$STAGE/$f" ]] || die "missing staged file $f"
done

changed=0

# put SRC DST MODE - install DST from SRC only when the content differs.
put() {
  local src="$1" dst="$2" mode="$3"
  if [[ -f "$dst" ]] && cmp -s "$src" "$dst"; then
    return 0
  fi
  install -D -m "$mode" "$src" "$dst"
  changed=1
  log "updated $dst"
}

# --- 1. OS packages -------------------------------------------------------------
# paddlex depends on the non-headless OpenCV build, which needs libGL.so.1. Without it
# the paddleocr import fails and the service cannot start.
rpm -q mesa-libGL >/dev/null 2>&1 || dnf install -y -q mesa-libGL
command -v python3.12 >/dev/null 2>&1 || dnf install -y -q python3.12 python3.12-pip
command -v curl >/dev/null 2>&1 || dnf install -y -q curl

# --- 2. code ----------------------------------------------------------------------
put "$STAGE/ocr_service.py" "$OCR_DIR/ocr_service.py" 0644
put "$STAGE/log_safety.py" "$OCR_DIR/log_safety.py" 0644
for f in __init__.py redact.py ocr_wire.py; do
  put "$STAGE/redactor/$f" "$OCR_DIR/redactor/$f" 0644
done
put "$STAGE/ocr-requirements.txt" "$OCR_DIR/requirements.txt" 0644

# --- 3. venv with the pinned requirements -----------------------------------------
if [[ ! -x "$VENV/bin/python3" ]]; then
  log "creating $VENV"
  python3.12 -m venv "$VENV"
  changed=1
fi
req_stamp="$VENV/.requirements.sha256"
want="$(sha256sum "$OCR_DIR/requirements.txt" | cut -d' ' -f1)"
have="$(cat "$req_stamp" 2>/dev/null || true)"
# installed_paddle - the paddlepaddle version in the venv, from package metadata.
installed_paddle() {
  "$VENV/bin/python3" -c 'from importlib.metadata import version; print(version("paddlepaddle"))' \
    2>/dev/null || true
}
pinned_paddle="$(awk -F'==' '$1 == "paddlepaddle" { print $2 }' "$OCR_DIR/requirements.txt")"
[[ "$pinned_paddle" =~ ^[0-9][0-9A-Za-z.]*$ ]] || die "requirements.txt does not pin paddlepaddle"
have_paddle="$(installed_paddle)"
if [[ "$want" != "$have" || "$have_paddle" != "$pinned_paddle" ]]; then
  log "installing $OCR_DIR/requirements.txt (paddleocr, paddlepaddle $pinned_paddle CPU, pillow; installed: ${have_paddle:-none})"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q -r "$OCR_DIR/requirements.txt"
  have_paddle="$(installed_paddle)"
  [[ "$have_paddle" == "$pinned_paddle" ]] \
    || die "paddlepaddle in $VENV is ${have_paddle:-none}, the pin is $pinned_paddle"
  printf '%s\n' "$want" > "$req_stamp"
  changed=1
fi
"$VENV/bin/python3" -c 'import paddleocr, PIL' \
  || die "paddleocr does not import in $VENV"

if [[ -d "$BENCH_DIR" ]]; then
  rm -rf -- "$BENCH_DIR"
  log "removed $BENCH_DIR (benchmark files, not used by the service)"
fi

# --- 4. settings and unit ---------------------------------------------------------
install -d -m 0755 "$CACHE_DIR"
work="$(mktemp -d "$APP_DIR/.ocr-setup.XXXXXX")"
trap 'rm -rf "$work"' EXIT

cat > "$work/env" <<ENV
OCR_LISTEN_HOST=127.0.0.1
OCR_LISTEN_PORT=$OCR_PORT
OCR_LANG=$OCR_LANG
OCR_MAX_EDGE_PX=1600
OCR_MIN_CONFIDENCE=0
OCR_CPU_THREADS=$OCR_CPU_THREADS
OCR_ENABLE_MKLDNN=$OCR_ENABLE_MKLDNN
OCR_MAX_IMAGE_BYTES=16777216
OCR_MAX_PIXELS=40000000
OCR_PRELOAD=1
PADDLE_PDX_CACHE_HOME=$CACHE_DIR
PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
HOME=$CACHE_DIR
LOG_LEVEL=INFO
ENV
put "$work/env" "$ENV_FILE" 0644

cat > "$work/unit" <<UNITFILE
[Unit]
Description=PII Firewall OCR service (PaddleOCR, 127.0.0.1:$OCR_PORT)
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=300
StartLimitBurst=5

[Service]
Type=simple
EnvironmentFile=$ENV_FILE
WorkingDirectory=$OCR_DIR
ExecStart=$VENV/bin/python3 $OCR_DIR/ocr_service.py
Restart=on-failure
RestartSec=10
# The first start on a blank host downloads the weights.
TimeoutStartSec=0
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=full
# Per-unit accounting: the deploy check reports this service's memory and CPU.
CPUAccounting=yes
MemoryAccounting=yes

[Install]
WantedBy=multi-user.target
UNITFILE
put "$work/unit" "$UNIT_FILE" 0644

# --- 5. start or restart ----------------------------------------------------------
systemctl daemon-reload
systemctl enable "$UNIT" >/dev/null 2>&1
if [[ "$changed" -eq 1 ]] || ! systemctl is-active --quiet "$UNIT"; then
  log "restarting $UNIT"
  systemctl restart "$UNIT"
else
  log "$UNIT unchanged and active; not restarted"
fi

# --- 6. wait until the pipeline is loaded (weights cached) ------------------------
deadline=$(( $(date +%s) + HEALTH_TIMEOUT ))
health=""
while (( $(date +%s) < deadline )); do
  health="$(curl -s --max-time 5 "http://127.0.0.1:$OCR_PORT/health" || true)"
  [[ "$health" == *'"loaded": true'* ]] && break
  if systemctl is-failed --quiet "$UNIT"; then
    die "$UNIT failed; see journalctl -u $UNIT -n 80"
  fi
  sleep 5
done
[[ "$health" == *'"loaded": true'* ]] \
  || die "$UNIT did not report a loaded pipeline within ${HEALTH_TIMEOUT}s"

# The service must not be reachable on any non-loopback address.
if ss -ltnH "( sport = :$OCR_PORT )" 2>/dev/null | awk '{print $4}' | grep -vqE '^(127\.0\.0\.1|\[::1\]):'; then
  die "something listens on :$OCR_PORT on a non-loopback address"
fi

cache_size="$(du -sh "$CACHE_DIR" 2>/dev/null | cut -f1)"
log "pipeline loaded; weights cached in $CACHE_DIR ($cache_size)"
printf 'OCR_SETUP=PASS changed=%s port=%s cache=%s paddle=%s\n' "$changed" "$OCR_PORT" \
  "$cache_size" "$have_paddle"
