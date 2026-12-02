#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# =============================================================================
# host-usage.sh - measured memory and CPU of the PII-Detection host's model services.
#
# Run ON the PII-Detection instance (scripts/deploy.py step 11c, before and after the
# OCR live check). Read-only. For each unit it prints systemd's own accounting:
#
#   HOST_USAGE unit=<unit> active=<state> mem_current_mib=<n> mem_peak_mib=<n|n/a>
#              cpu_seconds=<n.nn>
#   HOST_USAGE host vcpus=<n> mem_total_mib=<n> mem_available_mib=<n> load1=<n>
#   OCR_RUNTIME paddle=<version> mkldnn=<0|1> threads=<n>
#
# OCR_RUNTIME reads the OCR service's env file (/etc/pii-detect-ocr.env) and the
# paddlepaddle version installed in its venv (package metadata, no import).
# mem_peak is the cgroup's memory.peak (highest since the unit started). cpu_seconds
# is the unit's total CPU time; deploy.py subtracts the "before" value from the
# "after" value to get the CPU the check itself used.
# =============================================================================
set -euo pipefail

UNITS="${UNITS:-pii-detect.service pii-detect-ocr.service}"
OCR_ENV_FILE="${OCR_ENV_FILE:-/etc/pii-detect-ocr.env}"
OCR_VENV="${OCR_VENV:-/opt/pii-detect/ocr-venv}"

mib() { awk -v b="$1" 'BEGIN { if (b ~ /^[0-9]+$/) printf "%d", b / 1048576; else print "n/a" }'; }

for unit in $UNITS; do
  [[ "$unit" =~ ^[A-Za-z0-9@._-]+\.service$ ]] || { echo "HOST_USAGE unit=$unit error=bad-name"; continue; }
  state="$(systemctl is-active "$unit" 2>/dev/null || true)"
  mem="$(systemctl show -p MemoryCurrent --value "$unit" 2>/dev/null || echo n/a)"
  cpu_ns="$(systemctl show -p CPUUsageNSec --value "$unit" 2>/dev/null || echo n/a)"
  cg="$(systemctl show -p ControlGroup --value "$unit" 2>/dev/null || true)"
  peak="n/a"
  if [[ -n "$cg" && -r "/sys/fs/cgroup$cg/memory.peak" ]]; then
    peak="$(mib "$(cat "/sys/fs/cgroup$cg/memory.peak")")"
  fi
  cpu="n/a"
  if [[ "$cpu_ns" =~ ^[0-9]+$ ]]; then
    cpu="$(awk -v n="$cpu_ns" 'BEGIN { printf "%.2f", n / 1e9 }')"
  fi
  printf 'HOST_USAGE unit=%s active=%s mem_current_mib=%s mem_peak_mib=%s cpu_seconds=%s\n' \
    "$unit" "${state:-unknown}" "$(mib "$mem")" "$peak" "$cpu"
done

total_kb="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)"
avail_kb="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
printf 'HOST_USAGE host vcpus=%s mem_total_mib=%s mem_available_mib=%s load1=%s\n' \
  "$(nproc)" "$(( total_kb / 1024 ))" "$(( avail_kb / 1024 ))" "$(cut -d' ' -f1 /proc/loadavg)"

# env_value KEY - the value of KEY in the OCR env file if it is a plain token, else n/a.
env_value() {
  local value
  value="$(awk -F= -v k="$1" '$1 == k { sub(/^[^=]*=/, ""); print; exit }' "$OCR_ENV_FILE" 2>/dev/null || true)"
  if [[ "$value" =~ ^[A-Za-z0-9._-]{1,32}$ ]]; then printf '%s' "$value"; else printf 'n/a'; fi
}
paddle="n/a"
if [[ -x "$OCR_VENV/bin/python3" ]]; then
  paddle="$("$OCR_VENV/bin/python3" -c 'from importlib.metadata import version; print(version("paddlepaddle"))' 2>/dev/null || true)"
  [[ "$paddle" =~ ^[0-9][0-9A-Za-z.]*$ ]] || paddle="n/a"
fi
printf 'OCR_RUNTIME paddle=%s mkldnn=%s threads=%s\n' \
  "$paddle" "$(env_value OCR_ENABLE_MKLDNN)" "$(env_value OCR_CPU_THREADS)"
