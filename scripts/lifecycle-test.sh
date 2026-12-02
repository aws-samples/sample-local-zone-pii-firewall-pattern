#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# =============================================================================
# lifecycle-test.sh - prove a stack deploys from scratch, passes E2E, and leaves
# nothing behind when it is removed, twice.
#
#   scripts/lifecycle-test.sh <stack-name> [--profile p] [--refresh-cmd "cmd"] [--region r]
#        [--identity-provider cognito|keycloak] [--deadline-min n] [--log-dir dir]
#
# Steps, in order, stopping at the first failure:
#   1. undeploy (only if the stack or anything of it still exists)
#   2. verify-clean
#   3. deploy from scratch
#   4. e2e
#   5. undeploy
#   6. verify-clean
#   7. deploy from scratch
#   8. e2e
# The stack is left deployed at the end.
#
# Before every step, --refresh-cmd (if given) is run with bash -c, for example a
# command that renews short-lived credentials for the profile (profile default:
# "default").
#
# TEST_USER_PASSWORD: the test user's password for deploy.py and e2e.sh. When it is
# not set, one is generated for this run (never printed).
#
# Output: one log per step and summary.txt with each step's duration, under
# --log-dir (default ~/.pii-firewall/lifecycle/<stack>-<time>), and a macOS
# notification at the end (best effort).
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly SCRIPT_DIR

usage() { sed -n '7,33p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
log() { printf '[lifecycle] %s\n' "$*" >&2; }
die() { printf '[lifecycle] ERROR: %s\n' "$*" >&2; exit 2; }

[[ $# -ge 1 ]] || usage 2
case "$1" in -h|--help) usage 0 ;; esac
STACK="$1"; shift
[[ "$STACK" =~ ^[a-z][a-z0-9-]{0,22}$ ]] || die "invalid stack name: $STACK"
PROFILE="default"
REFRESH_CMD=""
REGION="eu-central-1"
IDP="cognito"
DEADLINE_MIN=90
LOG_DIR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="${2:?--profile needs a value}"; shift 2 ;;
    --refresh-cmd) REFRESH_CMD="${2:?--refresh-cmd needs a value}"; shift 2 ;;
    --region) REGION="${2:?--region needs a value}"; shift 2 ;;
    --identity-provider) IDP="${2:?--identity-provider needs a value}"; shift 2 ;;
    --deadline-min) DEADLINE_MIN="${2:?--deadline-min needs a value}"; shift 2 ;;
    --log-dir) LOG_DIR="${2:?--log-dir needs a value}"; shift 2 ;;
    -h|--help) usage 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done
[[ "$IDP" == cognito || "$IDP" == keycloak ]] || die "--identity-provider: cognito or keycloak"
[[ "$DEADLINE_MIN" =~ ^[0-9]+$ ]] || die "--deadline-min must be a number"

: "${LOG_DIR:=$HOME/.pii-firewall/lifecycle/$STACK-$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$LOG_DIR"
chmod 0700 "$LOG_DIR"
SUMMARY="$LOG_DIR/summary.txt"

if [[ -z "${TEST_USER_PASSWORD:-}" ]]; then
  # Satisfies the Cognito pool policy (upper, lower, digit, symbol, >= 12).
  TEST_USER_PASSWORD="Aa1!$(openssl rand -hex 12)"
  log "TEST_USER_PASSWORD was not set; generated one for this run (not shown)."
fi
export TEST_USER_PASSWORD AWS_PROFILE="$PROFILE"

COMMON=(--stack-name "$STACK" --region "$REGION" --profile "$PROFILE")
STEP_NAMES=()
STEP_SECS=()
STEP_STATUS=()

notify() {
  if command -v osascript >/dev/null 2>&1; then
    osascript -e "display notification \"$1\" with title \"PII Firewall lifecycle ($STACK)\"" \
      >/dev/null 2>&1 || true
  fi
}

write_summary() {
  local i total=0
  {
    printf 'stack=%s region=%s identity_provider=%s\n' "$STACK" "$REGION" "$IDP"
    for i in "${!STEP_NAMES[@]}"; do
      total=$((total + STEP_SECS[i]))
      printf '  %-28s %6ss  %s\n' "${STEP_NAMES[i]}" "${STEP_SECS[i]}" "${STEP_STATUS[i]}"
    done
    printf '  %-28s %6ss\n' "total" "$total"
  } >"$SUMMARY"
  cat "$SUMMARY"
}

refresh_credentials() {
  [[ -n "$REFRESH_CMD" ]] || return 0
  bash -c "$REFRESH_CMD"
}

step() {  # step <number> <name> <command...>
  local number="$1" name="$2" logf start rc
  shift 2
  logf="$LOG_DIR/$number-$name.log"
  log "step $number: $name (log: $logf)"
  start=$SECONDS
  set +e
  { refresh_credentials && "$@"; } 2>&1 | tee "$logf"
  rc=${PIPESTATUS[0]}
  set -e
  STEP_NAMES+=("$number-$name")
  STEP_SECS+=("$((SECONDS - start))")
  if [[ "$rc" -eq 0 ]]; then STEP_STATUS+=("ok"); else STEP_STATUS+=("FAILED (exit $rc)"); fi
  if [[ "$rc" -ne 0 ]]; then
    log "step $number ($name) failed with exit $rc; stopping."
    write_summary
    notify "Failed in step $number ($name)."
    exit "$rc"
  fi
}

stack_present() {
  aws --region "$REGION" --profile "$PROFILE" cloudformation describe-stacks \
    --stack-name "$STACK" >/dev/null 2>&1 && return 0
  ! "$SCRIPT_DIR/verify-clean.sh" "$STACK" --region "$REGION" --profile "$PROFILE" >/dev/null 2>&1
}

undeploy() { python3 "$SCRIPT_DIR/undeploy.py" "${COMMON[@]}" --identity-provider "$IDP" --yes; }
undeploy_if_present() {
  if stack_present; then
    undeploy
  else
    echo "Nothing of stack $STACK exists; no undeploy needed."
  fi
}
verify_clean() { "$SCRIPT_DIR/verify-clean.sh" "$STACK" --region "$REGION" --profile "$PROFILE" \
  --identity-provider "$IDP"; }
deploy() { python3 "$SCRIPT_DIR/deploy.py" "${COMMON[@]}" --identity-provider "$IDP" \
  --deadline-min "$DEADLINE_MIN" --yes; }
e2e() { "$SCRIPT_DIR/e2e.sh" "$STACK" --region "$REGION" --profile "$PROFILE" \
  --identity-provider "$IDP" --out-dir "$LOG_DIR/e2e-$1"; }

step 1 undeploy-if-present undeploy_if_present
step 2 verify-clean verify_clean
step 3 deploy deploy
step 4 e2e e2e first
step 5 undeploy undeploy
step 6 verify-clean verify_clean
step 7 deploy deploy
step 8 e2e e2e second

write_summary
notify "All 8 steps passed; the stack is deployed."
log "done; logs in $LOG_DIR"
