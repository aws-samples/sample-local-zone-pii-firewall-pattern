#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# =============================================================================
# e2e-restore-test.sh - the E2E run restores the Backend's vision setting.
#
#   bash tests/shell/e2e-restore-test.sh
#
# Runs scripts/e2e-lib.sh with a fake `aws` on PATH (it records every call and
# answers send-command with canned host output; no AWS call is made) and checks:
#   1. after the vision fail-closed switch, a failing pytest still leads to the
#      restore command at exit;
#   2. an interrupt (INT) after the switch leads to the restore command;
#   3. a run that never switched vision off sends no restore at exit;
#   4. the dry-run restore records the command lines, and they put the saved env
#      file back before restarting the Backend.
# Prints one line per case and exits non-zero if any case fails.
# =============================================================================
set -uo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRATCH="$(mktemp -d "${TMPDIR:-$HOME}/piifw-e2e-restore.XXXXXX")"
trap 'rm -rf "$SCRATCH"' EXIT
FAILED=0

mkdir -p "$SCRATCH/bin"
cat >"$SCRATCH/bin/aws" <<'FAKE_AWS'
#!/usr/bin/env bash
# Fake AWS CLI: records the call; answers SSM like a host that passes every check.
calls="$FAKE_DIR/calls.log"
args="$*"
printf '%s\n' "$args" >>"$calls"
case "$args" in
  *"ssm send-command"*)
    params="${args##*file://}"; params="${params%% *}"
    id="$(printf '%08d-0000-0000-0000-000000000000' "$(wc -l <"$calls" | tr -d ' ')")"
    cp "$params" "$FAKE_DIR/cmd-$id.json"
    echo "$id" ;;
  *"get-command-invocation"*"--query Status"*) echo Success ;;
  *"get-command-invocation"*"StandardOutputContent"*)
    id="${args##*--command-id }"; id="${id%% *}"
    body="$(cat "$FAKE_DIR/cmd-$id.json")"
    case "$body" in
      *E2E_STAGE_DONE*) echo "E2E_STAGE_DONE stale=0 deploy_only_stale=0" ;;
      *"e2e-check.sh vision_restore"*) echo "E2E_CHECK name=vision_restore status=PASS restored=1 healthy=1" ;;
      *"e2e-check.sh vision_off"*) echo "E2E_CHECK name=vision_off status=PASS earlier_backup_restored=0 healthy=1" ;;
      *) echo "E2E_CHECK name=other status=PASS" ;;
    esac ;;
  *) : ;;
esac
FAKE_AWS
chmod 0700 "$SCRATCH/bin/aws"

# driver <case>: one isolated run of the library with the fake aws.
cat >"$SCRATCH/driver.sh" <<'DRIVER'
#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$1"; CASE="$2"
WORK="$FAKE_DIR/work"; mkdir -p "$WORK"
RESULTS_DIR="$WORK/results"; REQUESTS_DIR="$WORK/requests"
mkdir -p "$RESULTS_DIR" "$REQUESTS_DIR"
AWS_ARGS=(--region eu-central-1)
DEADLINE_MIN=5; DEADLINE_EPOCH=$(( $(date +%s) + 300 ))
ARTIFACTS_BUCKET=b--x-s3; RUN_PREFIX="s/20260101T000000Z-abcdef/"; REGION=eu-central-1
IDP=cognito; STACK=s; BACKEND_ID=i-0123456789abcdef0; PII_DETECT_ID=""; VAULT_ID=""
KEYCLOAK_ID=""; COGNITO_POOL_ID=""
SSM_POLL_INTERVAL_S=0
export E2E_KEEP_WORK=1
. "$REPO_ROOT/scripts/e2e-lib.sh"
install_traps
switch_off() {
  printf 'check=vision_off\n' >"$REQUESTS_DIR/1-vision_off.req"
  serve_host_requests
}
case "$CASE" in
  test-failure)
    switch_off
    status=0
    run_until_deadline "pytest" false || status=$?
    exit "$status" ;;
  interrupt)
    switch_off
    kill -INT $$
    sleep 5 ;;
  never-switched)
    run_until_deadline "pytest" false || true
    exit 1 ;;
  dry-run)
    export E2E_DRY_RUN=1
    restore_vision "$WORK/dry.result" ;;
esac
DRIVER

# run_case <case>: a fresh fake-AWS directory per case; prints its call log path.
run_case() {
  export FAKE_DIR="$SCRATCH/$1"
  mkdir -p "$FAKE_DIR"
  : >"$FAKE_DIR/calls.log"
  PATH="$SCRATCH/bin:$PATH" bash "$SCRATCH/driver.sh" "$REPO_ROOT" "$1" >/dev/null 2>&1 || true
}

# Index in calls.log of the send-command whose params run <check>, or 0.
sent_at() {
  local f
  for f in "$FAKE_DIR"/cmd-*.json; do
    [[ -f "$f" ]] || continue
    if grep -q "e2e-check.sh $1" "$f"; then
      basename "$f" .json | sed 's/^cmd-0*//; s/-.*$//'
      return
    fi
  done
  echo 0
}

report() {  # report <case> <ok 0|1> <what>
  if [[ "$2" == 1 ]]; then echo "PASS $1: $3"; else echo "FAIL $1: $3"; FAILED=1; fi
}

for case_name in test-failure interrupt; do
  run_case "$case_name"
  off="$(sent_at vision_off)"; restore="$(sent_at vision_restore)"
  ok=0; (( off > 0 && restore > off )) && ok=1
  report "$case_name" "$ok" "vision_off sent (call $off), then vision_restore at exit (call $restore)"
done

run_case never-switched
ok=0; [[ "$(sent_at vision_restore)" == 0 && "$(sent_at vision_off)" == 0 ]] && ok=1
report never-switched "$ok" "no switch, no restore sent at exit"

run_case dry-run
log="$FAKE_DIR/work/dry-run.log"
ok=0
if [[ -f "$log" ]] && ! grep -q 'ssm send-command' "$FAKE_DIR/calls.log" \
    && grep -q 'e2e-check.sh vision_restore' "$log"; then
  ok=1
fi
report dry-run "$ok" "the restore command is recorded, not sent"
restore_body="$(sed -n '/^check_vision_restore()/,/^}/p' "$REPO_ROOT/scripts/host/e2e-check.sh")"
mv_line="$(printf '%s\n' "$restore_body" | grep -n 'mv -f "[$]ENV_BACKUP" "[$]ENV_FILE"' | cut -d: -f1)"
restart_line="$(printf '%s\n' "$restore_body" | grep -n 'systemctl restart' | cut -d: -f1)"
ok=0; [[ -n "$mv_line" && -n "$restart_line" ]] && (( mv_line < restart_line )) && ok=1
report restore-order "$ok" "the host puts the saved env file back before the restart"

exit "$FAILED"
