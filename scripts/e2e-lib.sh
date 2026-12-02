#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# =============================================================================
# e2e-lib.sh - functions scripts/e2e.sh uses to run host checks over SSM Run Command.
#
# Sourced, not run. The caller sets:
#   REPO_ROOT WORK AWS_ARGS[] DEADLINE_EPOCH DEADLINE_MIN
#   RESULTS_DIR REQUESTS_DIR ARTIFACTS_BUCKET RUN_PREFIX REGION IDP
#   BACKEND_ID PII_DETECT_ID VAULT_ID KEYCLOAK_ID COGNITO_POOL_ID
#
# Every command a host runs is built by scripts/e2e_host.py (which starts no process
# and makes no AWS call). The files those commands execute travel through the stack's
# artifacts directory bucket and are installed only after their size and SHA-256
# match (scripts/artifacts.py); each check command checks the SHA-256 again before it
# runs anything. Each wait has a timeout: a command gets its own executionTimeout,
# polling stops at that plus SSM_POLL_GRACE_S (and at the run deadline), and a
# command still running then is cancelled.
#
# E2E_DRY_RUN=1 records every send-command (with its command lines) and every
# changing AWS call in $WORK/dry-run.log instead of making it.
# =============================================================================

SSM_POLL_GRACE_S="${SSM_POLL_GRACE_S:-30}"
SSM_POLL_INTERVAL_S="${SSM_POLL_INTERVAL_S:-2}"
RESTORE_TIMEOUT_S=240
HELPER=(python3 "$REPO_ROOT/scripts/e2e_host.py")
CHILD_PID=""
STAGED_OK=""
STAGED_FAILED=""
UPLOADED_KEYS=()
VISION_OFF_PENDING=0
NONADMIN_CREATED=0
NONADMIN_USER=""
SERVE_HOOK=""

log() { printf '[e2e] %s\n' "$*" >&2; }
fail() { printf '[e2e] FAILED: %s\n' "$*" >&2; exit 1; }
dry_run() { [[ "${E2E_DRY_RUN:-0}" == 1 ]]; }

# awsx <aws args...>: an AWS CLI call with the run's profile, region and timeouts
# (recorded instead of made under E2E_DRY_RUN=1).
awsx() {
  if dry_run; then
    printf 'aws %s\n' "$*" >>"$WORK/dry-run.log"
    return 0
  fi
  aws "${AWS_ARGS[@]}" "$@" </dev/null
}

seconds_left() { echo $(( DEADLINE_EPOCH - $(date +%s) )); }
require_time() {  # require_time <step>: fail if the run deadline has passed
  (( $(seconds_left) > 0 )) || fail "the ${DEADLINE_MIN}-minute run deadline passed before: $1"
}

# run_until_deadline <what> <command...>: run the command in the background, call
# $SERVE_HOOK every second while it runs, and stop it at the run deadline (TERM, then
# KILL after 15 s). Returns its status, or 124 when the deadline stopped it.
run_until_deadline() {
  local what="$1" status=0 grace_end
  shift
  require_time "$what"
  "$@" &
  CHILD_PID=$!
  while kill -0 "$CHILD_PID" 2>/dev/null; do
    [[ -n "$SERVE_HOOK" ]] && "$SERVE_HOOK"
    if (( $(seconds_left) <= 0 )); then
      log "the ${DEADLINE_MIN}-minute run deadline was reached while waiting for: $what"
      kill -TERM "$CHILD_PID" 2>/dev/null || true
      grace_end=$(( $(date +%s) + 15 ))
      while kill -0 "$CHILD_PID" 2>/dev/null && (( $(date +%s) < grace_end )); do sleep 1; done
      kill -KILL "$CHILD_PID" 2>/dev/null || true
      wait "$CHILD_PID" 2>/dev/null || true
      CHILD_PID=""
      return 124
    fi
    sleep 1
  done
  wait "$CHILD_PID" || status=$?
  CHILD_PID=""
  return "$status"
}

host_id() {
  case "$1" in
    backend) printf '%s' "${BACKEND_ID:-}" ;;
    pii_detect) printf '%s' "${PII_DETECT_ID:-}" ;;
    vault) printf '%s' "${VAULT_ID:-}" ;;
    keycloak) printf '%s' "${KEYCLOAK_ID:-}" ;;
    *) return 1 ;;
  esac
}

# ssm_run <instance> <params file> <timeout s> <comment> <out prefix>
# Writes <out prefix>.status (Success, Failed, TimedOut, Deadline, SendFailed, ...)
# and <out prefix>.out (the command's standard output). Returns 0 only on Success.
# SSM_IGNORE_DEADLINE=1 (the restore at exit) keeps the command's own timeout only.
ssm_run() {
  local iid="$1" params="$2" timeout="$3" comment="$4" out="$5"
  local cid status=Pending end delivery capped=0
  : >"$out.out"
  if dry_run; then
    { printf 'send-command instance=%s timeout=%s comment=%s\n' "$iid" "$timeout" "$comment"
      "${HELPER[@]}" show-params "$params" | sed 's/^/  | /'; } >>"$WORK/dry-run.log"
    printf '%s\n' "${E2E_DRY_RUN_OUTPUT:-}" >"$out.out"
    echo DryRun >"$out.status"
    return 0
  fi
  end=$(( $(date +%s) + timeout + SSM_POLL_GRACE_S ))
  if [[ "${SSM_IGNORE_DEADLINE:-0}" != 1 ]] && (( end > DEADLINE_EPOCH )); then
    end=$DEADLINE_EPOCH
    capped=1
  fi
  if (( $(date +%s) >= end )); then
    echo Deadline >"$out.status"
    log "$comment: not sent, the run deadline has passed"
    return 1
  fi
  delivery="$timeout"
  (( delivery < 30 )) && delivery=30
  if ! cid="$(aws "${AWS_ARGS[@]}" ssm send-command --instance-ids "$iid" \
        --document-name AWS-RunShellScript --comment "$comment" --timeout-seconds "$delivery" \
        --parameters "file://$params" --query Command.CommandId --output text 2>/dev/null </dev/null)" \
      || [[ ! "$cid" =~ ^[0-9a-f-]{36}$ ]]; then
    echo SendFailed >"$out.status"
    log "$comment: send-command to $iid failed"
    return 1
  fi
  while :; do
    sleep "$SSM_POLL_INTERVAL_S"
    status="$(aws "${AWS_ARGS[@]}" ssm get-command-invocation --command-id "$cid" \
      --instance-id "$iid" --query Status --output text 2>/dev/null </dev/null || echo Pending)"
    case "$status" in
      Success|Failed|Cancelled|TimedOut|DeliveryTimedOut|ExecutionTimedOut|Undeliverable|Terminated) break ;;
    esac
    if (( $(date +%s) >= end )); then
      aws "${AWS_ARGS[@]}" ssm cancel-command --command-id "$cid" --instance-ids "$iid" \
        >/dev/null 2>&1 </dev/null || true
      if (( capped )); then status=Deadline; else status=TimedOut; fi
      log "$comment on $iid: no result within ${timeout}s (+${SSM_POLL_GRACE_S}s); cancelled ($status)"
      break
    fi
  done
  aws "${AWS_ARGS[@]}" ssm get-command-invocation --command-id "$cid" --instance-id "$iid" \
    --query StandardOutputContent --output text >"$out.out" 2>/dev/null </dev/null || true
  echo "$status" >"$out.status"
  [[ "$status" == Success ]]
}

# write_result <dest> <check id> <ssm status> [stdout file]: the result file pytest
# reads (tests/e2e/host_checks.py). Only E2E_CHECK lines of the output are kept.
write_result() {
  local dest="$1" tmp="$1.tmp"
  {
    printf 'check=%s\nssm_status=%s\n' "$2" "$3"
    if [[ -n "${4:-}" && -f "$4" ]]; then grep -E '^E2E_CHECK ' "$4" | head -n 5 || true; fi
  } >"$tmp"
  chmod 0600 "$tmp"
  mv -f "$tmp" "$dest"
}

# stage_host <host>: the files the host's checks run are current on it; staged
# through the artifacts bucket when they are not. Returns 1 when they cannot be.
stage_host() {
  local host="$1" iid local_path key digest
  case " $STAGED_OK " in *" $host "*) return 0 ;; esac
  case " $STAGED_FAILED " in *" $host "*) return 1 ;; esac
  iid="$(host_id "$host")"
  if [[ ! "$iid" =~ ^i-[0-9a-f]{8,17}$ ]]; then
    log "$host: no instance id in the stack outputs"
    STAGED_FAILED+=" $host"
    return 1
  fi
  "${HELPER[@]}" verify-params --host "$host" --out "$WORK/stage-$host.json" || return 1
  if dry_run; then
    ssm_run "$iid" "$WORK/stage-$host.json" 60 "pii-fw-e2e-verify-$host" "$WORK/stage-$host"
    STAGED_OK+=" $host"
    return 0
  fi
  if ssm_run "$iid" "$WORK/stage-$host.json" 60 "pii-fw-e2e-verify-$host" "$WORK/stage-$host" \
      && grep -q '^E2E_STAGE_DONE stale=0 ' "$WORK/stage-$host.out"; then
    STAGED_OK+=" $host"
    return 0
  fi
  if [[ "$(cat "$WORK/stage-$host.status")" != Success ]]; then
    log "$host: checking the staged files failed ($(cat "$WORK/stage-$host.status"))"
    STAGED_FAILED+=" $host"
    return 1
  fi
  log "$host: staging the check files through the artifacts bucket"
  if ! "${HELPER[@]}" install-params --host "$host" --bucket "$ARTIFACTS_BUCKET" \
      --region "$REGION" --prefix "$RUN_PREFIX" --out "$WORK/install-$host.json" \
      >"$WORK/upload-$host.tsv"; then
    STAGED_FAILED+=" $host"
    return 1
  fi
  while IFS=$'\t' read -r local_path key digest; do
    [[ -n "$key" ]] || continue
    if ! awsx s3api put-object --bucket "$ARTIFACTS_BUCKET" --key "$key" \
        --body "$local_path" --checksum-sha256 "$digest" --output text >/dev/null; then
      log "$host: uploading a check file to the artifacts bucket failed"
      STAGED_FAILED+=" $host"
      return 1
    fi
    UPLOADED_KEYS+=("$key")
  done <"$WORK/upload-$host.tsv"
  if ssm_run "$iid" "$WORK/install-$host.json" 300 "pii-fw-e2e-stage-$host" "$WORK/install-$host" \
      && grep -q '^ARTIFACTS_OK' "$WORK/install-$host.out"; then
    STAGED_OK+=" $host"
    return 0
  fi
  log "$host: installing the check files failed ($(grep -E '^ARTIFACT_(REJECTED|FETCH_FAILED|INSTALL_FAILED)' \
    "$WORK/install-$host.out" | head -n 1))"
  STAGED_FAILED+=" $host"
  return 1
}

# run_check <check id> <host> <timeout s> <argument or ""> <result file>
# Returns 0 when the check's result line is PASS.
run_check() {
  local id="$1" host="$2" timeout="$3" arg="$4" dest="$5" name iid out
  name="${id#*.}"
  out="$WORK/run-${id}-$$-${RANDOM}"
  if ! stage_host "$host"; then
    printf 'E2E_CHECK name=%s status=FAIL reason=check-files-not-staged\n' "$name" >"$out.out"
    write_result "$dest" "$id" StageFailed "$out.out"
    return 1
  fi
  iid="$(host_id "$host")"
  if [[ -n "$arg" ]]; then
    "${HELPER[@]}" check-params --check "$id" --arg "$arg" --out "$out.json" || return 1
  else
    "${HELPER[@]}" check-params --check "$id" --out "$out.json" || return 1
  fi
  ssm_run "$iid" "$out.json" "$timeout" "pii-fw-e2e-${id}" "$out" || true
  write_result "$dest" "$id" "$(cat "$out.status")" "$out.out"
  grep -qE "^E2E_CHECK name=$name status=PASS( |$)" "$out.out" \
    && [[ "$(cat "$out.status")" == Success || "$(cat "$out.status")" == DryRun ]]
}

# restore_vision [result file]: put the Backend's saved env file back and restart it
# (a no-op on the host when there is no saved copy). Bounded by its own timeout, also
# after the run deadline, so it runs from the exit trap.
restore_vision() {
  local dest="${1:-$WORK/restore.result}"
  if SSM_IGNORE_DEADLINE=1 run_check backend.vision_restore backend "$RESTORE_TIMEOUT_S" "" "$dest"; then
    VISION_OFF_PENDING=0
    return 0
  fi
  log "restoring the Backend env file did not finish; on the Backend run: " \
      "mv /etc/pii-firewall.env.e2e-vision-off /etc/pii-firewall.env && systemctl restart pii-firewall.service"
  return 1
}

# serve_host_requests: run the on-demand checks pytest asked for (tests/e2e/
# host_checks.py writes <id>.req into REQUESTS_DIR and waits for <id>.result).
serve_host_requests() {
  local req id key value name since plan cid host timeout arg dest
  for req in "$REQUESTS_DIR"/*.req; do
    [[ -f "$req" ]] || continue
    id="$(basename "$req" .req)"
    name=""; since=""
    while IFS='=' read -r key value; do
      case "$key" in check) name="$value" ;; since) since="$value" ;; esac
    done <"$req"
    rm -f "$req"
    if [[ ! "$id" =~ ^[0-9]{1,16}-[a-z_]{1,32}$ || "$id" != *"-$name" ]]; then
      log "ignoring a malformed host check request"
      continue
    fi
    dest="$RESULTS_DIR/$id.result"
    if ! plan="$("${HELPER[@]}" on-demand "$name" 2>/dev/null)"; then
      printf 'E2E_CHECK name=%s status=FAIL reason=not-an-on-demand-check\n' "$name" >"$WORK/refused.out"
      write_result "$dest" "backend.$name" Refused "$WORK/refused.out"
      continue
    fi
    IFS=$'\t' read -r cid host timeout <<<"$plan"
    arg=""
    [[ "$name" == journal_times ]] && arg="$since"
    case "$name" in
      vision_off)
        # Set before the command: a partial switch is restored at exit too.
        VISION_OFF_PENDING=1
        run_check "$cid" "$host" "$timeout" "" "$dest" || true
        ;;
      vision_restore) restore_vision "$dest" || true ;;
      *) run_check "$cid" "$host" "$timeout" "$arg" "$dest" || true ;;
    esac
  done
}

# create_nonadmin_user: a throwaway user outside pii-firewall-admins, signed in into
# $WORK/nonadmin-session.json. The password is generated here, used for the IdP call
# and the sign-in, and dropped; Keycloak receives only its PBKDF2 hash.
create_nonadmin_user() {
  local pw
  NONADMIN_USER="e2e-$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')@pii-firewall.local"
  pw="Aa1-$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')"
  if [[ "$IDP" == keycloak ]]; then
    stage_host keycloak || { log "the Keycloak setup script is not current on its host"; return 1; }
    E2E_NONADMIN_PASSWORD="$pw" "${HELPER[@]}" kc-user-params --username "$NONADMIN_USER" \
      --out "$WORK/kc-user.json" || return 1
    NONADMIN_CREATED=1
    ssm_run "$KEYCLOAK_ID" "$WORK/kc-user.json" 300 pii-fw-e2e-nonadmin-user "$WORK/kc-user" || true
    rm -f "$WORK/kc-user.json"
    if ! dry_run && ! grep -q '^E2E_USER_OK' "$WORK/kc-user.out"; then
      log "creating the Keycloak non-admin user failed ($(cat "$WORK/kc-user.status"))"
      return 1
    fi
  else
    E2E_NONADMIN_PASSWORD="$pw" "${HELPER[@]}" cognito-user-input --pool "$COGNITO_POOL_ID" \
      --username "$NONADMIN_USER" --create-out "$WORK/cognito-create.json" \
      --password-out "$WORK/cognito-password.json" || return 1
    NONADMIN_CREATED=1
    awsx cognito-idp admin-create-user --cli-input-json "file://$WORK/cognito-create.json" \
      >/dev/null || { rm -f "$WORK/cognito-create.json" "$WORK/cognito-password.json"; return 1; }
    awsx cognito-idp admin-set-user-password --cli-input-json "file://$WORK/cognito-password.json" \
      >/dev/null || { rm -f "$WORK/cognito-create.json" "$WORK/cognito-password.json"; return 1; }
    rm -f "$WORK/cognito-create.json" "$WORK/cognito-password.json"
  fi
  dry_run && return 0
  local args=(--stack-name "$STACK" --region "$REGION" --identity-provider "$IDP"
              --user "$NONADMIN_USER" --password-env E2E_NONADMIN_PASSWORD
              --out "$WORK/nonadmin-session.json")
  [[ -n "${PROFILE:-}" ]] && args+=(--profile "$PROFILE")
  local status=0
  export E2E_NONADMIN_PASSWORD="$pw"
  run_until_deadline "the non-admin user's sign-in" \
    python3 "$REPO_ROOT/tests/e2e/login.py" "${args[@]}" || status=$?
  unset E2E_NONADMIN_PASSWORD
  pw=""
  return "$status"
}

delete_nonadmin_user() {
  (( NONADMIN_CREATED )) || return 0
  if [[ "$IDP" == keycloak ]]; then
    if ! "${HELPER[@]}" kc-delete-params --username "$NONADMIN_USER" --out "$WORK/kc-delete.json" \
        || ! SSM_IGNORE_DEADLINE=1 ssm_run "$KEYCLOAK_ID" "$WORK/kc-delete.json" 180 \
          pii-fw-e2e-nonadmin-delete "$WORK/kc-delete"; then
      log "deleting $NONADMIN_USER from Keycloak failed"
    fi
  else
    awsx cognito-idp admin-delete-user --user-pool-id "$COGNITO_POOL_ID" \
      --username "$NONADMIN_USER" >/dev/null 2>&1 || log "deleting $NONADMIN_USER from Cognito failed"
  fi
  NONADMIN_CREATED=0
}

# e2e_cleanup: the exit trap. Stops pytest, restores the Backend's vision setting
# when it was switched off and not restored, deletes the non-admin user and this
# run's uploads, removes the work directory. Runs on EXIT, INT and TERM.
e2e_cleanup() {
  local key
  set +e
  if [[ -n "$CHILD_PID" ]]; then
    kill -TERM "$CHILD_PID" 2>/dev/null
    wait "$CHILD_PID" 2>/dev/null
    CHILD_PID=""
  fi
  if (( VISION_OFF_PENDING )); then
    log "the Backend's vision endpoint was switched off and not restored; restoring it now"
    restore_vision "$WORK/exit-restore.result"
  fi
  delete_nonadmin_user
  for key in $(printf '%s\n' ${UPLOADED_KEYS[@]+"${UPLOADED_KEYS[@]}"} | sort -u); do
    awsx s3api delete-object --bucket "$ARTIFACTS_BUCKET" --key "$key" >/dev/null 2>&1
  done
  UPLOADED_KEYS=()
  [[ -n "${E2E_KEEP_WORK:-}" ]] || rm -rf "$WORK"
}

install_traps() {
  trap e2e_cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
}
