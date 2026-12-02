#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# =============================================================================
# e2e.sh - run the complete E2E suite (tests/e2e) against a deployed stack.
#
#   scripts/e2e.sh <stack-name> [--profile p] [--region r]
#                  [--identity-provider cognito|keycloak] [--out-dir dir]
#                  [--deadline-min n] [-- pytest args]
#
# User-facing tests run here, on the operator machine, against the stack's public
# entry point (AppUrl) over HTTPS, as a user does. Host-internal checks run ON the
# hosts through SSM Run Command (aws ssm send-command). Only the AWS CLI v2 is needed.
#
# 1. Reads the stack outputs and parameters.
# 2. When AppUrl is the ALB, reads the public body of the ALB certificate (stack
#    parameter CertificateArn, imported by scripts/deploy.py) from ACM into a 0600
#    file. The suite trusts that certificate only and pins its SHA-256 fingerprint
#    (tests/e2e/alb_tls.py); verification is never turned off.
# 3. Signs the test user in (tests/e2e/login.py; password from TEST_USER_PASSWORD).
# 4. Creates a throwaway non-admin user (Cognito AdminCreateUser, or the Keycloak
#    host's keycloak-setup.sh e2e-user through SSM Run Command) and signs it in. Its
#    password is generated here and never stored; Keycloak receives only its PBKDF2
#    hash. The user is deleted on exit.
# 5. Runs the host checks (scripts/e2e_host.py builds each command,
#    scripts/host/e2e-check.sh runs on the host). The files they execute are staged
#    through the stack's artifacts directory bucket, size and SHA-256 checked on the
#    host, and checked again before each run. One result file per check goes to a
#    private directory that pytest reads (E2E_HOST_RESULTS).
# 6. Runs `pytest tests/e2e -q` with E2E_STRICT=1, a JUnit XML report and a plain
#    summary under --out-dir (default ~/.pii-firewall/e2e/<stack>-<time>). While
#    pytest runs, the checks it asks for (the Backend journal after the uploads, the
#    vision fail-closed switch and its restore) are run on request.
# 7. On exit (also on failure, Ctrl-C or TERM): restores the Backend's vision setting
#    if it was switched off and not restored, deletes the non-admin user and this
#    run's uploads, and removes the work directory.
#
# The whole run has a deadline (--deadline-min, default 20). Every AWS CLI call has
# connect and read timeouts; every SSM command has an executionTimeout, is polled for
# at most that plus 30 s and is cancelled after; sign-in and pytest are stopped at the
# deadline, with the step they were in named. The restore at exit keeps its own
# timeout (240 s) even after the deadline.
#
# Exit status: pytest's (0 only if every test passed), 1 for a failed step or the
# deadline, or 2 for a usage problem. Requires the AWS CLI v2, python3 and the
# packages in tests/e2e/requirements-e2e.txt.
# =============================================================================
set -euo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
readonly SCRIPT_DIR REPO_ROOT
readonly AWS_CONNECT_TIMEOUT_S=10
readonly AWS_READ_TIMEOUT_S=60

usage() { sed -n '7,48p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
die() { printf '[e2e] ERROR: %s\n' "$*" >&2; exit 2; }

[[ $# -ge 1 ]] || usage 2
case "$1" in -h|--help) usage 0 ;; esac
STACK="$1"; shift
[[ "$STACK" =~ ^[a-z][a-z0-9-]{0,22}$ ]] || die "invalid stack name: $STACK"
PROFILE="${AWS_PROFILE:-}"
REGION="${AWS_REGION:-eu-central-1}"
IDP=""
OUT_DIR=""
DEADLINE_MIN=20
PYTEST_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="${2:?--profile needs a value}"; shift 2 ;;
    --region) REGION="${2:?--region needs a value}"; shift 2 ;;
    --identity-provider) IDP="${2:?--identity-provider needs a value}"; shift 2 ;;
    --out-dir) OUT_DIR="${2:?--out-dir needs a value}"; shift 2 ;;
    --deadline-min) DEADLINE_MIN="${2:?--deadline-min needs a value}"; shift 2 ;;
    -h|--help) usage 0 ;;
    --) shift; PYTEST_ARGS=("$@"); break ;;
    *) die "unknown argument: $1" ;;
  esac
done
[[ "$REGION" =~ ^[a-z]{2}(-[a-z]+)+-[0-9]$ ]] || die "invalid region: $REGION"
[[ -z "$IDP" || "$IDP" == cognito || "$IDP" == keycloak ]] || die "--identity-provider: cognito or keycloak"
if [[ ! "$DEADLINE_MIN" =~ ^[1-9][0-9]{0,2}$ ]] || (( DEADLINE_MIN > 240 )); then
  die "--deadline-min: a whole number of minutes from 1 to 240"
fi
[[ -n "${TEST_USER_PASSWORD:-}" ]] || die "TEST_USER_PASSWORD is not set (the test user's password, as passed to deploy.py)"
command -v aws >/dev/null 2>&1 || die "the AWS CLI v2 is required"
command -v python3 >/dev/null 2>&1 || die "python3 is required"

DEADLINE_EPOCH=$(( $(date +%s) + DEADLINE_MIN * 60 ))
readonly DEADLINE_EPOCH
AWS_ARGS=(--region "$REGION" --cli-connect-timeout "$AWS_CONNECT_TIMEOUT_S"
          --cli-read-timeout "$AWS_READ_TIMEOUT_S")
[[ -n "$PROFILE" ]] && AWS_ARGS+=(--profile "$PROFILE")
: "${OUT_DIR:=$HOME/.pii-firewall/e2e/$STACK-$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$OUT_DIR" "$HOME/.pii-firewall/e2e"
chmod 0700 "$OUT_DIR" "$HOME/.pii-firewall/e2e"
WORK="$(mktemp -d "$HOME/.pii-firewall/e2e/.work.XXXXXX")"
chmod 0700 "$WORK"
RESULTS_DIR="$WORK/host-results"
REQUESTS_DIR="$WORK/host-requests"
mkdir -m 0700 "$RESULTS_DIR" "$REQUESTS_DIR"
ARTIFACTS_BUCKET=""
BACKEND_ID="" PII_DETECT_ID="" VAULT_ID="" KEYCLOAK_ID="" COGNITO_POOL_ID=""
RUN_PREFIX="$STACK/$(date -u +%Y%m%dT%H%M%SZ)-$(od -An -N3 -tx1 /dev/urandom | tr -d ' \n')/"

# shellcheck source=scripts/e2e-lib.sh
. "$SCRIPT_DIR/e2e-lib.sh"
install_traps

# -- 1. stack outputs and parameters -----------------------------------------------
require_time "reading the stack outputs"
STACK_JSON="$WORK/stack.json"
aws "${AWS_ARGS[@]}" cloudformation describe-stacks --stack-name "$STACK" \
  --query 'Stacks[0]' --output json >"$STACK_JSON" 2>/dev/null </dev/null \
  || fail "stack $STACK not found in $REGION (or describe-stacks timed out)"
stack_value() {  # stack_value Outputs|Parameters <key>
  python3 - "$STACK_JSON" "$1" "$2" <<'PIIFW_STACK_VALUE'
import json
import sys
path, kind, key = sys.argv[1:4]
with open(path, encoding="utf-8") as handle:
    stack = json.load(handle) or {}
field = "OutputKey" if kind == "Outputs" else "ParameterKey"
value = "OutputValue" if kind == "Outputs" else "ParameterValue"
print(next((str(e.get(value) or "") for e in stack.get(kind) or [] if e.get(field) == key), ""))
PIIFW_STACK_VALUE
}
APP_URL="$(stack_value Outputs AppUrl)"
ALB_DNS="$(stack_value Outputs AlbDnsName)"
[[ "$APP_URL" =~ ^https://[A-Za-z0-9.-]+/?$ ]] || fail "the stack output AppUrl is not an https URL"
APP_HOST="${APP_URL#https://}"; APP_HOST="${APP_HOST%/}"
BACKEND_ID="$(stack_value Outputs BackendInstanceId)"
PII_DETECT_ID="$(stack_value Outputs PIIDetectionInstanceId)"
VAULT_ID="$(stack_value Outputs VaultInstanceId)"
KEYCLOAK_ID="$(stack_value Outputs KeycloakInstanceId)"
COGNITO_POOL_ID="$(stack_value Outputs CognitoUserPoolId)"
ARTIFACTS_BUCKET="$(stack_value Outputs ArtifactsBucketName)"
[[ "$ARTIFACTS_BUCKET" =~ ^[a-z0-9][a-z0-9-]{1,40}--[a-z0-9-]+--x-s3$ ]] \
  || fail "the stack output ArtifactsBucketName is not a directory bucket name"
ENFORCE_SOURCE_VPCE="$(stack_value Parameters EnforceBedrockSourceVpce)"
if [[ -z "$IDP" ]]; then
  if [[ -n "$KEYCLOAK_ID" ]]; then IDP=keycloak; else IDP=cognito; fi
fi
[[ "$IDP" != keycloak || -n "$KEYCLOAK_ID" ]] || fail "identity provider keycloak, but no KeycloakInstanceId output"
log "stack=$STACK region=$REGION identity-provider=$IDP entry-point=$APP_HOST deadline=${DEADLINE_MIN}min"

# -- 2. the ALB certificate ---------------------------------------------------------
lower() { printf '%s' "$1" | tr '[:upper:]' '[:lower:]'; }
[[ -n "$ALB_DNS" && "$(lower "$APP_HOST")" == "$(lower "$ALB_DNS")" ]] \
  || fail "the stack output AppUrl does not name the ALB (AlbDnsName)"
CERT_ARN="$(stack_value Parameters CertificateArn)"
[[ "$CERT_ARN" =~ ^arn:aws[a-z-]*:acm:[a-z0-9-]+:[0-9]{12}:certificate/[0-9a-f-]+$ ]] \
  || fail "the stack parameter CertificateArn is not an ACM certificate ARN"
CA_FILE="$WORK/alb-certificate.pem"
require_time "reading the ALB certificate from ACM"
aws "${AWS_ARGS[@]}" acm get-certificate --certificate-arn "$CERT_ARN" \
  --query Certificate --output text >"$CA_FILE" </dev/null \
  || fail "reading the ALB certificate from ACM failed (acm:GetCertificate)"
chmod 0600 "$CA_FILE"
[[ "$(grep -c -- '-----BEGIN CERTIFICATE-----' "$CA_FILE")" == 1 ]] \
  || fail "ACM did not return exactly one PEM certificate"
if command -v openssl >/dev/null 2>&1; then
  if ! openssl x509 -in "$CA_FILE" -noout -checkend 0 >/dev/null 2>&1; then
    fail "the ALB certificate is outside its validity period ($(openssl x509 -in "$CA_FILE" -noout -enddate 2>/dev/null)); HTTPS verification refuses it"
  fi
  log "ALB certificate pinned: $(openssl x509 -in "$CA_FILE" -noout -fingerprint -sha256 2>/dev/null | sed 's/^.*=//')"
fi
export E2E_ALB_CA_FILE="$CA_FILE"

# -- 3. the test user's session ------------------------------------------------------
export E2E_DEADLINE_EPOCH="$DEADLINE_EPOCH"
SESSION_FILE="$WORK/session.json"
LOGIN_ARGS=(--stack-name "$STACK" --region "$REGION" --identity-provider "$IDP" --out "$SESSION_FILE")
[[ -n "$PROFILE" ]] && LOGIN_ARGS+=(--profile "$PROFILE")
login_status=0
run_until_deadline "the test user's sign-in" \
  python3 "$REPO_ROOT/tests/e2e/login.py" "${LOGIN_ARGS[@]}" || login_status=$?
[[ "$login_status" == 0 ]] || fail "sign-in failed (status $login_status)"

# -- 4. the non-admin user ------------------------------------------------------------
require_time "creating the non-admin user"
create_nonadmin_user || fail "the non-admin user could not be created or signed in"
log "non-admin user created and signed in (deleted on exit)"

# -- 5. host checks --------------------------------------------------------------------
# An interrupted earlier run may have left the Backend's vision endpoint switched
# off: put the saved env file back before anything is checked.
require_time "restoring an earlier run's vision setting"
restore_vision "$RESULTS_DIR/preflight.vision_restore.result" \
  || fail "the Backend's vision setting could not be checked or restored"
PLAN=()
while IFS= read -r line; do PLAN+=("$line"); done < <("${HELPER[@]}" plan)
for line in "${PLAN[@]}"; do
  IFS=$'\t' read -r check_id host timeout <<<"$line"
  require_time "host check $check_id"
  if run_check "$check_id" "$host" "$timeout" "" "$RESULTS_DIR/$check_id.result"; then
    log "host check $check_id: PASS"
  else
    log "host check $check_id: $(grep -E '^(ssm_status|E2E_CHECK)' "$RESULTS_DIR/$check_id.result" \
      | tr '\n' ' ' | cut -c1-200)"
  fi
done

# -- 6. pytest ---------------------------------------------------------------------------
JUNIT="$OUT_DIR/junit.xml"
SUMMARY="$OUT_DIR/summary.txt"
PYTEST_TARGET=(--stack-name "$STACK" --region "$REGION")
[[ -n "$PROFILE" ]] && PYTEST_TARGET+=(--profile "$PROFILE")
export E2E_SESSION_FILE="$SESSION_FILE" E2E_NONADMIN_SESSION_FILE="$WORK/nonadmin-session.json" \
  E2E_HOST_RESULTS="$RESULTS_DIR" E2E_HOST_REQUESTS="$REQUESTS_DIR" \
  E2E_ENFORCE_BEDROCK_SOURCE_VPCE="${ENFORCE_SOURCE_VPCE:-true}" \
  E2E_STRICT=1 E2E_IDENTITY_PROVIDER="$IDP" STACK_NAME="$STACK"
cd "$REPO_ROOT"
started=$SECONDS
status=0
SERVE_HOOK=serve_host_requests
run_until_deadline "pytest tests/e2e" \
  python3 -m pytest tests/e2e -q -p no:cacheprovider \
  -o junit_family=xunit2 --junitxml "$JUNIT" "${PYTEST_TARGET[@]}" \
  ${PYTEST_ARGS[@]+"${PYTEST_ARGS[@]}"} || status=$?
SERVE_HOOK=""

python3 - "$JUNIT" "$SUMMARY" "$STACK" "$IDP" "$((SECONDS - started))" "$status" <<'PIIFW_SUMMARY'
import sys
import xml.etree.ElementTree as ET
junit, out, stack, idp, secs, status = sys.argv[1:7]
try:
    root = ET.parse(junit).getroot()
except (OSError, ET.ParseError):
    root = None
suites = [] if root is None else ([root] if root.tag == "testsuite" else list(root))
count = lambda key: sum(int(s.get(key, 0)) for s in suites)
tests, failures, errors, skipped = (count(k) for k in ("tests", "failures", "errors", "skipped"))
lines = [f"stack={stack} identity_provider={idp} seconds={secs}",
         f"tests={tests} passed={tests - failures - errors - skipped} failed={failures} "
         f"errors={errors} skipped={skipped}"]
if status == "124":
    lines.append("DEADLINE pytest was stopped at the run deadline")
for suite in suites:
    for case in suite.iter("testcase"):
        if case.find("failure") is not None or case.find("error") is not None:
            lines.append(f"FAILED {case.get('classname')}::{case.get('name')}")
with open(out, "w", encoding="utf-8") as handle:
    handle.write("\n".join(lines) + "\n")
print("\n".join(lines))
PIIFW_SUMMARY
log "JUnit: $JUNIT  summary: $SUMMARY"
[[ "$status" == 124 ]] && exit 1
exit "$status"
