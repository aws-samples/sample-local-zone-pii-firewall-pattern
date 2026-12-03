#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# =============================================================================
# deploy-test.sh — PII Firewall prototype: deploy to eu-central-1 and validate
#                  the "direct ENI access returns a 302 to Cognito, not an open
#                  port" security property.
#
# QUICK USAGE
#   ./deploy-test.sh            # deploy + run validation (prompts before spend)
#   ./deploy-test.sh -y         # same, skip the confirmation prompt
#   BOOTSTRAP_APP=1 ./deploy-test.sh -y   # also install+start the FastAPI app on
#                                         # the Backend so the app-layer 302 test
#                                         # (TEST B) can actually pass
#   ./deploy-test.sh cleanup    # tear down the stack + delete the imported cert
#
# -----------------------------------------------------------------------------
# READ THIS FIRST — what this test can and cannot prove with the CURRENT template
# -----------------------------------------------------------------------------
# The behavior you want to validate (a direct :8000 probe answered with a 302 to
# the Cognito hosted UI) is a REAL, intended behavior: it lives in the FastAPI
# `enforce_cognito_auth` middleware (backend/orchestrator/app.py). BUT the stack as
# committed cannot demonstrate it out of the box, for three reasons:
#
#   1. The Backend UserData is a PLACEHOLDER. It writes /etc/pii-firewall.env and
#      a systemd unit and `enable`s it, but never installs Python/venv, never
#      `pip install`s, never copies the source, and never STARTS the service.
#      => Nothing listens on :8000. A direct probe = connection refused, NOT 302.
#      => Set BOOTSTRAP_APP=1 to have this script install+start the app via SSM
#         so TEST B can pass. (scripts/deploy.py installs the full app instead.)
#
#   2. BackendSecurityGroup allows :8000 ingress ONLY from the ALB security group.
#      => You cannot reach the backend :8000 from another VPC host; it times out
#         (that is the "not an open port" guarantee). The only way to hit :8000
#         directly is to SSM onto the backend itself and curl localhost:8000.
#
#   3. The 302-to-Cognito that is DEPLOYED today lives at the ALB
#      (authenticate-cognito action), independent of backend health.
#
# So this script runs THREE checks, each targeting the layer that actually owns
# the behavior:
#   TEST A  (edge, always deployed): ALB returns 302 -> Cognito hosted UI.
#   TEST B  (app layer, needs app):  backend localhost:8000 returns 302 -> Cognito.
#   TEST C  (network layer):         backend :8000 is unreachable from another
#                                    VPC host (SG-enforced "closed port").
#
# COST/TIME WARNING: this stack provisions EC2 instances (c7i.2xlarge, c7i.large,
# m7i.large), a NAT Gateway, an ALB, ~230 GB of EBS, a Bedrock
# Guardrail, Cognito, and VPC endpoints. It is billable and takes several minutes
# to create. Run the CLEANUP section (./deploy-test.sh cleanup) when you're done.
# For pricing, use the AWS Pricing Calculator — this script does not estimate cost.
# =============================================================================

set -euo pipefail

# --------------------------------------------------------------------------
# Configuration (override any of these via environment variables)
# --------------------------------------------------------------------------
REGION="${REGION:-eu-central-1}"
STACK_NAME="${STACK_NAME:-pii-firewall-test}"
ENVIRONMENT="${ENVIRONMENT:-dev}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEMPLATE_FILE="${TEMPLATE_FILE:-$SCRIPT_DIR/../infra/pii-firewall-stack.yaml}"
CERT_CN="${CERT_CN:-pii-firewall-test.local}"
ASSUME_YES="${ASSUME_YES:-0}"
BOOTSTRAP_APP="${BOOTSTRAP_APP:-0}"

# Where we persist the imported cert ARN so `cleanup` can find it later.
CERT_ARN_FILE="$SCRIPT_DIR/../.last-test-cert-arn"

# Temp dir for the throwaway key/cert. Removed on exit (private key never printed).
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pii-fw-test.XXXXXX")"
CERT_FILE="$TMP_DIR/test-cert.pem"
KEY_FILE="$TMP_DIR/test-key.pem"

trap 'rm -rf "$TMP_DIR"' EXIT

# --------------------------------------------------------------------------
# Pretty output helpers (colors auto-disable when not a TTY or NO_COLOR is set)
# --------------------------------------------------------------------------
if [[ -t 1 && -z "${NO_COLOR:-}" ]]; then
  RED=$'\033[31m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'
  BLUE=$'\033[34m'; BOLD=$'\033[1m'; RESET=$'\033[0m'
else
  RED=''; GREEN=''; YELLOW=''; BLUE=''; BOLD=''; RESET=''
fi
info() { printf '%s[INFO]%s  %s\n'  "$BLUE"          "$RESET" "$*"; }
warn() { printf '%s[WARN]%s  %s\n'  "$YELLOW"        "$RESET" "$*" >&2; }
errr() { printf '%s[ERROR]%s %s\n'  "$RED"           "$RESET" "$*" >&2; }
pass() { printf '%s[PASS]%s  %s\n'  "$GREEN$BOLD"    "$RESET" "$*"; }
fail() { printf '%s[FAIL]%s  %s\n'  "$RED$BOLD"      "$RESET" "$*"; }
hdr()  { printf '\n%s==== %s ====%s\n' "$BOLD" "$*" "$RESET"; }

# Track overall test outcome for the final summary / exit code.
TESTS_FAILED=0

# --------------------------------------------------------------------------
# Preflight: required tooling + credentials + template presence
# --------------------------------------------------------------------------
preflight() {
  hdr "Preflight"
  local missing=0
  for bin in aws openssl curl; do
    if ! command -v "$bin" >/dev/null 2>&1; then
      errr "Required command not found: $bin"; missing=1
    fi
  done
  [[ "$missing" -eq 0 ]] || { errr "Install the missing tools and re-run."; exit 1; }

  [[ -f "$TEMPLATE_FILE" ]] || { errr "Template not found: $TEMPLATE_FILE"; exit 1; }

  info "Verifying AWS credentials for region $REGION ..."
  local ident
  if ! ident="$(aws sts get-caller-identity \
        --query 'Arn' --output text --region "$REGION" 2>/dev/null)"; then
    errr "No valid AWS credentials. Configure credentials for the target account."
    exit 1
  fi
  info "Authenticated as: $ident"
  info "Region:  $REGION"
  info "Stack:   $STACK_NAME"
  info "Env:     $ENVIRONMENT"
}

# --------------------------------------------------------------------------
# Confirmation gate — this deploys billable infrastructure.
# --------------------------------------------------------------------------
confirm_spend() {
  [[ "$ASSUME_YES" == "1" ]] && { info "ASSUME_YES=1 -> skipping confirmation."; return; }
  warn "About to deploy '$STACK_NAME' to $REGION. This creates BILLABLE resources"
  warn "(3x large EC2 instances, NAT Gateway, ALB, EBS, Cognito, Bedrock Guardrail)."
  read -r -p "Type 'deploy' to continue: " reply
  [[ "$reply" == "deploy" ]] || { errr "Aborted by user."; exit 1; }
}

# --------------------------------------------------------------------------
# Step 1: self-signed cert (TEST ONLY) -> import into ACM
# --------------------------------------------------------------------------
create_and_import_cert() {
  hdr "Step 1/4 — Self-signed certificate -> ACM import (test only)"
  info "Generating a throwaway self-signed cert for CN=$CERT_CN ..."
  # -days 1: this cert is disposable and only needs to exist for the HTTPS
  # listener. Browsers will warn; curl uses -k in the tests below.
  openssl req -x509 -nodes -days 1 -newkey rsa:2048 \
    -keyout "$KEY_FILE" -out "$CERT_FILE" \
    -subj "/CN=$CERT_CN" >/dev/null 2>&1
  chmod 600 "$KEY_FILE"

  info "Importing certificate into ACM ($REGION) ..."
  CERT_ARN="$(aws acm import-certificate \
    --certificate "fileb://$CERT_FILE" \
    --private-key "fileb://$KEY_FILE" \
    --region "$REGION" \
    --query CertificateArn --output text)"

  [[ -n "$CERT_ARN" && "$CERT_ARN" != "None" ]] || { errr "ACM import failed."; exit 1; }
  printf '%s\n' "$CERT_ARN" > "$CERT_ARN_FILE"
  info "Imported cert: $CERT_ARN"
  info "(ARN saved to $CERT_ARN_FILE for cleanup.)"
}

# --------------------------------------------------------------------------
# Step 2: deploy the CloudFormation stack (waits for completion)
# --------------------------------------------------------------------------
deploy_stack() {
  hdr "Step 2/4 — CloudFormation deploy"
  info "Deploying $STACK_NAME (this waits until the stack settles) ..."
  aws cloudformation deploy \
    --template-file "$TEMPLATE_FILE" \
    --stack-name "$STACK_NAME" \
    --parameter-overrides \
      "Environment=$ENVIRONMENT" \
      "CertificateArn=$CERT_ARN" \
    --capabilities CAPABILITY_IAM \
    --region "$REGION" \
    --no-fail-on-empty-changeset

  local status
  status="$(aws cloudformation describe-stacks --stack-name "$STACK_NAME" \
    --region "$REGION" --query 'Stacks[0].StackStatus' --output text)"
  case "$status" in
    CREATE_COMPLETE|UPDATE_COMPLETE) info "Stack status: $status" ;;
    *) errr "Stack ended in unexpected state: $status"; exit 1 ;;
  esac
}

# --------------------------------------------------------------------------
# Step 3: fetch and print the outputs we need
# --------------------------------------------------------------------------
out() {  # $1 = output key -> prints value ("" if absent)
  aws cloudformation describe-stacks --stack-name "$STACK_NAME" --region "$REGION" \
    --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue | [0]" --output text 2>/dev/null
}

fetch_outputs() {
  hdr "Step 3/4 — Stack outputs"
  ALB_DNS="$(out AlbDnsName)"
  COGNITO_UI="$(out CognitoHostedUIUrl)"
  COGNITO_DOMAIN="$(out CognitoDomain)"
  BACKEND_ID="$(out BackendInstanceId)"
  VAULT_ID="$(out VaultInstanceId)"
  STACK_STATUS="$(aws cloudformation describe-stacks --stack-name "$STACK_NAME" \
    --region "$REGION" --query 'Stacks[0].StackStatus' --output text)"

  # Backend private IP is not a stack output; resolve it from the instance id.
  BACKEND_IP=""
  if [[ -n "$BACKEND_ID" && "$BACKEND_ID" != "None" ]]; then
    BACKEND_IP="$(aws ec2 describe-instances --instance-ids "$BACKEND_ID" \
      --region "$REGION" \
      --query 'Reservations[0].Instances[0].PrivateIpAddress' --output text)"
  fi

  printf '  %-22s %s\n' "ALB DNS name:"        "${ALB_DNS:-<none>}"
  printf '  %-22s %s\n' "Backend instance id:" "${BACKEND_ID:-<none>}"
  printf '  %-22s %s\n' "Backend private IP:"  "${BACKEND_IP:-<none>}"
  printf '  %-22s %s\n' "Cognito domain:"      "${COGNITO_DOMAIN:-<none>}"
  printf '  %-22s %s\n' "Stack status:"        "${STACK_STATUS:-<none>}"
  printf '  %s\n'       "Cognito hosted UI URL:"
  printf '    %s\n'     "${COGNITO_UI:-<none>}"
}

# --------------------------------------------------------------------------
# SSM helpers
# --------------------------------------------------------------------------
wait_for_ssm() {  # $1 = instance id
  local iid="$1" tries=0 max=40 status
  info "Waiting for $iid to register with SSM (up to ~10 min) ..."
  while (( tries < max )); do
    status="$(aws ssm describe-instance-information --region "$REGION" \
      --filters "Key=InstanceIds,Values=$iid" \
      --query 'InstanceInformationList[0].PingStatus' --output text 2>/dev/null || true)"
    [[ "$status" == "Online" ]] && { info "$iid is Online in SSM."; return 0; }
    sleep 15; ((tries++))
  done
  warn "$iid did not come Online in SSM within the timeout; SSM tests may fail."
  return 1
}

# Runs a shell command on an instance via SSM and echoes StandardOutputContent.
# IMPORTANT: keep $2 free of double-quotes (we embed it in JSON).
ssm_run() {  # $1 = instance id, $2 = remote shell command
  local iid="$1" cmd="$2" cmdid pfile
  pfile="$(mktemp "$TMP_DIR/ssm.XXXXXX.json")"
  printf '{"commands":["%s"]}' "$cmd" > "$pfile"
  cmdid="$(aws ssm send-command --region "$REGION" \
    --instance-ids "$iid" \
    --document-name "AWS-RunShellScript" \
    --comment "pii-firewall-test" \
    --parameters "file://$pfile" \
    --query 'Command.CommandId' --output text)"
  aws ssm wait command-executed --region "$REGION" \
    --command-id "$cmdid" --instance-id "$iid" >/dev/null 2>&1 || true
  aws ssm get-command-invocation --region "$REGION" \
    --command-id "$cmdid" --instance-id "$iid" \
    --query 'StandardOutputContent' --output text 2>/dev/null || true
}

# --------------------------------------------------------------------------
# OPTIONAL: bootstrap the FastAPI app onto the Backend so TEST B can pass.
# Enabled with BOOTSTRAP_APP=1. Installs a MINIMAL dependency subset (enough to
# import and serve the 302 middleware; heavy redaction deps are skipped), stages
# the orchestrator package via SSM, and starts uvicorn on :8000. The env file
# (/etc/pii-firewall.env, with the Cognito vars) is already written by UserData.
#
# NOTE: this streams the source to the instance as base64 over SSM. It is a
# best-effort convenience for testing; scripts/deploy.py is the supported way to
# install and start the app.
# --------------------------------------------------------------------------
bootstrap_backend_app() {
  hdr "Optional — Bootstrapping the Backend app via SSM (BOOTSTRAP_APP=1)"
  local src_dir="$SCRIPT_DIR/../backend/orchestrator"
  [[ -d "$src_dir" ]] || { warn "No backend/orchestrator dir; skipping bootstrap."; return 1; }

  info "Packaging orchestrator source ..."
  local b64
  b64="$(cd "$SCRIPT_DIR/../backend" && tar czf - orchestrator | base64 | tr -d '\n')"

  # Install deps, drop the source, and start the service. Single-quoted remote
  # script (no double quotes) so it embeds cleanly in the SSM JSON payload.
  local remote
  remote="set -e; \
mkdir -p /opt/pii-firewall/backend; \
echo ${b64} | base64 -d | tar xzf - -C /opt/pii-firewall/backend; \
dnf install -y python3.12 python3.12-pip >/dev/null 2>&1 || dnf install -y python3 python3-pip >/dev/null 2>&1; \
python3.12 -m venv /opt/pii-firewall/venv 2>/dev/null || python3 -m venv /opt/pii-firewall/venv; \
/opt/pii-firewall/venv/bin/pip install -q --upgrade pip; \
/opt/pii-firewall/venv/bin/pip install -q fastapi==0.165.0 uvicorn[standard]==0.55.0 pydantic==2.14.4 python-multipart==0.0.34 boto3==1.44.15 pyjwt==2.15.1 cryptography==50.0.2; \
systemctl daemon-reload; \
systemctl restart pii-firewall.service; \
sleep 3; \
systemctl is-active pii-firewall.service"

  info "Installing deps + starting the service on $BACKEND_ID (this can take a few minutes) ..."
  local result
  result="$(ssm_run "$BACKEND_ID" "$remote")"
  printf '%s\n' "$result" | tail -n 3 | sed 's/^/    /'
  if printf '%s' "$result" | grep -q '^active'; then
    info "pii-firewall.service is active on the backend."
  else
    warn "Service did not report active; TEST B may still fail. See output above."
  fi
}

# --------------------------------------------------------------------------
# Step 4: validation tests
# --------------------------------------------------------------------------
test_alb_redirect() {
  hdr "TEST A — ALB returns 302 -> Cognito (edge auth; deployed today)"
  if [[ -z "$ALB_DNS" || "$ALB_DNS" == "None" ]]; then
    fail "No ALB DNS name available."; ((TESTS_FAILED++)); return
  fi
  info "curl https://$ALB_DNS/  (self-signed cert -> -k; not following redirects)"
  local code loc resp tries=0
  # The ALB may take a short moment to start serving after CREATE_COMPLETE.
  while (( tries < 6 )); do
    resp="$(curl -sk -o /dev/null -w '%{http_code} %{redirect_url}' \
      --max-time 10 "https://$ALB_DNS/" || true)"
    code="${resp%% *}"; loc="${resp#* }"
    [[ "$code" == "302" ]] && break
    sleep 10; ((tries++))
  done
  info "HTTP status: ${code:-<none>}"
  info "Location:    ${loc:-<none>}"
  if [[ "$code" == "302" ]] && printf '%s' "$loc" | grep -qi 'amazoncognito\.com'; then
    pass "ALB redirected an unauthenticated request to the Cognito hosted UI."
  else
    fail "Expected 302 -> *.amazoncognito.com; got status='$code' location='$loc'."
    ((TESTS_FAILED++))
  fi
}

test_backend_direct_302() {
  hdr "TEST B — Backend :8000 (on the ENI) returns 302 -> Cognito (app layer)"
  if [[ -z "$BACKEND_ID" || "$BACKEND_ID" == "None" ]]; then
    fail "No Backend instance id available."; ((TESTS_FAILED++)); return
  fi
  info "SSM -> curl http://localhost:8000/ on the backend itself."
  info "(localhost is the only path to :8000; the SG blocks it from other hosts.)"
  local out302
  out302="$(ssm_run "$BACKEND_ID" 'curl -s -o /dev/null -D - --max-time 8 http://localhost:8000/ ; echo CURL_EXIT=$?')"
  printf '%s\n' "$out302" | sed 's/^/    /'

  if printf '%s' "$out302" | grep -qiE 'HTTP/[0-9.]+ 302' \
     && printf '%s' "$out302" | grep -qi 'location:.*amazoncognito\.com'; then
    pass "Backend answered a direct :8000 probe with 302 -> Cognito (app-layer auth works)."
  elif printf '%s' "$out302" | grep -q 'CURL_EXIT=7'; then
    fail "Nothing is listening on :8000 (connection refused)."
    warn "The template's Backend UserData is a placeholder: it never installs/starts"
    warn "the FastAPI app. Re-run with BOOTSTRAP_APP=1 to install+start it, or run"
    warn "scripts/deploy.py to install the app. (This is expected, not a security finding.)"
    ((TESTS_FAILED++))
  else
    fail "Did not observe a 302 -> Cognito. See the raw output above."
    ((TESTS_FAILED++))
  fi
}

test_backend_closed_port() {
  hdr "TEST C — Backend :8000 is NOT an open port to the VPC (network layer)"
  if [[ -z "$VAULT_ID" || "$VAULT_ID" == "None" || -z "$BACKEND_IP" || "$BACKEND_IP" == "None" ]]; then
    warn "Need the Vault instance id and Backend private IP; skipping TEST C."
    return
  fi
  info "SSM -> from the Vault host, curl http://$BACKEND_IP:8000/ (expect a timeout)."
  local outc
  outc="$(ssm_run "$VAULT_ID" "curl --max-time 6 -s -o /dev/null -w 'code=%{http_code}' http://$BACKEND_IP:8000/ ; echo \" CURL_EXIT=\$?\"")"
  printf '%s\n' "$outc" | sed 's/^/    /'
  # Timeout (exit 28) or connect failure (exit 7) => the SG blocked it => closed.
  if printf '%s' "$outc" | grep -qE 'CURL_EXIT=(28|7)'; then
    pass "Backend :8000 is unreachable from another VPC host (security group enforced)."
  elif printf '%s' "$outc" | grep -q 'code=000'; then
    pass "Backend :8000 did not complete a connection from another VPC host (closed)."
  else
    fail "Backend :8000 appears reachable from the Vault host — unexpected open path!"
    ((TESTS_FAILED++))
  fi
}

# --------------------------------------------------------------------------
# Cleanup (also runnable directly: ./deploy-test.sh cleanup)
# --------------------------------------------------------------------------
print_cleanup_banner() {
  local arn; arn="$(cat "$CERT_ARN_FILE" 2>/dev/null || true)"
  cat <<EOF

${BOLD}=============================== CLEANUP ===============================${RESET}
When you are done testing, tear everything down to stop billing:

  # Delete the stack (removes EC2, NAT, ALB, Cognito, Guardrail, VPC, etc.)
  aws cloudformation delete-stack --stack-name $STACK_NAME --region $REGION
  aws cloudformation wait stack-delete-complete --stack-name $STACK_NAME --region $REGION

  # Delete the imported test certificate (only AFTER the stack is gone, since
  # the ALB HTTPS listener references it):
  aws acm delete-certificate --certificate-arn ${arn:-<CERT_ARN>} --region $REGION

Or just run:  ${BOLD}./deploy-test.sh cleanup${RESET}
${BOLD}======================================================================${RESET}
EOF
}

do_cleanup() {
  hdr "Cleanup — deleting stack and certificate"
  info "Deleting stack $STACK_NAME ..."
  aws cloudformation delete-stack --stack-name "$STACK_NAME" --region "$REGION"
  info "Waiting for stack deletion to complete (the ALB must release the cert) ..."
  aws cloudformation wait stack-delete-complete --stack-name "$STACK_NAME" --region "$REGION" || \
    warn "Stack delete wait returned non-zero; check the console."

  local arn; arn="$(cat "$CERT_ARN_FILE" 2>/dev/null || true)"
  if [[ -n "$arn" ]]; then
    info "Deleting imported certificate $arn ..."
    if aws acm delete-certificate --certificate-arn "$arn" --region "$REGION" 2>/dev/null; then
      rm -f "$CERT_ARN_FILE"
      info "Certificate deleted."
    else
      warn "Could not delete cert automatically (still in use?). Retry once the stack is fully gone:"
      warn "  aws acm delete-certificate --certificate-arn $arn --region $REGION"
    fi
  else
    warn "No saved cert ARN ($CERT_ARN_FILE). If you imported one, delete it manually."
  fi
  info "Cleanup complete."
}

# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
main() {
  # Subcommand / flag handling
  case "${1:-}" in
    cleanup) do_cleanup; exit 0 ;;
    -y|--yes) ASSUME_YES=1 ;;
    -h|--help) grep -E '^#( |$)' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    "") : ;;
    *) errr "Unknown argument: $1 (try -h)"; exit 1 ;;
  esac

  preflight
  confirm_spend
  create_and_import_cert
  deploy_stack
  fetch_outputs

  # Bring instances Online in SSM before the SSM-based tests.
  [[ -n "$BACKEND_ID" && "$BACKEND_ID" != "None" ]] && wait_for_ssm "$BACKEND_ID" || true

  if [[ "$BOOTSTRAP_APP" == "1" ]]; then
    bootstrap_backend_app || warn "Bootstrap step reported a problem; continuing to tests."
  else
    info "BOOTSTRAP_APP is not set -> TEST B will FAIL unless the app is already running."
    info "Set BOOTSTRAP_APP=1 to install+start the app so TEST B can pass."
  fi

  hdr "Step 4/4 — Validation"
  test_alb_redirect
  test_backend_direct_302
  [[ -n "$VAULT_ID" && "$VAULT_ID" != "None" ]] && wait_for_ssm "$VAULT_ID" >/dev/null 2>&1 || true
  test_backend_closed_port

  hdr "Summary"
  if (( TESTS_FAILED == 0 )); then
    pass "All checks passed."
  else
    fail "$TESTS_FAILED check(s) failed — see details above."
  fi
  print_cleanup_banner
  # Non-zero exit if anything failed, so CI/automation can react.
  exit "$(( TESTS_FAILED > 0 ? 1 : 0 ))"
}

main "$@"
