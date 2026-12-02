#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# =============================================================================
# verify-clean.sh - list everything that remains of a PII Firewall stack.
#
#   scripts/verify-clean.sh <stack-name> [--profile p] [--region r]
#        [--environment dev|prod] [--template-bucket b] [--identity-provider m]
#
# Runs scripts/inventory.py, the same inventory scripts/undeploy.py runs as its
# last step: the stack, its instances (the Gemma-VL host by its stack tag),
# unattached volumes, security groups, the VPC and its endpoints, Elastic IPs, the
# ALB and target groups, ACM certificates imported by deploy.py, the documents
# and artifacts directory buckets, the template bucket and objects, the Cognito user pool, the
# guardrail, the SNS topic, the local state file and the Keycloak host and target
# group. Both identity-provider modes are always checked.
#
# Prints one LEFTOVER line per item; exits 0 when nothing remains, 1 otherwise,
# 2 for a usage problem.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly SCRIPT_DIR

if [[ $# -lt 1 || "$1" == -h || "$1" == --help ]]; then
  sed -n '7,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  [[ $# -ge 1 ]] && exit 0
  exit 2
fi
STACK="$1"; shift
ARGS=(--stack-name "$STACK")
[[ -n "${AWS_PROFILE:-}" ]] && ARGS+=(--profile "$AWS_PROFILE")
exec python3 "$SCRIPT_DIR/inventory.py" "${ARGS[@]}" "$@"
