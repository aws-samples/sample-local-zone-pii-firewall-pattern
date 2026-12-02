# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Stack-scoped names shared by scripts/deploy.py and scripts/undeploy.py.

Two stacks can live in one account and one Environment (for example the live
``pii-firewall`` stack and a ``pii-firewall-kc`` Keycloak test stack), so every
physical name is derived from the STACK NAME. The live stack is the exception: for
the stack name ``pii-firewall`` every name is built from Environment instead, so its
ALB URL, user pool and Cognito domain never change. The template implements the same rule with the condition
``IsLegacyStackName``; :func:`physical_names` mirrors it and the unit tests keep the
two in step.

The Gemma-VL instance is launched by deploy.py, not by CloudFormation. It is tagged
``pii-firewall-stack=<stack name>`` at launch and found by that tag only, so
undeploying one stack can never select another stack's instance. The live stack's
VL instance predates the tag; it is adopted by its old Name tag, and only for the
stack name ``pii-firewall``.
"""
from __future__ import annotations

import re
from typing import Dict, Mapping

LEGACY_STACK_NAME = "pii-firewall"
# "<stack>-keycloak" is the longest derived ELB name and ELB names are <= 32 chars.
MAX_STACK_NAME_LEN = 23
STACK_TAG = "pii-firewall-stack"
DEFAULT_AZ_ID = "euc1-ist1-az1"

_STACK_RE = re.compile(r"^[a-z][a-z0-9]*(-[a-z0-9]+)*$")
# A Cognito domain prefix may not contain these words.
_FORBIDDEN_WORDS = ("aws", "amazon", "cognito")
_ELB_MAX = 32
_BUCKET_MAX = 63
_COGNITO_DOMAIN_MAX = 63
_GUARDRAIL_MAX = 50
_STATE_SAFE_RE = re.compile(r"^[a-z0-9-]+$")


class StackNameError(ValueError):
    """The stack name cannot produce valid physical names."""


def is_legacy(stack_name: str) -> bool:
    return stack_name == LEGACY_STACK_NAME


def physical_names(stack_name: str, environment: str, account_id: str,
                   az_id: str = DEFAULT_AZ_ID) -> Dict[str, str]:
    """Every name the template gives a resource, for this stack (mirrors the
    template's IsLegacyStackName branches)."""
    names = _physical_names(stack_name, environment, account_id, az_id)
    # The deploy-artifacts directory bucket is newer than the live stack's names, so
    # every stack, the live one included, derives it from the stack name.
    names["ArtifactsBucket"] = artifacts_bucket_name(stack_name, account_id, az_id)
    return names


def artifacts_bucket_name(stack_name: str, account_id: str,
                          az_id: str = DEFAULT_AZ_ID) -> str:
    """The stack's deploy-artifacts S3 directory bucket in the Local Zone."""
    return f"{stack_name}-art-{account_id}--{az_id}--x-s3"


def _physical_names(stack_name: str, environment: str, account_id: str,
                    az_id: str) -> Dict[str, str]:
    if is_legacy(stack_name):
        return {
            "DocumentsBucket": f"pii-firewall-docs-{environment}-{account_id}--{az_id}--x-s3",
            "Guardrail": f"pii-firewall-guardrail-{environment}",
            "CognitoUserPool": f"pii-firewall-users-{environment}",
            "CognitoUserPoolTag": f"pii-firewall-userpool-{environment}",
            "CognitoUserPoolDomain": f"pii-firewall-{environment}-{account_id}",
            "CognitoUserPoolClient": f"pii-firewall-alb-{environment}",
            "CognitoM2MClient": f"pii-firewall-m2m-{environment}",
            "ApplicationLoadBalancer": f"pii-fw-alb-{environment}",
            "BackendTargetGroup": f"pii-fw-backend-{environment}",
            "KeycloakTargetGroup": f"pii-fw-keycloak-{environment}",
        }
    s = stack_name
    return {
        "DocumentsBucket": f"{s}-docs-{account_id}--{az_id}--x-s3",
        "Guardrail": f"{s}-guardrail",
        "CognitoUserPool": f"{s}-users",
        "CognitoUserPoolTag": f"{s}-userpool",
        "CognitoUserPoolDomain": f"{s}-{account_id}",
        "CognitoUserPoolClient": f"{s}-alb",
        "CognitoM2MClient": f"{s}-m2m",
        "ApplicationLoadBalancer": f"{s}-alb",
        "BackendTargetGroup": f"{s}-backend",
        "KeycloakTargetGroup": f"{s}-keycloak",
    }


def validate_stack_name(stack_name: str, az_id: str = DEFAULT_AZ_ID) -> None:
    """Raise :class:`StackNameError` unless every derived name is valid.

    Rules: lowercase letters, digits and single hyphens, starting with a letter
    (S3 directory buckets and Cognito domains are lowercase-only; ``--`` is the
    directory-bucket separator); at most 23 characters; no "aws", "amazon" or
    "cognito" (Cognito domain rule); not starting with "internal-" (ELB rule).
    """
    if is_legacy(stack_name):
        return
    if not _STACK_RE.match(stack_name or ""):
        raise StackNameError(
            f"stack name {stack_name!r}: use lowercase letters, digits and single "
            "hyphens, starting with a letter (it becomes part of S3, ELB and Cognito "
            "names).")
    if len(stack_name) > MAX_STACK_NAME_LEN:
        raise StackNameError(
            f"stack name {stack_name!r} is {len(stack_name)} characters; at most "
            f"{MAX_STACK_NAME_LEN} (the target group '<stack>-keycloak' must fit in "
            f"{_ELB_MAX}).")
    for word in _FORBIDDEN_WORDS:
        if word in stack_name:
            raise StackNameError(
                f"stack name {stack_name!r} contains {word!r}, which a Cognito domain "
                "prefix may not contain.")
    if stack_name.startswith("internal-"):
        raise StackNameError("a load balancer name may not start with 'internal-'.")
    names = physical_names(stack_name, "prod", "123456789012", az_id)
    limits = {"ApplicationLoadBalancer": _ELB_MAX, "BackendTargetGroup": _ELB_MAX,
              "KeycloakTargetGroup": _ELB_MAX, "DocumentsBucket": _BUCKET_MAX,
              "ArtifactsBucket": _BUCKET_MAX,
              "CognitoUserPoolDomain": _COGNITO_DOMAIN_MAX, "Guardrail": _GUARDRAIL_MAX}
    for key, limit in limits.items():
        if len(names[key]) > limit:
            raise StackNameError(f"stack name {stack_name!r} makes the {key} name "
                                 f"{len(names[key])} characters (limit {limit}).")


def vl_instance_name(stack_name: str, environment: str) -> str:
    """Name tag of the stack's Gemma-VL instance (the legacy name for pii-firewall)."""
    if is_legacy(stack_name):
        return f"pii-firewall-vl-model-{environment}"
    return f"{stack_name}-vl-model"


def owns_vl_instance(tags: Mapping[str, str], stack_name: str, environment: str) -> bool:
    """True only if this instance belongs to ``stack_name``.

    The stack tag decides. An instance WITHOUT the tag belongs to nobody, except
    the live stack's pre-tag instance: untagged, named
    ``pii-firewall-vl-model-<env>``, and only when ``stack_name`` is the legacy name.
    """
    owner = tags.get(STACK_TAG)
    if owner is not None:
        return owner == stack_name
    return (is_legacy(stack_name)
            and tags.get("Name") == vl_instance_name(stack_name, environment))


def state_file_name(stack_name: str) -> str:
    """Per-stack state file name under ~/.pii-firewall (legacy: deployment.json)."""
    if is_legacy(stack_name):
        return "deployment.json"
    safe = stack_name if _STATE_SAFE_RE.match(stack_name or "") else "invalid"
    return f"deployment-{safe}.json"
