# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The Backend reaches Bedrock only through the
Bedrock interface endpoint.

With EnforceBedrockSourceVpce=true (default) the inference-profile and guardrail
statements require aws:SourceVpce = the endpoint (a Ref, never a literal id), the
foundation-model statement is usable only through an inference profile, and the
endpoint carries a restrictive policy. With false, the same statements lose only
their Condition blocks and the endpoint gets the default policy. Both IdP modes.
"""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from deploy_test_support import REPO_ROOT, load_deploy, load_template
from test_identity_provider_template import render


IDP_MODES = ("cognito", "keycloak")


@pytest.fixture(scope="module")
def template():
    return load_template()


def _bedrock_statements(resources):
    for policy in resources["BackendRole"]["Properties"]["Policies"]:
        if policy["PolicyName"] == "bedrock-and-s3-access":
            return {st["Sid"]: st for st in policy["PolicyDocument"]["Statement"]
                    if st["Sid"].startswith("Bedrock")}
    raise AssertionError("bedrock-and-s3-access policy missing")


def _actions(statement):
    action = statement["Action"]
    return {action} if isinstance(action, str) else set(action)


def test_parameter_defaults_to_enforced(template):
    param = template["Parameters"]["EnforceBedrockSourceVpce"]
    assert param["Default"] == "true"
    assert param["AllowedValues"] == ["true", "false"]


@pytest.mark.parametrize("idp", IDP_MODES)
def test_enforced_profile_requires_the_endpoint_and_guardrail_is_scoped(template, idp):
    resources, _, _ = render(template, IdentityProvider=idp)
    sts = _bedrock_statements(resources)
    assert set(sts) == {"BedrockInferenceProfileViaVpcEndpoint",
                        "BedrockFoundationModelOnlyViaInferenceProfile",
                        "BedrockGuardrailOnThisStack"}

    profile = sts["BedrockInferenceProfileViaVpcEndpoint"]
    assert "inference-profile/*" in profile["Resource"]["Sub"]
    assert profile["Condition"] == {
        "StringEquals": {"aws:SourceVpce": {"Ref": "BedrockVpcEndpoint"}}}
    assert "bedrock:ApplyGuardrail" not in _actions(profile)

    guardrail = sts["BedrockGuardrailOnThisStack"]
    assert _actions(guardrail) == {"bedrock:ApplyGuardrail"}
    assert guardrail["Resource"] == {"GetAtt": "Guardrail.GuardrailArn"}
    # Converse authorizes ApplyGuardrail without aws:SourceVpce in the request
    # context, so a SourceVpce condition here denies every /chat.
    assert "Condition" not in guardrail


@pytest.mark.parametrize("idp", IDP_MODES)
def test_foundation_models_only_through_an_inference_profile(template, idp):
    resources, _, _ = render(template, IdentityProvider=idp)
    fm = _bedrock_statements(resources)["BedrockFoundationModelOnlyViaInferenceProfile"]
    assert fm["Resource"]["Sub"].endswith(":foundation-model/*")
    profile_arn = fm["Condition"]["StringLike"]["bedrock:InferenceProfileArn"]["Sub"]
    assert profile_arn == ("arn:${AWS::Partition}:bedrock:${AWS::Region}:"
                           "${AWS::AccountId}:inference-profile/*")
    assert "bedrock:ApplyGuardrail" not in _actions(fm)


@pytest.mark.parametrize("idp", IDP_MODES)
def test_no_unconditioned_bedrock_grant_when_enforced(template, idp):
    resources, _, _ = render(template, IdentityProvider=idp)
    for policy in resources["BackendRole"]["Properties"]["Policies"]:
        for st in policy["PolicyDocument"]["Statement"]:
            acts = _actions(st)
            if acts == {"bedrock:ApplyGuardrail"}:
                # Guardrail: scoped to this stack's guardrail only (see the template
                # comment on BedrockGuardrailOnThisStack for why it has no condition).
                assert st["Resource"] == {"GetAtt": "Guardrail.GuardrailArn"}, st["Sid"]
            elif any(a.startswith("bedrock:") for a in acts):
                assert st.get("Condition"), st["Sid"]


@pytest.mark.parametrize("idp", IDP_MODES)
def test_enforced_endpoint_policy_limits_account_and_resources(template, idp):
    resources, _, _ = render(template, IdentityProvider=idp)
    doc = resources["BedrockVpcEndpoint"]["Properties"]["PolicyDocument"]
    (st,) = doc["Statement"]
    assert st["Effect"] == "Allow"
    assert _actions(st) == {"bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream",
                            "bedrock:ApplyGuardrail"}
    assert st["Condition"] == {"StringEquals": {"aws:PrincipalAccount": {"Ref": "AWS::AccountId"}}}
    assert {"GetAtt": "Guardrail.GuardrailArn"} in st["Resource"]


@pytest.mark.parametrize("idp", IDP_MODES)
def test_fallback_restores_the_unconditioned_statement(template, idp):
    resources, _, _ = render(template, IdentityProvider=idp, EnforceBedrockSourceVpce="false")
    sts = _bedrock_statements(resources)
    assert len(sts) == 3
    # Only the Condition blocks drop out (the renderer leaves AWS::NoValue).
    for st in sts.values():
        assert st.get("Condition", {"Ref": "AWS::NoValue"}) == {"Ref": "AWS::NoValue"}
    assert "SourceVpce" not in json.dumps(resources["BackendRole"])
    # Property removed (the renderer leaves Fn::If's AWS::NoValue in place).
    assert resources["BedrockVpcEndpoint"]["Properties"].get(
        "PolicyDocument", {"Ref": "AWS::NoValue"}) == {"Ref": "AWS::NoValue"}


def test_endpoint_id_is_referenced_never_hard_coded():
    text = (REPO_ROOT / "infra" / "pii-firewall-stack.yaml"
            ).read_text(encoding="utf-8")
    assert not re.search(r"\bvpce-[0-9a-f]{8,}\b", text)
    assert "aws:SourceVpce: !Ref BedrockVpcEndpoint" in text


def test_the_stale_phase_1_comment_is_gone():
    text = (REPO_ROOT / "infra" / "pii-firewall-stack.yaml"
            ).read_text(encoding="utf-8")
    assert "intentionally OMITTED" not in text


def test_deploy_always_sends_the_parameter_and_has_a_fallback_flag():
    deploy = load_deploy()
    deploy.state["certificate_arn"] = "arn:aws:acm:eu-central-1:111122223333:certificate/x"

    def value(**extra):
        args = SimpleNamespace(environment="dev", identity_provider="cognito", **extra)
        params = {p["ParameterKey"]: p.get("ParameterValue")
                  for p in deploy._stack_parameters(args)}
        return params["EnforceBedrockSourceVpce"]

    assert value() == "true"
    assert value(no_bedrock_source_vpce=False) == "true"
    assert value(no_bedrock_source_vpce=True) == "false"
    assert deploy.build_parser().parse_args([]).no_bedrock_source_vpce is False
    assert deploy.build_parser().parse_args(
        ["--no-bedrock-source-vpce"]).no_bedrock_source_vpce is True
