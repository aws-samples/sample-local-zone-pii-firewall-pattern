"""Pins the Local Zone networking contract in ``infra/pii-firewall-stack.yaml``.

WHY THIS FILE EXISTS
--------------------
This template targets a Local Zone and nothing else, and four of its shapes are
forced by Local Zone limits that are invisible until CloudFormation rolls the stack
back twenty minutes into a deploy. Three of them already did:

  * NAT gateway support is per-Local-Zone and Istanbul does not have it, so outbound
    internet must be a NAT *instance* - on an instance type the zone actually offers,
    which excludes every burstable family.
  * "You cannot create VPC endpoints inside Local Zone subnets", so the Bedrock
    interface endpoint sits in a subnet in the parent Region AZ.
  * Elastic Load Balancing refuses to mix zone types and the two-subnet minimum is an
    Availability Zone rule, so the ALB is exactly one subnet.
  * A Local Zone ALB rejects ``authenticate-cognito`` outright, so no listener action
    may carry it and authentication belongs to the application.

Each is one line in the template and none is locally obvious - ``NatGatewayId``, a
subnet id in ``SubnetIds``, a second entry under ``Subnets``, an
``authenticate-cognito`` action all look perfectly reasonable in a diff. These tests
make the failure show up in the test run instead of in a rollback.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml


_TEMPLATE = Path(__file__).resolve().parents[2] / "infra" / "pii-firewall-stack.yaml"


class _CfnLoader(yaml.SafeLoader):
    """SafeLoader that tolerates CloudFormation's short-form intrinsic tags."""


def _tag(loader, suffix, node):
    """``!Ref X`` -> ``{'Ref': 'X'}``, so tests can assert what a property points AT."""
    if isinstance(node, yaml.ScalarNode):
        value = loader.construct_scalar(node)
    elif isinstance(node, yaml.SequenceNode):
        value = loader.construct_sequence(node, deep=True)
    else:
        value = loader.construct_mapping(node, deep=True)
    return {suffix: value}


_CfnLoader.add_multi_constructor("!", _tag)


@pytest.fixture(scope="module")
def template() -> dict:
    with _TEMPLATE.open() as handle:
        loader = _CfnLoader(handle)
        try:
            return loader.get_single_data()
        finally:
            loader.dispose()


@pytest.fixture(scope="module")
def resources(template) -> dict:
    return template["Resources"]


def _of_type(resources: dict, wanted: str) -> dict:
    return {n: b for n, b in resources.items() if b.get("Type") == wanted}


# --------------------------------------------------------------------------- #
# One target, no mode switch
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "token",
    ["DeploymentZoneType", "IsLocalZone", "IsRegionAz", "PublicSubnetB",
     "SecondaryAvailabilityZone", "NatGateway", "NatEIP"],
)
def test_no_availability_zone_mode_remains(token):
    """This template is Local-Zone-only: no availability-zone mode.

    A leftover mode condition would silently drop resources, so the tokens are
    checked as text, comments included.
    """
    assert token not in _TEMPLATE.read_text(encoding="utf-8")


def test_no_zone_mode_conditions_remain(template):
    """Every surviving condition is about the environment, the stack name, the
    identity provider or the Bedrock aws:SourceVpce switch, not about the zone."""
    assert set(template.get("Conditions", {})) == {
        "IsProd", "UseCognito", "UseKeycloak", "IsLegacyStackName",
        "EnforceBedrockSourceVpce"}


def test_the_template_has_no_cloudfront_resource_or_parameter(template):
    """No CloudFront resource, parameter, condition or output: the ALB is the entry
    point, and the origin-verify header has nothing to check."""
    assert not [n for n, r in template["Resources"].items()
                if r.get("Type", "").startswith("AWS::CloudFront::")]
    for section in ("Parameters", "Conditions", "Outputs"):
        names = [n for n in template.get(section, {}) if "cloudfront" in n.lower()]
        assert not names, (section, names)
    for name in ("OriginVerifySecret", "AlbOriginDomainName", "AppDomainName"):
        assert name not in template["Parameters"], name
    text = _TEMPLATE.read_text(encoding="utf-8").lower()
    assert "cloudfront" not in text
    assert "x-origin-verify" not in text


def test_alert_email_is_an_admin_setting_not_a_stack_parameter(template):
    """Recipients are managed in the admin console (SNS subscriptions made by the
    Backend), so the template must not create or parameterise any of them."""
    assert "AdminAlertEmail" not in _TEMPLATE.read_text(encoding="utf-8")
    assert "HasAdminAlertEmail" not in template.get("Conditions", {})
    assert not [n for n, r in template["Resources"].items()
                if r.get("Type") == "AWS::SNS::Subscription"], "no CFN email subscription"


# --------------------------------------------------------------------------- #
# Outbound internet: a NAT instance, never a gateway
# --------------------------------------------------------------------------- #
def test_there_is_no_nat_gateway(resources):
    """Istanbul has no NAT gateway; creating one fails the stack."""
    assert not _of_type(resources, "AWS::EC2::NatGateway")
    assert not _of_type(resources, "AWS::EC2::EIP")


def test_the_private_default_route_points_straight_at_the_nat_instance(resources):
    route = resources["PrivateDefaultRoute"]["Properties"]
    assert route["DestinationCidrBlock"] == "0.0.0.0/0"
    assert route["InstanceId"] == {"Ref": "NatInstance"}
    assert "NatGatewayId" not in route
    # A plain Ref, not an intrinsic a reader (or a scanner) has to resolve by hand.
    assert "If" not in repr(route)


def test_the_nat_instance_forwards_and_sits_in_the_public_subnet(resources):
    nat = resources["NatInstance"]["Properties"]
    # Without this an instance drops every packet not addressed to it, which is the
    # entire job.
    assert nat["SourceDestCheck"] is False
    assert nat["SubnetId"] == {"Ref": "PublicSubnetA"}
    assert "Condition" not in resources["NatInstance"]


def test_the_private_tiers_wait_for_working_outbound_internet(resources):
    """Their UserData begins with 'dnf update -y' under 'set -e'.

    The route Refs the NAT instance, which is not CREATE_COMPLETE until its
    CreationPolicy signal confirms forwarding works - so depending on the route is
    what makes the wait real.
    """
    assert "ResourceSignal" in resources["NatInstance"]["CreationPolicy"]
    for name in ("BackendInstance", "PIIDetectionInstance", "VaultInstance"):
        assert resources[name]["DependsOn"] == "PrivateDefaultRoute", name


def test_the_nat_instance_type_is_one_the_local_zone_offers(template):
    """The Istanbul Local Zone prices exactly 33 types: c7i, m7i and r7i only.

    t3.nano would be the obvious NAT sizing anywhere else and cannot be launched in
    this zone at all, so AllowedValues rejects it at parameter validation rather than
    failing a launch minutes into a deploy.
    """
    param = template["Parameters"]["NatInstanceType"]
    assert {t.split(".")[0] for t in param["AllowedValues"]} <= {"c7i", "m7i", "r7i"}
    assert param["Default"] in param["AllowedValues"]
    assert not [t for t in param["AllowedValues"] if t.startswith(("t3.", "t4g."))]


def test_the_nat_role_can_ship_its_own_logs(resources):
    """The NAT host runs no application, so its journal is the only record of why
    outbound traffic stopped - and it dies with the instance."""
    policies = repr(resources["NatRole"]["Properties"]["Policies"])
    assert "logs:PutLogEvents" in policies
    assert "ssmmessages:CreateControlChannel" in policies


# --------------------------------------------------------------------------- #
# Interface endpoints belong in the parent Region AZ
# --------------------------------------------------------------------------- #
def test_interface_endpoints_are_not_in_a_local_zone_subnet(resources):
    interface = {
        n: b for n, b in _of_type(resources, "AWS::EC2::VPCEndpoint").items()
        if b["Properties"].get("VpcEndpointType") == "Interface"
    }
    assert interface, "no interface endpoint left to check; update this test"
    for name, body in interface.items():
        assert body["Properties"]["SubnetIds"] == [{"Ref": "RegionEndpointSubnet"}], name


def test_gateway_endpoints_attach_to_a_route_table_not_a_subnet(resources):
    """Gateway endpoints are route entries, so the Local Zone limit never applies."""
    gateways = {
        n: b for n, b in _of_type(resources, "AWS::EC2::VPCEndpoint").items()
        if b["Properties"].get("VpcEndpointType") == "Gateway"
    }
    assert gateways
    for name, body in gateways.items():
        assert "SubnetIds" not in body["Properties"], name
        assert body["Properties"]["RouteTableIds"] == [{"Ref": "PrivateRouteTable"}], name


def test_the_endpoint_subnet_is_addressed_by_parent_zone_id(resources, template):
    props = resources["RegionEndpointSubnet"]["Properties"]
    # By zone ID, not name: AWS maps AZ names to physical zones differently in every
    # account, so a name here would silently land in the wrong place.
    assert props["AvailabilityZoneId"] == {"Ref": "ParentRegionAvailabilityZoneId"}
    assert "AvailabilityZone" not in props
    parent = template["Parameters"]["ParentRegionAvailabilityZoneId"]["Default"]
    assert parent != template["Parameters"]["AvailabilityZoneId"]["Default"]
    # A Local Zone id carries a location segment (euc1-ist1-az1); a Region AZ id does
    # not (euc1-az1).
    assert len(parent.split("-")) == 2, parent


def test_the_endpoint_subnet_has_no_route_to_the_internet(resources):
    routes = [
        b["Properties"] for b in _of_type(resources, "AWS::EC2::Route").values()
        if b["Properties"]["RouteTableId"] == {"Ref": "RegionEndpointRouteTable"}
    ]
    assert routes == [], "the endpoint subnet should have local routing only"


def test_the_parent_zone_id_parameter_rejects_a_local_zone_id(template):
    """euc1-ist1-az1 here would put the endpoints back in the Local Zone."""
    pattern = template["Parameters"]["ParentRegionAvailabilityZoneId"]["AllowedPattern"]
    assert re.match(pattern, "euc1-az1")
    assert not re.match(pattern, "euc1-ist1-az1")


@pytest.mark.parametrize("subnet", ["PublicSubnetA", "PrivateSubnetA"])
def test_compute_subnets_are_pinned_to_the_local_zone(resources, subnet):
    props = resources[subnet]["Properties"]
    assert props["AvailabilityZone"] == {"Ref": "AvailabilityZone"}
    assert "Condition" not in resources[subnet]


# --------------------------------------------------------------------------- #
# The ALB: one subnet, no Cognito action
# --------------------------------------------------------------------------- #
def test_the_alb_uses_exactly_one_local_zone_subnet(resources):
    """ELB rejects a load balancer that spans both an AZ and a Local Zone."""
    assert resources["ApplicationLoadBalancer"]["Properties"]["Subnets"] == [
        {"Ref": "PublicSubnetA"}
    ]


def test_cross_zone_load_balancing_is_stated_explicitly(resources):
    """An ALB has it permanently on; the target group is the only place to say so."""
    attrs = resources["BackendTargetGroup"]["Properties"]["TargetGroupAttributes"]
    assert {"Key": "load_balancing.cross_zone.enabled", "Value": "true"} in attrs


def test_no_listener_action_uses_authenticate_cognito(resources):
    """A Local Zone ALB rejects the action outright.

    Deploy #4 failed on exactly this: "The action type 'authenticate-cognito' is not
    valid with this Local Zone Application Load Balancer".
    """
    listeners = _of_type(resources, "AWS::ElasticLoadBalancingV2::Listener")
    rules = _of_type(resources, "AWS::ElasticLoadBalancingV2::ListenerRule")
    for name, body in {**listeners, **rules}.items():
        props = body["Properties"]
        actions = props.get("DefaultActions") or props.get("Actions")
        assert "authenticate-cognito" not in repr(actions), name


def test_the_listener_still_forwards_to_the_backend(resources):
    """The gate moved to the app; the path to the app must stay intact."""
    default = resources["HttpsListener"]["Properties"]["DefaultActions"]
    assert default == [
        {"Type": "forward", "TargetGroupArn": {"Ref": "BackendTargetGroup"}}
    ]


def test_the_app_layer_gate_is_armed_on_the_backend(resources):
    """With no ALB action, these variables ARE the authentication.

    backend/orchestrator/app.py enables its Cognito middleware only when all three
    are set, so a missing one silently turns the only remaining gate off.
    """
    user_data = repr(resources["BackendInstance"]["Properties"]["UserData"])
    for var in ("COGNITO_USER_POOL_ID=", "COGNITO_CLIENT_ID=", "COGNITO_DOMAIN="):
        assert var in user_data, f"{var} missing from the Backend env file"


# --------------------------------------------------------------------------- #
# Data residency
# --------------------------------------------------------------------------- #
def test_the_documents_bucket_stays_in_the_local_zone(resources):
    """Directory buckets are the only S3 form available in a Local Zone, and a Local
    Zone id requires SingleLocalZone - a mismatch fails the bucket create."""
    props = resources["DocumentsBucket"]["Properties"]
    assert props["DataRedundancy"] == "SingleLocalZone"
    assert props["LocationName"] == {"Ref": "AvailabilityZoneId"}
