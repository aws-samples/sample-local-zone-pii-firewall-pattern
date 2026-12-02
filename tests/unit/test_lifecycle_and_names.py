# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Plain lifecycle, SG descriptions, two stacks.

* The AMI pin is gone: every instance uses the stock AL2023 SSM parameter and
  deploy.py sends no PinnedAmiId.
* Every security-group rule and group description uses only the characters EC2
  accepts (the live Keycloak stack failed on an apostrophe).
* Physical names come from the stack name, except that the live ``pii-firewall``
  stack keeps today's names byte for byte.
* undeploy touches only its own stack: its own state file, its own VL instance (by
  tag), its own resources' deletion protection.
"""
from __future__ import annotations

import importlib.util
import json
import re
from types import SimpleNamespace

import pytest

from deploy_test_support import REPO_ROOT, load_deploy, load_template
from test_identity_provider_template import render

import stack_names


ACCOUNT = "111122223333"
AZ_ID = "euc1-ist1-az1"


@pytest.fixture(scope="module")
def template():
    return load_template()


@pytest.fixture
def deploy():
    return load_deploy("pii_fw_deploy_lifecycle")


@pytest.fixture
def undeploy():
    spec = importlib.util.spec_from_file_location("pii_fw_undeploy_lifecycle",
                                                  REPO_ROOT / "scripts" / "undeploy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# 1. No AMI pin
# --------------------------------------------------------------------------- #
def test_every_instance_uses_the_stock_al2023_parameter(template):
    assert "PinnedAmiId" not in template["Parameters"]
    assert "HasPinnedAmi" not in template["Conditions"]
    assert template["Parameters"]["LatestAmiId"]["Default"] == \
        "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
    instances = [r for r in template["Resources"].values() if r["Type"] == "AWS::EC2::Instance"]
    assert len(instances) == 5
    assert all(r["Properties"]["ImageId"] == {"Ref": "LatestAmiId"} for r in instances)


def test_deploy_sends_no_pinned_ami_and_has_no_refresh_flags(deploy):
    deploy.state["certificate_arn"] = "arn:aws:acm:eu-central-1:111122223333:certificate/x"
    args = SimpleNamespace(environment="dev", identity_provider="cognito")
    keys = {p["ParameterKey"] for p in deploy._stack_parameters(args)}
    assert "PinnedAmiId" not in keys and keys <= set(load_template()["Parameters"])
    for flag in ("--refresh-ami", "--yes-replace-stateful-hosts"):
        with pytest.raises(SystemExit):
            deploy.build_parser().parse_args([flag])
    src = (REPO_ROOT / "scripts" / "deploy.py").read_text(encoding="utf-8")
    assert "PinnedAmi" not in src and "pinned_ami" not in src


# --------------------------------------------------------------------------- #
# 3. Security-group descriptions
# --------------------------------------------------------------------------- #
_EC2_DESC = re.compile(r"^[a-zA-Z0-9. _\-:/()#,@\[\]+=&;{}!$*]*$")


@pytest.mark.parametrize("mode", [
    {"IdentityProvider": "cognito"}, {"IdentityProvider": "keycloak"},
])
def test_every_security_group_description_is_valid(template, mode):
    resources, _, _ = render(template, **mode)
    seen = 0
    for name, res in resources.items():
        props = res.get("Properties", {})
        found = []
        if res["Type"] in ("AWS::EC2::SecurityGroupIngress", "AWS::EC2::SecurityGroupEgress"):
            found.append(("Description", props.get("Description"), 256))
        if res["Type"] == "AWS::EC2::SecurityGroup":
            found.append(("GroupDescription", props.get("GroupDescription"), 256))
            for key in ("SecurityGroupIngress", "SecurityGroupEgress"):
                found += [(key, rule.get("Description"), 256) for rule in props.get(key, [])]
        for field, text, limit in found:
            seen += 1
            assert isinstance(text, str) and text, (name, field)
            assert len(text) < limit, (name, field, len(text))
            assert _EC2_DESC.match(text), (name, field, text)
    assert seen > 30


# --------------------------------------------------------------------------- #
# 4. Physical names
# --------------------------------------------------------------------------- #
# Today's names of the live stack (pii-firewall, dev): they must never change.
TODAY_DEV = {
    "DocumentsBucket": f"pii-firewall-docs-dev-{ACCOUNT}--{AZ_ID}--x-s3",
    "Guardrail": "pii-firewall-guardrail-dev",
    "CognitoUserPool": "pii-firewall-users-dev",
    "CognitoUserPoolTag": "pii-firewall-userpool-dev",
    "CognitoUserPoolDomain": f"pii-firewall-dev-{ACCOUNT}",
    "CognitoUserPoolClient": "pii-firewall-alb-dev",
    "CognitoM2MClient": "pii-firewall-m2m-dev",
    "ApplicationLoadBalancer": "pii-fw-alb-dev",
    "BackendTargetGroup": "pii-fw-backend-dev",
    "KeycloakTargetGroup": "pii-fw-keycloak-dev",
}
# Added for the live stack too: its deploy-artifacts directory bucket.
NEW_FOR_LIVE = {"ArtifactsBucket": f"pii-firewall-art-{ACCOUNT}--{AZ_ID}--x-s3"}

_NAME_PATHS = {
    "ArtifactsBucket": ("ArtifactsBucket", "BucketName"),
    "DocumentsBucket": ("DocumentsBucket", "BucketName"),
    "Guardrail": ("Guardrail", "Name"),
    "CognitoUserPool": ("CognitoUserPool", "UserPoolName"),
    "CognitoUserPoolTag": ("CognitoUserPool", "UserPoolTags", "Name"),
    "CognitoUserPoolDomain": ("CognitoUserPoolDomain", "Domain"),
    "CognitoUserPoolClient": ("CognitoUserPoolClient", "ClientName"),
    "CognitoM2MClient": ("CognitoM2MClient", "ClientName"),
    "ApplicationLoadBalancer": ("ApplicationLoadBalancer", "Name"),
    "BackendTargetGroup": ("BackendTargetGroup", "Name"),
    "KeycloakTargetGroup": ("KeycloakTargetGroup", "Name"),
}


def _sub(node, ctx):
    assert set(node) == {"Sub"} and isinstance(node["Sub"], str), node
    return re.sub(r"\$\{([^}]+)\}", lambda m: ctx[m.group(1)], node["Sub"])


def rendered_names(template, stack, env="dev", mode="cognito"):
    params = {"AWS::StackName": stack, "Environment": env, "IdentityProvider": mode}
    resources, _, _ = render(template, **params)
    ctx = {"AWS::StackName": stack, "AWS::AccountId": ACCOUNT, "Environment": env,
           "AvailabilityZoneId": AZ_ID}
    out = {}
    for key, (res, *path) in _NAME_PATHS.items():
        if res not in resources:
            continue
        node = resources[res]["Properties"]
        for part in path:
            node = node[part]
        out[key] = _sub(node, ctx)
    return out


def test_the_live_stack_keeps_todays_names_byte_for_byte(template):
    names = rendered_names(template, "pii-firewall")
    names.update(rendered_names(template, "pii-firewall", mode="keycloak"))
    assert names == {**TODAY_DEV, **NEW_FOR_LIVE}
    assert stack_names.physical_names("pii-firewall", "dev", ACCOUNT) == {
        **TODAY_DEV, **NEW_FOR_LIVE}


def test_a_second_stack_gets_its_own_names(template):
    kc = rendered_names(template, "pii-firewall-kc")
    kc.update(rendered_names(template, "pii-firewall-kc", mode="keycloak"))
    assert kc == {
        "DocumentsBucket": f"pii-firewall-kc-docs-{ACCOUNT}--{AZ_ID}--x-s3",
        "Guardrail": "pii-firewall-kc-guardrail",
        "CognitoUserPool": "pii-firewall-kc-users",
        "CognitoUserPoolTag": "pii-firewall-kc-userpool",
        "CognitoUserPoolDomain": f"pii-firewall-kc-{ACCOUNT}",
        "CognitoUserPoolClient": "pii-firewall-kc-alb",
        "CognitoM2MClient": "pii-firewall-kc-m2m",
        "ApplicationLoadBalancer": "pii-firewall-kc-alb",
        "BackendTargetGroup": "pii-firewall-kc-backend",
        "KeycloakTargetGroup": "pii-firewall-kc-keycloak",
        "ArtifactsBucket": f"pii-firewall-kc-art-{ACCOUNT}--{AZ_ID}--x-s3",
    }
    assert not set(kc.values()) & set({**TODAY_DEV, **NEW_FOR_LIVE}.values())


@pytest.mark.parametrize("stack", ["pii-firewall", "pii-firewall-kc", "a", "p" * 23,
                                   "pii-firewall-test", "x1-y2-z3"])
@pytest.mark.parametrize("env", ["dev", "prod"])
def test_the_python_mirror_matches_the_template(template, stack, env):
    names = rendered_names(template, stack, env)
    names.update(rendered_names(template, stack, env, mode="keycloak"))
    assert names == stack_names.physical_names(stack, env, ACCOUNT, AZ_ID)


def test_the_longest_allowed_stack_name_fits_every_limit(template):
    longest = "k" + "x" * (stack_names.MAX_STACK_NAME_LEN - 1)
    stack_names.validate_stack_name(longest)
    names = rendered_names(template, longest, "prod")
    names.update(rendered_names(template, longest, "prod", mode="keycloak"))
    for key in ("ApplicationLoadBalancer", "BackendTargetGroup", "KeycloakTargetGroup"):
        assert len(names[key]) <= 32 and re.fullmatch(r"[a-z0-9-]+", names[key]), key
        assert not names[key].startswith("-") and not names[key].endswith("-")
    for key in ("DocumentsBucket", "ArtifactsBucket"):
        bucket = names[key]
        assert len(bucket) <= 63 and re.fullmatch(r"[a-z0-9-]+--[a-z0-9-]+--x-s3", bucket)
        assert bucket.count("--") == 2
    domain = names["CognitoUserPoolDomain"]
    assert len(domain) <= 63 and not re.search("aws|amazon|cognito", domain)
    assert len(names["Guardrail"]) <= 50
    with pytest.raises(stack_names.StackNameError, match="at most 23"):
        stack_names.validate_stack_name(longest + "x")


@pytest.mark.parametrize("bad", ["Pii-firewall", "pii--fw", "pii-fw-", "1pii", "pii_fw",
                                 "my-aws-stack", "cognito-test", "amazon1",
                                 "internal-x"])
def test_stack_names_that_cannot_make_valid_names_are_refused(bad):
    with pytest.raises(stack_names.StackNameError):
        stack_names.validate_stack_name(bad)


def test_deploy_refuses_an_invalid_stack_name_before_any_aws_call(deploy, monkeypatch):
    calls = []
    monkeypatch.setattr(deploy.boto3, "Session", lambda **kw: calls.append(kw))
    assert deploy.main(["--stack-name", "Bad_Name", "-y"]) == 2
    assert calls == []


def test_state_files_are_per_stack(deploy, undeploy, monkeypatch):
    monkeypatch.delenv("PII_FW_STATE_FILE", raising=False)
    for module in (deploy, undeploy):
        assert module.state_file_for("pii-firewall").name == "deployment.json"
        assert module.state_file_for("pii-firewall-kc").name == "deployment-pii-firewall-kc.json"
    monkeypatch.setenv("PII_FW_STATE_FILE", "/x/explicit.json")
    assert str(deploy.state_file_for("pii-firewall-kc")) == "/x/explicit.json"


# --------------------------------------------------------------------------- #
# 4. The Gemma-VL instance belongs to exactly one stack
# --------------------------------------------------------------------------- #
LIVE_VL = {"InstanceId": "i-0e6366b3934733e20", "State": {"Name": "running"},
           "Tags": [{"Key": "Name", "Value": "pii-firewall-vl-model-dev"}]}
KC_VL = {"InstanceId": "i-0kcvl", "State": {"Name": "running"},
         "Tags": [{"Key": "Name", "Value": "pii-firewall-kc-vl-model"},
                  {"Key": "pii-firewall-stack", "Value": "pii-firewall-kc"}]}


class _Ec2:
    def __init__(self, *instances):
        self.instances = list(instances)
        self.tagged = []

    @staticmethod
    def _tags(inst):
        return {t["Key"]: t["Value"] for t in inst.get("Tags", [])}

    def describe_instances(self, InstanceIds=None, Filters=None):
        found = self.instances
        if InstanceIds is not None:
            found = [i for i in found if i["InstanceId"] in InstanceIds]
        for flt in Filters or []:
            if flt["Name"].startswith("tag:"):
                key = flt["Name"][4:]
                found = [i for i in found if self._tags(i).get(key) in flt["Values"]]
            elif flt["Name"] == "instance-state-name":
                found = [i for i in found if i["State"]["Name"] in flt["Values"]]
        return {"Reservations": [{"Instances": found}] if found else []}

    def create_tags(self, Resources, Tags):
        self.tagged.append((Resources, Tags))
        for inst in self.instances:
            if inst["InstanceId"] in Resources:
                inst.setdefault("Tags", []).extend(Tags)


def _session(ec2):
    return SimpleNamespace(client=lambda name: ec2)


def _deploy_args(stack, vl_id=None):
    return SimpleNamespace(stack_name=stack, environment="dev", vl_instance_id=vl_id,
                           vl_instance_name=stack_names.vl_instance_name(stack, "dev"))


def test_deploy_for_the_kc_stack_never_picks_the_live_vl_instance(deploy):
    ec2 = _Ec2(dict(LIVE_VL))
    assert deploy.discover_vl_instance(_session(ec2), _deploy_args("pii-firewall-kc")) is None
    ec2 = _Ec2(dict(LIVE_VL), KC_VL)
    assert deploy.discover_vl_instance(_session(ec2), _deploy_args("pii-firewall-kc")) == "i-0kcvl"
    assert ec2.tagged == []


def test_deploy_for_the_live_stack_adopts_its_untagged_vl_instance(deploy):
    live = json.loads(json.dumps(LIVE_VL))
    ec2 = _Ec2(live, KC_VL)
    assert deploy.discover_vl_instance(_session(ec2), _deploy_args("pii-firewall")) == live["InstanceId"]
    assert ec2.tagged == [([live["InstanceId"]],
                           [{"Key": "pii-firewall-stack", "Value": "pii-firewall"}])]


def test_an_explicit_vl_id_of_another_stack_is_refused(deploy):
    ec2 = _Ec2(KC_VL)
    with pytest.raises(deploy.StepError, match="belongs to stack 'pii-firewall-kc'"):
        deploy.discover_vl_instance(_session(ec2), _deploy_args("pii-firewall", "i-0kcvl"))


def test_a_launched_vl_instance_is_tagged_with_its_stack():
    src = (REPO_ROOT / "scripts" / "deploy.py").read_text(encoding="utf-8")
    launch = src[src.index("def launch_vl_instance("):src.index("def deploy_gemma_model(")]
    assert '{"Key": stack_names.STACK_TAG, "Value": args.stack_name}' in launch


def _undeploy_args(**kw):
    base = dict(vl_instance_id=None, vl_instance_name=None)
    return SimpleNamespace(**{**base, **kw})


def test_undeploying_the_kc_stack_cannot_select_the_live_vl_instance(undeploy):
    ec2 = _Ec2(json.loads(json.dumps(LIVE_VL)))
    st = {"stack_name": "pii-firewall-kc", "environment": "dev",
          # Even a state file, a name or an explicit id pointing at the live instance:
          "vl_instance_id": LIVE_VL["InstanceId"]}
    for args in (_undeploy_args(), _undeploy_args(vl_instance_id=LIVE_VL["InstanceId"]),
                 _undeploy_args(vl_instance_name="pii-firewall-vl-model-dev")):
        assert undeploy.resolve_vl_instance(_session(ec2), dict(st), args) is None
    # ...and with prod as the environment, the old default-name rule cannot match either.
    st["environment"] = "prod"
    assert undeploy.resolve_vl_instance(_session(ec2), st, _undeploy_args()) is None


def test_undeploy_finds_its_own_vl_instances(undeploy):
    ec2 = _Ec2(json.loads(json.dumps(LIVE_VL)), KC_VL)
    kc = {"stack_name": "pii-firewall-kc", "environment": "prod"}
    assert undeploy.resolve_vl_instance(_session(ec2), kc, _undeploy_args()) == "i-0kcvl"
    live = {"stack_name": "pii-firewall", "environment": "dev"}
    assert undeploy.resolve_vl_instance(_session(ec2), live, _undeploy_args()) == \
        LIVE_VL["InstanceId"]


def test_undeploy_ignores_another_stacks_state_file(undeploy, tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"stack_name": "pii-firewall", "vl_instance_id": "i-live",
                                "documents_bucket": "pii-firewall-docs-dev-x--y--x-s3"}))
    monkeypatch.setattr(undeploy, "STATE_FILE", path)
    st = undeploy.load_state(SimpleNamespace(stack_name="pii-firewall-kc", region="eu-central-1",
                                             no_state_file=False))
    assert st["stack_name"] == "pii-firewall-kc"
    assert st["vl_instance_id"] is None and st["documents_bucket"] is None


# --------------------------------------------------------------------------- #
# 4. undeploy turns off its own stack's deletion protections
# --------------------------------------------------------------------------- #
class _Cfn:
    def __init__(self, resources):
        self.resources = resources

    def get_paginator(self, name):
        assert name == "list_stack_resources"
        pages = [{"StackResourceSummaries": self.resources}]
        return SimpleNamespace(paginate=lambda StackName: iter(pages))


class _ProtectedEc2:
    def __init__(self):
        self.modified = []

    def describe_instance_attribute(self, InstanceId, Attribute):
        return {"DisableApiTermination": {"Value": InstanceId != "i-unprotected"}}

    def modify_instance_attribute(self, InstanceId, DisableApiTermination):
        self.modified.append((InstanceId, DisableApiTermination))


class _Elb:
    def __init__(self):
        self.modified = []

    def describe_load_balancer_attributes(self, LoadBalancerArn):
        return {"Attributes": [{"Key": "deletion_protection.enabled", "Value": "true"}]}

    def modify_load_balancer_attributes(self, LoadBalancerArn, Attributes):
        self.modified.append((LoadBalancerArn, Attributes))


class _Idp:
    def __init__(self):
        self.updated = []

    def describe_user_pool(self, UserPoolId):
        return {"UserPool": {"Id": UserPoolId, "DeletionProtection": "ACTIVE",
                             "AdminCreateUserConfig": {"AllowAdminCreateUserOnly": True},
                             "Policies": {"PasswordPolicy": {"MinimumLength": 12}},
                             "Arn": "arn:aws:cognito-idp:eu-central-1:1:userpool/x"}}

    def update_user_pool(self, **kwargs):
        self.updated.append(kwargs)


def test_undeploy_turns_off_prod_protections_on_its_own_resources(undeploy, capsys):
    resources = [
        {"ResourceType": "AWS::EC2::Instance", "PhysicalResourceId": "i-vault",
         "LogicalResourceId": "VaultInstance", "ResourceStatus": "CREATE_COMPLETE"},
        {"ResourceType": "AWS::EC2::Instance", "PhysicalResourceId": "i-unprotected",
         "LogicalResourceId": "NatInstance", "ResourceStatus": "CREATE_COMPLETE"},
        {"ResourceType": "AWS::ElasticLoadBalancingV2::LoadBalancer",
         "PhysicalResourceId": "arn:alb/kc", "LogicalResourceId": "ApplicationLoadBalancer",
         "ResourceStatus": "CREATE_COMPLETE"},
        {"ResourceType": "AWS::Cognito::UserPool", "PhysicalResourceId": "eu-central-1_KC",
         "LogicalResourceId": "CognitoUserPool", "ResourceStatus": "CREATE_COMPLETE"},
    ]
    ec2, elb, idp = _ProtectedEc2(), _Elb(), _Idp()
    clients = {"cloudformation": _Cfn(resources), "ec2": ec2, "elbv2": elb, "cognito-idp": idp}
    done = undeploy.disable_deletion_protection(
        SimpleNamespace(client=lambda name: clients[name]), "pii-firewall-kc")
    assert ec2.modified == [("i-vault", {"Value": False})]
    assert elb.modified == [("arn:alb/kc", [{"Key": "deletion_protection.enabled",
                                             "Value": "false"}])]
    (update,) = idp.updated
    assert update["UserPoolId"] == "eu-central-1_KC" and update["DeletionProtection"] == "INACTIVE"
    # The pool's own settings go back unchanged (UpdateUserPool resets the rest).
    assert update["AdminCreateUserConfig"] == {"AllowAdminCreateUserOnly": True}
    assert "Arn" not in update and "Id" not in update
    out = capsys.readouterr().out
    assert len(done) == 3 and all(line in out for line in done)


def test_undeploy_runs_the_protection_step_after_confirming_and_before_the_delete():
    src = (REPO_ROOT / "scripts" / "undeploy.py").read_text(encoding="utf-8")
    main = src[src.index("def main("):]
    assert main.index("confirm(args, st)") < main.index("disable_deletion_protection(") \
        < main.index("delete_stack(session")


def test_undeploy_never_deletes_a_shared_artifacts_bucket_it_did_not_create():
    src = (REPO_ROOT / "scripts" / "undeploy.py").read_text(encoding="utf-8")
    step = src[src.index("def remove_template_bucket"):src.index("def run_inventory")]
    assert 'st.get("template_bucket_created")' in step
    assert "_tagged_for_stack(s3, bucket, st[\"stack_name\"])" in step
    assert "args.no_state_file" not in step
    # Only this stack's prefix is removed unconditionally; the bucket also needs to
    # be empty of every other stack's objects.
    assert 'delete_prefix(s3, bucket, f"{st[\'stack_name\']}/")' in step
    assert "still holds other stacks' objects" in step
