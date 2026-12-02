# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""scripts/inventory.py (verify-clean.sh, undeploy.py step 8) finds every leftover.

Fake describe calls return one resource of each kind; the inventory must report
each kind, nothing for an empty account, and ``unverified`` for a kind it could not
check. Resources of another stack are never reported.
"""
from __future__ import annotations

import io

import pytest
from botocore.exceptions import ClientError

from deploy_test_support import REPO_ROOT

import inventory
import stack_names


STACK = "pii-fw-e2e"
ACCOUNT = "111122223333"
NAMES = stack_names.physical_names(STACK, "dev", ACCOUNT)
CFN_TAG = {"Key": "aws:cloudformation:stack-name", "Value": STACK}


def _err(code):
    return ClientError({"Error": {"Code": code, "Message": code}}, "Op")


class _Pages:
    def __init__(self, pages):
        self.pages = pages

    def paginate(self, **_):
        return self.pages


class FakeAws:
    """Every client the inventory uses. ``full`` puts one leftover of each kind."""

    def __init__(self, full: bool, deny: str = ""):
        self.full = full
        self.deny = deny

    def client(self, name):
        if name == self.deny:
            return _Denied()
        return {"cloudformation": _Cfn, "ec2": _Ec2, "elbv2": _Elb, "acm": _Acm, "s3": _S3,
                "cognito-idp": _Idp, "bedrock": _Bedrock, "sns": _Sns}[name](self.full)


class _Denied:
    def __getattr__(self, name):
        def fail(*a, **k):
            raise _err("AccessDenied")
        return fail


class _Base:
    def __init__(self, full):
        self.full = full


class _Cfn(_Base):
    def describe_stacks(self, StackName):
        if not self.full:
            raise _err("ValidationError: Stack with id x does not exist")
        return {"Stacks": [{"StackName": StackName, "StackStatus": "DELETE_FAILED"}]}


class _Ec2(_Base):
    def describe_instances(self, Filters):
        if not self.full:
            return {"Reservations": []}
        tag = Filters[0]["Name"]
        if tag == "tag:aws:cloudformation:stack-name":
            tags = [CFN_TAG, {"Key": "Name", "Value": "backend"}]
            iid = "i-0aaaaaaaaaaaaaaa1"
        elif tag == f"tag:{stack_names.STACK_TAG}":
            tags = [{"Key": stack_names.STACK_TAG, "Value": STACK}]
            iid = "i-0bbbbbbbbbbbbbbb2"
        else:
            return {"Reservations": []}
        other = {"InstanceId": "i-0other", "State": {"Name": "running"},
                 "Tags": [{"Key": stack_names.STACK_TAG, "Value": "another-stack"}]}
        return {"Reservations": [{"Instances": [
            {"InstanceId": iid, "State": {"Name": "stopped"}, "Tags": tags}, other]}]}

    def describe_volumes(self, Filters):
        return {"Volumes": [{"VolumeId": "vol-0abc", "State": "available"}] if self.full else []}

    def describe_vpcs(self, Filters):
        return {"Vpcs": [{"VpcId": "vpc-0abc"}] if self.full else []}

    def describe_security_groups(self, Filters):
        return {"SecurityGroups": [{"GroupId": "sg-0abc", "GroupName": "backend"}]
                if self.full else []}

    def describe_vpc_endpoints(self, Filters):
        if not self.full:
            return {"VpcEndpoints": []}
        return {"VpcEndpoints": [
            {"VpcEndpointId": "vpce-0abc", "ServiceName": "bedrock-runtime", "State": "available"},
            {"VpcEndpointId": "vpce-0gone", "ServiceName": "s3", "State": "deleted"}]}

    def describe_addresses(self, Filters):
        return {"Addresses": [{"AllocationId": "eipalloc-0abc", "PublicIp": "203.0.113.9"}]
                if self.full else []}


class _Elb(_Base):
    def describe_load_balancers(self, Names):
        if not self.full:
            raise _err("LoadBalancerNotFound")
        return {"LoadBalancers": [{"LoadBalancerName": Names[0], "LoadBalancerArn": "arn:lb"}]}

    def describe_target_groups(self, Names):
        if not self.full or Names[0] != NAMES["KeycloakTargetGroup"]:
            raise _err("TargetGroupNotFound")
        return {"TargetGroups": [{"TargetGroupName": Names[0]}]}


class _Acm(_Base):
    def describe_certificate(self, CertificateArn):
        if not self.full:
            raise _err("ResourceNotFoundException")
        return {}

    def get_paginator(self, name):
        certs = [{"CertificateArn": "arn:acm:tagged"}, {"CertificateArn": "arn:acm:other"}]
        return _Pages([{"CertificateSummaryList": certs if self.full else []}])

    def list_tags_for_certificate(self, CertificateArn):
        value = STACK if CertificateArn == "arn:acm:tagged" else "another-stack"
        return {"Tags": [{"Key": stack_names.STACK_TAG, "Value": value}]}


class _S3(_Base):
    def get_paginator(self, name):
        assert name == "list_directory_buckets"
        buckets = [{"Name": NAMES["DocumentsBucket"]}, {"Name": NAMES["ArtifactsBucket"]},
                   {"Name": "other--x-s3"}]
        return _Pages([{"Buckets": buckets if self.full else []}])

    def list_objects_v2(self, Bucket, Prefix, MaxKeys):
        assert Prefix == f"{STACK}/"
        assert Bucket == f"pii-firewall-cfn-artifacts-{ACCOUNT}-eu-central-1"
        if not self.full:
            raise _err("NoSuchBucket")
        return {"KeyCount": 1, "Contents": [{}]}

    def get_bucket_tagging(self, Bucket):
        return {"TagSet": [{"Key": stack_names.STACK_TAG, "Value": STACK}]}


class _Idp(_Base):
    def list_user_pools(self, MaxResults, NextToken=None):
        pools = [{"Id": "eu-central-1_abc", "Name": NAMES["CognitoUserPool"]},
                 {"Id": "eu-central-1_def", "Name": "another-stack-users"}]
        return {"UserPools": pools if self.full else []}


class _Bedrock(_Base):
    def list_guardrails(self, nextToken=None):
        return {"guardrails": [{"id": "gr1", "name": NAMES["Guardrail"]}] if self.full else []}


class _Sns(_Base):
    def get_paginator(self, name):
        topics = [{"TopicArn": f"arn:aws:sns:eu-central-1:{ACCOUNT}:{STACK}-AdminAlertTopic-XYZ"},
                  {"TopicArn": f"arn:aws:sns:eu-central-1:{ACCOUNT}:other-AdminAlertTopic-Q"}]
        return _Pages([{"Topics": topics if self.full else []}])


def _run(session, tmp_path, with_state=False):
    state = tmp_path / "deployment-pii-fw-e2e.json"
    if with_state:
        state.write_text("{}")
    return inventory.Inventory(session, STACK, region="eu-central-1", account_id=ACCOUNT,
                               certificate_arns=["arn:acm:recorded"], state_file=state).run()


def test_each_resource_kind_is_reported(tmp_path):
    found = _run(FakeAws(full=True), tmp_path, with_state=True)
    kinds = {f.kind for f in found}
    assert kinds == {"stack", "instance", "volume", "vpc", "security-group", "vpc-endpoint",
                     "elastic-ip", "load-balancer", "target-group", "acm-certificate",
                     "documents-bucket", "artifacts-bucket", "template-objects",
                     "template-bucket", "cognito-user-pool", "guardrail",
                     "sns-topic", "state-file"}
    ids = {f.ident for f in found}
    # The Gemma-VL host is found by its stack tag, the rest by the CloudFormation tag.
    assert {"i-0aaaaaaaaaaaaaaa1", "i-0bbbbbbbbbbbbbbb2"} <= ids
    assert "i-0other" not in ids and "arn:acm:other" not in ids
    assert "vpce-0gone" not in ids
    assert {"arn:acm:recorded", "arn:acm:tagged"} <= ids
    assert f"s3://pii-firewall-cfn-artifacts-{ACCOUNT}-eu-central-1/{STACK}/" in ids
    assert NAMES["ArtifactsBucket"] in ids and NAMES["DocumentsBucket"] in ids
    assert f"pii-firewall-cfn-artifacts-{ACCOUNT}-eu-central-1" in ids
    assert NAMES["KeycloakTargetGroup"] in ids, "the Keycloak-mode target group is checked"


def test_an_empty_account_is_clean(tmp_path):
    found = _run(FakeAws(full=False), tmp_path)
    assert found == []
    out = io.StringIO()
    assert inventory.report(STACK, found, out) == 0
    assert out.getvalue() == f"CLEAN stack={STACK}\n"


@pytest.mark.parametrize("service,kind", [("ec2", "instances"), ("s3", "directory-buckets"),
                                          ("cognito-idp", "identity-and-guardrail")])
def test_a_kind_that_cannot_be_checked_is_unverified_not_clean(tmp_path, service, kind):
    found = _run(FakeAws(full=False, deny=service), tmp_path)
    assert inventory.Leftover("unverified", kind, "AccessDenied") in found
    out = io.StringIO()
    assert inventory.report(STACK, found, out) == 1
    assert "NOT_CLEAN" in out.getvalue()


def test_the_report_prints_one_line_per_item(tmp_path):
    found = _run(FakeAws(full=True), tmp_path)
    out = io.StringIO()
    assert inventory.report(STACK, found, out) == 1
    lines = out.getvalue().splitlines()
    assert len(lines) == len(found) + 1
    assert all(ln.startswith("LEFTOVER kind=") for ln in lines[:-1])
    assert lines[-1] == f"NOT_CLEAN stack={STACK} items={len(found)}"


def test_a_template_bucket_of_another_stack_is_not_a_leftover(tmp_path, monkeypatch):
    monkeypatch.setattr(_S3, "get_bucket_tagging", lambda self, Bucket: {
        "TagSet": [{"Key": stack_names.STACK_TAG, "Value": "another-stack"}]})
    kinds = {f.kind for f in _run(FakeAws(full=True), tmp_path)}
    assert "template-bucket" not in kinds and "template-objects" in kinds


def test_undeploy_empties_the_artifacts_bucket_before_the_stack_delete():
    src = (REPO_ROOT / "scripts" / "undeploy.py").read_text(encoding="utf-8")
    main = src[src.index("def main("):]
    step2 = main[main.index("with Step(2,"):main.index("with Step(3,")]
    assert '("artifacts_bucket", "Artifacts")' in step2 and "empty_bucket(s3, st[key])" in step2
    assert main.index("with Step(2,") < main.index("delete_stack(session")
    discover = src[src.index("def discover_from_stack"):src.index("# S3 helpers")]
    assert 'outputs.get("ArtifactsBucketName")' in discover


def test_undeploy_runs_the_same_inventory_last_and_fails_on_leftovers():
    src = (REPO_ROOT / "scripts" / "undeploy.py").read_text(encoding="utf-8")
    assert "inventory.Inventory(" in src
    step8 = src[src.index("# Step 8"):]
    assert "run_inventory(session, st, args)" in step8 and "raise RuntimeError" in step8
    shell = (REPO_ROOT / "scripts" / "verify-clean.sh").read_text(encoding="utf-8")
    assert 'exec python3 "$SCRIPT_DIR/inventory.py"' in shell


class _TemplateS3:
    def __init__(self, keys, tagged_for):
        self.keys = set(keys)
        self.tagged_for = tagged_for
        self.deleted_bucket = False

    def get_paginator(self, name):
        fake = self

        class _P:
            def paginate(self, Bucket, Prefix=None):
                keys = [k for k in sorted(fake.keys) if not Prefix or k.startswith(Prefix)]
                if name == "list_object_versions":
                    return [{"Versions": [{"Key": k, "VersionId": "null"} for k in keys]}]
                return [{"Contents": [{"Key": k} for k in keys]}]
        return _P()

    def delete_objects(self, Bucket, Delete):
        for obj in Delete["Objects"]:
            self.keys.discard(obj["Key"])

    def get_bucket_tagging(self, Bucket):
        return {"TagSet": [{"Key": stack_names.STACK_TAG, "Value": self.tagged_for}]}

    def list_objects_v2(self, Bucket, MaxKeys):
        return {"KeyCount": len(self.keys)}

    def head_bucket(self, Bucket):
        return {}

    def delete_bucket(self, Bucket):
        self.deleted_bucket = True


def _undeploy():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "pii_fw_undeploy_template", REPO_ROOT / "scripts" / "undeploy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("tagged_for,other_keys,deleted", [
    (STACK, [], True),                                   # created for this stack, empty
    ("another-stack", [], False),                        # another stack's bucket
    (STACK, ["another-stack/20261101T000000Z-aaaaaa/t.yaml"], False),  # still shared
])
def test_undeploy_removes_the_template_bucket_only_when_it_is_this_stacks(
        tagged_for, other_keys, deleted):
    undeploy = _undeploy()
    s3 = _TemplateS3([f"{STACK}/20261101T000000Z-bbbbbb/pii-firewall-stack.yaml",
                      *other_keys], tagged_for)
    st = {"stack_name": STACK, "template_bucket": "pii-firewall-cfn-artifacts-x",
          "template_bucket_created": False}
    undeploy.remove_template_bucket(s3, st, keep_bucket=False)
    assert not any(k.startswith(f"{STACK}/") for k in s3.keys)
    assert s3.deleted_bucket is deleted


def test_an_old_state_file_maps_its_regional_bucket_to_the_template_bucket(tmp_path,
                                                                          monkeypatch):
    undeploy = _undeploy()
    path = tmp_path / "state.json"
    path.write_text('{"stack_name": "pii-fw-e2e", "artifacts_bucket": '
                    '"pii-firewall-cfn-artifacts-111122223333-eu-central-1", '
                    '"artifacts_bucket_created": true}')
    monkeypatch.setattr(undeploy, "STATE_FILE", path)
    args = undeploy.build_parser().parse_args(["--stack-name", STACK])
    st = undeploy.load_state(args)
    assert st["template_bucket"] == "pii-firewall-cfn-artifacts-111122223333-eu-central-1"
    assert st["template_bucket_created"] is True and st["artifacts_bucket"] is None
