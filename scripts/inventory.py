#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""List everything that could remain of one PII Firewall stack.

Used by scripts/undeploy.py (its last step) and by scripts/verify-clean.sh (which
runs this file). Both identity-provider modes are covered on every run: the Cognito
user pool and the Keycloak host and target group are looked for by name/tag
whichever mode the stack had.

Resource kinds, each found by the stack's CloudFormation tag, by the
``pii-firewall-stack`` tag deploy.py puts on what it creates outside the stack, or by
the physical name the template derives from the stack name
(scripts/stack_names.py):

* the CloudFormation stack itself (any status but deleted);
* EC2 instances (including the Gemma-VL instance and the Keycloak host), unattached
  EBS volumes, security groups, the VPC, VPC endpoints, Elastic IPs;
* the ALB and its target groups (Backend, Keycloak);
* ACM certificates imported by deploy.py (by tag, and the ARN in the state file);
* the S3 directory buckets for documents and for deploy artifacts; the regional
  template bucket when it is tagged for this stack, and any template object under
  ``<stack>/`` in it;
* the Cognito user pool, the Bedrock guardrail, the SNS admin-alert topic;
* the local deployment state file.

A kind that cannot be checked (for example AccessDenied) is reported as
``unverified`` and counts as a leftover: "clean" means checked and empty. An error of
a type the listers do not expect stops the inventory with a ``could not check <kind>``
line and exit status 1.

CLI: ``python3 scripts/inventory.py --stack-name <name> [--profile p] [--region r]
[--environment dev] [--template-bucket b] [--identity-provider cognito|keycloak]``.
Prints one ``LEFTOVER kind=... id=...`` line per item and ``CLEAN stack=<name>`` or
``NOT_CLEAN stack=<name> items=<n>``; exits 1 when anything is left.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence

from botocore.exceptions import BotoCoreError, ClientError

import stack_names


CFN_STACK_TAG = "aws:cloudformation:stack-name"
LIVE_INSTANCE_STATES = ["pending", "running", "shutting-down", "stopping", "stopped"]
DEFAULT_STATE_DIR = Path.home() / ".pii-firewall"
# What an AWS call can raise: the service's answer (ClientError) and the SDK itself
# (BotoCoreError: credentials, endpoints, connections, timeouts).
AWS_ERRORS = (ClientError, BotoCoreError)
# What listing one resource kind can raise: AWS_ERRORS, the deploy deadline
# (deadlines.DeadlineExceeded is a RuntimeError), the local state file (OSError) and
# an answer of an unexpected shape (KeyError, TypeError, ValueError). Each is
# reported as an ``unverified`` leftover of that kind.
CHECK_ERRORS = (*AWS_ERRORS, RuntimeError, OSError, KeyError, TypeError, ValueError)


class UncheckedKind(RuntimeError):
    """Listing one resource kind raised an error of a type CHECK_ERRORS does not hold."""

    def __init__(self, kind: str, error_type: str):
        super().__init__(f"could not check {kind} ({error_type})")
        self.kind = kind
        self.error_type = error_type


@dataclass(frozen=True)
class Leftover:
    kind: str
    ident: str
    detail: str = ""

    def line(self) -> str:
        extra = f" detail={self.detail}" if self.detail else ""
        return f"LEFTOVER kind={self.kind} id={self.ident}{extra}"


def _error_code(exc: Exception) -> str:
    response = getattr(exc, "response", None) or {}
    return str((response.get("Error") or {}).get("Code") or type(exc).__name__)


def default_template_bucket(account_id: str, region: str) -> str:
    """The regional template bucket deploy.py uses when --template-bucket is not given."""
    return f"pii-firewall-cfn-artifacts-{account_id}-{region}"


def state_file_for(stack_name: str) -> Path:
    explicit = os.environ.get("PII_FW_STATE_FILE")
    if explicit:
        return Path(explicit)
    return DEFAULT_STATE_DIR / stack_names.state_file_name(stack_name)


class Inventory:
    """One inventory run. ``session`` needs only ``client(name)``."""

    def __init__(self, session, stack_name: str, *, region: str, account_id: str,
                 environment: str = "dev", az_id: str = stack_names.DEFAULT_AZ_ID,
                 template_bucket: Optional[str] = None,
                 certificate_arns: Sequence[str] = (),
                 state_file: Optional[Path] = None):
        self.session = session
        self.stack = stack_name
        self.region = region
        self.account_id = account_id
        self.environment = environment or "dev"
        self.names = stack_names.physical_names(stack_name, self.environment, account_id, az_id)
        self.template_bucket = template_bucket or default_template_bucket(account_id, region)
        self.certificate_arns = [a for a in certificate_arns if a]
        self.state_file = state_file
        self.found: List[Leftover] = []

    # -- helpers ---------------------------------------------------------------
    def _client(self, name: str):
        return self.session.client(name)

    def _check(self, kind: str, fn: Callable[[], Iterable[Leftover]]) -> None:
        """List one kind. A listed error makes it ``unverified``; any other error type
        is raised as UncheckedKind, so the run cannot end as clean."""
        listed = False
        try:
            try:
                self.found.extend(fn())
            except CHECK_ERRORS as exc:  # any of these means "not proven clean"
                self.found.append(Leftover("unverified", kind, _error_code(exc)))
            listed = True
        finally:
            if not listed:
                error = sys.exc_info()[1]
                if isinstance(error, Exception):
                    raise UncheckedKind(kind, type(error).__name__) from error

    def _tag_filters(self) -> List[List[dict]]:
        return [[{"Name": f"tag:{CFN_STACK_TAG}", "Values": [self.stack]}],
                [{"Name": f"tag:{stack_names.STACK_TAG}", "Values": [self.stack]}]]

    # -- kinds -----------------------------------------------------------------
    def stack_itself(self) -> Iterable[Leftover]:
        cfn = self._client("cloudformation")
        try:
            stacks = cfn.describe_stacks(StackName=self.stack).get("Stacks", [])
        except ClientError as exc:
            if "does not exist" in str(exc):
                return []
            raise
        return [Leftover("stack", s.get("StackName", self.stack), s.get("StackStatus", ""))
                for s in stacks if s.get("StackStatus") != "DELETE_COMPLETE"]

    def instances(self) -> Iterable[Leftover]:
        ec2 = self._client("ec2")
        seen = {}
        filters = self._tag_filters()
        if stack_names.is_legacy(self.stack):
            legacy = stack_names.vl_instance_name(self.stack, self.environment)
            filters.append([{"Name": "tag:Name", "Values": [legacy]}])
        for flt in filters:
            flt = flt + [{"Name": "instance-state-name", "Values": LIVE_INSTANCE_STATES}]
            for res in ec2.describe_instances(Filters=flt).get("Reservations", []):
                for inst in res.get("Instances", []):
                    tags = {t.get("Key"): t.get("Value") for t in inst.get("Tags", []) or []}
                    if (tags.get(CFN_STACK_TAG) != self.stack
                            and not stack_names.owns_vl_instance(tags, self.stack,
                                                                 self.environment)):
                        continue
                    seen[inst["InstanceId"]] = Leftover(
                        "instance", inst["InstanceId"],
                        f"{tags.get('Name', '')}:{inst.get('State', {}).get('Name', '')}")
        return list(seen.values())

    def volumes(self) -> Iterable[Leftover]:
        ec2 = self._client("ec2")
        seen = {}
        for flt in self._tag_filters():
            flt = flt + [{"Name": "status", "Values": ["available", "creating", "error"]}]
            for vol in ec2.describe_volumes(Filters=flt).get("Volumes", []):
                seen[vol["VolumeId"]] = Leftover("volume", vol["VolumeId"], vol.get("State", ""))
        return list(seen.values())

    def network(self) -> Iterable[Leftover]:
        ec2 = self._client("ec2")
        out: List[Leftover] = []
        flt = self._tag_filters()[0]
        vpcs = [v["VpcId"] for v in ec2.describe_vpcs(Filters=flt).get("Vpcs", [])]
        out += [Leftover("vpc", v) for v in vpcs]
        groups = {g["GroupId"]: g for g in
                  ec2.describe_security_groups(Filters=flt).get("SecurityGroups", [])}
        out += [Leftover("security-group", gid, g.get("GroupName", ""))
                for gid, g in groups.items()]
        endpoints = {}
        for e in ec2.describe_vpc_endpoints(Filters=flt).get("VpcEndpoints", []):
            endpoints[e["VpcEndpointId"]] = e
        if vpcs:
            for e in ec2.describe_vpc_endpoints(
                    Filters=[{"Name": "vpc-id", "Values": vpcs}]).get("VpcEndpoints", []):
                endpoints[e["VpcEndpointId"]] = e
        out += [Leftover("vpc-endpoint", eid, e.get("ServiceName", ""))
                for eid, e in endpoints.items()
                if str(e.get("State", "")).lower() not in ("deleted", "deleting")]
        out += [Leftover("elastic-ip", a.get("AllocationId") or a.get("PublicIp", "?"),
                         a.get("PublicIp", ""))
                for a in ec2.describe_addresses(Filters=flt).get("Addresses", [])]
        return out

    def load_balancing(self) -> Iterable[Leftover]:
        elbv2 = self._client("elbv2")
        out: List[Leftover] = []
        try:
            lbs = elbv2.describe_load_balancers(
                Names=[self.names["ApplicationLoadBalancer"]]).get("LoadBalancers", [])
            out += [Leftover("load-balancer", lb.get("LoadBalancerName", ""),
                             lb.get("LoadBalancerArn", "")) for lb in lbs]
        except ClientError as exc:
            if _error_code(exc) != "LoadBalancerNotFound":
                raise
        for key in ("BackendTargetGroup", "KeycloakTargetGroup"):
            try:
                tgs = elbv2.describe_target_groups(Names=[self.names[key]]).get("TargetGroups", [])
                out += [Leftover("target-group", tg.get("TargetGroupName", ""))
                        for tg in tgs]
            except ClientError as exc:
                if _error_code(exc) != "TargetGroupNotFound":
                    raise
        return out

    def certificates(self) -> Iterable[Leftover]:
        acm = self._client("acm")
        seen = {}
        for arn in self.certificate_arns:
            try:
                acm.describe_certificate(CertificateArn=arn)
                seen[arn] = Leftover("acm-certificate", arn, "recorded in the state file")
            except ClientError as exc:
                if _error_code(exc) != "ResourceNotFoundException":
                    raise
        paginator = acm.get_paginator("list_certificates")
        for page in paginator.paginate():
            for cert in page.get("CertificateSummaryList", []):
                arn = cert["CertificateArn"]
                if arn in seen:
                    continue
                tags = acm.list_tags_for_certificate(CertificateArn=arn).get("Tags", [])
                if any(t.get("Key") == stack_names.STACK_TAG and t.get("Value") == self.stack
                       for t in tags):
                    seen[arn] = Leftover("acm-certificate", arn, "tagged for this stack")
        return list(seen.values())

    def directory_buckets(self) -> Iterable[Leftover]:
        """The documents and deploy-artifacts directory buckets, by name."""
        s3 = self._client("s3")
        wanted = {self.names["DocumentsBucket"]: "documents-bucket",
                  self.names["ArtifactsBucket"]: "artifacts-bucket"}
        out = []
        for page in s3.get_paginator("list_directory_buckets").paginate():
            for bucket in page.get("Buckets", []):
                kind = wanted.get(bucket.get("Name"))
                if kind:
                    out.append(Leftover(kind, bucket["Name"]))
        return out

    def template_bucket_items(self) -> Iterable[Leftover]:
        """Template objects under ``<stack>/``, and the template bucket itself when it
        is tagged as created for this stack."""
        s3 = self._client("s3")
        prefix = f"{self.stack}/"
        try:
            resp = s3.list_objects_v2(Bucket=self.template_bucket, Prefix=prefix,
                                      MaxKeys=1000)
        except ClientError as exc:
            if _error_code(exc) in ("NoSuchBucket", "404"):
                return []
            raise
        out = []
        count = int(resp.get("KeyCount", len(resp.get("Contents", []) or [])))
        if count:
            more = "+" if resp.get("IsTruncated") else ""
            out.append(Leftover("template-objects", f"s3://{self.template_bucket}/{prefix}",
                                f"{count}{more} object(s)"))
        try:
            tags = s3.get_bucket_tagging(Bucket=self.template_bucket).get("TagSet", [])
        except ClientError as exc:
            if _error_code(exc) in ("NoSuchTagSet", "NoSuchTagSetError"):
                tags = []
            else:
                raise
        if any(t.get("Key") == stack_names.STACK_TAG and t.get("Value") == self.stack
               for t in tags):
            out.append(Leftover("template-bucket", self.template_bucket,
                                "created for this stack"))
        return out

    def identity_and_guardrail(self) -> Iterable[Leftover]:
        out: List[Leftover] = []
        idp = self._client("cognito-idp")
        token = None
        while True:
            kwargs = {"MaxResults": 60, **({"NextToken": token} if token else {})}
            resp = idp.list_user_pools(**kwargs)
            out += [Leftover("cognito-user-pool", p["Id"], p.get("Name", ""))
                    for p in resp.get("UserPools", [])
                    if p.get("Name") == self.names["CognitoUserPool"]]
            token = resp.get("NextToken")
            if not token:
                break
        bedrock = self._client("bedrock")
        token = None
        while True:
            resp = bedrock.list_guardrails(**({"nextToken": token} if token else {}))
            out += [Leftover("guardrail", g.get("id", ""), g.get("name", ""))
                    for g in resp.get("guardrails", [])
                    if g.get("name") == self.names["Guardrail"]]
            token = resp.get("nextToken")
            if not token:
                break
        return out

    def topics(self) -> Iterable[Leftover]:
        sns = self._client("sns")
        prefix = f"{self.stack}-AdminAlertTopic-"
        out = []
        for page in sns.get_paginator("list_topics").paginate():
            for topic in page.get("Topics", []):
                arn = topic.get("TopicArn", "")
                if arn.rsplit(":", 1)[-1].startswith(prefix):
                    out.append(Leftover("sns-topic", arn))
        return out

    def local_state(self) -> Iterable[Leftover]:
        if self.state_file is not None and self.state_file.exists():
            return [Leftover("state-file", str(self.state_file))]
        return []

    def run(self) -> List[Leftover]:
        self.found = []
        for kind, fn in (
            ("stack", self.stack_itself), ("instances", self.instances),
            ("volumes", self.volumes), ("network", self.network),
            ("load-balancing", self.load_balancing), ("certificates", self.certificates),
            ("directory-buckets", self.directory_buckets),
            ("template-bucket", self.template_bucket_items),
            ("identity-and-guardrail", self.identity_and_guardrail),
            ("sns-topics", self.topics),
            ("state-file", self.local_state),
        ):
            self._check(kind, fn)
        return self.found


def report(stack_name: str, leftovers: Sequence[Leftover], out=sys.stdout) -> int:
    for item in leftovers:
        print(item.line(), file=out)
    if leftovers:
        print(f"NOT_CLEAN stack={stack_name} items={len(leftovers)}", file=out)
        return 1
    print(f"CLEAN stack={stack_name}", file=out)
    return 0


def _state_hints(path: Path, stack_name: str) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if data.get("stack_name") == stack_name else {}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="List what remains of a PII Firewall stack.")
    parser.add_argument("--stack-name", required=True)
    parser.add_argument("--profile")
    parser.add_argument("--region", default="eu-central-1")
    parser.add_argument("--environment", default=None)
    parser.add_argument("--template-bucket", "--artifacts-bucket", dest="template_bucket")
    parser.add_argument("--identity-provider", choices=("cognito", "keycloak"),
                        default="cognito",
                        help="Accepted for symmetry; both modes' resources are checked.")
    args = parser.parse_args(argv)
    try:
        stack_names.validate_stack_name(args.stack_name)
    except stack_names.StackNameError as exc:
        print(f"invalid --stack-name: {exc}", file=sys.stderr)
        return 2
    import boto3

    import deadlines

    session = deadlines.BoundedSession(
        boto3.Session(profile_name=args.profile, region_name=args.region))
    account_id = session.client("sts").get_caller_identity()["Account"]
    state_path = state_file_for(args.stack_name)
    hints = _state_hints(state_path, args.stack_name)
    inventory = Inventory(
        session, args.stack_name, region=args.region, account_id=account_id,
        environment=args.environment or hints.get("environment") or "dev",
        template_bucket=args.template_bucket or hints.get("template_bucket"),
        certificate_arns=[hints.get("certificate_arn")] if hints.get("certificate_managed")
        else [],
        state_file=state_path,
    )
    try:
        leftovers = inventory.run()
    except UncheckedKind as exc:
        # Report what was found so far, then the kind that could not be checked.
        print(str(exc))
        return report(args.stack_name, [*inventory.found,
                                        Leftover("unverified", exc.kind, exc.error_type)])
    return report(args.stack_name, leftovers)


if __name__ == "__main__":
    sys.exit(main())
