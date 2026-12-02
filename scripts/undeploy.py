#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""
PII Firewall — Full Cleanup Script
Removes all deployed resources in reverse order.
Usage: python scripts/undeploy.py --profile my-profile --region eu-central-1

Steps (reverse order):
  1. Read deployment state from ~/.pii-firewall/deployment.json (or discover from the stack).
  2. Empty the documents and the deploy-artifacts S3 directory buckets (ListObjectsV2
     + DeleteObjects; directory buckets have no versions), so the stack delete can
     remove them.
  3. Terminate the standalone Gemma-VL instance (id from state, or tag
     Name=pii-firewall-vl-model-<env>). It is NOT a stack resource, but it holds an ENI in
     the stack's private subnet + security group, so it MUST be terminated (and fully gone)
     BEFORE the stack can be deleted — otherwise the subnet/SG deletion fails.
  3a. Only THIS stack's resources are touched: the state file is per stack
     (~/.pii-firewall/deployment.json for pii-firewall, deployment-<stack>.json
     otherwise), a state file recorded for another stack is ignored, and the
     Gemma-VL instance must carry the tag pii-firewall-stack=<stack> (the live
     pii-firewall stack's older untagged instance is matched by its old Name tag,
     for that stack name only).
  3b. Close the LUKS data volumes on the Backend, the Vault host and (keycloak
     mode) the Keycloak host over SSM (stop
     the unlock units, which stops the services that need them, unmount, cryptsetup
     close), so each file system is unmounted cleanly before its instance - and the
     data volume that is part of it (DeleteOnTermination) - is terminated. Best
     effort: a host that
     is already gone or unreachable is skipped.
  4. Delete the CloudFormation stack and wait for DELETE_COMPLETE.
     (This removes the ALB, EC2 instances, the NAT — a NAT
      gateway + its Elastic IP in availability-zone mode, or the NAT *instance* in
      local-zone mode — the identity provider (the Cognito user pool, or in
      keycloak mode the Keycloak host and its data volume), the now-empty bucket,
      the Bedrock Guardrail, and the VPC. The test user goes with its provider.
      Both identity-provider modes are handled the same way: their resources are
      stack resources, and the Keycloak client secrets in Vault go with the Vault
      host.)
     Just before, step 3c turns OFF the deletion protections a prod deploy sets
     on this stack's own resources (EC2 termination protection, ALB deletion
     protection, Cognito user-pool deletion protection) and prints each one.
     Both NAT shapes are stack resources, so neither needs cleanup here: the NAT
     instance is deleted with the stack, and its public address is auto-assigned
     rather than an allocated EIP, so nothing is left behind to release.
  5. Delete the imported (self-signed) ACM certificate — only after the stack is gone, since
     the ALB HTTPS listener references it.
  6. Delete this stack's template objects (<stack>/) in the regional template bucket;
     delete the bucket itself only if it was created for this stack (state file or
     its pii-firewall-stack tag) AND no other stack's objects remain in it.
  7. Remove the local deployment state file.
  8. Inventory (scripts/inventory.py, the same check scripts/verify-clean.sh runs):
     list everything that could remain of the stack; the teardown fails if anything
     does.

Every wait has a deadline (TIMEOUTS below, capped by --deadline-min), every AWS
client has connect/read timeouts and bounded retries, and the final summary lists
each step's start time and duration.

This is DESTRUCTIVE. You must confirm (or pass --yes).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import artifacts
import deadlines
import inventory
import stack_names


try:
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError, WaiterError
except ImportError:
    sys.stderr.write(
        "ERROR: boto3 is required. Install it with:\n"
        "    python3 -m pip install boto3\n"
    )
    sys.exit(2)


# Keep in sync with deploy.py: the state file lives in a private, user-owned
# directory rather than a shared temp dir, so a local user cannot pre-create the
# predictable path to redirect or read it (CWE-377 / CWE-59).
DEFAULT_STATE_DIR = Path.home() / ".pii-firewall"
STATE_FILE = Path(
    os.environ.get("PII_FW_STATE_FILE", DEFAULT_STATE_DIR / "deployment.json")
)


def state_file_for(stack_name: str) -> Path:
    """Same rule as deploy.py: one state file per stack."""
    explicit = os.environ.get("PII_FW_STATE_FILE")
    if explicit:
        return Path(explicit)
    return DEFAULT_STATE_DIR / stack_names.state_file_name(stack_name)
DEFAULT_STACK_NAME = "pii-firewall-test"
TEST_USER_EMAIL = "testuser@pii-firewall.local"

# Logical ids used as a fallback when outputs are unavailable.
DOCUMENTS_BUCKET_LOGICAL_ID = "DocumentsBucket"
ARTIFACTS_BUCKET_LOGICAL_ID = "ArtifactsBucket"

TOTAL_STEPS = 8
DEFAULT_DEADLINE_MIN = 60
# Seconds; each capped by the whole-teardown deadline (--deadline-min).
TIMEOUTS = {
    "luks_close": 300,             # SSM command that closes the LUKS volumes on one host
    "vl_terminate": 900,           # the Gemma-VL instance reaches 'terminated'
    "stack_delete": 2700,          # DELETE_COMPLETE
    "certificate_in_use": 120,     # ACM still reports the certificate in use
}
DEADLINE: deadlines.Deadline = deadlines.UNBOUNDED
STEP_CLOCK = deadlines.StepClock()


def bounded(what: str, timeout: float) -> float:
    """``timeout`` capped by the time left; raises once the deadline has passed."""
    return DEADLINE.bound(timeout, what)


# ---------------------------------------------------------------------------
# Colored output
# ---------------------------------------------------------------------------
class Color:
    _enabled = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
    RED = "\033[31m" if _enabled else ""
    GREEN = "\033[32m" if _enabled else ""
    YELLOW = "\033[33m" if _enabled else ""
    BLUE = "\033[34m" if _enabled else ""
    BOLD = "\033[1m" if _enabled else ""
    DIM = "\033[2m" if _enabled else ""
    RESET = "\033[0m" if _enabled else ""


def info(msg: str) -> None:
    print(f"{Color.BLUE}[INFO]{Color.RESET}  {msg}")


def ok(msg: str) -> None:
    print(f"{Color.GREEN}{Color.BOLD}[ OK ]{Color.RESET}  {msg}")


def warn(msg: str) -> None:
    print(f"{Color.YELLOW}[WARN]{Color.RESET}  {msg}", file=sys.stderr)


def err(msg: str) -> None:
    print(f"{Color.RED}{Color.BOLD}[FAIL]{Color.RESET}  {msg}", file=sys.stderr)


class Step:
    """Numbered, timed section. Unlike deploy, cleanup steps are best-effort:
    a failure is reported (and counted) but does not abort the whole teardown."""

    errors = 0  # class-level tally of steps that raised

    def __init__(self, index: int | str, title: str):
        self.index = index
        self.title = title
        self.record = None

    def __enter__(self):
        self.record = STEP_CLOCK.start(self.index, self.title)
        print(f"\n{Color.BOLD}==> [{self.index}/{TOTAL_STEPS}] {self.title}{Color.RESET}"
              f"  {Color.DIM}(started {self.record.started.strftime('%H:%M:%S')}){Color.RESET}")
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None and issubclass(exc_type, KeyboardInterrupt):
            STEP_CLOCK.finish(self.record, "FAILED")
            return False
        elapsed = STEP_CLOCK.finish(self.record, "ok" if exc_type is None else "FAILED")
        took = deadlines.format_duration(elapsed)
        if exc_type is None:
            ok(f"{self.title} {Color.DIM}({took}){Color.RESET}")
        else:
            Step.errors += 1
            err(f"{self.title} — error after {took}: {exc}")
        return True  # swallow: continue teardown even if a step errors


# ---------------------------------------------------------------------------
# State loading / discovery
# ---------------------------------------------------------------------------
def load_state(args) -> dict:
    """Load recorded state, or synthesize a minimal one and discover from the stack."""
    st: dict = {}
    state_path = STATE_FILE
    if not args.no_state_file and state_path.is_file():
        try:
            st = json.loads(state_path.read_text())
            info(f"Loaded deployment state from {state_path}")
        except (json.JSONDecodeError, OSError) as exc:
            warn(f"Could not read state file ({exc}); will discover from the stack.")
            st = {}
    if st and args.stack_name and st.get("stack_name") not in (None, args.stack_name):
        # Never act on another stack's record (instance ids, buckets, certificate).
        warn(f"{state_path} records stack {st.get('stack_name')!r}, not "
             f"{args.stack_name!r}; ignoring it and discovering from the stack.")
        st = {}

    # CLI args take precedence over recorded values for targeting.
    st["stack_name"] = args.stack_name or st.get("stack_name") or DEFAULT_STACK_NAME
    st["region"] = args.region or st.get("region")
    st.setdefault("certificate_arn", None)
    st.setdefault("certificate_managed", False)
    # A state file written before the artifacts moved to a directory bucket names the
    # regional bucket "artifacts_bucket"; that bucket is the template bucket now.
    legacy = st.get("artifacts_bucket")
    if legacy and not artifacts.is_directory_bucket(legacy):
        st.setdefault("template_bucket", legacy)
        st.setdefault("template_bucket_created", bool(st.get("artifacts_bucket_created")))
        st["artifacts_bucket"] = None
    st.setdefault("template_bucket", None)
    st.setdefault("template_bucket_created", False)
    st.setdefault("artifacts_bucket", None)
    st.setdefault("documents_bucket", None)
    # Standalone Gemma-VL instance (recorded by deploy.py; not a stack resource).
    st.setdefault("vl_instance_id", None)
    st.setdefault("vl_instance_name", None)
    st.setdefault("vl_instance_launched", False)
    st.setdefault("environment", None)
    return st


def discover_from_stack(session, st: dict) -> None:
    """Fill in bucket names (documents, artifacts, template) from the live stack."""
    cfn = session.client("cloudformation")
    stack_name = st["stack_name"]
    try:
        resp = cfn.describe_stacks(StackName=stack_name)
        outputs = {o["OutputKey"]: o["OutputValue"] for o in resp["Stacks"][0].get("Outputs", [])}
    except ClientError as exc:
        if "does not exist" in str(exc):
            warn(f"Stack {stack_name} does not exist (already deleted?).")
            outputs = {}
        else:
            raise

    if outputs:
        params = {p["ParameterKey"]: p.get("ParameterValue")
                  for p in resp["Stacks"][0].get("Parameters", []) or []}
        st["environment"] = st.get("environment") or params.get("Environment")
        st["documents_bucket"] = st.get("documents_bucket") or outputs.get("DocumentsBucketName")
        st["artifacts_bucket"] = st.get("artifacts_bucket") or outputs.get("ArtifactsBucketName")
        # Hosts with a LUKS data volume (closed before the stack delete).
        st["backend_instance_id"] = outputs.get("BackendInstanceId")
        st["vault_instance_id"] = st.get("vault_instance_id") or outputs.get("VaultInstanceId")
        # IdentityProvider=keycloak only (absent in cognito mode).
        st["keycloak_instance_id"] = (st.get("keycloak_instance_id")
                                      or outputs.get("KeycloakInstanceId"))
        st["identity_provider"] = (st.get("identity_provider")
                                   or outputs.get("IdentityProvider") or "cognito")

    # Fallback: resolve bucket physical ids from resources if outputs were empty.
    for key, logical in (
        ("documents_bucket", DOCUMENTS_BUCKET_LOGICAL_ID),
        ("artifacts_bucket", ARTIFACTS_BUCKET_LOGICAL_ID),
    ):
        if not st.get(key):
            try:
                r = cfn.describe_stack_resource(StackName=stack_name, LogicalResourceId=logical)
                st[key] = r["StackResourceDetail"]["PhysicalResourceId"]
            except ClientError:
                pass

    # Reconstruct the conventional template bucket name if unknown.
    if not st.get("template_bucket") and st.get("region"):
        try:
            account_id = session.client("sts").get_caller_identity()["Account"]
            st["template_bucket"] = inventory.default_template_bucket(account_id, st["region"])
        except ClientError:
            pass


# ---------------------------------------------------------------------------
# S3 helpers
# ---------------------------------------------------------------------------
def empty_bucket(s3, bucket: str) -> int:
    """Delete every object version and delete-marker in a bucket. Returns count."""
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in ("404", "NoSuchBucket", "NotFound"):
            info(f"Bucket {bucket} does not exist (already removed).")
            return 0
        if code in ("403", "Forbidden"):
            warn(f"No access to bucket {bucket}; skipping.")
            return 0
        raise

    # S3 Express One Zone directory buckets ('<base>--<zone-id>--x-s3') are NOT
    # versioned and do not support list_object_versions; empty them via
    # list_objects_v2 + delete_objects (no VersionId).
    if bucket.endswith("--x-s3"):
        return _empty_directory_bucket(s3, bucket)

    deleted = 0
    paginator = s3.get_paginator("list_object_versions")
    for page in paginator.paginate(Bucket=bucket):
        objects = []
        for v in page.get("Versions", []):
            objects.append({"Key": v["Key"], "VersionId": v["VersionId"]})
        for m in page.get("DeleteMarkers", []):
            objects.append({"Key": m["Key"], "VersionId": m["VersionId"]})
        # Batch deletes in groups of 1000 (the API maximum).
        for i in range(0, len(objects), 1000):
            batch = objects[i:i + 1000]
            if not batch:
                continue
            s3.delete_objects(Bucket=bucket, Delete={"Objects": batch, "Quiet": True})
            deleted += len(batch)
    if deleted:
        info(f"Deleted {deleted} object version(s)/marker(s) from {bucket}.")
    else:
        info(f"Bucket {bucket} was already empty.")
    return deleted


def _empty_directory_bucket(s3, bucket: str) -> int:
    """Empty an S3 Express One Zone directory bucket. Directory buckets are
    unversioned, so this lists with list_objects_v2 and deletes without a
    VersionId. The caller's credentials need s3express:CreateSession on the bucket
    (boto3 obtains the session token automatically). Returns the count deleted."""
    deleted = 0
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket):
        objects = [{"Key": o["Key"]} for o in page.get("Contents", [])]
        # Batch deletes in groups of 1000 (the API maximum).
        for i in range(0, len(objects), 1000):
            batch = objects[i:i + 1000]
            if batch:
                s3.delete_objects(Bucket=bucket, Delete={"Objects": batch, "Quiet": True})
                deleted += len(batch)
    if deleted:
        info(f"Deleted {deleted} object(s) from directory bucket {bucket}.")
    else:
        info(f"Directory bucket {bucket} was already empty.")
    return deleted


def delete_bucket(s3, bucket: str) -> None:
    try:
        s3.delete_bucket(Bucket=bucket)
        info(f"Deleted bucket {bucket}.")
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in ("404", "NoSuchBucket", "NotFound"):
            info(f"Bucket {bucket} already gone.")
        else:
            warn(f"Could not delete bucket {bucket}: {exc}")


# ---------------------------------------------------------------------------
# Stack deletion
# ---------------------------------------------------------------------------
def recent_failure_events(cfn, stack_name: str, limit: int = 8) -> str:
    try:
        events = cfn.describe_stack_events(StackName=stack_name)["StackEvents"]
    except ClientError:
        return ""
    lines = []
    for ev in events:
        if str(ev.get("ResourceStatus", "")).endswith("_FAILED"):
            lines.append(
                f"    - {ev.get('LogicalResourceId')} "
                f"({ev.get('ResourceType')}): {ev.get('ResourceStatusReason', '')}"
            )
        if len(lines) >= limit:
            break
    return "\n".join(lines)


def delete_stack(session, stack_name: str) -> None:
    cfn = session.client("cloudformation")
    try:
        resp = cfn.describe_stacks(StackName=stack_name)
        status = resp["Stacks"][0]["StackStatus"]
    except ClientError as exc:
        if "does not exist" in str(exc):
            info(f"Stack {stack_name} does not exist; nothing to delete.")
            return
        raise

    info(f"Deleting stack {stack_name} (was {status}) ...")
    limit = bounded(f"DELETE_COMPLETE of {stack_name}", TIMEOUTS["stack_delete"])
    cfn.delete_stack(StackName=stack_name)
    info(f"Waiting for DELETE_COMPLETE (at most {deadlines.format_duration(limit)}) ...")
    waiter = cfn.get_waiter("stack_delete_complete")
    try:
        waiter.wait(StackName=stack_name, WaiterConfig=deadlines.waiter_config(limit, 20))
    except WaiterError as exc:
        details = recent_failure_events(cfn, stack_name)
        msg = f"Stack delete did not complete cleanly: {exc}"
        if details:
            msg += "\n  Recent failure events:\n" + details
        msg += ("\n  Common causes: a bucket still holds objects, or (prod) a resource has "
                "deletion protection enabled. Resolve and re-run undeploy.py.")
        raise RuntimeError(msg)
    ok(f"Stack {stack_name} deleted.")


# ---------------------------------------------------------------------------
# ACM certificate deletion
# ---------------------------------------------------------------------------
def delete_certificate(session, st: dict) -> None:
    arn = st.get("certificate_arn")
    if not arn:
        info("No imported certificate recorded; skipping.")
        return
    if not st.get("certificate_managed"):
        info(f"Certificate {arn} was supplied by the user (not managed); leaving it in place.")
        return
    acm = session.client("acm")
    # The ALB (now deleted) referenced this cert; retry briefly in case ACM still
    # reports it as in use immediately after stack deletion.
    until = time.monotonic() + bounded("ACM to release the certificate",
                                       TIMEOUTS["certificate_in_use"])
    for attempt in range(1, 5):
        try:
            acm.delete_certificate(CertificateArn=arn)
            ok(f"Deleted certificate {arn}.")
            return
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code == "ResourceNotFoundException":
                info("Certificate already deleted.")
                return
            if (code == "ResourceInUseException" and attempt < 4
                    and time.monotonic() + 15 < until):
                info(f"Certificate still in use; retrying in 15s (attempt {attempt}/4) ...")
                time.sleep(15)
                continue
            warn(f"Could not delete certificate {arn}: {exc}")
            warn(f"  Delete it manually once free: aws acm delete-certificate "
                 f"--certificate-arn {arn} --region {st.get('region')}")
            return


def delete_tagged_certificates(session, st: dict) -> None:
    """Delete certificates deploy.py imported for THIS stack (tag pii-firewall-stack),
    including ones that no state file names."""
    acm = session.client("acm")
    for page in acm.get_paginator("list_certificates").paginate():
        for cert in page.get("CertificateSummaryList", []):
            arn = cert["CertificateArn"]
            if arn == st.get("certificate_arn"):
                continue
            tags = acm.list_tags_for_certificate(CertificateArn=arn).get("Tags", [])
            if not any(t.get("Key") == stack_names.STACK_TAG
                       and t.get("Value") == st["stack_name"] for t in tags):
                continue
            try:
                acm.delete_certificate(CertificateArn=arn)
                ok(f"Deleted certificate {arn} (tagged for this stack).")
            except ClientError as exc:
                warn(f"Could not delete certificate {arn}: {exc}")


# ---------------------------------------------------------------------------
# Standalone Gemma-VL instance (NOT a CloudFormation resource)
# ---------------------------------------------------------------------------
def _tags(inst: dict) -> dict:
    return {t.get("Key"): t.get("Value") for t in inst.get("Tags", []) or []}


def resolve_vl_instance(session, st: dict, args) -> str | None:
    """THIS stack's standalone Gemma-VL instance, or None.

    Candidates: --vl-instance-id, then the id recorded in this stack's state, then a
    lookup by the tag pii-firewall-stack=<stack>; for the stack pii-firewall only,
    also its pre-tag instance by the old Name tag. Every candidate must pass
    :func:`stack_names.owns_vl_instance`, so a default or recorded name can never
    select another stack's instance.
    """
    stack = st["stack_name"]
    env = st.get("environment") or "dev"
    ec2 = session.client("ec2")
    live = {"Name": "instance-state-name",
            "Values": ["pending", "running", "stopping", "stopped"]}

    def owned(inst) -> bool:
        return stack_names.owns_vl_instance(_tags(inst), stack, env)

    for label, iid in (("--vl-instance-id", args.vl_instance_id),
                       ("the state file", st.get("vl_instance_id"))):
        if not iid:
            continue
        try:
            inst = ec2.describe_instances(InstanceIds=[iid])["Reservations"][0]["Instances"][0]
        except (ClientError, IndexError, KeyError) as exc:
            warn(f"VL instance {iid} from {label} cannot be read ({exc}); ignoring it.")
            continue
        if inst.get("State", {}).get("Name") == "terminated":
            continue
        if owned(inst):
            return iid
        warn(f"VL instance {iid} from {label} does not belong to stack {stack!r} "
             f"(tags {_tags(inst)}); NOT touching it.")
    if args.vl_instance_name and not stack_names.is_legacy(stack):
        warn("--vl-instance-name is ignored: VL instances are found by their "
             f"{stack_names.STACK_TAG} tag.")
    filters = [[{"Name": f"tag:{stack_names.STACK_TAG}", "Values": [stack]}, live]]
    if stack_names.is_legacy(stack):
        filters.append([{"Name": "tag:Name",
                         "Values": [stack_names.vl_instance_name(stack, env)]}, live])
    for flt in filters:
        try:
            resp = ec2.describe_instances(Filters=flt)
        except ClientError as exc:
            warn(f"Could not query for the VL instance: {exc}")
            return None
        for reservation in resp.get("Reservations", []):
            for inst in reservation.get("Instances", []):
                if owned(inst):
                    return inst["InstanceId"]
    return None


def terminate_vl_instance(session, instance_id: str) -> None:
    """Terminate the standalone VL instance and WAIT until it is gone, so the stack's
    private subnet + security group are free to delete afterwards."""
    ec2 = session.client("ec2")
    try:
        ec2.terminate_instances(InstanceIds=[instance_id])
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code == "InvalidInstanceID.NotFound":
            info(f"VL instance {instance_id} already gone.")
            return
        raise
    limit = bounded(f"{instance_id} to terminate", TIMEOUTS["vl_terminate"])
    info(f"Terminating VL instance {instance_id}; waiting for shutdown (at most "
         f"{deadlines.format_duration(limit)}) ...")
    try:
        ec2.get_waiter("instance_terminated").wait(
            InstanceIds=[instance_id], WaiterConfig=deadlines.waiter_config(limit, 15)
        )
    except WaiterError as exc:
        raise RuntimeError(
            f"VL instance {instance_id} did not terminate in time: {exc}. Re-run "
            "undeploy.py once it is gone (the stack delete needs its ENI released first)."
        )
    ok(f"VL instance {instance_id} terminated.")


# ---------------------------------------------------------------------------
# LUKS data volumes
# ---------------------------------------------------------------------------
# Stopping pii-firewall-luks@<name> stops the service that Requires= it (the app or
# PostgreSQL), then its ExecStop unmounts and closes the dm-crypt mapping. Nothing
# secret is involved: closing needs no key.
_CLOSE_LUKS_CMDS = [
    "for name in data pgsql; do",
    "  if [ -f \"/etc/pii-firewall/luks/$name.conf\" ]; then",
    "    systemctl stop \"pii-firewall-luks@$name.service\" || true",
    "    /usr/local/sbin/pii-firewall-luks close \"$name\" || true",
    "  fi",
    "done",
    "echo LUKS_CLOSE_DONE",
]


def close_luks_volumes(session, st: dict, timeout: int = TIMEOUTS["luks_close"]) -> None:
    ids = [i for i in (st.get("backend_instance_id"), st.get("vault_instance_id"),
                       st.get("keycloak_instance_id")) if i]
    if not ids:
        info("No Backend/Vault/Keycloak instance known; nothing to close.")
        return
    ssm = session.client("ssm")
    for instance_id in ids:
        limit = int(bounded(f"the LUKS close command on {instance_id}", timeout))
        try:
            cmd = ssm.send_command(
                InstanceIds=[instance_id], DocumentName="AWS-RunShellScript",
                Comment="pii-firewall-undeploy-luks-close",
                Parameters={"commands": _CLOSE_LUKS_CMDS, "executionTimeout": [str(limit)]},
                TimeoutSeconds=max(30, limit),
            )["Command"]["CommandId"]
        except ClientError as exc:
            warn(f"Could not reach {instance_id} over SSM ({exc}); skipping.")
            continue
        deadline = time.monotonic() + limit + 60
        status = "Pending"
        while time.monotonic() < deadline:
            time.sleep(5)
            try:
                inv = ssm.get_command_invocation(CommandId=cmd, InstanceId=instance_id)
            except ClientError:
                continue
            status = inv["Status"]
            if status in ("Success", "Failed", "Cancelled", "TimedOut", "DeliveryTimedOut",
                          "ExecutionTimedOut", "Undeliverable", "Terminated"):
                break
        else:
            status = f"timed out after {limit}s"
            try:
                ssm.cancel_command(CommandId=cmd, InstanceIds=[instance_id])
            except ClientError:
                pass
        if status == "Success":
            ok(f"LUKS volumes closed on {instance_id}.")
        else:
            warn(f"Closing LUKS volumes on {instance_id} ended {status}; the stack delete "
                 "terminates the instance anyway.")


# ---------------------------------------------------------------------------
# Deletion protections (set by --environment prod) on THIS stack's resources
# ---------------------------------------------------------------------------
# UpdateUserPool resets every attribute it is not given, so the pool's own settings
# are passed back unchanged; only DeletionProtection changes (in case the stack
# delete then fails, the pool keeps admin-only sign-up, its password policy, ...).
_USER_POOL_KEEP = (
    "Policies", "LambdaConfig", "AutoVerifiedAttributes", "SmsVerificationMessage",
    "EmailVerificationMessage", "EmailVerificationSubject", "VerificationMessageTemplate",
    "SmsAuthenticationMessage", "UserAttributeUpdateSettings", "MfaConfiguration",
    "DeviceConfiguration", "EmailConfiguration", "SmsConfiguration", "UserPoolTags",
    "AdminCreateUserConfig", "UserPoolAddOns", "AccountRecoverySetting",
)


def _stack_resources(cfn, stack_name: str) -> list[dict]:
    out = []
    for page in cfn.get_paginator("list_stack_resources").paginate(StackName=stack_name):
        out += [r for r in page.get("StackResourceSummaries", [])
                if r.get("PhysicalResourceId")
                and not str(r.get("ResourceStatus", "")).startswith("DELETE_COMPLETE")]
    return out


def disable_deletion_protection(session, stack_name: str) -> list[str]:
    """Turn off EC2 termination protection, ALB deletion protection and Cognito
    user-pool deletion protection on the resources of ``stack_name`` (and nothing
    else). Returns a line per protection turned off; prints them as it goes."""
    cfn = session.client("cloudformation")
    try:
        resources = _stack_resources(cfn, stack_name)
    except ClientError as exc:
        if "does not exist" in str(exc):
            info(f"Stack {stack_name} does not exist; no protection to turn off.")
            return []
        raise
    done: list[str] = []
    ec2 = elbv2 = idp = None
    for res in resources:
        kind, pid = res["ResourceType"], res["PhysicalResourceId"]
        try:
            if kind == "AWS::EC2::Instance":
                ec2 = ec2 or session.client("ec2")
                attr = ec2.describe_instance_attribute(InstanceId=pid,
                                                       Attribute="disableApiTermination")
                if attr.get("DisableApiTermination", {}).get("Value"):
                    ec2.modify_instance_attribute(InstanceId=pid,
                                                  DisableApiTermination={"Value": False})
                    done.append(f"EC2 termination protection OFF: {pid} ({res['LogicalResourceId']})")
            elif kind == "AWS::ElasticLoadBalancingV2::LoadBalancer":
                elbv2 = elbv2 or session.client("elbv2")
                attrs = elbv2.describe_load_balancer_attributes(LoadBalancerArn=pid)
                on = any(a["Key"] == "deletion_protection.enabled" and a["Value"] == "true"
                         for a in attrs.get("Attributes", []))
                if on:
                    elbv2.modify_load_balancer_attributes(LoadBalancerArn=pid, Attributes=[
                        {"Key": "deletion_protection.enabled", "Value": "false"}])
                    done.append(f"ALB deletion protection OFF: {pid}")
            elif kind == "AWS::Cognito::UserPool":
                idp = idp or session.client("cognito-idp")
                pool = idp.describe_user_pool(UserPoolId=pid)["UserPool"]
                if pool.get("DeletionProtection") == "ACTIVE":
                    keep = {k: pool[k] for k in _USER_POOL_KEEP if k in pool}
                    if "VerificationMessageTemplate" in keep:
                        # The template supersedes these; sending both is rejected.
                        for legacy in ("EmailVerificationMessage", "EmailVerificationSubject",
                                       "SmsVerificationMessage"):
                            keep.pop(legacy, None)
                    idp.update_user_pool(UserPoolId=pid, DeletionProtection="INACTIVE", **keep)
                    done.append(f"Cognito user-pool deletion protection OFF: {pid}")
        except ClientError as exc:
            warn(f"Could not turn off the protection on {kind} {pid}: {exc}")
            continue
    for line in done:
        ok(line)
    if not done:
        info("No deletion protection was on.")
    return done


# ---------------------------------------------------------------------------
# Confirmation gate
# ---------------------------------------------------------------------------
def confirm(args, st: dict) -> None:
    if args.yes:
        return
    warn(f"This will PERMANENTLY DELETE the '{st['stack_name']}' stack in {st['region']} "
         "and all its resources (EC2, ALB, NAT, the identity provider - "
         f"{st.get('identity_provider') or 'cognito'} - the S3 bucket, "
         "Bedrock Guardrail, VPC), plus the imported test certificate.")
    if not args.keep_vl_instance:
        warn("It will ALSO terminate the standalone Gemma-VL instance "
             f"(state id or tag Name={st.get('vl_instance_name') or 'pii-firewall-vl-model-<env>'}).")
    if not sys.stdin.isatty():
        err("Non-interactive shell: refusing to run a destructive teardown without --yes.")
        sys.exit(1)
    reply = input(f"Type the stack name ('{st['stack_name']}') to confirm: ").strip()
    if reply != st["stack_name"]:
        err("Confirmation did not match; aborting.")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Tear down the full PII Firewall prototype (all components).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--profile", help="AWS profile name (from ~/.aws/credentials).")
    p.add_argument("--region", default="eu-central-1", help="AWS region.")
    p.add_argument("--stack-name", default=DEFAULT_STACK_NAME, help="CloudFormation stack name.")
    p.add_argument("--no-state-file", action="store_true",
                   help="Ignore the saved state file and discover everything from the stack.")
    p.add_argument("--keep-template-bucket", "--keep-artifacts-bucket", action="store_true",
                   dest="keep_template_bucket",
                   help="Do not delete the regional template bucket.")
    p.add_argument("--vl-instance-id",
                   help="Explicit standalone Gemma-VL instance id to terminate "
                        "(otherwise taken from state, then a tag-Name lookup).")
    p.add_argument("--vl-instance-name",
                   help="Only for the stack pii-firewall: the old Name tag of its pre-tag "
                        "Gemma-VL instance. Every other stack's VL instance is found by its "
                        "pii-firewall-stack tag.")
    p.add_argument("--keep-vl-instance", action="store_true",
                   help="Do NOT terminate the standalone Gemma-VL instance "
                        "(note: the stack delete will fail while it holds the subnet/SG).")
    p.add_argument("--environment", default=None,
                   help="Environment the stack was deployed with (default: from the state "
                        "file or the stack, else dev). Used for the legacy stack's names.")
    p.add_argument("--identity-provider", choices=("cognito", "keycloak"), default=None,
                   help="Accepted for symmetry with deploy.py; both modes are removed the "
                        "same way (their resources are stack resources).")
    p.add_argument("--deadline-min", type=int, default=DEFAULT_DEADLINE_MIN,
                   help="Hard limit for the whole teardown, in minutes.")
    p.add_argument("--skip-inventory", action="store_true",
                   help="Do not run the final inventory (step 8).")
    p.add_argument("-y", "--yes", action="store_true", help="Skip the confirmation prompt.")
    return p


def _tagged_for_stack(s3, bucket: str, stack: str) -> bool:
    try:
        tags = s3.get_bucket_tagging(Bucket=bucket).get("TagSet", [])
    except ClientError:
        return False
    return any(t.get("Key") == stack_names.STACK_TAG and t.get("Value") == stack
               for t in tags)


def remove_template_bucket(s3, st: dict, keep_bucket: bool) -> None:
    """Delete this stack's template objects (``<stack>/``) from the regional template
    bucket, and the bucket itself when deploy.py created it for this stack (state
    file or tag) and no other stack's objects are left in it."""
    bucket = st.get("template_bucket")
    if not bucket:
        info("No template bucket known; skipping.")
        return
    try:
        removed = artifacts.delete_prefix(s3, bucket, f"{st['stack_name']}/")
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in ("NoSuchBucket", "404"):
            info(f"Template bucket {bucket} does not exist.")
            return
        raise
    info(f"Removed {removed} template object(s) under s3://{bucket}/{st['stack_name']}/.")
    if keep_bucket:
        info("--keep-template-bucket set; leaving the bucket in place.")
        return
    if not (st.get("template_bucket_created")
            or _tagged_for_stack(s3, bucket, st["stack_name"])):
        info(f"Template bucket {bucket} was not created for this stack; leaving it "
             "(other stacks may use it).")
        return
    rest = s3.list_objects_v2(Bucket=bucket, MaxKeys=1).get("KeyCount", 0)
    if rest:
        info(f"Template bucket {bucket} still holds other stacks' objects; leaving it.")
        return
    empty_bucket(s3, bucket)
    delete_bucket(s3, bucket)


def run_inventory(session, st: dict, args) -> list:
    """Step 8: everything that could remain of the stack (scripts/inventory.py)."""
    account_id = session.client("sts").get_caller_identity()["Account"]
    found = inventory.Inventory(
        session, st["stack_name"], region=st.get("region") or args.region,
        account_id=account_id,
        environment=args.environment or st.get("environment") or "dev",
        template_bucket=st.get("template_bucket"),
        certificate_arns=[st["certificate_arn"]]
        if st.get("certificate_managed") and st.get("certificate_arn") else [],
        state_file=STATE_FILE,
    ).run()
    for item in found:
        warn(item.line())
    return found


def print_step_durations() -> None:
    print(f"\n{Color.BOLD}Step durations{Color.RESET}")
    for line in STEP_CLOCK.summary_lines():
        print(line)


def main(argv: list[str] | None = None) -> int:
    global STATE_FILE, DEADLINE, STEP_CLOCK
    args = build_parser().parse_args(argv)
    STATE_FILE = state_file_for(args.stack_name)
    if args.deadline_min < 1:
        err("--deadline-min must be at least 1.")
        return 2
    DEADLINE = deadlines.Deadline(args.deadline_min * 60, label="undeploy")
    STEP_CLOCK = deadlines.StepClock()

    try:
        session = deadlines.BoundedSession(
            boto3.Session(profile_name=args.profile, region_name=args.region))
        ident = session.client("sts").get_caller_identity()
        info(f"Authenticated as {ident['Arn']}")
    # A profile, credential or endpoint problem (BotoCoreError), a refusal
    # (ClientError), the deadline (a RuntimeError) or an answer without an Arn
    # (KeyError). Any other error type propagates and the run exits non-zero.
    except (BotoCoreError, ClientError, RuntimeError, KeyError) as exc:
        err(f"Could not establish an AWS session: {exc}")
        return 1

    s3 = session.client("s3")

    # Step 1 — load state / discover.
    with Step(1, "Load deployment state / discover resources"):
        st = load_state(args)
        if not st.get("region"):
            st["region"] = args.region
        discover_from_stack(session, st)
        info(f"  stack           {st['stack_name']}")
        info(f"  region          {st['region']}")
        info(f"  documents bucket {st.get('documents_bucket') or '<unknown>'}")
        info(f"  certificate     {st.get('certificate_arn') or '<none/unknown>'}")
        info(f"  artifacts bucket {st.get('artifacts_bucket') or '<unknown>'}")
        info(f"  template bucket {st.get('template_bucket') or '<unknown>'}")

    confirm(args, st)

    # Step 2 — empty the documents and artifacts directory buckets, so CloudFormation
    # can delete them with the stack (a directory bucket must be empty; it has no
    # versions, so ListObjectsV2 + DeleteObjects empties it).
    with Step(2, "Empty the documents and artifacts S3 directory buckets"):
        for key, label in (("documents_bucket", "Documents"),
                           ("artifacts_bucket", "Artifacts")):
            if st.get(key):
                empty_bucket(s3, st[key])
            else:
                info(f"No {label} bucket known; skipping.")

    # Step 3 — terminate the standalone Gemma-VL instance BEFORE the stack. It is not a
    # stack resource, but it holds an ENI in the stack's private subnet + security group,
    # so the stack delete (step 4) fails until this instance is fully terminated.
    with Step(3, "Terminate standalone Gemma-VL instance"):
        if args.keep_vl_instance:
            info("--keep-vl-instance set; leaving the VL instance running "
                 "(NOTE: the stack delete will fail while it holds the subnet/SG).")
        else:
            vl_id = resolve_vl_instance(session, st, args)
            if vl_id:
                terminate_vl_instance(session, vl_id)
            else:
                info("No standalone Gemma-VL instance found; skipping.")

    # Step 3b — close the LUKS data volumes (clean unmount before termination; the
    # volumes are part of their instances and are deleted with them).
    with Step("3b", "Close LUKS data volumes (Backend, Vault host)"):
        close_luks_volumes(session, st)

    # Step 3c — prod deploys protect instances, the ALB and the user pool; the user
    # has confirmed the teardown, so turn those off on THIS stack's resources.
    with Step("3c", "Turn off deletion protection on this stack's resources"):
        disable_deletion_protection(session, st["stack_name"])

    # Step 4 — delete the stack (a failure here is counted by Step, not fatal).
    with Step(4, "Delete CloudFormation stack"):
        delete_stack(session, st["stack_name"])

    # Step 5 — delete the imported ACM certificate (only after the stack is gone).
    with Step(5, "Delete imported ACM certificate"):
        delete_certificate(session, st)
        delete_tagged_certificates(session, st)

    # Step 6 — this stack's template objects; the regional template bucket only if it
    # was created for this stack and is otherwise empty.
    with Step(6, "Delete this stack's template objects (and its template bucket)"):
        remove_template_bucket(s3, st, args.keep_template_bucket)

    # Step 7 — remove the local state file (only if everything above succeeded).
    with Step(7, "Remove local deployment state file"):
        had_error = Step.errors > 0
        if had_error:
            warn(f"Leaving {STATE_FILE} in place because an earlier step failed; "
                 "resolve it and re-run undeploy.py.")
        else:
            if not STATE_FILE.is_file():
                info("No state file to remove.")
            else:
                try:
                    STATE_FILE.unlink()
                    info(f"Removed {STATE_FILE}.")
                except OSError as exc:
                    warn(f"Could not remove {STATE_FILE}: {exc}")

    # Step 8 — prove it: nothing of the stack may remain.
    leftovers: list = []
    if args.skip_inventory:
        with Step(8, "Inventory of what remains (skipped)"):
            info("--skip-inventory set.")
    else:
        with Step(8, "Inventory of what remains (scripts/inventory.py)"):
            leftovers = run_inventory(session, st, args)
            if leftovers:
                raise RuntimeError(f"{len(leftovers)} item(s) of stack {st['stack_name']} "
                                   "remain (listed above)")
            info(f"CLEAN stack={st['stack_name']}")

    print_step_durations()
    print()
    if Step.errors > 0:
        err("Teardown finished with errors — review the messages above and re-run if needed.")
        return 1
    ok("Teardown complete. All PII Firewall resources removed; the inventory is empty.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
