# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The LUKS data volumes are part of their instances.

CloudFormation creates a replacement instance before it deletes the original, so a
separate VolumeAttachment for the new instance would try to attach a volume the old
instance still holds ("vol-... is already attached to an instance"). The template
has no standalone volumes or attachments (tested in test_vault_luks_infra.py); here:

* the deploy finds the data volume through DescribeInstances (/dev/sdf), never the
  root device, and the host checks the NVMe serial and refuses the root disk;
* the migration step: before an update that removes standalone attachments, those
  volumes are unmounted (a mounted volume can hang in "busy" while
  CloudFormation detaches it in cleanup) and reopened if the update does not happen.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from deploy_test_support import (
    LEGACY_STACK_RESOURCES, REPO_ROOT, FakeSession, SsmRecorder, load_deploy,
)


_LUKS_SH = (REPO_ROOT / "scripts" / "luks" / "luks-volume.sh").read_text(encoding="utf-8")


@pytest.fixture
def deploy():
    return load_deploy("pii_fw_deploy_data_volumes")


def test_the_data_volume_id_comes_from_the_instance(deploy):
    assert deploy.data_volume_id(FakeSession(), "i-vault") == "vol-0bbbbbbbbbbbbbbb2"
    with pytest.raises(deploy.StepError, match="no /dev/sdf data volume"):
        deploy.data_volume_id(FakeSession(), "i-gliner")   # no data volume there


def test_the_host_matches_the_serial_and_refuses_the_root_disk():
    body = _LUKS_SH[_LUKS_SH.index("resolve_device() {"):_LUKS_SH.index("\n}\n",
                                                                       _LUKS_SH.index("resolve_device() {"))]
    assert 'local serial="${VOLUME_ID//-/}"' in body
    assert "nvme-Amazon_Elastic_Block_Store_${serial}" in body
    assert 'lsblk -dno SERIAL "$DEVICE"' in body and '== "$serial"' in body
    assert "findmnt -n -o SOURCE /" in body and "lsblk -no PKNAME" in body
    assert "is the root disk; refusing" in body
    assert "is not attached to this host" in body


# --------------------------------------------------------------------------- #
# The one-time migration off the standalone volumes
# --------------------------------------------------------------------------- #
def test_the_old_volumes_are_closed_before_the_migration_update(deploy, monkeypatch, capsys):
    rec = SsmRecorder(deploy, monkeypatch)
    closed = deploy.close_legacy_data_volumes(FakeSession(), "pii-firewall")
    assert closed == ["i-backend", "i-vault"]
    runs = [r for r in rec.runs if r.comment == "pii-fw-luks-close-migration"]
    assert [r.instance for r in runs] == ["i-backend", "i-vault"]
    text = runs[0].text
    assert 'systemctl stop "pii-firewall-luks@$name.service"' in text
    assert "STILL_MOUNTED" in text and "STILL_OPEN" in text
    assert "DISCARDED" in capsys.readouterr().err


def test_nothing_is_closed_on_a_stack_without_the_old_volumes(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    current = [r for r in LEGACY_STACK_RESOURCES if "Attachment" not in r["LogicalResourceId"]]
    assert deploy.close_legacy_data_volumes(FakeSession(stack_resources=current), "x") == []
    assert rec.runs == []


def test_a_volume_that_will_not_unmount_refuses_the_update_and_reopens(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    calls = []
    monkeypatch.setattr(deploy, "reopen_legacy_data_volumes",
                        lambda session, ids: calls.append(list(ids)))
    real_run = deploy.ssm_run

    def run(ssm, instance_id, commands, timeout=1800, comment=""):
        if instance_id == "i-vault" and comment == "pii-fw-luks-close-migration":
            return "Failed", "STILL_MOUNTED=/var/lib/pgsql", ""
        return real_run(ssm, instance_id, commands, timeout, comment)

    monkeypatch.setattr(deploy, "ssm_run", run)
    with pytest.raises(deploy.StepError, match="Could not unmount the data volume on VaultInstance"):
        deploy.close_legacy_data_volumes(FakeSession(), "pii-firewall")
    assert calls == [["i-backend"]]


class _UpdateCfn:
    def __init__(self, fail=None):
        self.fail = fail
        self.updated = False

    def describe_stacks(self, StackName):
        return {"Stacks": [{"StackStatus": "UPDATE_ROLLBACK_COMPLETE", "Parameters": []}]}

    def update_stack(self, **kwargs):
        self.updated = True
        if self.fail:
            raise self.fail


@pytest.mark.parametrize("outcome", ["ok", "rolled_back", "no_updates"])
def test_deploy_stack_closes_first_and_reopens_only_if_nothing_changed(deploy, monkeypatch,
                                                                       outcome):
    deploy.state["certificate_arn"] = "arn:aws:acm:eu-central-1:111122223333:certificate/x"
    order, reopened = [], []
    monkeypatch.setattr(deploy, "close_legacy_data_volumes",
                        lambda session, stack: order.append("close") or ["i-vault"])
    monkeypatch.setattr(deploy, "reopen_legacy_data_volumes",
                        lambda session, ids: reopened.append(list(ids)))
    fail = None
    if outcome == "no_updates":
        fail = deploy.ClientError({"Error": {"Code": "ValidationError",
                                             "Message": "No updates are to be performed."}},
                                  "UpdateStack")
    cfn = _UpdateCfn(fail)

    def wait(cfn_, name, stack):
        order.append("wait")
        if outcome == "rolled_back":
            raise deploy.StepError("Stack update failed: UPDATE_ROLLBACK_COMPLETE")

    monkeypatch.setattr(deploy, "_wait", wait)
    session = SimpleNamespace(client=lambda name: cfn)
    args = SimpleNamespace(stack_name="pii-firewall", environment="dev",
                           identity_provider="cognito",
                           allow_identity_provider_switch=False)
    if outcome == "rolled_back":
        with pytest.raises(deploy.StepError):
            deploy.deploy_stack(session, args, "https://b/t.yaml")
    else:
        deploy.deploy_stack(session, args, "https://b/t.yaml")
    assert order[0] == "close" and cfn.updated
    assert reopened == ([] if outcome == "ok" else [["i-vault"]])


def test_undeploy_has_no_volume_detach_or_delete_step():
    src = (REPO_ROOT / "scripts" / "undeploy.py").read_text(encoding="utf-8")
    for call in ("detach_volume", "delete_volume", "VolumeAttachment"):
        assert call not in src, call
