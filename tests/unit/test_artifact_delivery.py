# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Verified file delivery: manifest, host-side verification, atomic installs.

* scripts/artifacts.py records each file's SHA-256 and size, uploads it with an
  S3-checked SHA-256 and SSE-S3, and builds the one SSM command that installs it.
* scripts/host/artifact_install.py (run on the host) refuses a truncated or altered
  file before installing anything, and installs by rename so a failed check keeps
  the previous version.
* deploy.py's step 7 verifies the archive again, builds the release and the venv
  before it switches, and switches back when the new release is unhealthy.
* The artifacts bucket is private, TLS-only and encrypted; the instance roles may
  only read the stack's prefix.
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import os
import re
import tarfile

import pytest

from deploy_test_support import REPO_ROOT, load_deploy, load_template
import artifacts


ARTIFACTS_PATH = REPO_ROOT / "scripts" / "artifacts.py"
DEPLOY_SOURCE = (REPO_ROOT / "scripts" / "deploy.py").read_text(encoding="utf-8")
INSTALLER_PATH = REPO_ROOT / "scripts" / "host" / "artifact_install.py"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The same module object deploy.py imports (scripts/ is on its import path).

installer = _load(INSTALLER_PATH, "pii_fw_artifact_install_under_test")


class FakeS3:
    def __init__(self, objects=None):
        self.puts = []
        self.objects = dict(objects or {})
        self.deleted = []

    def put_object(self, **kw):
        body = kw["Body"]
        expected = base64.b64encode(hashlib.sha256(body).digest()).decode()
        assert kw["ChecksumSHA256"] == expected
        self.puts.append(kw)
        self.objects[kw["Key"]] = body

    def get_paginator(self, name):
        assert name == "list_object_versions"
        fake = self

        class _P:
            def paginate(self, Bucket, Prefix):
                return [{"Versions": [{"Key": k, "VersionId": "null"}
                                      for k in sorted(fake.objects) if k.startswith(Prefix)]}]
        return _P()

    def delete_objects(self, Bucket, Delete):
        for obj in Delete["Objects"]:
            self.deleted.append(obj["Key"])
            self.objects.pop(obj["Key"], None)


def _store(s3=None):
    return artifacts.ArtifactStore(s3 or FakeS3(), "pii-firewall-cfn-artifacts-111122223333-eu-central-1",
                                   "pii-fw-test", "eu-central-1",
                                   run_id="20261101T120000Z-abc123")


# --------------------------------------------------------------------------- #
# Manifest + upload
# --------------------------------------------------------------------------- #
def test_the_manifest_records_sha256_and_size_and_s3_checks_the_upload():
    s3 = FakeS3()
    store = _store(s3)
    data = b"#!/bin/bash\necho hello\n"
    art = store.artifact("/var/lib/pii-firewall/stage/x.sh", data, "0755")
    assert art.sha256 == hashlib.sha256(data).hexdigest() and art.size == len(data)
    assert art.key == f"pii-fw-test/20261101T120000Z-abc123/blobs/{art.sha256}"
    (put,) = s3.puts
    assert put["ServerSideEncryption"] == "AES256"
    entry = art.manifest_entry("f0")
    assert entry == {"src": "f0", "dest": "/var/lib/pii-firewall/stage/x.sh",
                     "sha256": art.sha256, "size": len(data), "mode": "0755",
                     "name": "/var/lib/pii-firewall/stage/x.sh"}


def test_the_same_content_is_uploaded_once_per_run():
    s3 = FakeS3()
    store = _store(s3)
    store.artifact("/a/one.py", b"same")
    store.artifact("/b/two.py", b"same")
    assert len(s3.puts) == 1


def test_inline_delivery_never_touches_s3_and_is_size_limited():
    s3 = FakeS3()
    store = _store(s3)
    art = store.artifact("/var/lib/x/user.json", b'{"a": 1}', "0600", inline=True)
    assert art.key is None and base64.b64decode(art.inline_b64) == b'{"a": 1}'
    assert s3.puts == []
    with pytest.raises(artifacts.ArtifactError):
        store.artifact("/var/lib/x/big.json", b"x" * (artifacts.MAX_INLINE_BYTES + 1),
                       inline=True)


@pytest.mark.parametrize("dest", ["relative/path", "/etc/../etc/passwd", "/x/", "/x\ny",
                                  "/x'y", "/x$(id)"])
def test_unsafe_destinations_are_refused(dest):
    with pytest.raises(artifacts.ArtifactError):
        _store().artifact(dest, b"x")


def test_old_run_prefixes_are_pruned_and_the_current_run_is_kept():
    s3 = FakeS3({
        "pii-fw-test/20261031T000000Z-000000/blobs/a": b"1",
        "pii-fw-test/2026-old-template.yaml": b"2",
        "pii-fw-test/20261101T120000Z-abc123/blobs/b": b"3",
        "pii-fw-test-kc/20261031T000000Z-000000/blobs/c": b"4",
    })
    assert _store(s3).prune_other_runs() == 2
    assert sorted(s3.objects) == ["pii-fw-test-kc/20261031T000000Z-000000/blobs/c",
                                  "pii-fw-test/20261101T120000Z-abc123/blobs/b"]
    with pytest.raises(artifacts.ArtifactError):
        artifacts.delete_prefix(s3, "b", "pii-fw-test")


# --------------------------------------------------------------------------- #
# No secret-shaped content in any artifact
# --------------------------------------------------------------------------- #
def _jwt_shape() -> bytes:
    """A JWT-shaped value built at run time (header.payload.signature)."""
    def part(raw: bytes) -> bytes:
        return base64.urlsafe_b64encode(raw).rstrip(b"=")

    return b".".join([part(b'{"alg":"RS256","typ":"JWT"}'), part(b'{"sub":"e2e-shape-test"}'),
                      part(os.urandom(24))])


_PEM_KEY = b"-----BEGIN " + b"PRIVATE KEY-----"


@pytest.mark.parametrize("blob,kind", [
    (_PEM_KEY.replace(b"BEGIN ", b"BEGIN RSA ") + b"\nMIIE\n", "private key"),
    (_PEM_KEY + b"\nMIIE\n", "private key"),
    (b"key=AKIA" + b"ABCDEFGHIJKLMNOP", "AWS access key id"),
    (_jwt_shape(), "JSON web token"),
    (b"DB_PASSWORD=" + b"Zx81Qp0Lm2Ws7Ed4Rf6Tg", "credential assignment"),
    (b'client_secret = "' + b"k3J9sD0fL2mN8pQ4rT6vX1z" + b'"', "credential assignment"),
])
def test_the_secret_guard_finds_each_shape(blob, kind):
    assert kind in artifacts.find_secret_content(blob)
    with pytest.raises(artifacts.ArtifactError, match="secret-shaped"):
        _store().artifact("/etc/x.env", blob)


@pytest.mark.parametrize("blob", [
    b"COGNITO_M2M_CLIENT_ID=4f8a2c\n", b"VAULT_CLIENT_KEY=/etc/pii-firewall/tls/vault-client.key",
    b'KC_BOOTSTRAP_ADMIN_PASSWORD="$(openssl rand -hex 24)"',
    b"password = os.environ.get('TEST_USER_PASSWORD')",
    b"-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\n",
])
def test_the_secret_guard_passes_public_values(blob):
    assert artifacts.find_secret_content(blob) == []


def test_no_file_in_the_app_archive_or_the_shipped_scripts_looks_like_a_secret():
    deploy = load_deploy("pii_fw_deploy_artifact_scan")
    blobs = []
    with tarfile.open(fileobj=io.BytesIO(deploy._build_app_tarball()), mode="r:gz") as tar:
        for member in tar.getmembers():
            if member.isfile():
                blobs.append((member.name, tar.extractfile(member).read()))
    for folder in ("inference-auth", "db-auth", "pii-detect", "backend-checks", "luks",
                   "vault", "keycloak", "host"):
        for path in sorted((REPO_ROOT / "scripts" / folder).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                blobs.append((str(path.relative_to(REPO_ROOT)), path.read_bytes()))
    blobs.append(("gliner server", deploy._GLINER_SERVER_PY.encode()))
    blobs.append(("auth middleware", (REPO_ROOT / "backend" / "auth_middleware.py").read_bytes()))
    assert artifacts.secret_findings(blobs) == []


# --------------------------------------------------------------------------- #
# The host installer (scripts/host/artifact_install.py)
# --------------------------------------------------------------------------- #
def _stage(tmp_path, files):
    """files: list of (src name, bytes on disk, manifest bytes, dest)."""
    work = tmp_path / "work"
    work.mkdir()
    entries = []
    for src, on_disk, expected, dest in files:
        (work / src).write_bytes(on_disk)
        entries.append({"src": src, "dest": str(dest), "size": len(expected), "mode": "0640",
                        "sha256": hashlib.sha256(expected).hexdigest(), "name": dest.name})
    (work / "manifest.json").write_text(json.dumps({"files": entries}))
    return work


def test_a_truncated_download_is_refused_deleted_and_nothing_is_installed(tmp_path):
    good, full = tmp_path / "ok.sh", b"#!/bin/bash\necho ready\n" * 50
    dest = tmp_path / "app" / "install.sh"
    dest.parent.mkdir()
    dest.write_bytes(b"previous version\n")
    work = _stage(tmp_path, [("f0", b"one", b"one", good),
                             ("f1", full[: len(full) // 2], full, dest)])
    out = io.StringIO()
    assert installer.run(str(work), out) == 2
    lines = out.getvalue().splitlines()
    assert lines == ["ARTIFACT_REJECTED name=install.sh reason=size "
                     f"expected_size={len(full)}"]
    assert not (work / "f1").exists()
    assert dest.read_bytes() == b"previous version\n"
    assert not good.exists(), "nothing may be installed when one file fails"


def test_an_altered_file_of_the_right_size_is_refused(tmp_path):
    dest = tmp_path / "unit.service"
    work = _stage(tmp_path, [("f0", b"abcd", b"abce", dest)])
    out = io.StringIO()
    assert installer.run(str(work), out) == 2
    assert "reason=sha256" in out.getvalue() and not dest.exists()


def test_verified_files_replace_the_old_version_by_rename_with_mode_and_owner(tmp_path):
    dest = tmp_path / "etc" / "x.conf"
    dest.parent.mkdir()
    dest.write_bytes(b"old")
    work = _stage(tmp_path, [("f0", b"new content", b"new content", dest)])
    out = io.StringIO()
    assert installer.run(str(work), out) == 0
    assert dest.read_bytes() == b"new content"
    assert oct(dest.stat().st_mode & 0o777) == "0o640"
    assert "ARTIFACT_INSTALLED name=x.conf" in out.getvalue()
    assert "ARTIFACTS_OK files=1" in out.getvalue()
    assert [p.name for p in dest.parent.iterdir()] == ["x.conf"], "no temporary file left"


def test_new_destination_directories_are_0755_whatever_the_callers_umask(tmp_path):
    dest = tmp_path / "opt" / "app" / "server.py"
    work = _stage(tmp_path, [("f0", b"x", b"x", dest)])
    previous = os.umask(0o077)
    try:
        assert installer.run(str(work), io.StringIO()) == 0
        assert os.umask(0o077) == 0o077, "the caller's umask is restored"
    finally:
        os.umask(previous)
    assert oct(dest.parent.stat().st_mode & 0o777) == "0o755"
    assert oct((tmp_path / "opt").stat().st_mode & 0o777) == "0o755"


def test_an_identical_file_is_left_untouched(tmp_path):
    dest = tmp_path / "same.py"
    dest.write_bytes(b"same")
    before = dest.stat().st_ino
    work = _stage(tmp_path, [("f0", b"same", b"same", dest)])
    out = io.StringIO()
    assert installer.run(str(work), out) == 0
    assert "ARTIFACT_UNCHANGED" in out.getvalue() and dest.stat().st_ino == before


def test_a_failed_copy_keeps_the_previous_version(tmp_path, monkeypatch):
    dest = tmp_path / "keep.sh"
    dest.write_bytes(b"previous")
    work = _stage(tmp_path, [("f0", b"next", b"next", dest)])
    real = installer.verify_file
    calls = []

    def flaky(path, size, sha):
        calls.append(path)
        # The download verifies; the copy next to the destination does not.
        return "sha256" if os.path.basename(path).startswith(".keep.sh.piifw-") else real(
            path, size, sha)

    monkeypatch.setattr(installer, "verify_file", flaky)
    out = io.StringIO()
    assert installer.run(str(work), out) == 3
    assert dest.read_bytes() == b"previous"
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".keep")) == []
    assert "ARTIFACT_INSTALL_FAILED name=keep.sh" in out.getvalue()


@pytest.mark.parametrize("bad", [
    {"dest": "relative"}, {"sha256": "zz"}, {"size": -1}, {"mode": "999"}, {"src": "../x"},
])
def test_a_bad_manifest_is_refused_before_any_check(tmp_path, bad):
    dest = tmp_path / "x"
    work = _stage(tmp_path, [("f0", b"x", b"x", dest)])
    manifest = json.loads((work / "manifest.json").read_text())
    manifest["files"][0].update(bad)
    (work / "manifest.json").write_text(json.dumps(manifest))
    out = io.StringIO()
    assert installer.run(str(work), out) == 2
    assert out.getvalue().startswith("ARTIFACT_REJECTED name=manifest")
    assert not dest.exists()


def test_the_installer_runs_on_the_hosts_system_python():
    """AL2023's /usr/bin/python3 is 3.9: no 3.10+ syntax, standard library only."""
    source = INSTALLER_PATH.read_text()
    import ast

    ast.parse(source, feature_version=(3, 9))
    imports = set(re.findall(r"^import (\w+)|^from (\w+)", source, re.M))
    assert {n for pair in imports for n in pair if n} <= {"hashlib", "json", "os", "re",
                                                          "sys", "tempfile"}


# --------------------------------------------------------------------------- #
# The SSM command
# --------------------------------------------------------------------------- #
def test_the_install_command_carries_keys_and_digests_never_the_content():
    store = _store()
    data = b"print('payload body marker')\n"
    art = store.artifact("/var/lib/pii-firewall/stage/checks/x.py", data, "0700")
    secret_file = store.artifact("/var/lib/pii-firewall/stage/keycloak/u.json", b"{}", "0600",
                                 inline=True)
    cmd = "\n".join(artifacts.install_command([art, secret_file], bucket=store.bucket,
                                              region="eu-central-1",
                                              stage_dir="/var/lib/pii-firewall/stage"))
    assert "payload body marker" not in cmd
    assert f"piifw_fetch {art.key} f0" in cmd
    assert art.sha256 in cmd and f'"size": {len(data)}' in cmd
    assert "base64 -d > \"$WORK/f1\"" in cmd
    assert "python3 - \"$WORK\" <<'PIIFW_ARTIFACT_INSTALLER'" in cmd
    assert INSTALLER_PATH.read_text().strip() in cmd
    assert cmd.startswith("set -euo pipefail")
    assert "trap 'rm -rf \"$WORK\"' EXIT" in cmd


def test_deploy_reports_a_rejected_file_and_keeps_the_previous_version(monkeypatch):
    deploy = load_deploy("pii_fw_deploy_put_rejected")
    monkeypatch.setattr(deploy, "ARTIFACTS", _store())
    monkeypatch.setattr(deploy, "ssm_run", lambda *a, **k: (
        "Failed", "ARTIFACT_REJECTED name=/x/y.sh reason=size expected_size=9\n", ""))
    with pytest.raises(deploy.StepError) as raised:
        deploy.ssm_put_file(object(), "i-0123456789abcdef0", "/x/y.sh", b"123456789", "0755")
    assert "ARTIFACT_REJECTED" in str(raised.value)
    assert "keeps its previous content" in raised.value.suggestion


def test_deploy_uses_the_file_delivery_timeout(monkeypatch):
    deploy = load_deploy("pii_fw_deploy_put_timeout")
    monkeypatch.setattr(deploy, "ARTIFACTS", _store())
    seen = {}

    def run(ssm, iid, cmd, timeout, comment=""):
        seen["timeout"] = timeout
        return "Success", "ARTIFACTS_OK files=1", ""

    monkeypatch.setattr(deploy, "ssm_run", run)
    deploy.ssm_put_file(object(), "i-0123456789abcdef0", "/x/y.sh", b"x")
    assert seen["timeout"] == deploy.TIMEOUTS["file_delivery"]


# --------------------------------------------------------------------------- #
# Step 7: atomic app install
# --------------------------------------------------------------------------- #
def test_the_app_install_verifies_builds_then_switches_and_rolls_back():
    deploy = load_deploy("pii_fw_deploy_app_install")
    lines = deploy._app_install_cmds("a" * 64, "b" * 64, "c" * 16)
    text = "\n".join(lines)
    order = [text.index(marker) for marker in (
        'verify "$STAGE/app.tgz"',          # 1. verified before use
        'tar xzf "$STAGE/app.tgz" -C "$TMP"',  # 2. extracted into a fresh staging dir
        'mv -T "$TMP" "$RELEASES/$REL"',     #    renamed into place when complete
        '.piifw-venv-ok"\nfi',               # 3. venv complete
        'switch_link "$APP_LINK" "$RELEASES/$REL"',  # 4. only then the switch
        'systemctl restart "$SERVICE"',      #    and the restart
        'switch_link "$APP_LINK" "$PREV_APP"',       #    roll back when unhealthy
    )]
    assert order == sorted(order)
    assert 'mv -Tf "$1.piifw-new" "$1"' in text, "the link is replaced by a rename"
    assert 'test -f "$TMP/orchestrator/app.py"' in text
    assert text.count("restart") >= 2 and "APP_ROLLED_BACK" in text
    # Nothing is extracted over the live directory any more.
    assert f"-C {deploy.BACKEND_APP_DIR}" not in text


def test_the_release_and_venv_ids_are_content_hashes(monkeypatch):
    deploy = load_deploy("pii_fw_deploy_app_ids")
    sent = []
    monkeypatch.setattr(deploy, "wait_for_ssm", lambda *a, **k: None)
    monkeypatch.setattr(deploy, "ssm_put_file", lambda ssm, iid, path, data, mode="0644",
                        comment="", inline=False: sent.append((path, bytes(data))))
    monkeypatch.setattr(deploy, "ssm_run", lambda ssm, iid, cmd, timeout, comment="": (
        "Success", "APP_RELEASE=x VENV=y\nactive", ""))
    monkeypatch.setattr(deploy, "save_state", lambda: None)

    class _S:
        def client(self, name):
            return object()

    deploy.deploy_app(_S(), None, "i-backend")
    (archive,) = [d for p, d in sent if p.endswith("/app.tgz")]
    assert deploy.state["backend_release"] == hashlib.sha256(archive).hexdigest()[:16]
    reqs = deploy.REQUIREMENTS_FILE.read_bytes()
    assert deploy.state["backend_venv"] == hashlib.sha256(
        deploy._venv_inputs(reqs)).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# The template bucket (regional, template only)
# --------------------------------------------------------------------------- #
def test_the_template_bucket_policy_denies_every_non_tls_request():
    deploy = load_deploy("pii_fw_deploy_bucket_policy")
    policy = deploy.template_bucket_policy("b-1")
    (st,) = policy["Statement"]
    assert st["Effect"] == "Deny" and st["Principal"] == "*" and st["Action"] == "s3:*"
    assert st["Resource"] == ["arn:aws:s3:::b-1", "arn:aws:s3:::b-1/*"]
    assert st["Condition"] == {"Bool": {"aws:SecureTransport": "false"}}


class _BucketS3:
    def __init__(self, policy=None):
        self.calls = {}
        self.policy = policy

    def put_public_access_block(self, **kw):
        self.calls["pab"] = kw

    def put_bucket_encryption(self, **kw):
        self.calls["enc"] = kw

    def get_bucket_policy(self, Bucket):
        if self.policy is None:
            from botocore.exceptions import ClientError
            raise ClientError({"Error": {"Code": "NoSuchBucketPolicy"}}, "GetBucketPolicy")
        return {"Policy": json.dumps(self.policy)}

    def put_bucket_policy(self, **kw):
        self.calls["policy"] = json.loads(kw["Policy"])


def test_the_template_bucket_is_private_encrypted_and_tls_only():
    deploy = load_deploy("pii_fw_deploy_bucket_harden")
    s3 = _BucketS3()
    deploy.harden_template_bucket(s3, "b-1")
    assert all(s3.calls["pab"]["PublicAccessBlockConfiguration"].values())
    (rule,) = s3.calls["enc"]["ServerSideEncryptionConfiguration"]["Rules"]
    assert rule["ApplyServerSideEncryptionByDefault"]["SSEAlgorithm"] == "AES256"
    assert s3.calls["policy"] == deploy.template_bucket_policy("b-1")


def test_an_existing_bucket_policy_keeps_its_statements_and_gains_the_tls_deny():
    deploy = load_deploy("pii_fw_deploy_bucket_merge")
    other = {"Sid": "Other", "Effect": "Deny", "Principal": "*", "Action": "s3:DeleteBucket",
             "Resource": "arn:aws:s3:::b-1"}
    s3 = _BucketS3({"Version": "2012-10-17", "Statement": [other]})
    deploy.harden_template_bucket(s3, "b-1")
    sids = [st.get("Sid") for st in s3.calls["policy"]["Statement"]]
    assert sids == ["Other", deploy.TEMPLATE_TLS_SID]
    s3 = _BucketS3(deploy.template_bucket_policy("b-1"))
    deploy.harden_template_bucket(s3, "b-1")
    assert "policy" not in s3.calls, "a converged bucket is left alone"


def _stack_op(monkeypatch, fail: bool):
    deploy = load_deploy(f"pii_fw_deploy_template_cleanup_{fail}")
    s3 = FakeS3()
    store = artifacts.ArtifactStore(s3, "pii-firewall-cfn-artifacts-111122223333-eu-central-1",
                                    "pii-fw-test", "eu-central-1")
    monkeypatch.setattr(deploy, "TEMPLATE_STORE", store)
    deleted = []
    monkeypatch.setattr(s3, "delete_object", lambda Bucket, Key: deleted.append(Key),
                        raising=False)
    deploy.upload_template(None, type("A", (), {"region": "eu-central-1"})(), store.bucket)
    key = deploy.state["template_key"]

    def operation(session, args, url):
        if fail:
            raise deploy.StepError("the stack rolled back")

    monkeypatch.setattr(deploy, "_deploy_stack", operation)
    return deploy, key, deleted


@pytest.mark.parametrize("fail", [False, True])
def test_the_template_object_is_deleted_when_the_stack_operation_ends(monkeypatch, fail):
    deploy, key, deleted = _stack_op(monkeypatch, fail)
    if fail:
        with pytest.raises(deploy.StepError):
            deploy.deploy_stack(None, None, "https://x")
    else:
        deploy.deploy_stack(None, None, "https://x")
    assert deleted == [key] and deploy.state["template_key"] is None


def test_the_template_upload_names_sse_s3_on_the_regional_bucket():
    s3 = FakeS3()
    store = artifacts.ArtifactStore(s3, "pii-firewall-cfn-artifacts-111122223333-eu-central-1",
                                    "pii-fw-test", "eu-central-1")
    store.put_object("pii-firewall-stack.yaml", b"x", "application/x-yaml")
    assert s3.puts[0]["ServerSideEncryption"] == "AES256"


# --------------------------------------------------------------------------- #
# The artifacts directory bucket and the instance-role grant
# --------------------------------------------------------------------------- #
DIR_BUCKET = "pii-fw-test-art-111122223333--euc1-ist1-az1--x-s3"


def test_no_storage_class_or_sse_argument_on_a_directory_bucket_put():
    s3 = FakeS3()
    store = artifacts.ArtifactStore(s3, DIR_BUCKET, "pii-fw-test", "eu-central-1")
    store.artifact("/opt/x.py", b"print(1)\n")
    (put,) = s3.puts
    assert "ServerSideEncryption" not in put and "StorageClass" not in put
    assert put["ChecksumSHA256"]
    source = ARTIFACTS_PATH.read_text()
    assert "StorageClass" not in source.split("def put_object", 1)[1].split("def ", 1)[0]


class _DirS3:
    """A directory bucket: ListObjectsV2 only (no versions)."""

    def __init__(self, keys):
        self.keys = set(keys)

    def get_paginator(self, name):
        assert name == "list_objects_v2", "directory buckets have no object versions"
        fake = self

        class _P:
            def paginate(self, Bucket, Prefix):
                return [{"Contents": [{"Key": k} for k in sorted(fake.keys)
                                      if k.startswith(Prefix)]}]
        return _P()

    def delete_objects(self, Bucket, Delete):
        for obj in Delete["Objects"]:
            assert "VersionId" not in obj
            self.keys.discard(obj["Key"])


def test_old_runs_in_the_directory_bucket_are_pruned_without_versions():
    s3 = _DirS3({"pii-fw-test/20261031T000000Z-000000/blobs/a",
                 "pii-fw-test/20261101T120000Z-abc123/blobs/b"})
    store = artifacts.ArtifactStore(s3, DIR_BUCKET, "pii-fw-test", "eu-central-1",
                                    run_id="20261101T120000Z-abc123")
    assert store.prune_other_runs() == 1
    assert s3.keys == {"pii-fw-test/20261101T120000Z-abc123/blobs/b"}


def test_artifacts_are_prepared_after_step_6_and_before_any_delivery(monkeypatch):
    deploy = load_deploy("pii_fw_deploy_artifacts_order")
    src = DEPLOY_SOURCE
    main = src[src.index("def main("):]
    assert (main.index('with Step(6,') < main.index("prepare_artifacts(session, args, outputs)")
            < main.index('with Step("6a"'))
    # Delivering a file before that refuses to run.
    with pytest.raises(deploy.StepError, match="artifacts"):
        deploy.ssm_put_file(object(), "i-1", "/x/y", b"x")
    # prepare_artifacts takes the stack output and uploads the app archive.
    s3 = FakeS3()

    class Session:
        def client(self, name):
            return s3

    class Args:
        stack_name, region, skip_app_deploy = "pii-fw-test", "eu-central-1", False

    monkeypatch.setattr(s3, "get_paginator", lambda name: _DirS3(set()).get_paginator(name),
                        raising=False)
    deploy.prepare_artifacts(Session(), Args(), {"ArtifactsBucketName": DIR_BUCKET})
    assert deploy.ARTIFACTS.bucket == DIR_BUCKET
    assert deploy.APP_ARCHIVE and len(s3.puts) == 1
    with pytest.raises(deploy.StepError, match="ArtifactsBucketName"):
        deploy.prepare_artifacts(Session(), Args(), {"ArtifactsBucketName": "regional-bucket"})


def _role_statements(role):
    return [st for p in role["Properties"]["Policies"] if "PolicyDocument" in p
            for st in p["PolicyDocument"]["Statement"] if isinstance(st, dict)]


def test_the_artifacts_bucket_is_a_local_zone_directory_bucket_of_its_own():
    tpl = load_template()
    res = tpl["Resources"]
    bucket = res["ArtifactsBucket"]
    assert bucket["Type"] == "AWS::S3Express::DirectoryBucket"
    props = bucket["Properties"]
    assert props["DataRedundancy"] == "SingleLocalZone"
    assert props["LocationName"] == {"Ref": "AvailabilityZoneId"}
    assert props["LocationName"] == res["DocumentsBucket"]["Properties"]["LocationName"]
    assert props["BucketName"] == {
        "Sub": "${AWS::StackName}-art-${AWS::AccountId}--${AvailabilityZoneId}--x-s3"}
    assert props["BucketName"] != res["DocumentsBucket"]["Properties"]["BucketName"]
    assert tpl["Outputs"]["ArtifactsBucketName"]["Value"] == {"Ref": "ArtifactsBucket"}
    assert "ArtifactsBucketName" not in tpl["Parameters"]


def test_the_artifacts_bucket_policy_allows_this_account_over_tls_only():
    policy = load_template()["Resources"]["ArtifactsBucketPolicy"]["Properties"]
    assert policy["Bucket"] == {"Ref": "ArtifactsBucket"}
    allow, deny = policy["PolicyDocument"]["Statement"]
    assert allow == {"Sid": "SessionsForThisAccountOnly", "Effect": "Allow",
                     "Principal": {"AWS": {"Sub": "arn:${AWS::Partition}:iam::"
                                                  "${AWS::AccountId}:root"}},
                     "Action": "s3express:CreateSession",
                     "Resource": {"GetAtt": "ArtifactsBucket.Arn"}}
    assert deny["Effect"] == "Deny" and deny["Principal"] == "*"
    assert deny["Condition"] == {"NumericLessThan": {"s3express:TlsVersion": "1.2"}}


def test_host_roles_get_a_read_only_session_on_the_artifacts_bucket_only():
    tpl = load_template()
    expected = {"Sid": "ReadOnlySessionOnDeployArtifacts", "Effect": "Allow",
                "Action": "s3express:CreateSession",
                "Resource": {"GetAtt": "ArtifactsBucket.Arn"},
                "Condition": {"StringEquals": {"s3express:SessionMode": "ReadOnly"}}}
    for role in ("BackendRole", "PIIDetectionRole", "VaultRole", "KeycloakRole"):
        grants = [st for st in _role_statements(tpl["Resources"][role])
                  if "ArtifactsBucket" in json.dumps(st)]
        assert grants == [expected], role
    for name, res in tpl["Resources"].items():
        if res["Type"] != "AWS::IAM::Role":
            continue
        for st in _role_statements(res):
            actions = st["Action"] if isinstance(st["Action"], list) else [st["Action"]]
            assert not [a for a in actions if a.startswith("s3:")], (name, actions)
    assert "ArtifactsBucket" not in json.dumps(tpl["Resources"]["NatRole"])


def test_each_host_role_ships_logs_only_to_its_own_log_group():
    tpl = load_template()
    actions = ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents",
               "logs:DescribeLogStreams"]
    arn = "arn:${AWS::Partition}:logs:${AWS::Region}:${AWS::AccountId}:log-group:"
    expected_groups = {"NatRole": "/pii-firewall/nat/*",
                       "BackendRole": "/${AWS::StackName}/backend/*",
                       "PIIDetectionRole": "/${AWS::StackName}/pii-detect/*",
                       "VaultRole": "/${AWS::StackName}/vault/*",
                       "KeycloakRole": "/${AWS::StackName}/keycloak/*"}
    for role, group in expected_groups.items():
        grants = [st for st in _role_statements(tpl["Resources"][role])
                  if any(str(a).startswith("logs:") for a in
                         (st["Action"] if isinstance(st["Action"], list) else [st["Action"]]))]
        assert grants == [{"Sid": "ShipOwnLogs", "Effect": "Allow", "Action": actions,
                           "Resource": {"Sub": arn + group}}], role
    # No other role is granted CloudWatch Logs.
    for name, res in tpl["Resources"].items():
        if res["Type"] == "AWS::IAM::Role" and name not in expected_groups:
            assert '"logs:' not in json.dumps(res), name


def test_the_documents_bucket_grant_is_unchanged():
    tpl = load_template()
    docs = [st for st in _role_statements(tpl["Resources"]["BackendRole"])
            if "DocumentsBucket" in json.dumps(st)]
    assert docs == [{"Sid": "S3ExpressDocumentAccess", "Effect": "Allow",
                     "Action": "s3express:CreateSession",
                     "Resource": {"GetAtt": "DocumentsBucket.Arn"}}]
    for role in ("PIIDetectionRole", "VaultRole", "KeycloakRole"):
        assert "DocumentsBucket" not in json.dumps(tpl["Resources"][role])


def test_the_local_zone_private_route_table_has_the_s3express_gateway_endpoint():
    tpl = load_template()
    res = tpl["Resources"]
    (assoc,) = [r for r in res.values() if r["Type"] == "AWS::EC2::SubnetRouteTableAssociation"
                and r["Properties"]["SubnetId"] == {"Ref": "PrivateSubnetA"}]
    table = assoc["Properties"]["RouteTableId"]
    endpoint = res["S3ExpressGatewayEndpoint"]["Properties"]
    assert endpoint["VpcEndpointType"] == "Gateway"
    assert endpoint["ServiceName"] == {"Sub": "com.amazonaws.${AWS::Region}.s3express"}
    assert table in endpoint["RouteTableIds"]


def test_deploy_sends_no_artifacts_bucket_parameter():
    deploy = load_deploy("pii_fw_deploy_bucket_param")
    deploy.state["certificate_arn"] = "arn:aws:acm:eu-central-1:111122223333:certificate/x"
    deploy.state["artifacts_bucket"] = DIR_BUCKET

    class A:
        environment = "dev"
        identity_provider = "cognito"

    keys = {p["ParameterKey"] for p in deploy._stack_parameters(A())}
    assert "ArtifactsBucketName" not in keys
