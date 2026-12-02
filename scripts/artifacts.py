# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Verified file delivery to the stack's hosts (used by scripts/deploy.py).

Every file deploy.py puts on a host (the app archive, host scripts, check scripts,
model env files, systemd units, the deploy CA certificate) travels like this:

1. The deploy machine computes its SHA-256 and size and uploads it to the stack's
   artifacts S3 directory bucket in the Local Zone under
   ``<stack>/<run id>/blobs/<sha256>`` (content-addressed, so a file shipped to
   several hosts is uploaded once per run). S3 checks the upload against the same
   SHA-256 (``ChecksumSHA256``; directory buckets accept SHA-256,
   https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-express-optimizing-performance.html).
   A directory bucket encrypts with SSE-S3 by default, so no SSE or storage-class
   argument is sent to it.
2. One SSM command on the host downloads it with a ReadOnly session of the instance
   role through the s3express gateway endpoint, and scripts/host/artifact_install.py
   (embedded in the same
   command) checks size and SHA-256 before anything is installed, then installs it
   with a write-to-temp-and-rename. A file that does not match is deleted and the step
   fails; it is never extracted, run or installed.

SSM therefore carries only the command, the object key, the size and the digest.
The one exception is a file marked ``inline``: a few hundred bytes sent in the
command itself (base64) and checked the same way, for content that must not be
stored in S3 (the Keycloak test user's password hash).

Secrets never travel this way. :func:`find_secret_content` refuses any file that
looks like it carries one (a private key, an AWS access key, a JWT, an assignment of
a long literal to a password/secret/token name), and the upload refuses it too.

Run prefixes: :meth:`ArtifactStore.prune_other_runs` deletes every object under
``<stack>/`` that belongs to another run; deploy.py calls it as soon as the stack
(and with it the bucket) exists, and undeploy.py empties the bucket before the stack
delete.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import secrets
import shlex
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

HOST_INSTALLER = Path(__file__).resolve().parent / "host" / "artifact_install.py"
# Content sent inside the SSM command instead of through S3 (see the module docstring).
MAX_INLINE_BYTES = 16 * 1024
# Downloads are retried on the host this many times, 5 s apart (an instance-role grant
# added by the same deploy can take seconds to apply), each bounded by the
# CLI's own connect/read timeouts.
FETCH_ATTEMPTS = 5

_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")
_DIRECTORY_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,40}--[a-z0-9-]+--x-s3$")
_RUN_ID_RE = re.compile(r"^\d{8}T\d{6}Z-[0-9a-f]{6}$")
_MODE_RE = re.compile(r"^0?[0-7]{3,4}$")
_HEREDOC_MANIFEST = "PIIFW_ARTIFACT_MANIFEST"
_HEREDOC_INSTALLER = "PIIFW_ARTIFACT_INSTALLER"

# Shapes of secret material. Each one names what it found, never the value.
_SECRET_SHAPES = (
    ("private key", re.compile(rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----")),
    ("AWS access key id", re.compile(rb"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("AWS secret access key assignment",
     re.compile(rb"(?i)aws_secret_access_key\s*[=:]\s*['\"]?[A-Za-z0-9/+]{40}")),
    ("JSON web token", re.compile(rb"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
    # NAME = "literal" / NAME: "literal", where NAME contains PASSWORD, SECRET, TOKEN
    # or API_KEY and the literal is long and mixes letters and digits ...
    ("credential assignment", re.compile(
        rb"(?i)\b\w*(?:PASSWORD|PASSWD|SECRET|TOKEN|API_KEY)\w*['\"]?\s*[=:]\s*['\"]"
        rb"(?=[A-Za-z0-9+/_-]*[0-9])(?=[A-Za-z0-9+/_-]*[A-Za-z])[A-Za-z0-9+/_-]{20,}['\"]")),
    # ... or an env-file line NAME=literal with such a name.
    ("credential assignment", re.compile(
        rb"(?m)^\s*(?:export\s+)?[A-Z0-9_]*(?:PASSWORD|PASSWD|SECRET|TOKEN|API_KEY)[A-Z0-9_]*="
        rb"(?=[A-Za-z0-9+/_-]*[0-9])(?=[A-Za-z0-9+/_-]*[A-Za-z])[A-Za-z0-9+/_-]{20,}\s*$")),
)


class ArtifactError(RuntimeError):
    """An artifact cannot be delivered (secret-shaped content, size, S3 error)."""


def find_secret_content(data: bytes) -> List[str]:
    """The kinds of secret-shaped content in ``data`` (empty when there is none)."""
    found: List[str] = []
    for kind, pattern in _SECRET_SHAPES:
        if kind not in found and pattern.search(data or b""):
            found.append(kind)
    return found


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def new_run_id(now: Optional[datetime] = None) -> str:
    now = now or datetime.now(timezone.utc)
    return f"{now.strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"


@dataclass(frozen=True)
class Artifact:
    """One file for one host: where it goes and what it must hash to."""

    dest: str
    sha256: str
    size: int
    mode: str
    name: str
    key: Optional[str] = None          # S3 object key (bucket delivery)
    inline_b64: Optional[str] = None   # base64 content (inline delivery)

    def manifest_entry(self, src: str) -> Dict[str, object]:
        return {"src": src, "dest": self.dest, "sha256": self.sha256, "size": self.size,
                "mode": self.mode, "name": self.name}


def _check_dest(dest: str) -> None:
    if (not dest.startswith("/") or "/../" in dest + "/" or dest.endswith("/")
            or any(c in dest for c in "\x00\n'\"$`\\")):
        raise ArtifactError(f"refusing destination path {dest!r}")


class ArtifactStore:
    """Uploads files for one deploy run to ``s3://<bucket>/<stack>/<run id>/``."""

    def __init__(self, s3, bucket: str, stack_name: str, region: str,
                 run_id: Optional[str] = None):
        if (not (_BUCKET_RE.match(bucket or "") or _DIRECTORY_BUCKET_RE.match(bucket or ""))
                or not stack_name or "/" in stack_name):
            raise ArtifactError("an artifacts bucket and a plain stack name are required")
        self.s3 = s3
        self.bucket = bucket
        self.stack_name = stack_name
        self.region = region
        self.run_id = run_id or new_run_id()
        if not _RUN_ID_RE.match(self.run_id):
            raise ArtifactError(f"bad run id {self.run_id!r}")
        self._uploaded: Dict[str, str] = {}

    @property
    def stack_prefix(self) -> str:
        return f"{self.stack_name}/"

    @property
    def run_prefix(self) -> str:
        return f"{self.stack_name}/{self.run_id}/"

    def put_object(self, key_suffix: str, data: bytes, content_type: str) -> str:
        """Upload ``data`` under this run's prefix with an S3-checked SHA-256."""
        key = self.run_prefix + key_suffix
        kwargs = {}
        if not is_directory_bucket(self.bucket):
            # A general-purpose bucket (the template bucket) is told SSE-S3
            # explicitly; a directory bucket takes no SSE or storage-class argument.
            kwargs["ServerSideEncryption"] = "AES256"
        self.s3.put_object(
            Bucket=self.bucket, Key=key, Body=data, ContentType=content_type,
            ChecksumSHA256=base64.b64encode(hashlib.sha256(data).digest()).decode("ascii"),
            **kwargs,
        )
        return key

    def delete_object(self, key: str) -> None:
        self.s3.delete_object(Bucket=self.bucket, Key=key)

    def artifact(self, dest: str, data: bytes, mode: str = "0644", name: str = "",
                 inline: bool = False) -> Artifact:
        """Describe (and, for bucket delivery, upload) one file for a host."""
        _check_dest(dest)
        if not _MODE_RE.match(mode):
            raise ArtifactError(f"bad file mode {mode!r} for {dest}")
        data = bytes(data)
        label = name or dest
        found = find_secret_content(data)
        if found and not inline:
            raise ArtifactError(f"refusing to upload {label}: it contains secret-shaped "
                                f"content ({', '.join(found)})")
        digest = sha256_hex(data)
        if inline:
            if len(data) > MAX_INLINE_BYTES:
                raise ArtifactError(f"{label} is {len(data)} bytes; inline delivery is "
                                    f"limited to {MAX_INLINE_BYTES}")
            return Artifact(dest=dest, sha256=digest, size=len(data), mode=mode, name=label,
                            inline_b64=base64.b64encode(data).decode("ascii"))
        key = self._uploaded.get(digest)
        if key is None:
            key = self.put_object(f"blobs/{digest}", data, "application/octet-stream")
            self._uploaded[digest] = key
        return Artifact(dest=dest, sha256=digest, size=len(data), mode=mode, name=label,
                        key=key)

    def prune_other_runs(self) -> int:
        """Delete every object under ``<stack>/`` outside this run. Returns the count."""
        return delete_prefix(self.s3, self.bucket, self.stack_prefix, keep=self.run_prefix)


def is_directory_bucket(bucket: str) -> bool:
    """S3 directory bucket names end in ``--x-s3``."""
    return (bucket or "").endswith("--x-s3")


def delete_prefix(s3, bucket: str, prefix: str, keep: Optional[str] = None) -> int:
    """Delete every object (and version) under ``prefix`` except those under ``keep``.

    Directory buckets have no versioning: ListObjectsV2 plus DeleteObjects.
    """
    if not prefix.endswith("/"):
        raise ArtifactError("a prefix to delete must end with '/'")
    doomed: List[Dict[str, str]] = []
    if is_directory_bucket(bucket):
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            doomed += [{"Key": o["Key"]} for o in page.get("Contents", [])
                       if not (keep and o["Key"].startswith(keep))]
        for i in range(0, len(doomed), 1000):
            s3.delete_objects(Bucket=bucket, Delete={"Objects": doomed[i:i + 1000],
                                                     "Quiet": True})
        return len(doomed)
    paginator = s3.get_paginator("list_object_versions")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for item in list(page.get("Versions", [])) + list(page.get("DeleteMarkers", [])):
            if keep and item["Key"].startswith(keep):
                continue
            entry = {"Key": item["Key"]}
            if item.get("VersionId") and item["VersionId"] != "null":
                entry["VersionId"] = item["VersionId"]
            doomed.append(entry)
    for i in range(0, len(doomed), 1000):
        s3.delete_objects(Bucket=bucket, Delete={"Objects": doomed[i:i + 1000], "Quiet": True})
    return len(doomed)


def _q(value: str) -> str:
    return shlex.quote(str(value))


def install_command(artifacts: Sequence[Artifact], *, bucket: str, region: str,
                    stage_dir: str) -> List[str]:
    """Shell lines (one SSM command) that fetch, verify and install ``artifacts``.

    Nothing is installed unless every file matches its size and SHA-256. The work
    directory is created fresh under ``stage_dir`` and removed on exit.
    """
    if not artifacts:
        raise ArtifactError("nothing to install")
    installer = HOST_INSTALLER.read_text(encoding="utf-8")
    manifest = json.dumps({"files": [a.manifest_entry(f"f{i}")
                                     for i, a in enumerate(artifacts)]}, sort_keys=True)
    for marker in (_HEREDOC_MANIFEST, _HEREDOC_INSTALLER):
        if marker in installer or marker in manifest:
            raise ArtifactError("heredoc marker collision")
    lines = [
        "set -euo pipefail",
        "umask 077",
        f"install -d -m 0755 {_q(stage_dir)}",
        f'WORK="$(mktemp -d {_q(stage_dir)}/.artifacts.XXXXXX)"',
        "trap 'rm -rf \"$WORK\"' EXIT",
    ]
    if any(a.key for a in artifacts):
        lines += [
            "command -v aws >/dev/null 2>&1 || dnf install -y -q awscli-2 >/dev/null",
            "piifw_fetch() {",
            "  local attempt",
            f"  for attempt in $(seq 1 {FETCH_ATTEMPTS}); do",
            "    if aws --cli-connect-timeout 10 --cli-read-timeout 60 s3 cp --only-show-errors "
            f"--no-progress --region {_q(region)} \"s3://{bucket}/$1\" \"$WORK/$2\"; then",
            "      return 0",
            "    fi",
            "    sleep 5",
            "  done",
            '  echo "ARTIFACT_FETCH_FAILED key=$1"',
            "  return 1",
            "}",
        ]
    for i, art in enumerate(artifacts):
        if art.inline_b64 is not None:
            lines.append(f"printf '%s' {_q(art.inline_b64)} | base64 -d > \"$WORK/f{i}\"")
        else:
            lines.append(f"piifw_fetch {_q(art.key)} f{i}")
    lines += [
        f"cat > \"$WORK/manifest.json\" <<'{_HEREDOC_MANIFEST}'",
        manifest,
        _HEREDOC_MANIFEST,
        f"python3 - \"$WORK\" <<'{_HEREDOC_INSTALLER}'",
        installer.rstrip("\n"),
        _HEREDOC_INSTALLER,
    ]
    return lines


def secret_findings(blobs: Iterable[tuple]) -> List[str]:
    """``"<name>: <kinds>"`` for every (name, bytes) pair that looks like a secret."""
    out = []
    for name, data in blobs:
        found = find_secret_content(data)
        if found:
            out.append(f"{name}: {', '.join(found)}")
    return out
