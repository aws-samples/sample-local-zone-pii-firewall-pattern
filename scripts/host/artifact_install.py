# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Verify downloaded deploy artifacts and install them atomically (runs ON a host).

scripts/deploy.py embeds this file in the SSM command that delivers files to a host
(see scripts/artifacts.py). The shell part of that command downloads each file from
the private artifacts bucket into a fresh work directory; this script then:

1. checks EVERY file against the size and SHA-256 recorded on the deploy machine. A
   file that does not match is deleted, one ``ARTIFACT_REJECTED`` line names it, and
   the script exits 2 before anything is installed;
2. installs each file by copying it to a temporary name in the destination's own
   directory, checking the copy again, setting its mode (and the owner of the file it
   replaces), and renaming it over the destination (``os.replace`` is atomic on one
   file system). A destination that already holds the same bytes is left untouched.

A reader of a destination path therefore sees either the previous file or the new
one, never a partial file. The script uses only the Python standard library and runs
on the system ``python3`` of Amazon Linux 2023 (3.9).

Usage: python3 artifact_install.py <work dir>   (reads <work dir>/manifest.json)

Manifest: {"files": [{"src": "<name in work dir>", "dest": "/absolute/path",
                      "sha256": "<64 hex>", "size": <bytes>, "mode": "0644",
                      "name": "<label for messages>"}]}
"""
import hashlib
import json
import os
import re
import sys
import tempfile

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_MODE_RE = re.compile(r"^0?[0-7]{3,4}$")
_SRC_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_NAME_RE = re.compile(r"[^A-Za-z0-9._/@:+-]")
_CHUNK = 1024 * 1024


class ArtifactError(Exception):
    """A manifest entry or a file failed its check."""


def _label(entry):
    return _NAME_RE.sub("_", str(entry.get("name") or entry.get("dest") or "?"))[:120]


def _digest(path):
    """(size, sha256 hex) of the file at ``path``."""
    sha = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            block = handle.read(_CHUNK)
            if not block:
                break
            size += len(block)
            sha.update(block)
    return size, sha.hexdigest()


def validate_entry(entry):
    """Raise ArtifactError unless the manifest entry is well formed."""
    dest = entry.get("dest")
    if not isinstance(dest, str) or not dest.startswith("/") or "/../" in dest + "/" \
            or dest.endswith("/") or "\x00" in dest or "\n" in dest:
        raise ArtifactError("bad destination path")
    if not _SRC_RE.match(str(entry.get("src") or "")):
        raise ArtifactError("bad source name")
    if not _SHA_RE.match(str(entry.get("sha256") or "")):
        raise ArtifactError("bad sha256")
    if not isinstance(entry.get("size"), int) or entry["size"] < 0:
        raise ArtifactError("bad size")
    if not _MODE_RE.match(str(entry.get("mode") or "")):
        raise ArtifactError("bad mode")


def verify_file(path, size, sha256):
    """None when the file matches, else the reason ("absent", "size", "sha256")."""
    if not os.path.isfile(path):
        return "absent"
    got_size, got_sha = _digest(path)
    if got_size != size:
        return "size"
    if got_sha != sha256:
        return "sha256"
    return None


def install_file(src, dest, size, sha256, mode):
    """Copy ``src`` to a temporary file next to ``dest``, check it, rename it over
    ``dest``. Returns "installed" or "unchanged". Leaves ``dest`` as it was on any
    failure."""
    if os.path.isfile(dest) and verify_file(dest, size, sha256) is None:
        os.chmod(dest, int(mode, 8))
        return "unchanged"
    parent = os.path.dirname(dest)
    os.makedirs(parent, mode=0o755, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=parent, prefix="." + os.path.basename(dest) + ".piifw-")
    # On an error of any type the partial copy is deleted and the error propagates
    # (the caller reports it, or the process exits non-zero); ``dest`` keeps the
    # previous version.
    replaced = False
    try:
        with os.fdopen(fd, "wb") as out, open(src, "rb") as inp:
            while True:
                block = inp.read(_CHUNK)
                if not block:
                    break
                out.write(block)
            out.flush()
            os.fsync(out.fileno())
        reason = verify_file(tmp, size, sha256)
        if reason is not None:
            raise ArtifactError(f"copy failed its {reason} check")
        os.chmod(tmp, int(mode, 8))
        if os.path.exists(dest):
            st = os.stat(dest)
            os.chown(tmp, st.st_uid, st.st_gid)
        os.replace(tmp, dest)
        replaced = True
    finally:
        if not replaced and os.path.exists(tmp):
            os.unlink(tmp)
    return "installed"


def run(work_dir, out=sys.stdout):
    """Verify every manifest entry, then install them. Returns the exit code."""
    # Destination directories created here are 0755 like `mkdir -p` (file modes are
    # set explicitly per file).
    previous = os.umask(0o022)
    try:
        return _run(work_dir, out)
    finally:
        os.umask(previous)


def _run(work_dir, out):
    try:
        with open(os.path.join(work_dir, "manifest.json"), "r", encoding="utf-8") as handle:
            files = json.load(handle)["files"]
        for entry in files:
            validate_entry(entry)
    except (OSError, ValueError, KeyError, TypeError, ArtifactError) as exc:
        print(f"ARTIFACT_REJECTED name=manifest reason={type(exc).__name__}", file=out)
        return 2
    for entry in files:
        src = os.path.join(work_dir, entry["src"])
        reason = verify_file(src, entry["size"], entry["sha256"])
        if reason is not None:
            if os.path.exists(src):
                os.unlink(src)
            print(f"ARTIFACT_REJECTED name={_label(entry)} reason={reason} "
                  f"expected_size={entry['size']}", file=out)
            return 2
    for entry in files:
        try:
            result = install_file(os.path.join(work_dir, entry["src"]), entry["dest"],
                                  entry["size"], entry["sha256"], entry["mode"])
        except (OSError, ArtifactError) as exc:
            print(f"ARTIFACT_INSTALL_FAILED name={_label(entry)} "
                  f"reason={type(exc).__name__}", file=out)
            return 3
        print(f"ARTIFACT_{result.upper()} name={_label(entry)} "
              f"sha256={entry['sha256'][:12]}", file=out)
    print(f"ARTIFACTS_OK files={len(files)}", file=out)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: artifact_install.py <work dir>", file=sys.stderr)
        sys.exit(64)
    sys.exit(run(sys.argv[1]))
