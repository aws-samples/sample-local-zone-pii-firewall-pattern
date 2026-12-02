#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""SSM Run Command parameters for the E2E suite's host checks (used by scripts/e2e.sh).

scripts/e2e.sh does every AWS call and starts every process; this module only builds
the shell lines it sends with ``aws ssm send-command --parameters file://...`` and the
upload plan for the files those lines run. It starts no process and calls no AWS API,
so the unit tests can check every command it generates.

Delivery follows scripts/artifacts.py, the path scripts/deploy.py uses: each file the
checks run is uploaded to the stack's artifacts directory bucket with an S3-checked
SHA-256, fetched on the host with the instance role, and installed only after its size
and SHA-256 match. Before a check runs, its command checks the SHA-256 of every file it
is about to execute again and refuses to run a file that does not match.

Subcommands (all write JSON parameter files or TSV lines; none prints a secret):

  plan                          the host checks run before pytest: id, host, timeout
  on-demand <check>             host and timeout of a check pytest may request
  verify-params --host H        which of H's files are current (E2E_STAGE lines)
  install-params --host H --bucket B --region R --prefix P
                                fetch, verify and install H's files; prints the
                                upload plan (local path, key, SHA-256 base64)
  check-params --check ID [--arg A]
                                verify the files, then run scripts/host/e2e-check.sh
  kc-user-params --username U   create the Keycloak non-admin user (password from
                                E2E_NONADMIN_PASSWORD; only its PBKDF2 hash is sent)
  kc-delete-params --username U delete it
  cognito-user-input --pool P --username U --create-out F --password-out F
                                AdminCreateUser / AdminSetUserPassword input files
                                (password from E2E_NONADMIN_PASSWORD, files 0600)
  show-params FILE              the command lines of a parameter file (dry run)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import artifacts  # the delivery module next to this file


REPO = Path(__file__).resolve().parents[1]

STAGE_DIR = "/var/lib/pii-firewall/stage"
CHECKS_DIR = f"{STAGE_DIR}/checks"
HOST_CHECK = f"{CHECKS_DIR}/e2e-check.sh"
LUKS_SBIN = "/usr/local/sbin/pii-firewall-luks"
KEYCLOAK_SETUP = f"{STAGE_DIR}/keycloak/keycloak-setup.sh"
TLS_DIR = "/etc/pii-firewall/tls"
KEYCLOAK_REALM = "pii-firewall"
# The same PBKDF2 parameters scripts/deploy.py uses for the Keycloak test user.
KC_PBKDF2_ALGORITHM = "pbkdf2-sha512"
KC_PBKDF2_ITERATIONS = 210_000
E2E_USER_RE = re.compile(r"^e2e-[0-9a-f]{8}@pii-firewall\.local$")
NONADMIN_CREDENTIAL_VAR = "E2E_NONADMIN_PASSWORD"

# Seconds; each is the command's executionTimeout. scripts/e2e.sh also uses it for
# the SendCommand delivery timeout and polls for at most this plus a grace period.
TIMEOUTS = {
    "stage_verify": 60, "stage_install": 300, "kc_user": 300, "kc_delete": 180,
}


@dataclass(frozen=True)
class HostFile:
    src: str            # path in the repo
    dest: str           # absolute path on the host
    mode: str
    stage: bool = True  # False: installed by the deploy only; checked, never replaced

    def data(self) -> bytes:
        return (REPO / self.src).read_bytes()

    def sha256(self) -> str:
        return hashlib.sha256(self.data()).hexdigest()


def _check(name: str) -> HostFile:
    return HostFile(f"scripts/backend-checks/{name}", f"{CHECKS_DIR}/{name}", "0700")


_WRAPPER = HostFile("scripts/host/e2e-check.sh", HOST_CHECK, "0700")
_COMMON = _check("check_common.py")
_LUKS = HostFile("scripts/luks/luks-volume.sh", LUKS_SBIN, "0700", stage=False)
_HOST_USAGE = HostFile("scripts/pii-detect/host-usage.sh",
                       f"{STAGE_DIR}/pii-detect/host-usage.sh", "0755")
_KEYCLOAK = HostFile("scripts/keycloak/keycloak-setup.sh", KEYCLOAK_SETUP, "0700")

HOST_FILES: Dict[str, Tuple[HostFile, ...]] = {
    "backend": (_WRAPPER, _COMMON, _check("gliner_probe_check.py"),
                _check("vision_probe_check.py"), _check("vault_e2e_check.py"),
                _check("db_e2e_check.py"), _check("bedrock_endpoint_check.py"), _LUKS),
    "pii_detect": (_WRAPPER, _HOST_USAGE),
    "vault": (_WRAPPER, _LUKS),
    "keycloak": (_KEYCLOAK,),
}


@dataclass(frozen=True)
class Check:
    id: str
    host: str
    name: str
    timeout: int
    needs: Tuple[HostFile, ...]
    arg: Optional[str] = None
    on_demand: bool = False


_PY = (_WRAPPER, _COMMON)
CHECKS: Tuple[Check, ...] = (
    Check("backend.listeners", "backend", "listeners", 120, (_WRAPPER,)),
    Check("backend.gliner", "backend", "gliner", 300, _PY + (_check("gliner_probe_check.py"),)),
    Check("backend.vision", "backend", "vision", 720, _PY + (_check("vision_probe_check.py"),)),
    Check("pii_detect.ocr_runtime", "pii_detect", "ocr_runtime", 60, (_WRAPPER, _HOST_USAGE)),
    Check("vault.vault_health", "vault", "vault_health", 60, (_WRAPPER,)),
    Check("backend.vault_roundtrip", "backend", "vault_roundtrip", 180,
          _PY + (_check("vault_e2e_check.py"),)),
    Check("backend.db", "backend", "db", 180, _PY + (_check("db_e2e_check.py"),)),
    Check("backend.luks", "backend", "luks", 60, (_WRAPPER, _LUKS), arg="data"),
    Check("vault.luks", "vault", "luks", 60, (_WRAPPER, _LUKS), arg="pgsql"),
    Check("backend.env_secrets", "backend", "env_secrets", 60, (_WRAPPER,), arg="backend"),
    Check("pii_detect.env_secrets", "pii_detect", "env_secrets", 60, (_WRAPPER,),
          arg="pii_detect"),
    Check("backend.bedrock", "backend", "bedrock", 180,
          _PY + (_check("bedrock_endpoint_check.py"),)),
    # Requested by pytest while it runs (tests/e2e/host_checks.py).
    Check("backend.journal_times", "backend", "journal_times", 90, (_WRAPPER,),
          on_demand=True),
    Check("backend.vision_off", "backend", "vision_off", 240, (_WRAPPER,), on_demand=True),
    Check("backend.vision_restore", "backend", "vision_restore", 240, (_WRAPPER,),
          on_demand=True),
)
CHECKS_BY_ID = {c.id: c for c in CHECKS}
ON_DEMAND = {c.name: c for c in CHECKS if c.on_demand}
_ARG_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


class HostCheckError(ValueError):
    """A request for a command that this module does not build."""


def _q(value: str) -> str:
    return shlex.quote(str(value))


def params(commands: Sequence[str], timeout: int) -> Dict[str, List[str]]:
    """The AWS-RunShellScript parameters for ``commands``."""
    return {"commands": list(commands), "executionTimeout": [str(int(timeout))]}


def verify_lines(files: Sequence[HostFile], label: str) -> List[str]:
    """Refuse to go on (one FAIL result line, exit 1) unless every file matches."""
    lines = []
    for item in files:
        lines.append(
            f"if [ \"$(sha256sum {_q(item.dest)} 2>/dev/null | cut -d' ' -f1)\" != "
            f"{_q(item.sha256())} ]; then echo {_q(f'E2E_CHECK name={label} status=FAIL')}"
            f"\" reason=unverified-file file={item.dest}\"; exit 1; fi")
    return lines


def verify_params(host: str) -> Dict[str, List[str]]:
    """E2E_STAGE lines: which of the host's files are current, stale or absent."""
    files = _host_files(host)
    lines = ["set -uo pipefail", "stale=0", "fixed=0"]
    for item in files:
        counter = "stale" if item.stage else "fixed"
        lines.append(
            f"got=\"$(sha256sum {_q(item.dest)} 2>/dev/null | cut -d' ' -f1)\"; "
            f"if [ \"$got\" = {_q(item.sha256())} ]; then state=current; "
            f"elif [ -z \"$got\" ]; then state=absent; {counter}=$(({counter} + 1)); "
            f"else state=stale; {counter}=$(({counter} + 1)); fi; "
            f"echo \"E2E_STAGE file={item.dest} state=$state\"")
    lines.append('echo "E2E_STAGE_DONE stale=$stale deploy_only_stale=$fixed"')
    return params(lines, TIMEOUTS["stage_verify"])


def install_plan(host: str, bucket: str, region: str, prefix: str):
    """(parameters, [(local path, key, sha256 base64)]) for the host's files."""
    if not re.match(r"^[a-z0-9][a-z0-9-]{0,40}/\d{8}T\d{6}Z-[0-9a-f]{6}/$", prefix or ""):
        raise HostCheckError("prefix must be <stack>/<run id>/")
    arts, uploads = [], []
    for item in _host_files(host):
        if not item.stage:
            continue
        data = item.data()
        found = artifacts.find_secret_content(data)
        if found:
            raise HostCheckError(f"{item.src} carries secret-shaped content ({found})")
        digest = hashlib.sha256(data).hexdigest()
        key = f"{prefix}blobs/{digest}"
        arts.append(artifacts.Artifact(dest=item.dest, sha256=digest, size=len(data),
                                       mode=item.mode, name=item.dest, key=key))
        uploads.append((str(REPO / item.src), key,
                        base64.b64encode(hashlib.sha256(data).digest()).decode("ascii")))
    lines = artifacts.install_command(arts, bucket=bucket, region=region, stage_dir=STAGE_DIR)
    return params(lines, TIMEOUTS["stage_install"]), uploads


def check_params(check_id: str, arg: Optional[str] = None) -> Dict[str, List[str]]:
    """Verify the files a check runs, then run it through scripts/host/e2e-check.sh."""
    check = CHECKS_BY_ID.get(check_id)
    if check is None:
        raise HostCheckError(f"unknown host check {check_id!r}")
    value = check.arg if arg is None else arg
    if check.name == "journal_times":
        if not re.match(r"^\d{10}$", str(value or "")):
            raise HostCheckError("journal_times needs a 10-digit epoch")
    elif value is not None and not _ARG_RE.match(value):
        raise HostCheckError("bad check argument")
    run = f"bash {_q(HOST_CHECK)} {_q(check.name)}" + (f" {_q(value)}" if value else "")
    lines = ["set -uo pipefail", *verify_lines(check.needs, check.name),
             f"export STAGE_DIR={_q(STAGE_DIR)}", run]
    return params(lines, check.timeout)


def keycloak_credential(password: str) -> Dict[str, object]:
    """A Keycloak password credential with a salted PBKDF2 hash (not the password)."""
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha512", password.encode("utf-8"), salt,
                                 KC_PBKDF2_ITERATIONS, dklen=64)
    return {
        "type": "password", "temporary": False,
        "secretData": json.dumps({"value": base64.b64encode(digest).decode("ascii"),
                                  "salt": base64.b64encode(salt).decode("ascii"),
                                  "additionalParameters": {}}),
        "credentialData": json.dumps({"hashIterations": KC_PBKDF2_ITERATIONS,
                                      "algorithm": KC_PBKDF2_ALGORITHM,
                                      "additionalParameters": {}}),
    }


def _keycloak_env() -> List[str]:
    return [f"export STAGE_DIR={_q(STAGE_DIR)}", f"export TLS_DIR={_q(TLS_DIR)}",
            f"export REALM={_q(KEYCLOAK_REALM)}"]


def kc_user_params(username: str, password: str) -> Dict[str, List[str]]:
    """Create the non-admin user: the representation (hash only) travels inline,
    SHA-256 checked, to a 0600 file that keycloak-setup.sh deletes after import."""
    if not E2E_USER_RE.match(username or ""):
        raise HostCheckError("the username must be e2e-<8 hex>@pii-firewall.local")
    if len(password or "") < 16:
        raise HostCheckError("the throwaway password must be at least 16 characters")
    user = {"username": username, "email": username, "emailVerified": True,
            "enabled": True, "firstName": "E2E", "lastName": "User",
            "requiredActions": [], "credentials": [keycloak_credential(password)]}
    data = json.dumps(user).encode("utf-8")
    staged = f"{STAGE_DIR}/keycloak/{username.split('@')[0]}.json"
    art = artifacts.Artifact(dest=staged, sha256=hashlib.sha256(data).hexdigest(),
                             size=len(data), mode="0600", name=staged,
                             inline_b64=base64.b64encode(data).decode("ascii"))
    lines = artifacts.install_command([art], bucket="amzn-s3-demo-inline-only", region="none",
                                      stage_dir=STAGE_DIR)
    lines += verify_lines((_KEYCLOAK,), "keycloak_user")
    lines += _keycloak_env()
    lines.append(f"bash {_q(KEYCLOAK_SETUP)} e2e-user {_q(staged)}")
    return params(lines, TIMEOUTS["kc_user"])


def kc_delete_params(username: str) -> Dict[str, List[str]]:
    if not E2E_USER_RE.match(username or ""):
        raise HostCheckError("the username must be e2e-<8 hex>@pii-firewall.local")
    lines = ["set -euo pipefail", *verify_lines((_KEYCLOAK,), "keycloak_user"),
             *_keycloak_env(), f"bash {_q(KEYCLOAK_SETUP)} delete-user {_q(username)}"]
    return params(lines, TIMEOUTS["kc_delete"])


def cognito_user_input(pool: str, username: str, password: str):
    """(AdminCreateUser input, AdminSetUserPassword input) for the non-admin user."""
    if not E2E_USER_RE.match(username or "") or not re.match(r"^[\w-]+_[0-9A-Za-z]+$", pool or ""):
        raise HostCheckError("bad user pool id or username")
    create = {"UserPoolId": pool, "Username": username, "MessageAction": "SUPPRESS",
              "UserAttributes": [{"Name": "email", "Value": username},
                                 {"Name": "email_verified", "Value": "true"}]}
    set_password = {"UserPoolId": pool, "Username": username, "Password": password,
                    "Permanent": True}
    return create, set_password


def _host_files(host: str) -> Tuple[HostFile, ...]:
    if host not in HOST_FILES:
        raise HostCheckError(f"unknown host {host!r}")
    return HOST_FILES[host]


def _write_private(path: str, payload: object) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)


def _password() -> str:
    value = os.environ.get(NONADMIN_CREDENTIAL_VAR) or ""
    if not value:
        raise HostCheckError(f"{NONADMIN_CREDENTIAL_VAR} is not set")
    return value


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    p = sub.add_parser("on-demand")
    p.add_argument("check")
    for name in ("verify-params", "install-params"):
        p = sub.add_parser(name)
        p.add_argument("--host", required=True)
        p.add_argument("--out", required=True)
        if name == "install-params":
            for opt in ("--bucket", "--region", "--prefix"):
                p.add_argument(opt, required=True)
    p = sub.add_parser("check-params")
    p.add_argument("--check", required=True)
    p.add_argument("--arg")
    p.add_argument("--out", required=True)
    for name in ("kc-user-params", "kc-delete-params"):
        p = sub.add_parser(name)
        p.add_argument("--username", required=True)
        p.add_argument("--out", required=True)
    p = sub.add_parser("cognito-user-input")
    for opt in ("--pool", "--username", "--create-out", "--password-out"):
        p.add_argument(opt, required=True)
    p = sub.add_parser("show-params")
    p.add_argument("file")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "plan":
            for c in CHECKS:
                if not c.on_demand:
                    print(f"{c.id}\t{c.host}\t{c.timeout}")
        elif args.cmd == "on-demand":
            check = ON_DEMAND.get(args.check)
            if check is None:
                raise HostCheckError("not an on-demand check")
            print(f"{check.id}\t{check.host}\t{check.timeout}")
        elif args.cmd == "verify-params":
            _write_private(args.out, verify_params(args.host))
        elif args.cmd == "install-params":
            payload, uploads = install_plan(args.host, args.bucket, args.region, args.prefix)
            _write_private(args.out, payload)
            for local, key, digest in uploads:
                print(f"{local}\t{key}\t{digest}")
        elif args.cmd == "check-params":
            _write_private(args.out, check_params(args.check, args.arg))
        elif args.cmd == "kc-user-params":
            _write_private(args.out, kc_user_params(args.username, _password()))
        elif args.cmd == "kc-delete-params":
            _write_private(args.out, kc_delete_params(args.username))
        elif args.cmd == "cognito-user-input":
            create, set_password = cognito_user_input(args.pool, args.username, _password())
            _write_private(args.create_out, create)
            _write_private(args.password_out, set_password)
        elif args.cmd == "show-params":
            with open(args.file, encoding="utf-8") as handle:
                for line in json.load(handle)["commands"]:
                    print(line)
    except (HostCheckError, artifacts.ArtifactError, OSError) as exc:
        print(f"[e2e_host] {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
