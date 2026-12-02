# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Results of the host checks scripts/e2e.sh runs through SSM Run Command.

The E2E suite reads host-internal state (service runtimes, the Backend journal,
Vault, LUKS, the VL host's model list, Bedrock outside its endpoint) from checks that
run ON the hosts. scripts/e2e.sh sends them with ``aws ssm send-command`` and writes
one result file per check into the run's private directory (``E2E_HOST_RESULTS``,
0700, files 0600)::

    check=<check id>
    ssm_status=<Success|Failed|TimedOut|...>
    E2E_CHECK name=<check> status=PASS|FAIL key=value ...

Only the ``E2E_CHECK`` lines of the command's output are kept. Python here starts no
process and calls no AWS API: it parses those files and, for the checks that must run
in the middle of a test (the journal read after uploads, the vision fail-closed
switch), drops a request file into ``E2E_HOST_REQUESTS`` and waits, with a deadline,
for scripts/e2e.sh to write the result.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional

RESULTS_ENV = "E2E_HOST_RESULTS"
REQUESTS_ENV = "E2E_HOST_REQUESTS"

PASS, FAIL, MISSING, MALFORMED, TIMEOUT, NOT_RUN = (
    "PASS", "FAIL", "MISSING", "MALFORMED", "TIMEOUT", "NOT_RUN")
# SSM invocation states (and scripts/e2e.sh's own "Deadline") that mean the check
# did not finish in time.
TIMEOUT_STATES = frozenset({"TimedOut", "ExecutionTimedOut", "DeliveryTimedOut",
                            "Cancelled", "Deadline"})
_KEY_RE = re.compile(r"^[A-Za-z0-9_]{1,64}$")
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_ID_RE = re.compile(r"^[a-z_]{1,16}\.[a-z_]{1,32}$")


@dataclass
class HostResult:
    check_id: str
    name: str
    status: str
    fields: Dict[str, str] = field(default_factory=dict)
    ssm_status: str = ""
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.status == PASS

    def describe(self) -> str:
        """For assertion messages: the outcome and the (sanitized) fields."""
        shown = " ".join(f"{k}={v}" for k, v in self.fields.items() if k not in ("name",))
        return (f"host check {self.check_id or self.name}: {self.status}"
                f" (ssm={self.ssm_status or '-'}{'; ' + self.detail if self.detail else ''})"
                f" {shown}").rstrip()


def require_pass(result: HostResult) -> Dict[str, str]:
    """Assert a host check passed; return its fields."""
    assert result.passed, result.describe()
    return result.fields


def parse_result(text: str, name: str, check_id: str = "") -> HostResult:
    """Interpret one result file. ``name`` is the check the line must be for."""
    ssm_status = ""
    result_lines = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if line.startswith("ssm_status="):
            ssm_status = line.split("=", 1)[1]
        elif line.startswith("check=") and not check_id:
            check_id = line.split("=", 1)[1]
        elif line.startswith("E2E_CHECK"):
            result_lines.append(line)
    base = dict(check_id=check_id, name=name, ssm_status=ssm_status)
    if ssm_status in TIMEOUT_STATES:
        return HostResult(status=TIMEOUT, detail="the command did not finish in time", **base)
    if not result_lines:
        return HostResult(status=MISSING, detail="no E2E_CHECK line in the output", **base)
    if len(result_lines) != 1:
        return HostResult(status=MALFORMED, detail=f"{len(result_lines)} E2E_CHECK lines",
                          **base)
    tokens = result_lines[0].split()
    fields: Dict[str, str] = {}
    if tokens[0] != "E2E_CHECK":
        return HostResult(status=MALFORMED, detail="the line does not start with E2E_CHECK",
                          **base)
    for token in tokens[1:]:
        key, sep, value = token.partition("=")
        if not sep or not _KEY_RE.match(key) or key in fields:
            return HostResult(status=MALFORMED, detail="a field is not a unique key=value",
                              **base)
        fields[key] = value
    if fields.get("name") != name:
        return HostResult(status=MALFORMED, detail="the line is for another check",
                          fields=fields, **base)
    if fields.get("status") not in (PASS, FAIL):
        return HostResult(status=MALFORMED, detail="status is not PASS or FAIL",
                          fields=fields, **base)
    if fields["status"] == PASS and ssm_status != "Success":
        return HostResult(status=FAIL, detail="PASS line but the command did not succeed",
                          fields=fields, **base)
    return HostResult(status=fields["status"], fields=fields, **base)


def results_dir() -> Optional[Path]:
    value = os.environ.get(RESULTS_ENV)
    return Path(value) if value else None


def read_result(check_id: str, name: str, directory: Optional[Path] = None) -> HostResult:
    """The result scripts/e2e.sh wrote for ``check_id`` (NOT_RUN when there is none)."""
    if not _ID_RE.match(check_id or ""):
        raise ValueError(f"bad host check id {check_id!r}")
    directory = directory or results_dir()
    if directory is None:
        return HostResult(check_id, name, NOT_RUN, detail=f"{RESULTS_ENV} is not set")
    path = directory / f"{check_id}.result"
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return HostResult(check_id, name, NOT_RUN, detail="no result file")
    except (OSError, UnicodeDecodeError) as exc:
        return HostResult(check_id, name, MALFORMED, detail=type(exc).__name__)
    return parse_result(text, name, check_id)


def request(name: str, *, since: Optional[int] = None, timeout: float = 300.0,
            requests: Optional[Path] = None, results: Optional[Path] = None,
            poll: float = 1.0, clock: Callable[[], float] = time.monotonic,
            sleep: Callable[[float], None] = time.sleep) -> HostResult:
    """Ask scripts/e2e.sh to run the on-demand check ``name`` now; wait for its result.

    Returns TIMEOUT if no result appears within ``timeout`` seconds.
    """
    if not _NAME_RE.match(name or ""):
        raise ValueError(f"bad check name {name!r}")
    requests = requests or (Path(os.environ[REQUESTS_ENV]) if os.environ.get(REQUESTS_ENV)
                            else None)
    results = results or results_dir()
    if requests is None or results is None:
        return HostResult("", name, NOT_RUN,
                          detail=f"{REQUESTS_ENV} / {RESULTS_ENV} are not set")
    request_id = f"{int(time.time() * 1000)}-{name}"
    body = f"check={name}\n" + (f"since={int(since)}\n" if since is not None else "")
    tmp = requests / f"{request_id}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(body)
    os.replace(tmp, requests / f"{request_id}.req")
    path = results / f"{request_id}.result"
    end = clock() + timeout
    while clock() < end:
        if path.is_file():
            return parse_result(path.read_text(encoding="utf-8"), name, f"backend.{name}")
        sleep(poll)
    return HostResult(f"backend.{name}", name, TIMEOUT,
                      detail=f"no result from scripts/e2e.sh within {timeout:.0f}s")
