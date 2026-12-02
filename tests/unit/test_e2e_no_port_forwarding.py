# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The E2E suite reaches the stack without port forwarding and starts no process.

User-facing tests call the public entry point over HTTPS from the operator machine,
and host-internal checks run on the hosts through SSM Run Command. These static
checks keep it that way:

* no file under scripts/ or tests/, and not the README, names the Session Manager
  session commands, the port-forwarding document or the Session Manager plugin;
* the Python code of the E2E suite starts no process;
* the E2E suite never turns certificate verification off.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

# Built from parts so this file does not match its own check.
FORBIDDEN = (
    "start" + "-session",
    "StartPortForwarding" + "Session",
    "session-manager" + "-plugin",
)
_SKIP_DIRS = {"__pycache__", ".pytest_cache", "node_modules"}


def _files():
    for root in (REPO / "scripts", REPO / "tests"):
        for path in sorted(root.rglob("*")):
            if path.is_file() and not _SKIP_DIRS.intersection(path.parts):
                yield path
    yield REPO / "README.md"


def test_the_scanned_tree_is_not_empty():
    names = {p.relative_to(REPO).as_posix() for p in _files()}
    assert "scripts/e2e.sh" in names and "README.md" in names
    assert any(n.startswith("tests/e2e/") for n in names)


@pytest.mark.parametrize("needle", FORBIDDEN)
def test_no_file_names_session_manager_port_forwarding(needle):
    hits = [p.relative_to(REPO).as_posix() for p in _files()
            if needle.lower().encode() in p.read_bytes().lower()]
    assert not hits, f"{needle!r} appears in: {hits}"


def test_the_port_forwarding_wrapper_is_gone():
    assert not (REPO / "tests" / "e2e" / "ssm-tunnels.sh").exists()


_PROCESS_RE = re.compile(
    r"\b(import\s+(subprocess|multiprocessing|pty)\b|from\s+(subprocess|multiprocessing|pty)\s+import"
    r"|os\.(system|popen|fork|forkpty|exec\w*|spawn\w*|posix_spawn\w*)\s*\("
    r"|\bPopen\s*\(|asyncio\.create_subprocess_\w+)")


def _e2e_python():
    return sorted(p for p in (REPO / "tests" / "e2e").rglob("*.py")
                  if "__pycache__" not in p.parts)


def test_the_e2e_python_code_starts_no_process():
    files = _e2e_python()
    assert files
    hits = [f"{p.name}: {m.group(0)}" for p in files
            for m in _PROCESS_RE.finditer(p.read_text(encoding="utf-8"))]
    assert not hits, hits


def test_the_process_pattern_recognises_process_creation():
    for sample in ("import subprocess", "from subprocess import run", "os.system('x')",
                   "os.execvp('a', [])", "Popen(['a'])", "import multiprocessing"):
        assert _PROCESS_RE.search(sample), sample
    assert not _PROCESS_RE.search("requests.Session()")


_INSECURE_RE = re.compile(
    r"verify\s*=\s*False|\.verify\s*=\s*False|disable_warnings|InsecureRequestWarning"
    r"|CERT_NONE|check_hostname\s*=\s*False|_create_unverified_context")


def test_the_e2e_suite_never_turns_certificate_verification_off():
    hits = [f"{p.name}: {m.group(0)}" for p in _e2e_python()
            for m in _INSECURE_RE.finditer(p.read_text(encoding="utf-8"))]
    assert not hits, hits


def test_e2e_sh_needs_only_the_aws_cli_and_bounds_every_wait():
    text = (REPO / "scripts" / "e2e.sh").read_text(encoding="utf-8")
    assert "--cli-connect-timeout" in text and "--cli-read-timeout" in text
    assert "--deadline-min" in text and "DEADLINE_MIN=20" in text
    assert "run_until_deadline" in text
    assert "acm get-certificate" in text and "E2E_ALB_CA_FILE" in text
    assert "shellcheck disable" not in text
