# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The SSM commands scripts/e2e.sh sends for host checks (built by scripts/e2e_host.py).

Static checks of the generated command lists and of the shell that runs them; no
process is started and no AWS call is made:

* every file a check executes is SHA-256 checked on the host right before it runs,
  and staged files go through the artifacts bucket with size and SHA-256 checks;
* the vision fail-closed switch restores an earlier run's backup first, and the
  restore puts the saved env file back before the restart;
* scripts/e2e.sh restores at exit (EXIT, INT, TERM) when the switch was not undone,
  and restores an interrupted earlier run before any check;
* every wait is bounded.

tests/shell/e2e-restore-test.sh runs the restore path with a fake ``aws`` on PATH.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import stat
from pathlib import Path

import pytest
import e2e_host


REPO = Path(__file__).resolve().parents[2]

HOST_SCRIPT = (REPO / "scripts" / "host" / "e2e-check.sh").read_text(encoding="utf-8")
E2E_SH = (REPO / "scripts" / "e2e.sh").read_text(encoding="utf-8")
E2E_LIB = (REPO / "scripts" / "e2e-lib.sh").read_text(encoding="utf-8")
PREFIX = "pii-firewall/20261101T120000Z-abc123/"


def _body(name: str) -> str:
    match = re.search(rf"^{name}\(\) \{{\n(.*?)^\}}", HOST_SCRIPT, re.S | re.M)
    assert match, name
    return match.group(1)


@pytest.mark.parametrize("check", e2e_host.CHECKS, ids=lambda c: c.id)
def test_every_check_verifies_each_file_it_runs_before_running(check):
    arg = "1767225600" if check.name == "journal_times" else None
    lines = e2e_host.check_params(check.id, arg)["commands"]
    run = next(i for i, ln in enumerate(lines) if ln.startswith("bash "))
    assert run == len(lines) - 1
    for item in check.needs:
        digest = hashlib.sha256((REPO / item.src).read_bytes()).hexdigest()
        verify = [i for i, ln in enumerate(lines) if item.dest in ln and digest in ln]
        assert verify and max(verify) < run, f"{item.dest} is not checked before the run"
    assert e2e_host.HOST_CHECK in lines[run] and f" {check.name}" in lines[run]


@pytest.mark.parametrize("check", e2e_host.CHECKS, ids=lambda c: c.id)
def test_every_check_has_an_execution_timeout(check):
    arg = "1767225600" if check.name == "journal_times" else None
    payload = e2e_host.check_params(check.id, arg)
    assert payload["executionTimeout"] == [str(check.timeout)]
    assert 30 <= check.timeout <= 900


def test_the_check_files_a_command_needs_belong_to_its_host():
    for check in e2e_host.CHECKS:
        assert set(check.needs) <= set(e2e_host.HOST_FILES[check.host]), check.id


def test_a_failed_verification_prints_one_fail_line_and_stops():
    lines = e2e_host.verify_lines(e2e_host.HOST_FILES["vault"], "luks")
    for line in lines:
        assert "E2E_CHECK name=luks status=FAIL" in line and "unverified-file" in line
        assert line.rstrip().endswith("exit 1; fi")


def test_the_staging_plan_uploads_by_digest_and_installs_only_verified_files():
    payload, uploads = e2e_host.install_plan("backend", "b-art-1--euc1-az1--x-s3",
                                             "eu-central-1", PREFIX)
    staged = [f for f in e2e_host.HOST_FILES["backend"] if f.stage]
    assert len(uploads) == len(staged)
    script = "\n".join(payload["commands"])
    for (local, key, digest_b64), item in zip(uploads, staged):
        data = (REPO / item.src).read_bytes()
        assert key == PREFIX + "blobs/" + hashlib.sha256(data).hexdigest()
        assert Path(local) == REPO / item.src
        assert digest_b64 == base64.b64encode(hashlib.sha256(data).digest()).decode()
        assert f'"sha256": "{hashlib.sha256(data).hexdigest()}"' in script
        assert f'"size": {len(data)}' in script
    assert "artifact_install.py" in script or "ARTIFACTS_OK" in script


def test_a_file_installed_only_by_the_deploy_is_checked_but_never_replaced():
    payload, uploads = e2e_host.install_plan("backend", "b-art-1--euc1-az1--x-s3",
                                             "eu-central-1", PREFIX)
    assert e2e_host.LUKS_SBIN not in json.dumps(payload)
    assert all(e2e_host.LUKS_SBIN not in key for _, key, _ in uploads)
    verify = "\n".join(e2e_host.verify_params("backend")["commands"])
    assert e2e_host.LUKS_SBIN in verify and "deploy_only_stale" in verify


@pytest.mark.parametrize("prefix", ["", "pii-firewall/", "x/../y/20261101T120000Z-abc123/",
                                    "pii-firewall/20261101T120000Z-abc123"])
def test_the_upload_prefix_is_a_run_prefix(prefix):
    with pytest.raises(e2e_host.HostCheckError):
        e2e_host.install_plan("backend", "b--x-s3", "eu-central-1", prefix)


def test_check_arguments_are_validated():
    with pytest.raises(e2e_host.HostCheckError):
        e2e_host.check_params("backend.journal_times", "yesterday")
    with pytest.raises(e2e_host.HostCheckError):
        e2e_host.check_params("backend.luks", "data; reboot")
    with pytest.raises(e2e_host.HostCheckError):
        e2e_host.check_params("backend.anything")


def test_only_three_checks_can_be_requested_while_pytest_runs():
    assert set(e2e_host.ON_DEMAND) == {"journal_times", "vision_off", "vision_restore"}
    assert all(c.host == "backend" for c in e2e_host.ON_DEMAND.values())


def test_every_check_has_a_case_in_the_host_script():
    names = set(re.findall(r"^  ([a-z_]+)\)", HOST_SCRIPT, re.M))
    assert {c.name for c in e2e_host.CHECKS} <= names


def test_the_host_script_prints_values_reduced_to_a_safe_alphabet():
    assert "clean() { printf '%s' \"${1:-}\" | tr -c 'A-Za-z0-9._,:/@+-' '_'; }" in HOST_SCRIPT
    assert "shellcheck disable" not in HOST_SCRIPT


def test_the_env_scan_prints_names_never_values():
    body = _body("check_env_secrets")
    assert "cut -d= -f1" in body


def test_switching_vision_off_restores_an_earlier_backup_first():
    body = _body("check_vision_off")
    restore = body.index('mv -f "$ENV_BACKUP" "$ENV_FILE"')
    assert restore < body.index('cp -p "$ENV_FILE" "$ENV_BACKUP"') < body.index("sed -i")
    assert body.index("sed -i") < body.index("systemctl restart")


def test_the_restore_puts_the_env_file_back_before_restarting():
    body = _body("check_vision_restore")
    assert body.index('mv -f "$ENV_BACKUP" "$ENV_FILE"') < body.index("systemctl restart")
    assert "closed-port-still-configured" in body


def test_e2e_sh_restores_at_exit_and_before_any_check():
    assert "trap e2e_cleanup EXIT" in E2E_LIB
    assert "trap 'exit 130' INT" in E2E_LIB and "trap 'exit 143' TERM" in E2E_LIB
    cleanup = E2E_LIB[E2E_LIB.index("e2e_cleanup() {"):]
    assert cleanup.index("if (( VISION_OFF_PENDING ))") < cleanup.index("restore_vision")
    serve = E2E_LIB[E2E_LIB.index("serve_host_requests() {"):]
    off = serve[serve.index("vision_off)"):]
    assert off.index("VISION_OFF_PENDING=1") < off.index("run_check")
    assert "SSM_IGNORE_DEADLINE=1 run_check backend.vision_restore" in E2E_LIB
    assert E2E_SH.index("install_traps") < E2E_SH.index("restore_vision")
    assert E2E_SH.index('restore_vision "$RESULTS_DIR/preflight') < E2E_SH.index('"${HELPER[@]}" plan')
    assert E2E_SH.index('"${HELPER[@]}" plan') < E2E_SH.index("python3 -m pytest")


def test_every_ssm_wait_is_bounded_and_cancelled_on_overrun():
    ssm_run = E2E_LIB[E2E_LIB.index("ssm_run() {"):E2E_LIB.index("write_result() {")]
    assert "--timeout-seconds" in ssm_run and "SSM_POLL_GRACE_S" in ssm_run
    assert "DEADLINE_EPOCH" in ssm_run and "cancel-command" in ssm_run
    assert "while :; do" in ssm_run and '(( $(date +%s) >= end ))' in ssm_run
    assert "--cli-connect-timeout" in E2E_SH and "--cli-read-timeout" in E2E_SH


def test_python_starts_no_process_in_the_command_builder():
    text = (REPO / "scripts" / "e2e_host.py").read_text(encoding="utf-8")
    assert not re.search(r"\bsubprocess\b|os\.system|os\.popen|Popen|os\.exec|os\.spawn", text)
    assert "boto3" not in text


def test_the_shell_test_of_the_restore_exists():
    path = REPO / "tests" / "shell" / "e2e-restore-test.sh"
    text = path.read_text(encoding="utf-8")
    assert "interrupt" in text and "test-failure" in text and "never-switched" in text
    assert "shellcheck disable" not in text


def test_the_private_files_are_created_0600(tmp_path, monkeypatch):
    monkeypatch.setenv(e2e_host.NONADMIN_CREDENTIAL_VAR, "Aa1-" + "0f" * 16)
    create, password = tmp_path / "create.json", tmp_path / "password.json"
    assert e2e_host.main(["cognito-user-input", "--pool", "eu-central-1_AbC123",
                          "--username", "e2e-0123abcd@pii-firewall.local",
                          "--create-out", str(create), "--password-out", str(password)]) == 0
    for path in (create, password):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert "Password" not in create.read_text()


def test_the_journal_patterns_match_the_backend_log_lines():
    """journal_times parses two Backend log lines; their format strings must match."""
    body = _body("check_journal_times")
    redact = (REPO / "backend" / "redactor" / "redact.py").read_text(encoding="utf-8")
    remote = (REPO / "backend" / "redactor" / "remote_ocr.py").read_text(encoding="utf-8")
    assert "Remote OCR: .* in \\([0-9][0-9]*\\) ms" in body
    assert re.search(r'"Remote OCR: [^"]* in %\.0f ms\.?"', remote)
    assert "Page [0-9][0-9]*: picture classification ran in \\([0-9.][0-9.]*\\)s " in body
    assert '"Page %d: picture classification ran in %.1fs (%s): %s."' in redact
