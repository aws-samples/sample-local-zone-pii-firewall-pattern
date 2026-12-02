# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""scripts/deploy.py wires the Backend to GLiNER and proves the hop end to end.

* ``set_backend_detect_endpoint`` writes ``PII_DETECT_URL=http://<pii-detect IP>:8000``
  into /etc/pii-firewall.env and restarts the service; failure aborts the deploy.
* ``verify_backend_detection`` ships ``scripts/backend-checks/gliner_e2e_check.py``
  and runs it ON THE BACKEND. No token or secret is in any SSM command, and a failed
  check aborts the deploy rather than warning.
* In ``main()`` the new step runs after step 9 (Cognito config on the Backend) and
  step 11 (the GLiNER model), and before step 12.
* The check script itself: env-file parsing, and PASS/FAIL against a fake GLiNER.
"""
from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from gliner_test_support import FakeGlinerTransport, FakeResponse, throwaway_credential

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEPLOY = _REPO_ROOT / "scripts" / "deploy.py"
_CHECK = _REPO_ROOT / "scripts" / "backend-checks" / "gliner_e2e_check.py"

GLINER_IP = "10.0.2.17"
_SECRETISH = re.compile(r"bearer|token|secret|MSEC|CSEC|TOK=|Authorization", re.I)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def deploy():
    return _load(_DEPLOY, "pii_fw_deploy_detect")


class _FakeEC2:
    def describe_instances(self, InstanceIds):
        return {"Reservations": [{"Instances": [{"PrivateIpAddress": GLINER_IP}]}]}


@pytest.fixture
def wired(deploy, monkeypatch):
    runs, puts = [], []
    outputs = {"next": []}

    def fake_ssm_run(ssm, instance_id, commands, timeout=1800, comment=""):
        runs.append(SimpleNamespace(instance=instance_id, commands=list(commands),
                                    comment=comment))
        if outputs["next"]:
            return outputs["next"].pop(0)
        return "Success", "active\n", ""

    def fake_put(ssm, instance_id, remote_path, data, mode="0644", comment=""):
        puts.append(SimpleNamespace(instance=instance_id, path=remote_path, data=data,
                                    mode=mode))

    monkeypatch.setattr(deploy, "ssm_run", fake_ssm_run)
    monkeypatch.setattr(deploy, "ssm_put_file", fake_put)
    monkeypatch.setattr(deploy, "wait_for_ssm", lambda ssm, iid, timeout=600: None)
    monkeypatch.setattr(deploy.time, "sleep", lambda s: None)
    session = SimpleNamespace(
        client=lambda name: _FakeEC2() if name == "ec2" else SimpleNamespace()
    )
    return SimpleNamespace(session=session, runs=runs, puts=puts, outputs=outputs)


def test_detect_url_is_written_to_the_backend_env_and_the_service_restarted(deploy, wired):
    url = deploy.set_backend_detect_endpoint(wired.session, "i-backend", "i-gliner")
    assert url == f"http://{GLINER_IP}:8000"
    (run,) = wired.runs
    assert run.instance == "i-backend"
    script = "\n".join(run.commands)
    assert f"URL='http://{GLINER_IP}:8000'" in script
    assert "sed -i '/^PII_DETECT_URL=/d;/^OCR_SERVICE_URL=/d;/^OCR_MODE=/d'" in script
    assert "PII_DETECT_URL=%s" in script
    # The same restart points the remote OCR engine at the same middleware.
    assert "OCR_SERVICE_URL=%s" in script and "OCR_MODE=remote" in script
    assert deploy.BACKEND_ENV_FILE in script
    assert f"systemctl restart {deploy.BACKEND_SERVICE}" in script
    assert not _SECRETISH.search(script)


def test_detect_url_failure_aborts_the_deploy(deploy, wired):
    wired.outputs["next"] = [("Failed", "", "boom")]
    with pytest.raises(deploy.StepError):
        deploy.set_backend_detect_endpoint(wired.session, "i-backend", "i-gliner")


def test_detect_url_needs_both_instances(deploy, wired):
    with pytest.raises(deploy.StepError):
        deploy.set_backend_detect_endpoint(wired.session, "", "i-gliner")
    with pytest.raises(deploy.StepError):
        deploy.set_backend_detect_endpoint(wired.session, "i-backend", "None")


def test_verification_ships_the_check_script_and_sends_no_secret(deploy, wired):
    wired.outputs["next"] = [("Success", "GLINER_E2E=PASS raw_types=PERSON,PHONE_NUMBER "
                                         "detector_types=NAME,PHONE\n", "")]
    deploy.verify_backend_detection(wired.session, "i-backend")
    helper, put = wired.puts
    assert put.instance == helper.instance == "i-backend"
    assert put.path == f"{deploy.REMOTE_STAGE_DIR}/checks/gliner_e2e_check.py"
    assert put.path.startswith("/var/lib/pii-firewall/stage/")
    assert put.data == _CHECK.read_bytes()
    # The shared set-up module (env file, import path, runtime secret fetch).
    assert helper.path == f"{deploy.REMOTE_STAGE_DIR}/checks/check_common.py"
    assert helper.data == (_CHECK.parent / "check_common.py").read_bytes()
    (run,) = wired.runs
    script = "\n".join(run.commands)
    assert f"{deploy.BACKEND_VENV}/bin/python3" in script
    assert "PII_FW_ENV_FILE='/etc/pii-firewall.env'" in script
    assert not _SECRETISH.search(script)


def test_a_failing_check_fails_the_deploy_after_retries(deploy, wired):
    fail = ("Failed", "GLINER_E2E=FAIL reason=POST /detect returned HTTP 302\n", "")
    wired.outputs["next"] = [fail] * 3
    with pytest.raises(deploy.StepError) as info:
        deploy.verify_backend_detection(wired.session, "i-backend", attempts=3, delay=0)
    assert "HTTP 302" in str(info.value)
    assert len(wired.runs) == 3


def test_a_success_status_without_pass_is_still_a_failure(deploy, wired):
    wired.outputs["next"] = [("Success", "something else\n", "")] * 2
    with pytest.raises(deploy.StepError):
        deploy.verify_backend_detection(wired.session, "i-backend", attempts=2, delay=0)


def test_main_orders_detection_after_m2m_credentials_and_the_gliner_model():
    source = _DEPLOY.read_text(encoding="utf-8")
    # main() runs the steps through _run_steps().
    main = next(n for n in ast.walk(ast.parse(source))
                if isinstance(n, ast.FunctionDef) and n.name == "_run_steps")

    def first_line(name):
        lines = [n.lineno for n in ast.walk(main) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == name]
        assert lines, f"{name} is not called from _run_steps()"
        return min(lines)

    m2m = first_line("set_backend_cognito_config")         # step 9
    gliner = first_line("deploy_gliner_model")              # step 11
    wire = first_line("set_backend_detect_endpoint")        # step 11b
    verify = first_line("verify_backend_detection")
    gemma = first_line("deploy_gemma_model")                # step 12
    assert m2m < gliner < wire < verify < gemma


# --------------------------------------------------------------------------- #
# The check script that runs on the Backend
# --------------------------------------------------------------------------- #
@pytest.fixture
def check(monkeypatch, tmp_path):
    module = _load(_CHECK, "pii_fw_gliner_e2e_check")
    env = tmp_path / "pii-firewall.env"
    env.write_text(
        "# comment line\n"
        "AWS_REGION=eu-central-1\n"
        f"PII_DETECT_URL=http://{GLINER_IP}:8000\n"
        "RULESDB_URL=postgresql://u@10.0.2.200:5432/piifw?sslmode=verify-full"
        "&sslrootcert=/etc/pii-firewall/tls/db-ca.crt\n"
        "QUOTED='kept as is'\n"
    )
    monkeypatch.setenv("PII_FW_ENV_FILE", str(env))
    for var in ("PII_DETECT_URL", "RULESDB_URL", "QUOTED", "AWS_REGION"):
        # setenv first so monkeypatch records the original value and restores it after
        # the script writes to os.environ directly.
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)
    bearer = throwaway_credential()
    # The check fetches the client secrets with the Backend's instance role, like the
    # app does at startup; no AWS here.
    fetched = []
    monkeypatch.setattr("orchestrator.cognito_secrets.load_from_env",
                        lambda *a, **k: fetched.append(True) or {})
    monkeypatch.setattr("orchestrator.cognito_m2m.get_token", lambda scope: bearer)
    monkeypatch.setattr("orchestrator.gliner_detector.get_token", lambda scope: bearer)
    return module


def test_check_env_file_is_parsed_like_systemd(check, monkeypatch):
    import os

    transport = FakeGlinerTransport()
    monkeypatch.setattr("requests.post", transport)
    assert check.main() == 0
    assert os.environ["RULESDB_URL"].endswith("&sslrootcert=/etc/pii-firewall/tls/db-ca.crt")
    assert os.environ["QUOTED"] == "kept as is"


def test_check_passes_when_gliner_finds_a_person_and_a_phone(check, monkeypatch, capsys):
    transport = FakeGlinerTransport()
    monkeypatch.setattr("requests.post", transport)
    assert check.main() == 0
    out = capsys.readouterr().out
    assert out.startswith("GLINER_E2E=PASS")
    assert "Martha" not in out
    # One raw POST plus one through GlinerDetector, both to the configured URL.
    assert [c["url"] for c in transport.calls] == [f"http://{GLINER_IP}:8000/detect"] * 2
    assert all(c["allow_redirects"] is False for c in transport.calls)


@pytest.mark.parametrize("responder, reason", [
    (lambda _t: FakeResponse(302, None), "HTTP 302"),
    (lambda _t: FakeResponse(200, {"entities": []}), "missing"),
    (lambda _t: FakeResponse(200, None, raise_json=True), "body"),
])
def test_check_fails_otherwise(check, monkeypatch, capsys, responder, reason):
    monkeypatch.setattr("requests.post", FakeGlinerTransport(responder))
    assert check.main() != 0
    out = capsys.readouterr().out
    assert out.startswith("GLINER_E2E=FAIL") and reason in out


def test_check_fails_without_a_detect_url(check, monkeypatch, tmp_path, capsys):
    env = tmp_path / "empty.env"
    env.write_text("AWS_REGION=eu-central-1\n")
    monkeypatch.setenv("PII_FW_ENV_FILE", str(env))
    assert check.main() != 0
    assert "PII_DETECT_URL" in capsys.readouterr().out
