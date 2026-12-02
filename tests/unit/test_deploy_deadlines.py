# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Every wait in deploy.py and undeploy.py has a deadline.

* Static: every ``ssm_run`` call passes an explicit timeout; every ``send_command``
  sets ``TimeoutSeconds`` and an ``executionTimeout``; every boto3 waiter gets a
  computed WaiterConfig; every polling loop is bounded by a deadline.
* Behaviour, on a fake clock: an SSM command that never finishes makes the step fail
  within its timeout (and is cancelled); the whole-run deadline stops the next wait
  and names what it was waiting for; SSM registration and the retry loops give up
  on time.
* Each step's start time and duration are recorded for the final summary, and every
  boto3 client gets explicit connect/read timeouts and bounded retries.
"""
from __future__ import annotations

import ast

import pytest

from deploy_test_support import REPO_ROOT, SsmRecorder, load_deploy

import deadlines


DEPLOY = REPO_ROOT / "scripts" / "deploy.py"
UNDEPLOY = REPO_ROOT / "scripts" / "undeploy.py"


def _tree(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def _calls(tree, attr):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name == attr:
                yield node


def _kw(call, name):
    return next((k.value for k in call.keywords if k.arg == name), None)


# --------------------------------------------------------------------------- #
# Static checks over both scripts
# --------------------------------------------------------------------------- #
def test_every_ssm_run_call_passes_an_explicit_timeout():
    calls = list(_calls(_tree(DEPLOY), "ssm_run"))
    assert len(calls) > 40
    untimed = [c.lineno for c in calls if _kw(c, "timeout") is None]
    assert not untimed, f"ssm_run without timeout= at lines {untimed}"


@pytest.mark.parametrize("path", [DEPLOY, UNDEPLOY])
def test_every_send_command_bounds_delivery_and_execution(path):
    calls = list(_calls(_tree(path), "send_command"))
    assert calls
    for call in calls:
        assert _kw(call, "TimeoutSeconds") is not None, f"{path.name}:{call.lineno}"
        params = ast.unparse(_kw(call, "Parameters"))
        assert "executionTimeout" in params, f"{path.name}:{call.lineno}"


@pytest.mark.parametrize("path", [DEPLOY, UNDEPLOY])
def test_every_waiter_gets_a_computed_deadline(path):
    waits = [c for c in _calls(_tree(path), "wait") if _kw(c, "WaiterConfig") is not None
             or isinstance(c.func, ast.Attribute)]
    waiter_waits = [c for c in waits if "get_waiter" in ast.unparse(c.func)
                    or _kw(c, "WaiterConfig") is not None]
    assert waiter_waits
    for call in waiter_waits:
        config = _kw(call, "WaiterConfig")
        assert config is not None and "waiter_config" in ast.unparse(config), \
            f"{path.name}:{call.lineno} uses a fixed WaiterConfig"


@pytest.mark.parametrize("path", [DEPLOY, UNDEPLOY])
def test_every_polling_loop_is_bounded_by_a_deadline(path):
    for node in ast.walk(_tree(path)):
        if not isinstance(node, ast.While):
            continue
        sleeps = [c for c in ast.walk(node) if isinstance(c, ast.Call)
                  and ast.unparse(c.func) == "time.sleep"]
        if not sleeps:
            continue
        test = ast.unparse(node.test)
        assert "monotonic" in test and ("deadline" in test or "until" in test), \
            f"{path.name}:{node.lineno}: while {test}"


def test_the_long_steps_have_named_timeouts():
    deploy = load_deploy("pii_fw_deploy_timeouts")
    t = deploy.TIMEOUTS
    assert t["ssm_registration"] == 600
    assert t["gliner_runtime"] == t["gliner_deps"] == 1200
    # The vLLM image and the Gemma 4 E2B BF16 weights come over the NAT instance.
    assert t["vllm_image_pull"] >= 1800 and t["vl_weights"] >= 2700
    assert deploy.DEFAULT_DEADLINE_MIN == 90
    source = DEPLOY.read_text(encoding="utf-8")
    for key in ("gliner_runtime", "gliner_deps", "ocr_setup", "vllm_image_pull", "vl_weights",
                "embedding_weights", "vl_prepare", "vl_ready", "vl_smoke",
                "postgres_install", "app_install", "middleware_install", "luks_volume"):
        assert f'TIMEOUTS["{key}"]' in source, key
    assert "timeout=3600" not in source and "timeout=2400" not in source


# --------------------------------------------------------------------------- #
# Behaviour on a fake clock
# --------------------------------------------------------------------------- #
class Clock:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr("time.monotonic", c.monotonic)
    monkeypatch.setattr("time.sleep", c.sleep)
    return c


class NeverFinishingSsm:
    def __init__(self):
        self.sent = []
        self.cancelled = []

    def send_command(self, **kw):
        self.sent.append(kw)
        return {"Command": {"CommandId": "cmd-1"}}

    def get_command_invocation(self, CommandId, InstanceId):
        return {"Status": "InProgress"}

    def cancel_command(self, CommandId, InstanceIds):
        self.cancelled.append((CommandId, InstanceIds))

    def describe_instance_information(self, Filters):
        return {"InstanceInformationList": []}


def test_a_command_that_never_finishes_fails_within_its_timeout(clock):
    deploy = load_deploy("pii_fw_deploy_never_finishes")
    ssm = NeverFinishingSsm()
    start = clock.now
    status, out, err = deploy.ssm_run(ssm, "i-0abc", ["sleep infinity"], timeout=300,
                                      comment="pii-fw-gliner-runtime")
    assert status == "TimedOut" and out == ""
    assert "pii-fw-gliner-runtime" in err and "i-0abc" in err
    assert clock.now - start <= 300 + deploy.SSM_POLL_GRACE_S + 5
    assert ssm.cancelled == [("cmd-1", ["i-0abc"])], "the command keeps running otherwise"
    (sent,) = ssm.sent
    assert sent["TimeoutSeconds"] == 300
    assert sent["Parameters"]["executionTimeout"] == ["300"]


def test_a_step_that_never_finishes_fails_naming_what_and_where(clock, monkeypatch):
    deploy = load_deploy("pii_fw_deploy_step_never_finishes")
    import artifacts

    class S3:
        def put_object(self, **kw):
            pass

    monkeypatch.setattr(deploy, "ARTIFACTS", artifacts.ArtifactStore(
        S3(), "pii-firewall-cfn-artifacts-111122223333-eu-central-1", "pii-fw-test",
        "eu-central-1"))
    ssm = NeverFinishingSsm()

    class Session:
        def client(self, name):
            return ssm

    start = clock.now
    with pytest.raises(deploy.StepError) as raised:
        deploy.deploy_ocr_service(Session(), "i-0pd")
    # File delivery is the first command; it times out and the step fails.
    assert "i-0pd" in str(raised.value) and "TimedOut" in str(raised.value)
    assert clock.now - start <= deploy.TIMEOUTS["file_delivery"] + deploy.SSM_POLL_GRACE_S + 5


def test_the_deploy_deadline_caps_every_wait_and_names_it(clock, monkeypatch):
    deploy = load_deploy("pii_fw_deploy_deadline")
    monkeypatch.setattr(deploy, "DEADLINE", deadlines.Deadline(100, label="deploy"))
    ssm = NeverFinishingSsm()
    deploy.ssm_run(ssm, "i-1", ["x"], timeout=1200, comment="pii-fw-vl-status-image")
    assert ssm.sent[0]["Parameters"]["executionTimeout"] == ["100"], "capped by the deadline"
    clock.now += 500
    with pytest.raises(deploy.DeadlineReached) as raised:
        deploy.ssm_run(ssm, "i-1", ["x"], timeout=1200, comment="pii-fw-vl-status-image")
    assert "pii-fw-vl-status-image" in str(raised.value) and "i-1" in str(raised.value)
    assert "deadline of 2 min" in str(raised.value)


def test_ssm_registration_gives_up_after_ten_minutes(clock):
    deploy = load_deploy("pii_fw_deploy_registration")
    start = clock.now
    with pytest.raises(deploy.StepError, match="did not come Online"):
        deploy.wait_for_ssm(NeverFinishingSsm(), "i-0new")
    assert clock.now - start <= 600 + 15


def test_retry_loops_stop_at_their_budget(clock, monkeypatch):
    deploy = load_deploy("pii_fw_deploy_retry_budget")
    SsmRecorder(deploy, monkeypatch)
    monkeypatch.setattr("time.sleep", clock.sleep)  # SsmRecorder made it a no-op

    def slow_failure(ssm, iid, commands, timeout, comment=""):
        clock.now += timeout
        return "Failed", "GLINER_E2E=FAIL reason=x", ""

    monkeypatch.setattr(deploy, "ssm_run", slow_failure)
    monkeypatch.setattr(deploy, "_ship_backend_check", lambda ssm, iid, name: "/x/" + name)

    class Session:
        def client(self, name):
            return object()

    start = clock.now
    with pytest.raises(deploy.StepError, match="gave up after"):
        deploy.verify_backend_detection(Session(), "i-backend", attempts=50, budget=600)
    assert clock.now - start <= 600 + 300 + 15


def test_undeploy_luks_close_is_bounded_and_cancelled(clock, monkeypatch):
    spec = __import__("importlib.util").util.spec_from_file_location("pii_fw_undeploy_t", UNDEPLOY)
    undeploy = __import__("importlib.util").util.module_from_spec(spec)
    spec.loader.exec_module(undeploy)
    ssm = NeverFinishingSsm()

    class Session:
        def client(self, name):
            return ssm

    start = clock.now
    undeploy.close_luks_volumes(Session(), {"backend_instance_id": "i-b"}, timeout=120)
    assert clock.now - start <= 120 + 60 + 10
    assert ssm.cancelled == [("cmd-1", ["i-b"])]
    assert ssm.sent[0]["TimeoutSeconds"] == 120


# --------------------------------------------------------------------------- #
# Step timings and bounded clients
# --------------------------------------------------------------------------- #
def test_every_step_records_its_start_and_duration(clock, capsys):
    deploy = load_deploy("pii_fw_deploy_step_clock")
    with deploy.Step(1, "First"):
        clock.now += 12
    with pytest.raises(deploy.StepError):
        with deploy.Step("11b", "Slow one"):
            clock.now += 700
            raise deploy.StepError("boom")
    out = capsys.readouterr().out
    assert "==> [1/16] First" in out and "(started " in out
    records = deploy.STEP_CLOCK.records
    assert [(r.index, round(r.seconds), r.status) for r in records] == [
        ("1", 12, "ok"), ("11b", 700, "FAILED")]
    lines = deploy.STEP_CLOCK.summary_lines()
    assert "12.0s" in lines[0] and "11m40s" in lines[1] and "<- slow" in lines[1]
    assert lines[-1].strip().startswith("total")


def test_a_step_started_after_the_deadline_fails_at_once(clock, monkeypatch):
    deploy = load_deploy("pii_fw_deploy_step_deadline")
    monkeypatch.setattr(deploy, "DEADLINE", deadlines.Deadline(60, label="deploy"))
    clock.now += 61
    with pytest.raises(deploy.DeadlineReached, match="starting this step"):
        with deploy.Step(12, "Gemma"):
            pass
    assert deploy.STEP_CLOCK.records[-1].status == "FAILED"


def test_every_client_gets_connect_read_timeouts_and_bounded_retries():
    made = {}

    class Raw:
        def client(self, name, **kw):
            made[name] = kw
            return name

    session = deadlines.BoundedSession(Raw())
    session.client("ssm")
    config = made["ssm"]["config"]
    assert config.connect_timeout == deadlines.CONNECT_TIMEOUT_S
    assert config.read_timeout == deadlines.READ_TIMEOUT_S
    assert config.retries == {"max_attempts": deadlines.MAX_ATTEMPTS, "mode": "standard"}
    for path in (DEPLOY, UNDEPLOY):
        assert "deadlines.BoundedSession(" in path.read_text(encoding="utf-8")


def test_both_scripts_take_a_deadline_flag():
    deploy = load_deploy("pii_fw_deploy_flag")
    assert deploy.build_parser().parse_args([]).deadline_min == 90
    assert deploy.build_parser().parse_args(["--deadline-min", "30"]).deadline_min == 30
    spec = __import__("importlib.util").util.spec_from_file_location("pii_fw_undeploy_f", UNDEPLOY)
    undeploy = __import__("importlib.util").util.module_from_spec(spec)
    spec.loader.exec_module(undeploy)
    assert undeploy.build_parser().parse_args([]).deadline_min == undeploy.DEFAULT_DEADLINE_MIN
