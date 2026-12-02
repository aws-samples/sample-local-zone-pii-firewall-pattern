# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The deploy tooling stays closed on an error type it does not list.

Each script catches the concrete error types its calls raise. An error of any other
type (``AttributeError`` here) must still end closed:

* deploy.py: the step fails, the partial state is saved and the run exits 1;
* the GLiNER server deploy.py ships: the request is answered 500 with no detections,
  and the error's record in the server log keeps only the class name;
* inventory.py: the kind is reported as ``could not check <kind>`` and the inventory
  exits 1, never "clean";
* undeploy.py: the run does not report a clean teardown and exits non-zero.
"""
from __future__ import annotations

import importlib.util
import logging
import sys
import types
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError

import inventory
from deploy_test_support import REPO_ROOT, load_deploy

# A value the error carries; it must never appear in a service log.
_MESSAGE = "value-that-must-not-be-printed"


def _raise_attribute_error(*_args, **_kwargs):
    raise AttributeError(_MESSAGE)


# --------------------------------------------------------------------------- #
# scripts/deploy.py
# --------------------------------------------------------------------------- #
class _Sts:
    def get_caller_identity(self):
        return {"Arn": "arn:aws:sts::111122223333:assumed-role/test/session",
                "Account": "111122223333"}


class _Session:
    def client(self, name, **_):
        return _Sts() if name == "sts" else SimpleNamespace(name=name)


@pytest.fixture
def deploy(monkeypatch, tmp_path):
    module = load_deploy("pii_fw_deploy_fail_closed")
    monkeypatch.setenv("PII_FW_STATE_FILE", str(tmp_path / "state.json"))
    monkeypatch.setattr(module, "boto3", SimpleNamespace(Session=lambda **_: object()))
    monkeypatch.setattr(module.deadlines, "BoundedSession", lambda _s: _Session())
    monkeypatch.setattr(module, "confirm", lambda args: None)
    module.saved = []
    monkeypatch.setattr(module, "save_state", lambda: module.saved.append(True))
    return module


def test_an_unexpected_error_in_a_step_fails_the_step_and_the_run(deploy, monkeypatch,
                                                                  capsys):
    monkeypatch.setattr(deploy, "ensure_certificate", _raise_attribute_error)
    with pytest.raises(SystemExit) as stopped:
        deploy.main(["--yes"])
    assert stopped.value.code == 1
    captured = capsys.readouterr()
    assert "Self-signed ACM certificate — failed after" in captured.err
    assert "Unexpected error (AttributeError)" in captured.err
    assert "Partial state saved" in captured.err
    assert deploy.saved, "the partial state is saved"
    assert [r.status for r in deploy.STEP_CLOCK.records] == ["FAILED"]


def test_a_listed_error_in_a_step_returns_1(deploy, monkeypatch, capsys):
    def refused(*_a, **_k):
        raise ClientError({"Error": {"Code": "AccessDenied", "Message": "no"}}, "ImportCertificate")

    monkeypatch.setattr(deploy, "ensure_certificate", refused)
    assert deploy.main(["--yes"]) == 1
    assert "Unexpected error:" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# The GLiNER server source in deploy.py
# --------------------------------------------------------------------------- #
@pytest.fixture
def gliner_server(monkeypatch, tmp_path):
    """The server source loaded as a module, with a model whose predict raises."""
    pytest.importorskip("fastapi")
    model = SimpleNamespace(predict_entities=_raise_attribute_error)
    fake = types.ModuleType("gliner")
    fake.GLiNER = SimpleNamespace(from_pretrained=lambda *a, **k: model)
    monkeypatch.setitem(sys.modules, "gliner", fake)
    monkeypatch.setenv("GLINER_SERVING_RUNTIME", "torch")
    server_py = tmp_path / "pii_fw_gliner_server.py"
    server_py.write_text(load_deploy("pii_fw_deploy_gliner_src")._GLINER_SERVER_PY)
    spec = importlib.util.spec_from_file_location("pii_fw_gliner_server", server_py)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_an_unexpected_model_error_is_a_500_with_no_detections(gliner_server):
    from fastapi.testclient import TestClient

    client = TestClient(gliner_server.app, raise_server_exceptions=False)
    resp = client.post("/detect", json={"text": "Ahmet Yılmaz aradı."})
    assert resp.status_code == 500
    assert "entities" not in resp.text and _MESSAGE not in resp.text


def test_the_server_log_keeps_only_the_class_name_of_an_escaped_error(gliner_server):
    record = logging.LogRecord("uvicorn.error", logging.ERROR, __file__, 1,
                               "Exception in ASGI application", None, None)
    try:
        _raise_attribute_error()
    except AttributeError:
        record.exc_info = sys.exc_info()
    for check in logging.getLogger("uvicorn.error").filters:
        check.filter(record)
    assert record.exc_info is None and record.exc_text is None
    assert record.getMessage() == "Exception in ASGI application (AttributeError)"


def test_the_gliner_server_ships_with_log_safety():
    source = (REPO_ROOT / "scripts" / "deploy.py").read_text(encoding="utf-8")
    assert 'f"{GLINER_APP_DIR}/log_safety.py",\n                 LOG_SAFETY_SRC.read_bytes()' \
        in source
    runtime_sh = (REPO_ROOT / "scripts" / "pii-detect" / "gliner-runtime.sh").read_text()
    assert '"$APP_DIR/log_safety.py"' in runtime_sh, "a changed log_safety.py restarts it"


# --------------------------------------------------------------------------- #
# scripts/inventory.py
# --------------------------------------------------------------------------- #
class _Pages:
    def paginate(self, **_):
        return [{}]


class _Empty:
    """Every list or describe call answers with nothing, except describe_volumes."""

    def __getattr__(self, name):
        if name == "describe_volumes":
            return _raise_attribute_error
        if name == "get_paginator":
            return lambda *_a, **_k: _Pages()
        if name == "describe_stacks":
            def missing(**_):
                raise ClientError({"Error": {"Code": "ValidationError",
                                             "Message": "Stack does not exist"}}, "Op")
            return missing
        return lambda **_: {}


class _InventoryAws:
    def client(self, name, **_):
        return _Sts() if name == "sts" else _Empty()


def test_an_unexpected_error_in_one_lister_fails_the_inventory(monkeypatch, tmp_path,
                                                               capsys):
    import boto3

    import deadlines

    monkeypatch.setenv("PII_FW_STATE_FILE", str(tmp_path / "state.json"))
    monkeypatch.setattr(boto3, "Session", lambda **_: object())
    monkeypatch.setattr(deadlines, "BoundedSession", lambda _s: _InventoryAws())
    # report() writes to the stdout bound when inventory was imported; give it this one.
    real_report = inventory.report
    monkeypatch.setattr(inventory, "report",
                        lambda name, items: real_report(name, items, sys.stdout))
    assert inventory.main(["--stack-name", "pii-fw-e2e"]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert "could not check volumes (AttributeError)" in lines
    assert "LEFTOVER kind=unverified id=volumes detail=AttributeError" in lines
    assert lines[-1].startswith("NOT_CLEAN stack=pii-fw-e2e")
    assert not any(line.startswith("CLEAN") for line in lines)


# --------------------------------------------------------------------------- #
# scripts/undeploy.py
# --------------------------------------------------------------------------- #
@pytest.fixture
def undeploy(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("pii_fw_undeploy_fail_closed",
                                                  REPO_ROOT / "scripts" / "undeploy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("PII_FW_STATE_FILE", str(tmp_path / "state.json"))
    return module


def test_an_unexpected_session_error_fails_the_teardown(undeploy, monkeypatch, capsys):
    monkeypatch.setattr(undeploy, "boto3",
                        SimpleNamespace(Session=_raise_attribute_error))
    with pytest.raises(AttributeError):
        undeploy.main(["--yes"])
    assert "Teardown complete" not in capsys.readouterr().out


def test_a_session_refusal_fails_the_teardown_with_exit_1(undeploy, monkeypatch, capsys):
    def refused(**_):
        raise ClientError({"Error": {"Code": "ExpiredToken", "Message": "x"}},
                          "GetCallerIdentity")

    monkeypatch.setattr(undeploy, "boto3", SimpleNamespace(Session=refused))
    assert undeploy.main(["--yes"]) == 1
    assert "Teardown complete" not in capsys.readouterr().out
