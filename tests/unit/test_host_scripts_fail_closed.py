# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Host scripts stay closed on an error type they do not list.

Each script catches the concrete error types its calls raise. An error of any other
type (``AttributeError`` here) must still end closed:

* the Backend check scripts (scripts/backend-checks) print their FAIL line and exit
  with status 1, never PASS, and the error's message is not printed;
* the GLiNER runtime check (scripts/pii-detect) prints a FAIL decision, exits 2 and
  writes no decision;
* the LUKS key helper (scripts/luks) writes no key and exits 1, so the volume stays
  closed;
* the artifact installer (scripts/host) deletes its partial copy, keeps the previous
  file and does not report success.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import runpy
import sys
import types
from pathlib import Path

import pytest

import check_common
import db_connection

_REPO = Path(__file__).resolve().parents[2]
_CHECKS = _REPO / "scripts" / "backend-checks"
# A value the error carries; it must never appear in a script's output.
_MESSAGE = "value-that-must-not-be-printed"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module by name
    spec.loader.exec_module(module)
    return module


def _raise_attribute_error(*_args, **_kwargs):
    raise AttributeError(_MESSAGE)


# --------------------------------------------------------------------------- #
# scripts/backend-checks
# --------------------------------------------------------------------------- #
BACKEND_CHECKS = [
    ("ocr_e2e_check.py", [], "OCR_E2E=FAIL reason=unexpected-error-AttributeError"),
    ("vision_probe_check.py", ["1"],
     "E2E_CHECK name=vision status=FAIL reason=unexpected-error-AttributeError"),
    ("gliner_e2e_check.py", [], "GLINER_E2E=FAIL reason=unexpected-error-AttributeError"),
    ("gliner_probe_check.py", [],
     "E2E_CHECK name=gliner status=FAIL reason=unexpected-error-AttributeError"),
    ("db_e2e_check.py", [], "RULESDB_CONN_FAIL reason=unexpected-error-AttributeError"),
    ("vault_e2e_check.py", [], "VAULT_E2E=FAIL reason=unexpected-error-AttributeError"),
    ("inference_health_check.py", ["http://10.0.2.17:8000", "/health"],
     "INFERENCE_HEALTH=FAIL reason=unexpected-error-AttributeError"),
    ("vl_smoke_check.py", ["http://10.0.2.30:8000", "gemma-4-e2b-it", "nomic-embed-text-v1.5"],
     "VL_SMOKE=FAIL reason=unexpected-error-AttributeError"),
]


def _run_as_script(name: str, args: list, monkeypatch) -> int:
    """Run a check the way the host does (``python3 <name> <args>``), in this process."""
    monkeypatch.setattr(sys, "argv", [str(_CHECKS / name), *args])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(_CHECKS / name), run_name="__main__")
    return stopped.value.code


@pytest.mark.parametrize("name,args,fail_line", BACKEND_CHECKS,
                         ids=[c[0] for c in BACKEND_CHECKS])
def test_an_unexpected_error_in_a_backend_check_is_a_fail_with_exit_1(
        name, args, fail_line, monkeypatch, capsys):
    monkeypatch.setattr(check_common, "prepare_backend", _raise_attribute_error)
    assert _run_as_script(name, args, monkeypatch) == 1
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [fail_line]
    assert "PASS" not in captured.out
    assert _MESSAGE not in captured.out + captured.err


def test_an_unexpected_error_after_the_vault_credential_still_revokes_it(monkeypatch, capsys):
    from orchestrator.vault_client import VaultClient

    revoked = []
    monkeypatch.setattr(check_common, "prepare_backend", lambda: None)
    monkeypatch.setattr(VaultClient, "from_env", classmethod(lambda cls: object()))
    monkeypatch.setattr(db_connection, "configure",
                        lambda vault: types.SimpleNamespace(get=_raise_attribute_error))
    monkeypatch.setattr(db_connection, "revoke", lambda: revoked.append(True))
    assert _run_as_script("db_e2e_check.py", [], monkeypatch) == 1
    out = capsys.readouterr().out
    assert out.splitlines() == ["RULESDB_CONN_FAIL reason=unexpected-error-AttributeError"]
    assert revoked == [True]


def test_run_check_returns_the_status_of_a_check_that_handles_its_errors():
    assert check_common.run_check(lambda: 0, _raise_attribute_error) == 0
    assert check_common.run_check(lambda: 1, _raise_attribute_error) == 1


# --------------------------------------------------------------------------- #
# scripts/pii-detect/gliner_runtime_check.py
# --------------------------------------------------------------------------- #
def test_an_unexpected_error_in_the_runtime_check_is_a_fail_and_no_decision(
        tmp_path, monkeypatch, capsys):
    rc = _load(_REPO / "scripts" / "pii-detect" / "gliner_runtime_check.py",
               "pii_fw_gliner_runtime_check_closed")
    env = tmp_path / "model.env"
    env.write_text("MODEL_ID=urchade/gliner_multi_pii-v1\nGLINER_LABELS=person,email\n")
    model = types.SimpleNamespace(
        model=types.SimpleNamespace(parameters=lambda: []),
        predict_entities=_raise_attribute_error,
    )
    fake_gliner = types.ModuleType("gliner")
    fake_gliner.GLiNER = types.SimpleNamespace(from_pretrained=lambda model_id: model)
    monkeypatch.setitem(sys.modules, "gliner", fake_gliner)
    monkeypatch.setattr(rc, "_versions", lambda: {"gliner": "test"})
    with pytest.raises(SystemExit) as stopped:
        rc.run(["--env-file", str(env), "--runtime-dir", str(tmp_path / "runtime"),
                "--samples", str(_REPO / "scripts" / "pii-detect" / "gliner_samples.json")])
    assert stopped.value.code == 2
    out = capsys.readouterr().out
    assert out.splitlines()[-1] == ("GLINER_RUNTIME_DECISION=FAIL reason=unexpected error "
                                    "(AttributeError)")
    assert _MESSAGE not in out
    assert not (tmp_path / "runtime" / rc.DECISION_FILE).exists()


# --------------------------------------------------------------------------- #
# scripts/luks/luks_key.py
# --------------------------------------------------------------------------- #
@pytest.fixture
def luks_key():
    return _load(_REPO / "scripts" / "luks" / "luks_key.py", "pii_fw_luks_key_closed")


@pytest.fixture
def luks_env(tmp_path):
    path = tmp_path / "pii-firewall.env"
    path.write_text("VAULT_ADDR=https://10.0.2.200:8200\n")
    return str(path)


def test_an_unexpected_error_in_the_luks_key_helper_writes_no_key(
        luks_key, luks_env, monkeypatch, capsys):
    monkeypatch.setattr(luks_key, "fetch_key", _raise_attribute_error)
    with pytest.raises(SystemExit) as stopped:
        luks_key.main(["--env-file", luks_env, "pii-firewall/luks/backend"])
    assert stopped.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == "luks_key: fetch key from Vault failed (AttributeError)"
    assert _MESSAGE not in captured.err


def test_a_cognito_refusal_in_the_luks_key_helper_exits_1_with_no_key(
        luks_key, luks_env, monkeypatch, capsys):
    from botocore.exceptions import ClientError

    def refused(env, path):
        raise ClientError({"Error": {"Code": "AccessDeniedException", "Message": _MESSAGE}},
                          "DescribeUserPoolClient")

    monkeypatch.setattr(luks_key, "fetch_key", refused)
    assert luks_key.main(["--env-file", luks_env, "pii-firewall/luks/backend"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == "luks_key: fetch key from Vault failed (ClientError)"


# --------------------------------------------------------------------------- #
# scripts/host/artifact_install.py
# --------------------------------------------------------------------------- #
def test_an_unexpected_error_during_install_deletes_the_partial_copy(tmp_path, monkeypatch):
    installer = _load(_REPO / "scripts" / "host" / "artifact_install.py",
                      "pii_fw_artifact_install_closed")
    dest = tmp_path / "app" / "server.py"
    dest.parent.mkdir()
    dest.write_bytes(b"previous version\n")
    content = b"next version\n"
    work = tmp_path / "work"
    work.mkdir()
    (work / "f0").write_bytes(content)
    (work / "manifest.json").write_text(json.dumps({"files": [{
        "src": "f0", "dest": str(dest), "size": len(content), "mode": "0644",
        "sha256": hashlib.sha256(content).hexdigest(), "name": "server.py"}]}))
    monkeypatch.setattr(installer.os, "fsync", _raise_attribute_error)
    out = io.StringIO()
    with pytest.raises(AttributeError):
        installer.run(str(work), out)
    assert dest.read_bytes() == b"previous version\n"
    assert os.listdir(dest.parent) == ["server.py"], "the partial copy is deleted"
    assert "ARTIFACTS_OK" not in out.getvalue()
