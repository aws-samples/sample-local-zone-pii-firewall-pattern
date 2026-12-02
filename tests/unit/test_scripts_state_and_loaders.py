# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Deploy-script helpers: the state file, the RulesDB DDL loader, the bounded boto
config, and the sample-document renderer."""
from __future__ import annotations

import importlib.util
import stat
from types import SimpleNamespace

import pytest
from botocore.config import Config

import deadlines
import generate_samples
from deploy_test_support import load_deploy


@pytest.fixture(scope="module")
def deploy():
    return load_deploy("pii_fw_deploy_scripts_state")


# --------------------------------------------------------------------------- #
# deploy.save_state
# --------------------------------------------------------------------------- #
def test_the_state_file_is_written_readable_only_by_the_operator(deploy, monkeypatch,
                                                                 tmp_path):
    target = tmp_path / "state" / "deploy-state.json"
    monkeypatch.setattr(deploy, "STATE_FILE", target)
    deploy.save_state()
    assert target.is_file()
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert stat.S_IMODE(target.parent.stat().st_mode) == 0o700


def test_a_state_file_that_cannot_be_written_is_a_warning_not_an_error(deploy, monkeypatch,
                                                                       tmp_path, capsys):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    monkeypatch.setattr(deploy, "STATE_FILE", blocker / "deploy-state.json")
    deploy.save_state()
    assert "Could not write state file" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# deploy._rulesdb_schema_sql
# --------------------------------------------------------------------------- #
def test_the_rulesdb_ddl_is_loaded_from_the_models_module(deploy):
    assert "CREATE TABLE" in deploy._rulesdb_schema_sql().upper()


@pytest.mark.parametrize("spec", [None, SimpleNamespace(name="_pf_rulesdb_models",
                                                        loader=None)],
                         ids=["no-spec", "no-loader"])
def test_a_models_file_without_a_loader_is_a_step_error(deploy, monkeypatch, spec):
    monkeypatch.setattr(importlib.util, "spec_from_file_location", lambda *_a, **_k: spec)
    with pytest.raises(deploy.StepError, match="no module loader"):
        deploy._rulesdb_schema_sql()


# --------------------------------------------------------------------------- #
# deadlines.BOTO_CONFIG
# --------------------------------------------------------------------------- #
def test_every_bounded_client_gets_explicit_timeouts_and_bounded_retries():
    assert isinstance(deadlines.BOTO_CONFIG, Config)
    assert deadlines.BOTO_CONFIG.connect_timeout == deadlines.CONNECT_TIMEOUT_S
    assert deadlines.BOTO_CONFIG.read_timeout == deadlines.READ_TIMEOUT_S
    assert deadlines.BOTO_CONFIG.retries == {"max_attempts": deadlines.MAX_ATTEMPTS,
                                             "mode": "standard"}


# --------------------------------------------------------------------------- #
# generate_samples.SampleDoc.render
# --------------------------------------------------------------------------- #
def _doc() -> generate_samples.SampleDoc:
    doc = generate_samples.SampleDoc("telecom", "Kurum", "Belge", "Alt başlık", "KB")
    # The branded header and footer need the Unicode font; these tests draw nothing.
    doc.header = lambda: None
    doc.footer = lambda: None
    return doc


def test_render_calls_the_drawing_method_of_each_block_kind_in_order():
    doc = _doc()
    calls = []
    doc.section = lambda title: calls.append(("section", title))
    doc.field = lambda label, value: calls.append(("field", label, value))
    doc.para = lambda label, text: calls.append(("para", label, text))
    doc.gap = lambda height=2.0: calls.append(("gap", height))
    blocks = [("section", "Kimlik"), ("field", "Ad", "Ayşe"), ("gap", 3.0),
              ("para", "Not", "Metin")]
    doc.render(blocks)
    assert calls == blocks
    assert doc.page == 1


def test_render_refuses_an_unknown_block_kind_before_drawing_anything():
    doc = _doc()
    with pytest.raises(ValueError, match=r"Unknown block kind\(s\): \['rows'\]"):
        doc.render([("section", "Kimlik"), ("rows", "Tablo", [("a", "b")])])
    assert doc.page == 0
