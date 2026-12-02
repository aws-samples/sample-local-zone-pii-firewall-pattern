# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Parsing of the host check results scripts/e2e.sh writes (tests/e2e/host_checks.py).

Each host check prints one ``E2E_CHECK name=... status=PASS|FAIL k=v`` line; the
operator side keeps that line and the SSM invocation status in a result file. These
tests cover pass, fail, a missing line, malformed lines, timeouts, a check that did
not run, and the on-demand request/response wait.
"""
from __future__ import annotations

import pytest

import host_checks as hc


def _file(ssm: str, *lines: str, check: str = "backend.luks") -> str:
    return "\n".join([f"check={check}", f"ssm_status={ssm}", *lines]) + "\n"


def test_a_pass_line_with_a_successful_command_passes():
    r = hc.parse_result(_file("Success", "E2E_CHECK name=luks status=PASS volume=data "
                              "state=open type=LUKS2 mounted=/var/lib/pii-firewall"), "luks")
    assert r.passed and r.status == hc.PASS
    assert r.check_id == "backend.luks"
    assert r.fields["mounted"] == "/var/lib/pii-firewall" and r.fields["state"] == "open"
    assert hc.require_pass(r)["volume"] == "data"


def test_a_fail_line_fails_and_keeps_its_fields():
    r = hc.parse_result(_file("Failed", "E2E_CHECK name=luks status=FAIL volume=data "
                              "state=locked"), "luks")
    assert r.status == hc.FAIL and not r.passed
    assert r.fields["state"] == "locked"
    with pytest.raises(AssertionError, match="FAIL"):
        hc.require_pass(r)


def test_a_pass_line_from_a_failed_command_is_a_failure():
    r = hc.parse_result(_file("Failed", "E2E_CHECK name=luks status=PASS"), "luks")
    assert r.status == hc.FAIL and "did not succeed" in r.detail


def test_no_result_line_is_missing():
    r = hc.parse_result(_file("Success"), "luks")
    assert r.status == hc.MISSING and not r.passed


@pytest.mark.parametrize("line,why", [
    ("E2E_CHECK name=luks status=PASS\nE2E_CHECK name=luks status=PASS", "2 E2E_CHECK"),
    ("E2E_CHECK name=luks status=MAYBE", "not PASS or FAIL"),
    ("E2E_CHECK name=vault_health status=PASS", "another check"),
    ("E2E_CHECK name=luks status=PASS state", "key=value"),
    ("E2E_CHECK name=luks status=PASS a=1 a=2", "key=value"),
    ("E2E_CHECK name=luks status=PASS bad-key=1", "key=value"),
    ("E2E_CHECKX name=luks status=PASS", "does not start"),
    ("E2E_CHECK status=PASS", "another check"),
])
def test_a_malformed_line_is_never_a_pass(line, why):
    r = hc.parse_result(_file("Success", *line.split("\n")), "luks")
    assert r.status == hc.MALFORMED and why in r.detail and not r.passed


@pytest.mark.parametrize("ssm", sorted(hc.TIMEOUT_STATES))
def test_a_command_that_did_not_finish_is_a_timeout(ssm):
    r = hc.parse_result(_file(ssm, "E2E_CHECK name=luks status=PASS"), "luks")
    assert r.status == hc.TIMEOUT and not r.passed


def test_lines_other_than_the_result_are_ignored():
    r = hc.parse_result(_file("Success", "noise", "LUKS_STATUS=open",
                              "E2E_CHECK name=luks status=PASS"), "luks")
    assert r.passed


def test_reading_a_result_file(tmp_path):
    (tmp_path / "vault.vault_health.result").write_text(
        _file("Success", "E2E_CHECK name=vault_health status=PASS sealed=false "
              "initialized=true", check="vault.vault_health"))
    r = hc.read_result("vault.vault_health", "vault_health", tmp_path)
    assert r.passed and r.fields["sealed"] == "false"


def test_a_check_without_a_result_file_did_not_run(tmp_path):
    assert hc.read_result("backend.bedrock", "bedrock", tmp_path).status == hc.NOT_RUN


def test_without_the_results_directory_nothing_ran(monkeypatch):
    monkeypatch.delenv(hc.RESULTS_ENV, raising=False)
    assert hc.read_result("backend.bedrock", "bedrock").status == hc.NOT_RUN


@pytest.mark.parametrize("bad", ["", "../x.y", "backend/bedrock", "Backend.bedrock"])
def test_a_check_id_cannot_name_another_path(bad, tmp_path):
    with pytest.raises(ValueError):
        hc.read_result(bad, "bedrock", tmp_path)


def test_describe_shows_the_outcome_and_fields():
    r = hc.parse_result(_file("Success", "E2E_CHECK name=luks status=FAIL state=locked"), "luks")
    text = r.describe()
    assert "backend.luks: FAIL" in text and "state=locked" in text


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_a_request_is_written_and_its_result_read(tmp_path):
    requests, results = tmp_path / "req", tmp_path / "res"
    requests.mkdir()
    results.mkdir()
    clock = _Clock()

    def sleep(seconds):
        clock.now += seconds
        (req,) = list(requests.glob("*.req"))
        assert req.read_text() == "check=journal_times\nsince=1767225600\n"
        assert (req.stat().st_mode & 0o777) == 0o600
        request_id = req.name[:-len(".req")]
        assert request_id.endswith("-journal_times")
        (results / f"{request_id}.result").write_text(_file(
            "Success", "E2E_CHECK name=journal_times status=PASS ocr_ms=1,2 vision_s=-",
            check="backend.journal_times"))

    r = hc.request("journal_times", since=1767225600, timeout=30, requests=requests,
                   results=results, clock=clock, sleep=sleep)
    assert r.passed and r.fields["ocr_ms"] == "1,2"
    assert not list(requests.glob("*.tmp"))


def test_a_request_without_an_answer_times_out(tmp_path):
    clock = _Clock()

    def sleep(seconds):
        clock.now += seconds

    r = hc.request("vision_off", timeout=10, requests=tmp_path, results=tmp_path,
                   clock=clock, sleep=sleep)
    assert r.status == hc.TIMEOUT and "within 10s" in r.detail and not r.passed


def test_a_request_needs_the_directories(monkeypatch):
    monkeypatch.delenv(hc.REQUESTS_ENV, raising=False)
    monkeypatch.delenv(hc.RESULTS_ENV, raising=False)
    assert hc.request("vision_off", timeout=1).status == hc.NOT_RUN


@pytest.mark.parametrize("bad", ["", "Vision_off", "../x", "a b"])
def test_a_request_name_is_validated(bad, tmp_path):
    with pytest.raises(ValueError):
        hc.request(bad, requests=tmp_path, results=tmp_path)
