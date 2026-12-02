# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Host scripts for the PII-Detection host and the OCR deploy check.

* the static rules every host script follows (shellcheck itself is run by hand, as
  for the other host scripts: ``shellcheck scripts/pii-detect/*.sh``);
* converge from any state: content-compared installs, stamped pip / restart decisions;
* the OCR service is bound to loopback only;
* the middleware installer carries the /ocr route; deploy passes it for GLiNER only;
* the Backend-side OCR check recognises the sample words and rejects near misses.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

from deploy_test_support import FakeSession, OUTPUTS, SsmRecorder, load_deploy, make_args

_REPO = Path(__file__).resolve().parents[2]
_DIR = _REPO / "scripts" / "pii-detect"
_SCRIPTS = sorted(_DIR.glob("*.sh"))
_INSTALL = _REPO / "scripts" / "inference-auth" / "install.sh"


def test_the_new_host_scripts_exist():
    assert {p.name for p in _SCRIPTS} == {"ocr-setup.sh", "gliner-runtime.sh",
                                          "host-usage.sh"}


@pytest.mark.parametrize("path", _SCRIPTS, ids=lambda p: p.name)
def test_static_rules(path):
    text = path.read_text()
    assert text.startswith("#!/usr/bin/env bash")
    assert "set -euo pipefail" in text
    assert "shellcheck disable" not in text
    assert "/" + "tmp" not in text
    assert not re.search(r"set\s+-[a-z]*x", text)


def test_ocr_setup_converges():
    text = (_DIR / "ocr-setup.sh").read_text()
    assert 'cmp -s "$src" "$dst"' in text                     # replace only on change
    assert '.requirements.sha256' in text                     # pip only on change
    assert 'if [[ "$changed" -eq 1 ]] || ! systemctl is-active --quiet "$UNIT"' in text
    assert "OCR_LISTEN_HOST=127.0.0.1" in text                # loopback bind
    assert "PADDLE_PDX_CACHE_HOME=$CACHE_DIR" in text         # weights kept on the host
    assert '"loaded": true' in text                           # waits for the pipeline
    assert "non-loopback" in text


def test_gliner_runtime_converges():
    text = (_DIR / "gliner-runtime.sh").read_text()
    assert 'cmp -s "$work/env" "$ENV_FILE"' in text
    assert '"$want" != "$have"' in text and "serving.sha256" in text
    # It prints only the check's summary lines, never the rest of its output.
    assert "grep -E '^(GLINER_|WARN GLINER_)'" in text


def test_the_ocr_requirements_are_pinned():
    for line in (_DIR / "ocr-requirements.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            assert re.fullmatch(r"[a-z0-9_.-]+==[0-9][0-9A-Za-z.]*", line), line


def test_the_middleware_installer_writes_the_route_settings():
    text = _INSTALL.read_text()
    assert "UPSTREAM_ROUTES=$UPSTREAM_ROUTES" in text
    assert "M2M_ONLY_PATHS=$M2M_ONLY_PATHS" in text


def test_only_the_pii_detect_host_gets_the_ocr_route(monkeypatch):
    deploy = load_deploy()
    rec = SsmRecorder(deploy, monkeypatch)
    for iid, routes in (("i-gliner", deploy.PII_DETECT_UPSTREAM_ROUTES), ("i-vl", "")):
        deploy.install_auth_middleware(
            FakeSession(), make_args(deploy), iid, app_dir="/opt/x", inference_unit="u",
            outputs=dict(OUTPUTS), m2m_client_id=OUTPUTS["CognitoM2MClientId"],
            label=iid, routes=routes,
            m2m_only_paths="/ocr" if routes else "")
    gliner = next(r.text for r in rec.runs if r.instance == "i-gliner" and "install.sh" in r.text)
    vl = next(r.text for r in rec.runs if r.instance == "i-vl" and "install.sh" in r.text)
    assert "export UPSTREAM_ROUTES='/ocr=http://127.0.0.1:8002'" in gliner
    assert "export M2M_ONLY_PATHS='/ocr'" in gliner
    assert "export UPSTREAM_ROUTES=''" in vl


# --------------------------------------------------------------------------- #
# Backend-side OCR check
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def check():
    path = _REPO / "scripts" / "backend-checks" / "ocr_e2e_check.py"
    spec = importlib.util.spec_from_file_location("pii_fw_ocr_e2e_check", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _box(x):
    return (x, 10.0, x + 50.0, 40.0)


def test_the_check_accepts_the_sample_words(check):
    words = [("Hasta:", _box(0)), ("Ahmet", _box(60)), ("Kaya", _box(120)),
             ("Telefon:", _box(0)), ("0532", _box(60)), ("418", _box(120)),
             ("27", _box(180)), ("63", _box(240))]
    assert check._found(words, 1400, 420) == ""


@pytest.mark.parametrize("words, why", [
    ([("Ahmet", _box(0)), ("0532418", _box(60)), ("2763", _box(120))], "name word"),
    ([("Ahmet", _box(0)), ("Kaya", _box(60)), ("0532", _box(120))], "phone digits"),
    ([("Ahmet", _box(0)), ("Kaya", (5, 5, 5, 9)), ("05324182763", _box(9))], "name word"),
    ([("Ahmet", _box(0)), ("Kaya", _box(9)), ("05324182763", (0, 0, 5000, 9))], "no box"),
])
def test_the_check_rejects_near_misses(check, words, why):
    assert why in check._found(words, 1400, 420)


def test_the_check_reads_the_page_through_the_client_more_than_once(check):
    """Consecutive requests reach the service on new connections, not only the first."""
    assert check.CLIENT_READS >= 2
    source = (_REPO / "scripts" / "backend-checks" / "ocr_e2e_check.py").read_text()
    assert "for attempt in range(1, CLIENT_READS + 1):" in source
    assert "fragments = engine(image)" in source.split("for attempt in range(1,", 1)[1]


def test_the_sample_page_is_generated_at_check_time(check):
    image = check.sample_page()
    assert image.size == (1400, 420)
    assert check.png_bytes(image).startswith(b"\x89PNG")


# --------------------------------------------------------------------------- #
# OCR runtime: oneDNN, threads, paddlepaddle pin, benchmark cleanup
# --------------------------------------------------------------------------- #
def test_ocr_setup_writes_the_threads_and_onednn_settings():
    text = (_DIR / "ocr-setup.sh").read_text()
    assert 'OCR_CPU_THREADS="${OCR_CPU_THREADS:-4}"' in text
    assert 'OCR_ENABLE_MKLDNN="${OCR_ENABLE_MKLDNN:-1}"' in text
    env_block = text.split('cat > "$work/env" <<ENV', 1)[1].split("\nENV\n", 1)[0]
    assert "OCR_CPU_THREADS=$OCR_CPU_THREADS" in env_block
    assert "OCR_ENABLE_MKLDNN=$OCR_ENABLE_MKLDNN" in env_block
    # Both are validated before they reach the env file.
    assert '[[ "$OCR_CPU_THREADS" =~ ^[0-9]{1,3}$ ]]' in text
    assert '[[ "$OCR_ENABLE_MKLDNN" =~ ^[01]$ ]]' in text


def test_ocr_setup_brings_an_installed_paddlepaddle_to_its_pin():
    """A venv with another paddlepaddle reinstalls; a matching one is left alone."""
    text = (_DIR / "ocr-setup.sh").read_text()
    assert "pinned_paddle=\"$(awk -F'==' '$1 == \"paddlepaddle\"" in text
    assert 'if [[ "$want" != "$have" || "$have_paddle" != "$pinned_paddle" ]]; then' in text
    install = text.split('if [[ "$want" != "$have" || "$have_paddle"', 1)[1].split("\nfi\n", 1)[0]
    assert '"$VENV/bin/pip" install -q -r "$OCR_DIR/requirements.txt"' in install
    assert '[[ "$have_paddle" == "$pinned_paddle" ]]' in install       # verified after
    assert 'printf \'%s\\n\' "$want" > "$req_stamp"' in install          # stamp last
    assert "changed=1" in install                                     # restarts once


def test_ocr_setup_removes_the_benchmark_directory_when_present():
    text = (_DIR / "ocr-setup.sh").read_text()
    assert "BENCH_DIR=/var/lib/pii-detect-bench" in text
    assert 'if [[ -d "$BENCH_DIR" ]]; then\n  rm -rf -- "$BENCH_DIR"' in text


def test_host_usage_reports_the_ocr_runtime_from_the_host_env():
    text = (_DIR / "host-usage.sh").read_text()
    assert 'OCR_ENV_FILE="${OCR_ENV_FILE:-/etc/pii-detect-ocr.env}"' in text
    assert "printf 'OCR_RUNTIME paddle=%s mkldnn=%s threads=%s\\n'" in text
    assert '"$(env_value OCR_ENABLE_MKLDNN)" "$(env_value OCR_CPU_THREADS)"' in text


def test_the_deploy_step_writes_4_threads_and_onednn_on(monkeypatch):
    deploy = load_deploy()
    rec = SsmRecorder(deploy, monkeypatch)
    deploy.deploy_ocr_service(FakeSession(), "i-gliner")
    setup = next(r.text for r in rec.runs if "ocr-setup.sh" in r.text
                 and r.instance == "i-gliner")
    assert "export OCR_CPU_THREADS=4" in setup
    assert "export OCR_ENABLE_MKLDNN=1" in setup
    assert setup.index("export OCR_CPU_THREADS=4") < setup.index("bash ")
    assert (deploy.OCR_CPU_THREADS, deploy.OCR_ENABLE_MKLDNN) == (4, 1)


def test_the_ocr_check_prints_the_runtime_and_keeps_the_timings(monkeypatch, capsys):
    deploy = load_deploy()
    SsmRecorder(deploy, monkeypatch)
    monkeypatch.setattr(deploy, "_ship_backend_check", lambda ssm, iid, name: "/x/" + name)
    deploy.verify_backend_ocr(FakeSession(), "i-backend", "i-gliner")
    out = capsys.readouterr().out
    assert "OCR_RUNTIME paddle=3.2.2 mkldnn=1 threads=4" in out
    assert "raw_ms=900 service_ms=800 client_ms=850" in out
