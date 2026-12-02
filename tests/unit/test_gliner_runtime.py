# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""GLiNER ONNX vs PyTorch, decided on the host at deploy time.

* the comparison rule (scripts/pii-detect/gliner_runtime_check.py): identical entities
  -> ONNX; any type or span difference -> PyTorch plus ONE WARN line with counts and
  types only; an export/load failure -> PyTorch; FP16 only if identical and not slower;
* the decision cache (a second deploy loads no model) and its key;
* the fixed sample set loads and has at least 30 texts with the required kinds;
* the server reports the runtime that serves, and the Backend's detector adopts it;
* the deploy step ships and runs the host script and records the runtime.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from deploy_test_support import FakeSession, SsmRecorder, load_deploy, make_args

_REPO = Path(__file__).resolve().parents[2]
_CHECK = _REPO / "scripts" / "pii-detect" / "gliner_runtime_check.py"
_SAMPLES = _REPO / "scripts" / "pii-detect" / "gliner_samples.json"


@pytest.fixture(scope="module")
def rc():
    spec = importlib.util.spec_from_file_location("pii_fw_gliner_runtime_check", _CHECK)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module by name
    spec.loader.exec_module(module)
    return module


def _run(rc, runtime, keys, latency=10.0, ok=True, error=None):
    return rc.RunResult(runtime, ok, keys, latency, error)


REF = {"a": [("PERSON", 0, 5), ("PHONE_NUMBER", 10, 24)], "b": [("EMAIL", 3, 20)]}


# --------------------------------------------------------------------------- #
# The rule
# --------------------------------------------------------------------------- #
def test_identical_entities_choose_onnx(rc):
    d = rc.decide(_run(rc, "torch", REF), _run(rc, "onnx-fp32", dict(REF)))
    assert d.runtime == "onnx-fp32" and d.warnings == []


def test_score_differences_do_not_matter(rc):
    spans_t = [{"label": "person", "start": 0, "end": 5, "score": 0.91}]
    spans_o = [{"label": "person", "start": 0, "end": 5, "score": 0.89}]
    assert rc.entity_keys(spans_t) == rc.entity_keys(spans_o) == [("PERSON", 0, 5)]


@pytest.mark.parametrize("candidate, only_torch, only_onnx", [
    ({"a": [("NAME", 0, 5), ("PHONE_NUMBER", 10, 24)], "b": REF["b"]},
     "PERSON:1", "NAME:1"),                                       # type differs
    ({"a": [("PERSON", 0, 6), ("PHONE_NUMBER", 10, 24)], "b": REF["b"]},
     "PERSON:1", "PERSON:1"),                                     # span differs
    ({"a": [("PERSON", 0, 5)], "b": REF["b"]}, "PHONE_NUMBER:1", "none"),  # missing
    ({"a": REF["a"], "b": REF["b"] + [("IBAN", 30, 50)]}, "none", "IBAN:1"),  # extra
])
def test_any_type_or_span_difference_keeps_torch_with_one_warn(rc, candidate,
                                                               only_torch, only_onnx):
    d = rc.decide(_run(rc, "torch", REF), _run(rc, "onnx-fp32", candidate))
    assert d.runtime == "torch"
    (line,) = d.warnings
    assert line.startswith("WARN GLINER_ONNX_MISMATCH serving=torch samples_differing=1/2")
    assert f"only_torch={only_torch}" in line and f"only_candidate={only_onnx}" in line


def test_the_warn_line_holds_counts_and_types_only(rc):
    cand = {"a": [("PERSON", 0, 4)], "b": []}
    (line,) = rc.decide(_run(rc, "torch", REF), _run(rc, "onnx-fp32", cand)).warnings
    assert re.fullmatch(r"WARN GLINER_ONNX_MISMATCH serving=torch samples_differing=\d+/\d+ "
                        r"only_torch=[A-Z_:,0-9]+ only_candidate=[A-Z_:,0-9]+", line)


@pytest.mark.parametrize("fp32", [None, "export:RuntimeError", "load:Fail"])
def test_a_load_or_export_failure_keeps_torch(rc, fp32):
    cand = None if fp32 is None else _run(rc, "onnx-fp32", {}, ok=False, error=fp32)
    d = rc.decide(_run(rc, "torch", REF), cand)
    assert d.runtime == "torch"
    assert d.warnings[0].startswith("WARN GLINER_ONNX_UNAVAILABLE serving=torch")


def test_a_failed_torch_reference_is_not_a_decision(rc):
    with pytest.raises(ValueError):
        rc.decide(_run(rc, "torch", {}, ok=False, error="X"), None)


@pytest.mark.parametrize("fp16, expected", [
    (dict(keys=REF, latency=9.0), "onnx-fp16"),                     # identical, faster
    (dict(keys=REF, latency=10.0), "onnx-fp16"),                    # identical, equal
    (dict(keys=REF, latency=12.0), "onnx-fp32"),                    # slower
    (dict(keys={"a": [], "b": REF["b"]}, latency=5.0), "onnx-fp32"),  # differs
    (dict(keys={}, ok=False, error="Fail"), "onnx-fp32"),           # did not load
])
def test_fp16_only_if_identical_and_not_slower(rc, fp16, expected):
    d = rc.decide(_run(rc, "torch", REF), _run(rc, "onnx-fp32", REF, latency=10.0),
                  _run(rc, "onnx-fp16", **fp16))
    assert d.runtime == expected and d.warnings == []


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
def _key(rc, **over):
    base = dict(model_id="urchade/gliner_multi_pii-v1", labels=["person"], threshold=0.5,
                samples_sha="abc", versions={"gliner": "0.2.30"}, try_fp16=True)
    base.update(over)
    return rc.cache_key(**base)


@pytest.mark.parametrize("over", [{"model_id": "x/y"}, {"labels": ["person", "email"]},
                                  {"threshold": 0.4}, {"samples_sha": "def"},
                                  {"versions": {"gliner": "0.2.31"}}, {"try_fp16": False}])
def test_every_input_is_in_the_cache_key(rc, over):
    assert _key(rc) != _key(rc, **over)


def test_a_cached_decision_needs_its_key_and_its_artifact(rc, tmp_path):
    key = _key(rc)
    (tmp_path / "decision.json").write_text(json.dumps(
        {"cache_key": key, "runtime": "onnx-fp32", "model_id": "m", "label_count": 37,
         "sample_count": 36}))
    assert rc.cached_decision(tmp_path, key) is None          # model.onnx missing
    (tmp_path / "onnx").mkdir()
    (tmp_path / "onnx" / "model.onnx").write_bytes(b"x")
    assert rc.cached_decision(tmp_path, key)["runtime"] == "onnx-fp32"
    assert rc.cached_decision(tmp_path, _key(rc, threshold=0.3)) is None


def test_a_cached_run_loads_no_model(rc, tmp_path, monkeypatch, capsys):
    """Convergence: the second deploy prints the stored decision and stops."""
    env = tmp_path / "model.env"
    env.write_text("MODEL_ID=urchade/gliner_multi_pii-v1\nGLINER_LABELS=person,email\n")
    samples = rc.load_samples(_SAMPLES)
    monkeypatch.setattr(rc, "_versions", lambda: {"gliner": "test"})
    key = rc.cache_key(model_id="urchade/gliner_multi_pii-v1", labels=["person", "email"],
                       threshold=0.5, samples_sha=rc.samples_digest(samples),
                       versions={"gliner": "test"}, try_fp16=True)
    (tmp_path / "decision.json").write_text(json.dumps(
        {"cache_key": key, "runtime": "torch", "model_id": "urchade/gliner_multi_pii-v1",
         "label_count": 2, "sample_count": len(samples), "params": 1, "weights_bytes": 4,
         "latency_ms": {"torch": 50.0}}))
    import builtins

    real_import = builtins.__import__

    def no_gliner(name, *a, **k):
        if name == "gliner":
            raise AssertionError("a cached run must not import gliner")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_gliner)
    assert rc.main(["--env-file", str(env), "--runtime-dir", str(tmp_path),
                    "--samples", str(_SAMPLES)]) == 0
    out = capsys.readouterr().out
    assert "GLINER_RUNTIME_DECISION=torch" in out and "cached=1" in out
    assert "GLINER_LATENCY_MS torch=50.0 onnx-fp32=skipped" in out


# --------------------------------------------------------------------------- #
# Sample set
# --------------------------------------------------------------------------- #
def test_the_sample_set_loads_and_has_the_minimum(rc):
    samples = rc.load_samples(_SAMPLES)
    assert len(samples) >= rc.MIN_SAMPLES == 30
    langs = {s["lang"] for s in samples}
    assert langs == {"tr", "en"}
    text = " ".join(s["text"] for s in samples)
    assert re.search(r"\b\d{11}\b", text)                          # TC Kimlik
    assert re.search(r"TR\d{2}( \d{4}){5} \d{2}", text)              # IBAN
    assert re.search(r"[\w.]+@example\.(com|org|net)", text)         # email
    assert re.search(r"\b0\d{3} \d{3} \d{2} \d{2}\b", text)          # phone
    assert re.search(r"\b\d{2}[./]\d{2}[./]\d{4}\b", text)           # date
    assert re.search(r"Mah(\.|allesi)", text)                        # address


def test_a_short_or_broken_sample_set_is_refused(rc, tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"samples": [{"id": "a", "text": "x"}]}))
    with pytest.raises(ValueError, match="at least"):
        rc.load_samples(path)
    path.write_text(json.dumps({"samples": [{"id": "a", "text": "x"}] * 40}))
    with pytest.raises(ValueError, match="unique"):
        rc.load_samples(path)


def test_the_samples_hold_no_secret_shaped_values():
    text = _SAMPLES.read_text()
    assert "@example." in text and "password" not in text.lower()


# --------------------------------------------------------------------------- #
# Server + Backend detector
# --------------------------------------------------------------------------- #
def test_the_server_reports_the_serving_runtime():
    deploy = load_deploy()
    src = deploy._GLINER_SERVER_PY
    assert "GLINER_SERVING_RUNTIME" in src and "GLINER_ONNX_DIR" in src
    assert '"runtime": _serving_runtime' in src
    # An ONNX load failure serves PyTorch and says so (the cache key follows it).
    assert 'log.error("ONNX model failed to load; serving PyTorch instead (%s).",' in src
    compile(src, "server.py", "exec")


def test_the_backend_detector_adopts_the_runtime_the_host_reports(monkeypatch):
    from orchestrator.gliner_detector import GlinerDetector

    monkeypatch.setenv("PII_DETECT_MODEL_ID", "urchade/gliner_multi_pii-v1")
    monkeypatch.setenv("PII_DETECT_RUNTIME", "onnx-fp32")

    def post(url, json, headers, timeout, allow_redirects):
        return SimpleNamespace(status_code=200, json=lambda: {
            "entities": [], "model": "urchade/gliner_multi_pii-v1", "runtime": "torch"})

    det = GlinerDetector("http://10.0.2.17:8000", token_provider=lambda: "t", post_fn=post)
    assert det.runtime == "onnx-fp32"
    det.detect("Ahmet Yılmaz")
    assert det.runtime == "torch"


def test_a_junk_runtime_from_the_host_is_ignored(monkeypatch):
    from orchestrator.gliner_detector import GlinerDetector

    monkeypatch.setenv("PII_DETECT_RUNTIME", "onnx-fp32")

    def post(url, json, headers, timeout, allow_redirects):
        return SimpleNamespace(status_code=200, json=lambda: {
            "entities": [], "runtime": "x y\nz"})

    det = GlinerDetector("http://10.0.2.17:8000", token_provider=lambda: "t", post_fn=post)
    det.detect("hello there")
    assert det.runtime == "onnx-fp32"


# --------------------------------------------------------------------------- #
# Deploy wiring
# --------------------------------------------------------------------------- #
@pytest.fixture
def deployed(monkeypatch):
    deploy = load_deploy()
    rec = SsmRecorder(deploy, monkeypatch)
    runtime = deploy.deploy_gliner_model(FakeSession(), make_args(deploy), "i-gliner",
                                         "i-backend")
    return deploy, rec, runtime


def test_step_11_ships_and_runs_the_runtime_check_then_the_ocr_setup(deployed):
    deploy, rec, runtime = deployed
    assert runtime == "onnx-fp32"
    paths = {p.path for p in rec.puts if p.instance == "i-gliner"}
    stage = deploy.PII_DETECT_STAGE
    for rel in ("gliner-runtime.sh", "gliner_runtime_check.py", "gliner_samples.json",
                "ocr-setup.sh", "ocr/ocr_service.py", "ocr/ocr-requirements.txt",
                "ocr/redactor/redact.py", "ocr/redactor/ocr_wire.py",
                "ocr/redactor/__init__.py", "model.env.base"):
        assert f"{stage}/{rel}" in paths, rel
    texts = [r.text for r in rec.runs if r.instance == "i-gliner"]
    runtime_run = next(t for t in texts if "gliner-runtime.sh" in t)
    ocr_run = next(t for t in texts if "ocr-setup.sh" in t)
    assert "RUNTIME_MODE='auto'" in runtime_run
    assert texts.index(runtime_run) < texts.index(ocr_run)
    install = next(t for t in texts if "pip install" in t and "gliner" in t)
    for spec in (deploy.GLINER_SPEC, deploy.ONNXRUNTIME_SPEC, deploy.ONNX_SPEC):
        assert spec in install
    # The env the server reads is composed on the host, not written from here.
    assert deploy.GLINER_MODEL_ENV_FILE not in paths
    base = next(p for p in rec.puts if p.path.endswith("model.env.base")).data.decode()
    assert "GLINER_ONNX" not in base and "GLINER_SERVING_RUNTIME" not in base


def test_runtime_torch_skips_the_comparison(monkeypatch):
    deploy = load_deploy()
    rec = SsmRecorder(deploy, monkeypatch)
    deploy.deploy_gliner_model(FakeSession(), make_args(deploy, gliner_runtime="torch"),
                               "i-gliner", "i-backend")
    assert any("RUNTIME_MODE='torch'" in r.text for r in rec.runs)


def test_a_failed_decision_fails_the_step(monkeypatch):
    deploy = load_deploy()
    rec = SsmRecorder(deploy, monkeypatch)
    rec.responses["gliner-runtime.sh"] = ("Failed", "GLINER_SERVING_RUNTIME=FAIL reason=x",
                                          "")
    with pytest.raises(deploy.StepError, match="GLiNER runtime"):
        deploy.deploy_gliner_model(FakeSession(), make_args(deploy), "i-gliner", "i-backend")


def test_the_middleware_on_the_pii_detect_host_routes_ocr(monkeypatch):
    deploy = load_deploy()
    assert deploy.PII_DETECT_UPSTREAM_ROUTES == "/ocr=http://127.0.0.1:8002"
    assert deploy.PII_DETECT_M2M_ONLY_PATHS == "/ocr"
    source = (_REPO / "scripts" / "deploy.py").read_text()
    main = source.split("def main(", 1)[1]
    gliner_call = main.split('label="GLiNER"', 1)[1][:400]
    assert "routes=PII_DETECT_UPSTREAM_ROUTES" in gliner_call
    assert "m2m_only_paths=PII_DETECT_M2M_ONLY_PATHS" in gliner_call


def test_the_backend_gets_the_runtime_and_model_for_its_cache_key(monkeypatch):
    deploy = load_deploy()
    rec = SsmRecorder(deploy, monkeypatch)
    identity = deploy.read_pii_detect_identity(FakeSession(), "i-gliner",
                                               deploy.DEFAULT_GLINER_MODEL_ID)
    assert identity == {"model_id": "urchade/gliner_multi_pii-v1", "runtime": "onnx-fp32"}
    deploy.set_backend_detect_endpoint(FakeSession(), "i-backend", "i-gliner", identity)
    text = rec.runs[-1].text
    assert "PDR='onnx-fp32'" in text and "PII_DETECT_RUNTIME=%s" in text
    assert "PII_DETECT_MODEL_ID=%s" in text


def test_main_runs_the_ocr_check_after_the_detect_wiring():
    import ast

    tree = ast.parse((_REPO / "scripts" / "deploy.py").read_text())
    # main() runs the steps through _run_steps().
    main = next(n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == "_run_steps")
    lines = {}
    for node in ast.walk(main):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            lines.setdefault(node.func.id, node.lineno)
    assert lines["deploy_gliner_model"] < lines["set_backend_detect_endpoint"] \
        < lines["verify_backend_ocr"] < lines["deploy_gemma_model"]
