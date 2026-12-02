#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Decide, on the PII-Detection host, which runtime serves GLiNER: ONNX or PyTorch.

Run by ``scripts/pii-detect/gliner-runtime.sh`` (step 11 of scripts/deploy.py) in the
GLiNER venv. It loads the model with PyTorch, exports it to ONNX, runs BOTH on the fixed
sample set in ``gliner_samples.json`` with the labels and threshold the server uses, and
writes the decision to ``<runtime dir>/decision.json``.

The rule
--------
* ONNX FP32 serves only if it returns the SAME entities as PyTorch on EVERY sample: the
  same type and the same character span. Score differences are allowed.
* Otherwise PyTorch serves, and one ``WARN`` line names the differences as counts and
  entity types only (never sample text).
* An export or load failure also means PyTorch, with the exception TYPE in the WARN line.
* FP16 (the FP32 graph converted by ONNX Runtime's own float16 tool, inputs and
  outputs kept FP32) serves only if it also gives identical entities AND its median
  per-text latency is not higher than FP32's. Otherwise FP32.

Convergence
-----------
The decision is cached under a key built from the model id, the labels, the threshold,
the sample set and the library versions. When the key matches and the chosen artifact is
on disk, the script prints the stored decision and exits without loading any model, so a
second deploy changes nothing. Any change to one of those inputs re-runs the comparison.

Output (stdout), always these lines, then optionally one WARN line:

    GLINER_RUNTIME_DECISION=onnx-fp32 model=<id> labels=<n> samples=<n> cached=0|1
    GLINER_LATENCY_MS torch=<ms> onnx-fp32=<ms> onnx-fp16=<ms|skipped>
    GLINER_MODEL_SIZE params=<n> weights_bytes=<n>

Exit status: 0 when a decision was written (PyTorch is a valid decision), 2 when the
PyTorch reference run itself failed, so there is nothing safe to serve, and 2 with a
``GLINER_RUNTIME_DECISION=FAIL`` line for an error of a type the run does not expect
(gliner-runtime.sh then fails the step).

This file has no process creation and writes only under the runtime directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Type

LOG = logging.getLogger("pii_firewall.gliner_runtime_check")

RUNTIME_TORCH = "torch"
RUNTIME_ONNX_FP32 = "onnx-fp32"
RUNTIME_ONNX_FP16 = "onnx-fp16"
RUNTIMES = (RUNTIME_TORCH, RUNTIME_ONNX_FP32, RUNTIME_ONNX_FP16)

ONNX_FP32_FILE = "model.onnx"
ONNX_FP16_FILE = "model_fp16.onnx"
DECISION_FILE = "decision.json"

# The brief's floor: at least 30 short texts.
MIN_SAMPLES = 30
DEFAULT_THRESHOLD = 0.5
DEFAULT_SAMPLES = Path(__file__).resolve().parent / "gliner_samples.json"

# One entity, as compared: (TYPE, start, end). The score is deliberately absent.
EntityKey = Tuple[str, int, int]

# What importing, loading, exporting or running a GLiNER model can raise: torch and
# its ONNX exporter (RuntimeError, which includes NotImplementedError), Hugging Face
# Hub downloads and file access (OSError, which includes requests' errors), a missing
# optional package (ImportError), and bad shapes, values or settings (ValueError,
# TypeError, KeyError, IndexError). model_errors() adds ONNX Runtime's and protobuf's
# own classes, which derive from Exception directly. Any other type stops the run
# with a FAIL line and exit status 2 (run()).
BASE_MODEL_ERRORS: Tuple[Type[BaseException], ...] = (
    RuntimeError, OSError, ImportError, ValueError, TypeError, KeyError, IndexError,
)


# ---------------------------------------------------------------------------
# Sample set
# ---------------------------------------------------------------------------
def load_samples(path: Path, minimum: int = MIN_SAMPLES) -> List[Dict[str, str]]:
    """Load and validate the sample set. Raises ValueError on any problem."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    samples = data.get("samples") if isinstance(data, dict) else None
    if not isinstance(samples, list):
        raise ValueError("sample file has no 'samples' list")
    seen = set()
    out: List[Dict[str, str]] = []
    for item in samples:
        if not isinstance(item, dict):
            raise ValueError("a sample is not an object")
        sid, text = item.get("id"), item.get("text")
        if not isinstance(sid, str) or not sid or sid in seen:
            raise ValueError("sample ids must be unique non-empty strings")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"sample {sid} has no text")
        seen.add(sid)
        out.append({"id": sid, "lang": str(item.get("lang", "")), "text": text})
    if len(out) < minimum:
        raise ValueError(f"the sample set has {len(out)} texts; at least {minimum} are required")
    return out


def samples_digest(samples: Sequence[Dict[str, str]]) -> str:
    blob = json.dumps([[s["id"], s["text"]] for s in samples], ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Comparison (pure; unit-tested)
# ---------------------------------------------------------------------------
def entity_type(label: Any) -> str:
    """The server's own label -> type mapping ("phone number" -> PHONE_NUMBER)."""
    return str(label or "OTHER").upper().replace(" ", "_")


def entity_keys(spans: Iterable[Dict[str, Any]]) -> List[EntityKey]:
    """Sorted (TYPE, start, end) keys of one sample's predictions."""
    keys = []
    for span in spans or []:
        keys.append((entity_type(span.get("label", span.get("type"))),
                     int(span.get("start")), int(span.get("end"))))
    return sorted(keys)


@dataclass
class Comparison:
    """How a candidate runtime differs from the PyTorch reference."""

    samples: int = 0
    samples_differing: int = 0
    only_reference: Counter = field(default_factory=Counter)
    only_candidate: Counter = field(default_factory=Counter)

    @property
    def identical(self) -> bool:
        return self.samples > 0 and self.samples_differing == 0

    def summary(self) -> str:
        """Counts and types only; never a sample's text or an entity's value."""
        def fmt(counter: Counter) -> str:
            return ",".join(f"{t}:{n}" for t, n in sorted(counter.items())) or "none"
        return (f"samples_differing={self.samples_differing}/{self.samples} "
                f"only_torch={fmt(self.only_reference)} "
                f"only_candidate={fmt(self.only_candidate)}")


def compare(reference: Dict[str, List[EntityKey]],
            candidate: Dict[str, List[EntityKey]]) -> Comparison:
    """Compare per-sample entity keys. A sample missing from ``candidate`` differs."""
    result = Comparison(samples=len(reference))
    for sid, ref_keys in reference.items():
        cand_keys = candidate.get(sid)
        if cand_keys is None:
            result.samples_differing += 1
            result.only_reference.update(k[0] for k in ref_keys)
            continue
        ref_counter, cand_counter = Counter(ref_keys), Counter(cand_keys)
        if ref_counter == cand_counter:
            continue
        result.samples_differing += 1
        result.only_reference.update(k[0] for k in (ref_counter - cand_counter).elements())
        result.only_candidate.update(k[0] for k in (cand_counter - ref_counter).elements())
    return result


@dataclass
class RunResult:
    """One runtime's pass over the sample set."""

    runtime: str
    ok: bool
    keys: Dict[str, List[EntityKey]] = field(default_factory=dict)
    latency_ms: Optional[float] = None
    error: Optional[str] = None  # exception TYPE name only


@dataclass
class Decision:
    runtime: str
    reason: str
    warnings: List[str] = field(default_factory=list)
    comparisons: Dict[str, str] = field(default_factory=dict)


def decide(reference: RunResult, fp32: Optional[RunResult],
           fp16: Optional[RunResult] = None) -> Decision:
    """Apply the rule in the module docstring."""
    if not reference.ok:
        raise ValueError("the PyTorch reference run failed; there is nothing to compare")
    if fp32 is None or not fp32.ok:
        why = (fp32.error if fp32 is not None else None) or "not attempted"
        return Decision(RUNTIME_TORCH, f"onnx unavailable ({why})",
                        [f"WARN GLINER_ONNX_UNAVAILABLE serving=torch error={why}"])
    cmp32 = compare(reference.keys, fp32.keys)
    decision = Decision(RUNTIME_TORCH, "", comparisons={RUNTIME_ONNX_FP32: cmp32.summary()})
    if not cmp32.identical:
        decision.reason = "onnx-fp32 entities differ from torch"
        decision.warnings.append(f"WARN GLINER_ONNX_MISMATCH serving=torch {cmp32.summary()}")
        return decision
    decision.runtime = RUNTIME_ONNX_FP32
    decision.reason = "onnx-fp32 entities identical to torch on every sample"
    if fp16 is None or not fp16.ok:
        if fp16 is not None:
            decision.comparisons[RUNTIME_ONNX_FP16] = f"unavailable ({fp16.error})"
        return decision
    cmp16 = compare(reference.keys, fp16.keys)
    decision.comparisons[RUNTIME_ONNX_FP16] = cmp16.summary()
    if not cmp16.identical:
        decision.reason += "; fp16 entities differ, kept fp32"
        return decision
    if (fp16.latency_ms is None or fp32.latency_ms is None
            or fp16.latency_ms > fp32.latency_ms):
        decision.reason += "; fp16 identical but not faster, kept fp32"
        return decision
    decision.runtime = RUNTIME_ONNX_FP16
    decision.reason = ("onnx-fp16 entities identical to torch on every sample and not "
                       "slower than fp32")
    return decision


def cache_key(*, model_id: str, labels: Sequence[str], threshold: float,
              samples_sha: str, versions: Dict[str, str], try_fp16: bool) -> str:
    blob = json.dumps({
        "model_id": model_id, "labels": list(labels), "threshold": threshold,
        "samples": samples_sha, "versions": versions, "fp16": bool(try_fp16),
        "rule": 1,
    }, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def artifact_for(runtime: str) -> Optional[str]:
    return {RUNTIME_ONNX_FP32: ONNX_FP32_FILE, RUNTIME_ONNX_FP16: ONNX_FP16_FILE}.get(runtime)


def cached_decision(runtime_dir: Path, key: str) -> Optional[Dict[str, Any]]:
    """The stored decision when it matches ``key`` and its artifact is present."""
    path = runtime_dir / DECISION_FILE
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(stored, dict) or stored.get("cache_key") != key:
        return None
    if stored.get("runtime") not in RUNTIMES:
        return None
    artifact = artifact_for(stored["runtime"])
    if artifact and not (runtime_dir / "onnx" / artifact).is_file():
        return None
    return stored


def decision_lines(record: Dict[str, Any], cached: bool) -> List[str]:
    lat = record.get("latency_ms") or {}

    def ms(name: str) -> str:
        value = lat.get(name)
        return f"{value:.1f}" if isinstance(value, (int, float)) else "skipped"

    lines = [
        f"GLINER_RUNTIME_DECISION={record['runtime']} model={record.get('model_id')} "
        f"labels={record.get('label_count')} samples={record.get('sample_count')} "
        f"cached={1 if cached else 0}",
        f"GLINER_LATENCY_MS torch={ms(RUNTIME_TORCH)} onnx-fp32={ms(RUNTIME_ONNX_FP32)} "
        f"onnx-fp16={ms(RUNTIME_ONNX_FP16)}",
        f"GLINER_MODEL_SIZE params={record.get('params')} "
        f"weights_bytes={record.get('weights_bytes')}",
    ]
    lines.extend(record.get("warnings") or [])
    return lines


# ---------------------------------------------------------------------------
# Host run (heavy imports are local to these functions)
# ---------------------------------------------------------------------------
def read_env_file(path: Optional[str]) -> Dict[str, str]:
    """KEY=VALUE lines (systemd EnvironmentFile rules for the simple case)."""
    values: Dict[str, str] = {}
    if not path:
        return values
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return values
    for line in lines:
        line = line.strip()
        if not line or line.startswith(("#", ";")) or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def _versions() -> Dict[str, str]:
    """Installed distribution versions, read from metadata (nothing is imported)."""
    from importlib import metadata

    out = {}
    for name in ("gliner", "torch", "transformers", "onnxruntime", "onnx"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "absent"
    return out


def model_errors() -> Tuple[Type[BaseException], ...]:
    """BASE_MODEL_ERRORS plus the ONNX Runtime and protobuf error classes that are
    installed. Called after the GLiNER import, so the cached path imports neither."""
    found: List[Type[BaseException]] = list(BASE_MODEL_ERRORS)
    try:
        from onnxruntime.capi.onnxruntime_pybind11_state import (
            EngineError, EPFail, Fail, InvalidArgument, InvalidGraph, InvalidProtobuf,
            ModelLoaded, NoModel, NoSuchFile, RuntimeException,
        )
    except ImportError:
        LOG.debug("ONNX Runtime error classes are not available.")
    else:
        found.extend((EngineError, EPFail, Fail, InvalidArgument, InvalidGraph,
                      InvalidProtobuf, ModelLoaded, NoModel, NoSuchFile, RuntimeException))
    try:
        from google.protobuf.message import Error as ProtobufError
    except ImportError:
        LOG.debug("protobuf error classes are not available.")
    else:
        found.append(ProtobufError)
    return tuple(found)


def run_samples(model, samples: Sequence[Dict[str, str]], labels: Sequence[str],
                threshold: float, runtime: str,
                errors: Tuple[Type[BaseException], ...] = BASE_MODEL_ERRORS) -> RunResult:
    """Predict every sample twice (the first pass warms up); keep the faster time.

    An error of a type in ``errors`` means this runtime is out; any other type
    propagates (run() reports it as a FAIL).
    """
    keys: Dict[str, List[EntityKey]] = {}
    best: Dict[str, float] = {}
    try:
        model.predict_entities("Warm-up text, Ahmet Yılmaz.", list(labels), threshold=threshold)
        for _ in range(2):
            for sample in samples:
                started = time.perf_counter()
                spans = model.predict_entities(sample["text"], list(labels), threshold=threshold)
                elapsed = (time.perf_counter() - started) * 1000.0
                keys[sample["id"]] = entity_keys(spans)
                best[sample["id"]] = min(elapsed, best.get(sample["id"], elapsed))
    except errors as exc:  # this runtime is out
        return RunResult(runtime, False, error=type(exc).__name__)
    return RunResult(runtime, True, keys, statistics.median(best.values()))


def _load_onnx(gliner_cls, onnx_dir: Path, filename: str):
    return gliner_cls.from_pretrained(str(onnx_dir), load_onnx_model=True,
                                      onnx_model_file=filename, load_tokenizer=True)


def _export_onnx(model, onnx_dir: Path) -> None:
    onnx_dir.mkdir(parents=True, exist_ok=True)
    model.export_to_onnx(str(onnx_dir), onnx_filename=ONNX_FP32_FILE)


def _convert_fp16(onnx_dir: Path) -> None:
    """FP16 copy of the FP32 graph with ONNX Runtime's own converter.

    onnxconverter-common's converter was tried first and produces a graph ONNX Runtime
    refuses to load (a Cast in the embeddings keeps a float32 output type).
    """
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    source = onnx.load(str(onnx_dir / ONNX_FP32_FILE))
    converted = convert_float_to_float16(source, keep_io_types=True)
    onnx.save(converted, str(onnx_dir / ONNX_FP16_FILE))


def _atomic_write(path: Path, text: str) -> None:
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(text, encoding="utf-8")
    os.chmod(partial, 0o644)
    os.replace(partial, path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--env-file", default="/etc/pii-detect-model.env")
    parser.add_argument("--runtime-dir", default="/opt/pii-detect/runtime")
    parser.add_argument("--samples", default=str(DEFAULT_SAMPLES))
    parser.add_argument("--force", action="store_true",
                        help="Ignore a cached decision and compare again.")
    parser.add_argument("--no-fp16", action="store_true", help="Do not try FP16.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    env = read_env_file(args.env_file)
    model_id = env.get("MODEL_ID") or os.environ.get("MODEL_ID") or "urchade/gliner_multi_pii-v1"
    labels = [x.strip() for x in (env.get("GLINER_LABELS") or os.environ.get("GLINER_LABELS", "")).split(",") if x.strip()]
    if not labels:
        print("GLINER_RUNTIME_DECISION=FAIL reason=no GLINER_LABELS in the env file")
        return 2
    try:
        threshold = float(env.get("GLINER_THRESHOLD") or DEFAULT_THRESHOLD)
    except ValueError:
        threshold = DEFAULT_THRESHOLD
    if env.get("HF_HOME"):
        os.environ["HF_HOME"] = env["HF_HOME"]
    try:
        samples = load_samples(Path(args.samples))
    except (OSError, ValueError) as exc:
        print(f"GLINER_RUNTIME_DECISION=FAIL reason=sample set invalid ({type(exc).__name__})")
        return 2

    runtime_dir = Path(args.runtime_dir)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    try_fp16 = not args.no_fp16
    versions = _versions()
    key = cache_key(model_id=model_id, labels=labels, threshold=threshold,
                    samples_sha=samples_digest(samples), versions=versions,
                    try_fp16=try_fp16)
    if not args.force:
        stored = cached_decision(runtime_dir, key)
        if stored is not None:
            for line in decision_lines(stored, cached=True):
                print(line)
            return 0

    try:
        from gliner import GLiNER
    except BASE_MODEL_ERRORS as exc:
        print(f"GLINER_RUNTIME_DECISION=FAIL reason=cannot import gliner ({type(exc).__name__})")
        return 2
    try:
        import onnxruntime

        # Errors only: the FP16 graph logs one line per Gemm it cannot constant-fold.
        onnxruntime.set_default_logger_severity(3)
    except ImportError:
        LOG.warning("onnxruntime is not installed; the ONNX run will fail and "
                    "PyTorch will serve.")
    errors = model_errors()

    try:
        torch_model = GLiNER.from_pretrained(model_id)
    except errors as exc:
        print(f"GLINER_RUNTIME_DECISION=FAIL reason=PyTorch load failed ({type(exc).__name__})")
        return 2
    tensors = list(torch_model.model.parameters())
    params = sum(p.numel() for p in tensors)
    torch_bytes = sum(p.numel() * p.element_size() for p in tensors)
    del tensors
    reference = run_samples(torch_model, samples, labels, threshold, RUNTIME_TORCH, errors)
    if not reference.ok:
        print(f"GLINER_RUNTIME_DECISION=FAIL reason=PyTorch run failed ({reference.error})")
        return 2

    onnx_dir = runtime_dir / "onnx"
    exported = False
    try:
        # Re-export on every comparison run: the cache key changed, so an old graph
        # may come from another model or library version.
        _export_onnx(torch_model, onnx_dir)
        exported = True
    except errors as exc:
        fp32 = RunResult(RUNTIME_ONNX_FP32, False, error=f"export:{type(exc).__name__}")
    del torch_model

    if exported:
        try:
            fp32 = run_samples(_load_onnx(GLiNER, onnx_dir, ONNX_FP32_FILE),
                               samples, labels, threshold, RUNTIME_ONNX_FP32, errors)
        except errors as exc:
            fp32 = RunResult(RUNTIME_ONNX_FP32, False, error=f"load:{type(exc).__name__}")

    fp16: Optional[RunResult] = None
    if try_fp16 and fp32.ok:
        try:
            _convert_fp16(onnx_dir)
            fp16 = run_samples(_load_onnx(GLiNER, onnx_dir, ONNX_FP16_FILE),
                               samples, labels, threshold, RUNTIME_ONNX_FP16, errors)
        except errors as exc:
            fp16 = RunResult(RUNTIME_ONNX_FP16, False, error=type(exc).__name__)

    decision = decide(reference, fp32, fp16)
    # Size of what serves: the ONNX file on disk, or the PyTorch tensors in memory.
    weights = torch_bytes
    if decision.runtime != RUNTIME_TORCH:
        weights = (onnx_dir / artifact_for(decision.runtime)).stat().st_size
    record = {
        "cache_key": key,
        "runtime": decision.runtime,
        "reason": decision.reason,
        "model_id": model_id,
        "label_count": len(labels),
        "sample_count": len(samples),
        "threshold": threshold,
        "params": params,
        "weights_bytes": weights,
        "onnx_file": artifact_for(decision.runtime),
        "latency_ms": {r.runtime: r.latency_ms for r in (reference, fp32, fp16) if r and r.ok},
        "errors": {r.runtime: r.error for r in (fp32, fp16) if r and not r.ok},
        "comparisons": decision.comparisons,
        "warnings": decision.warnings,
        "versions": versions,
        "decided_at": int(time.time()),
    }
    _atomic_write(runtime_dir / DECISION_FILE, json.dumps(record, indent=2, sort_keys=True))
    # An unused FP16 graph is only dead weight on disk.
    if decision.runtime != RUNTIME_ONNX_FP16 and (onnx_dir / ONNX_FP16_FILE).exists():
        (onnx_dir / ONNX_FP16_FILE).unlink()
    for line in decision_lines(record, cached=False):
        print(line)
    return 0


def run(argv: Optional[Sequence[str]] = None) -> int:
    """main() with an error of a type it does not handle reported as a FAIL.

    The FAIL line names the exception TYPE only, and the process exits with status 2
    (nothing safe to serve) without a traceback; gliner-runtime.sh then fails the
    step and keeps the service as it is.
    """
    finished = False
    try:
        status = main(argv)
        finished = True
    finally:
        if not finished:
            error = sys.exc_info()[1]
            if not isinstance(error, SystemExit):
                print(f"GLINER_RUNTIME_DECISION=FAIL reason=unexpected error "
                      f"({type(error).__name__})", flush=True)
                raise SystemExit(2)
    return status


if __name__ == "__main__":
    sys.exit(run())
