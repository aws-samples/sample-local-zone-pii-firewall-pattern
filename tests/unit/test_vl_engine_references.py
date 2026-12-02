# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""vLLM is the only model server on the VL host, and Gemma 4 E2B its only Gemma model.

The only file that names Ollama, Gemma 3 or the vl-verify span checker server is
scripts/vl-host/vl-setup.sh, which removes them from an existing host. Nothing names a
Hugging Face token or a /verify route: every model is public and the span check uses
the vision server.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SCANNED = ("backend", "scripts", "docs", "infra", "static", "README.md")
_TEXT_SUFFIXES = {".py", ".sh", ".md", ".yaml", ".yml", ".json", ".html", ".txt", ".drawio",
                  ".service", ".example", ".toml", ".cfg", ".ini", ".j2", ".sql", ".js",
                  ".css"}
_CONVERGENCE = ROOT / "scripts" / "vl-host" / "vl-setup.sh"


def _files():
    for name in _SCANNED:
        path = ROOT / name
        candidates = [path] if path.is_file() else path.rglob("*")
        for item in candidates:
            if (item.is_file() and "__pycache__" not in item.parts
                    and item.suffix in _TEXT_SUFFIXES):
                yield item


def test_only_the_convergence_script_names_ollama():
    hits = sorted(str(p.relative_to(ROOT)) for p in _files()
                  if "ollama" in p.read_text(encoding="utf-8", errors="replace").lower())
    assert hits == [str(_CONVERGENCE.relative_to(ROOT))]


def _hits(pattern: re.Pattern) -> list:
    return sorted(str(p.relative_to(ROOT)) for p in _files()
                  if pattern.search(p.read_text(encoding="utf-8", errors="replace")))


def test_only_the_convergence_script_names_gemma_3_or_the_checker_server():
    pattern = re.compile(r"gemma.?3|vl-verify", re.IGNORECASE)
    assert _hits(pattern) == [str(_CONVERGENCE.relative_to(ROOT))]


def test_the_convergence_script_names_them_only_to_remove_them():
    lines = [" ".join(ln.split()) for ln in _CONVERGENCE.read_text(encoding="utf-8").splitlines()
             if re.search(r"gemma.?3|vl-verify", ln, re.IGNORECASE)]
    assert lines == [
        "# a vl-verify span checker server the host may carry,",
        "# The one exception is CHECKER_MODEL_DIR below, the weights of the vl-verify server",
        "# The span checker runs on the vision server (vl-gemma), so a separate vl-verify",
        "CHECKER_UNIT=vl-verify.service",
        "CHECKER_CONTAINER=vl-verify",
        'CHECKER_MODEL_DIR="$HF_DIR/hub/models--google--gemma-3-4b-it"',
    ]


def test_nothing_handles_a_hugging_face_token():
    pattern = re.compile(r"hf_token|HF_TOKEN|hf-token|HUGGING_?FACE_?TOKEN", re.IGNORECASE)
    assert _hits(pattern) == []


def test_no_path_prefix_route_or_verify_route_is_configured():
    assert _hits(re.compile(r"PREFIX_ROUTES|/verify(?![-\w])")) == []
