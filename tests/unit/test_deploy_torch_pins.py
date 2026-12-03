# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Keeps ``scripts/deploy.py``'s dependency pins in sync with the files they mirror.

WHY THIS FILE EXISTS
--------------------
deploy.py installs torch/torchvision into the Backend venv from the PyTorch CPU index
BEFORE it installs ``backend/requirements.txt``. That ordering is what stops pip from
resolving them off PyPI, whose linux wheels bundle a CUDA runtime this CPU-only tier
will never load. The trick only works while the two pins are byte-identical: bump the
version in requirements.txt alone and pip silently re-resolves from PyPI, quietly
adding gigabytes to every deploy.

The Gemma tag is checked for the same class of reason -- deploy.py pulls it onto the VL
host, and ``litellm_client.py`` names it as its default model, so a mismatch means the
Backend asks for a model nobody pulled.

Three other installers name a version of a Backend dependency directly instead of
reading requirements.txt: deploy.py's psycopg specs (installed into the Backend venv
after requirements.txt, so they decide which psycopg the Backend ends up with),
deploy-test.sh's optional bootstrap, and the inference-auth middleware's token
libraries. Each is checked against the pin in requirements.txt here.
"""
from __future__ import annotations

import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEPLOY = _REPO_ROOT / "scripts" / "deploy.py"
_REQUIREMENTS = _REPO_ROOT / "backend" / "requirements.txt"
_LITELLM_CLIENT = _REPO_ROOT / "backend" / "orchestrator" / "litellm_client.py"
_LITELLM_CONFIG = _REPO_ROOT / "backend" / "litellm_config.yaml"


def _assign(source: Path, name: str) -> str:
    """Return the string literal assigned to a module-level ``name``."""
    match = re.search(rf'^{name}\s*=\s*"([^"]+)"', source.read_text(), re.MULTILINE)
    assert match, f"{name} not found in {source.name}"
    return match.group(1)


def _pin(requirement: str) -> str:
    """Return the pinned line for ``requirement`` from requirements.txt."""
    for line in _REQUIREMENTS.read_text().splitlines():
        stripped = line.split("#")[0].strip()
        if stripped.split("==")[0] == requirement:
            return stripped
    raise AssertionError(f"{requirement} is not pinned in backend/requirements.txt")


_OCR_LOCAL = _REPO_ROOT / "backend" / "requirements-ocr-local.txt"
_OCR_HOST = _REPO_ROOT / "scripts" / "pii-detect" / "ocr-requirements.txt"
_DEPLOY_TEST = _REPO_ROOT / "scripts" / "deploy-test.sh"
_MIDDLEWARE_INSTALL = _REPO_ROOT / "scripts" / "inference-auth" / "install.sh"
_OCR_AND_TORCH = ("torch", "torchvision", "easyocr", "paddleocr", "paddlepaddle",
                  "paddlex")


def _pins(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        stripped = line.split("#")[0].strip()
        if "==" in stripped:
            name, version = stripped.split("==", 1)
            out[name.strip().lower()] = version.strip()
    return out


def test_the_backend_requirements_carry_no_ocr_engine_and_no_torch():
    """OCR runs on the PII-Detection host; the Backend installs none of it."""
    pins = _pins(_REQUIREMENTS)
    for name in _OCR_AND_TORCH:
        assert name not in pins, f"{name} is still installed on the Backend"
    # Picture finding (redactor/picture_candidates.py) needs only the headless OpenCV
    # wheel and NumPy; no GUI build of OpenCV.
    assert "opencv-python-headless" in pins and "numpy" in pins
    assert "opencv-python" not in pins and "opencv-contrib-python" not in pins


def test_the_backend_deploy_step_installs_no_ocr_engine():
    """Static: step 7 neither installs an OCR engine nor warms an OCR weight cache."""
    import ast

    tree = ast.parse(_DEPLOY.read_text())
    # deploy_app ships the archive; _app_install_cmds holds the host-side install.
    body = "\n".join(ast.unparse(n) for n in ast.walk(tree)
                     if isinstance(n, ast.FunctionDef)
                     and n.name in ("deploy_app", "_app_install_cmds"))
    for marker in ("easyocr.Reader", "from paddleocr", "mesa-libGL", "TORCH_SPEC",
                   "--index-url", "easyocr-warmup", "OCR_ENGINE_AVAILABLE"):
        assert marker not in body, marker
    # Only requirements.txt is installed, and it was checked above.
    assert "install -q -r" in body and "requirements-ocr-local" not in body
    # Leftovers from an earlier deploy are uninstalled, guarded so a rerun is a no-op.
    retire = _DEPLOY.read_text().split("def _backend_retire_ocr_cmds", 1)[1][:1500]
    assert "pip show -q paddleocr" in retire and "pip uninstall -y" in retire


def test_the_local_and_host_ocr_pins_agree():
    """The dev/test engine and the host service must be the same PaddleOCR."""
    local, host = _pins(_OCR_LOCAL), _pins(_OCR_HOST)
    for name in ("paddleocr", "paddlepaddle"):
        assert local[name] == host[name], name
    assert host["pillow"] == _pins(_REQUIREMENTS)["pillow"]
    assert "pytesseract" not in _OCR_LOCAL.read_text()


def test_torch_is_installed_from_the_cpu_index():
    """A CUDA wheel on a CPU host is ~2.5 GB of dead weight per deploy (GLiNER host)."""
    body = _DEPLOY.read_text()
    assert "download.pytorch.org/whl/cpu" in body
    assert "--index-url" in body


def test_the_model_defaults_match_the_names_deploy_serves():
    assert _assign(_LITELLM_CLIENT, "_DEFAULT_VISION_MODEL") == _assign(
        _DEPLOY, "DEFAULT_VISION_MODEL_ID"
    )
    # The span checker has no default in the client (an unconfigured Backend makes no
    # such call); deploy.py writes the vision model's served name for it.
    assert "_DEFAULT_VERIFY_MODEL" not in _LITELLM_CLIENT.read_text()
    assert "\nDEFAULT_VERIFY_MODEL_ID = DEFAULT_VISION_MODEL_ID\n" in _DEPLOY.read_text()


def test_litellm_config_routes_to_the_same_served_model():
    """The LiteLLM alias routes and the direct route must name the same model."""
    config = _LITELLM_CONFIG.read_text()
    served = _assign(_DEPLOY, "DEFAULT_VISION_MODEL_ID")
    # pii-detect-vision and pii-verify: both aliases route to the vision model on the
    # same middleware.
    assert config.count(f"model: hosted_vllm/{served}") == 2
    assert config.count("model: hosted_vllm/") == 2
    assert config.count("api_base: os.environ/VL_OPENAI_API_BASE") == 2
    assert config.count("enable_thinking: false") == 2


def test_the_vllm_image_is_pinned_by_digest():
    body = _DEPLOY.read_text()
    digest = _assign(_DEPLOY, "VLLM_IMAGE_DIGEST")
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
    assert _assign(_DEPLOY, "VLLM_IMAGE_TAG") == "vllm/vllm-openai-cpu:v0.32.0-x86_64"
    assert 'VLLM_IMAGE = f"vllm/vllm-openai-cpu@{VLLM_IMAGE_DIGEST}"' in body


def test_both_ocr_requirement_files_pin_paddlepaddle_3_2_0():
    """oneDNN is enabled; it is supported with paddlepaddle 3.2.2, which the OCR service pins."""
    for path in (_OCR_LOCAL, _OCR_HOST):
        pins = _pins(path)
        assert pins["paddlepaddle"] == "3.2.2", path.name
        assert pins["paddleocr"] == "3.7.0", path.name


def test_nothing_pins_paddlepaddle_3_3():
    import re

    for path in sorted((_REPO_ROOT / "backend").glob("requirements*.txt")) + \
            sorted((_REPO_ROOT / "scripts").rglob("*requirements*.txt")):
        text = path.read_text()
        assert not re.search(r"paddlepaddle\s*[=~<>!]=?\s*3\.3", text), path.name


def test_the_psycopg_specs_match_the_backend_requirements():
    """deploy.py installs these two into the Backend venv after requirements.txt, so
    they decide which psycopg the Backend runs with."""
    body = _DEPLOY.read_text()
    for requirement in ("psycopg[binary]", "psycopg-pool"):
        spec = _pin(requirement)
        assert f'"{spec}"' in body, spec


def test_the_deploy_test_bootstrap_pins_the_backend_versions():
    """deploy-test.sh's optional bootstrap installs a subset of the Backend's
    dependencies by name and version; each one names the pin requirements.txt carries."""
    lines = [line for line in _DEPLOY_TEST.read_text().splitlines()
             if "pip install" in line and "==" in line]
    assert len(lines) == 1, lines
    specs = [token.strip(";") for token in lines[0].split() if "==" in token]
    assert len(specs) >= 5, specs
    for spec in specs:
        assert spec == _pin(spec.split("==")[0]), spec


def test_the_middleware_install_pins_the_backend_token_libraries():
    """The inference-auth middleware verifies the same tokens as the Backend, with the
    same PyJWT and cryptography: 2.15.1 accepts the padded ALB token."""
    body = _MIDDLEWARE_INSTALL.read_text()
    for variable, requirement in (("PYJWT_VERSION", "pyjwt"),
                                  ("CRYPTOGRAPHY_VERSION", "cryptography")):
        version = _pin(requirement).split("==")[1]
        assert f'{variable}="${{{variable}:-{version}}}"' in body, variable
