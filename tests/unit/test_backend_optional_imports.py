# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Backend modules whose dependencies are loaded on first use, without the dependency.

A ``None`` entry in ``sys.modules`` makes ``import <name>`` raise ``ImportError``, the
same as an uninstalled package. Each loader then raises its own ``RuntimeError`` that
names the package to install, and a present package is returned and reused.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import sys
import types

import pytest
from PIL import Image

import litellm_m2m_hook
import ocr_service
from orchestrator import bedrock_client
from redactor import picture_candidates, redact
from rulesdb.client import _PostgresRulesBackend
from sessionsdb.client import _PostgresSessionsBackend
from vectordb.client import _PostgresVectorBackend


def _block(monkeypatch, *names):
    for name in names:
        monkeypatch.setitem(sys.modules, name, None)


# --------------------------------------------------------------------------
# redactor.redact
# --------------------------------------------------------------------------
def test_redaction_without_pillow_raises_a_runtime_error_naming_pillow(monkeypatch):
    _block(monkeypatch, "PIL")
    with pytest.raises(RuntimeError, match="Pillow is required"):
        redact._load_pil()


def test_rasterising_without_pymupdf_raises_a_runtime_error_naming_pymupdf(monkeypatch):
    _block(monkeypatch, "fitz", "pymupdf")
    with pytest.raises(RuntimeError, match="PyMuPDF is required"):
        redact._load_fitz()


def test_pymupdf_is_imported_under_its_own_name(monkeypatch):
    """PyMuPDF 2 warns that the ``fitz`` alias is on its way out, so it is second."""
    fake = types.ModuleType("pymupdf")
    monkeypatch.setitem(sys.modules, "pymupdf", fake)
    monkeypatch.setitem(sys.modules, "fitz", types.ModuleType("fitz"))
    assert redact._load_fitz() is fake


def test_the_fitz_alias_is_used_when_pymupdf_is_absent(monkeypatch):
    fake = types.ModuleType("fitz")
    _block(monkeypatch, "pymupdf")
    monkeypatch.setitem(sys.modules, "fitz", fake)
    assert redact._load_fitz() is fake


def test_an_easyocr_reader_without_easyocr_raises_a_runtime_error(monkeypatch):
    monkeypatch.setattr(redact, "_ocr_readers", {})
    _block(monkeypatch, "easyocr")
    with pytest.raises(RuntimeError, match="easyocr is required"):
        redact.easyocr_reader(["tr"])


def test_a_paddleocr_reader_without_paddleocr_raises_a_runtime_error(monkeypatch):
    monkeypatch.setattr(redact, "_paddle_readers", {})
    _block(monkeypatch, "paddleocr")
    with pytest.raises(RuntimeError, match="paddleocr is required"):
        redact.paddleocr_reader(["tr"], enable_mkldnn=False)


def test_the_paddleocr_engine_without_numpy_raises_a_runtime_error(monkeypatch):
    monkeypatch.setattr(redact, "paddleocr_reader", lambda *args, **kwargs: object())
    run = redact.paddleocr_engine(["tr"], enable_mkldnn=False)
    _block(monkeypatch, "numpy")
    with pytest.raises(RuntimeError, match="numpy is required"):
        run(Image.new("RGB", (40, 20), "white"))


# --------------------------------------------------------------------------
# redactor.picture_candidates
# --------------------------------------------------------------------------
def test_picture_finding_without_opencv_raises_a_runtime_error(monkeypatch):
    _block(monkeypatch, "cv2")
    with pytest.raises(RuntimeError, match="opencv-python-headless and numpy"):
        picture_candidates._load_cv()


# --------------------------------------------------------------------------
# PostgreSQL store backends (psycopg is loaded on first use)
# --------------------------------------------------------------------------
_BACKENDS = [
    pytest.param(lambda: _PostgresRulesBackend("postgresql://db/piifw"), "Rules DB",
                 id="rulesdb"),
    pytest.param(lambda: _PostgresSessionsBackend("postgresql://db/piifw"), "sessions",
                 id="sessionsdb"),
    pytest.param(lambda: _PostgresVectorBackend("postgresql://db/piifw", 8), "Vector DB",
                 id="vectordb"),
]


@pytest.mark.parametrize("build, store", _BACKENDS)
def test_a_store_backend_without_psycopg_raises_a_runtime_error(monkeypatch, build, store):
    _block(monkeypatch, "psycopg")
    with pytest.raises(RuntimeError, match=f"required for the PostgreSQL {store}"):
        build()._driver()


@pytest.mark.parametrize("build, store", _BACKENDS)
def test_a_store_backend_loads_psycopg_once_and_reuses_it(monkeypatch, build, store):
    fake = types.ModuleType("psycopg")
    monkeypatch.setitem(sys.modules, "psycopg", fake)
    backend = build()
    assert backend._driver() is fake
    _block(monkeypatch, "psycopg")
    assert backend._driver() is fake


# --------------------------------------------------------------------------
# litellm_m2m_hook (the LiteLLM proxy is optional)
# --------------------------------------------------------------------------
_CUSTOM_LOGGER = "litellm.integrations.custom_logger"


@pytest.fixture()
def reload_hook():
    """Reload ``litellm_m2m_hook`` with a chosen ``sys.modules`` entry for LiteLLM's
    ``CustomLogger`` module, then reload it again as it was."""
    absent = object()
    saved = sys.modules.get(_CUSTOM_LOGGER, absent)

    def load(module):
        sys.modules[_CUSTOM_LOGGER] = module
        return importlib.reload(litellm_m2m_hook)

    yield load
    if saved is absent:
        sys.modules.pop(_CUSTOM_LOGGER, None)
    else:
        sys.modules[_CUSTOM_LOGGER] = saved
    importlib.reload(litellm_m2m_hook)


def test_the_hook_is_importable_and_injects_the_token_without_litellm(
        reload_hook, monkeypatch):
    hook = reload_hook(None)
    assert hook._LITELLM_AVAILABLE is False
    assert hook.M2MAuthHook.__mro__[1].__module__ == "litellm_m2m_hook"
    monkeypatch.setattr(hook, "get_token_or_none", lambda scope: "tok")
    data = hook.inject_m2m_authorization({})
    assert data["extra_headers"]["Authorization"] == "Bearer tok"


def test_the_hook_subclasses_litellms_custom_logger_when_litellm_is_installed(
        reload_hook):
    fake = types.ModuleType(_CUSTOM_LOGGER)

    class CustomLogger:
        pass

    fake.CustomLogger = CustomLogger
    hook = reload_hook(fake)
    assert hook._LITELLM_AVAILABLE is True
    assert issubclass(hook.M2MAuthHook, CustomLogger)
    assert isinstance(hook.proxy_handler_instance, CustomLogger)


# --------------------------------------------------------------------------
# ocr_service.paddle_version (package metadata only)
# --------------------------------------------------------------------------
def test_paddle_version_reports_the_installed_distribution(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "version",
                        lambda name: "3.2.0" if name == "paddlepaddle" else "")
    assert ocr_service.paddle_version() == "3.2.0"


def test_paddle_version_reports_not_installed_without_the_distribution(monkeypatch):
    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert ocr_service.paddle_version() == "not-installed"


# --------------------------------------------------------------------------
# orchestrator.bedrock_client (boto3 is a Backend requirement)
# --------------------------------------------------------------------------
def test_bedrock_client_builds_a_bedrock_runtime_client_for_its_region(monkeypatch):
    calls = []
    monkeypatch.setattr(bedrock_client.boto3, "client",
                        lambda service, region_name: calls.append((service, region_name))
                        or "runtime")
    client = bedrock_client.BedrockClient(region="eu-central-1")
    assert calls == [("bedrock-runtime", "eu-central-1")]
    assert client._client == "runtime"
