# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Every name a host check script imports from the Backend app must exist.

The scripts under scripts/backend-checks run on the Backend and import app modules
lazily inside main(), so a renamed or removed name only shows at deploy time. This
test reads each script's ``from orchestrator... / redactor... / rulesdb... import``
statements and checks the module defines every imported name.
"""
from __future__ import annotations

import ast
import importlib
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
CHECKS = sorted((ROOT / "scripts" / "backend-checks").glob("*.py"))
APP_PACKAGES = ("orchestrator", "redactor", "rulesdb", "sessionsdb", "vectordb")


def _app_imports(path: pathlib.Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module \
                and node.module.split(".")[0] in APP_PACKAGES:
            yield node.module, [alias.name for alias in node.names]


CASES = [(p.name, mod, names) for p in CHECKS for mod, names in _app_imports(p)]


def test_there_are_checks_to_inspect():
    assert CHECKS and CASES


@pytest.mark.parametrize("script,module,names", CASES,
                         ids=[f"{s}:{m}" for s, m, _ in CASES])
def test_imported_names_exist(script, module, names, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "backend"))
    mod = importlib.import_module(module)
    def defined(name: str) -> bool:
        if hasattr(mod, name):
            return True
        try:  # ``from package import submodule``
            importlib.import_module(f"{module}.{name}")
            return True
        except ImportError:
            return False

    missing = [n for n in names if not defined(n)]
    assert not missing, f"{script} imports {missing} from {module}, which does not define them"
