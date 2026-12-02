# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Keeps secrets out of ``scripts/deploy.py``'s operator-facing output.

WHY THIS FILE EXISTS
--------------------
deploy.py prints a long progress narrative (``info``/``ok``/``warn``/``err`` all
funnel into ``print``), and its stdout is not private: it lands in terminal
scrollback, CI job logs and any log aggregator that ingests them. Twice now a
password-shaped value has been interpolated into one of those lines -- first the
test user's password itself, then a *description* of it held in a variable named
``TEST_USER_PASSWORD_ORIGIN``. The second case is worth pinning down: the value
was harmless, but naming it after the secret is indistinguishable from leaking
the secret, both to a reviewer skimming the diff and to static analysis (CodeQL's
clear-text-logging query treats an assignment to a password-shaped *name* as
sensitive data, whatever the value happens to be).

So this test does not look at values. It walks the AST and asserts that no
print-family call interpolates a name that looks like a secret. The rule is
"secrets do not appear in printed expressions, not even by name", which is
checkable, cheap, and fails on the exact class of change that regressed twice.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEPLOY = _REPO_ROOT / "scripts" / "deploy.py"

# The print-family: every one of these writes to stdout/stderr.
_PRINT_FUNCS = frozenset({"print", "info", "ok", "warn", "err"})

# Deliberately close to CodeQL's own name heuristics (py/clear-text-logging-
# sensitive-data), so a value this test accepts is also one the scanner accepts.
_SENSITIVE_NAME = re.compile(
    r"pass(wd|word|code|phrase)|secret|credential|(^|_)token|api_?(key|tok)|oauth",
    re.IGNORECASE,
)


def _deploy_tree() -> ast.Module:
    return ast.parse(_DEPLOY.read_text(encoding="utf-8"), filename=str(_DEPLOY))


def _called_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _interpolated_identifiers(node: ast.Call) -> set[str]:
    """Every identifier whose *value* is substituted into the printed text.

    String literals are ignored on purpose: ``ok("password set")`` mentions the
    word without emitting the thing. Only names/attributes actually evaluated
    into the output are collected, including through f-strings.
    """
    found: set[str] = set()
    for arg in list(node.args) + [kw.value for kw in node.keywords]:
        for sub in ast.walk(arg):
            if isinstance(sub, ast.Name):
                found.add(sub.id)
            elif isinstance(sub, ast.Attribute):
                found.add(sub.attr)
    return found


def test_no_print_call_interpolates_a_sensitive_name():
    offenders = []
    for node in ast.walk(_deploy_tree()):
        if not isinstance(node, ast.Call) or _called_name(node) not in _PRINT_FUNCS:
            continue
        for name in sorted(_interpolated_identifiers(node)):
            if _SENSITIVE_NAME.search(name):
                offenders.append(f"{_DEPLOY.name}:{node.lineno} -> {name}")
    assert not offenders, (
        "deploy.py interpolates secret-shaped names into printed output:\n  "
        + "\n  ".join(offenders)
    )


def test_the_real_password_is_never_printed():
    """The narrower, unmissable case: TEST_USER_PASSWORD itself."""
    printed = set()
    for node in ast.walk(_deploy_tree()):
        if isinstance(node, ast.Call) and _called_name(node) in _PRINT_FUNCS:
            printed |= _interpolated_identifiers(node)
    assert "TEST_USER_PASSWORD" not in printed


def test_login_hint_is_a_constant_string_not_derived_from_the_password():
    """Both branches of the hint must assign a plain literal.

    If the hint were ever computed *from* the password (sliced, masked, hashed),
    the secret would flow into print and the masking would be the only thing
    standing between it and the logs. Assigning literals removes the flow.
    """
    tree = _deploy_tree()
    assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "TEST_USER_LOGIN_HINT"
            for t in node.targets
        )
    ]
    assert assignments, "TEST_USER_LOGIN_HINT is gone; update this test with it"
    for node in assignments:
        assert isinstance(node.value, ast.Constant), (
            f"line {node.lineno}: TEST_USER_LOGIN_HINT must be a literal, "
            f"got {type(node.value).__name__}"
        )
        assert isinstance(node.value.value, str)


@pytest.mark.parametrize("gone", ["TEST_USER_PASSWORD_ORIGIN", "TEST_USER_PASSWORD_FROM_ENV"])
def test_password_shaped_helper_names_are_not_reintroduced(gone):
    """These two held non-secret metadata under a password-shaped name.

    The names are ``TEST_USER_LOGIN_HINT`` / ``TEST_USER_LOGIN_FROM_ENV``: a name that
    looks like a password makes every line that prints it look like -- and be
    reported as -- a cleartext password leak.
    """
    assert gone not in _DEPLOY.read_text(encoding="utf-8")
