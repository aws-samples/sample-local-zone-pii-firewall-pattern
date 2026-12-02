# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""No log line, job status, audit row or HTTP response in backend/ or scripts/ carries
an exception's text, and no log line its traceback.

A database error message can hold the parameter values of the failed statement and an
HTTP or model client error can hold a request or response body; in this service those
values can be the personal data it protects. So a log call may name the exception
CLASS (``type(exc).__name__``) and a psycopg SQLSTATE (``exc.sqlstate``), and nothing
else of it. This test walks the AST of every ``.py`` file and fails on:

* ``<logger>.exception(...)`` (it writes the traceback);
* any ``exc_info=`` keyword;
* a logging call whose arguments contain the bound exception variable itself,
  ``str()`` / ``repr()`` / ``format()`` of it, or an f-string that interpolates it;
* within one ``except ... as exc:`` block, a formatting of ``exc`` (f-string, ``str()``,
  ``repr()``, ``format()``, ``%`` or ``+``), directly or through a local name it was
  assigned to, passed to a logging call, ``job_store.update(...)``,
  ``*.log_detection(...)``, ``_notify_admin(...)``, ``_fail_job(...)``, or an HTTP
  response (``HTTPException(...)``, ``JSONResponse(...)``, ``Response(...)``,
  ``*._send_bytes(...)``, ``*._send_json(...)``, ``*._json(...)``);
* in backend/, a ``PublicError`` (or subclass) constructor call whose message is not a
  string literal or an f-string of reviewed parts: ints, ``type(x).__name__``, module
  constants (UPPER_CASE names, also subscripted), ``int(...)`` / ``len(...)`` and
  another error's ``public_message``;
* in the host scripts (scripts/backend-checks, scripts/pii-detect, scripts/luks,
  scripts/host), within one ``except ... as exc:`` block, a formatting of ``exc``
  passed to ``print(...)``, ``sys.stdout.write`` / ``sys.stderr.write``, a script's
  result helper (``fail``, ``_fail``, ``emit``) or returned (a FAIL reason the caller
  prints). Their output travels through SSM command output, which the SSM service
  keeps in the Region.

Allowed in every sink: ``type(exc).__name__``, ``exc.sqlstate``, an int attribute such
as ``exc.page_index``, ``exc.public_message``, ``isinstance(exc, ...)`` and
``describe_failure(exc)`` (ocr_service.py; it emits only values from fixed lists).
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Iterator, List, Optional, Set

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCES = sorted(p for d in ("backend", "scripts") for p in (ROOT / d).rglob("*.py")
                 if "__pycache__" not in p.parts)

_LEVELS = {"debug", "info", "warning", "warn", "error", "critical", "exception", "log",
           "fatal"}
_LOGGER_NAME = re.compile(r"^_*(log|logger|logging|LOG|LOGGER)$|logger$", re.IGNORECASE)
# Attributes of an exception that are safe to log (a class name, a SQLSTATE code, a
# page number).
_SAFE_ATTRS = {"__name__", "sqlstate", "page_index", "public_message"}
# Reviewed formatters that read only fixed lists from an exception.
_SAFE_CALLS = {"type", "isinstance", "describe_failure"}
# Calls whose arguments reach a log line, the job status, an audit row or a response.
_SINK_NAMES = {"_notify_admin", "_fail_job", "HTTPException", "JSONResponse", "Response"}
_SINK_ATTRS = {"log_detection", "_send_bytes", "_send_json", "_json"}


def _receiver_name(node: ast.expr) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):  # logging.getLogger(...).error(...)
        return _receiver_name(node.func)
    return None


def _is_log_call(call: ast.Call) -> bool:
    func = call.func
    if not isinstance(func, ast.Attribute) or func.attr not in _LEVELS:
        return False
    name = _receiver_name(func.value)
    return bool(name and (_LOGGER_NAME.search(name) or name == "getLogger"))


def _uses(node: ast.AST, names: Set[str]) -> bool:
    """True if ``node`` exposes one of ``names`` other than as type(x).__name__ or
    x.sqlstate."""
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.Attribute):
        if node.attr in _SAFE_ATTRS:
            # type(exc).__name__, exc.sqlstate, exc.__class__.__name__
            return False
        return _uses(node.value, names)
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name) and func.id in _SAFE_CALLS:
            return False  # the class, a test of it, or a reviewed formatter
        if (isinstance(func, ast.Name) and func.id == "getattr" and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value in _SAFE_ATTRS):
            return False
        return any(_uses(a, names) for a in [*node.args, *(k.value for k in node.keywords)])
    return any(_uses(child, names) for child in ast.iter_child_nodes(node))


def _formats(node: ast.AST, names: Set[str], deep: bool = False) -> bool:
    """True if ``node`` turns one of ``names`` into text (or is one of them).

    ``deep`` (for the arguments of a sink) also looks inside any call, such as
    ``json.dumps({...}).encode()``."""
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.JoinedStr):
        return any(_uses(v.value, names) for v in node.values
                   if isinstance(v, ast.FormattedValue))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in ("str", "repr", "format"):
        return any(_uses(a, names) for a in node.args)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and node.func.attr in ("format", "join"):
        return any(_uses(a, names) for a in node.args)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mod, ast.Add)):
        if isinstance(node.op, ast.Mod) and _uses(node.right, names):
            return True
        return _formats(node.left, names, deep) or _formats(node.right, names, deep)
    if isinstance(node, ast.IfExp):
        return _formats(node.body, names, deep) or _formats(node.orelse, names, deep)
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(_formats(e, names, deep) for e in node.elts)
    if isinstance(node, ast.Dict):  # a JSON body
        return any(v is not None and _formats(v, names, deep) for v in node.values)
    if deep and isinstance(node, ast.Call):  # json.dumps({...}), .encode() and the like
        func = node.func
        if isinstance(func, ast.Name) and func.id in (*_SAFE_CALLS, "getattr") \
                and not _uses(node, names):
            return False  # type(exc), describe_failure(exc), getattr(exc, "sqlstate")
        if isinstance(func, ast.Attribute) and _formats(func.value, names, deep):
            return True
        return any(_formats(a, names, deep)
                   for a in [*node.args, *(k.value for k in node.keywords)])
    return False


def _is_sink(call: ast.Call) -> bool:
    func = call.func
    if _is_log_call(call):
        return True
    if isinstance(func, ast.Name):
        return func.id in _SINK_NAMES
    if isinstance(func, ast.Attribute):
        if func.attr in _SINK_ATTRS:
            return True
        return func.attr == "update" and _receiver_name(func.value) == "job_store"
    return False


def _tainted(handler: ast.ExceptHandler, name: str) -> Set[str]:
    """``name`` plus every local name the handler assigns a formatting of it to."""
    tainted = {name}
    while True:
        before = len(tainted)
        for node in ast.walk(handler):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) \
                    and node.value is not None and _formats(node.value, tainted):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    for sub in ast.walk(target):
                        if isinstance(sub, ast.Name):
                            tainted.add(sub.id)
        if len(tainted) == before:
            return tainted


def _handler_names(tree: ast.AST) -> Iterator[tuple]:
    """(handler, bound name) for every ``except ... as name``."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.name:
            yield node, node.name


def _findings(tree: ast.AST) -> List[tuple]:
    """(line, kind) for each unsafe log call; kind is exc_info, exception or text."""
    found: List[tuple] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if any(k.arg == "exc_info" for k in node.keywords):
            found.append((node.lineno, "exc_info"))
        if (isinstance(node.func, ast.Attribute) and node.func.attr == "exception"
                and _is_log_call(node)):
            found.append((node.lineno, "exception"))
    for handler, name in _handler_names(tree):
        tainted = _tainted(handler, name)
        for node in ast.walk(handler):
            if not (isinstance(node, ast.Call) and _is_sink(node)):
                continue
            args = [*node.args, *(k.value for k in node.keywords)]
            direct = _is_log_call(node) and any(_uses(a, {name}) for a in args)
            if direct or any(_formats(a, tainted, deep=True) for a in args):
                found.append((node.lineno, "text"))
    return sorted(set(found))


_EXPLAIN = {
    "exc_info": "exc_info= writes a traceback",
    "exception": ".exception() writes a traceback",
    "text": "a log line, job status or audit row carries the exception's text",
    "output": "a host script's output (SSM command output) carries the exception's text",
}


# --------------------------------------------------------------------------- #
# Host scripts: their stdout and stderr are SSM command output
# --------------------------------------------------------------------------- #
HOST_DIRS = ("backend-checks", "pii-detect", "luks", "host")
_HOST_SOURCES = [p for p in SOURCES if p.relative_to(ROOT).parts[:2] in
                 {("scripts", d) for d in HOST_DIRS}]
# print() and the scripts' own result helpers, which print their argument.
_OUTPUT_NAMES = {"print", "fail", "_fail", "emit"}


def _is_output(call: ast.Call) -> bool:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id in _OUTPUT_NAMES
    # sys.stdout.write(...) / sys.stderr.write(...)
    return (isinstance(func, ast.Attribute) and func.attr == "write"
            and isinstance(func.value, ast.Attribute)
            and func.value.attr in ("stdout", "stderr"))


def _output_findings(tree: ast.AST) -> List[tuple]:
    """(line, "output") for each output or returned reason that formats an exception."""
    found: List[tuple] = []
    for handler, name in _handler_names(tree):
        tainted = _tainted(handler, name)
        for node in ast.walk(handler):
            if isinstance(node, ast.Call) and _is_output(node):
                args = [*node.args, *(k.value for k in node.keywords)]
                if any(_formats(a, tainted, deep=True) for a in args):
                    found.append((node.lineno, "output"))
            elif isinstance(node, ast.Return) and node.value is not None \
                    and _formats(node.value, tainted, deep=True):
                found.append((node.lineno, "output"))
    return sorted(set(found))


def test_there_are_host_scripts_to_inspect():
    assert {p.relative_to(ROOT).parts[1] for p in _HOST_SOURCES} == set(HOST_DIRS)


@pytest.mark.parametrize("path", _HOST_SOURCES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_host_script_output_carries_exception_text(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    rel = path.relative_to(ROOT)
    problems = [f"{rel}:{line}: {_EXPLAIN[kind]}" for line, kind in _output_findings(tree)]
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("source,flagged", [
    ("try:\n    f()\nexcept OSError as exc:\n    print(f'x ({exc})')\n", True),
    ("try:\n    f()\nexcept OSError as exc:\n    print(exc)\n", True),
    ("try:\n    f()\nexcept OSError as exc:\n    return fail(f'x: {exc}')\n", True),
    ("try:\n    f()\nexcept OSError as exc:\n    return f'x ({_one_line(exc)})'\n", True),
    ("try:\n    f()\nexcept OSError as exc:\n    reason = str(exc)\n"
     "    return emit('FAIL', {'reason': reason})\n", True),
    ("try:\n    f()\nexcept OSError as exc:\n"
     "    print(f'x ({exc})', file=sys.stderr)\n", True),
    ("try:\n    f()\nexcept OSError as exc:\n    sys.stderr.write(str(exc))\n", True),
    ("try:\n    f()\nexcept OSError as exc:\n"
     "    print(f'x ({type(exc).__name__})', file=sys.stderr)\n", False),
    ("try:\n    f()\nexcept OSError as exc:\n"
     "    return fail(f'x ({type(exc).__name__})')\n", False),
    ("try:\n    f()\nexcept OSError as exc:\n"
     "    return RunResult('t', False, error=type(exc).__name__)\n", False),
])
def test_the_host_output_check_flags_exactly_the_unsafe_forms(source, flagged):
    source = "def g():\n" + "".join(f"    {line}\n" for line in source.splitlines())
    assert bool(_output_findings(ast.parse(source))) is flagged


# --------------------------------------------------------------------------- #
# PublicError messages are reviewed text
# --------------------------------------------------------------------------- #
_CONSTANT = re.compile(r"^_?[A-Z][A-Z0-9_]*$")
_BACKEND = [p for p in SOURCES if p.relative_to(ROOT).parts[0] == "backend"]


def _public_error_classes(trees) -> Set[str]:
    names = {"PublicError", "AdminInputError"}
    while True:
        before = len(names)
        for tree in trees:
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and any(
                        (isinstance(b, ast.Name) and b.id in names)
                        or (isinstance(b, ast.Attribute) and b.attr in names)
                        for b in node.bases):
                    names.add(node.name)
        if len(names) == before:
            return names


def _reviewed_part(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, str))
    if isinstance(node, ast.Name):
        return bool(_CONSTANT.match(node.id))
    if isinstance(node, ast.Attribute):
        if node.attr == "public_message":
            return True
        if node.attr == "__name__":
            value = node.value
            return isinstance(value, ast.Call) and isinstance(value.func, ast.Name) \
                and value.func.id == "type"
        return False
    if isinstance(node, ast.Call):
        return isinstance(node.func, ast.Name) and node.func.id in ("int", "len")
    if isinstance(node, ast.Subscript):
        return isinstance(node.value, ast.Name) and bool(_CONSTANT.match(node.value.id))
    if isinstance(node, ast.BinOp):
        return _reviewed_part(node.left) and _reviewed_part(node.right)
    return False


def _reviewed_message(node: Optional[ast.AST]) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str)
    if isinstance(node, ast.JoinedStr):
        return all(isinstance(v, ast.Constant) or _reviewed_part(v.value)
                   for v in node.values)
    return False


def _unreviewed_public_errors(tree: ast.AST, classes: Set[str]) -> List[int]:
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else (
            func.attr if isinstance(func, ast.Attribute) else None)
        if name not in classes:
            continue
        message = node.args[0] if node.args else next(
            (k.value for k in node.keywords if k.arg in ("public_message", "reason")), None)
        if not _reviewed_message(message):
            lines.append(node.lineno)
    return lines


def test_every_public_error_message_is_reviewed_text():
    trees = {p: ast.parse(p.read_text(encoding="utf-8")) for p in _BACKEND}
    classes = _public_error_classes(trees.values())
    assert {"StartupConfigError", "PatternRejected", "VisionUnavailable",
            "OidcConfigError", "OcrConfigError", "OcrServiceConfigError"} <= classes
    problems = [f"{p.relative_to(ROOT)}:{line}: the message is not reviewed text"
                for p, tree in trees.items()
                for line in _unreviewed_public_errors(tree, classes)]
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("source,flagged", [
    ("raise PatternRejected('the pattern is empty.')", False),
    ("raise PatternRejected(f'longer than {MAX_PATTERN_CHARS} characters.')", False),
    ("raise PatternRejected(f'at position {int(exc.pos)}.')", False),
    ("raise VisionUnavailable(f'{_FAILED[what]} ({type(exc).__name__})')", False),
    ("raise StartupConfigError(f'invalid: {exc.public_message}')", False),
    ("raise PatternRejected(f'does not compile ({exc}).')", True),
    ("raise PatternRejected(str(exc))", True),
    ("raise StartupConfigError(f'OIDC_CA_FILE {path} does not exist')", True),
    ("raise PatternRejected(message)", True),
])
def test_the_public_error_check_flags_exactly_the_unreviewed_forms(source, flagged):
    classes = {"PatternRejected", "VisionUnavailable", "StartupConfigError"}
    assert bool(_unreviewed_public_errors(ast.parse(source), classes)) is flagged


def test_there_are_sources_to_inspect():
    assert len(SOURCES) > 30


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_log_call_carries_exception_text_or_a_traceback(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    rel = path.relative_to(ROOT)
    problems = [f"{rel}:{line}: {_EXPLAIN[kind]}" for line, kind in _findings(tree)]
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("source,expected", [
    ("try:\n    f()\nexcept OSError as exc:\n    logger.exception('x')\n", ["exception"]),
    ("try:\n    f()\nexcept OSError:\n    LOG.error('x', exc_info=True)\n", ["exc_info"]),
    ("try:\n    f()\nexcept OSError as exc:\n    logger.warning('x %s', exc)\n", ["text"]),
    ("try:\n    f()\nexcept OSError as e:\n    log.info(f'x {e}')\n", ["text"]),
    ("try:\n    f()\nexcept OSError as e:\n    logger.error('x %s', str(e))\n", ["text"]),
    ("try:\n    f()\nexcept OSError as e:\n    logger.error('x %s', e.args)\n", ["text"]),
    ("try:\n    f()\nexcept OSError as exc:\n    logger.error('x (%s)', type(exc).__name__)\n", []),
    ("try:\n    f()\nexcept OSError as exc:\n"
     "    logger.error('x %s %s', type(exc).__name__, getattr(exc, 'sqlstate', None))\n", []),
    ("try:\n    f()\nexcept OSError as exc:\n    print(exc)\n", []),
    # Indirect: a formatting assigned to a local name first.
    ("try:\n    f()\nexcept OSError as exc:\n    reason = f'x: {exc}'\n"
     "    logger.error('failed: %s', reason)\n", ["text"]),
    ("try:\n    f()\nexcept OSError as exc:\n    reason = 'x: ' + str(exc)\n"
     "    rulesdb.log_detection('j', [], reason=reason)\n", ["text"]),
    ("try:\n    f()\nexcept OSError as exc:\n    msg = 'x %s' % exc\n    detail = msg\n"
     "    _notify_admin('e', 's', detail)\n", ["text"]),
    ("try:\n    f()\nexcept OSError as exc:\n"
     "    job_store.update('j', status='failed', error=str(exc))\n", ["text"]),
    ("try:\n    f()\nexcept OSError as exc:\n    _fail_job('j', repr(exc), 'm')\n", ["text"]),
    # HTTP responses.
    ("try:\n    f()\nexcept OSError as exc:\n"
     "    raise HTTPException(status_code=500, detail=f'failed: {exc}')\n", ["text"]),
    ("try:\n    f()\nexcept OSError as exc:\n    msg = str(exc)\n"
     "    return JSONResponse({'error': msg})\n", ["text"]),
    ("try:\n    f()\nexcept OSError as exc:\n"
     "    self._send_bytes(502, json.dumps({'detail': str(exc)}).encode())\n", ["text"]),
    ("try:\n    f()\nexcept ValueError as exc:\n"
     "    raise HTTPException(status_code=400, detail=exc.public_message)\n", []),
    ("try:\n    f()\nexcept OSError as exc:\n"
     "    LOG.error('OCR failed (%s).', describe_failure(exc))\n", []),
    # Allowed: the class name, an int attribute, a type test.
    ("try:\n    f()\nexcept OSError as exc:\n"
     "    reason = f'page {exc.page_index + 1} ({type(exc).__name__})'\n"
     "    big = isinstance(exc, ValueError)\n"
     "    rulesdb.log_detection('j', [], reason=reason)\n"
     "    job_store.update('j', error=f'page {int(exc.page_index) + 1}', big=big)\n", []),
])
def test_the_checker_flags_exactly_the_unsafe_forms(source, expected):
    assert [kind for _, kind in _findings(ast.parse(source))] == expected
