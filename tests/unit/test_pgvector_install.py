# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""pgvector on the Vault host, and the semantic rules wiring.

AL2023 has postgresql16-server-devel but no pgvector package, so
scripts/postgres/pgvector.sh builds a pinned release tarball whose SHA-256 is
pinned in the script. These are static checks of that script (``shellcheck`` is
run on it by hand, like the other host scripts, and the live deploy exercises
it) plus the deploy wiring: the script is shipped and run for ``install`` and
``extension``, a PGVECTOR_WARN becomes a deploy warning (never an abort), and the
Backend env gets GEMMA_API_BASE so the semantic rules engine is configured.
"""
from __future__ import annotations

import re

import pytest

from deploy_test_support import (
    IPS, OUTPUTS, REPO_ROOT, FakeSession, SsmRecorder, load_deploy, make_args,
)

_SCRIPT = REPO_ROOT / "scripts" / "postgres" / "pgvector.sh"


@pytest.fixture(scope="module")
def script() -> str:
    return _SCRIPT.read_text(encoding="utf-8")


@pytest.fixture
def deploy():
    return load_deploy()


def _function(text: str, name: str) -> str:
    start = text.index(f"\n{name}() {{")
    return text[start:text.index("\n}\n", start)]


# --------------------------------------------------------------------------- #
# The host script
# --------------------------------------------------------------------------- #
def test_release_and_checksum_are_pinned(script):
    version = re.search(r'^PGVECTOR_VERSION="(v\d+\.\d+\.\d+)"$', script, re.M)
    digest = re.search(r'^PGVECTOR_SHA256="([0-9a-f]{64})"$', script, re.M)
    assert version and digest
    # Pinned in the script, not overridable from the environment.
    assert "${PGVECTOR_VERSION:-" not in script and "${PGVECTOR_SHA256:-" not in script


def test_downloads_the_release_tarball_over_https_and_verifies_it(script):
    install = _function(script, "do_install")
    assert "https://github.com/pgvector/pgvector/archive/refs/tags/${PGVECTOR_VERSION}.tar.gz" \
        in install
    assert "--proto '=https'" in install
    code = "\n".join(ln for ln in script.splitlines() if not ln.lstrip().startswith("#"))
    assert "git clone" not in code and "git " not in install
    # The checksum is verified before the tarball is extracted or built.
    verify = install.index("sha256sum -c")
    assert verify < install.index("tar -xzf") < install.index("make -C")


def test_builds_against_postgresql_16_with_the_needed_packages(script):
    deps = re.search(r"^BUILD_DEPS=\(([^)]*)\)$", script, re.M).group(1).split()
    assert deps == ["postgresql16-server-devel", "gcc", "make", "redhat-rpm-config"]
    assert 'PG_MAJOR="16"' in script
    finder = _function(script, "find_pg_config")
    assert "--pgxs" in finder and "PG_MAJOR" in finder
    assert 'PG_CONFIG="$pgc"' in _function(script, "do_install")
    # The distro packages that do not exist on AL2023 are no longer tried.
    assert "pgvector_16" not in script


def test_second_run_is_a_no_op_when_the_pinned_version_is_installed(script):
    install = _function(script, "do_install")
    guard = install.index("PGVECTOR_ALREADY_INSTALLED")
    # The guard compares the installed version with the pin and returns before any
    # package install, download or build.
    assert '[ "$have" = "$WANT_VERSION" ]' in install[:guard]
    assert "return 0" in install[guard:guard + 80]
    for later in ("dnf install", "curl ", "make -C", 'rm -rf "$WORK_DIR"'):
        assert install.index(later) > guard, later
    # The installed version is read from the server's own extension directory and
    # requires the library too.
    probe = _function(script, "installed_version")
    assert "--sharedir" in probe and "vector.control" in probe
    assert "--pkglibdir" in probe and "vector.so" in probe


def test_failures_print_the_real_error_and_stay_fail_soft(script):
    install = _function(script, "do_install")
    # Every failing step shows the build log before its warning.
    assert install.count("show_build_log") >= 5
    assert "tail -n 25" in _function(script, "show_build_log")
    main = _function(script, "main")
    assert "do_install || warn" in main and "do_extension || warn" in main
    assert main.rstrip().endswith("exit 0")
    assert "semantic rules stay off" in main


def test_extension_is_created_in_the_database_idempotently(script):
    ext = _function(script, "do_extension")
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in ext
    assert "ALTER EXTENSION vector UPDATE;" in ext
    assert 'sudo -u postgres psql -p "$PG_PORT" -d "$DB_NAME"' in ext
    # The SQL is a quoted heredoc: nothing is interpolated into it.
    assert "<<'SQL'" in ext


def test_inputs_are_validated_and_the_work_dir_is_the_stage_dir(script):
    validate = _function(script, "validate_inputs")
    for name in ("PGVECTOR_VERSION", "PGVECTOR_SHA256", "PG_PORT", "DB_NAME", "STAGE_DIR"):
        assert name in validate
    assert 'STAGE_DIR="${STAGE_DIR:-/var/lib/pii-firewall/stage}"' in script
    assert 'WORK_DIR="${STAGE_DIR}/pgvector"' in script
    assert "set -euo pipefail" in script
    assert "shellcheck disable" not in script


# --------------------------------------------------------------------------- #
# deploy.py wiring
# --------------------------------------------------------------------------- #
@pytest.fixture
def pg_run(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    vault_ip, _ = deploy.deploy_database_credentials(
        FakeSession(), make_args(deploy), "i-vault", "i-backend", dict(OUTPUTS))
    deploy.deploy_database_schema(FakeSession(), make_args(deploy), "i-vault",
                                  "i-backend", vault_ip)
    return rec


def test_deploy_ships_and_runs_the_script(deploy, pg_run):
    assert pg_run.puts_to("i-vault")[deploy.PGVECTOR_REMOTE].data == _SCRIPT.read_bytes()
    vault_runs = [r.text for r in pg_run.runs if r.instance == "i-vault"]
    pgvector = next(t for t in vault_runs if f"bash '{deploy.PGVECTOR_REMOTE}' install" in t)
    assert "git clone" not in pgvector and "pgvector_16" not in pgvector
    assert f"bash '{deploy.PGVECTOR_REMOTE}' extension" in pgvector
    assert "PG_PORT=5432" in pgvector and "DB_NAME='piifw'" in pgvector
    # pgvector is step 10 (after the app); the database the Backend needs is step 6g.
    install = next(i for i, t in enumerate(vault_runs) if "postgresql16-server" in t)
    engine = next(i for i, t in enumerate(vault_runs) if "configure-database" in t)
    assert "pgvector" not in vault_runs[install]
    assert engine < vault_runs.index(pgvector)


def test_the_deploy_source_has_no_inline_pgvector_build():
    src = (REPO_ROOT / "scripts" / "deploy.py").read_text(encoding="utf-8")
    assert "github.com/pgvector/pgvector.git" not in src
    assert "PGVECTOR_VERSION" not in src


def test_a_pgvector_warning_is_reported_not_raised(deploy, capsys):
    deploy._report_pgvector(
        "noise\npgvector:   gcc: error\nPGVECTOR_WARN build failed\nother\n")
    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert "gcc: error" in out and "PGVECTOR_WARN build failed" in out
    assert "noise" not in out and "other" not in out
    assert "semantic rules engine stays off" in out
    deploy._report_pgvector("PGVECTOR_ALREADY_INSTALLED 0.8.7\nPGVECTOR_OK\n")
    captured = capsys.readouterr()
    assert "stays off" not in captured.out + captured.err
    deploy._report_pgvector(None)


def test_deploy_continues_when_pgvector_warns(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    rec.responses["pgvector.sh' install"] = (
        "Success", "PGVECTOR_WARN download failed\n" + rec.DEFAULT_OUT, "")
    deploy.deploy_database_schema(FakeSession(), make_args(deploy), "i-vault",
                                  "i-backend", IPS["i-vault"])
    # Reached the schema and the Backend -> DB check after the warning.
    assert any("rulesdb-schema.sql" in r.text for r in rec.runs)
    assert any("db_e2e_check.py" in r.text for r in rec.runs)


# --------------------------------------------------------------------------- #
# Semantic rules: GEMMA_API_BASE on the Backend
# --------------------------------------------------------------------------- #
def test_backend_env_gets_the_embedding_endpoint(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    deploy.set_backend_vision_endpoint(FakeSession(), "i-backend", "i-vl", "gemma-4-e2b-it",
                                       "nomic-embed-text-v1.5")
    (run,) = [r.text for r in rec.runs if r.instance == "i-backend"]
    vl = IPS["i-vl"]
    # The engine appends /v1/embeddings itself, so the base has no /v1 suffix.
    assert f"EMBED_BASE='http://{vl}:8000'" in run
    assert f"BASE='http://{vl}:8000/v1'" in run
    assert "EMBED_MODEL='nomic-embed-text-v1.5'" in run
    # The span checker is the vision model at the same base URL; no separate checker
    # base URL is written, and a line left from another layout is deleted below.
    assert "VERIFY_MODEL='gemma-4-e2b-it'" in run
    assert "printf 'LITELLM_VERIFY_MODEL=%s\\n' \"$VERIFY_MODEL\"" in run
    assert "printf 'LITELLM_VERIFY_BASE_URL" not in run
    assert "printf 'GEMMA_API_BASE=%s\\n' \"$EMBED_BASE\"" in run
    assert "printf 'SEMANTIC_EMBED_MODEL=%s\\n' \"$EMBED_MODEL\"" in run
    # Rewritten, not appended twice, on a second run.
    assert ("LITELLM_VERIFY_BASE_URL GEMMA_API_BASE SEMANTIC_EMBED_MODEL VISION_MAX_INFLIGHT "
            "VISION_PAGE_CONCURRENCY VISION_PICTURE_CONCURRENCY; do sed -i") in run


def test_main_passes_the_served_model_names():
    src = (REPO_ROOT / "scripts" / "deploy.py").read_text(encoding="utf-8")
    call = src[src.index("set_backend_vision_endpoint(\n"):]
    assert "DEFAULT_EMBEDDING_MODEL_ID" in call[:200]
    assert "verify_model=DEFAULT_VERIFY_MODEL_ID," in call[:260]
