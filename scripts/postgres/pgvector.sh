#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# =============================================================================
# pgvector.sh - install pgvector for PostgreSQL 16 ON the Vault host.
#
# scripts/deploy.py ships this file with ssm_put_file and runs it over SSM (the
# PostgreSQL step). It handles no secret and prints none.
#
# Amazon Linux 2023 ships postgresql16-server-devel but no pgvector package, so
# the extension is built from a PINNED upstream release: the release tarball is
# downloaded over HTTPS from GitHub and its SHA-256 is checked against the value
# pinned below before anything is extracted. (No git clone: a tag can be moved, a
# checksummed tarball cannot change unnoticed.)
#
# Subcommands
#   install     Build and install the pinned release unless exactly that version
#               is already installed for the server's PostgreSQL 16 (then: no-op,
#               prints PGVECTOR_ALREADY_INSTALLED). A host replaced by a stack
#               update comes up blank and simply builds again.
#   extension   CREATE EXTENSION IF NOT EXISTS vector in $DB_NAME, then ALTER
#               EXTENSION vector UPDATE (a no-op when current). Needs PostgreSQL
#               running on port $PG_PORT (psql over the local socket).
#
# Fail-soft by design: pgvector only powers the semantic rules / vector DB, never
# the policy DB, so every failure prints the real error (the last lines of the
# build log or psql's message) plus a PGVECTOR_WARN line, and the script still
# exits 0. Success prints PGVECTOR_OK.
#
# Environment (all optional)
#   STAGE_DIR   work directory          (default /var/lib/pii-firewall/stage)
#   PG_PORT     PostgreSQL port         (default 5432)
#   DB_NAME     database                (default piifw)
# =============================================================================
set -euo pipefail
umask 022

# -- Pinned release --------------------------------------------------------------
# To upgrade: change both values together. The SHA-256 is of
# https://github.com/pgvector/pgvector/archive/refs/tags/<version>.tar.gz
PGVECTOR_VERSION="v0.8.7"
PGVECTOR_SHA256="cac0b10c360f05b2d521200105ba3697e773d4cd3731f5a915a7e37ebe0bea85"
PG_MAJOR="16"
# What the PGXS build needs on AL2023: the server headers + pgxs makefiles, a C
# compiler, make, and redhat-rpm-config (PostgreSQL's recorded CFLAGS name its
# hardening spec files).
BUILD_DEPS=(postgresql16-server-devel gcc make redhat-rpm-config)

STAGE_DIR="${STAGE_DIR:-/var/lib/pii-firewall/stage}"
PG_PORT="${PG_PORT:-5432}"
DB_NAME="${DB_NAME:-piifw}"

WORK_DIR="${STAGE_DIR}/pgvector"
BUILD_LOG="${WORK_DIR}/build.log"
WANT_VERSION="${PGVECTOR_VERSION#v}"

log() { printf 'pgvector: %s\n' "$*"; }
warn() { printf 'PGVECTOR_WARN %s\n' "$*"; }

die_usage() {
  echo "usage: $0 {install|extension}" >&2
  exit 2
}

validate_inputs() {
  [[ "$PGVECTOR_VERSION" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "bad PGVECTOR_VERSION" >&2; exit 2; }
  [[ "$PGVECTOR_SHA256" =~ ^[0-9a-f]{64}$ ]] || { echo "bad PGVECTOR_SHA256" >&2; exit 2; }
  [[ "$PG_PORT" =~ ^[0-9]{1,5}$ ]] || { echo "bad PG_PORT" >&2; exit 2; }
  [[ "$DB_NAME" =~ ^[a-z_][a-z0-9_]*$ ]] || { echo "bad DB_NAME" >&2; exit 2; }
  case "$STAGE_DIR" in
    /*) ;;
    *) echo "STAGE_DIR must be absolute" >&2; exit 2 ;;
  esac
}

# The server-side pg_config for PostgreSQL 16. The Fedora-style packaging names it
# pg_server_config (pg_config may belong to the client library); accept either,
# but only if it reports major 16 and ships the PGXS makefile.
find_pg_config() {
  local candidate version
  for candidate in pg_server_config pg_config; do
    command -v "$candidate" >/dev/null 2>&1 || continue
    version="$("$candidate" --version 2>/dev/null || true)"
    [[ "$version" =~ ^PostgreSQL\ ${PG_MAJOR}(\.|$) ]] || continue
    [ -f "$("$candidate" --pgxs 2>/dev/null)" ] || continue
    command -v "$candidate"
    return 0
  done
  return 1
}

# Installed pgvector version for this server, or empty. Both the control file and
# the shared library must be present.
installed_version() {
  local pgc="$1" control lib
  control="$("$pgc" --sharedir)/extension/vector.control"
  lib="$("$pgc" --pkglibdir)/vector.so"
  [ -f "$control" ] && [ -f "$lib" ] || return 0
  sed -n "s/^default_version *= *'\\([0-9.]*\\)'.*/\\1/p" "$control" | head -n 1
}

show_build_log() {
  if [ -f "$BUILD_LOG" ]; then
    echo "pgvector: last lines of ${BUILD_LOG}:"
    tail -n 25 "$BUILD_LOG" | sed 's/^/pgvector:   /'
  fi
}

do_install() {
  local pgc have tarball src

  # -- Convergence guard: the pinned version is already installed -> no-op ------
  if pgc="$(find_pg_config)"; then
    have="$(installed_version "$pgc")"
    if [ "$have" = "$WANT_VERSION" ]; then
      log "version ${have} already installed for PostgreSQL ${PG_MAJOR}; skipping the build"
      echo "PGVECTOR_ALREADY_INSTALLED ${have}"
      echo "PGVECTOR_OK"
      return 0
    fi
    [ -n "$have" ] && log "installed version ${have} differs from ${WANT_VERSION}; rebuilding"
  fi

  rm -rf "$WORK_DIR"
  mkdir -p "$WORK_DIR" || { warn "cannot create ${WORK_DIR}"; return 1; }
  : > "$BUILD_LOG"

  log "installing build dependencies: ${BUILD_DEPS[*]}"
  if ! dnf install -y "${BUILD_DEPS[@]}" >>"$BUILD_LOG" 2>&1; then
    show_build_log
    warn "dnf could not install the build dependencies"
    return 1
  fi
  if ! pgc="$(find_pg_config)"; then
    warn "no pg_config for PostgreSQL ${PG_MAJOR} with PGXS after installing postgresql16-server-devel"
    return 1
  fi
  log "using $("$pgc" --version) at ${pgc}"

  tarball="${WORK_DIR}/pgvector-${PGVECTOR_VERSION}.tar.gz"
  log "downloading ${PGVECTOR_VERSION}"
  if ! curl --proto '=https' --tlsv1.2 -fsSL --retry 3 --retry-delay 2 \
      -o "$tarball" \
      "https://github.com/pgvector/pgvector/archive/refs/tags/${PGVECTOR_VERSION}.tar.gz" \
      >>"$BUILD_LOG" 2>&1; then
    show_build_log
    warn "download of ${PGVECTOR_VERSION} from github.com failed (check NAT egress)"
    return 1
  fi
  if ! printf '%s  %s\n' "$PGVECTOR_SHA256" "$tarball" | sha256sum -c --quiet - >>"$BUILD_LOG" 2>&1; then
    show_build_log
    warn "SHA-256 mismatch for pgvector-${PGVECTOR_VERSION}.tar.gz; refusing to build it"
    rm -f "$tarball"
    return 1
  fi
  if ! tar -xzf "$tarball" -C "$WORK_DIR" >>"$BUILD_LOG" 2>&1; then
    show_build_log
    warn "could not extract the pgvector tarball"
    return 1
  fi
  src="${WORK_DIR}/pgvector-${WANT_VERSION}"

  # OPTFLAGS="" builds a portable binary (upstream's default is -march=native, and
  # a stack update may move this root volume to another instance type).
  # with_llvm=no skips the JIT bitcode, which would otherwise need clang.
  log "building"
  if ! make -C "$src" PG_CONFIG="$pgc" OPTFLAGS="" with_llvm=no >>"$BUILD_LOG" 2>&1; then
    show_build_log
    warn "build failed"
    return 1
  fi
  if ! make -C "$src" PG_CONFIG="$pgc" OPTFLAGS="" with_llvm=no install >>"$BUILD_LOG" 2>&1; then
    show_build_log
    warn "make install failed"
    return 1
  fi

  have="$(installed_version "$pgc")"
  if [ "$have" != "$WANT_VERSION" ]; then
    warn "after install the server reports pgvector '${have:-none}', expected ${WANT_VERSION}"
    return 1
  fi
  rm -rf "$src" "$tarball"
  log "installed ${have}"
  echo "PGVECTOR_OK"
}

do_extension() {
  local out
  if ! out="$(sudo -u postgres psql -p "$PG_PORT" -d "$DB_NAME" -v ON_ERROR_STOP=1 -tAq 2>&1 <<'SQL'
CREATE EXTENSION IF NOT EXISTS vector;
ALTER EXTENSION vector UPDATE;
SELECT extversion FROM pg_extension WHERE extname = 'vector';
SQL
)"; then
    printf '%s\n' "$out" | tail -n 5 | sed 's/^/pgvector:   /'
    warn "could not create the vector extension in ${DB_NAME}"
    return 1
  fi
  log "extension vector $(printf '%s\n' "$out" | tail -n 1) in ${DB_NAME}"
  echo "PGVECTOR_OK"
}

main() {
  [ "$#" -eq 1 ] || die_usage
  validate_inputs
  case "$1" in
    install)
      do_install || warn "pgvector ${PGVECTOR_VERSION} is not installed; semantic rules stay off"
      ;;
    extension)
      do_extension || warn "semantic rules stay off until the vector extension exists"
      ;;
    *) die_usage ;;
  esac
  exit 0
}

main "$@"
