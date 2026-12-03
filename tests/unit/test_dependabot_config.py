# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Keeps ``.github/dependabot.yml`` in step with the requirements files in the tree.

WHY THIS FILE EXISTS
--------------------
Dependabot reads the requirements files of the directory an entry points at and of its
subdirectories, so one entry covers a whole subtree: the ``/scripts`` entry reaches
both ``scripts/requirements-dev.txt`` and ``scripts/pii-detect/ocr-requirements.txt``.
A requirements file outside every tracked subtree is offered no updates at all, and a
file reachable from two entries is offered the same update twice, so each one is
reachable from exactly one entry. A directory that is tracked but holds no requirements
file anywhere beneath it is just as wrong: Dependabot reports it as a configuration
problem.

The paddlepaddle check is the second half of the pin in
``scripts/pii-detect/ocr-requirements.txt``: oneDNN is enabled and the 3.2 line
supports it, so every entry that can reach a file pinning paddlepaddle -- in its own
directory or in a subdirectory -- must also hold the 3.3 line back, and that hold must
stay the only ignore entry in the file.

No network: the config and the requirements files are read from the tree.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG = _REPO_ROOT / ".github" / "dependabot.yml"

# Every requirements file the tree installs from, by the entry directory whose subtree
# holds it (paths relative to that directory, so a subdirectory is spelled out).
TRACKED_FILES = {
    "/backend": ["requirements.txt", "requirements-ocr-local.txt"],
    "/scripts": ["requirements-dev.txt", "pii-detect/ocr-requirements.txt"],
    "/tests/e2e": ["requirements-e2e.txt"],
}
# The version of paddlepaddle the OCR engines run with is in the 3.2 line, so the 3.3
# line is held back on every entry that can reach a file pinning it.
HELD_BACK = ">=3.3"


@pytest.fixture(scope="module")
def config() -> Dict:
    return yaml.safe_load(_CONFIG.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def pip_entries(config) -> Dict[str, Dict]:
    """The pip entries by directory (one entry per directory)."""
    entries: Dict[str, Dict] = {}
    for entry in config["updates"]:
        if entry.get("package-ecosystem") != "pip":
            continue
        directory = entry["directory"]
        assert directory not in entries, f"two pip entries for {directory}"
        entries[directory] = entry
    return entries


def _requirements_files(directory: str) -> List[Path]:
    """Every requirements file one entry reads: its own directory's and its subtree's."""
    root = _REPO_ROOT / directory.lstrip("/")
    return sorted(path for path in root.rglob("*requirements*.txt")
                  if ".git" not in path.parts and "node_modules" not in path.parts)


def _pinned_packages(paths: List[Path]) -> List[str]:
    """The package names pinned or required in a set of requirements files."""
    packages = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith(("#", "-")):
                packages.append(line.split("==")[0].split(">")[0].split("[")[0].strip())
    return packages


def test_the_license_header_is_the_first_two_lines():
    header = _CONFIG.read_text(encoding="utf-8").splitlines()[:2]
    assert header == [
        "# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.",
        "# SPDX-License-Identifier: MIT-0",
    ]


def test_the_config_is_version_2(config):
    assert config["version"] == 2


def test_every_directory_with_a_requirements_file_is_tracked(pip_entries):
    assert sorted(pip_entries) == sorted(TRACKED_FILES)


def test_every_tracked_entry_reaches_exactly_the_files_it_is_tracked_for():
    for directory, names in TRACKED_FILES.items():
        root = _REPO_ROOT / directory.lstrip("/")
        reachable = {path.relative_to(root).as_posix()
                     for path in _requirements_files(directory)}
        assert reachable == set(names), directory


def test_every_requirements_file_is_reachable_from_exactly_one_entry(pip_entries):
    """A file no entry reaches is offered no updates, and a file two entries reach is
    offered the same update twice."""
    for path in _REPO_ROOT.rglob("*requirements*.txt"):
        if ".git" in path.parts or "node_modules" in path.parts:
            continue
        reaching = sorted(directory for directory in pip_entries
                          if path in _requirements_files(directory))
        assert len(reaching) == 1, \
            f"{path.relative_to(_REPO_ROOT)} is reached by {reaching or 'no entry'}"


def test_the_root_declares_no_dependencies_to_track():
    """pyproject.toml carries the test configuration only, so the root is not tracked."""
    pyproject = (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "dependencies" not in pyproject
    assert "/" not in TRACKED_FILES


@pytest.mark.parametrize("directory", sorted(TRACKED_FILES))
def test_every_entry_asks_for_weekly_updates(pip_entries, directory):
    schedule = pip_entries[directory]["schedule"]
    assert schedule["interval"] == "weekly"


@pytest.mark.parametrize("directory", sorted(TRACKED_FILES))
def test_every_entry_keeps_its_open_pull_requests_modest(pip_entries, directory):
    assert 1 <= pip_entries[directory]["open-pull-requests-limit"] <= 5


@pytest.mark.parametrize("directory", sorted(TRACKED_FILES))
def test_every_entry_groups_its_minor_and_patch_updates(pip_entries, directory):
    groups = pip_entries[directory]["groups"]
    assert len(groups) == 1
    (group,) = groups.values()
    assert sorted(group["update-types"]) == ["minor", "patch"]


def test_paddlepaddle_is_held_back_on_every_entry_that_can_reach_a_pin(pip_entries):
    """Every entry whose subtree holds a file pinning paddlepaddle carries the hold."""
    for directory, entry in sorted(pip_entries.items()):
        ignored = {ignore["dependency-name"]: ignore["versions"]
                   for ignore in entry.get("ignore") or []}
        if "paddlepaddle" in _pinned_packages(_requirements_files(directory)):
            assert ignored.get("paddlepaddle") == [HELD_BACK], \
                f"{directory} reaches a paddlepaddle pin without holding the 3.3 line back"
        else:
            assert "paddlepaddle" not in ignored, directory


def test_the_held_back_line_is_the_one_the_ocr_service_pins():
    pins = (_REPO_ROOT / "scripts" / "pii-detect" / "ocr-requirements.txt")
    pinned = [line.split("==")[1].strip()
              for line in pins.read_text(encoding="utf-8").splitlines()
              if line.startswith("paddlepaddle==")]
    assert pinned and pinned[0].startswith("3.2"), pinned
    assert HELD_BACK == ">=3.3"


def test_paddlepaddle_is_the_only_dependency_with_an_ignore_entry(config):
    """Nothing else is held back, so every other update is offered."""
    ignored = {entry["dependency-name"]
               for update in config["updates"]
               for entry in update.get("ignore") or []}
    assert ignored == {"paddlepaddle"}


def test_no_entry_ignores_a_whole_dependency_or_an_update_type(config):
    """An ignore entry without a version range, or with update-types, would also stop
    the pull requests Dependabot opens for a security alert on that dependency."""
    for update in config["updates"]:
        for entry in update.get("ignore") or []:
            assert entry.get("versions"), entry
            assert "update-types" not in entry, entry
