# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Keeps ``.github/dependabot.yml`` in step with the requirements files in the tree.

WHY THIS FILE EXISTS
--------------------
Dependabot reads the requirements files of the directory an entry points at and does
not descend into subdirectories, so a requirements file in a new directory is only
offered updates once the config names that directory. A directory that is tracked but
holds no requirements file is just as wrong: Dependabot reports it as a configuration
problem.

The paddlepaddle check is the second half of the pin in
``scripts/pii-detect/ocr-requirements.txt``: oneDNN is enabled and the 3.2 line
supports it, so a directory that pins paddlepaddle must also hold the 3.3 line back,
and that hold must stay the only ignore entry in the file.

No network: the config and the requirements files are read from the tree.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG = _REPO_ROOT / ".github" / "dependabot.yml"

# Every requirements file the tree installs from, by the directory Dependabot sees.
TRACKED_FILES = {
    "/backend": ["requirements.txt", "requirements-ocr-local.txt"],
    "/scripts/pii-detect": ["ocr-requirements.txt"],
    "/scripts": ["requirements-dev.txt"],
    "/tests/e2e": ["requirements-e2e.txt"],
}
# The version of paddlepaddle the OCR engines run with is in the 3.2 line, so the 3.3
# line is held back wherever paddlepaddle is pinned.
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


def _pinned_packages(directory: str, names: List[str]) -> List[str]:
    """The package names pinned or required in one directory's requirements files."""
    packages = []
    for name in names:
        path = _REPO_ROOT / directory.lstrip("/") / name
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


def test_every_tracked_directory_holds_the_requirements_files_it_is_tracked_for():
    for directory, names in TRACKED_FILES.items():
        for name in names:
            assert (_REPO_ROOT / directory.lstrip("/") / name).is_file(), \
                f"{directory}/{name} is not in the tree"


def test_no_other_directory_holds_a_requirements_file():
    """A requirements file outside the tracked directories needs its own entry."""
    tracked = set(TRACKED_FILES)
    found = set()
    for path in _REPO_ROOT.rglob("*requirements*.txt"):
        if ".git" in path.parts or "node_modules" in path.parts:
            continue
        relative = path.parent.relative_to(_REPO_ROOT).as_posix()
        found.add("/" if relative == "." else "/" + relative)
    assert found == tracked, f"untracked requirements directories: {sorted(found - tracked)}"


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


@pytest.mark.parametrize("directory, names", sorted(TRACKED_FILES.items()))
def test_paddlepaddle_is_held_back_where_it_is_pinned(pip_entries, directory, names):
    ignored = {entry["dependency-name"]: entry["versions"]
               for entry in pip_entries[directory].get("ignore") or []}
    if "paddlepaddle" in _pinned_packages(directory, names):
        assert ignored.get("paddlepaddle") == [HELD_BACK], \
            f"{directory} pins paddlepaddle without holding the 3.3 line back"
    else:
        assert "paddlepaddle" not in ignored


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
