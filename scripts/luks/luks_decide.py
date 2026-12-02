#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""What to do with a LUKS data volume: the decision table of luks-volume.sh.

``scripts/luks/luks-volume.sh`` gathers the facts on the host (is there a LUKS
header, what Vault said about the key, does that key open the header, is the device
blank) and asks this file what to do. The table lives here, in plain Python with no
I/O, so the unit tests can check every case without running the script.

Run as::

    python3 luks_decide.py <setup|open> <luks yes|no> <key ok|missing|unavailable> \
        <opens yes|no|na> <blank yes|no|na>

and it prints ``ACTION=<OPEN|FORMAT|REFORMAT|REFUSE>`` and ``REASON=<one line>``.

The rules, in order:

* Vault unreachable or refusing (``unavailable``): REFUSE. A Vault outage must never
  look like "the key is gone" - that would destroy a good volume.
* No key at the path (``missing``): REFUSE. The hosts may only READ their key; step
  6b (vault-setup.sh configure) creates it before any volume is set up.
* LUKS header that the current key opens: OPEN. Never reformatted, in any mode.
* LUKS header that the current key does NOT open (the Vault that keyed it was
  replaced and re-initialised, so its key is gone): REFORMAT at deploy time
  (``setup``), with a WARN that the old data is discarded. At boot (``open``):
  REFUSE - boot never formats.
* No LUKS header and no signature at all: FORMAT at deploy time (first use), REFUSE
  at boot.
* No LUKS header but some other signature (a file system, a partition table):
  REFUSE. Data that is not ours to discard.
"""
from __future__ import annotations

import sys
from typing import NamedTuple

OPEN, FORMAT, REFORMAT, REFUSE = "OPEN", "FORMAT", "REFORMAT", "REFUSE"
_MODES = ("setup", "open")
_KEY_STATES = ("ok", "missing", "unavailable")


class Decision(NamedTuple):
    action: str
    reason: str


def decide(mode: str, luks: bool, key: str, opens: bool | None,
           blank: bool | None) -> Decision:
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}")
    if key not in _KEY_STATES:
        raise ValueError(f"key must be one of {_KEY_STATES}")
    if key == "unavailable":
        return Decision(REFUSE, "Vault did not return the key (unreachable or refused); "
                                "the volume is left untouched")
    if key == "missing":
        return Decision(REFUSE, "Vault has no key at this path; run the deploy's Vault "
                                "step (vault-setup.sh configure) first")
    if luks:
        if opens:
            return Decision(OPEN, "the key in Vault opens this volume")
        if mode == "open":
            return Decision(REFUSE, "the key in Vault does not open this volume; boot "
                                    "never reformats (re-run the deploy)")
        return Decision(REFORMAT, "the LUKS header was keyed by a Vault that no longer "
                                  "exists (the key in Vault does not open it)")
    if blank:
        if mode == "open":
            return Decision(REFUSE, "the volume is blank; the deploy formats it")
        return Decision(FORMAT, "blank volume, first use")
    return Decision(REFUSE, "the volume carries a non-LUKS signature; it is never formatted")


def _flag(value: str, name: str) -> bool | None:
    if value == "yes":
        return True
    if value == "no":
        return False
    if value == "na":
        return None
    raise ValueError(f"{name} must be yes, no or na")


def main(argv: list[str]) -> int:
    if len(argv) != 5:
        print("usage: luks_decide.py MODE LUKS KEY OPENS BLANK", file=sys.stderr)
        return 2
    mode, luks, key, opens, blank = argv
    try:
        decision = decide(mode, bool(_flag(luks, "LUKS")), key, _flag(opens, "OPENS"),
                          _flag(blank, "BLANK"))
    except ValueError as exc:
        print(f"luks_decide: {type(exc).__name__}", file=sys.stderr)
        return 2
    print(f"ACTION={decision.action}")
    print(f"REASON={decision.reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
