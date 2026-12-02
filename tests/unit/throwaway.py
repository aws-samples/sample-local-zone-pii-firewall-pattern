# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Test-only credential values, generated at run time.

A string literal assigned to a password-, token-, secret- or key-named variable is a
Bandit B105 finding whatever its value, so tests never write one. The value is drawn
from upper-case consonants only, so no three-character piece of it can appear in a
lower-case log line or config dump by chance.
"""
from __future__ import annotations

import secrets

_ALPHABET = "BCDFGHJKLMNPQRSTVWXZ"


def _throwaway_secret(length: int = 32) -> str:
    """A fresh random value for one test run."""
    return "".join(secrets.choice(_ALPHABET) for _ in range(max(8, int(length))))
