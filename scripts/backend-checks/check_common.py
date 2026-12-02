# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Shared set-up for the check scripts scripts/deploy.py runs ON THE BACKEND.

Each check loads the Backend's environment the way systemd's EnvironmentFile= does
for pii-firewall.service, puts the app on ``sys.path``, and then loads the IdP
client secrets exactly as the app does at startup (``orchestrator.idp_secrets``):
Cognito with ``cognito-idp:DescribeUserPoolClient`` under the Backend's own
instance role, Keycloak with the Backend's Vault certificate login, into process
memory. Nothing secret arrives in the SSM command that started the check.
"""
from __future__ import annotations

import os
import sys
from typing import Callable, Optional

DEFAULT_ENV_FILE = "/etc/pii-firewall.env"
DEFAULT_APP_DIR = "/opt/pii-firewall/backend"


def load_env_file(path: str) -> None:
    """Apply KEY=VALUE lines from ``path`` to os.environ (systemd EnvironmentFile rules
    for the simple case: blank lines and # comments skipped, one pair of surrounding
    quotes removed, no shell expansion)."""
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith(("#", ";")) or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key.startswith("export "):
                key = key[len("export "):].strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if key:
                os.environ[key] = value


def prepare_backend() -> Optional[str]:
    """Load the env file, import path and Cognito secrets. Returns a FAIL reason or None.

    The reason names what failed and the exception TYPE only, never a value.
    """
    env_file = os.environ.get("PII_FW_ENV_FILE", DEFAULT_ENV_FILE)
    try:
        load_env_file(env_file)
    except OSError as exc:
        return f"cannot read {env_file} ({type(exc).__name__})"
    app_dir = os.environ.get("BACKEND_APP_DIR", DEFAULT_APP_DIR)
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    try:
        from orchestrator import idp_secrets
        from orchestrator.oidc_config import OidcConfig, OidcConfigError
    except ImportError as exc:
        return f"cannot import the Backend app modules ({type(exc).__name__})"
    cognito = True
    try:
        cognito = OidcConfig.from_env().is_cognito
        idp_secrets.load()
    except (idp_secrets.IdpSecretError, OidcConfigError) as exc:
        if cognito:
            return ("cannot fetch the Cognito client secrets with the instance role "
                    f"({type(exc).__name__})")
        return f"cannot read the Keycloak client secrets from Vault ({type(exc).__name__})"
    return None


def run_check(main: Callable[[], int], fail: Callable[[str], object]) -> int:
    """Run a check's ``main()`` and return its exit status.

    ``main()`` reports the errors it expects as a FAIL line itself. An error of any
    other type is a FAIL too: ``fail`` prints the check's FAIL line with the
    exception TYPE, and the process exits with status 1 without a traceback, so the
    exception's message never reaches the SSM output. A check never reports PASS
    after an error it did not handle.
    """
    finished = False
    try:
        status = main()
        finished = True
    finally:
        if not finished:
            error = sys.exc_info()[1]
            if not isinstance(error, SystemExit):
                fail(f"unexpected-error-{type(error).__name__}")
                raise SystemExit(1)
    return status
