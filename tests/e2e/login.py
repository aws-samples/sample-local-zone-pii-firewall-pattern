#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Sign the test user in and write the session for the E2E suite (scripts/e2e.sh).

Writes ``{"access_token": ..., "identity_provider": ..., "user": ...}`` to ``--out``,
created 0600 and refused if it already exists. The password comes from the
TEST_USER_PASSWORD environment variable (the one deploy.py sets the user up with), or
from E2E_NONADMIN_PASSWORD with ``--password-env E2E_NONADMIN_PASSWORD`` (the
throwaway non-admin user scripts/e2e.sh creates). It is never an argument.
Prints only the identity provider and the user name. In Keycloak mode the login form
is posted through the public entry point with its certificate verified against
E2E_ALB_CA_FILE (tests/e2e/alb_tls.py).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from idp_login import LoginError, access_token, identity_provider


DEFAULT_USER = "testuser@pii-firewall.local"
_SOURCE_ENVS = ("TEST_USER_PASSWORD", "E2E_NONADMIN_PASSWORD")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stack-name", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--profile")
    parser.add_argument("--identity-provider", choices=("cognito", "keycloak"))
    parser.add_argument("--user", default=os.environ.get("E2E_TEST_USER") or DEFAULT_USER)
    parser.add_argument("--out", required=True)
    # The option's value is the NAME of the environment variable that holds the
    # credential; only that name is ever printed.
    parser.add_argument("--password-env", dest="source_env", default="TEST_USER_PASSWORD",
                        choices=_SOURCE_ENVS)
    args = parser.parse_args(argv)
    if not os.environ.get(args.source_env):
        print(f"[login] {args.source_env} is not set.", file=sys.stderr)
        return 2
    import boto3
    import requests
    from alb_tls import CertificatePinError

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    stack = session.client("cloudformation").describe_stacks(StackName=args.stack_name)
    outputs = {o["OutputKey"]: o["OutputValue"]
               for o in stack["Stacks"][0].get("Outputs", [])}
    mode = args.identity_provider or identity_provider(outputs)
    try:
        token = access_token(session, outputs, args.region, args.user,
                             os.environ[args.source_env], mode)
    except (LoginError, CertificatePinError) as exc:
        print(f"[login] {mode}: {exc}", file=sys.stderr)
        return 1
    except requests.exceptions.SSLError:
        print(f"[login] {mode}: the entry point's certificate was refused (it is not "
              "the pinned certificate, or it is outside its validity period).",
              file=sys.stderr)
        return 1
    fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump({"access_token": token, "identity_provider": mode, "user": args.user},
                  handle)
    print(f"[login] signed in as {args.user} ({mode}).", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
