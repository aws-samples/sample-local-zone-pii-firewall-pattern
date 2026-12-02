#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Print the Backend's LUKS key from HashiCorp Vault to stdout (for cryptsetup).

Run ON THE BACKEND by ``/usr/local/sbin/pii-firewall-luks`` (scripts/luks/
luks-volume.sh) at boot and at deploy time, as::

    /opt/pii-firewall/venv/bin/python3 luks_key.py --env-file /etc/pii-firewall.env \
        pii-firewall/luks/backend | cryptsetup open --key-file=- ...

It is deliberately self-contained (standard library + boto3 and its urllib3
dependency, all in the venv the template creates), so the data volume can be
unlocked before - and independently of - the application code:

1. read IDP_PROVIDER / COGNITO_* / OIDC_* / AWS_REGION / VAULT_* from the env file
   (the same file pii-firewall.service loads; it holds no secret);
2. get the M2M client's secret into memory:
   Cognito  ``cognito-idp:DescribeUserPoolClient`` under the Backend's instance role;
   Keycloak a Vault TLS-certificate login (role ``backend-bootstrap``, the Backend's
            own client certificate) that may read only ``kv/pii-firewall/idp/clients``;
3. obtain an access token for scope ``pii-firewall/vault`` (``client_credentials``)
   from the IdP's token endpoint (Keycloak: its in-VPC address, deploy CA);
4. log in to Vault with it (JWT auth, TLS verified against VAULT_CACERT);
5. read ``kv/<path>`` field ``key`` and write it to stdout with no newline;
6. revoke the Vault token(s).

stdout carries the key and nothing else; it is only ever a pipe into cryptsetup.
Errors go to stderr and name the step and the exception type, never a value.
Exit status 0 only when a key was written; 3 when Vault answered 404 (no key at
the path - luks-volume.sh then refuses rather than formats); 1 for anything else
(Vault or the IdP unreachable or refusing); 2 for a refused path.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Dict, Optional, Tuple, Type

import urllib3

SCOPE = "pii-firewall/vault"
DEFAULT_ROLE = "pii-firewall-backend"
DEFAULT_CERT_ROLE = "backend-bootstrap"
DEFAULT_IDP_SECRETS_PATH = "pii-firewall/idp/clients"
DEFAULT_CLIENT_CERT = "/etc/pii-firewall/tls/vault-client.crt"
DEFAULT_CLIENT_KEY = "/etc/pii-firewall/tls/vault-client.key"
_PATH_RE = re.compile(r"^pii-firewall/luks/[a-z][a-z0-9-]*$")
_TIMEOUT = 10


class KeyFetchError(RuntimeError):
    pass


class KeyMissing(KeyFetchError):
    """Vault answered 404: there is no key at this path."""


def _aws_errors() -> Tuple[Type[BaseException], ...]:
    """botocore's error bases (the Cognito call); none when botocore is absent, as
    on a Keycloak-only host, where that call is never made."""
    try:
        from botocore.exceptions import BotoCoreError, ClientError
    except ImportError:
        return ()
    return (BotoCoreError, ClientError)


# What fetching the key can raise: this module's own errors, file and network access
# (OSError), a malformed answer (ValueError, KeyError), urllib3 and botocore.
FETCH_ERRORS: Tuple[Type[BaseException], ...] = (
    KeyFetchError, OSError, ValueError, KeyError, urllib3.exceptions.HTTPError,
    *_aws_errors(),
)


def read_env_file(path: str) -> Dict[str, str]:
    """KEY=VALUE lines (systemd EnvironmentFile rules for the simple case)."""
    out: Dict[str, str] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith(("#", ";")) or "=" not in line:
                continue
            key, value = line.split("=", 1)
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            out[key.strip()] = value
    return out


def _https(url: str, what: str) -> str:
    if not url.startswith("https://"):
        raise KeyFetchError(f"{what} must be an https:// URL")
    return url


def _pool(ca_file: Optional[str]) -> urllib3.PoolManager:
    """HTTPS only, certificate and hostname verified (the deploy CA for Vault)."""
    kwargs = {"ca_certs": ca_file} if ca_file else {}
    return urllib3.PoolManager(cert_reqs="CERT_REQUIRED", timeout=_TIMEOUT,
                               retries=False, **kwargs)


def _cert_pool(ca_file: Optional[str], cert_file: str, key_file: str) -> urllib3.PoolManager:
    """Like :func:`_pool`, presenting the Backend's Vault client certificate."""
    kwargs = {"ca_certs": ca_file} if ca_file else {}
    return urllib3.PoolManager(cert_reqs="CERT_REQUIRED", timeout=_TIMEOUT,
                               retries=False, cert_file=cert_file, key_file=key_file,
                               **kwargs)


def is_keycloak(env: Dict[str, str]) -> bool:
    return (env.get("IDP_PROVIDER") or "cognito").strip().lower() == "keycloak"


def _json(resp) -> dict:
    if resp.status != 200:
        raise KeyFetchError(f"HTTP {resp.status}")
    body = json.loads(resp.data.decode("utf-8") or "{}")
    if not isinstance(body, dict):
        raise KeyFetchError("response was not a JSON object")
    return body


def m2m_secret(env: Dict[str, str]) -> str:
    import boto3

    region = env.get("AWS_REGION") or "eu-central-1"
    client = boto3.client("cognito-idp", region_name=region)
    resp = client.describe_user_pool_client(UserPoolId=env["COGNITO_USER_POOL_ID"],
                                            ClientId=env["COGNITO_M2M_CLIENT_ID"])
    secret = (resp.get("UserPoolClient") or {}).get("ClientSecret") or ""
    if not secret:
        raise KeyFetchError("the M2M app client has no secret")
    return secret


def keycloak_m2m_secret(env: Dict[str, str]) -> str:
    """The Keycloak M2M client secret, via the Vault certificate login (memory only)."""
    addr = _https((env.get("VAULT_ADDR") or "").strip().rstrip("/"), "VAULT_ADDR")
    pool = _cert_pool(env.get("VAULT_CACERT") or None,
                      env.get("VAULT_CLIENT_CERT") or DEFAULT_CLIENT_CERT,
                      env.get("VAULT_CLIENT_KEY") or DEFAULT_CLIENT_KEY)
    login = pool.request("POST", f"{addr}/v1/auth/cert/login",
                         body=json.dumps({"name": env.get("VAULT_CERT_ROLE")
                                          or DEFAULT_CERT_ROLE}),
                         headers={"Content-Type": "application/json"})
    token = (_json(login).get("auth") or {}).get("client_token") or ""
    if not token:
        raise KeyFetchError("Vault certificate login returned no token")
    headers = {"X-Vault-Token": token}
    path = env.get("IDP_SECRETS_PATH") or DEFAULT_IDP_SECRETS_PATH
    try:
        body = _json(pool.request("GET", f"{addr}/v1/kv/data/{path}", headers=headers))
        data = (body.get("data") or {}).get("data") or {}
    finally:
        try:
            pool.request("POST", f"{addr}/v1/auth/token/revoke-self", headers=headers)
        except urllib3.exceptions.HTTPError:
            pass
    if data.get("m2m_client_id") != env.get("OIDC_M2M_CLIENT_ID"):
        raise KeyFetchError("Vault holds the secret of a different M2M client")
    secret = data.get("m2m_client_secret") or ""
    if not isinstance(secret, str) or not secret:
        raise KeyFetchError("Vault has no M2M client secret")
    return secret


def keycloak_token(env: Dict[str, str], secret: str) -> str:
    base = (env.get("OIDC_BACKCHANNEL_URL") or env.get("OIDC_ISSUER") or "").strip().rstrip("/")
    url = (env.get("OIDC_TOKEN_URL") or "").strip() or f"{base}/protocol/openid-connect/token"
    headers = urllib3.make_headers(basic_auth=f"{env['OIDC_M2M_CLIENT_ID']}:{secret}")
    resp = _pool(env.get("OIDC_CA_FILE") or None).request(
        "POST", _https(url, "OIDC_TOKEN_URL"),
        fields={"grant_type": "client_credentials", "scope": SCOPE},
        encode_multipart=False, headers=headers,
    )
    token = _json(resp).get("access_token") or ""
    if not token:
        raise KeyFetchError("Keycloak returned no access token")
    return token


def cognito_token(env: Dict[str, str], secret: str) -> str:
    domain = (env.get("COGNITO_DOMAIN") or "").strip().rstrip("/")
    if not domain.startswith("https://"):
        domain = f"https://{domain}"
    headers = urllib3.make_headers(basic_auth=f"{env['COGNITO_M2M_CLIENT_ID']}:{secret}")
    resp = _pool(None).request(
        "POST", _https(f"{domain}/oauth2/token", "COGNITO_DOMAIN"),
        fields={"grant_type": "client_credentials", "scope": SCOPE},
        encode_multipart=False, headers=headers,
    )
    token = _json(resp).get("access_token") or ""
    if not token:
        raise KeyFetchError("Cognito returned no access token")
    return token


def fetch_key(env: Dict[str, str], path: str) -> str:
    addr = _https((env.get("VAULT_ADDR") or "").strip().rstrip("/"), "VAULT_ADDR")
    pool = _pool(env.get("VAULT_CACERT") or None)
    if is_keycloak(env):
        jwt_value = keycloak_token(env, keycloak_m2m_secret(env))
    else:
        jwt_value = cognito_token(env, m2m_secret(env))
    login = pool.request("POST", f"{addr}/v1/auth/jwt/login",
                         body=json.dumps({"role": env.get("VAULT_ROLE") or DEFAULT_ROLE,
                                          "jwt": jwt_value}),
                         headers={"Content-Type": "application/json"})
    vault_token = (_json(login).get("auth") or {}).get("client_token") or ""
    if not vault_token:
        raise KeyFetchError("Vault login returned no token")
    headers = {"X-Vault-Token": vault_token}
    try:
        resp = pool.request("GET", f"{addr}/v1/kv/data/{path}", headers=headers)
        if resp.status == 404:
            raise KeyMissing(f"no key at kv/{path}")
        body = _json(resp)
        key = ((body.get("data") or {}).get("data") or {}).get("key") or ""
    finally:
        try:
            pool.request("POST", f"{addr}/v1/auth/token/revoke-self", headers=headers)
        except urllib3.exceptions.HTTPError:
            pass  # the token expires on its own within its short TTL
    if not isinstance(key, str) or not key:
        raise KeyFetchError(f"kv/{path} has no key")
    return key


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env-file", default="/etc/pii-firewall.env")
    parser.add_argument("path", help="KV path under kv/, e.g. pii-firewall/luks/backend")
    args = parser.parse_args(argv)
    if not _PATH_RE.match(args.path):
        print("luks_key: refusing an unexpected KV path", file=sys.stderr)
        return 2
    # The key is written only after fetch_key returned it. An error of a type not
    # listed in FETCH_ERRORS leaves stdout empty, names its type on stderr and exits
    # 1 without a traceback, so cryptsetup gets no key and the volume stays closed.
    step = "read env file"
    fetched = False
    try:
        try:
            env = read_env_file(args.env_file)
            step = "fetch key from Vault"
            key = fetch_key(env, args.path)
        except KeyMissing as exc:
            print(f"luks_key: {step} failed ({type(exc).__name__})", file=sys.stderr)
            return 3
        except FETCH_ERRORS as exc:
            print(f"luks_key: {step} failed ({type(exc).__name__})", file=sys.stderr)
            return 1
        fetched = True
    finally:
        if not fetched:
            error = sys.exc_info()[1]
            if error is not None and not isinstance(error, SystemExit):
                print(f"luks_key: {step} failed ({type(error).__name__})", file=sys.stderr)
                raise SystemExit(1)
    sys.stdout.write(key.strip())
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
