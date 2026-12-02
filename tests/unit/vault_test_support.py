# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""An in-process stand-in for the parts of HashiCorp Vault the Backend uses.

``FakeVaultServer`` is passed to ``VaultClient(session=...)`` in place of a
``requests.Session``: it implements ``request(method, url, ...)`` for

  POST auth/jwt/login            accepts one known JWT for one role
  POST auth/token/renew-self     extends the lease (``renew_lease``)
  GET/POST kv/data/<path>        KV v2 read / write with ``options.cas``
  GET kv/metadata/<path>/?list   key listing
  DELETE kv/metadata/<path>      destroy all versions

and records every request so tests can assert on paths, headers and TLS settings.
Failure switches (``fail_writes``, ``fail_reads``, ``revoke_all``) simulate an
outage or a revoked token. Nothing here opens a socket.
"""
from __future__ import annotations

import json as _json
import secrets
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlparse

ADDR = "https://10.0.2.200:8200"
ROLE = "pii-firewall-backend"


class FakeResponse:
    def __init__(self, status: int, body: Optional[dict] = None):
        self.status_code = status
        self._body = body

    def json(self):
        if self._body is None:
            raise ValueError("no body")
        return self._body


class FakeVaultServer:
    def __init__(self, *, jwt: Optional[str] = None, lease: int = 900,
                 renewable: bool = True, renew_lease: Optional[int] = None):
        self.jwt = jwt or ("eyJ" + secrets.token_urlsafe(40))
        self.lease = lease
        self.renewable = renewable
        self.renew_lease = lease if renew_lease is None else renew_lease
        self.tokens: set[str] = set()
        self.kv: Dict[str, dict] = {}
        self.requests: List[SimpleNamespace] = []
        self.logins = 0
        self.renewals = 0
        self.fail_writes = False
        self.fail_reads: set[str] = set()   # KV paths whose read answers 500
        self.unreachable = False

    # -- helpers ---------------------------------------------------------------
    def revoke_all(self) -> None:
        self.tokens.clear()

    def _issue(self) -> dict:
        token = "hvs." + secrets.token_urlsafe(24)
        self.tokens.add(token)
        return {"client_token": token, "lease_duration": self.lease,
                "renewable": self.renewable, "policies": ["pii-firewall-backend"]}

    # -- requests.Session surface ----------------------------------------------
    def request(self, method, url, headers=None, json=None, params=None, timeout=None,
                verify=None):
        headers = dict(headers or {})
        path = unquote(urlparse(url).path)
        self.requests.append(SimpleNamespace(method=method, url=url, path=path,
                                             headers=headers, json=json, params=params,
                                             timeout=timeout, verify=verify))
        if self.unreachable:
            import requests

            raise requests.ConnectionError("connection refused")
        assert path.startswith("/v1/"), path
        route = path[len("/v1/"):]
        if route == "auth/jwt/login":
            if (json or {}).get("role") != ROLE or (json or {}).get("jwt") != self.jwt:
                return FakeResponse(400, {"errors": ["error validating token"]})
            self.logins += 1
            return FakeResponse(200, {"auth": self._issue()})
        token = headers.get("X-Vault-Token")
        if token not in self.tokens:
            return FakeResponse(403, {"errors": ["permission denied"]})
        if route == "auth/token/renew-self":
            self.renewals += 1
            return FakeResponse(200, {"auth": {"client_token": token,
                                               "lease_duration": self.renew_lease,
                                               "renewable": self.renewable}})
        if route.startswith("kv/data/"):
            key = route[len("kv/data/"):]
            if method == "GET":
                if key in self.fail_reads:
                    return FakeResponse(500, {"errors": ["internal error"]})
                if key not in self.kv:
                    return FakeResponse(404, {"errors": []})
                return FakeResponse(200, {"data": {"data": dict(self.kv[key]),
                                                   "metadata": {"version": 1}}})
            if method == "POST":
                if self.fail_writes:
                    return FakeResponse(503, {"errors": ["Vault is sealed"]})
                cas = ((json or {}).get("options") or {}).get("cas")
                if cas == 0 and key in self.kv:
                    return FakeResponse(400, {"errors": [
                        "check-and-set parameter did not match the current version"]})
                self.kv[key] = dict((json or {}).get("data") or {})
                return FakeResponse(200, {"data": {"version": 1}})
        if route.startswith("kv/metadata/"):
            key = route[len("kv/metadata/"):]
            if method == "GET" and (params or {}).get("list") == "true":
                prefix = key.rstrip("/") + "/"
                names = sorted({k[len(prefix):].split("/")[0] + ("/" if "/" in k[len(prefix):] else "")
                                for k in self.kv if k.startswith(prefix)})
                if not names:
                    return FakeResponse(404, {"errors": []})
                return FakeResponse(200, {"data": {"keys": names}})
            if method == "DELETE":
                self.kv.pop(key, None)
                return FakeResponse(204)
        return FakeResponse(404, {"errors": [f"no handler for {method} {route}"]})

    # -- inspection ---------------------------------------------------------------
    def bodies(self) -> List[str]:
        return [_json.dumps(r.json) if r.json is not None else "" for r in self.requests]


class FakeClock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now


def make_client(server: FakeVaultServer, *, clock=None, ca_file="/etc/pii-firewall/tls/db-ca.crt",
                **kwargs: Any):
    from orchestrator.vault_client import VaultClient

    return VaultClient(addr=ADDR, ca_file=ca_file, jwt_source=lambda: server.jwt,
                       role=ROLE, session=server, clock=clock or FakeClock(), **kwargs)
