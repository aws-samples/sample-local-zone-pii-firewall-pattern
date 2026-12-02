# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""PII Firewall - HashiCorp Vault client for the Backend.

The Vault host (Local Zone private subnet, port 8200, TLS from the deploy CA)
holds what the Backend must never keep on its own disk:

  ``kv/pii-firewall/tokens/<session_id>/<TYPE>-<hash>``  token -> original value
  ``kv/pii-firewall/hmac``                                the tokenization key
  ``kv/pii-firewall/luks/backend``                        the data-volume key
                                                          (read at boot by
                                                          scripts/luks/, not here)
  ``database/creds/piifw-app``                            short-lived PostgreSQL
                                                          credentials (see
                                                          backend/db_connection.py)

Authentication
--------------
Vault's JWT auth method validates the Backend's Cognito machine-to-machine access
token (``client_credentials`` grant, scope ``pii-firewall/vault``) against the user
pool's JWKS and ``iss``; the role pins the M2M client id and that scope. So this
port, like every other internal port in the stack, accepts only IdP-issued
credentials, and the Backend stores no Vault credential at all.

The Vault token that login returns is short-lived (role ``token_ttl``, 15 minutes
by default, capped by ``token_max_ttl``). It is renewed with
``auth/token/renew-self`` once two thirds of its lease has passed and replaced by a
fresh login when it can no longer be renewed for at least ``min_ttl`` seconds, or
when Vault answers 403 (revoked, expired, or the role changed).

Errors
------
Every failure raises :class:`VaultError` with a message that names the operation
and the HTTP status, never a token, key or stored value. Callers decide what a
failure means: the token map fails closed (see ``orchestrator.token_vault``) and a
missing HMAC key stops the app from starting.

Configuration (environment variables)
-------------------------------------
  VAULT_ADDR      https://<vault private ip>:8200 (https only)
  VAULT_CACERT    CA bundle that signed the Vault listener certificate
                  (the per-deploy CA; /etc/pii-firewall/tls/db-ca.crt)
  VAULT_ROLE      JWT auth role (default pii-firewall-backend)
  VAULT_TIMEOUT   seconds per HTTP request (default 5)
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter

LOG = logging.getLogger("pii_firewall.vault_client")

DEFAULT_ROLE = "pii-firewall-backend"
DEFAULT_MOUNT = "kv"
_DEFAULT_TIMEOUT = 5.0
# Renew once this fraction of the lease has elapsed.
_RENEW_FRACTION = 2.0 / 3.0
# A renewal that leaves less than this many seconds is treated as "cannot renew".
_MIN_TTL = 60.0


class VaultError(RuntimeError):
    """Vault could not be reached, refused the request, or answered nonsense."""


def _vault_errors(resp: Any) -> str:
    """Vault's own error strings (``{"errors": [...]}``), which carry no secrets."""
    try:
        body = resp.json()
    except ValueError:
        return ""
    errors = body.get("errors") if isinstance(body, dict) else None
    if not isinstance(errors, list):
        return ""
    text = "; ".join(str(e) for e in errors)[:300]
    # Error text is written into log lines; keep it to one line.
    return "".join(ch for ch in text if ch not in "\r\n\x00")


class VaultClient:
    """Minimal Vault HTTP client: JWT login, token renewal, KV v2 read/create/list/destroy,
    database credentials and lease revocation.

    Thread-safe. ``jwt_source`` returns a currently-valid IdP access token for the
    Vault scope (normally ``cognito_m2m.get_token(SCOPE_VAULT)``).
    """

    def __init__(
        self,
        *,
        addr: str,
        ca_file: Optional[str],
        jwt_source: Callable[[], str],
        role: str = DEFAULT_ROLE,
        mount: str = DEFAULT_MOUNT,
        timeout: float = _DEFAULT_TIMEOUT,
        min_ttl: float = _MIN_TTL,
        session: Optional[requests.Session] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        addr = (addr or "").strip().rstrip("/")
        if not addr.startswith("https://"):
            # The token map carries raw PII; it never travels in clear text.
            raise VaultError("VAULT_ADDR must be an https:// URL.")
        self.addr = addr
        self.ca_file = ca_file or None
        self.role = role
        self.mount = mount.strip("/")
        self.timeout = timeout
        self.min_ttl = min_ttl
        self._jwt_source = jwt_source
        self._clock = clock
        if session is None:
            session = requests.Session()
            adapter = HTTPAdapter(pool_connections=4, pool_maxsize=16)
            session.mount("https://", adapter)
        self._session = session
        self._lock = threading.Lock()
        self._token: Optional[str] = None
        self._renewable = False
        self._renew_at = 0.0
        self._expires_at = 0.0

    # -- construction --------------------------------------------------------
    @classmethod
    def from_env(
        cls,
        environ: Optional[Mapping[str, str]] = None,
        *,
        jwt_source: Optional[Callable[[], str]] = None,
    ) -> Optional["VaultClient"]:
        """Build from the environment, or ``None`` when ``VAULT_ADDR`` is unset."""
        env = os.environ if environ is None else environ
        addr = (env.get("VAULT_ADDR") or "").strip()
        if not addr:
            return None
        if jwt_source is None:
            from orchestrator.cognito_m2m import SCOPE_VAULT, get_token

            def jwt_source() -> str:
                return get_token(SCOPE_VAULT)

        try:
            timeout = float(env.get("VAULT_TIMEOUT") or _DEFAULT_TIMEOUT)
        except ValueError:
            timeout = _DEFAULT_TIMEOUT
        return cls(
            addr=addr,
            ca_file=(env.get("VAULT_CACERT") or "").strip() or None,
            jwt_source=jwt_source,
            role=(env.get("VAULT_ROLE") or "").strip() or DEFAULT_ROLE,
            timeout=timeout,
        )

    def redacted(self) -> Dict[str, Any]:
        """Configuration for logging. Never includes the Vault token."""
        return {
            "addr": self.addr,
            "ca_file": self.ca_file or "<system>",
            "role": self.role,
            "mount": self.mount,
            "logged_in": self._token is not None,
        }

    # -- authentication ------------------------------------------------------
    def _http(self, method: str, path: str, *, token: Optional[str],
              json: Optional[dict] = None, params: Optional[dict] = None):
        headers = {"X-Vault-Request": "true"}
        if token:
            headers["X-Vault-Token"] = token
        try:
            return self._session.request(
                method,
                f"{self.addr}/v1/{path}",
                headers=headers,
                json=json,
                params=params,
                timeout=self.timeout,
                verify=self.ca_file if self.ca_file else True,
            )
        except (requests.RequestException, OSError) as exc:
            raise VaultError(f"Vault unreachable ({type(exc).__name__}).") from exc

    def _store_auth(self, auth: Any, what: str) -> str:
        """Keep the token ``auth`` carries and its timings; returns the token."""
        token = auth.get("client_token") if isinstance(auth, dict) else None
        if not isinstance(token, str):
            raise VaultError(f"Vault {what} response carried no client token.")
        try:
            lease = float(auth.get("lease_duration") or 0)
        except (TypeError, ValueError):
            lease = 0.0
        now = self._clock()
        self._token = token
        self._renewable = bool(auth.get("renewable")) and lease > 0
        if lease <= 0:
            # A non-expiring token is never issued by the role; treat it as short.
            lease = self.min_ttl
        self._expires_at = now + lease
        self._renew_at = now + lease * _RENEW_FRACTION
        return token

    def _login(self) -> str:
        """Log in with the IdP token; returns the new Vault token."""
        try:
            jwt_value = self._jwt_source()
        except (RuntimeError, OSError, ValueError) as exc:  # any IdP failure: no credential
            raise VaultError(f"no IdP token for Vault login ({type(exc).__name__}).") from exc
        if not jwt_value:
            raise VaultError("no IdP token for Vault login.")
        resp = self._http("POST", "auth/jwt/login", token=None,
                          json={"role": self.role, "jwt": jwt_value})
        if resp.status_code != 200:
            raise VaultError(
                f"Vault JWT login refused (HTTP {resp.status_code}"
                f"{': ' + _vault_errors(resp) if _vault_errors(resp) else ''})."
            )
        token = self._store_auth(_json(resp).get("auth"), "login")
        LOG.info("Logged in to Vault (role %s).", self.role)
        return token

    def _renew(self) -> Optional[str]:
        """Renew the current token and return it. None means "log in again instead"."""
        resp = self._http("POST", "auth/token/renew-self", token=self._token, json={})
        if resp.status_code != 200:
            LOG.info("Vault token renewal refused (HTTP %d); logging in again.",
                     resp.status_code)
            return None
        auth = _json(resp).get("auth")
        try:
            lease = float((auth or {}).get("lease_duration") or 0)
        except (TypeError, ValueError):
            lease = 0.0
        if lease < self.min_ttl:
            # At (or near) token_max_ttl: renewal no longer buys enough time.
            return None
        return self._store_auth(auth, "renewal")

    def _current_token(self) -> str:
        with self._lock:
            now = self._clock()
            token = self._token
            if token is not None and now < self._renew_at:
                return token
            if token is not None and self._renewable and now < self._expires_at - 1.0:
                try:
                    renewed = self._renew()
                except VaultError:
                    renewed = None
                if renewed is not None:
                    return renewed
            self._token = None
            return self._login()

    def invalidate(self) -> None:
        """Forget the current Vault token; the next call logs in again."""
        with self._lock:
            self._token = None

    def _authed(self, method: str, path: str, *, json: Optional[dict] = None,
                params: Optional[dict] = None):
        """One request with the current token; on 403 log in again and retry once."""
        resp = self._http(method, path, token=self._current_token(), json=json,
                          params=params)
        if resp.status_code == 403:
            self.invalidate()
            resp = self._http(method, path, token=self._current_token(), json=json,
                              params=params)
        return resp

    # -- KV v2 -----------------------------------------------------------------
    def _kv(self, kind: str, path: str) -> str:
        return f"{self.mount}/{kind}/{quote(path.strip('/'), safe='/-_.')}"

    def kv_read(self, path: str) -> Optional[Dict[str, Any]]:
        """The current data of a KV v2 secret, or ``None`` if it does not exist."""
        resp = self._authed("GET", self._kv("data", path))
        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            raise VaultError(f"Vault read failed (HTTP {resp.status_code}).")
        data = (_json(resp).get("data") or {}).get("data")
        if not isinstance(data, dict):
            raise VaultError("Vault read returned no data.")
        return data

    def kv_create(self, path: str, data: Dict[str, Any]) -> bool:
        """Create a secret only if it does not exist yet (``cas=0``).

        Returns True when written, False when it already existed. Never overwrites,
        so a deterministic token that is minted again adds no new version.
        """
        resp = self._authed("POST", self._kv("data", path),
                            json={"options": {"cas": 0}, "data": data})
        if resp.status_code in (200, 204):
            return True
        if resp.status_code == 400 and "check-and-set" in _vault_errors(resp):
            return False
        raise VaultError(
            f"Vault write failed (HTTP {resp.status_code}"
            f"{': ' + _vault_errors(resp) if _vault_errors(resp) else ''})."
        )

    def kv_list(self, path: str) -> List[str]:
        """Key names directly under ``path`` (empty when there are none)."""
        resp = self._authed("GET", self._kv("metadata", path) + "/",
                            params={"list": "true"})
        if resp.status_code == 404:
            return []
        if resp.status_code != 200:
            raise VaultError(f"Vault list failed (HTTP {resp.status_code}).")
        keys = (_json(resp).get("data") or {}).get("keys") or []
        return [k for k in keys if isinstance(k, str)]

    def kv_destroy(self, path: str) -> None:
        """Delete a secret and every version of it (``DELETE .../metadata/<path>``)."""
        resp = self._authed("DELETE", self._kv("metadata", path))
        if resp.status_code not in (200, 204, 404):
            raise VaultError(f"Vault delete failed (HTTP {resp.status_code}).")


    # -- database secrets engine ---------------------------------------------
    def read_database_credentials(self, mount: str, role: str) -> Dict[str, Any]:
        """A new PostgreSQL credential from ``<mount>/creds/<role>``.

        Returns ``{"username", "password", "lease_id", "lease_duration"}``. Vault
        creates the login role on this call and drops it when the lease ends. The
        values are never logged here.
        """
        path = f"{mount.strip('/')}/creds/{quote(role.strip('/'), safe='-_.')}"
        resp = self._authed("GET", path)
        if resp.status_code != 200:
            raise VaultError(
                f"Vault database credential request refused (HTTP {resp.status_code}"
                f"{': ' + _vault_errors(resp) if _vault_errors(resp) else ''})."
            )
        body = _json(resp)
        data = body.get("data")
        if not isinstance(data, dict):
            raise VaultError("Vault database credential response carried no data.")
        return {"username": data.get("username"), "password": data.get("password"),
                "lease_id": body.get("lease_id") or "",
                "lease_duration": body.get("lease_duration") or 0}

    def revoke_lease(self, lease_id: str) -> None:
        """Revoke one lease (``sys/leases/revoke``)."""
        resp = self._authed("PUT", "sys/leases/revoke", json={"lease_id": lease_id})
        if resp.status_code not in (200, 204):
            raise VaultError(f"Vault lease revoke refused (HTTP {resp.status_code}).")


def _json(resp: Any) -> Dict[str, Any]:
    try:
        body = resp.json()
    except ValueError as exc:
        raise VaultError("Vault response was not JSON.") from exc
    if not isinstance(body, dict):
        raise VaultError("Vault response was not a JSON object.")
    return body


# --------------------------------------------------------------------------- #
# Bootstrap read with a TLS client certificate (Keycloak mode only)
# --------------------------------------------------------------------------- #
DEFAULT_CERT_ROLE = "backend-bootstrap"


def cert_login_read(
    *,
    addr: str,
    ca_file: Optional[str],
    cert_file: str,
    key_file: str,
    path: str,
    role: str = DEFAULT_CERT_ROLE,
    mount: str = DEFAULT_MOUNT,
    timeout: float = _DEFAULT_TIMEOUT,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Log in with Vault's TLS certificate auth method, read one KV v2 secret, revoke.

    Used ONLY to break the Keycloak-mode bootstrap loop: the Backend's normal Vault
    login (:class:`VaultClient`) needs an M2M access token, the M2M token needs the
    M2M client secret, and in Keycloak mode that secret lives in Vault. The
    certificate login reads the IdP client secrets and nothing else (Vault policy
    ``pii-firewall-backend-bootstrap``); every other Vault call still uses the JWT
    login.

    The client key was generated on the Backend and never left it; the deploy CA
    signed its CSR (scripts/vault/client-cert.sh, scripts/vault/tls.sh).
    Vault additionally pins the certificate's CN and binds the login and the token to
    the Backend's own IP. The token lives for one request and is revoked at once.

    Returns the secret's data. Raises :class:`VaultError` on any failure; messages
    name the step and HTTP status, never a value.
    """
    addr = (addr or "").strip().rstrip("/")
    if not addr.startswith("https://"):
        raise VaultError("VAULT_ADDR must be an https:// URL.")
    if not (cert_file and key_file):
        raise VaultError("no Vault client certificate configured "
                         "(VAULT_CLIENT_CERT / VAULT_CLIENT_KEY).")
    http = session or requests.Session()
    verify: Any = ca_file if ca_file else True
    base = f"{addr}/v1"

    def _call(method: str, url: str, **kwargs):
        try:
            return http.request(method, url, timeout=timeout, verify=verify, **kwargs)
        except (requests.RequestException, OSError) as exc:
            raise VaultError(f"Vault unreachable ({type(exc).__name__}).") from exc

    resp = _call("POST", f"{base}/auth/cert/login", json={"name": role},
                 cert=(cert_file, key_file), headers={"X-Vault-Request": "true"})
    if resp.status_code != 200:
        raise VaultError(
            f"Vault certificate login refused (HTTP {resp.status_code}"
            f"{': ' + _vault_errors(resp) if _vault_errors(resp) else ''})."
        )
    auth = _json(resp).get("auth")
    token = auth.get("client_token") if isinstance(auth, dict) else None
    if not isinstance(token, str) or not token:
        raise VaultError("Vault certificate login returned no client token.")
    headers = {"X-Vault-Request": "true", "X-Vault-Token": token}
    try:
        kv_path = f"{mount.strip('/')}/data/{quote(path.strip('/'), safe='/-_.')}"
        read = _call("GET", f"{base}/{kv_path}", headers=headers)
        if read.status_code != 200:
            raise VaultError(f"Vault read of the IdP client secrets failed "
                             f"(HTTP {read.status_code}).")
        data = (_json(read).get("data") or {}).get("data")
        if not isinstance(data, dict):
            raise VaultError("Vault read of the IdP client secrets returned no data.")
        return data
    finally:
        try:
            http.request("POST", f"{base}/auth/token/revoke-self", headers=headers,
                         timeout=timeout, verify=verify)
        except (requests.RequestException, OSError):
            LOG.info("Could not revoke the bootstrap Vault token; it expires on its own.")
