#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""PII Firewall - PostgreSQL connections with short-lived credentials from Vault.

The Backend holds no database password. HashiCorp Vault's database secrets engine
(``database/`` on the Vault host, PostgreSQL plugin) creates a PostgreSQL login role
on request: ``GET database/creds/piifw-app`` returns a username, a password and a lease
(``default_ttl`` 1 h, ``max_ttl`` 24 h, and never longer than the Vault token that
asked for it). The Backend reads it with its own Vault token (JWT login with the
IdP's M2M token, see ``orchestrator.vault_client``) and connects directly to
PostgreSQL on the Vault host with ``sslmode=verify-full`` and the deploy CA. Vault
drops the role when the lease ends.

Credential lifetime
-------------------
A connection URL is read once at start-up and ``psycopg_pool`` opens new connections
for the life of the process, so the credential is not in the URL. ``connect`` -
the hook ``psycopg_pool`` calls for every NEW connection - asks
:class:`VaultCredentials` for the current username and password. That object
re-reads ``database/creds/<role>`` once two thirds of the lease has passed, so new
connections always use a credential with time left; connections already open keep
working until the pool recycles them (``max_lifetime``). When a login is refused
(the lease was revoked early, for example when the Vault token that read it
expired), the credential is read again and the connection is retried once. On
shutdown :func:`revoke` revokes the current lease.

Usage
-----
    import db_connection

    db_connection.configure(vault_client)            # once, at start-up
    pool = ConnectionPool(url, min_size=1, max_size=8, open=False,
                          **db_connection.pool_kwargs(psycopg))
    # or, without a pool:
    conn = db_connection.connect(psycopg, url)

Configuration (environment variables)
-------------------------------------
  DB_CREDS_MOUNT   mount of the database secrets engine (default ``database``)
  DB_CREDS_ROLE    Vault role that creates the login role (default ``piifw-app``)
"""
from __future__ import annotations

import logging
import os
import threading
import time
import weakref
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Dict, Optional, Tuple, Type

if TYPE_CHECKING:
    from psycopg import Connection as _ConnectionBase
else:
    # At run time the driver's Connection class is the second base of the class
    # :func:`connection_class` builds; this mixin itself only needs ``object``.
    _ConnectionBase = object

logger = logging.getLogger("pii_firewall.db_connection")

DEFAULT_MOUNT = "database"
DEFAULT_ROLE = "piifw-app"
# Re-read the credential once this fraction of its lease has passed.
_REFRESH_FRACTION = 2.0 / 3.0
# A lease shorter than this is treated as this long for scheduling the refresh.
_MIN_LEASE_SECONDS = 60.0
# Pooled connections are closed and reopened after this many seconds, so an open
# connection never outlives the credential it logged in with by much.
POOL_MAX_LIFETIME = 600.0


class CredentialsUnavailable(RuntimeError):
    """Vault did not hand out a database credential (no client, unreachable, refused)."""


def driver_errors() -> Tuple[Type[BaseException], ...]:
    """``psycopg.Error`` when psycopg is installed, else nothing: without psycopg
    only the in-memory store backends run. The pool's errors (``PoolTimeout``,
    ``PoolClosed``, ``TooManyRequests``) are ``psycopg.OperationalError`` subclasses."""
    try:
        import psycopg
    except ImportError:
        return ()
    return (psycopg.Error,)


# What a store call (rulesdb, sessionsdb, vectordb) can raise: the PostgreSQL driver
# and its pool (psycopg.Error), the network (OSError), a missing driver or Vault
# database credential (RuntimeError, including CredentialsUnavailable), and row
# decoding (ValueError, including json.JSONDecodeError; TypeError; KeyError).
DB_ERRORS: Tuple[Type[BaseException], ...] = (
    *driver_errors(), OSError, RuntimeError, ValueError, TypeError, KeyError,
)

# What reading or revoking a Vault database credential can raise: the Vault client's
# own error (VaultError is a RuntimeError), the network (OSError, which includes
# requests' errors) and decoding the response (ValueError, TypeError, KeyError).
_VAULT_READ_ERRORS = (RuntimeError, OSError, ValueError, TypeError, KeyError)


class VaultCredentials:
    """The current PostgreSQL credential from Vault's database secrets engine.

    ``read`` is ``vault.read_database_credentials(mount, role)``; it returns
    ``{"username", "password", "lease_id", "lease_duration"}`` or raises. Thread-safe;
    one Vault read per refresh, however many threads ask.
    """

    def __init__(self, read: Callable[[], Dict[str, Any]],
                 revoke: Optional[Callable[[str], None]] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._read = read
        self._revoke = revoke
        self._clock = clock
        self._lock = threading.Lock()
        self._current: Optional[Tuple[str, str]] = None
        self._lease_id = ""
        self._refresh_at = 0.0

    def get(self) -> Tuple[str, str]:
        """``(username, password)`` with time left on its lease."""
        with self._lock:
            current = self._current
            if current is None or self._clock() >= self._refresh_at:
                current = self._fetch()
            return current

    def invalidate(self) -> None:
        """Forget the current credential; the next :meth:`get` reads a new one."""
        with self._lock:
            self._current = None

    def revoke(self) -> None:
        """Revoke the current lease (shutdown). A Vault error is logged, not raised."""
        with self._lock:
            lease, self._lease_id, self._current = self._lease_id, "", None
        if lease and self._revoke is not None:
            try:
                self._revoke(lease)
                logger.info("Revoked the database lease.")
            except _VAULT_READ_ERRORS as exc:  # the lease expires on its own
                logger.info("Could not revoke the database lease (%s); it "
                            "expires on its own.", type(exc).__name__)

    def _fetch(self) -> Tuple[str, str]:
        try:
            creds = self._read()
        except _VAULT_READ_ERRORS as exc:  # reported by type and Vault's own message
            raise CredentialsUnavailable(
                f"Vault did not issue a database credential ({type(exc).__name__}: {exc})"
            ) from exc
        user, password = creds.get("username"), creds.get("password")
        if not isinstance(user, str) or not isinstance(password, str) or not user:
            raise CredentialsUnavailable("Vault returned no database username/password.")
        try:
            lease = float(creds.get("lease_duration") or 0)
        except (TypeError, ValueError):
            lease = 0.0
        lease = max(lease, _MIN_LEASE_SECONDS)
        current = (user, password)
        self._current = current
        self._lease_id = str(creds.get("lease_id") or "")
        self._refresh_at = self._clock() + lease * _REFRESH_FRACTION
        logger.info("Database credential issued by Vault (lease %ds, refresh in %ds).",
                    int(lease), int(lease * _REFRESH_FRACTION))
        return current


_credentials: Optional[VaultCredentials] = None


def configure(vault: Any, *, mount: Optional[str] = None, role: Optional[str] = None,
              environ: Optional[Dict[str, str]] = None) -> Optional[VaultCredentials]:
    """Use ``vault`` (an ``orchestrator.vault_client.VaultClient``) for credentials.

    ``None`` clears the configuration (dev mode: the stores then use their in-memory
    backends, which never connect).
    """
    global _credentials
    env = os.environ if environ is None else environ
    if vault is None:
        _credentials = None
        return None
    mount = mount or (env.get("DB_CREDS_MOUNT") or "").strip() or DEFAULT_MOUNT
    role = role or (env.get("DB_CREDS_ROLE") or "").strip() or DEFAULT_ROLE
    _credentials = VaultCredentials(
        lambda: vault.read_database_credentials(mount, role),
        vault.revoke_lease,
    )
    return _credentials


def set_credentials(credentials: Optional[VaultCredentials]) -> None:
    """Replace the credential source (tests)."""
    global _credentials
    _credentials = credentials


def credentials() -> Optional[VaultCredentials]:
    return _credentials


def revoke() -> None:
    """Revoke the current lease, if any (called at shutdown)."""
    if _credentials is not None:
        _credentials.revoke()


def _is_auth_failure(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "password authentication failed" in text or (
        "role" in text and "does not exist" in text)


# One subclass per psycopg module object, built on first use: psycopg_pool compares
# connection classes by identity when it recycles connections. Keyed weakly on the
# driver object, so a short-lived fake driver in a test cannot alias another.
_connection_classes: "weakref.WeakKeyDictionary[Any, type]" = weakref.WeakKeyDictionary()


class _VaultCredentialLogin(_ConnectionBase):
    """Supplies the current Vault-issued username and password at connect time.

    Mixed in ahead of the driver's ``Connection`` by :func:`connection_class`, which
    also sets ``_operational_error`` to that driver's ``OperationalError``.
    """

    _operational_error: ClassVar[Type[BaseException]]

    @classmethod
    def connect(cls, conninfo: str = "", **kwargs: Any) -> Any:
        """Open a connection with the current Vault-issued user and password."""
        source = _credentials
        if source is None:
            raise CredentialsUnavailable(
                "no Vault client is configured for database credentials")
        user, password = source.get()
        try:
            return super().connect(conninfo, **{**kwargs, "user": user,
                                                 "password": password})
        except cls._operational_error as exc:
            if not _is_auth_failure(exc):
                raise
            logger.info("PostgreSQL refused the database credential; reading a "
                        "new one from Vault and retrying once.")
            source.invalidate()
            user, password = source.get()
            return super().connect(conninfo, **{**kwargs, "user": user,
                                                 "password": password})


def connection_class(psycopg: Any) -> type:
    """A ``psycopg.Connection`` subclass that logs in with the current Vault credential."""
    existing = _connection_classes.get(psycopg)
    if existing is not None:
        return existing
    # The driver is passed in (the real psycopg module, or a fake in tests), so the
    # subclass is built from it at run time.
    created = type("VaultCredentialConnection",
                   (_VaultCredentialLogin, psycopg.Connection),
                   {"__module__": __name__,
                    "__doc__": _VaultCredentialLogin.__doc__,
                    "_operational_error": psycopg.OperationalError})
    _connection_classes[psycopg] = created
    return created


def pool_kwargs(psycopg: Any) -> Dict[str, Any]:
    """Keyword arguments that make a ``ConnectionPool`` use Vault credentials.

    ``check`` tests each connection before the pool lends it out and replaces one that
    no longer works: when a Vault lease ends, Vault ends the sessions of the login it
    issued, and an idle pooled connection of that login would otherwise fail its next
    query (``AdminShutdown``)."""
    try:
        from psycopg_pool import ConnectionPool
    except ImportError:
        return {"connection_class": connection_class(psycopg),
                "max_lifetime": POOL_MAX_LIFETIME}
    return {"connection_class": connection_class(psycopg),
            "max_lifetime": POOL_MAX_LIFETIME,
            "check": ConnectionPool.check_connection}


def connect(psycopg: Any, url: str):
    """Open a single connection with the current Vault credential (no-pool path)."""
    return connection_class(psycopg).connect(url)
