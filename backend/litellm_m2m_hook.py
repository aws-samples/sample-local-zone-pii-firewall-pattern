#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""PII Firewall - LiteLLM pre-call hook that attaches a fresh M2M access token.

Why this file exists
--------------------
The VL host's auth middleware accepts only ``Authorization: Bearer <M2M token>``,
and a ``client_credentials`` access token expires about every hour. A header written
in ``litellm_config.yaml`` from ``os.environ/...`` is resolved once at proxy start, so
it would authenticate for the first hour only. The token therefore has to be set per
request.

LiteLLM's proxy calls ``async_pre_call_hook`` immediately before each upstream
request and uses whatever ``data`` the hook returns, which is the only place a
per-request credential can be injected without patching LiteLLM. The hook asks
``orchestrator.cognito_m2m`` for a token on every call; that module serves a
cached token until two minutes before expiry, so this costs one dict write per
request and one HTTP round-trip per hour.

Registration (see litellm_config.yaml)
--------------------------------------
    litellm_settings:
      callbacks: litellm_m2m_hook.proxy_handler_instance

Scope of use
------------
The deployed topology does NOT run the LiteLLM proxy: ``scripts/deploy.py`` points
``LITELLM_BASE_URL`` straight at the VL host's ``auth_middleware.py``, and
``orchestrator/litellm_client.py`` sets the ``Authorization`` header itself per
request. This hook is what keeps the proxy-based topology in
``litellm_config.yaml`` correct for an operator who does start it.

``litellm`` is imported defensively so this module can be imported (and unit
tested) on a host where the proxy is not installed.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, Optional

from orchestrator.cognito_m2m import SCOPE_INFERENCE, get_token_or_none

if TYPE_CHECKING:
    from litellm.integrations.custom_logger import CustomLogger as _HookBase
else:
    try:
        from litellm.integrations.custom_logger import CustomLogger as _HookBase

        _LITELLM_AVAILABLE = True
    except ImportError:  # the proxy is optional in this deployment
        _LITELLM_AVAILABLE = False

        class _HookBase:
            """Stand-in so the hook class is still importable and testable."""

LOG = logging.getLogger("pii_firewall.litellm_m2m_hook")

# Header the inference tier's auth_middleware.py reads. It accepts nothing else.
_AUTH_HEADER = "Authorization"


def inject_m2m_authorization(data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return ``data`` with a fresh ``Authorization: Bearer <token>`` header.

    Kept separate from the hook class so the behaviour is unit-testable without a
    LiteLLM install or an event loop. Existing ``extra_headers`` are preserved;
    only the Authorization entry is (re)written, because it is the one that goes
    stale.

    When no token can be minted the header is left absent rather than set to
    something invalid: the inference middleware then answers 302/401 and the
    failure is attributable to a missing credential, not a malformed one.
    """
    if data is None:
        data = {}
    token = get_token_or_none(SCOPE_INFERENCE)
    if not token:
        LOG.error(
            "No Cognito M2M token available; the upstream inference call will be "
            "rejected by auth_middleware.py."
        )
        return data

    headers = data.get("extra_headers")
    if not isinstance(headers, dict):
        headers = {}
    # Strip anything that could terminate a header line before it is set. The token
    # comes back over HTTP from Cognito, so it is treated as untrusted input here,
    # at the point of use, rather than trusted because of where it came from.
    safe_token = token.replace("\r", "").replace("\n", "").replace("\x00", "").strip()
    headers[_AUTH_HEADER] = f"Bearer {safe_token}"
    data["extra_headers"] = headers
    return data


class M2MAuthHook(_HookBase):
    """Attaches a current Cognito M2M token to every upstream LiteLLM call."""

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any = None,
        cache: Any = None,
        data: Optional[Dict[str, Any]] = None,
        call_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        return inject_m2m_authorization(data)


# The instance LiteLLM's `callbacks:` setting points at.
proxy_handler_instance = M2MAuthHook()
