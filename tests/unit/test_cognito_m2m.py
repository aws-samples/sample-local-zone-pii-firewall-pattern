# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Tests for backend/orchestrator/cognito_m2m.py and the scope contract.

Two things are checked here.

1. The token provider itself: the ``client_credentials`` request it sends, the
   per-scope cache, when it refetches, thread safety, and that every failure mode
   raises instead of returning something a receiver would reject. HTTP is mocked;
   no network and no AWS.

2. The SCOPE STRINGS, which are a literal contract between files that cannot
   import each other - the CloudFormation template declares them, deploy.py wires
   them, ``scripts/vault/vault-setup.sh`` binds the Vault JWT role to one of them,
   and ``auth_middleware.py`` is deployed standalone to hosts with no backend package
   on their PYTHONPATH, so each repeats the literal. A rename in one place would
   otherwise fail only on a live deploy, as a 302 from a host that looks healthy.
"""
from __future__ import annotations

import ast
import threading
from pathlib import Path

import pytest
import requests
import yaml

import auth_middleware
from throwaway import _throwaway_secret
from orchestrator import cognito_m2m


_REPO_ROOT = Path(__file__).resolve().parents[2]
_TEMPLATE = _REPO_ROOT / "infra" / "pii-firewall-stack.yaml"
_DEPLOY = _REPO_ROOT / "scripts" / "deploy.py"

# A throwaway client credential, minted at runtime (see throwaway.py).
CLIENT_CREDENTIAL = _throwaway_secret()
CLIENT_ID = "test-m2m-client"
DOMAIN = "pii-firewall-test.auth.eu-central-1.amazoncognito.com"
# The OAuth 2.0 token type and the endpoint a bare or scheme-qualified domain maps to.
BEARER = "Bearer"
POOL_ENDPOINT = "https://pool.example/oauth2/token"


class _Resp:
    """Minimal stand-in for a requests.Response."""

    def __init__(self, status_code=200, payload=None, raises=False):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self._raises = raises

    def json(self):
        if self._raises:
            raise ValueError("not json")
        return self._payload


def _provider(post_fn, **overrides):
    kwargs = dict(
        domain=DOMAIN,
        client_id=CLIENT_ID,
        client_secret=CLIENT_CREDENTIAL,
        timeout=5.0,
        refresh_margin=120.0,
        post_fn=post_fn,
    )
    kwargs.update(overrides)
    return cognito_m2m.CognitoM2MTokenProvider(**kwargs)


def _token_response(value="tok", expires_in=3600):
    return _Resp(200, {"access_token": value, "expires_in": expires_in,
                       "token_type": BEARER})


# --------------------------------------------------------------------------- #
# The request it sends
# --------------------------------------------------------------------------- #
def test_the_token_request_is_a_client_credentials_grant_with_basic_auth():
    calls = []

    def post(url, data=None, auth=None, headers=None, timeout=None):
        calls.append({"url": url, "data": data, "auth": auth,
                      "headers": headers, "timeout": timeout})
        return _token_response()

    provider = _provider(post)
    assert provider.token(cognito_m2m.SCOPE_INFERENCE) == "tok"

    call = calls[0]
    assert call["url"] == f"https://{DOMAIN}/oauth2/token"
    assert call["data"] == {
        "grant_type": "client_credentials",
        "scope": cognito_m2m.SCOPE_INFERENCE,
    }
    # HTTP Basic client authentication (RFC 6749 s2.3.1), never the body.
    assert call["auth"] == (CLIENT_ID, CLIENT_CREDENTIAL)
    assert "client_secret" not in (call["data"] or {})
    assert call["timeout"] == 5.0


def test_a_bare_domain_is_normalised_to_https():
    provider = _provider(lambda *a, **k: _token_response(), domain="pool.example")
    assert provider.token_url == POOL_ENDPOINT


def test_a_domain_with_a_scheme_and_trailing_slash_is_accepted():
    provider = _provider(lambda *a, **k: _token_response(),
                         domain="https://pool.example/")
    assert provider.token_url == POOL_ENDPOINT


# --------------------------------------------------------------------------- #
# Caching
# --------------------------------------------------------------------------- #
def test_a_cached_token_is_reused_without_a_second_request():
    calls = []

    def post(url, **kwargs):
        calls.append(url)
        return _token_response("cached-token")

    provider = _provider(post)
    first = provider.token(cognito_m2m.SCOPE_VAULT)
    second = provider.token(cognito_m2m.SCOPE_VAULT)
    assert first == second == "cached-token"
    assert len(calls) == 1, "a cached token must not trigger a second token request"


def test_each_scope_is_cached_separately():
    """Least privilege per hop: a db token must never be served for inference.

    One token carrying both scopes would satisfy both receivers, which is exactly
    why the provider must not do it - a token captured on the inference path would
    then also open a database connection.
    """
    issued = []

    def post(url, data=None, **kwargs):
        issued.append(data["scope"])
        return _token_response(f"token-for-{data['scope']}")

    provider = _provider(post)
    inference = provider.token(cognito_m2m.SCOPE_INFERENCE)
    db = provider.token(cognito_m2m.SCOPE_VAULT)
    assert inference == f"token-for-{cognito_m2m.SCOPE_INFERENCE}"
    assert db == f"token-for-{cognito_m2m.SCOPE_VAULT}"
    assert issued == [cognito_m2m.SCOPE_INFERENCE, cognito_m2m.SCOPE_VAULT]


def test_the_cache_deadline_sits_one_margin_before_expiry():
    """The margin is the point: a token must never be handed out near expiry.

    Checked on the deadline itself rather than by sleeping, so the test is exact
    and instant: a 3600s token with a 120s margin must stop being served after
    3480s.
    """
    import time as _time

    provider = _provider(lambda *a, **k: _token_response("tok", expires_in=3600),
                         refresh_margin=120.0)
    before = _time.monotonic()
    provider.token(cognito_m2m.SCOPE_VAULT)
    _, deadline = provider._cache[cognito_m2m.SCOPE_VAULT]
    assert 3480 - 2 <= deadline - before <= 3480 + 2


def test_a_token_past_its_refresh_deadline_is_refetched():
    calls = []

    def post(url, **kwargs):
        calls.append(1)
        return _token_response(f"tok-{len(calls)}")

    provider = _provider(post)
    assert provider.token(cognito_m2m.SCOPE_VAULT) == "tok-1"
    # Rewind the deadline into the past: the same thing the clock does after an
    # hour, without waiting an hour for it.
    token, _ = provider._cache[cognito_m2m.SCOPE_VAULT]
    provider._cache[cognito_m2m.SCOPE_VAULT] = (token, 0.0)
    assert provider.token(cognito_m2m.SCOPE_VAULT) == "tok-2"
    assert len(calls) == 2


def test_a_lifetime_shorter_than_the_margin_still_yields_a_usable_token():
    """The deadline must never land in the past, or the cache would thrash."""
    provider = _provider(lambda *a, **k: _token_response("short", expires_in=30),
                         refresh_margin=120.0)
    assert provider.token(cognito_m2m.SCOPE_VAULT) == "short"


def test_invalidate_forces_a_refetch():
    calls = []

    def post(url, **kwargs):
        calls.append(1)
        return _token_response(f"tok-{len(calls)}")

    provider = _provider(post)
    assert provider.token(cognito_m2m.SCOPE_VAULT) == "tok-1"
    provider.invalidate(cognito_m2m.SCOPE_VAULT)
    assert provider.token(cognito_m2m.SCOPE_VAULT) == "tok-2"
    # Invalidating one scope must not drop the others.
    provider.token(cognito_m2m.SCOPE_INFERENCE)
    before = len(calls)
    provider.invalidate(cognito_m2m.SCOPE_VAULT)
    provider.token(cognito_m2m.SCOPE_INFERENCE)
    assert len(calls) == before, "invalidating db also dropped the inference token"


def test_invalidate_all_clears_every_scope():
    calls = []

    def post(url, **kwargs):
        calls.append(1)
        return _token_response(f"tok-{len(calls)}")

    provider = _provider(post)
    provider.token(cognito_m2m.SCOPE_VAULT)
    provider.token(cognito_m2m.SCOPE_INFERENCE)
    provider.invalidate()
    provider.token(cognito_m2m.SCOPE_VAULT)
    provider.token(cognito_m2m.SCOPE_INFERENCE)
    assert len(calls) == 4


def test_concurrent_callers_make_exactly_one_token_request():
    """Thread safety, stated as the thing that would actually hurt.

    Without the lock, a pool of worker threads that all find an empty cache would
    each hit the token endpoint - a self-inflicted burst against Cognito on every
    expiry, and N tokens where one was needed.
    """
    calls = []
    start = threading.Event()

    def post(url, **kwargs):
        start.wait(2)  # hold the request open so the others pile up behind the lock
        calls.append(1)
        return _token_response("shared")

    provider = _provider(post)
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(provider.token(cognito_m2m.SCOPE_VAULT)))
        for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    start.set()
    for thread in threads:
        thread.join(5)

    assert results == ["shared"] * 8
    assert len(calls) == 1


# --------------------------------------------------------------------------- #
# Failure modes: every one must raise, never return a token-shaped nothing
# --------------------------------------------------------------------------- #
def test_an_unconfigured_provider_raises(monkeypatch):
    monkeypatch.delenv("COGNITO_M2M_CLIENT_SECRET", raising=False)
    monkeypatch.setattr(cognito_m2m.cognito_secrets, "get", lambda _client_id: None)
    provider = _provider(lambda *a, **k: _token_response(), client_secret=None)
    assert provider.configured is False
    with pytest.raises(cognito_m2m.M2MTokenError, match="not configured"):
        provider.token(cognito_m2m.SCOPE_VAULT)


def test_an_empty_scope_raises():
    with pytest.raises(cognito_m2m.M2MTokenError, match="scope is required"):
        _provider(lambda *a, **k: _token_response()).token("")


def test_a_transport_failure_raises():
    def post(url, **kwargs):
        raise requests.ConnectionError("no route to host")

    with pytest.raises(cognito_m2m.M2MTokenError, match="unreachable"):
        _provider(post).token(cognito_m2m.SCOPE_VAULT)


def test_a_refused_grant_raises_and_surfaces_the_error_code():
    provider = _provider(lambda *a, **k: _Resp(400, {"error": "invalid_client"}))
    with pytest.raises(cognito_m2m.M2MTokenError, match="invalid_client"):
        provider.token(cognito_m2m.SCOPE_VAULT)


def test_a_non_json_body_raises():
    provider = _provider(lambda *a, **k: _Resp(200, raises=True))
    with pytest.raises(cognito_m2m.M2MTokenError, match="not JSON"):
        provider.token(cognito_m2m.SCOPE_VAULT)


def test_a_response_without_an_access_token_raises():
    provider = _provider(lambda *a, **k: _Resp(200, {"expires_in": 3600}))
    with pytest.raises(cognito_m2m.M2MTokenError, match="no access_token"):
        provider.token(cognito_m2m.SCOPE_VAULT)


def test_a_failed_fetch_is_not_cached():
    """A failure must not poison the cache, or the next call fails for free."""
    outcomes = [_Resp(500, {}), _token_response("recovered")]

    def post(url, **kwargs):
        return outcomes.pop(0)

    provider = _provider(post)
    with pytest.raises(cognito_m2m.M2MTokenError):
        provider.token(cognito_m2m.SCOPE_VAULT)
    assert provider.token(cognito_m2m.SCOPE_VAULT) == "recovered"


def test_get_token_or_none_swallows_the_error():
    cognito_m2m.reset_provider(_provider(lambda *a, **k: _Resp(400, {"error": "nope"})))
    try:
        assert cognito_m2m.get_token_or_none(cognito_m2m.SCOPE_VAULT) is None
    finally:
        cognito_m2m.reset_provider(None)


def test_get_token_uses_the_process_wide_provider():
    cognito_m2m.reset_provider(_provider(lambda *a, **k: _token_response("default")))
    try:
        assert cognito_m2m.get_token(cognito_m2m.SCOPE_INFERENCE) == "default"
        assert cognito_m2m.configured() is True
    finally:
        cognito_m2m.reset_provider(None)


# --------------------------------------------------------------------------- #
# The client secret never appears in loggable output
# --------------------------------------------------------------------------- #
def test_redacted_provider_config_masks_the_client_secret():
    provider = _provider(lambda *a, **k: _token_response())
    rendered = str(provider.redacted())
    assert CLIENT_CREDENTIAL not in rendered
    for i in range(len(CLIENT_CREDENTIAL) - 2):
        assert CLIENT_CREDENTIAL[i:i + 3] not in rendered
    assert provider.redacted()["client_secret"] == f"*** (len={len(CLIENT_CREDENTIAL)})"


def test_redacted_provider_config_reports_an_unset_secret(monkeypatch):
    monkeypatch.delenv("COGNITO_M2M_CLIENT_SECRET", raising=False)
    monkeypatch.setattr(cognito_m2m.cognito_secrets, "get", lambda _client_id: None)
    provider = _provider(lambda *a, **k: _token_response(), client_secret=None)
    assert provider.redacted()["client_secret"] == "<unset>"


# --------------------------------------------------------------------------- #
# The scope contract across files that cannot import each other
# --------------------------------------------------------------------------- #
class _CfnLoader(yaml.SafeLoader):
    """SafeLoader that tolerates CloudFormation's short-form intrinsic tags."""


_CfnLoader.add_multi_constructor("!", lambda loader, suffix, node: None)


def _template() -> dict:
    loader = _CfnLoader(_TEMPLATE.read_text(encoding="utf-8"))
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()


def _deploy_constant(name: str) -> str:
    tree = ast.parse(_DEPLOY.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return node.value.value
    raise AssertionError(f"{name} is gone from deploy.py; update this test with it")


def test_the_template_declares_the_resource_server_and_its_two_scopes():
    resources = _template()["Resources"]
    server = resources["CognitoResourceServer"]
    assert server["Type"] == "AWS::Cognito::UserPoolResourceServer"
    assert server["Properties"]["Identifier"] == cognito_m2m.RESOURCE_SERVER
    names = {s["ScopeName"] for s in server["Properties"]["Scopes"]}
    # Vault: the Backend's login to HashiCorp Vault (which also issues its database
    # credentials).
    assert names == {"inference", "vault"}
    # Every declared scope must have a description; Cognito rejects one without.
    for scope in server["Properties"]["Scopes"]:
        assert scope.get("ScopeDescription")


def test_the_m2m_client_is_client_credentials_only_with_its_two_scopes():
    client = _template()["Resources"]["CognitoM2MClient"]
    props = client["Properties"]
    assert client["Type"] == "AWS::Cognito::UserPoolClient"
    # client_credentials has no user, so the secret IS the credential.
    assert props["GenerateSecret"] is True
    assert props["AllowedOAuthFlows"] == ["client_credentials"]
    assert props["AllowedOAuthFlowsUserPoolClient"] is True
    assert set(props["AllowedOAuthScopes"]) == {
        cognito_m2m.SCOPE_INFERENCE,
        cognito_m2m.SCOPE_VAULT,
    }
    # It must never be usable to sign a human in.
    assert "CallbackURLs" not in props
    assert "ExplicitAuthFlows" not in props
    # The scopes do not exist until the resource server does.
    assert client["DependsOn"] == "CognitoResourceServer"


def test_the_m2m_client_id_is_a_stack_output():
    outputs = _template()["Outputs"]
    assert "CognitoM2MClientId" in outputs
    # ...and the SECRET is not, because a stack output is readable by anyone who
    # can describe the stack.
    rendered = _TEMPLATE.read_text(encoding="utf-8")
    assert "CognitoM2MClientSecret" not in rendered


def test_every_file_agrees_on_the_scope_strings():
    """The literal contract. A rename in one file must break this, not a deploy."""
    assert cognito_m2m.SCOPE_INFERENCE == "pii-firewall/inference"
    assert cognito_m2m.SCOPE_VAULT == "pii-firewall/vault"
    assert not hasattr(cognito_m2m, "SCOPE_DB")
    # Deployed standalone to the inference hosts, so it repeats the literal rather
    # than importing it.
    assert auth_middleware.DEFAULT_M2M_SCOPE == cognito_m2m.SCOPE_INFERENCE
    assert _deploy_constant("INFERENCE_M2M_SCOPE") == cognito_m2m.SCOPE_INFERENCE
    assert _deploy_constant("VAULT_M2M_SCOPE") == cognito_m2m.SCOPE_VAULT
    setup = (_REPO_ROOT / "scripts" / "vault" / "vault-setup.sh").read_text(encoding="utf-8")
    assert 'VAULT_SCOPE="${VAULT_SCOPE:-pii-firewall/vault}"' in setup


def test_the_userdata_wires_the_m2m_client_id_to_both_tiers():
    """The id has to reach the hosts, or every service call 302s."""
    rendered = _TEMPLATE.read_text(encoding="utf-8")
    assert rendered.count("COGNITO_M2M_CLIENT_ID=${CognitoM2MClient}") == 2
    assert "COGNITO_M2M_SCOPE=pii-firewall/inference" in rendered
    # The SECRET must never be in UserData: it stays readable from instance
    # metadata for the life of the host.
    assert "COGNITO_M2M_CLIENT_SECRET=" not in rendered


def test_deploy_never_reads_a_client_secret_or_mints_a_token():
    """The deploy machine never touches Cognito client secrets or tokens.

    Reading the M2M secret and minting a token both happen on the Backend (app
    startup and scripts/backend-checks/), so deploy.py has no reason to call either
    API.
    """
    source = _DEPLOY.read_text(encoding="utf-8")
    for gone in ("describe_user_pool_client", "ClientSecret", "/oauth2/token",
                 "fetch_m2m_access_token", "client_credentials"):
        assert gone not in source, f"deploy.py references {gone!r} again"
