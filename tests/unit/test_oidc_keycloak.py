# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""One OIDC code path, two identity providers.

Real RS256 tokens (cognito_test_support's key pair) shaped like Keycloak's are run
through every verifier - the Backend's authenticator and admin check and the
inference auth middleware - with only the JWKS fetch faked. The Cognito behaviour is
covered by its own tests; here we also pin that a Cognito environment resolves to the
Cognito endpoints.

Also covered: the Keycloak-mode startup secrets (Vault certificate login), the M2M
provider against a private token endpoint with the deploy CA, and the logout URL.
"""
from __future__ import annotations

import importlib.util
import json
import secrets
import time
from types import SimpleNamespace

import pytest

from fastapi.testclient import TestClient

import auth_middleware as mw
import orchestrator.app as app_module
from cognito_test_support import FakeJwksClient, sign_token
from deploy_test_support import REPO_ROOT
from orchestrator import cognito_m2m, cognito_secrets, idp_secrets, vault_client
from orchestrator.oidc_config import OidcConfig, OidcConfigError, configured
from rulesdb.client import RulesDBClient


PUBLIC = "https://pii-fw-alb-dev-1.eu-central-1.elb.amazonaws.com/auth"
ISSUER = f"{PUBLIC}/realms/pii-firewall"
BACKCHANNEL = "https://10.0.2.50:8443/auth/realms/pii-firewall"
WEB = "pii-firewall-web"
M2M = "pii-firewall-m2m"

# Token-shaped values minted at runtime (no credential literals in tests).
_KC_ACCESS = "eyJ" + secrets.token_urlsafe(12)
_VAULT_BOOT = "hvs." + secrets.token_urlsafe(12)
_VAULT_JWT = "hvs." + secrets.token_urlsafe(12)

KEYCLOAK_ENV = {
    "IDP_PROVIDER": "keycloak",
    "OIDC_ISSUER": ISSUER,
    "OIDC_BACKCHANNEL_URL": BACKCHANNEL,
    "OIDC_CA_FILE": "/etc/pii-firewall/tls/db-ca.crt",
    "OIDC_CLIENT_ID": WEB,
    "OIDC_M2M_CLIENT_ID": M2M,
    "VAULT_ADDR": "https://10.0.2.101:8200",
    "VAULT_CACERT": "/etc/pii-firewall/tls/db-ca.crt",
}


def kc_user(groups=("pii-firewall-admins",), *, issuer=ISSUER, azp=WEB, expires_in=3600,
            typ="Bearer"):
    now = int(time.time())
    return {"iss": issuer, "sub": "9c1b-user", "typ": typ, "azp": azp, "aud": "account",
            "preferred_username": "testuser@pii-firewall.local",
            "email": "testuser@pii-firewall.local", "groups": list(groups),
            "scope": "openid email profile", "iat": now, "exp": now + expires_in}


def kc_m2m(scope, *, issuer=ISSUER, azp=M2M, typ="Bearer", aud=("pii-firewall-vault",)):
    now = int(time.time())
    return {"iss": issuer, "sub": "service-account-uuid", "typ": typ, "azp": azp,
            "client_id": azp, "aud": list(aud), "scope": scope,
            "iat": now, "exp": now + 3600}


# What marks an access token: (claim, value) per provider.
_COGNITO_ACCESS = ("token_use", "access")
_KEYCLOAK_ACCESS = ("typ", "Bearer")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def test_a_cognito_environment_resolves_to_the_old_endpoints():
    host = "p.auth.eu-central-1.amazoncognito.com"
    env = {"COGNITO_USER_POOL_ID": "eu-central-1_Pool1", "COGNITO_CLIENT_ID": "web1",
           "COGNITO_DOMAIN": host, "COGNITO_M2M_CLIENT_ID": "m2m1",
           "AWS_REGION": "eu-central-1"}
    cfg = OidcConfig.from_env(env)
    assert cfg.provider == "cognito" and cfg.is_cognito and cfg.configured
    assert cfg.issuer == "https://cognito-idp.eu-central-1.amazonaws.com/eu-central-1_Pool1"
    assert cfg.jwks_url == f"{cfg.issuer}/.well-known/jwks.json"
    assert cfg.authorize_url == f"https://{host}/oauth2/authorize"
    assert cfg.token_url == f"https://{host}/oauth2/token"
    assert (cfg.groups_claim, cfg.client_id_claim) == ("cognito:groups", "client_id")
    assert (cfg.token_type_claim, cfg.token_type_value) == _COGNITO_ACCESS
    assert cfg.ca_file is None


def test_keycloak_uses_the_public_issuer_and_the_private_backchannel():
    cfg = OidcConfig.from_env(KEYCLOAK_ENV)
    assert not cfg.is_cognito and cfg.configured
    assert cfg.issuer == ISSUER
    assert cfg.jwks_url == f"{BACKCHANNEL}/protocol/openid-connect/certs"
    assert cfg.token_url == f"{BACKCHANNEL}/protocol/openid-connect/token"
    assert cfg.authorize_url == f"{ISSUER}/protocol/openid-connect/auth"
    assert cfg.logout_url == f"{ISSUER}/protocol/openid-connect/logout"
    assert (cfg.groups_claim, cfg.client_id_claim) == ("groups", "azp")
    assert (cfg.token_type_claim, cfg.token_type_value) == _KEYCLOAK_ACCESS


def test_claim_names_are_configuration_not_code():
    cfg = OidcConfig.from_env({**KEYCLOAK_ENV, "OIDC_GROUPS_CLAIM": "roles"})
    assert cfg.groups_claim == "roles"


def test_an_unknown_provider_or_a_half_configured_keycloak_never_means_dev_mode():
    with pytest.raises(OidcConfigError):
        OidcConfig.from_env({"IDP_PROVIDER": "okta"})
    assert configured({"IDP_PROVIDER": "okta"}) is True
    assert configured({"IDP_PROVIDER": "keycloak"}) is True
    assert configured({}) is False
    # ...and the app then refuses to start instead of serving unauthenticated.
    with pytest.raises(app_module.StartupConfigError):
        app_module.load_startup_secrets({"IDP_PROVIDER": "keycloak"})
    with pytest.raises(app_module.StartupConfigError, match="identity provider"):
        app_module.load_startup_secrets({"IDP_PROVIDER": "okta"})


# --------------------------------------------------------------------------- #
# Backend: authenticator, admin check, logout
# --------------------------------------------------------------------------- #
def _kc_authenticator():
    cfg = OidcConfig.from_env(KEYCLOAK_ENV)
    auth = app_module.CognitoAuthenticator(
        region="eu-central-1", user_pool_id="", client_id=cfg.client_id, domain="",
        redirect_uri="https://alb.example/oauth2/idpresponse", issuer=cfg.issuer,
        jwks_url=cfg.jwks_url, authorize_url=cfg.authorize_url, token_url=cfg.token_url,
        client_id_claim=cfg.client_id_claim)
    auth._jwks_client = FakeJwksClient()
    return auth


def test_a_keycloak_user_token_is_accepted():
    claims = _kc_authenticator().authenticate(
        authorization=f"Bearer {sign_token(kc_user())}", oidc_data=None)
    assert claims["azp"] == WEB and claims["groups"] == ["pii-firewall-admins"]


@pytest.mark.parametrize("bad", [
    {"issuer": "https://cognito-idp.eu-central-1.amazonaws.com/eu-central-1_X"},
    {"issuer": "https://10.0.2.50:8443/auth/realms/pii-firewall"},  # private, not iss
    {"azp": M2M},                       # another client's token
    {"expires_in": -120},
])
def test_wrong_issuer_audience_or_expiry_is_refused(bad):
    with pytest.raises(app_module.AuthError):
        _kc_authenticator().authenticate(
            authorization=f"Bearer {sign_token(kc_user(**bad))}", oidc_data=None)


def test_the_login_redirect_goes_to_the_keycloak_realm():
    url = _kc_authenticator().login_url(state="s1")
    assert url.startswith(f"{ISSUER}/protocol/openid-connect/auth?")
    assert f"client_id={WEB}" in url and "state=s1" in url


@pytest.fixture
def kc_app(monkeypatch):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", _kc_authenticator())
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module.settings, "admin_group", "pii-firewall-admins")
    monkeypatch.setattr(app_module.settings, "groups_claim", "groups")
    rules = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", rules)
    monkeypatch.setattr(app_module, "layer1_rules",
                        app_module.Layer1RuleEngine(rules.load_layer1_rules))
    return TestClient(app_module.app, follow_redirects=False)


def test_keycloak_groups_claim_makes_an_admin(kc_app):
    headers = {"Authorization": f"Bearer {sign_token(kc_user())}"}
    assert kc_app.get("/admin/policies", headers=headers).status_code == 200


def test_a_keycloak_user_outside_the_group_gets_403(kc_app):
    headers = {"Authorization": f"Bearer {sign_token(kc_user(groups=['readers']))}"}
    assert kc_app.get("/admin/policies", headers=headers).status_code == 403
    # A Cognito-style claim name carries no weight in keycloak mode.
    token = sign_token({**kc_user(groups=[]), "cognito:groups": ["pii-firewall-admins"]})
    assert kc_app.get("/admin/policies",
                      headers={"Authorization": f"Bearer {token}"}).status_code == 403


@pytest.mark.parametrize("bad", [{"issuer": "https://evil.example/auth/realms/pii-firewall"},
                                 {"azp": "someone-else"}, {"expires_in": -120}])
def test_an_invalid_keycloak_token_is_sent_to_the_login(kc_app, bad):
    resp = kc_app.get("/admin/policies",
                      headers={"Authorization": f"Bearer {sign_token(kc_user(**bad))}"})
    # The app's contract for "unauthenticated": a 302 to the IdP login, never data.
    assert resp.status_code == 302
    assert resp.headers["location"].startswith(f"{ISSUER}/protocol/openid-connect/auth?")


def test_the_keycloak_logout_url(monkeypatch):
    oidc = OidcConfig.from_env(KEYCLOAK_ENV)
    monkeypatch.setattr(app_module.settings, "oidc", oidc)
    monkeypatch.setattr(app_module.settings, "cognito_redirect_uri",
                        "https://alb.example/oauth2/idpresponse")
    url = app_module._cognito_logout_url()
    assert url.startswith(f"{ISSUER}/protocol/openid-connect/logout?")
    assert f"client_id={WEB}" in url
    assert "post_logout_redirect_uri=https%3A%2F%2Falb.example%2F" in url


def test_build_authenticator_follows_the_configured_issuer(tmp_path):
    import certifi

    oidc = OidcConfig.from_env({**KEYCLOAK_ENV, "OIDC_CA_FILE": certifi.where()})
    # The real Settings, with the configured IdP swapped (the client secret is
    # irrelevant to building the verifier).
    s = SimpleNamespace(**{**app_module.settings.__dict__, "oidc": oidc})
    auth = app_module._build_authenticator(s)
    assert auth.issuer == ISSUER and auth.client_id_claim == "azp"
    assert auth.token_url == f"{BACKCHANNEL}/protocol/openid-connect/token"
    assert auth.ca_file == certifi.where()
    missing = SimpleNamespace(**{**s.__dict__, "oidc": OidcConfig.from_env(
        {**KEYCLOAK_ENV, "OIDC_CA_FILE": str(tmp_path / "absent.crt")})})
    with pytest.raises(app_module.StartupConfigError, match="OIDC_CA_FILE"):
        app_module._build_authenticator(missing)


# --------------------------------------------------------------------------- #
# M2M provider against Keycloak's private token endpoint
# --------------------------------------------------------------------------- #
def test_the_m2m_provider_uses_the_backchannel_and_the_deploy_ca(monkeypatch):
    for k, v in KEYCLOAK_ENV.items():
        monkeypatch.setenv(k, v)
    for k in ("COGNITO_DOMAIN", "COGNITO_M2M_CLIENT_ID"):
        monkeypatch.delenv(k, raising=False)
    credential = secrets.token_urlsafe(24)
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return SimpleNamespace(status_code=200,
                               json=lambda: {"access_token": _KC_ACCESS, "expires_in": 300})

    provider = cognito_m2m.OidcM2MTokenProvider(client_secret=credential, post_fn=post)
    assert provider.token(cognito_m2m.SCOPE_VAULT) == _KC_ACCESS
    url, kwargs = calls[0]
    assert url == f"{BACKCHANNEL}/protocol/openid-connect/token"
    assert kwargs["verify"] == KEYCLOAK_ENV["OIDC_CA_FILE"]
    assert kwargs["auth"] == (M2M, credential)
    assert kwargs["data"] == {"grant_type": "client_credentials",
                              "scope": "pii-firewall/vault"}
    assert cognito_m2m.CognitoM2MTokenProvider is cognito_m2m.OidcM2MTokenProvider


# --------------------------------------------------------------------------- #
# Startup secrets in keycloak mode (the bootstrap loop)
# --------------------------------------------------------------------------- #
def _vault_data(user=WEB, m2m=M2M, m2m_value=None):
    values = (secrets.token_urlsafe(32),
              secrets.token_urlsafe(32) if m2m_value is None else m2m_value)
    return dict(zip(("user_client_id", "m2m_client_id"), (user, m2m)),
                **dict(zip(idp_secrets.CLIENT_FIELDS[0][1:] + idp_secrets.CLIENT_FIELDS[1][1:],
                           values)))


def test_keycloak_secrets_come_from_the_vault_certificate_login():
    data = _vault_data()
    seen = {}

    def reader(**kwargs):
        seen.update(kwargs)
        return data

    try:
        found = idp_secrets.load(KEYCLOAK_ENV, vault_reader=reader)
        user_field, m2m_field = (f[1] for f in idp_secrets.CLIENT_FIELDS)
        assert found == {WEB: data[user_field], M2M: data[m2m_field]}
        assert cognito_secrets.get(M2M) == data[m2m_field]
    finally:
        cognito_secrets.reset()
    assert seen["role"] == "backend-bootstrap"
    assert seen["path"] == "pii-firewall/idp/clients"
    assert seen["cert_file"] == "/etc/pii-firewall/tls/vault-client.crt"
    assert seen["key_file"] == "/etc/pii-firewall/tls/vault-client.key"


@pytest.mark.parametrize("data, match", [
    (_vault_data(m2m="another-client"), "configured for"),
    (_vault_data(m2m_value=""), "no m2m_client_secret"),
])
def test_a_mismatched_or_missing_secret_stops_the_backend(data, match):
    with pytest.raises(idp_secrets.IdpSecretError, match=match):
        idp_secrets.load(KEYCLOAK_ENV, vault_reader=lambda **k: data)
    assert cognito_secrets.get(M2M) is None


def test_a_vault_failure_is_a_startup_error(monkeypatch):
    def reader(**kwargs):
        raise vault_client.VaultError("Vault certificate login refused (HTTP 403).")

    with pytest.raises(idp_secrets.IdpSecretError, match="HTTP 403"):
        idp_secrets.load(KEYCLOAK_ENV, vault_reader=reader)
    monkeypatch.setattr(idp_secrets, "cert_login_read", reader)
    with pytest.raises(app_module.StartupConfigError, match="Keycloak client secrets"):
        app_module.load_startup_secrets(dict(KEYCLOAK_ENV))


def test_cognito_mode_still_uses_describe_user_pool_client(monkeypatch):
    calls = []
    monkeypatch.setattr(cognito_secrets, "load_from_env",
                        lambda env=None, client=None: calls.append(env) or {})
    idp_secrets.load({"COGNITO_USER_POOL_ID": "eu-central-1_P", "COGNITO_CLIENT_ID": "a",
                      "COGNITO_DOMAIN": "d"})
    assert len(calls) == 1


class _Session:
    def __init__(self, login_status=200, read_status=200, data=None):
        self.calls = []
        self.login_status, self.read_status, self.data = login_status, read_status, data

    def request(self, method, url, **kwargs):
        self.calls.append(SimpleNamespace(method=method, url=url, **kwargs))
        if url.endswith("/auth/cert/login"):
            return _Resp(self.login_status, {"auth": {"client_token": _VAULT_BOOT}})
        if "/kv/data/" in url:
            return _Resp(self.read_status, {"data": {"data": self.data}})
        return _Resp(204, {})


class _Resp:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


def test_cert_login_read_presents_the_client_cert_reads_one_path_and_revokes():
    data = _vault_data()
    session = _Session(data=data)
    got = vault_client.cert_login_read(
        addr="https://10.0.2.101:8200", ca_file="/ca.crt", cert_file="/c.crt",
        key_file="/c.key", path="pii-firewall/idp/clients", session=session)
    assert got == data
    login, read, revoke = session.calls
    assert login.cert == ("/c.crt", "/c.key") and login.json == {"name": "backend-bootstrap"}
    assert login.verify == "/ca.crt"
    assert read.url == "https://10.0.2.101:8200/v1/kv/data/pii-firewall/idp/clients"
    assert read.headers["X-Vault-Token"] == _VAULT_BOOT
    assert revoke.url.endswith("/v1/auth/token/revoke-self")


@pytest.mark.parametrize("session, match", [
    (_Session(login_status=403), "certificate login refused"),
    (_Session(read_status=403), "HTTP 403"),
])
def test_cert_login_read_failures_name_the_step_not_a_value(session, match):
    with pytest.raises(vault_client.VaultError, match=match):
        vault_client.cert_login_read(addr="https://v:8200", ca_file=None, cert_file="/c",
                                     key_file="/k", path="p", session=session)
    if session.read_status == 403:
        assert session.calls[-1].url.endswith("/revoke-self")


def test_cert_login_read_refuses_plain_http_and_a_missing_certificate():
    with pytest.raises(vault_client.VaultError, match="https"):
        vault_client.cert_login_read(addr="http://v:8200", ca_file=None, cert_file="/c",
                                     key_file="/k", path="p")
    with pytest.raises(vault_client.VaultError, match="client certificate"):
        vault_client.cert_login_read(addr="https://v:8200", ca_file=None, cert_file="",
                                     key_file="", path="p")


# --------------------------------------------------------------------------- #
# Inference auth middleware, configured for Keycloak
# --------------------------------------------------------------------------- #
_HOST_ENV = dict([
    ("OIDC_ISSUER", ISSUER),
    ("OIDC_JWKS_URL", f"{BACKCHANNEL}/protocol/openid-connect/certs"),
    ("OIDC_AUTHORIZE_URL", f"{ISSUER}/protocol/openid-connect/auth"),
    ("OIDC_CLIENT_ID", WEB),
    ("OIDC_M2M_CLIENT_ID", M2M),
    ("OIDC_CLIENT_ID_CLAIM", "azp"),
    ("OIDC_TOKEN_TYPE_CLAIM", _KEYCLOAK_ACCESS[0]),
    ("OIDC_TOKEN_TYPE_VALUE", _KEYCLOAK_ACCESS[1]),
])


@pytest.fixture
def host_env(monkeypatch):
    for name in ("COGNITO_REGION", "COGNITO_USER_POOL_ID", "COGNITO_CLIENT_ID",
                 "COGNITO_DOMAIN", "COGNITO_M2M_CLIENT_ID", "OIDC_CA_FILE"):
        monkeypatch.delenv(name, raising=False)
    for k, v in _HOST_ENV.items():
        monkeypatch.setenv(k, v)


def _mw_validator():
    cfg = mw.Config()
    validator = mw.CognitoValidator(cfg)
    validator._jwks = FakeJwksClient()
    return cfg, validator


def test_the_middleware_verifies_against_the_keycloak_issuer(host_env):
    cfg, v = _mw_validator()
    assert cfg.jwt_enabled and cfg.issuer == ISSUER
    assert cfg.jwks_url == _HOST_ENV["OIDC_JWKS_URL"]
    assert cfg.login_url().startswith(f"{ISSUER}/protocol/openid-connect/auth?")
    assert v.is_valid(sign_token(kc_m2m("pii-firewall/inference")))
    assert v.is_valid(sign_token(kc_user()))  # the browser path


@pytest.mark.parametrize("claims", [
    kc_m2m("pii-firewall/vault"),                               # wrong scope
    kc_m2m("pii-firewall/inference", azp="someone-else"),       # wrong client
    kc_m2m("pii-firewall/inference", typ="ID"),                 # an ID token
    kc_m2m("pii-firewall/inference", issuer="https://x/auth/realms/pii-firewall"),
    {**kc_m2m("pii-firewall/inference"), "exp": int(time.time()) - 300},
])
def test_the_middleware_refuses_other_keycloak_tokens(host_env, claims):
    _, v = _mw_validator()
    assert v.is_valid(sign_token(claims)) is False


# --------------------------------------------------------------------------- #
# The Backend's boot-time LUKS key helper in keycloak mode
# --------------------------------------------------------------------------- #
def test_luks_key_helper_uses_the_cert_login_then_a_keycloak_token(monkeypatch, tmp_path, capsys):
    spec = importlib.util.spec_from_file_location(
        "pii_fw_luks_key_kc", REPO_ROOT / "scripts" / "luks" / "luks_key.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    env_file = tmp_path / "pii-firewall.env"
    env_file.write_text("\n".join(f"{k}={v}" for k, v in KEYCLOAK_ENV.items()) + "\n")
    key = secrets.token_urlsafe(66)
    m2m_value = secrets.token_urlsafe(24)
    calls = []

    class Pool:
        def __init__(self, label):
            self.label = label

        def request(self, method, url, **kwargs):
            calls.append((self.label, method, url, kwargs))
            if url.endswith("/v1/auth/cert/login"):
                body = {"auth": {"client_token": _VAULT_BOOT}}
            elif url.endswith("/kv/data/pii-firewall/idp/clients"):
                body = {"data": {"data": dict(zip(idp_secrets.CLIENT_FIELDS[1],
                                                  (M2M, m2m_value)))}}
            elif url.endswith("/protocol/openid-connect/token"):
                body = {"access_token": _KC_ACCESS}
            elif url.endswith("/v1/auth/jwt/login"):
                body = {"auth": {"client_token": _VAULT_JWT}}
            elif "/v1/kv/data/pii-firewall/luks/" in url:
                body = {"data": {"data": {"key": key}}}
            else:
                body = {}
            return SimpleNamespace(status=200, data=json.dumps(body).encode())

    monkeypatch.setattr(helper, "_pool", lambda ca: Pool(f"pool:{ca}"))
    monkeypatch.setattr(helper, "_cert_pool", lambda ca, c, k: Pool(f"cert:{c}"))
    assert helper.main(["--env-file", str(env_file), "pii-firewall/luks/backend"]) == 0
    assert capsys.readouterr().out == key
    labels = [(label, url.rsplit("/v1/", 1)[-1] if "/v1/" in url else url)
              for label, _, url, _ in calls]
    assert labels[0] == ("cert:/etc/pii-firewall/tls/vault-client.crt", "auth/cert/login")
    token_call = next(c for c in calls if c[2].endswith("/openid-connect/token"))
    assert token_call[0] == f"pool:{KEYCLOAK_ENV['OIDC_CA_FILE']}"
    assert token_call[2] == f"{BACKCHANNEL}/protocol/openid-connect/token"
    assert token_call[3]["fields"]["scope"] == "pii-firewall/vault"
    login = next(c for c in calls if c[2].endswith("/v1/auth/jwt/login"))
    assert json.loads(login[3]["body"])["jwt"] == _KC_ACCESS
