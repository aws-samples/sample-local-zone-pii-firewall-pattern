# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Shared fixtures for the PII Firewall E2E suite (a live, deployed stack).

WHERE EACH TEST RUNS
--------------------
Every instance of the stack (Backend, PII-Detection, Gemma-VL, Vault, Keycloak) is
in a private subnet with no public IP. The suite reaches the stack the way a user
does, and the hosts the way the deploy does:

  * **User-facing tests run on the operator machine against the public entry point**
    (``AppUrl``: the ALB) over HTTPS. The ALB's
    self-signed certificate is verified and pinned (tests/e2e/alb_tls.py): only the
    certificate scripts/deploy.py imported into ACM is accepted.
  * **Host-internal checks run on the hosts through SSM Run Command**
    (``aws ssm send-command``, run by scripts/e2e.sh). Their results arrive as files
    (tests/e2e/host_checks.py). Python code here starts no process and never calls
    SSM; it reads environment variables and files and makes HTTPS requests.

scripts/e2e.sh <stack-name> is the one entry point for a full run: it reads the
ALB certificate from ACM into a 0600 file (E2E_ALB_CA_FILE), signs the test user in
(Cognito or Keycloak) into E2E_SESSION_FILE, sets E2E_STRICT=1 and a run deadline,
and runs ``pytest tests/e2e``. Under E2E_STRICT=1 an absent token or stack output
FAILS the test that needs it instead of skipping it.

CONFIGURATION (precedence: CLI option > env var > deployment state file)
------------------------------------------------------------------------
    pytest tests/e2e/ -v --profile myprofile --region eu-central-1
    # or:
    STACK_NAME=pii-firewall AWS_PROFILE=myprofile AWS_REGION=eu-central-1 \
        pytest tests/e2e/ -v
    # or (zero args): read ~/.pii-firewall/deployment.json written by deploy.py

Environment:
    E2E_ALB_CA_FILE            PEM of the ALB certificate to trust and pin (written
                               by scripts/e2e.sh). Required.
    E2E_ALB_CERT_SHA256        Optional expected SHA-256 fingerprint of that file.
    E2E_SESSION_FILE           JSON written by tests/e2e/login.py (the access token
                               of the test user). Without it the token is obtained
                               here with TEST_USER_PASSWORD.
    E2E_NONADMIN_SESSION_FILE  The same for the throwaway non-admin user.
    E2E_HOST_RESULTS           Directory of host check results (scripts/e2e.sh).
    E2E_HOST_REQUESTS          Directory where on-demand host checks are requested.
    E2E_ENFORCE_BEDROCK_SOURCE_VPCE  The stack parameter (default true).
    E2E_STRICT                 1 = unavailable prerequisites fail instead of skip.
    E2E_DEADLINE_EPOCH         Unix time the run must end by; waits stop before it.
    E2E_IDENTITY_PROVIDER      cognito | keycloak (default: from the stack outputs).
    PII_FW_STATE_FILE          Path to the deployment state file
                               (default ~/.pii-firewall/deployment.json).
    E2E_TEST_USER              Test username (default from state / deploy.py).
    TEST_USER_PASSWORD         Test user password (same variable deploy.py uses);
                               falls back to E2E_TEST_PASSWORD, else a random one
                               is generated for the run.

If NONE of a CLI option, an env var, or the state file is present, the whole
suite is skipped (so it never runs by accident during a plain ``pytest``).
"""

from __future__ import annotations

import json
import os
import secrets
import string
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

# boto3, fpdf2 and requests are pinned in tests/e2e/requirements-e2e.txt.
import boto3
import pytest
import requests
from botocore.exceptions import BotoCoreError, ClientError
from fpdf import FPDF


# The suite's helper modules (idp_login, e2e_support) live next to this file.


# --------------------------------------------------------------------------- #
# Defaults that mirror scripts/deploy.py (used only as a last-resort fallback).
# --------------------------------------------------------------------------- #
DEFAULT_STACK_NAME = "pii-firewall-test"
DEFAULT_REGION = "eu-central-1"
DEFAULT_ENVIRONMENT = "dev"
DEFAULT_TEST_USER = "testuser@pii-firewall.local"


def _generate_test_password(length: int = 20) -> str:
    """Random password satisfying the Cognito pool policy (>= 12 chars with at
    least one lower, upper, digit, and symbol). Used only when neither
    TEST_USER_PASSWORD nor E2E_TEST_PASSWORD is set; a generated value will only
    authenticate if the deployed user was created with that same password."""
    symbols = "!@#$%^&*()-_=+"
    alphabet = string.ascii_letters + string.digits + symbols
    while True:
        candidate = "".join(secrets.choice(alphabet) for _ in range(length))
        if (
            any(c.islower() for c in candidate)
            and any(c.isupper() for c in candidate)
            and any(c.isdigit() for c in candidate)
            and any(c in symbols for c in candidate)
        ):
            return candidate


# No hardcoded default: the password comes from TEST_USER_PASSWORD (preferred, the
# same var deploy.py uses) or the legacy E2E_TEST_PASSWORD; when neither is set a
# random one is generated for the run.
DEFAULT_TEST_PASSWORD = _generate_test_password()
DEFAULT_STATE_FILE = str(Path.home() / ".pii-firewall" / "deployment.json")


# --------------------------------------------------------------------------- #
# Custom CLI options (registered defensively in case a plugin already owns them)
# --------------------------------------------------------------------------- #
def pytest_addoption(parser: "pytest.Parser") -> None:
    group = parser.getgroup("pii-firewall-e2e", "PII Firewall E2E options")
    for name, help_text in (
        ("--profile", "AWS profile name used to reach the deployed stack."),
        ("--region", "AWS region of the deployed stack."),
        ("--stack-name", "CloudFormation stack name of the deployed stack."),
    ):
        try:
            group.addoption(name, action="store", default=None, help=help_text)
        except ValueError:
            # Another plugin already registered this option; we'll read whatever
            # it resolves to (guarded to str) or fall back to env/state.
            pass


def pytest_configure(config: "pytest.Config") -> None:
    for marker in (
        "e2e: end-to-end test against a live deployed stack",
        "auth: Cognito authentication / authorization posture",
        "gliner: Layer 1 GLiNER text PII detection",
        "gemma: Layer 1 Gemma-VL vision PII detection",
        "pipeline: full /chat orchestration pipeline",
        "document: full /upload document redaction pipeline",
        "slow: slow (model inference or document processing)",
        "admin: admin console API (policies, alerts, cache, review queue)",
        "history: chat session history",
        "host: checks run on a stack host through SSM Run Command",
    ):
        config.addinivalue_line("markers", marker)


def _unavailable(message: str) -> None:
    """Skip (default) or, under E2E_STRICT=1 (scripts/e2e.sh), fail."""
    if os.environ.get("E2E_STRICT") == "1":
        pytest.fail(f"E2E prerequisite not available: {message}", pytrace=False)
    pytest.skip(message)


def _opt(config: "pytest.Config", name: str) -> Optional[str]:
    """Read a CLI option as a non-empty string, tolerating unregistered names."""
    try:
        value = config.getoption(name)
    except (ValueError, KeyError):
        return None
    return value if isinstance(value, str) and value.strip() else None


# --------------------------------------------------------------------------- #
# Resolved configuration
# --------------------------------------------------------------------------- #
@dataclass
class E2EConfig:
    profile: Optional[str]
    region: str
    stack_name: str
    environment: str
    test_user_email: str
    test_user_password: str
    state: Dict[str, Any] = field(default_factory=dict)


def _load_state_file() -> Dict[str, Any]:
    explicit = os.environ.get("PII_FW_STATE_FILE")
    stack = os.environ.get("STACK_NAME") or ""
    if explicit:
        path = Path(explicit)
    elif stack and stack != "pii-firewall":
        path = Path(DEFAULT_STATE_FILE).with_name(f"deployment-{stack}.json")
    else:
        path = Path(DEFAULT_STATE_FILE)
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


@pytest.fixture(scope="session")
def e2e_config(pytestconfig: "pytest.Config") -> E2EConfig:
    """Resolve deployment coordinates from CLI options, env vars, or the state file."""
    state = _load_state_file()

    cli_profile = _opt(pytestconfig, "--profile")
    cli_region = _opt(pytestconfig, "--region")
    cli_stack = _opt(pytestconfig, "--stack-name")

    env_profile = os.environ.get("AWS_PROFILE") or None
    env_region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or None
    env_stack = os.environ.get("STACK_NAME") or None

    # If the operator gave us nothing to go on, do not silently probe AWS.
    if not any(
        [cli_profile, cli_region, cli_stack, env_profile, env_region, env_stack, state]
    ):
        pytest.skip(
            "No E2E target configured. Pass --profile/--region (and optionally "
            "--stack-name), set AWS_PROFILE/AWS_REGION/STACK_NAME, or deploy so "
            f"that {os.environ.get('PII_FW_STATE_FILE', DEFAULT_STATE_FILE)} exists."
        )

    environment = state.get("environment") or os.environ.get("ENVIRONMENT") or DEFAULT_ENVIRONMENT

    return E2EConfig(
        profile=cli_profile or env_profile or state.get("profile"),
        region=cli_region or env_region or state.get("region") or DEFAULT_REGION,
        stack_name=cli_stack or env_stack or state.get("stack_name") or DEFAULT_STACK_NAME,
        environment=environment,
        test_user_email=(
            os.environ.get("E2E_TEST_USER") or state.get("test_user") or DEFAULT_TEST_USER
        ),
        test_user_password=(
            os.environ.get("TEST_USER_PASSWORD")
            or os.environ.get("E2E_TEST_PASSWORD")
            or DEFAULT_TEST_PASSWORD
        ),
        state=state,
    )


# --------------------------------------------------------------------------- #
# boto3 session + stack discovery
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def boto3_session(e2e_config: E2EConfig):
    """A boto3 Session bound to the resolved profile/region, creds pre-flighted."""
    session = boto3.Session(profile_name=e2e_config.profile, region_name=e2e_config.region)
    try:
        ident = session.client("sts").get_caller_identity()
    except (BotoCoreError, ClientError) as exc:
        _unavailable(
            f"Could not establish an AWS session (profile={e2e_config.profile!r}, "
            f"region={e2e_config.region!r}): {exc}"
        )
    print(f"\n[e2e] AWS identity: {ident.get('Arn')}  region={e2e_config.region}")
    return session


@pytest.fixture(scope="session")
def stack_outputs(e2e_config: E2EConfig, boto3_session) -> Dict[str, str]:
    """Stack outputs as ``{OutputKey: OutputValue}``.

    Prefers a fresh ``describe_stacks`` call; falls back to the ``outputs`` block
    persisted in the deployment state file when the live call is unavailable.
    """
    from botocore.exceptions import BotoCoreError, ClientError

    outputs: Dict[str, str] = {}
    try:
        resp = boto3_session.client("cloudformation").describe_stacks(
            StackName=e2e_config.stack_name
        )
        stacks = resp.get("Stacks", [])
        if stacks:
            outputs = {
                o["OutputKey"]: o["OutputValue"] for o in stacks[0].get("Outputs", [])
            }
    except (BotoCoreError, ClientError) as exc:
        print(f"[e2e] describe_stacks failed ({exc}); falling back to state file outputs.")

    if not outputs:
        outputs = dict(e2e_config.state.get("outputs") or {})

    if not outputs:
        _unavailable(
            f"No stack outputs available for '{e2e_config.stack_name}' "
            f"(neither describe_stacks nor the state file yielded any)."
        )
    return outputs


# --------------------------------------------------------------------------- #
# Public base URL — the ALB
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def alb_base_url(stack_outputs: Dict[str, str]) -> str:
    """Base URL of the public entry point (``AppUrl``, else ``AlbDnsName``)."""
    app_url = stack_outputs.get("AppUrl")
    if app_url:
        return app_url.rstrip("/")
    dns = stack_outputs.get("AlbDnsName")
    if dns:
        return f"https://{dns}"
    _unavailable("No AppUrl / AlbDnsName in stack outputs.")


# --------------------------------------------------------------------------- #
# HTTPS to the entry point, and the test user's access token
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def https():
    """A ``requests.Session`` that verifies and pins the entry point's certificate
    (E2E_ALB_CA_FILE). See tests/e2e/alb_tls.py."""
    from alb_tls import CertificatePinError, https_session_from_env

    try:
        return https_session_from_env()
    except CertificatePinError as exc:
        _unavailable(f"the ALB certificate cannot be pinned: {exc}")


@pytest.fixture(scope="session")
def identity_mode(stack_outputs: Dict[str, str]) -> str:
    """``cognito`` or ``keycloak``: E2E_IDENTITY_PROVIDER, else the stack outputs."""
    from idp_login import identity_provider

    return os.environ.get("E2E_IDENTITY_PROVIDER") or identity_provider(stack_outputs)


@pytest.fixture(scope="session")
def access_token(e2e_config: E2EConfig, stack_outputs: Dict[str, str], boto3_session,
                 identity_mode: str) -> str:
    """The test user's access token: from E2E_SESSION_FILE (scripts/e2e.sh), else a
    fresh sign-in with TEST_USER_PASSWORD."""
    if os.environ.get("E2E_SESSION_FILE"):
        return _session_token("E2E_SESSION_FILE", "the test user")
    from idp_login import LoginError, access_token as sign_in

    try:
        return sign_in(boto3_session, stack_outputs, e2e_config.region,
                       e2e_config.test_user_email, e2e_config.test_user_password,
                       identity_mode)
    except LoginError as exc:
        _unavailable(str(exc))


@pytest.fixture(scope="session")
def cognito_token(access_token: str) -> str:
    """The test user's access token (either identity provider; name kept for the
    older tests)."""
    return access_token


@pytest.fixture(scope="session")
def bearer(cognito_token: str) -> Dict[str, str]:
    """Ready-to-use Authorization header carrying the Cognito access token."""
    return {"Authorization": f"Bearer {cognito_token}"}


# --------------------------------------------------------------------------- #
# A PII-bearing test PDF for the document upload test
# --------------------------------------------------------------------------- #
# Every value below is SYNTHETIC: the names are common Turkish forms, the TC Kimlik
# fails the official check-digit algorithm, the phone is in the +90 532 test block and
# the email/IBAN point at example.com / a zeroed account. Nothing here belongs to a
# real person, which matters because the fixture is committed to a public repo.
#
# The text is deliberately ASCII-only (Yilmaz, not Yılmaz). fpdf2's built-in core
# fonts are Latin-1, so Turkish diacritics would need a Unicode TTF shipped or located
# on the runner; the existing pii_image fixture makes the same trade. It costs nothing
# here because what is under test is the upload -> detect -> redact pipeline, not
# glyph coverage.
TURKISH_PII_FIELDS = (
    # (label, value, expected entity type)
    ("Ad Soyad", "Ahmet Yilmaz", "NAME"),
    ("TC Kimlik No", "12345678901", "TC_KIMLIK"),
    ("Telefon", "+90 532 111 2233", "TR_PHONE"),
    ("E-posta", "ahmet.yilmaz@example.com", "EMAIL"),
    ("Adres", "Bagdat Caddesi 42, Kadikoy, Istanbul", "ADDRESS"),
    ("IBAN", "TR33 0006 1005 1978 6457 8413 26", "IBAN"),
)


@pytest.fixture(scope="session")
def turkish_pii_pdf():
    """Return ``(pdf_bytes, fields)`` for a single-page PDF of synthetic Turkish PII.

    The PDF carries a real text layer, so the Backend's redactor takes its TEXT path
    (pdfplumber word boxes + GLiNER) rather than falling back to OCR. That is the
    path an uploaded born-digital document actually exercises.

    ``fields`` is :data:`TURKISH_PII_FIELDS` — the label/value/expected-type triples —
    so a test can assert on both the detection summary and the redaction geometry.
    """
    pdf = FPDF(format="A4", unit="mm")
    pdf.set_auto_page_break(auto=False)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 12, "HASTA KAYIT FORMU", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 8, "Ornek Hastane - Sadece test amacli sentetik veri",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)

    for label, value, _expected_type in TURKISH_PII_FIELDS:
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(45, 9, f"{label}:")
        pdf.set_font("Helvetica", "", 11)
        pdf.cell(0, 9, value, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(6)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(
        0, 6,
        "Bu form yalnizca PII Firewall uctan uca testi icin uretilmistir. "
        "Icindeki tum kisisel veriler sentetiktir.",
    )

    return bytes(pdf.output()), TURKISH_PII_FIELDS


# --------------------------------------------------------------------------- #
# Public API client, a non-admin user, host check results, temporary policies
# --------------------------------------------------------------------------- #
class ApiClient:
    """Calls the app through its public entry point with one user's token.

    Each client has its own HTTPS session with the entry point's certificate
    verified and pinned (tests/e2e/alb_tls.py). Redirects are not followed, so a
    login redirect stays visible as a 302.
    """

    def __init__(self, base_url: str, token: Optional[str]):
        from alb_tls import https_session_from_env

        self.base_url = base_url.rstrip("/")
        self.http = https_session_from_env()
        if token:
            self.http.headers["Authorization"] = f"Bearer {token}"

    def request(self, method: str, path: str, *, retries: int = 3, timeout: float = 120,
                **kwargs):
        # Up to ``retries`` attempts. A connection error or timeout is retried at
        # once, a 502/503/504 after 3 s; the last attempt's error or response is
        # what the caller gets.
        attempt = 1
        while True:
            try:
                resp = self.http.request(method, f"{self.base_url}{path}", timeout=timeout,
                                         allow_redirects=False, **kwargs)
            except requests.exceptions.SSLError:
                # A refused certificate is not transient: report it at once.
                raise
            except (requests.ConnectionError, requests.Timeout):
                if attempt >= retries:
                    raise
            else:
                if resp.status_code not in (502, 503, 504) or attempt >= retries:
                    return resp
                time.sleep(3)
            attempt += 1

    def get(self, path: str, **kw):
        return self.request("GET", path, **kw)

    def post(self, path: str, **kw):
        return self.request("POST", path, **kw)

    def put(self, path: str, **kw):
        return self.request("PUT", path, **kw)

    def new_session(self) -> str:
        resp = self.post("/sessions", json={"title": "e2e"})
        assert resp.status_code == 201, f"POST /sessions returned {resp.status_code}"
        return resp.json()["id"]

    def chat(self, session_id: str, message: str) -> Dict[str, Any]:
        resp = self.post("/chat", json={"message": message, "session_id": session_id},
                         timeout=180)
        assert resp.status_code == 200, f"/chat returned {resp.status_code}"
        return resp.json()


@pytest.fixture(scope="session")
def api(alb_base_url: str, access_token: str, https) -> ApiClient:
    """The test user (an admin) on the public entry point."""
    return ApiClient(alb_base_url, access_token)


@pytest.fixture(scope="session")
def anonymous_api(alb_base_url: str, https) -> ApiClient:
    return ApiClient(alb_base_url, None)


def _session_token(env_name: str, who: str) -> str:
    """The access token in the 0600 session file scripts/e2e.sh wrote (login.py)."""
    session_file = os.environ.get(env_name)
    if not session_file:
        _unavailable(f"{env_name} is not set: {who} is signed in by scripts/e2e.sh")
    try:
        data = json.loads(Path(session_file).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _unavailable(f"{env_name} unreadable ({type(exc).__name__})")
    token = data.get("access_token")
    if not token:
        _unavailable(f"{env_name} holds no access token")
    return token


@pytest.fixture(scope="session")
def non_admin_api(alb_base_url: str, https) -> ApiClient:
    """A throwaway signed-in user who is NOT in pii-firewall-admins. scripts/e2e.sh
    creates it through the identity provider's admin API (Cognito AdminCreateUser, or
    keycloak-setup.sh e2e-user on the Keycloak host through SSM Run Command), signs it
    in and deletes it on exit; this fixture only reads its session."""
    return ApiClient(alb_base_url, _session_token("E2E_NONADMIN_SESSION_FILE",
                                                  "the non-admin user"))


@pytest.fixture(scope="session")
def host_result():
    """``host_result(check_id, name)``: the result of a host check scripts/e2e.sh ran
    through SSM Run Command (tests/e2e/host_checks.py). A check that did not run at
    all is unavailable (a failure under E2E_STRICT=1)."""
    from host_checks import NOT_RUN, read_result

    def get(check_id: str, name: str):
        result = read_result(check_id, name)
        if result.status == NOT_RUN:
            _unavailable(f"host check {check_id} did not run ({result.detail}); "
                         "host checks are run by scripts/e2e.sh")
        return result

    return get


@pytest.fixture(scope="session")
def host_request():
    """``host_request(name, since=None, timeout=...)``: run an on-demand host check
    now, through scripts/e2e.sh, and return its result."""
    from e2e_support import wait_budget
    from host_checks import NOT_RUN, request

    def ask(name: str, since: Optional[int] = None, timeout: float = 300.0):
        result = request(name, since=since, timeout=wait_budget(timeout))
        if result.status == NOT_RUN:
            _unavailable(f"on-demand host check {name}: {result.detail}")
        return result

    return ask


class PolicyOverride:
    """Set an entity type's text action for one test; restore it afterwards."""

    def __init__(self, api: ApiClient):
        self.api = api
        self.saved: Dict[str, Dict[str, Any]] = {}

    def current(self) -> Dict[str, Dict[str, Any]]:
        resp = self.api.get("/admin/policies")
        assert resp.status_code == 200, f"GET /admin/policies returned {resp.status_code}"
        return {row["entity_type"]: row for row in resp.json()}

    def set(self, entity_type: str, text_action: str) -> None:
        if entity_type not in self.saved:
            self.saved[entity_type] = self.current()[entity_type]
        row = self.saved[entity_type]
        resp = self.api.put(f"/admin/policies/{entity_type}", json={
            "text_action": text_action, "image_action": row.get("image_action"),
            "enabled": True, "verify_with_gemma": False})
        assert resp.status_code == 200, \
            f"PUT /admin/policies/{entity_type} returned {resp.status_code}"

    def restore(self) -> None:
        for entity_type, row in self.saved.items():
            self.api.put(f"/admin/policies/{entity_type}", json={
                "text_action": row.get("text_action"), "image_action": row.get("image_action"),
                "enabled": bool(row.get("enabled", True)),
                "verify_with_gemma": bool(row.get("verify_with_gemma", False))})
        self.saved.clear()


@pytest.fixture
def policies(api: ApiClient):
    override = PolicyOverride(api)
    try:
        yield override
    finally:
        override.restore()


@pytest.fixture(scope="session", autouse=True)
def default_policies(api: ApiClient):
    """The suite runs on the shipped default policies.

    A text or image action an admin changed on the console (a manual test of the Policies
    page, for example) would change what the uploads publish and what the model checks
    see. Every row that differs from its default is set to the default for the session
    and put back as it was afterwards, so the console settings survive the run.
    """
    resp = api.get("/admin/policies")
    assert resp.status_code == 200, f"GET /admin/policies returned {resp.status_code}"
    changed = []
    for row in resp.json():
        text_default = row.get("default_text_action")
        image_default = row.get("default_image_action") or row.get("image_action")
        if not text_default:
            continue
        if (row.get("text_action"), row.get("image_action"), bool(row.get("enabled", True))) == \
                (text_default, image_default, True):
            continue
        put = api.put(f"/admin/policies/{row['entity_type']}", json={
            "text_action": text_default, "image_action": image_default, "enabled": True,
            "verify_with_gemma": bool(row.get("verify_with_gemma", False))})
        assert put.status_code == 200, \
            f"PUT /admin/policies/{row['entity_type']} returned {put.status_code}"
        changed.append(row)
    try:
        yield [row["entity_type"] for row in changed]
    finally:
        for row in changed:
            api.put(f"/admin/policies/{row['entity_type']}", json={
                "text_action": row.get("text_action"), "image_action": row.get("image_action"),
                "enabled": bool(row.get("enabled", True)),
                "verify_with_gemma": bool(row.get("verify_with_gemma", False))})
