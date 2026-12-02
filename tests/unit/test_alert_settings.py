# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Admin email-alert setting: a checkbox (off) and a recipient list (empty).

Default, or on with an empty list: a Layer 2/3 block is recorded in the review queue
and logged, and NOTHING is published. On with recipients: one metadata-only publish
per block. The recipient list is the SNS topic's email subscriptions, reconciled by
PUT /admin/alert-settings; a removed address never receives another alert.
"""
from __future__ import annotations

import json
import logging
import secrets
from types import SimpleNamespace

import pytest
from botocore.exceptions import EndpointConnectionError

from fastapi.testclient import TestClient

import orchestrator.app as app_module
from orchestrator import admin_alerts
from orchestrator.bedrock_client import GuardrailInterventionError
from orchestrator.layer1_rules import Layer1RuleEngine
from orchestrator.tokenizer import PIITokenizer
from rulesdb.client import RulesDBClient


TOPIC = "arn:aws:sns:eu-central-1:111122223333:pii-firewall-admin-alerts-dev"
MISSED_NAME = "Zeynep Kayaoglu"  # synthetic
ALICE = "alice@example.test"
BOB = "bob@example.test"
CAROL = "carol@example.test"


class _Sns:
    """A stateful stand-in for the SNS client (email subscriptions on one topic)."""

    def __init__(self):
        self.subs = []          # {"Protocol", "Endpoint", "SubscriptionArn"}
        self.published = []
        self.subscribed = []
        self.unsubscribed = []
        self.list_fails = False
        self._n = 0

    def add(self, address, *, confirmed):
        self._n += 1
        arn = f"{TOPIC}:sub-{self._n}" if confirmed else "PendingConfirmation"
        self.subs.append({"Protocol": "email", "Endpoint": address, "SubscriptionArn": arn,
                          "TopicArn": TOPIC})
        return arn

    def confirm(self, address):
        for sub in self.subs:
            if sub["Endpoint"] == address and sub["SubscriptionArn"] == "PendingConfirmation":
                self._n += 1
                sub["SubscriptionArn"] = f"{TOPIC}:sub-{self._n}"
                return sub["SubscriptionArn"]
        raise AssertionError("no pending subscription for that address")

    def confirmed_endpoints(self):
        return sorted(s["Endpoint"] for s in self.subs
                      if s["SubscriptionArn"].startswith("arn:"))

    # -- boto3 surface ----------------------------------------------------
    def list_subscriptions_by_topic(self, TopicArn, NextToken=None):
        assert TopicArn == TOPIC
        if self.list_fails:
            raise EndpointConnectionError(endpoint_url="https://sns.eu-central-1.amazonaws.com")
        # Two pages, to exercise NextToken handling.
        half = len(self.subs) // 2
        if NextToken is None and half:
            return {"Subscriptions": [dict(s) for s in self.subs[:half]], "NextToken": "p2"}
        page = self.subs[half:] if NextToken == "p2" else self.subs
        return {"Subscriptions": [dict(s) for s in page]}

    def subscribe(self, **kwargs):
        self.subscribed.append(kwargs)
        self.add(kwargs["Endpoint"], confirmed=False)
        return {"SubscriptionArn": "pending confirmation"}

    def unsubscribe(self, SubscriptionArn):
        assert SubscriptionArn.startswith(TOPIC + ":"), "only ARNs of this topic"
        self.unsubscribed.append(SubscriptionArn)
        self.subs = [s for s in self.subs if s["SubscriptionArn"] != SubscriptionArn]

    def publish(self, **kwargs):
        self.published.append(kwargs)
        return {"MessageId": f"m-{len(self.published)}"}


class _Detector:
    configured = True

    def detect(self, text):
        return []

    def describe(self):
        return {"configured": True}


class _Bedrock:
    def __init__(self):
        self.block = False

    def invoke(self, prompt, **_):
        if self.block:
            assessments = {"gid-1": {"sensitiveInformationPolicy": {"piiEntities": [
                {"type": "NAME", "match": MISSED_NAME, "action": "BLOCKED"}]}}}
            raise GuardrailInterventionError("blocked", source="INPUT",
                                             assessments=assessments)
        return f"ok: {prompt}"


class _BrokenSettingsDB(RulesDBClient):
    """The Rules DB is reachable for everything except the alert setting."""

    def get_alert_settings(self):
        raise ConnectionError("rules db down")

    def save_alert_settings(self, **kwargs):
        raise ConnectionError("rules db down")


def _make_env(monkeypatch, rules):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module.settings, "chat_system_prompt", None)
    monkeypatch.setattr(app_module.settings, "cognito_redirect_uri",
                        "https://app.example.test/oauth2/idpresponse")
    monkeypatch.setattr(app_module, "rulesdb", rules)
    monkeypatch.setattr(app_module, "layer1_rules", Layer1RuleEngine(rules.load_layer1_rules))
    sns = _Sns()
    monkeypatch.setattr(app_module, "admin_alerter", admin_alerts.AdminAlerter(TOPIC, client=sns))
    bedrock = _Bedrock()
    monkeypatch.setattr(app_module, "bedrock", bedrock)
    monkeypatch.setattr(app_module, "tokenizer", PIITokenizer(secret_key=secrets.token_hex(16)))
    monkeypatch.setattr(app_module, "detector", _Detector())
    client = TestClient(app_module.app)

    def block():
        bedrock.block = True
        resp = client.post("/chat", json={"message": f"hi {MISSED_NAME}",
                                          "session_id": "sess-alerts"})
        bedrock.block = False
        assert resp.status_code == 200 and resp.json()["was_blocked"] is True
        return resp

    def put(enabled, recipients):
        return client.put("/admin/alert-settings",
                          json={"email_enabled": enabled, "recipients": recipients})

    return SimpleNamespace(client=client, rules=rules, sns=sns, block=block, put=put)


@pytest.fixture
def env(monkeypatch):
    return _make_env(monkeypatch, RulesDBClient())


# --------------------------------------------------------------------------- #
# Gating
# --------------------------------------------------------------------------- #
def test_default_is_off_and_a_block_only_reaches_the_review_queue(env):
    got = env.client.get("/admin/alert-settings").json()
    assert got == {"email_enabled": False, "recipients": [], "topic_configured": True,
                   "max_recipients": 20}
    env.block()
    assert [r["entity_type"] for r in env.rules.list_review_items("pending")] == ["NAME"]
    assert env.sns.published == [] and env.sns.subscribed == []


def test_enabled_with_an_empty_list_publishes_nothing(env):
    assert env.put(True, []).status_code == 200
    env.block()
    assert env.sns.published == []
    assert env.rules.list_review_items("pending")


def test_disabled_with_recipients_publishes_nothing(env):
    assert env.put(False, [ALICE]).status_code == 200
    env.sns.confirm(ALICE)
    env.block()
    assert env.sns.published == []


def test_enabled_with_recipients_publishes_once_with_metadata_only(env):
    env.put(True, [ALICE])
    env.sns.confirm(ALICE)
    env.block()
    (call,) = env.sns.published
    assert call["TopicArn"] == TOPIC
    message = json.loads(call["Message"])
    assert set(message) == {"event", "layer", "review_item_ids", "entity_types",
                            "timestamp", "review_url"}
    assert message["event"] == "layer2_block" and message["entity_types"] == {"NAME": 1}
    blob = json.dumps(call)
    for forbidden in (MISSED_NAME, ALICE, "sess-alerts", "local-dev-user", "<PII:"):
        assert forbidden not in blob


def test_settings_db_unavailable_means_off_and_requests_still_succeed(monkeypatch, caplog):
    env = _make_env(monkeypatch, _BrokenSettingsDB())
    env.sns.add(ALICE, confirmed=True)
    with caplog.at_level(logging.WARNING):
        env.block()  # asserts 200 + was_blocked
    assert env.sns.published == []
    assert "email alerts treated as OFF" in caplog.text
    got = env.client.get("/admin/alert-settings")
    assert got.status_code == 200
    assert got.json()["email_enabled"] is False and "warning" in got.json()
    assert env.client.post("/admin/alert-settings/test").json()["status"] == "disabled"
    assert env.put(True, [ALICE]).status_code == 503


# --------------------------------------------------------------------------- #
# Reconcile
# --------------------------------------------------------------------------- #
def test_put_subscribes_new_addresses_with_the_email_protocol(env):
    resp = env.put(True, [ALICE, BOB])
    assert resp.status_code == 200
    assert [(c["Protocol"], c["Endpoint"], c["TopicArn"]) for c in env.sns.subscribed] == [
        ("email", ALICE, TOPIC), ("email", BOB, TOPIC)]
    assert resp.json()["recipients"] == [
        {"address": ALICE, "status": "Pending confirmation"},
        {"address": BOB, "status": "Pending confirmation"}]
    # Saving the same list again does not re-send confirmation emails.
    env.put(True, [ALICE, BOB])
    assert len(env.sns.subscribed) == 2


def test_removing_a_confirmed_address_unsubscribes_it_by_arn(env):
    env.put(True, [ALICE, BOB])
    bob_arn = env.sns.confirm(BOB)
    env.sns.confirm(ALICE)
    resp = env.put(True, [ALICE])
    assert env.sns.unsubscribed == [bob_arn]
    assert resp.json()["recipients"] == [{"address": ALICE, "status": "Confirmed"}]
    assert env.sns.confirmed_endpoints() == [ALICE]


def test_a_removed_pending_address_is_never_unsubscribed_nor_published_to(env):
    env.put(True, [ALICE, CAROL])
    env.sns.confirm(ALICE)
    env.put(True, [ALICE])                 # CAROL is still pending: no ARN to remove
    assert env.sns.unsubscribed == []
    env.block()                            # CAROL unconfirmed: SNS delivers only to ALICE
    assert len(env.sns.published) == 1
    carol_arn = env.sns.confirm(CAROL)     # CAROL confirms after being removed ...
    env.block()                            # ... and is unsubscribed BEFORE the publish
    assert env.sns.unsubscribed == [carol_arn]
    assert env.sns.confirmed_endpoints() == [ALICE]
    assert len(env.sns.published) == 2


def test_no_publish_when_the_subscriptions_cannot_be_checked(env, caplog):
    env.put(True, [ALICE])
    env.sns.confirm(ALICE)
    env.sns.list_fails = True
    with caplog.at_level(logging.ERROR):
        env.block()                        # the request still succeeds
    assert env.sns.published == []
    assert "could not check the topic's subscriptions" in caplog.text
    assert env.client.post("/admin/alert-settings/test").json()["status"] == "failed"


def test_get_reports_statuses_from_list_subscriptions_by_topic(env):
    env.rules.save_alert_settings(email_enabled=True, recipients=[ALICE, BOB, CAROL],
                                  updated_by="test")
    env.sns.add(ALICE, confirmed=True)
    env.sns.add(BOB, confirmed=False)
    env.sns.subs.append({"Protocol": "https", "Endpoint": CAROL,
                         "SubscriptionArn": f"{TOPIC}:not-email"})
    got = env.client.get("/admin/alert-settings").json()
    assert got["email_enabled"] is True and got["topic_configured"] is True
    assert got["recipients"] == [
        {"address": ALICE, "status": "Confirmed"},
        {"address": BOB, "status": "Pending confirmation"},
        {"address": CAROL, "status": "Not subscribed"}]


def test_an_sns_error_on_save_keeps_the_setting_and_does_not_5xx(env):
    env.sns.list_fails = True
    resp = env.put(True, [ALICE])
    assert resp.status_code == 200 and "warning" in resp.json()
    assert resp.json()["recipients"] == [{"address": ALICE, "status": "Unknown"}]
    assert env.rules.get_alert_settings() == {"email_enabled": True, "recipients": [ALICE]}


# --------------------------------------------------------------------------- #
# Test button
# --------------------------------------------------------------------------- #
def test_the_test_button_is_disabled_until_on_with_recipients(env):
    assert env.client.post("/admin/alert-settings/test").json()["status"] == "disabled"
    env.put(True, [])
    assert env.client.post("/admin/alert-settings/test").json()["status"] == "disabled"
    env.put(True, [ALICE])
    resp = env.client.post("/admin/alert-settings/test")
    assert resp.status_code == 200 and resp.json()["status"] == "ok"
    (call,) = env.sns.published
    assert json.loads(call["Message"])["event"] == "test"


def test_the_test_button_without_a_topic(env, monkeypatch):
    monkeypatch.setattr(app_module, "admin_alerter", admin_alerts.AdminAlerter(""))
    env.put(True, [ALICE])
    assert env.client.post("/admin/alert-settings/test").json()["status"] == "not_configured"


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad", [
    "alice@example.test\r\nBcc: mallory@example.test",
    "alice@example.test\n",
    "alice@exa\x00mple.test",
    "no-at-sign.example.test",
    "two@@example.test",
    "a@b@example.test",
    "@example.test",
    "alice@localhost",
    "alice@.example.test",
    "alice@example..test",
    "al ice@example.test",
    "x" * 250 + "@example.test",
])
def test_invalid_addresses_are_rejected_with_422(env, bad):
    resp = env.put(True, [ALICE, bad])
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert len(detail["invalid"]) == 1 and ALICE not in detail["invalid"]
    for char in ("\r", "\n", "\x00"):
        assert char not in detail["invalid"][0]
    assert env.sns.subscribed == []
    assert env.rules.get_alert_settings()["recipients"] == []


def test_more_than_20_recipients_is_422(env):
    many = [f"user{i}@example.test" for i in range(21)]
    resp = env.put(True, many)
    assert resp.status_code == 422 and "20" in resp.json()["detail"]["message"]
    assert env.put(True, many[:20]).status_code == 200


def test_duplicates_collapse_case_insensitively_on_the_domain(env):
    resp = env.put(True, ["  Alice@Example.TEST ", "Alice@example.test", "", BOB, BOB.upper()])
    assert resp.status_code == 200
    assert [r["address"] for r in resp.json()["recipients"]] == [
        "Alice@example.test", BOB, "BOB@example.test"]


# --------------------------------------------------------------------------- #
# Audit
# --------------------------------------------------------------------------- #
def test_a_change_writes_an_audit_row_with_the_count_not_the_addresses(env):
    env.put(True, [ALICE, BOB])
    rows = [r for r in env.rules.get_audit_log(limit=50)["rows"]
            if r["action"] == "SETTINGS_CHANGED"]
    assert len(rows) == 1
    reason = rows[0]["reason"]
    assert "on" in reason and "2 recipient(s)" in reason
    assert ALICE not in json.dumps(rows) and BOB not in json.dumps(rows)


# --------------------------------------------------------------------------- #
# Admin group
# --------------------------------------------------------------------------- #
ADMIN = secrets.token_urlsafe(16)
USER = secrets.token_urlsafe(16)


class _Auth:
    issuer = "https://cognito-idp.eu-central-1.amazonaws.com/eu-central-1_Test"

    def __init__(self):
        self.claims = {
            ADMIN: {"sub": "admin-sub", "cognito:groups": ["pii-firewall-admins"]},
            USER: {"sub": "user-sub", "email": "user@example.test"},
        }

    def authenticate(self, *, authorization, oidc_data, session_token=None):
        value = (authorization or "").removeprefix("Bearer ").strip()
        if value in self.claims:
            return self.claims[value]
        raise app_module.AuthError("unknown test credential")

    def login_url(self, state=None):
        return "https://login.example.test/"

    def can_complete_login(self):
        return False


@pytest.mark.parametrize("method,path", [
    ("GET", "/admin/alert-settings"),
    ("PUT", "/admin/alert-settings"),
    ("POST", "/admin/alert-settings/test"),
])
def test_non_admins_get_403_on_every_alert_settings_endpoint(env, monkeypatch, method, path):
    monkeypatch.setattr(app_module, "authenticator", _Auth())
    monkeypatch.setattr(app_module.settings, "admin_group", "pii-firewall-admins")
    body = {"email_enabled": True, "recipients": [ALICE]}
    denied = env.client.request(method, path, json=body,
                                headers={"Authorization": f"Bearer {USER}"})
    assert denied.status_code == 403
    assert env.sns.subscribed == [] and env.sns.published == []
    allowed = env.client.request(method, path, json=body,
                                 headers={"Authorization": f"Bearer {ADMIN}"})
    assert allowed.status_code == 200


# --------------------------------------------------------------------------- #
# Template
# --------------------------------------------------------------------------- #
def _template():
    from deploy_test_support import load_template

    return load_template()


_TOPIC_REF = {"Ref": "AdminAlertTopic"}
_TOPIC_SUBS = {"Sub": "${AdminAlertTopic}:*"}  # how deploy_test_support renders !Sub


def _sns_statements(statements):
    return [st for st in statements if "sns:" in json.dumps(st.get("Action"))]


def _grants(statements):
    """{action: [resources]} over the SNS statements."""
    out = {}
    for st in statements:
        assert st["Effect"] == "Allow"
        actions = st["Action"] if isinstance(st["Action"], list) else [st["Action"]]
        resources = st["Resource"] if isinstance(st["Resource"], list) else [st["Resource"]]
        for action in actions:
            out.setdefault(action, []).extend(resources)
    return out


_EXPECTED = {
    "sns:Publish": [_TOPIC_REF],
    "sns:Subscribe": [_TOPIC_REF],
    "sns:ListSubscriptionsByTopic": [_TOPIC_REF],
    "sns:Unsubscribe": [_TOPIC_REF, _TOPIC_SUBS],
}


def test_the_backend_role_gets_exactly_the_reconcile_actions_on_the_topic_only():
    res = _template()["Resources"]
    # A policy may be wrapped in Fn::If (the Cognito secret read is cognito-mode only).
    policies = [p for item in res["BackendRole"]["Properties"]["Policies"]
                for p in (item["If"][1:] if "If" in item else [item])
                if isinstance(p, dict) and "PolicyDocument" in p]
    statements = _sns_statements([st for p in policies
                                  for st in p["PolicyDocument"]["Statement"]])
    assert _grants(statements) == _EXPECTED
    (subscribe,) = [st for st in statements if st["Action"] == "sns:Subscribe"]
    assert subscribe["Condition"] == {"StringEquals": {"sns:Protocol": "email"}}


def test_the_sns_endpoint_policy_allows_the_same_actions_on_the_topic_only():
    res = _template()["Resources"]
    statements = res["SnsVpcEndpoint"]["Properties"]["PolicyDocument"]["Statement"]
    assert _grants(statements) == _EXPECTED
    assert all(st["Principal"] == "*" for st in statements)


def test_every_sns_endpoint_statement_is_limited_to_this_account():
    res = _template()["Resources"]
    statements = res["SnsVpcEndpoint"]["Properties"]["PolicyDocument"]["Statement"]
    for st in statements:
        cond = st.get("Condition", {}).get("StringEquals", {})
        assert cond.get("aws:PrincipalAccount") == {"Ref": "AWS::AccountId"}, st["Sid"]


def test_the_template_has_no_alert_email_parameter_or_subscription():
    tpl = _template()
    assert "AdminAlertEmail" not in tpl.get("Parameters", {})
    assert "HasAdminAlertEmail" not in tpl.get("Conditions", {})
    assert not [r for r in tpl["Resources"].values()
                if r.get("Type") == "AWS::SNS::Subscription"]


# --------------------------------------------------------------------------- #
# Validator unit
# --------------------------------------------------------------------------- #
def test_validate_recipients_returns_clean_and_invalid_lists():
    clean, invalid = admin_alerts.validate_recipients(
        [ALICE, "ALICE@EXAMPLE.TEST", "alice@EXAMPLE.test", "bad", 7])
    assert clean == [ALICE, "ALICE@example.test"]
    assert invalid == ["bad", "7"]
