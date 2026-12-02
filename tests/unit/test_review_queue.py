# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Layer 2/3 blocks feed a review queue that turns into Layer 1 rules, plus SNS alerts.

Flow under test: a Bedrock Guardrail intervention (Layer 2) or a PII_DETECTED reply
(Layer 3) writes one review row per matched entity; an admin approves a row as a
literal or regex custom pattern, allowlists it, or dismisses it; the next /chat is
decided by Layer 1 with that rule. Raw matched text stays in the Rules DB row: it is
not logged, not in the SNS message, and not returned except by /reveal.
"""
from __future__ import annotations

import json
import logging
import secrets
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from botocore.exceptions import EndpointConnectionError

from fastapi.testclient import TestClient

import orchestrator.app as app_module
from orchestrator import admin_alerts, layer1_rules, review_queue
from orchestrator.bedrock_client import GuardrailInterventionError
from orchestrator.layer1_rules import Layer1RuleEngine, PatternRejected
from orchestrator.tokenizer import PIITokenizer
from rulesdb.client import RulesDBClient


# Synthetic values only.
MISSED_NAME = "Zeynep Kayaoglu"
# Shaped like a TC Kimlik (the guardrail's \b[1-9]\d{10}\b regex flags it) but with
# a wrong checksum, so Layer 1's Turkish patterns deliberately leave it alone. That is
# the realistic Layer 2 catch: something Layer 1 did not match.
MISSED_TCKN = "12345678901"
TOPIC = "arn:aws:sns:eu-central-1:111122223333:pii-firewall-admin-alerts-dev"


class _Detector:
    """Stands in for GLiNER: finds exactly the spans it is told to."""

    configured = True

    def __init__(self, values=()):
        self.values = dict(values)

    def detect(self, text):
        out = []
        for value, etype in self.values.items():
            pos = text.find(value)
            if pos != -1:
                out.append({"type": etype, "text": value, "start": pos,
                            "end": pos + len(value), "score": 0.9})
        return out

    def describe(self):
        return {"configured": True}


class _Bedrock:
    def __init__(self):
        self.prompts = []
        self.mode = "echo"
        self.assessments = None
        self.reply = None

    def invoke(self, prompt, **_):
        self.prompts.append(prompt)
        if self.mode == "guardrail":
            raise GuardrailInterventionError("blocked", source="INPUT",
                                             assessments=self.assessments)
        if self.mode == "reply":
            return self.reply
        return f"ok: {prompt}"


ALERT_RECIPIENT = "alerts@example.test"


class _Sns:
    """``calls`` records publishes only; the topic has one confirmed subscriber."""

    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def publish(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise EndpointConnectionError(endpoint_url="https://sns.eu-central-1.amazonaws.com")
        return {"MessageId": "m-1"}

    def list_subscriptions_by_topic(self, **kwargs):
        return {"Subscriptions": [{"Protocol": "email", "Endpoint": ALERT_RECIPIENT,
                                   "SubscriptionArn": f"{TOPIC}:sub-1"}]}

    def unsubscribe(self, **kwargs):
        raise AssertionError("nothing should be unsubscribed here")


def _enable_email_alerts(env):
    """Email alerts are off by default; these tests need them on."""
    env.rules.save_alert_settings(email_enabled=True, recipients=[ALERT_RECIPIENT],
                                  updated_by="test")


def _assessments(*pairs):
    """A Converse inputAssessment trace: {guardrail_id: {sensitiveInformationPolicy}}."""
    pii = [{"type": t, "match": v, "action": "BLOCKED"} for t, v in pairs if t != "rx"]
    rxs = [{"name": "turkish-tc-kimlik", "match": v, "regex": "x", "action": "BLOCKED"}
           for t, v in pairs if t == "rx"]
    return {"gid-1": {"sensitiveInformationPolicy": {"piiEntities": pii, "regexes": rxs}}}


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module.settings, "chat_system_prompt", None)
    monkeypatch.setattr(app_module.settings, "cognito_redirect_uri",
                        "https://app.example.test/oauth2/idpresponse")
    rules = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", rules)
    monkeypatch.setattr(app_module, "layer1_rules", Layer1RuleEngine(rules.load_layer1_rules))
    sns = _Sns()
    monkeypatch.setattr(app_module, "admin_alerter",
                        admin_alerts.AdminAlerter(TOPIC, client=sns))
    bedrock = _Bedrock()
    monkeypatch.setattr(app_module, "bedrock", bedrock)
    monkeypatch.setattr(app_module, "tokenizer", PIITokenizer(secret_key=secrets.token_hex(16)))
    detector = _Detector()
    monkeypatch.setattr(app_module, "detector", detector)
    client = TestClient(app_module.app)

    def chat(message):
        return client.post("/chat", json={"message": message, "session_id": "sess-rq"})

    return SimpleNamespace(client=client, chat=chat, rules=rules, sns=sns,
                           bedrock=bedrock, detector=detector)


def _l2_block(env, message, *pairs):
    env.bedrock.mode = "guardrail"
    env.bedrock.assessments = _assessments(*pairs)
    resp = env.chat(message)
    env.bedrock.mode = "echo"
    assert resp.status_code == 200 and resp.json()["was_blocked"] is True
    return resp


def _items(env, status="pending"):
    return env.client.get(f"/admin/review-queue?status={status}").json()["items"]


# --------------------------------------------------------------------------- #
# Blocks -> review rows
# --------------------------------------------------------------------------- #
def test_layer2_block_creates_one_row_per_entity_with_types(env):
    _l2_block(env, f"Patient {MISSED_NAME}, TCKN {MISSED_TCKN}, needs a referral.",
              ("NAME", MISSED_NAME), ("rx", MISSED_TCKN))
    rows = env.rules.list_review_items("pending")
    assert sorted((r["layer"], r["source"], r["entity_type"]) for r in rows) == [
        ("L2", "INPUT", "NAME"), ("L2", "INPUT", "TC_KIMLIK")]
    assert {r["matched_text"] for r in rows} == {MISSED_NAME, MISSED_TCKN}
    for row in rows:
        excerpt = row["context_excerpt"]
        assert MISSED_NAME not in excerpt and MISSED_TCKN not in excerpt
        assert "[NAME]" in excerpt and len(excerpt) <= review_queue.EXCERPT_CHARS


def test_layer3_sentinel_without_entities_creates_one_unknown_row(env):
    env.bedrock.mode, env.bedrock.reply = "reply", (
        "PII_DETECTED: request refused under data-sovereignty policy.")
    assert env.chat("something the model refused").json()["was_blocked"] is True
    (row,) = env.rules.list_review_items("pending")
    assert (row["layer"], row["entity_type"], row["matched_text"]) == ("L3", "UNKNOWN", None)


def test_layer3_sentinel_with_an_entities_list_creates_typed_rows(env):
    env.bedrock.mode = "reply"
    env.bedrock.reply = ('PII_DETECTED: {"entities": [{"type": "phone number", '
                         '"text": "0532 000 00 01"}, {"type": "EMAIL", "text": "x@y.example"}]}')
    env.chat("call 0532 000 00 01 or mail x@y.example")
    rows = env.rules.list_review_items("pending")
    assert sorted(r["entity_type"] for r in rows) == ["EMAIL", "PHONE"]


def test_nothing_raw_reaches_logs_or_the_sns_message(env, caplog):
    _enable_email_alerts(env)
    with caplog.at_level(logging.DEBUG):
        _l2_block(env, f"Patient {MISSED_NAME}, TCKN {MISSED_TCKN}.",
                  ("NAME", MISSED_NAME), ("rx", MISSED_TCKN))
        env.bedrock.mode, env.bedrock.reply = "reply", (
            'PII_DETECTED: {"entities": [{"type": "NAME", "text": "%s"}]}' % MISSED_NAME)
        env.chat(f"again {MISSED_NAME}")
    assert MISSED_NAME not in caplog.text and MISSED_TCKN not in caplog.text
    assert "ADMIN_NOTIFY event=layer2_block" in caplog.text
    assert len(env.sns.calls) == 2
    for call in env.sns.calls:
        blob = json.dumps(call)
        assert MISSED_NAME not in blob and MISSED_TCKN not in blob
        assert "sess-rq" not in blob and "local-dev-user" not in blob and "<PII:" not in blob
        message = json.loads(call["Message"])
        assert set(message) == {"event", "layer", "review_item_ids", "entity_types",
                                "timestamp", "review_url"}
        assert call["TopicArn"] == TOPIC
    first = json.loads(env.sns.calls[0]["Message"])
    assert first["event"] == "layer2_block" and first["layer"] == "L2"
    assert first["entity_types"] == {"NAME": 1, "TC_KIMLIK": 1}
    assert first["review_url"] == "https://app.example.test/admin#review-queue"
    assert len(first["review_item_ids"]) == 2


def test_an_sns_failure_does_not_fail_the_request(env, monkeypatch, caplog):
    _enable_email_alerts(env)
    monkeypatch.setattr(app_module, "admin_alerter",
                        admin_alerts.AdminAlerter(TOPIC, client=_Sns(fail=True)))
    with caplog.at_level(logging.ERROR):
        resp = _l2_block(env, f"hi {MISSED_NAME}", ("NAME", MISSED_NAME))
    assert resp.json()["was_blocked"] is True
    assert "Admin alert publish failed" in caplog.text
    assert env.rules.list_review_items("pending")


# --------------------------------------------------------------------------- #
# Admin decisions -> Layer 1 on the next request
# --------------------------------------------------------------------------- #
def test_the_list_is_masked_and_reveal_is_audited(env):
    _l2_block(env, f"hi {MISSED_NAME}", ("NAME", MISSED_NAME))
    listed = env.client.get("/admin/review-queue").text
    assert MISSED_NAME not in listed
    (item,) = _items(env)
    assert item["matched_masked"] == f"Z…u ({len(MISSED_NAME)} chars)"
    resp = env.client.post(f"/admin/review-queue/{item['id']}/reveal")
    assert resp.status_code == 200 and resp.json()["matched_text"] == MISSED_NAME
    audit = env.rules.get_audit_log(limit=20)["rows"]
    assert any(r["action"] == "REVEAL" and str(item["id"]) in r["reason"] for r in audit)
    assert all(MISSED_NAME not in json.dumps(r) for r in audit)


def test_approve_literal_makes_layer1_tokenize_the_value_next_time(env):
    message = f"Please summarise the file of {MISSED_NAME}."
    _l2_block(env, message, ("NAME", MISSED_NAME))
    assert MISSED_NAME in env.bedrock.prompts[-1]  # Layer 1 missed it the first time
    (item,) = _items(env)
    resp = env.client.post(f"/admin/review-queue/{item['id']}/approve",
                           json={"kind": "literal"})
    assert resp.status_code == 200, resp.text
    assert _items(env, "pattern_created")[0]["rule_ref"].startswith("custom_pattern:")
    out = env.chat(message)
    assert out.status_code == 200 and out.json()["was_blocked"] is False
    assert MISSED_NAME not in env.bedrock.prompts[-1]
    assert "<PII:NAME:" in env.bedrock.prompts[-1]
    # The owner still sees the real value.
    assert MISSED_NAME in out.json()["response"]


def test_approved_patterns_also_apply_to_document_text(env):
    _l2_block(env, f"x {MISSED_TCKN}", ("rx", MISSED_TCKN))
    (item,) = _items(env)
    env.client.post(f"/admin/review-queue/{item['id']}/approve",
                    json={"kind": "regex", "pattern": r"\b1\d{10}\b"})
    found = app_module._layer1_text_detect(f"Page 2: ID {MISSED_TCKN}, page 2 of 3")
    assert [(e["type"], e["text"]) for e in found] == [("TC_KIMLIK", MISSED_TCKN)]


def test_allowlist_lets_the_value_pass_through_untokenized(env):
    company = "Acme Saglik Holding"
    env.detector.values = {company: "NAME"}         # GLiNER's false positive
    env.bedrock.mode, env.bedrock.reply = "reply", (
        'PII_DETECTED: {"entities": [{"type": "NAME", "text": "%s"}]}' % company)
    env.chat(f"Is {company} open today?")
    assert company not in env.bedrock.prompts[-1]
    env.bedrock.mode = "echo"
    (item,) = _items(env)
    assert env.client.post(f"/admin/review-queue/{item['id']}/allowlist").status_code == 200
    out = env.chat(f"Is {company} open today?")
    assert company in env.bedrock.prompts[-1]
    assert out.json()["pii_detected"] == []
    listed = env.client.get("/admin/allowlist").json()["items"]
    assert listed[0]["text_masked"].startswith("A…g") and "text" not in listed[0]


@pytest.mark.parametrize("pattern", [r"(a+)+", "", "(", r"(\d)\1", "x" * 300, r".*"])
def test_bad_regexes_are_rejected_by_the_api(env, pattern):
    _l2_block(env, f"x {MISSED_TCKN}", ("rx", MISSED_TCKN))
    (item,) = _items(env)
    resp = env.client.post(f"/admin/review-queue/{item['id']}/approve",
                           json={"kind": "regex", "pattern": pattern})
    assert resp.status_code in (400, 422)
    assert _items(env)[0]["status"] == "pending"


def test_dismiss_and_double_decisions(env):
    _l2_block(env, f"x {MISSED_NAME}", ("NAME", MISSED_NAME))
    (item,) = _items(env)
    assert env.client.post(f"/admin/review-queue/{item['id']}/dismiss").status_code == 200
    again = env.client.post(f"/admin/review-queue/{item['id']}/approve", json={"kind": "literal"})
    assert again.status_code == 409
    assert env.client.post("/admin/review-queue/9999/dismiss").status_code == 404


def test_deleting_a_pattern_stops_layer1_using_it(env):
    message = f"file of {MISSED_NAME}"
    _l2_block(env, message, ("NAME", MISSED_NAME))
    (item,) = _items(env)
    env.client.post(f"/admin/review-queue/{item['id']}/approve", json={"kind": "literal"})
    (pattern,) = env.client.get("/admin/custom-patterns").json()["items"]
    assert MISSED_NAME not in json.dumps(pattern)          # literal patterns are masked
    assert env.client.delete(f"/admin/custom-patterns/{pattern['id']}").status_code == 200
    env.chat(message)
    assert MISSED_NAME in env.bedrock.prompts[-1]


def test_retention_purge_on_read(env, monkeypatch):
    _l2_block(env, f"x {MISSED_NAME}", ("NAME", MISSED_NAME))
    backend = env.rules._backend
    backend._reviews[0].created_at = datetime.now(timezone.utc) - timedelta(days=31)
    _l2_block(env, f"y {MISSED_TCKN}", ("rx", MISSED_TCKN))
    items = _items(env)
    assert [i["entity_type"] for i in items] == ["TC_KIMLIK"]
    assert len(backend._reviews) == 1


# --------------------------------------------------------------------------- #
# Rule cache and DB outages
# --------------------------------------------------------------------------- #
def test_rules_db_down_keeps_the_last_loaded_rules(caplog):
    state = {"up": True}

    def loader():
        if not state["up"]:
            raise ConnectionError("gate down")
        return {"patterns": [{"id": 1, "entity_type": "NAME",
                              "pattern": layer1_rules.literal_pattern(MISSED_NAME)}],
                "allowlist": []}

    clock = {"t": 0.0}
    engine = Layer1RuleEngine(loader, ttl=30, clock=lambda: clock["t"])
    text = f"see {MISSED_NAME} today"
    assert [e["text"] for e in engine.apply(text, [])] == [MISSED_NAME]
    state["up"], clock["t"] = False, 100.0
    with caplog.at_level(logging.WARNING):
        assert [e["text"] for e in engine.apply(text, [])] == [MISSED_NAME]
    assert "using the last loaded set" in caplog.text


def test_rules_never_loaded_does_not_fail_and_logs_an_error(caplog):
    def loader():
        raise ConnectionError("gate down")

    engine = Layer1RuleEngine(loader, ttl=30)
    gliner = [{"type": "NAME", "text": "Ali", "start": 0, "end": 3, "score": 0.9}]
    with caplog.at_level(logging.ERROR):
        assert engine.apply("Ali geldi", gliner) == gliner
    assert "NEVER been loaded" in caplog.text


def test_an_admin_change_invalidates_the_cache_immediately():
    rows = {"patterns": [], "allowlist": []}
    engine = Layer1RuleEngine(lambda: rows, ttl=3600)
    assert engine.apply(f"x {MISSED_NAME}", []) == []
    rows["patterns"] = [{"id": 7, "entity_type": "NAME",
                         "pattern": layer1_rules.literal_pattern(MISSED_NAME)}]
    assert engine.apply(f"x {MISSED_NAME}", []) == []        # still cached
    engine.invalidate()
    assert len(engine.apply(f"x {MISSED_NAME}", [])) == 1


def test_custom_matches_merge_with_gliner_like_gliner_does():
    text = "Ali Veli Yilmaz geldi"
    engine = Layer1RuleEngine(lambda: {"patterns": [
        {"id": 1, "entity_type": "NAME", "pattern": r"Veli Yilmaz"}], "allowlist": []})
    gliner = [{"type": "NAME", "text": "Ali Veli", "start": 0, "end": 8, "score": 0.8}]
    (merged,) = engine.apply(text, gliner)
    assert (merged["start"], merged["end"], merged["text"]) == (0, 15, "Ali Veli Yilmaz")


@pytest.mark.parametrize("pattern", [r"(a+)+$", r"(x|xx)+y", r"(?:\w+\s)*z", r"\w*",
                                     r"(\w)\1", "(?R)"])
def test_the_validator_refuses_risky_patterns(pattern):
    with pytest.raises(PatternRejected):
        layer1_rules.validate_admin_regex(pattern)


def test_the_validator_accepts_ordinary_identifier_patterns():
    for pattern in (r"\bTR\d{24}\b", r"(?<!\d)9\d{9}(?!\d)", r"\bPRJ-[A-Z]{3}-\d{4}\b"):
        layer1_rules.validate_admin_regex(pattern)


@pytest.mark.parametrize("pattern, risky", [
    (r"(a+)+", True), (r"(\w*)*", True), (r"(x{2,})+", True), (r"(?:ab+){3,}", True),
    (r"(a|aa)+", True), (r"(a|b) {2,5}", True), (r"(a|b){2}", False), (r"(ab)+", False),
    (r"(a\+)+", False), (r"(a\|b)+", False), (r"\d{3}(-\d{4})?", False),
])
def test_the_quantified_group_check_matches_the_documented_shapes(pattern, risky):
    assert layer1_rules._risky_quantified_group(pattern) is risky


@pytest.mark.parametrize("adversarial", [
    "(" * 50_000,
    "(" + "a" * 50_000,
    "(" + "+" * 50_000,
    "(" + "|" * 50_000,
    "(" + "{1" * 25_000,
    "(" + "\\(" * 25_000,
    "(a+)" + " " * 50_000,
    "(a|b)" + "{" + "1" * 50_000,
])
def test_the_quantified_group_check_is_linear_on_long_inputs(adversarial):
    started = time.perf_counter()
    layer1_rules._risky_quantified_group(adversarial)
    assert time.perf_counter() - started < 0.5
    # The validator refuses an over-long pattern before it looks at its shape.
    started = time.perf_counter()
    with pytest.raises(PatternRejected):
        layer1_rules.validate_admin_regex(adversarial)
    assert time.perf_counter() - started < 0.5


# --------------------------------------------------------------------------- #
# SNS test message + template
# --------------------------------------------------------------------------- #
def test_the_notification_test_endpoint_sends_a_real_sns_message(env):
    _enable_email_alerts(env)
    resp = env.client.post("/admin/alert-settings/test")
    assert resp.status_code == 200 and resp.json()["message_id"] == "m-1"
    (call,) = env.sns.calls
    assert json.loads(call["Message"])["event"] == "test"


def test_the_notification_test_endpoint_says_when_sns_is_off(env, monkeypatch):
    monkeypatch.setattr(app_module, "admin_alerter", admin_alerts.AdminAlerter(""))
    assert env.client.post("/admin/alert-settings/test").json()["status"] == "not_configured"


def test_build_message_drops_anything_that_is_not_a_type():
    msg = admin_alerts.build_message("layer2_block", layer="L2", review_item_ids=[1, None],
                                     entity_type_counts={"NAME": 1, "Zeynep K": 1},
                                     link="javascript:alert(1)")
    assert msg["entity_types"] == {"NAME": 1} and msg["review_url"] == ""
    assert msg["review_item_ids"] == [1]


def _template():
    from deploy_test_support import load_template

    return load_template()


def test_the_template_wires_an_encrypted_topic_through_a_region_endpoint():
    tpl = _template()
    res = tpl["Resources"]
    assert res["AdminAlertTopic"]["Type"] == "AWS::SNS::Topic"
    assert res["AdminAlertTopic"]["Properties"]["KmsMasterKeyId"] == "alias/aws/sns"
    assert "AdminAlertEmail" not in tpl["Parameters"]
    ep = res["SnsVpcEndpoint"]["Properties"]
    assert ep["VpcEndpointType"] == "Interface" and ep["PrivateDnsEnabled"] is True
    assert ep["SubnetIds"] == [{"Ref": "RegionEndpointSubnet"}]
    assert "sns:Publish" in ep["PolicyDocument"]["Statement"][0]["Action"]
    sg = res["SnsEndpointSecurityGroup"]["Properties"]
    assert [r["SourceSecurityGroupId"] for r in sg["SecurityGroupIngress"]] == [
        {"Ref": "BackendSecurityGroup"}]
    # Neither interface endpoint group allows outbound traffic.
    for name in ("SnsEndpointSecurityGroup", "VpcEndpointSecurityGroup"):
        assert res[name]["Properties"]["SecurityGroupEgress"] == [{
            "Description": "No outbound traffic (replaces the default allow-all rule)",
            "IpProtocol": "icmp", "FromPort": -1, "ToPort": -1,
            "CidrIp": "127.0.0.1/32"}], name
    # The exact SNS grants are pinned in tests/unit/test_alert_settings.py.
    userdata = json.dumps(res["BackendInstance"]["Properties"]["UserData"])
    assert "ADMIN_ALERT_TOPIC_ARN=${AdminAlertTopic}" in userdata
