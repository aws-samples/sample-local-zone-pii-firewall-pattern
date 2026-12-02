"""The ALB accepts HTTPS only from the address range the deploy names.

The template's AllowedIngressCidr has no default, so a stack cannot open the ALB to
every address by leaving the parameter out. scripts/deploy.py sends it on every run:
the --allowed-cidr value, else the public IPv4 address of the machine that runs the
deploy as a /32.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import requests

from deploy_test_support import load_deploy, load_template


@pytest.fixture
def deploy():
    return load_deploy("pii_fw_deploy_alb_ingress")


class _Resp:
    def __init__(self, text: str, status: int = 200):
        self.text = text
        self.status_code = status


def _args(**kw):
    return SimpleNamespace(environment="dev", identity_provider="cognito", **kw)


def test_the_template_has_no_default_ingress_range():
    params = load_template()["Parameters"]
    assert "Default" not in params["AllowedIngressCidr"]


def test_no_ingress_rule_in_the_template_names_every_address():
    resources = load_template()["Resources"]
    for name, res in resources.items():
        props = res.get("Properties") or {}
        rules = list(props.get("SecurityGroupIngress") or [])
        if res.get("Type") == "AWS::EC2::SecurityGroupIngress":
            rules.append(props)
        for rule in rules:
            assert rule.get("CidrIp") not in ("0.0.0.0/0",), name
            assert rule.get("CidrIpv6") not in ("::/0",), name


def test_the_alb_rule_takes_the_parameter():
    sg = load_template()["Resources"]["AlbSecurityGroup"]["Properties"]
    cidrs = [r.get("CidrIp") for r in sg["SecurityGroupIngress"]]
    assert cidrs == [{"Ref": "AllowedIngressCidr"}]


def test_the_stack_parameters_carry_the_resolved_range(deploy):
    deploy.state["certificate_arn"] = "arn:aws:acm:eu-central-1:111122223333:certificate/x"
    params = {p["ParameterKey"]: p["ParameterValue"]
              for p in deploy._stack_parameters(_args(allowed_cidr="203.0.113.7/32"))}
    assert params["AllowedIngressCidr"] == "203.0.113.7/32"


def test_an_unresolved_range_is_not_sent(deploy):
    deploy.state["certificate_arn"] = "arn:aws:acm:eu-central-1:111122223333:certificate/x"
    keys = {p["ParameterKey"] for p in deploy._stack_parameters(_args())}
    assert "AllowedIngressCidr" not in keys


def test_the_default_is_this_machines_address_as_a_slash_32(deploy, monkeypatch):
    seen = {}

    def fake_get(url, timeout):
        seen["url"], seen["timeout"] = url, timeout
        return _Resp("18.153.0.10\n")  # a public address (documentation ranges are not)

    monkeypatch.setattr(requests, "get", fake_get)
    assert deploy.resolve_allowed_cidr(_args(allowed_cidr=None)) == "18.153.0.10/32"
    assert seen["url"].startswith("https://") and seen["timeout"] == deploy.PUBLIC_IP_TIMEOUT_S


@pytest.mark.parametrize("value, expected", [
    ("198.51.100.0/24", "198.51.100.0/24"),
    (" 203.0.113.7/32 ", "203.0.113.7/32"),
])
def test_a_given_range_is_used_as_is(deploy, monkeypatch, value, expected):
    monkeypatch.setattr(requests, "get", lambda *a, **k: pytest.fail("no lookup expected"))
    assert deploy.resolve_allowed_cidr(_args(allowed_cidr=value)) == expected


@pytest.mark.parametrize("value", ["203.0.113.7/24", "203.0.113.0/33", "not-a-cidr",
                                   "2001:db8::/32"])
def test_a_malformed_or_non_ipv4_range_stops_the_deploy(deploy, value):
    with pytest.raises(deploy.StepError):
        deploy.resolve_allowed_cidr(_args(allowed_cidr=value))


@pytest.mark.parametrize("resp", [_Resp("", 503), _Resp("<html>"), _Resp("10.1.2.3"),
                                  _Resp("203.0.113.7"), _Resp("2001:db8::1")])
def test_an_unusable_lookup_answer_stops_the_deploy(deploy, monkeypatch, resp):
    monkeypatch.setattr(requests, "get", lambda *a, **k: resp)
    with pytest.raises(deploy.StepError):
        deploy.resolve_allowed_cidr(_args(allowed_cidr=None))


def test_an_unreachable_lookup_stops_the_deploy(deploy, monkeypatch):
    def down(*a, **k):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(requests, "get", down)
    with pytest.raises(deploy.StepError):
        deploy.resolve_allowed_cidr(_args(allowed_cidr=None))


def test_the_option_is_on_the_command_line(deploy):
    args = deploy.build_parser().parse_args(["--allowed-cidr", "198.51.100.0/24"])
    assert args.allowed_cidr == "198.51.100.0/24"
    assert deploy.build_parser().parse_args([]).allowed_cidr is None


# --------------------------------------------------------------------------- #
# After the stack step: this machine must reach the ALB on 443
# --------------------------------------------------------------------------- #
class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_a_reachable_alb_passes_at_once(deploy):
    calls = []
    clock = _Clock()
    deploy.check_alb_reachable("alb.example", "18.153.0.10/32",
                               probe=lambda h: calls.append(h) or True,
                               sleep=clock.sleep, clock=clock)
    assert calls == ["alb.example"]


def test_an_alb_that_opens_after_a_while_passes(deploy):
    answers = iter([False, False, True])
    clock = _Clock()
    deploy.check_alb_reachable("alb.example", "18.153.0.10/32", probe=lambda h: next(answers),
                               sleep=clock.sleep, clock=clock)
    assert clock.t == 2 * deploy.ALB_REACH_INTERVAL_S


def test_an_unreachable_alb_stops_the_deploy_with_the_option_named(deploy):
    clock = _Clock()
    with pytest.raises(deploy.StepError) as err:
        deploy.check_alb_reachable("alb.example", "18.153.0.10/32", probe=lambda h: False,
                                   sleep=clock.sleep, clock=clock)
    assert "18.153.0.10/32" in str(err.value) and "--allowed-cidr" in err.value.suggestion
    assert clock.t >= deploy.ALB_REACH_TIMEOUT_S


def test_a_missing_alb_name_stops_the_deploy(deploy):
    with pytest.raises(deploy.StepError):
        deploy.check_alb_reachable("", "18.153.0.10/32", probe=lambda h: True)


def test_the_probe_is_a_plain_tcp_connection_that_fails_closed(deploy, monkeypatch):
    def refuse(addr, timeout):
        raise ConnectionRefusedError

    monkeypatch.setattr(deploy.socket, "create_connection", refuse)
    assert deploy._tcp_reachable("alb.example") is False
