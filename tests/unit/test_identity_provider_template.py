# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The identity provider is a deploy-time choice (Cognito OR Keycloak).

The template is rendered in both modes by evaluating its Conditions, then:

* exactly one provider's resources exist, and every Ref / GetAtt / Sub in the
  rendered stack (resources AND outputs) points at a resource that exists in that
  mode - the closest offline equivalent of "both modes deploy";
* the ALB listener is simulated (priority order, path-pattern globs): only
  /auth/realms/pii-firewall/* and /auth/resources/* reach Keycloak, /auth/admin*,
  the master realm and every other /auth path get a fixed 404, and the app's own
  routes still reach the Backend;
* the Keycloak security group, the Vault 8200 rule, the data volume, and the
  Backend's Cognito-only IAM permission;
* the Backend UserData renders byte-identically in Cognito mode (a changed UserData
  would stop and start the live Backend on a stack update).
"""
from __future__ import annotations

import fnmatch
import hashlib
import re

import pytest

from deploy_test_support import load_template


# SHA-256 of the Backend and PII-Detection UserData as rendered in cognito mode.
# Changing UserData restarts those hosts on the next update; if that is intended,
# update the digest deliberately.
COGNITO_USERDATA_SHA256 = {
    "BackendInstance": "db22e3a73d2fe6bbf00a24a74e762c5996a02cd1df31d5f197eea71d9f862b2e",
    "PIIDetectionInstance": "eb098877b74edfeb16d28cc04052722b66ac87383cd43572d951bebd756467d4",
}

@pytest.fixture(scope="module")
def template():
    return load_template()


# --------------------------------------------------------------------------- #
# A small CloudFormation renderer: Conditions, Fn::If, references
# --------------------------------------------------------------------------- #
def _params(template, **overrides):
    values = {name: p.get("Default", "") for name, p in template["Parameters"].items()}
    values.update(overrides)
    return values


def _eval(node, params, conds, template):
    if isinstance(node, dict) and len(node) == 1:
        (fn, arg), = node.items()
        if fn == "Equals":
            a, b = (_eval(x, params, conds, template) for x in arg)
            return a == b
        if fn == "And":
            return all(_eval(x, params, conds, template) for x in arg)
        if fn == "Or":
            return any(_eval(x, params, conds, template) for x in arg)
        if fn == "Not":
            return not _eval(arg[0], params, conds, template)
        if fn == "Condition":
            return _condition(arg, params, conds, template)
        if fn == "Ref":
            return params.get(arg, arg)
    return node


def _condition(name, params, conds, template):
    if name not in conds:
        conds[name] = bool(_eval(template["Conditions"][name], params, conds, template))
    return conds[name]


def render(template, **overrides):
    """(resources, outputs, conditions) that exist for these parameter values,
    with every Fn::If resolved."""
    params = _params(template, **overrides)
    conds: dict = {}
    for name in template["Conditions"]:
        _condition(name, params, conds, template)

    def resolve(node):
        if isinstance(node, dict):
            if set(node) == {"If"}:
                cond, yes, no = node["If"]
                return resolve(yes if conds[cond] else no)
            return {k: resolve(v) for k, v in node.items()}
        if isinstance(node, list):
            out = [resolve(v) for v in node]
            return [v for v in out if v != {"Ref": "AWS::NoValue"}]
        return node

    resources = {n: resolve(r) for n, r in template["Resources"].items()
                 if conds.get(r.get("Condition"), True)}
    outputs = {n: resolve(o) for n, o in template["Outputs"].items()
               if conds.get(o.get("Condition"), True)}
    return resources, outputs, conds


_SUB_VAR = re.compile(r"\$\{([A-Za-z0-9_:.]+)\}")


def _references(node, local_vars=frozenset()):
    """Every logical id referenced by Ref / GetAtt / Sub inside ``node``."""
    if isinstance(node, dict):
        if set(node) == {"Ref"}:
            yield node["Ref"]
            return
        if set(node) == {"GetAtt"}:
            target = node["GetAtt"]
            yield (target.split(".", 1)[0] if isinstance(target, str) else target[0])
            return
        if set(node) == {"Sub"}:
            arg = node["Sub"]
            text, variables = (arg, {}) if isinstance(arg, str) else (arg[0], arg[1])
            for value in variables.values():
                yield from _references(value)
            for var in _SUB_VAR.findall(text):
                if var not in variables:
                    yield var.split(".", 1)[0]
            return
        for value in node.values():
            yield from _references(value)
    elif isinstance(node, list):
        for value in node:
            yield from _references(value)


MODES = {
    "cognito": {"IdentityProvider": "cognito"},
    "keycloak": {"IdentityProvider": "keycloak"},
}


# --------------------------------------------------------------------------- #
# Parameter and resource sets
# --------------------------------------------------------------------------- #
def test_identity_provider_parameter_defaults_to_cognito(template):
    param = template["Parameters"]["IdentityProvider"]
    assert param["AllowedValues"] == ["cognito", "keycloak"]
    assert param["Default"] == "cognito"
    assert template["Parameters"]["KeycloakInstanceType"]["Default"] == "m7i.large"


@pytest.mark.parametrize("mode", sorted(MODES))
def test_every_reference_resolves_in_each_mode(template, mode):
    resources, outputs, _ = render(template, **MODES[mode])
    known = set(resources) | set(template["Parameters"])
    dangling = []
    for name, body in {**resources, **{f"Outputs.{k}": v for k, v in outputs.items()}}.items():
        refs = list(_references(body.get("Properties", body.get("Value"))))
        refs += list(_references(body.get("DependsOn", [])
                                 if isinstance(body.get("DependsOn"), list)
                                 else [{"Ref": body["DependsOn"]}] if body.get("DependsOn") else []))
        for ref in refs:
            if ref.startswith("AWS::") or ref in known:
                continue
            dangling.append(f"{name} -> {ref}")
    assert not dangling, "\n".join(dangling)


def test_cognito_resources_exist_only_in_cognito_mode(template):
    cognito, _, _ = render(template, IdentityProvider="cognito")
    keycloak, _, _ = render(template, IdentityProvider="keycloak")
    cognito_types = {n for n, r in template["Resources"].items()
                     if r["Type"].startswith("AWS::Cognito::")}
    assert cognito_types == {"CognitoUserPool", "CognitoAdminGroup", "CognitoUserPoolDomain",
                             "CognitoUserPoolClient", "CognitoResourceServer",
                             "CognitoM2MClient"}
    assert cognito_types <= set(cognito)
    assert not cognito_types & set(keycloak)


def test_keycloak_resources_exist_only_in_keycloak_mode(template):
    cognito, cognito_out, _ = render(template, IdentityProvider="cognito")
    keycloak, keycloak_out, _ = render(template, IdentityProvider="keycloak")
    kc = {n for n in template["Resources"] if "Keycloak" in n}
    assert {"KeycloakInstance", "KeycloakSecurityGroup", "KeycloakTargetGroup",
            "KeycloakListenerRule", "KeycloakDenyAdminRule", "KeycloakDenyOtherAuthRule",
            "VaultIngressFromKeycloak"} <= kc
    assert kc <= set(keycloak)
    assert not kc & set(cognito)
    assert {"KeycloakInstanceId", "KeycloakIssuer"} <= set(keycloak_out)
    assert not {o for o in cognito_out if o.startswith("Keycloak")}
    assert not {o for o in keycloak_out if o.startswith("Cognito")}


def test_the_cognito_only_iam_permission_follows_the_mode(template):
    def actions(resources):
        return {st["Action"] if isinstance(st["Action"], str) else tuple(st["Action"])
                for p in resources["BackendRole"]["Properties"]["Policies"]
                for st in p["PolicyDocument"]["Statement"]}

    assert "cognito-idp:DescribeUserPoolClient" in actions(render(template)[0])
    assert "cognito-idp:DescribeUserPoolClient" not in actions(
        render(template, IdentityProvider="keycloak")[0])


# --------------------------------------------------------------------------- #
# Backend UserData: unchanged in cognito mode
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("instance", sorted(COGNITO_USERDATA_SHA256))
def test_userdata_is_byte_identical_in_cognito_mode(template, instance):
    sub = template["Resources"][instance]["Properties"]["UserData"]["Fn::Base64"]["Sub"]
    text, variables = sub
    # Every variable resolves to the same Ref the plain !Sub used, or to "" in cognito.
    resources, _, conds = render(template, IdentityProvider="cognito")
    rendered_vars = resources[instance]["Properties"]["UserData"]["Fn::Base64"]["Sub"][1]
    for name, value in rendered_vars.items():
        assert value in ({"Ref": name}, ""), (name, value)
    cognito_text = _SUB_VAR.sub(
        lambda m: "" if rendered_vars.get(m.group(1)) == "" else m.group(0), text)
    digest = hashlib.sha256(cognito_text.encode("utf-8")).hexdigest()
    assert digest == COGNITO_USERDATA_SHA256[instance]


def test_no_other_instance_userdata_references_cognito(template):
    for name, res in template["Resources"].items():
        if res["Type"] != "AWS::EC2::Instance" or name in COGNITO_USERDATA_SHA256:
            continue
        assert "Cognito" not in str(res["Properties"].get("UserData", "")), name


def test_backend_userdata_in_keycloak_mode_fails_closed_and_names_the_mode(template):
    resources, _, _ = render(template, IdentityProvider="keycloak")
    text, variables = resources["BackendInstance"]["Properties"]["UserData"]["Fn::Base64"]["Sub"]
    assert variables["IdpModeLines"] == "\nIDP_PROVIDER=keycloak"
    # Non-empty placeholders: the bootstrap app then builds an authenticator that
    # can verify nothing (302 for everyone) instead of running unauthenticated.
    for name in ("CognitoUserPool", "CognitoUserPoolClient", "CognitoUserPoolDomain",
                 "CognitoM2MClient"):
        assert variables[name] == "none-keycloak-mode"


# --------------------------------------------------------------------------- #
# ALB listener: simulated routing
# --------------------------------------------------------------------------- #
def _route(resources, path):
    """What the HTTPS listener does with ``path``: ('forward', tg) or ('fixed', code)."""
    rules = sorted((r["Properties"] for r in resources.values()
                    if r["Type"] == "AWS::ElasticLoadBalancingV2::ListenerRule"),
                   key=lambda p: int(p["Priority"]))
    for rule in rules:
        matched = True
        for cond in rule["Conditions"]:
            assert cond["Field"] == "path-pattern", cond
            values = cond["PathPatternConfig"]["Values"]
            # ALB: '*' = any run of characters, '?' = one, case-sensitive.
            matched &= any(fnmatch.fnmatchcase(path, v) for v in values)
        if matched:
            return _action(rule["Actions"][0])
    default = resources["HttpsListener"]["Properties"]["DefaultActions"][0]
    return _action(default)


def _action(action):
    if action["Type"] == "forward":
        return ("forward", action["TargetGroupArn"]["Ref"])
    return ("fixed", action["FixedResponseConfig"]["StatusCode"])


_TO_KEYCLOAK = [
    "/auth/realms/pii-firewall/protocol/openid-connect/auth",
    "/auth/realms/pii-firewall/protocol/openid-connect/token",
    "/auth/realms/pii-firewall/login-actions/authenticate",
    "/auth/realms/pii-firewall/.well-known/openid-configuration",
    "/auth/resources/abc12/login/keycloak.v2/css/styles.css",
]
_DENIED = [
    "/auth/admin", "/auth/admin/", "/auth/admin/master/console/",
    "/auth/admin/realms/pii-firewall/users",
    "/auth/realms/master", "/auth/realms/master/protocol/openid-connect/token",
    "/auth/realms/pii-firewall/clients-registrations/default",
    "/auth/realms/pii-firewall/../master/protocol/openid-connect/token",
    "/auth/resources/../admin/master/console/",
    "/auth", "/auth/", "/auth/welcome", "/auth/js/keycloak.js", "/auth/realms/other/x",
]
_APP = ["/", "/oauth2/idpresponse", "/chat", "/admin", "/admin/policies", "/upload",
        "/upload/123", "/health", "/logout", "/architecture", "/authx", "/authority"]


def test_only_the_realm_and_its_resources_reach_keycloak(template):
    resources, _, _ = render(template, **MODES["keycloak"])
    for path in _TO_KEYCLOAK:
        assert _route(resources, path) == ("forward", "KeycloakTargetGroup"), path
    for path in _DENIED:
        assert _route(resources, path) == ("fixed", "404"), path
    for path in _APP:
        assert _route(resources, path) == ("forward", "BackendTargetGroup"), path


def test_cognito_mode_routes_everything_to_the_backend(template):
    resources, _, _ = render(template, IdentityProvider="cognito")
    for path in _TO_KEYCLOAK + _APP:
        assert _route(resources, path) == ("forward", "BackendTargetGroup"), path


def test_listener_rule_priorities_are_unique_in_every_mode(template):
    for mode in MODES:
        resources, _, _ = render(template, **MODES[mode])
        prios = [int(r["Properties"]["Priority"]) for r in resources.values()
                 if r["Type"] == "AWS::ElasticLoadBalancingV2::ListenerRule"]
        assert len(prios) == len(set(prios)), mode
        for rname, r in resources.items():
            if (r["Type"] == "AWS::ElasticLoadBalancingV2::ListenerRule"
                    and rname.startswith("Keycloak")):
                conds = r["Properties"]["Conditions"]
                values = [v for c in conds
                          for v in c.get("PathPatternConfig", c.get("HttpHeaderConfig", {}))
                          .get("Values", [])]
                # ALB limits: 3 match evaluations per condition, 5 per rule, 5 wildcards.
                assert all(len(c.get("PathPatternConfig", c.get("HttpHeaderConfig", {}))
                               .get("Values", [])) <= 3 for c in conds), (mode, rname)
                assert len(values) <= 5, (mode, rname)
                assert sum(str(v).count("*") + str(v).count("?") for v in values) <= 5
                for c in r["Properties"]["Conditions"]:
                    for value in c.get("PathPatternConfig", {}).get("Values", []):
                        # Characters an ALB path pattern accepts.
                        assert re.fullmatch(r"[A-Za-z0-9_\-.$/~\"'@:+&*?]+", value), value


def test_the_keycloak_target_group_is_https_8443_with_a_realm_health_check(template):
    resources, _, _ = render(template, IdentityProvider="keycloak")
    tg = resources["KeycloakTargetGroup"]["Properties"]
    assert (tg["Protocol"], tg["Port"], tg["HealthCheckProtocol"]) == ("HTTPS", 8443, "HTTPS")
    assert tg["HealthCheckPath"] == "/auth/realms/pii-firewall/.well-known/openid-configuration"
    assert tg["Targets"] == [{"Id": {"Ref": "KeycloakInstance"}, "Port": 8443}]


# --------------------------------------------------------------------------- #
# Security groups, volumes, outputs
# --------------------------------------------------------------------------- #
def _sg_rules(resources, kind, group):
    inline_key = "SecurityGroupIngress" if kind == "ingress" else "SecurityGroupEgress"
    rtype = ("AWS::EC2::SecurityGroupIngress" if kind == "ingress"
             else "AWS::EC2::SecurityGroupEgress")
    rules = list(resources[group]["Properties"].get(inline_key, []))
    rules += [r["Properties"] for r in resources.values()
              if r["Type"] == rtype and r["Properties"]["GroupId"] == {"Ref": group}]
    return rules


def test_keycloak_accepts_8443_from_exactly_alb_backend_inference_and_vault(template):
    resources, _, _ = render(template, IdentityProvider="keycloak")
    rules = _sg_rules(resources, "ingress", "KeycloakSecurityGroup")
    assert all((int(r["FromPort"]), int(r["ToPort"])) == (8443, 8443) for r in rules)
    assert all("CidrIp" not in r and "CidrIpv6" not in r for r in rules)
    assert {r["SourceSecurityGroupId"]["Ref"] for r in rules} == {
        "AlbSecurityGroup", "BackendSecurityGroup", "PIIDetectionSecurityGroup",
        "VaultSecurityGroup"}
    # Each caller has a matching egress rule (egress is explicit on every group).
    for caller in ("AlbSecurityGroup", "BackendSecurityGroup", "PIIDetectionSecurityGroup",
                   "VaultSecurityGroup"):
        assert any(r.get("DestinationSecurityGroupId") == {"Ref": "KeycloakSecurityGroup"}
                   and int(r["FromPort"]) == 8443
                   for r in _sg_rules(resources, "egress", caller)), caller


def test_vault_8200_from_keycloak_exists_only_in_keycloak_mode(template):
    for mode, expected in (("cognito", {"BackendSecurityGroup"}),
                           ("keycloak", {"BackendSecurityGroup", "KeycloakSecurityGroup"})):
        resources, _, _ = render(template, **MODES[mode])
        rules = [r for r in _sg_rules(resources, "ingress", "VaultSecurityGroup")
                 if int(r["FromPort"]) <= 8200 <= int(r["ToPort"])]
        assert {r["SourceSecurityGroupId"]["Ref"] for r in rules} == expected, mode
    resources, _, _ = render(template, IdentityProvider="keycloak")
    egress = _sg_rules(resources, "egress", "KeycloakSecurityGroup")
    assert {(int(r["FromPort"]), r.get("DestinationSecurityGroupId", {}).get("Ref"))
            for r in egress if r["IpProtocol"] == "tcp" and int(r["FromPort"]) != 53} == {
        (8200, "VaultSecurityGroup"), (443, None)}


def test_nothing_opens_keycloaks_port_on_the_vault_host(template):
    """Keycloak has its own host, so nothing opens 8443 on the Vault host."""
    for mode in MODES:
        resources, _, _ = render(template, **MODES[mode])
        assert not [r for r in _sg_rules(resources, "ingress", "VaultSecurityGroup")
                    if int(r["FromPort"]) == 8443], mode
        assert not [r for r in _sg_rules(resources, "egress", "BackendSecurityGroup")
                    if int(r["FromPort"]) == 8443
                    and r.get("DestinationSecurityGroupId") == {"Ref": "VaultSecurityGroup"}]


def test_every_ebs_volume_is_encrypted_in_both_modes(template):
    for mode in ("cognito", "keycloak"):
        resources, _, _ = render(template, **MODES[mode])
        for name, res in resources.items():
            if res["Type"] == "AWS::EC2::Volume":
                assert res["Properties"]["Encrypted"] is True, name
            if res["Type"] == "AWS::EC2::Instance":
                for bdm in res["Properties"].get("BlockDeviceMappings", []):
                    assert bdm["Ebs"]["Encrypted"] is True, name
    resources, _, _ = render(template, IdentityProvider="keycloak")
    devices = [m["DeviceName"] for m in
               resources["KeycloakInstance"]["Properties"]["BlockDeviceMappings"]]
    assert devices == ["/dev/xvda", "/dev/sdf"]


def test_the_keycloak_host_is_private_and_its_role_is_ssm_artifacts_and_logs_only(template):
    resources, _, _ = render(template, IdentityProvider="keycloak")
    inst = resources["KeycloakInstance"]["Properties"]
    assert inst["SubnetId"] == {"Ref": "PrivateSubnetA"}
    assert "NetworkInterfaces" not in inst
    userdata = inst["UserData"]["Fn::Base64"]
    assert "bitnami" not in userdata.lower() and "password" not in userdata.lower()
    statements = [st for p in resources["KeycloakRole"]["Properties"]["Policies"]
                  for st in p["PolicyDocument"]["Statement"]]
    actions = {a for st in statements
               for a in ([st["Action"]] if isinstance(st["Action"], str) else st["Action"])}
    # SSM, a ReadOnly session on this stack's deploy-artifacts directory bucket, and
    # CloudWatch Logs on the host's own log group.
    assert all(a.split(":")[0] in ("ssm", "ssmmessages", "ec2messages", "logs")
               or a == "s3express:CreateSession" for a in actions)
    (logs,) = [st for st in statements if st.get("Sid") == "ShipOwnLogs"]
    assert logs["Resource"] == {"Sub": "arn:${AWS::Partition}:logs:${AWS::Region}:"
                                       "${AWS::AccountId}:log-group:/${AWS::StackName}/keycloak/*"}
    (session,) = [st for st in statements if st["Action"] == "s3express:CreateSession"]
    assert session["Resource"] == {"GetAtt": "ArtifactsBucket.Arn"}
    assert session["Condition"] == {"StringEquals": {"s3express:SessionMode": "ReadOnly"}}


def test_no_secret_shaped_outputs_in_keycloak_mode(template):
    _, outputs, _ = render(template, IdentityProvider="keycloak")
    for name, out in outputs.items():
        assert not re.search(r"secret|password", name, re.IGNORECASE), name
    issuer = outputs["KeycloakIssuer"]["Value"]
    assert issuer == {"Sub": "https://${ApplicationLoadBalancer.DNSName}/auth/realms/pii-firewall"}
