# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Fakes for exercising scripts/deploy.py step functions without AWS.

``load_deploy()`` imports deploy.py as a module (it makes no AWS call at import).
``SsmRecorder`` replaces ``ssm_run`` / ``ssm_put_file`` / ``wait_for_ssm`` and keeps
every command list and every file blob a step would have sent, so a test can search
them. ``FakeSession`` answers the handful of non-SSM calls the steps make (EC2
describe, Cognito admin calls) and, if asked, hands out a known client secret from
``describe_user_pool_client`` so a test can prove it is never forwarded.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional


REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_PATH = REPO_ROOT / "scripts" / "deploy.py"

IPS = {
    "i-backend": "10.0.2.10",
    "i-gliner": "10.0.2.17",
    "i-vault": "10.0.2.200",
    "i-vl": "10.0.2.30",
    "i-keycloak": "10.0.2.50",
}

# A syntactically PEM-shaped public certificate. Only the markers are inspected.
FAKE_CA_PEM = (
    "-----BEGIN CERTIFICATE-----\n"
    + "MIIBfakeCAcertificateBodyForTestsOnly0000000000000000000000000000\n"
    + "-----END CERTIFICATE-----"
)


# Public PEM-shaped blocks for the keycloak-mode CSR / signed-certificate flow.
FAKE_CSR_PEM = (
    "-----BEGIN CERTIFICATE REQUEST-----\n"
    + "MIIBfakeCSRbodyForTestsOnly000000000000000000000000000000000000000\n"
    + "-----END CERTIFICATE REQUEST-----"
)
FAKE_LEAF_PEM = FAKE_CA_PEM.replace("fakeCA", "fakeLF")


def keycloak_tls_response() -> tuple:
    """What tls.sh tls prints in keycloak mode: two signed certs + the CA."""
    out = "".join(f"PIIFW_CERT_BEGIN {n}\n{FAKE_LEAF_PEM}\nPIIFW_CERT_END {n}\n"
                  for n in ("keycloak", "vault-client"))
    return ("Success", out + f"PIIFW_CA_CERT_BEGIN\n{FAKE_CA_PEM}\nPIIFW_CA_CERT_END\nTLS_OK\n", "")


TEMPLATE_PATH = REPO_ROOT / "infra" / "pii-firewall-stack.yaml"


def load_template() -> dict:
    """The CloudFormation template with ``!Ref X`` -> ``{"Ref": "X"}`` (and so on).

    A SafeLoader subclass driven directly, the same way
    tests/unit/test_stack_local_zone_layout.py reads the template.
    """
    import yaml

    class _CfnLoader(yaml.SafeLoader):
        pass

    def _tag(loader, suffix, node):
        if isinstance(node, yaml.ScalarNode):
            return {suffix: loader.construct_scalar(node)}
        if isinstance(node, yaml.SequenceNode):
            return {suffix: loader.construct_sequence(node, deep=True)}
        return {suffix: loader.construct_mapping(node, deep=True)}

    _CfnLoader.add_multi_constructor("!", _tag)
    with TEMPLATE_PATH.open(encoding="utf-8") as handle:
        loader = _CfnLoader(handle)
        try:
            return loader.get_single_data()
        finally:
            loader.dispose()


def load_deploy(name: str = "pii_fw_deploy_under_test"):
    spec = importlib.util.spec_from_file_location(name, DEPLOY_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def throwaway_secret() -> str:
    from throwaway import _throwaway_secret

    return _throwaway_secret()


class SsmRecorder:
    """Stands in for SSM. ``responses`` maps a substring of the joined command to a
    canned (status, stdout, stderr); anything else succeeds with every success
    marker the steps look for."""

    DEFAULT_OUT = "\n".join([
        "active", "TLS_OK", "DB_CREDS=vault", "RULESDB_ENABLED True",
        "RULESDB_CONN_OK", "VAULT_DB_CONFIG=kept", "VAULT_DB_CONFIGURED", "INFERENCE_HEALTH=PASS http=200", "GLINER_E2E=PASS x",
        "HEALTH_HTTP=200", "DENY_HTTP=302",
        # VL host (step 12): vl-setup.sh and the smoke check on the Backend.
        "VL_PREPARE=PASS removed=0 docker=25.0.8 cpu0_siblings=0,8",
        "VL_JOB state=done name=x", "VL_UNITS=PASS changed=none",
        # The span checker's snapshot: see SsmRecorder._snapshot.
        "VL_SMOKE=PASS picture_labels=0 embedding_dim=768",
        # HashiCorp Vault (step 6b) and the Backend's Vault check (step 7).
        "VAULT_INSTALLED version=2.2.1", "VAULT_INIT=existing", "VAULT_UNSEALED",
        "VAULT_CONFIGURED", "ROOT_TOKEN_REVOKED", "VAULT_CHECK_OK", "VAULT_WIRED",
        "VAULT_E2E=PASS", "DB_CREDS_OK", "DB_SELECT1_TLS_OK", "DB_ENV_WIRED",
        # LUKS volumes (steps 6c / 7b), one status line per volume name.
        "LUKS_STATUS=open name=pgsql type=LUKS2 cipher=aes-xts-plain64 mounted=/var/lib/pgsql",
        "FS=xfs /dev/mapper/piifw-pgsql",
        "LUKS_STATUS=open name=data type=LUKS2 cipher=aes-xts-plain64 "
        "mounted=/var/lib/pii-firewall",
        "FS=xfs /dev/mapper/piifw-data",
        # Keycloak mode (steps 6a / 6d / 6e / 6f / 14).
        f"PIIFW_CSR_BEGIN\n{FAKE_CSR_PEM}\nPIIFW_CSR_END",
        "CERT_INSTALLED name=keycloak", "CERT_INSTALLED name=vault-client",
        "VAULT_CERT_AUTH_CONFIGURED", "VAULT_JWT_CONFIGURED",
        "KEYCLOAK_INSTALLED version=26.8.1", "KEYCLOAK_DB_OK", "KEYCLOAK_STARTED",
        "KEYCLOAK_REALM_OK realm=pii-firewall", "IDP_SECRETS_IN_VAULT",
        "KEYCLOAK_CHECK_OK", "TEST_USER_OK", "IDP_ENV_OK",
        # Closing the old standalone data volumes before the migration update.
        "LUKS_CLOSED_FOR_MIGRATION", "LUKS_REOPENED",
        # GLiNER runtime decision + OCR service (step 11), OCR check (11c).
        "GLINER_DEPS=ok",
        "GLINER_RUNTIME_DECISION=onnx-fp32 model=urchade/gliner_multi_pii-v1 labels=37 "
        "samples=36 cached=0",
        "GLINER_SERVING_RUNTIME=onnx-fp32 restarted=1",
        "OCR_SETUP=PASS changed=1 port=8002 cache=21M",
        "OCR_E2E=PASS words=7 raw_ms=900 service_ms=800 client_ms=850 no_token=HTTP401 "
        "wrong_scope=HTTP401",
        "PD_MODEL_ID=urchade/gliner_multi_pii-v1", "PD_RUNTIME=onnx-fp32",
        "HOST_USAGE unit=pii-detect.service active=active mem_current_mib=1800 "
        "mem_peak_mib=2100 cpu_seconds=12.50",
        "HOST_USAGE unit=pii-detect-ocr.service active=active mem_current_mib=900 "
        "mem_peak_mib=1300 cpu_seconds=4.00",
        "HOST_USAGE host vcpus=8 mem_total_mib=15700 mem_available_mib=11000 load1=0.4",
        "OCR_RUNTIME paddle=3.2.2 mkldnn=1 threads=4",
        # Verified file delivery and the step 7 release switch.
        "ARTIFACTS_OK files=1", "APP_RELEASE=0123456789abcdef VENV=fedcba9876543210",
    ])

    def __init__(self, deploy, monkeypatch):
        self.runs: List[SimpleNamespace] = []
        self.puts: List[SimpleNamespace] = []
        self.responses: Dict[str, tuple] = {
            "tls.sh' tls": (
                "Success", f"PIIFW_CA_CERT_BEGIN\n{FAKE_CA_PEM}\nPIIFW_CA_CERT_END\nTLS_OK\n", ""
            ),
        }
        monkeypatch.setattr(deploy, "ssm_run", self._run)
        monkeypatch.setattr(deploy, "ssm_put_file", self._put)
        monkeypatch.setattr(deploy, "wait_for_ssm", lambda ssm, iid, timeout=600: None)
        monkeypatch.setattr(deploy.time, "sleep", lambda s: None)
        monkeypatch.setattr(deploy, "save_state", lambda: None)

    def _run(self, ssm, instance_id, commands, timeout=1800, comment=""):
        joined = "\n".join(commands)
        self.runs.append(SimpleNamespace(instance=instance_id, commands=list(commands),
                                         text=joined, comment=comment))
        for needle, answer in self.responses.items():
            if needle in joined:
                return answer
        return "Success", self.DEFAULT_OUT, ""

    def _put(self, ssm, instance_id, remote_path, data, mode="0644", comment="",
             inline=False):
        self.puts.append(SimpleNamespace(instance=instance_id, path=remote_path,
                                         data=bytes(data), mode=mode, inline=inline))

    # -- search helpers -----------------------------------------------------
    def everything(self) -> List[str]:
        """Every command text and every file blob (decoded) that would reach SSM."""
        out = [r.text for r in self.runs]
        out += [p.path for p in self.puts]
        out += [p.data.decode("utf-8", errors="replace") for p in self.puts]
        return out

    def puts_to(self, instance: str) -> Dict[str, SimpleNamespace]:
        return {p.path: p for p in self.puts if p.instance == instance}


# The data volume of each LUKS host: its /dev/sdf block device mapping.
DATA_VOLUMES = {
    "i-backend": "vol-0aaaaaaaaaaaaaaa1",
    "i-vault": "vol-0bbbbbbbbbbbbbbb2",
    "i-keycloak": "vol-0ccccccccccccccc3",
}


class _FakeEC2:
    def describe_instances(self, InstanceIds):
        iid = InstanceIds[0]
        mappings = [{"DeviceName": "/dev/xvda", "Ebs": {"VolumeId": "vol-0root000000000000"}}]
        if iid in DATA_VOLUMES:
            mappings.append({"DeviceName": "/dev/sdf", "Ebs": {"VolumeId": DATA_VOLUMES[iid]}})
        return {"Reservations": [{"Instances": [{
            "InstanceId": iid, "PrivateIpAddress": IPS.get(iid, "10.0.2.99"),
            "SubnetId": "subnet-priv", "ImageId": "ami-1", "SecurityGroups": [],
            "RootDeviceName": "/dev/xvda", "BlockDeviceMappings": mappings,
            "IamInstanceProfile": {"Arn": "arn:aws:iam::111122223333:instance-profile/"
                                          "pii-fw-PIIDetectionInstanceProfile-ABC"},
        }]}]}

    def describe_subnets(self, SubnetIds):
        return {"Subnets": [{"CidrBlock": "10.0.2.0/24"}]}

    def describe_vpcs(self, VpcIds):
        return {"Vpcs": [{"CidrBlock": "10.0.0.0/16"}]}


class _UsernameExistsError(Exception):
    """Stands in for ``cognito-idp``'s ``UsernameExistsException``."""


class _FakeCognito:
    def __init__(self, client_secret: Optional[str]):
        # Mirrors the boto3 client attribute ``client.exceptions.<Name>``.
        self.exceptions = SimpleNamespace(UsernameExistsException=_UsernameExistsError)
        self.client_secret = client_secret
        self.calls: List[str] = []

    def describe_user_pool_client(self, UserPoolId, ClientId):
        self.calls.append("describe_user_pool_client")
        return {"UserPoolClient": {"ClientId": ClientId, "ClientSecret": self.client_secret}}

    def admin_create_user(self, **kwargs):
        self.calls.append("admin_create_user")

    def admin_set_user_password(self, **kwargs):
        self.calls.append("admin_set_user_password")

    def admin_add_user_to_group(self, **kwargs):
        self.calls.append(f"admin_add_user_to_group:{kwargs.get('GroupName')}")


# A stack deployed with the older template: standalone data volumes.
LEGACY_STACK_RESOURCES = [
    {"LogicalResourceId": "BackendInstance", "PhysicalResourceId": "i-backend",
     "ResourceType": "AWS::EC2::Instance", "ResourceStatus": "UPDATE_COMPLETE"},
    {"LogicalResourceId": "VaultInstance", "PhysicalResourceId": "i-vault",
     "ResourceType": "AWS::EC2::Instance", "ResourceStatus": "UPDATE_COMPLETE"},
    {"LogicalResourceId": "BackendDataVolumeAttachment", "PhysicalResourceId": "att-1",
     "ResourceType": "AWS::EC2::VolumeAttachment", "ResourceStatus": "CREATE_COMPLETE"},
    {"LogicalResourceId": "VaultDataVolumeAttachment", "PhysicalResourceId": "att-2",
     "ResourceType": "AWS::EC2::VolumeAttachment", "ResourceStatus": "CREATE_COMPLETE"},
]


class _FakeCfn:
    def __init__(self, resources=None):
        self.resources = list(LEGACY_STACK_RESOURCES if resources is None else resources)

    def get_paginator(self, name):
        assert name == "list_stack_resources"
        pages = [{"StackResourceSummaries": self.resources}]
        return SimpleNamespace(paginate=lambda StackName: iter(pages))


class FakeSession:
    def __init__(self, client_secret: Optional[str] = None, stack_resources=None):
        self.ec2 = _FakeEC2()
        self.cognito = _FakeCognito(client_secret)
        self.cfn = _FakeCfn(stack_resources)
        self.ssm = SimpleNamespace()

    def client(self, name):
        return {"ec2": self.ec2, "cognito-idp": self.cognito,
                "cloudformation": self.cfn}.get(name, self.ssm)


OUTPUTS = {
    "CognitoUserPoolId": "eu-central-1_TestPool1",
    "CognitoUserPoolClientId": "browserclientid0000000000",
    "CognitoM2MClientId": "m2mclientid000000000000000",
    "CognitoDomain": "https://pii-firewall-dev-1.auth.eu-central-1.amazoncognito.com",
    "PrivateSubnetId": "subnet-priv",
    "VpcId": "vpc-1",
    "AppUrl": "https://app.example.test",
    "AdminAlertTopicArn": "arn:aws:sns:eu-central-1:111122223333:pii-firewall-admin-alerts-dev",
    "PublicSubnetId": "subnet-pub",
    "AlbDnsName": "pii-fw-alb-dev-1.eu-central-1.elb.amazonaws.com",
}

# A keycloak-mode stack: no Cognito outputs, the Keycloak host and its volume.
KEYCLOAK_OUTPUTS = {
    **{k: v for k, v in OUTPUTS.items() if not k.startswith("Cognito")},
    "IdentityProvider": "keycloak",
    "KeycloakInstanceId": "i-keycloak",
    "KeycloakIssuer": "https://app.example.test/auth/realms/pii-firewall",
}


def make_args(deploy, **overrides):
    args = SimpleNamespace(
        region="eu-central-1",
        torch_index=deploy.DEFAULT_TORCH_INDEX,
        gliner_model_id=deploy.DEFAULT_GLINER_MODEL_ID,
        gliner_runtime="auto",
        skip_app_deploy=False,
        environment="dev",
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args

