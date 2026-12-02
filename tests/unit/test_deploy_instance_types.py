# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""
Keeps ``scripts/deploy.py``'s instance-type tables in sync with the CloudFormation
template.

WHY THIS FILE EXISTS
--------------------
The instance type for each tier is declared once in
``infra/pii-firewall-stack.yaml`` (as a parameter default), but deploy.py keeps its
own copy in ``TEMPLATE_DEFAULT_INSTANCE_TYPES`` -- it needs to know the type used on
the first stack create so its capacity-fallback logic can pick the next candidate.
Nothing enforced that the copy matched, so a right-sizing change applied only to the
template would leave deploy.py silently recreating the stack with the OLD type after
a capacity failure. These tests fail loudly on that drift.

The template is parsed with a loader that ignores CloudFormation's ``!Ref``-style
tags, so no AWS calls and no cfn tooling are involved.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TEMPLATE = _REPO_ROOT / "infra" / "pii-firewall-stack.yaml"
_DEPLOY = _REPO_ROOT / "scripts" / "deploy.py"


class _CfnLoader(yaml.SafeLoader):
    """SafeLoader that tolerates CloudFormation's short-form intrinsic tags."""


_CfnLoader.add_multi_constructor("!", lambda loader, suffix, node: None)


def _load_cfn_template(path: Path) -> dict:
    """Parse a CloudFormation template safely.

    ``yaml.safe_load`` cannot be used directly here: it rejects CloudFormation's
    short-form intrinsic tags (``!Ref``, ``!If``, ``!GetAtt`` ...). ``_CfnLoader``
    is a ``yaml.SafeLoader`` subclass whose multi-constructor discards those tags,
    so it constructs no arbitrary Python objects and is exactly as safe as
    ``safe_load``. Driving the loader directly -- rather than calling
    ``yaml.load(handle, Loader=_CfnLoader)`` -- is what ``yaml.load`` does
    internally, and avoids Bandit B506, which flags any ``yaml.load`` whose loader
    is not literally named ``SafeLoader``/``CSafeLoader`` and so cannot see that a
    subclass is safe.
    """
    with path.open() as handle:
        loader = _CfnLoader(handle)
        try:
            return loader.get_single_data()
        finally:
            loader.dispose()


@pytest.fixture(scope="module")
def template() -> dict:
    return _load_cfn_template(_TEMPLATE)


@pytest.fixture(scope="module")
def deploy_constants() -> dict:
    """Module-level constants from deploy.py, read without importing it (it pulls
    in boto3 and argparse machinery that the unit suite does not need)."""
    wanted = {
        "INSTANCE_FALLBACK_CHAIN",
        "TEMPLATE_DEFAULT_INSTANCE_TYPES",
        "INSTANCE_PARAM_BY_RESOURCE",
        "DEFAULT_VL_INSTANCE_TYPE",
    }
    found: dict = {}
    tree = ast.parse(_DEPLOY.read_text())
    for node in tree.body:
        targets = []
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            targets = [node.target.id]
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        for name in targets:
            if name in wanted and node.value is not None:
                found[name] = ast.literal_eval(node.value)
    missing = wanted - found.keys()
    assert not missing, f"could not read from deploy.py: {sorted(missing)}"
    return found


# --------------------------------------------------------------------------- #
# Template <-> deploy.py agreement
# --------------------------------------------------------------------------- #
def test_deploy_mirrors_every_template_instance_default(template, deploy_constants):
    params = template["Parameters"]
    mirror = deploy_constants["TEMPLATE_DEFAULT_INSTANCE_TYPES"]
    for param_name, expected in mirror.items():
        assert param_name in params, f"{param_name} is not a template parameter"
        assert params[param_name]["Default"] == expected, (
            f"{param_name}: template says {params[param_name]['Default']!r}, "
            f"deploy.py says {expected!r}"
        )


def test_every_instance_resource_is_mapped_to_its_parameter(template, deploy_constants):
    resources = template["Resources"]
    mapping = deploy_constants["INSTANCE_PARAM_BY_RESOURCE"]
    ec2 = {
        name
        for name, body in resources.items()
        if body.get("Type") == "AWS::EC2::Instance"
    }
    assert ec2 == set(mapping), f"EC2 instances {sorted(ec2)} vs mapped {sorted(mapping)}"
    for param in mapping.values():
        assert param in deploy_constants["TEMPLATE_DEFAULT_INSTANCE_TYPES"]


def test_each_default_type_has_a_capacity_fallback_chain(deploy_constants):
    """Without a chain entry, a capacity failure has no candidate to retry with."""
    chain = deploy_constants["INSTANCE_FALLBACK_CHAIN"]
    for param, instance_type in deploy_constants[
        "TEMPLATE_DEFAULT_INSTANCE_TYPES"
    ].items():
        assert instance_type in chain, (
            f"{param} defaults to {instance_type}, which has no "
            f"INSTANCE_FALLBACK_CHAIN entry"
        )
        assert chain[instance_type], f"{instance_type} has an empty fallback chain"


def test_constrained_instance_params_admit_their_whole_fallback_chain(
    template, deploy_constants
):
    """A retry candidate outside AllowedValues fails parameter validation.

    NatInstanceType is restricted to the families the Istanbul Local Zone actually
    offers, so the capacity-fallback loop can only retry with a type that both the
    zone has AND the template accepts. Any future AllowedValues list has to satisfy
    the same relationship.
    """
    chain = deploy_constants["INSTANCE_FALLBACK_CHAIN"]
    for param, default in deploy_constants["TEMPLATE_DEFAULT_INSTANCE_TYPES"].items():
        allowed = template["Parameters"][param].get("AllowedValues")
        if allowed is None:
            continue
        assert default in allowed, f"{param} default {default} is not in AllowedValues"
        missing = [t for t in chain[default] if t not in allowed]
        assert not missing, (
            f"{param} would reject fallback candidates {missing}; either add them to "
            f"AllowedValues or shorten INSTANCE_FALLBACK_CHAIN[{default!r}]"
        )

def test_vl_host_type_has_a_fallback_chain(deploy_constants):
    vl_type = deploy_constants["DEFAULT_VL_INSTANCE_TYPE"]
    assert vl_type in deploy_constants["INSTANCE_FALLBACK_CHAIN"]


# --------------------------------------------------------------------------- #
# vLLM CPU and memory split on the VL host
# --------------------------------------------------------------------------- #
def _cpus(spec: str) -> set:
    out: set = set()
    for part in spec.split(","):
        low, _, high = part.partition("-")
        out.update(range(int(low), int(high or low) + 1))
    return out


@pytest.fixture(scope="module")
def vl_servers():
    from deploy_test_support import load_deploy

    deploy = load_deploy("pii_fw_deploy_vl_split")
    return deploy, deploy.VL_SERVERS


def test_the_two_servers_use_disjoint_cores_of_the_16_vcpu_host(vl_servers):
    """vCPU n and n+8 are the two threads of core n on the m7i.4xlarge: vl-gemma gets
    cores 0-6, vl-embed core 7."""
    deploy, servers = vl_servers
    assert deploy.DEFAULT_VL_INSTANCE_TYPE == "m7i.4xlarge"
    assert sorted(servers) == ["embed", "gemma"]
    gemma, embed = (_cpus(servers[n]["cpuset"]) for n in ("gemma", "embed"))
    assert not gemma & embed
    assert gemma | embed == set(range(16))
    assert {c % 8 for c in gemma} == set(range(7)) and {c % 8 for c in embed} == {7}
    for server in servers.values():
        cpus = _cpus(server["cpuset"])
        cores = {c % 8 for c in cpus}
        assert cpus == {c + t for c in cores for t in (0, 8)}, server["unit"]
        # One OpenMP thread per physical core, inside the container's cpuset.
        omp = _cpus(server["omp_bind"])
        assert omp <= cpus and {c % 8 for c in omp} == cores and len(omp) == len(cores)


def test_the_container_limits_fit_in_64_gib_with_headroom(vl_servers):
    _, servers = vl_servers
    limits = {name: int(s["memory"].rstrip("g")) for name, s in servers.items()}
    # Two servers: 36 + 6 = 42 GiB of container limits, the rest for the host.
    assert limits == {"gemma": 36, "embed": 6}
    gemma = servers["gemma"]
    # BF16 weights (10.2 GB) + the KV cache must fit under the container limit, and
    # the limit sits above the measured peak (31 GiB).
    assert gemma["kv_cache_gib"] + 11 < int(gemma["memory"].rstrip("g"))
    assert int(gemma["memory"].rstrip("g")) > 31
    assert servers["embed"]["kv_cache_gib"] < int(servers["embed"]["memory"].rstrip("g"))


def test_the_split_reaches_the_container_command_lines(vl_servers):
    deploy, servers = vl_servers
    for server in servers.values():
        cmd = deploy.vllm_docker_command(server)
        assert f"VLLM_CPU_KVCACHE_SPACE={server['kv_cache_gib']}" in cmd
        assert f"VLLM_CPU_OMP_THREADS_BIND={server['omp_bind']}" in cmd
        assert cmd[cmd.index("--cpuset-cpus") + 1] == server["cpuset"]
        assert cmd[cmd.index("--memory") + 1] == server["memory"]
