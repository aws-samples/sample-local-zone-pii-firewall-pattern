# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The serving settings of vl-gemma live in one block of scripts/deploy.py.

``VL_GEMMA_SERVING`` holds the cores, KV cache, --max-model-len, --max-num-seqs,
--max-num-batched-tokens and the default image budget (--mm-processor-kwargs);
``vl_servers()`` turns any such block into the two servers' cpusets, OpenMP binding,
environment and flags. The defaults render the vl-gemma command line this deploy has
always written.
"""
from __future__ import annotations

import pytest
from deploy_test_support import load_deploy


@pytest.fixture(scope="module")
def deploy():
    return load_deploy("pii_fw_deploy_vl_serving")


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1] if name in cmd else None


def test_the_defaults_keep_the_current_vl_gemma_command(deploy):
    assert deploy.VL_GEMMA_SERVING == {
        "cores": 7, "kv_cache_gib": 8, "max_model_len": 8192, "max_num_seqs": None,
        "max_num_batched_tokens": None, "max_soft_tokens": 140}
    gemma = deploy.VL_SERVERS["gemma"]
    assert (gemma["cpuset"], gemma["omp_bind"], gemma["kv_cache_gib"]) == ("0-6,8-14", "0-6", 8)
    assert gemma["args"] == ["--dtype", "bfloat16", "--max-model-len", "8192",
                             "--limit-mm-per-prompt", '{"image":1,"audio":0,"video":0}',
                             "--mm-processor-kwargs", '{"max_soft_tokens":140}']
    embed = deploy.VL_SERVERS["embed"]
    assert (embed["cpuset"], embed["omp_bind"]) == ("7,15", "7")
    assert deploy.VL_SERVERS == deploy.vl_servers()


def test_every_setting_reaches_the_container_command(deploy):
    servers = deploy.vl_servers({"cores": 7, "kv_cache_gib": 4, "max_model_len": 4096,
                                 "max_num_seqs": 8, "max_num_batched_tokens": 4096,
                                 "max_soft_tokens": 140})
    cmd = deploy.vllm_docker_command(servers["gemma"])
    assert _flag(cmd, "--cpuset-cpus") == "0-6,8-14"
    assert "VLLM_CPU_OMP_THREADS_BIND=0-6" in cmd
    assert "VLLM_CPU_KVCACHE_SPACE=4" in cmd
    assert _flag(cmd, "--max-model-len") == "4096"
    assert _flag(cmd, "--max-num-seqs") == "8"
    assert _flag(cmd, "--max-num-batched-tokens") == "4096"
    assert _flag(cmd, "--mm-processor-kwargs") == '{"max_soft_tokens":140}'
    embed = deploy.vllm_docker_command(servers["embed"])
    assert _flag(embed, "--cpuset-cpus") == "7,15"
    assert "VLLM_CPU_OMP_THREADS_BIND=7" in embed


def test_a_setting_left_at_none_leaves_the_flag_out(deploy):
    servers = deploy.vl_servers({"max_soft_tokens": None})
    cmd = deploy.vllm_docker_command(servers["gemma"])
    for flag in ("--max-num-seqs", "--max-num-batched-tokens", "--mm-processor-kwargs"):
        assert flag not in cmd


def test_the_rendered_unit_accepts_every_setting(deploy):
    servers = deploy.vl_servers({"max_num_seqs": 16, "max_soft_tokens": 70})
    unit = deploy.vllm_systemd_unit(servers["gemma"])
    assert "--max-num-seqs 16" in unit
    assert "--mm-processor-kwargs '{\"max_soft_tokens\":70}'" in unit


@pytest.mark.parametrize("cores, gemma, embed", [
    (6, ("0-5,8-13", "0-5"), ("6-7,14-15", "6-7")),
    (7, ("0-6,8-14", "0-6"), ("7,15", "7")),
    (1, ("0,8", "0"), ("1-7,9-15", "1-7")),
])
def test_cores_are_split_whole(deploy, cores, gemma, embed):
    assert deploy.vl_cpu_split(cores) == {"gemma": gemma, "embed": embed}


@pytest.mark.parametrize("cores", [0, 8, 9])
def test_the_embedding_server_keeps_at_least_one_core(deploy, cores):
    with pytest.raises(ValueError):
        deploy.vl_cpu_split(cores)


@pytest.mark.parametrize("value", [100, 0, 2240])
def test_an_image_budget_vllm_would_reject_is_refused(deploy, value):
    with pytest.raises(ValueError):
        deploy.vl_servers({"max_soft_tokens": value})


# --------------------------------------------------------------------------- #
# The Backend's vision settings (one block, written to the Backend env file)
# --------------------------------------------------------------------------- #
def test_the_backend_vision_defaults_run_eight_pictures_and_one_page_at_once(deploy):
    assert deploy.BACKEND_VISION_SETTINGS == {
        "VISION_PICTURE_CONCURRENCY": 8, "VISION_PAGE_CONCURRENCY": 1}
    assert deploy.backend_vision_env() == {
        "VISION_PICTURE_CONCURRENCY": "8", "VISION_PAGE_CONCURRENCY": "1",
        "VISION_MAX_INFLIGHT": "128"}


def test_the_inflight_cap_follows_the_servers_max_num_seqs(deploy):
    assert deploy.backend_vision_env(serving={"max_num_seqs": 16})["VISION_MAX_INFLIGHT"] == "16"
    assert deploy.VLLM_CPU_DEFAULT_MAX_NUM_SEQS == 128


@pytest.mark.parametrize("settings", [{"VISION_PAGE_CONCURRENCY": 0}, {"VISION_PICTURE_CONCURRENCY": -1}])
def test_a_vision_setting_the_backend_would_not_accept_is_refused(deploy, settings):
    with pytest.raises(ValueError):
        deploy.backend_vision_env(settings)


def test_the_vision_settings_are_rewritten_on_the_backend(deploy, monkeypatch):
    from deploy_test_support import FakeSession, SsmRecorder

    rec = SsmRecorder(deploy, monkeypatch)
    monkeypatch.setattr(deploy, "BACKEND_VISION_SETTINGS", {
        "VISION_PICTURE_CONCURRENCY": 4, "VISION_PAGE_CONCURRENCY": 2})
    monkeypatch.setattr(deploy, "VL_GEMMA_SERVING", {**deploy.VL_GEMMA_SERVING, "max_num_seqs": 8})
    deploy.set_backend_vision_endpoint(FakeSession(), "i-backend", "i-vl", "gemma-4-e2b-it")
    (run,) = [r.text for r in rec.runs if r.instance == "i-backend"]
    for name, value in (("VISION_PICTURE_CONCURRENCY", "4"), ("VISION_PAGE_CONCURRENCY", "2"),
                        ("VISION_MAX_INFLIGHT", "8")):
        assert f"printf '{name}=%s\\n' '{value}' >> \"$ENVF\"" in run
        assert name in run.split("; do sed -i")[0], "an old line is deleted first"


def test_the_default_vision_settings_are_written_to_the_backend(deploy, monkeypatch):
    from deploy_test_support import FakeSession, SsmRecorder

    rec = SsmRecorder(deploy, monkeypatch)
    deploy.set_backend_vision_endpoint(FakeSession(), "i-backend", "i-vl", "gemma-4-e2b-it")
    (run,) = [r.text for r in rec.runs if r.instance == "i-backend"]
    assert "printf 'VISION_PICTURE_CONCURRENCY=%s\\n' '8'" in run
    assert "printf 'VISION_PAGE_CONCURRENCY=%s\\n' '1'" in run
    assert "printf 'VISION_MAX_INFLIGHT=%s\\n' '128'" in run
