# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The VL host serves its models with vLLM (CPU backend) in two Docker containers.

Covers scripts/deploy.py step 12 (the systemd units it renders, the order of its SSM
commands, crash-loop and download failures, the span checker on the vision model), the
auth middleware's upstream map on the VL host, and scripts/vl-host/vl-setup.sh:
downloads without a token, weights that are never deleted except the one span checker
directory, and the convergence steps that remove an Ollama install and a separate
span checker server from a host.
"""
from __future__ import annotations

import re

import pytest

from deploy_test_support import (OUTPUTS, REPO_ROOT, FakeSession, SsmRecorder, load_deploy,
                                 make_args)

VL_SETUP = REPO_ROOT / "scripts" / "vl-host" / "vl-setup.sh"
DEPLOY_SRC = REPO_ROOT / "scripts" / "deploy.py"


@pytest.fixture(scope="module")
def deploy():
    return load_deploy("pii_fw_deploy_vllm")


@pytest.fixture
def rec(deploy, monkeypatch):
    monkeypatch.setattr(deploy.time, "sleep", lambda _s: None)
    return SsmRecorder(deploy, monkeypatch)


# --------------------------------------------------------------------------- #
# Pins
# --------------------------------------------------------------------------- #
def test_models_are_pinned_to_hugging_face_revisions(deploy):
    gemma, embed = deploy.VL_SERVERS["gemma"], deploy.VL_SERVERS["embed"]
    assert gemma["hf_repo"] == "google/gemma-4-E2B-it"
    assert gemma["hf_revision"] == "4adf15748de9e1a0097b6274cee9c15836c41c37"
    assert gemma["served_name"] == "gemma-4-e2b-it" == deploy.DEFAULT_VISION_MODEL_ID
    assert embed["hf_repo"] == "nomic-ai/nomic-embed-text-v1.5"
    assert re.fullmatch(r"[0-9a-f]{40}", embed["hf_revision"])
    assert embed["served_name"] == "nomic-embed-text-v1.5" == deploy.DEFAULT_EMBEDDING_MODEL_ID
    # The ONNX exports in the embedding repository are not downloaded.
    assert all("onnx" not in p for p in embed["hf_patterns"])


def test_the_vl_host_runs_the_vision_and_the_embedding_server_only(deploy):
    assert sorted(deploy.VL_SERVERS) == ["embed", "gemma"]
    # The low-confidence span check is a call to the vision model.
    assert deploy.DEFAULT_VERIFY_MODEL_ID == deploy.DEFAULT_VISION_MODEL_ID == "gemma-4-e2b-it"
    assert all(not s.get("gated") and "required_files" not in s
               for s in deploy.VL_SERVERS.values())


@pytest.mark.parametrize("name", ["gemma", "embed"])
def test_no_serving_container_gets_a_token(deploy, name):
    cmd = deploy.vllm_docker_command(deploy.VL_SERVERS[name])
    unit = deploy.vllm_systemd_unit(deploy.VL_SERVERS[name])
    assert "HF_HUB_OFFLINE=1" in cmd
    # The image budget flag ("max_soft_tokens") is a model setting, not a credential.
    budget = cmd[cmd.index("--mm-processor-kwargs") + 1] if "--mm-processor-kwargs" in cmd else None
    assert not any("TOKEN" in a.upper() for a in cmd if a != budget)
    assert "TOKEN" not in (unit.replace(budget, "") if budget else unit).upper()


def test_the_download_container_gets_no_token(setup_sh):
    body = _function(setup_sh, "run_job")
    assert "-e HF_HUB_DISABLE_IMPLICIT_TOKEN=1" in body
    assert "-e HF_REPO -e HF_REVISION -e HF_PATTERNS \\\n" in body
    assert "TOKEN" not in setup_sh.replace("HF_HUB_DISABLE_IMPLICIT_TOKEN", "")
    assert "secretsmanager" not in setup_sh and "token=" not in setup_sh
    assert ".huggingface/token" not in setup_sh and "huggingface-cli login" not in setup_sh


def test_no_token_value_is_in_the_scripts():
    text = DEPLOY_SRC.read_text(encoding="utf-8") + VL_SETUP.read_text(encoding="utf-8")
    assert not re.search(r"hf_[A-Za-z0-9]{30,}", text)
    assert "--hf-token\"" not in text and "'--hf-token'" not in text


@pytest.mark.parametrize("name, port", [("gemma", 8001), ("embed", 8003)])
def test_each_container_binds_loopback_only_and_reads_the_weights_read_only(deploy, name, port):
    server = deploy.VL_SERVERS[name]
    cmd = deploy.vllm_docker_command(server)
    assert cmd[:3] == ["/usr/bin/docker", "run", "--rm"]
    assert cmd[cmd.index("--network") + 1] == "host"
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--port") + 1] == str(port)
    assert not {"-p", "--publish", "-P", "--privileged"} & set(cmd)
    assert "seccomp=unconfined" not in " ".join(cmd)
    assert cmd[cmd.index("--cap-add") + 1] == "SYS_NICE"
    assert "HF_HUB_OFFLINE=1" in cmd and "VLLM_NO_USAGE_STATS=1" in cmd
    assert f"{deploy.VL_HF_DIR}:/models:ro" in cmd
    assert deploy.VLLM_IMAGE in cmd and "@sha256:" in deploy.VLLM_IMAGE
    model = cmd[cmd.index(deploy.VLLM_IMAGE) + 1]
    assert model.endswith(f"/snapshots/{server['hf_revision']}")
    assert cmd[cmd.index("--served-model-name") + 1] == server["served_name"]
    assert "--trust-remote-code" not in cmd


def test_gemma_serves_bf16_with_images_only(deploy):
    cmd = deploy.vllm_docker_command(deploy.VL_SERVERS["gemma"])
    assert cmd[cmd.index("--dtype") + 1] == "bfloat16"
    assert int(cmd[cmd.index("--max-model-len") + 1]) >= 4096
    limits = cmd[cmd.index("--limit-mm-per-prompt") + 1]
    assert limits == '{"image":1,"audio":0,"video":0}'


def _cpus(spec: str) -> set:
    out = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def test_the_two_servers_split_whole_cores_7_and_1_with_36_and_6_gib(deploy):
    servers = [deploy.VL_SERVERS[n] for n in ("gemma", "embed")]
    sets = [_cpus(s["cpuset"]) for s in servers]
    assert set.union(*sets) == set(range(16))
    assert sum(len(c) for c in sets) == 16, "cpusets overlap"
    for cpus in sets:  # vCPU n and n+8 are one core: whole cores only
        assert all((c + 8) % 16 in cpus for c in cpus)
    assert [len(c) // 2 for c in sets] == [7, 1]
    assert [s["memory"] for s in servers] == ["36g", "6g"]
    for server in servers:
        omp = _cpus(server["omp_bind"])
        assert omp <= _cpus(server["cpuset"]) and all(c < 8 for c in omp)


def test_the_embedding_server_is_a_pooling_model(deploy):
    cmd = deploy.vllm_docker_command(deploy.VL_SERVERS["embed"])
    assert cmd[cmd.index("--runner") + 1] == "pooling"


@pytest.mark.parametrize("name", ["gemma", "embed"])
def test_systemd_owns_the_container_lifecycle(deploy, name):
    server = deploy.VL_SERVERS[name]
    unit = deploy.vllm_systemd_unit(server)
    lines = unit.splitlines()
    exec_start = next(ln for ln in lines if ln.startswith("ExecStart="))
    assert exec_start.startswith("ExecStart=/usr/bin/docker run --rm --name "
                                 f"{server['container']} ")
    assert f"ExecStop=/usr/bin/docker stop -t 30 {server['container']}" in lines
    assert f"ExecStartPre=-/usr/bin/docker rm -f {server['container']}" in lines
    assert "Restart=always" in lines and "Requires=docker.service" in lines
    assert "%" not in exec_start and "$" not in exec_start


def test_the_json_argument_is_single_quoted_for_systemd(deploy):
    unit = deploy.vllm_systemd_unit(deploy.VL_SERVERS["gemma"])
    assert "--limit-mm-per-prompt '{\"image\":1,\"audio\":0,\"video\":0}'" in unit
    with pytest.raises(ValueError):
        deploy._systemd_arg("a'b")
    with pytest.raises(ValueError):
        deploy._systemd_arg("100%")


# --------------------------------------------------------------------------- #
# Middleware: two upstreams on the VL host
# --------------------------------------------------------------------------- #
def test_the_vl_middleware_routes_embeddings_to_8003(deploy):
    assert deploy.VL_UPSTREAM_ROUTES == "/v1/embeddings=http://127.0.0.1:8003"
    src = DEPLOY_SRC.read_text(encoding="utf-8")
    calls = [m.start() for m in re.finditer(r'label="Gemma-VL"', src)]
    assert len(calls) == 2
    for start in calls:
        window = src[start - 300:start + 200]
        assert "routes=VL_UPSTREAM_ROUTES" in window
        assert 'inference_unit=""' in window


def test_the_vl_middleware_install_exports_the_upstream_map(deploy, rec):
    deploy.install_auth_middleware(
        FakeSession(), load_args(deploy), "i-vl", app_dir=deploy.GEMMA_APP_DIR,
        inference_unit="", outputs=dict(OUTPUTS), m2m_client_id="m2m-client",
        label="Gemma-VL", routes=deploy.VL_UPSTREAM_ROUTES)
    (run,) = [r.text for r in rec.runs if "install.sh" in r.text and r.instance == "i-vl"]
    assert "export UPSTREAM_ROUTES='/v1/embeddings=http://127.0.0.1:8003'" in run
    assert "PREFIX" not in run
    assert "export M2M_ONLY_PATHS=''" in run
    assert "export INFERENCE_UNIT=''" in run


def load_args(deploy):
    return make_args(deploy)


# --------------------------------------------------------------------------- #
# Step 12 on a fake SSM
# --------------------------------------------------------------------------- #
def _vl_runs(rec):
    return [r.text for r in rec.runs if r.instance == "i-vl"]


def test_step_12_prepares_downloads_starts_and_smoke_tests_in_order(deploy, rec):
    deploy.deploy_gemma_model(FakeSession(), "i-vl", "i-backend")
    vl = _vl_runs(rec)
    order = []
    for text in vl:
        for key in ("vl-setup.sh' 'prepare'", "'start' 'image'", "'status' 'image'",
                    "'start' 'weights'", "'status' 'weights'", "'units'"):
            if key in text:
                order.append(key)
    assert order.index("vl-setup.sh' 'prepare'") < order.index("'start' 'image'")
    assert order.index("'status' 'image'") < order.index("'start' 'weights'")
    assert order[-1] == "'units'"
    weights = [t for t in vl if "'start' 'weights'" in t or "'status' 'weights'" in t]
    starts = [t for t in weights if "'start'" in t]
    assert len(starts) == 2
    assert not any("SECRET" in t or "TOKEN" in t for t in vl)
    assert any("export HF_REPO='google/gemma-4-E2B-it'" in t
               and "export HF_REVISION='4adf15748de9e1a0097b6274cee9c15836c41c37'" in t
               for t in weights)
    assert any("export HF_REPO='nomic-ai/nomic-embed-text-v1.5'" in t for t in weights)
    assert all(f"export IMAGE='{deploy.VLLM_IMAGE}'" in t for t in vl if "vl-setup.sh" in t)
    units = next(t for t in vl if "'units'" in t)
    assert ("export SERVERS='vl-gemma.service:vl-gemma:8001 "
            "vl-embed.service:vl-embed:8003'") in units
    backend = [r.text for r in rec.runs if r.instance == "i-backend"]
    health = [t for t in backend if "inference_health_check.py" in t]
    assert len(health) == 1 and "'/health'" in health[0]
    smoke = [t for t in backend if "vl_smoke_check.py" in t]
    assert len(smoke) == 1
    assert "'gemma-4-e2b-it' 'nomic-embed-text-v1.5'" in smoke[0]


def test_a_crash_loop_fails_step_12(deploy, rec):
    rec.responses["'units'"] = (
        "Failed", "VL_UNITS=FAIL server=vl-gemma.service reason=restarted restarts=1", "")
    with pytest.raises(deploy.StepError) as raised:
        deploy.deploy_gemma_model(FakeSession(), "i-vl", "i-backend")
    assert "reason=restarted" in str(raised.value)
    assert not any("vl_smoke_check.py" in r.text for r in rec.runs)


def test_a_failed_download_fails_step_12(deploy, rec):
    rec.responses["'status' 'image'"] = (
        "Success", "VL_JOB state=failed name=image rc=1 layers_pulled=3", "")
    with pytest.raises(deploy.StepError) as raised:
        deploy.deploy_gemma_model(FakeSession(), "i-vl", "i-backend")
    assert "state=failed" in str(raised.value)
    assert not any("'units'" in r.text for r in rec.runs)


def test_a_failed_smoke_check_fails_step_12(deploy, rec):
    rec.responses["vl_smoke_check.py"] = (
        "Failed", "VL_SMOKE=FAIL reason=embedding-dim-384", "")
    with pytest.raises(deploy.StepError) as raised:
        deploy.deploy_gemma_model(FakeSession(), "i-vl", "i-backend")
    assert "embedding-dim-384" in str(raised.value)


@pytest.mark.usefixtures("rec")
def test_a_running_download_is_polled_until_done(deploy, monkeypatch):
    answers = iter([
        ("Success", "VL_JOB state=running name=image layers_pulled=4", ""),
        ("Success", "VL_JOB state=running name=image layers_pulled=9", ""),
        ("Success", "VL_JOB state=done name=image layers_pulled=16", ""),
    ])
    real = deploy.ssm_run

    def fake(ssm, iid, cmds, timeout, comment="x"):
        if comment == "pii-fw-vl-status-image":
            return next(answers)
        return real(ssm, iid, cmds, timeout=timeout, comment=comment)

    monkeypatch.setattr(deploy, "ssm_run", fake)
    deploy._vl_wait_jobs(FakeSession().client("ssm"), "i-vl",
                         [("vLLM image", "image", {}, 600)])
    with pytest.raises(StopIteration):
        next(answers)


# --------------------------------------------------------------------------- #
# vl-setup.sh: Ollama removal (convergence) and readiness
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def setup_sh() -> str:
    return VL_SETUP.read_text(encoding="utf-8")


def _function(text: str, name: str) -> str:
    start = text.index(f"{name}() {{")
    return text[start:text.index("\n}\n", start)]


def test_prepare_removes_every_part_of_an_ollama_install(setup_sh):
    body = _function(setup_sh, "remove_ollama")
    assert "for unit in ollama.service vl-model.service" in body
    assert 'systemctl disable --now "$unit"' in body
    for path in ('"/etc/systemd/system/$unit"', '"/etc/systemd/system/$unit.d"',
                 '"/etc/systemd/system/$unit.pii-firewall.bak"',
                 "/usr/local/bin/ollama", "/usr/local/lib/ollama", "/usr/share/ollama",
                 "/root/.ollama", '"$APP_DIR/models"'):
        assert f"remove_path {path}" in body, path
    assert "userdel ollama" in body and "groupdel ollama" in body
    assert "pkill -x ollama" in body
    # The model directory named by the old units' OLLAMA_MODELS is read before the
    # units are deleted, and deleted only when it is a plain path this script owns.
    assert body.index("OLLAMA_MODELS=") < body.index("for unit in")
    assert 'if safe_model_dir "$dir"' in body


def test_a_vl_model_unit_is_removed_only_when_it_runs_ollama(setup_sh):
    body = _function(setup_sh, "remove_ollama")
    assert ('if [[ "$unit" == vl-model.service ]] && ! unit_runs_ollama "$unit"; then'
            in body)


def test_the_model_directory_check_keeps_the_weights_and_the_venv(setup_sh):
    body = _function(setup_sh, "safe_model_dir")
    for kept in ('"$HF_DIR"', '"$STATE_DIR"', '"$APP_DIR/venv"'):
        assert kept in body
    assert '*"/.."*' in body


def test_prepare_is_idempotent_by_construction(setup_sh):
    """Every removal is guarded by an existence check, and nothing is reloaded when
    nothing was removed."""
    assert 'if [[ -e "$1" || -L "$1" ]]; then' in _function(setup_sh, "remove_path")
    body = _function(setup_sh, "remove_ollama")
    assert "if id -u ollama" in body and "if getent group ollama" in body
    assert "if (( REMOVED > 0 )); then" in body
    assert "command -v docker" in _function(setup_sh, "cmd_prepare")


def test_units_restart_only_on_change_and_fail_fast_on_a_crash(setup_sh):
    body = _function(setup_sh, "cmd_units")
    assert 'if ! cmp -s "$STAGE/$unit" "/etc/systemd/system/$unit"; then' in body
    assert 'systemctl is-active --quiet "$unit"; then' in body
    assert "NRestarts" in body and "reason=restarted" in body
    assert "reason=not-running" in body and "container_state" in body
    assert "/health" in body and "reason=timeout" in body


def test_a_container_still_being_created_is_waited_for_not_failed(setup_sh):
    """On a new host `docker run` can need about a minute to create the container: a
    missing container stays pending up to CONTAINER_CREATE_TIMEOUT, a container that
    exists but is not running fails at once."""
    body = _function(setup_sh, "cmd_units")
    assert 'CONTAINER_CREATE_TIMEOUT:-240' in body
    assert '[[ "$state" == false ]]' in body and "reason=not-running" in body
    assert '[[ "$state" == missing ]]' in body and "reason=not-created" in body
    assert "SECONDS - start > 30" not in body


def test_downloads_run_in_the_pinned_image_without_tooling_on_the_host(setup_sh):
    body = _function(setup_sh, "run_job")
    assert 'docker pull "$IMAGE"' in body
    assert '--entrypoint python3 "$IMAGE" -c "$DOWNLOAD_PY"' in body
    assert "snapshot_download(repo_id=os.environ[\"HF_REPO\"], revision=os.environ[\"HF_REVISION\"]" \
        in setup_sh


def test_step_12_always_writes_the_checker_model():
    src = DEPLOY_SRC.read_text(encoding="utf-8")
    call = src[src.index("deploy_gemma_model(session, vl_id, check_host"):]
    call = call[:call.index("save_state()")]
    assert "verify_model=DEFAULT_VERIFY_MODEL_ID," in call
    assert "REMOVE_UNITS" not in src


# --------------------------------------------------------------------------- #
# vl-setup.sh: weights that are never deleted, and the span checker server removed
# --------------------------------------------------------------------------- #
def test_weights_under_the_hf_directory_are_never_removed(setup_sh):
    body = _function(setup_sh, "remove_path")
    guard = body.index('"$root"|"$root"/*|"$HF_DIR"|"$HF_DIR"/*)')
    assert guard < body.index("rm -rf"), "the HF guard must come before any delete"
    assert "return 0" in body[guard:body.index("rm -rf")]
    # remove_path and remove_checker_weights hold the only recursive deletes.
    assert setup_sh.count("rm -rf") == 2
    assert setup_sh.count('rm -rf -- "$CHECKER_MODEL_DIR"') == 1
    other_rm = [ln.strip() for ln in setup_sh.splitlines()
                if re.search(r"(?<!-)\brm\b", ln) and "rm -rf" not in ln
                and not ln.strip().startswith("#")]
    assert other_rm == ['rm -f -- "$CHECKER_MODEL_DIR"',
                        'docker rm -f "$CHECKER_CONTAINER" >/dev/null',
                        'rm -f "$STATE_DIR/$key.rc"'], other_rm


def test_the_checker_weights_are_the_one_directory_under_hf_that_is_deleted(setup_sh):
    """Exactly /opt/vl-model/hf/hub/models--google--gemma-3-4b-it: a fixed path, not
    built from any input, under a hub directory that must not lead elsewhere; a link
    there is removed, not followed."""
    assert ('\nCHECKER_MODEL_DIR="$HF_DIR/hub/models--google--gemma-3-4b-it"\n'
            in setup_sh)
    assert setup_sh.count("CHECKER_MODEL_DIR=") == 1
    assert '\nHF_DIR="$APP_DIR/hf"\n' in setup_sh
    body = _function(setup_sh, "remove_checker_weights")
    guard = body.index('[[ "$hub" == "$(readlink -m -- "$HF_DIR")/hub" ]] || die')
    link = body.index('if [[ -L "$CHECKER_MODEL_DIR" ]]; then\n    rm -f -- "$CHECKER_MODEL_DIR"')
    tree = body.index('elif [[ -d "$CHECKER_MODEL_DIR" ]]; then\n    rm -rf -- "$CHECKER_MODEL_DIR"')
    assert guard < link < tree
    # Every delete in the function names that one path.
    deletes = [ln.strip() for ln in body.splitlines() if re.search(r"\brm\b", ln)]
    assert deletes == ['rm -f -- "$CHECKER_MODEL_DIR"', 'rm -rf -- "$CHECKER_MODEL_DIR"']
    # remove_path still refuses everything under $HF_DIR, this path included.
    assert "remove_path \"$CHECKER_MODEL_DIR\"" not in setup_sh


def test_prepare_stops_disables_and_removes_the_checker_server(setup_sh):
    assert "\nCHECKER_UNIT=vl-verify.service\nCHECKER_CONTAINER=vl-verify\n" in setup_sh
    body = _function(setup_sh, "remove_checker")
    assert 'systemctl disable --now "$CHECKER_UNIT"' in body
    assert 'docker rm -f "$CHECKER_CONTAINER"' in body
    for path in ('"/etc/systemd/system/$CHECKER_UNIT"', '"/etc/systemd/system/$CHECKER_UNIT.d"',
                 '"/etc/systemd/system/multi-user.target.wants/$CHECKER_UNIT"'):
        assert f"remove_path {path}" in body, path
    assert body.index("disable --now") < body.index("remove_path") \
        < body.index("remove_checker_weights") < body.index("daemon-reload")
    prepare = _function(setup_sh, "cmd_prepare")
    assert prepare.index("remove_ollama") < prepare.index("remove_checker") \
        < prepare.index("dnf install")


def test_removing_the_checker_is_idempotent(setup_sh):
    body = _function(setup_sh, "remove_checker")
    assert 'if [[ -e "/etc/systemd/system/$CHECKER_UNIT" ]]; then' in body
    assert 'docker inspect "$CHECKER_CONTAINER" >/dev/null 2>&1; then' in body
    weights = _function(setup_sh, "remove_checker_weights")
    assert "else\n    return 0\n  fi" in weights
