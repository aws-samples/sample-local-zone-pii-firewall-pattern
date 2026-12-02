#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# =============================================================================
# vl-setup.sh - converge the vision (VL) host: vLLM (CPU backend) in Docker.
#
# Run ON the VL instance as root (scripts/deploy.py step 12, via SSM). Works on a
# blank host and changes nothing on a converged one.
#
#   vl-setup.sh prepare          host size check, removal of an Ollama install and of
#                                a vl-verify span checker server the host may carry,
#                                Docker install + enable
#   vl-setup.sh start <job>      start a download job in the background (or report
#                                that it is running or done); jobs: image, weights
#   vl-setup.sh status <job>     one line about a job: state, progress
#   vl-setup.sh units            install the staged systemd units, (re)start the ones
#                                that changed or are not running, wait until every
#                                server answers /health
#
# Last line of each subcommand:
#   VL_PREPARE=PASS removed=<n> docker=<version> cpu0_siblings=<list>
#   VL_JOB state=<started|running|done|failed> name=<job> [progress]
#   VL_UNITS=PASS changed=<names|none> | VL_UNITS=FAIL server=<name> reason=<...>
#
# Weights are never deleted: remove_path refuses any path under $APP_DIR/hf, so a
# model directory there (models--*) stays whether this script downloaded it or not.
# The one exception is CHECKER_MODEL_DIR below, the weights of the vl-verify server
# that prepare removes; remove_checker_weights deletes exactly that path.
#
# Environment (set by deploy.py)
#   APP_DIR=/opt/vl-model     weights under $APP_DIR/hf (Hugging Face hub layout), job
#                             state and logs under $APP_DIR/state
#   IMAGE                     vLLM CPU image, pinned by digest (repo@sha256:...)
#   start/status weights:     HF_REPO, HF_REVISION, HF_PATTERNS (JSON list of
#                             allow patterns, [] for the whole repository). Every
#                             model is public; the download sends no token.
#   units:                    STAGE (holds the unit files), SERVERS (space-separated
#                             <unit>:<container>:<port>), HEALTH_TIMEOUT (1200)
#   prepare:                  MIN_VCPUS (16), MIN_MEM_KIB (62914560 = 60 GiB)
#
# Job output and logs stay on the host ($APP_DIR/state/<job>.log); the status line
# carries only states and counts.
# =============================================================================
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/vl-model}"
HF_DIR="$APP_DIR/hf"
STATE_DIR="$APP_DIR/state"
DONE_DIR="$HF_DIR/.complete"
SELF="$(readlink -f "$0")"

log() { printf '[vl-setup] %s\n' "$*"; }
die() { printf '[vl-setup][ERROR] %s\n' "$*" >&2; exit 1; }

# ----------------------------------------------------------------------------- prepare
REMOVED=0
remove_path() {  # <path>: delete a file or directory if present, count it
  local real root
  real="$(readlink -m -- "$1")"
  root="$(readlink -m -- "$HF_DIR")"
  case "$real" in
    "$root"|"$root"/*|"$HF_DIR"|"$HF_DIR"/*)
      log "left $1 in place (model weights are never removed)"
      return 0
      ;;
  esac
  if [[ -e "$1" || -L "$1" ]]; then
    rm -rf -- "$1"
    REMOVED=$((REMOVED + 1))
    log "removed $1"
  fi
}

# A model directory named by an old unit's OLLAMA_MODELS is deleted only when it is a
# plain path under $APP_DIR or /usr/share, and never the weights, state or venv
# directories this host uses now.
safe_model_dir() {
  local dir="$1"
  [[ "$dir" =~ ^(/opt/vl-model|/usr/share/ollama)(/[A-Za-z0-9._-]+)+$ ]] || return 1
  [[ "$dir" != *"/.."* && "$dir" != *"/./"* ]] || return 1
  case "$dir" in
    "$HF_DIR"|"$HF_DIR"/*|"$STATE_DIR"|"$STATE_DIR"/*|"$APP_DIR/venv"|"$APP_DIR/venv"/*) return 1 ;;
  esac
  return 0
}

unit_runs_ollama() {  # <unit>
  grep -qs -i ollama "/etc/systemd/system/$1" "/etc/systemd/system/$1.d/"*.conf
}

remove_ollama() {
  local unit dir dirs
  # Model directories the old units pointed at, read before the units are deleted.
  dirs="$(grep -h -s -o 'OLLAMA_MODELS=[^" ]*' \
            /etc/systemd/system/ollama.service /etc/systemd/system/ollama.service.d/*.conf \
            /etc/systemd/system/vl-model.service /etc/systemd/system/vl-model.service.d/*.conf \
          | cut -d= -f2- | sort -u || true)"
  for unit in ollama.service vl-model.service; do
    if [[ "$unit" == vl-model.service ]] && ! unit_runs_ollama "$unit"; then
      continue
    fi
    if [[ -e "/etc/systemd/system/$unit" || -e "/usr/lib/systemd/system/$unit" ]]; then
      systemctl disable --now "$unit" >/dev/null 2>&1 || true
    fi
    remove_path "/etc/systemd/system/$unit"
    remove_path "/etc/systemd/system/$unit.d"
    remove_path "/etc/systemd/system/$unit.pii-firewall.bak"
    remove_path "/etc/systemd/system/multi-user.target.wants/$unit"
    remove_path "/etc/systemd/system/default.target.wants/$unit"
  done
  if pgrep -x ollama >/dev/null 2>&1; then
    pkill -x ollama || true
    REMOVED=$((REMOVED + 1))
    log "stopped a running ollama process"
  fi
  remove_path /usr/local/bin/ollama
  remove_path /usr/local/lib/ollama
  if id -u ollama >/dev/null 2>&1; then
    userdel ollama
    REMOVED=$((REMOVED + 1))
    log "removed user ollama"
  fi
  if getent group ollama >/dev/null 2>&1; then
    groupdel ollama
    REMOVED=$((REMOVED + 1))
    log "removed group ollama"
  fi
  remove_path /usr/share/ollama
  remove_path /root/.ollama
  remove_path "$APP_DIR/models"
  for dir in $dirs; do
    if safe_model_dir "$dir"; then
      remove_path "$dir"
    else
      log "left $dir in place (not a model directory this script deletes)"
    fi
  done
  if (( REMOVED > 0 )); then
    systemctl daemon-reload
    systemctl reset-failed >/dev/null 2>&1 || true
  fi
}

# The span checker runs on the vision server (vl-gemma), so a separate vl-verify
# server is not part of this host: its unit and container are removed, and its
# weights directory, the only directory under $HF_DIR this script deletes.
CHECKER_UNIT=vl-verify.service
CHECKER_CONTAINER=vl-verify
CHECKER_MODEL_DIR="$HF_DIR/hub/models--google--gemma-3-4b-it"

remove_checker_weights() {  # deletes CHECKER_MODEL_DIR and nothing else
  local hub
  # The hub directory must be a plain directory of $HF_DIR, so the path below cannot
  # lead anywhere else. A symbolic link at CHECKER_MODEL_DIR is removed, not followed.
  hub="$(readlink -m -- "$HF_DIR/hub")"
  [[ "$hub" == "$(readlink -m -- "$HF_DIR")/hub" ]] || die "$HF_DIR/hub is not a directory of $HF_DIR"
  if [[ -L "$CHECKER_MODEL_DIR" ]]; then
    rm -f -- "$CHECKER_MODEL_DIR"
  elif [[ -d "$CHECKER_MODEL_DIR" ]]; then
    rm -rf -- "$CHECKER_MODEL_DIR"
  else
    return 0
  fi
  REMOVED=$((REMOVED + 1))
  log "removed $CHECKER_MODEL_DIR"
}

remove_checker() {
  local reload=0
  if [[ -e "/etc/systemd/system/$CHECKER_UNIT" ]]; then
    systemctl disable --now "$CHECKER_UNIT" >/dev/null 2>&1 || true
    reload=1
  fi
  if command -v docker >/dev/null 2>&1 \
     && docker inspect "$CHECKER_CONTAINER" >/dev/null 2>&1; then
    docker rm -f "$CHECKER_CONTAINER" >/dev/null
    REMOVED=$((REMOVED + 1))
    log "removed container $CHECKER_CONTAINER"
  fi
  remove_path "/etc/systemd/system/$CHECKER_UNIT"
  remove_path "/etc/systemd/system/$CHECKER_UNIT.d"
  remove_path "/etc/systemd/system/multi-user.target.wants/$CHECKER_UNIT"
  remove_checker_weights
  if (( reload == 1 )); then
    systemctl daemon-reload
    systemctl reset-failed "$CHECKER_UNIT" >/dev/null 2>&1 || true
  fi
}

cmd_prepare() {
  local vcpus mem_kib siblings
  vcpus="$(nproc --all)"
  mem_kib="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)"
  # The CPU and memory split of the two servers is written for 16 vCPUs / 64 GiB.
  (( vcpus >= ${MIN_VCPUS:-16} )) || die "this host has $vcpus vCPUs; the vLLM split needs ${MIN_VCPUS:-16}"
  (( mem_kib >= ${MIN_MEM_KIB:-62914560} )) || die "this host has ${mem_kib} KiB of memory; the vLLM split needs 60 GiB"
  siblings="$(cat /sys/devices/system/cpu/cpu0/topology/thread_siblings_list 2>/dev/null || echo unknown)"

  remove_ollama
  remove_checker

  if ! command -v docker >/dev/null 2>&1; then
    log "installing docker"
    dnf install -y -q docker >/dev/null
  fi
  systemctl enable --now docker >/dev/null 2>&1
  systemctl is-active --quiet docker || die "docker.service is not active"
  install -d -m 0755 "$APP_DIR" "$HF_DIR" "$DONE_DIR"
  install -d -m 0700 "$STATE_DIR"
  echo "VL_PREPARE=PASS removed=$REMOVED docker=$(docker version --format '{{.Server.Version}}' 2>/dev/null || echo unknown) cpu0_siblings=$siblings"
}

# -------------------------------------------------------------------------------- jobs
weights_marker() {
  : "${HF_REPO:?HF_REPO is required}" "${HF_REVISION:?HF_REVISION is required}"
  echo "$DONE_DIR/${HF_REPO//\//--}@${HF_REVISION}"
}

job_done() {  # <job>
  case "$1" in
    image) docker image inspect "${IMAGE:?IMAGE is required}" >/dev/null 2>&1 ;;
    weights) [[ -f "$(weights_marker)" ]] ;;
    *) die "unknown job $1" ;;
  esac
}

job_key() {  # <job>: state file name; one per weights repository and revision
  if [[ "$1" == weights ]]; then
    basename "$(weights_marker)"
  else
    echo "$1"
  fi
}

# Downloads run inside the pinned image, so the host needs no Python tooling. The
# repository, revision and patterns reach the Python code as environment variables.
# Every model is public: HF_HUB_DISABLE_IMPLICIT_TOKEN=1 makes sure no token is sent.
DOWNLOAD_PY='import json, os
from huggingface_hub import snapshot_download
patterns = json.loads(os.environ["HF_PATTERNS"] or "[]") or None
path = snapshot_download(repo_id=os.environ["HF_REPO"], revision=os.environ["HF_REVISION"],
                         allow_patterns=patterns)
print("SNAPSHOT", path)'

run_job() {  # <job>: the body of a background job, retried 3 times
  local job="$1" attempt
  for attempt in 1 2 3; do
    case "$job" in
      image)
        if docker pull "$IMAGE" && docker image inspect "$IMAGE" >/dev/null; then
          return 0
        fi
        ;;
      weights)
        if docker run --rm --network host -v "$HF_DIR:/hf" -e HF_HOME=/hf \
             -e HF_HUB_DISABLE_TELEMETRY=1 -e HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
             -e HF_REPO -e HF_REVISION -e HF_PATTERNS \
             --entrypoint python3 "$IMAGE" -c "$DOWNLOAD_PY"; then
          touch "$(weights_marker)"
          return 0
        fi
        ;;
    esac
    log "attempt $attempt of job $job returned non-zero"
    sleep 30
  done
  return 1
}

job_alive() {  # <key>: the job's pid file names a live vl-setup.sh process
  local pid
  pid="$(cat "$STATE_DIR/$1.pid" 2>/dev/null || true)"
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null \
    && grep -qs vl-setup.sh "/proc/$pid/cmdline"
}

cmd_start() {  # <job>
  local job="$1" key
  key="$(job_key "$job")"
  if job_done "$job"; then
    echo "VL_JOB state=done name=$key"
    return 0
  fi
  if job_alive "$key"; then
    echo "VL_JOB state=running name=$key"
    return 0
  fi
  rm -f "$STATE_DIR/$key.rc"
  # setsid + redirected descriptors: the job outlives this SSM command, and a later
  # deploy finds it by its pid file instead of starting a second one.
  setsid bash "$SELF" run-job "$job" "$STATE_DIR/$key.rc" \
    > "$STATE_DIR/$key.log" 2>&1 < /dev/null &
  echo $! > "$STATE_DIR/$key.pid"
  echo "VL_JOB state=started name=$key"
}

dir_mib() {  # <dir>: size in MiB, 0 when absent
  local bytes
  bytes="$(du -sb "$1" 2>/dev/null | cut -f1 || true)"
  echo $(( ${bytes:-0} / 1048576 ))
}

cmd_status() {  # <job>
  local job="$1" key progress rc
  key="$(job_key "$job")"
  if [[ "$job" == image ]]; then
    progress="layers_pulled=$(grep -c 'Pull complete' "$STATE_DIR/$key.log" 2>/dev/null || true)"
  else
    progress="downloaded_mib=$(dir_mib "$HF_DIR/hub/models--${HF_REPO//\//--}")"
  fi
  if job_done "$job"; then
    echo "VL_JOB state=done name=$key $progress"
  elif job_alive "$key"; then
    echo "VL_JOB state=running name=$key $progress"
  else
    rc="$(cat "$STATE_DIR/$key.rc" 2>/dev/null || echo none)"
    echo "VL_JOB state=failed name=$key rc=$rc $progress"
  fi
}

# ------------------------------------------------------------------------------- units
container_state() {  # <container>: true (running), false (created but not running) or missing
  docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null || echo missing
}

cmd_units() {
  : "${STAGE:?STAGE is required}" "${SERVERS:?SERVERS is required}"
  local spec unit container port changed=() reload=0 start base_restarts
  declare -A base
  for spec in $SERVERS; do
    IFS=: read -r unit container port <<< "$spec"
    [[ -f "$STAGE/$unit" ]] || die "staged unit $STAGE/$unit is missing"
    if ! cmp -s "$STAGE/$unit" "/etc/systemd/system/$unit"; then
      install -m 0644 "$STAGE/$unit" "/etc/systemd/system/$unit"
      changed+=("$unit")
      reload=1
    fi
  done
  (( reload == 0 )) || systemctl daemon-reload
  for spec in $SERVERS; do
    IFS=: read -r unit container port <<< "$spec"
    systemctl enable "$unit" >/dev/null 2>&1
    if [[ " ${changed[*]:-} " == *" $unit "* ]] || ! systemctl is-active --quiet "$unit"; then
      log "starting $unit"
      systemctl restart "$unit"
    fi
    base[$unit]="$(systemctl show -p NRestarts --value "$unit")"
  done

  # Ready = /health answers 200. A unit that is not active, a container that exists
  # but is not running, a container still missing after CONTAINER_CREATE_TIMEOUT
  # seconds (on a new host `docker run` can need about a minute to create it) or a
  # restart count above the one read after the start is a FAILURE at once: a crash
  # loop must not look like a server that is still loading its weights.
  start=$SECONDS
  local pending="$SERVERS" next active restarts code state
  local create_timeout="${CONTAINER_CREATE_TIMEOUT:-240}"
  while [[ -n "${pending// /}" ]]; do
    next=""
    for spec in $pending; do
      IFS=: read -r unit container port <<< "$spec"
      active="$(systemctl is-active "$unit" || true)"
      restarts="$(systemctl show -p NRestarts --value "$unit")"
      base_restarts="${base[$unit]}"
      if (( restarts > base_restarts )); then
        echo "VL_UNITS=FAIL server=$unit reason=restarted restarts=$restarts"
        return 1
      fi
      if [[ "$active" != active ]]; then
        echo "VL_UNITS=FAIL server=$unit reason=not-running unit=$active"
        return 1
      fi
      state="$(container_state "$container")"
      if [[ "$state" == false ]]; then
        echo "VL_UNITS=FAIL server=$unit reason=not-running container=$container"
        return 1
      fi
      if [[ "$state" == missing ]]; then
        if (( SECONDS - start > create_timeout )); then
          echo "VL_UNITS=FAIL server=$unit reason=not-created container=$container seconds=$create_timeout"
          return 1
        fi
        next+=" $spec"
        continue
      fi
      code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://127.0.0.1:$port/health" || true)"
      if [[ "$code" == 200 ]]; then
        log "$unit healthy on 127.0.0.1:$port after $((SECONDS - start)) s"
      else
        next+=" $spec"
      fi
    done
    pending="$next"
    if [[ -n "${pending// /}" ]]; then
      if (( SECONDS - start > ${HEALTH_TIMEOUT:-1200} )); then
        echo "VL_UNITS=FAIL server=${pending# } reason=timeout seconds=${HEALTH_TIMEOUT:-1200}"
        return 1
      fi
      sleep 10
    fi
  done
  local list="${changed[*]:-}"
  [[ -n "$list" ]] || list=none
  echo "VL_UNITS=PASS changed=${list// /,}"
}

# -------------------------------------------------------------------------------- main
[[ "${EUID:-$(id -u)}" -eq 0 ]] || die "must run as root"
case "${1:-}" in
  prepare) cmd_prepare ;;
  start) cmd_start "${2:?job name}" ;;
  status) cmd_status "${2:?job name}" ;;
  run-job)
    job_rc=0
    run_job "${2:?job name}" || job_rc=$?
    echo "$job_rc" > "${3:?rc file}"
    ;;
  units) cmd_units ;;
  *) die "usage: vl-setup.sh prepare | start <job> | status <job> | units" ;;
esac
