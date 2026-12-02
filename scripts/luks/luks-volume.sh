#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# =============================================================================
# luks-volume.sh - LUKS2/dm-crypt data volumes whose key lives in HashiCorp Vault.
#
# Installed as /usr/local/sbin/pii-firewall-luks by scripts/deploy.py and driven by
# the template unit pii-firewall-luks@<name>.service. Each volume has a root-only
# config file /etc/pii-firewall/luks/<name>.conf (public values only):
#
#   VOLUME_ID=vol-0123456789abcdef0     EBS volume id of the instance's /dev/sdf
#                                       mapping (resolved via the NVMe serial)
#   MOUNTPOINT=/var/lib/pgsql
#   KEY_SOURCE=vault-approle | backend-m2m | vault-cert
#   VAULT_KEY_PATH=pii-firewall/luks/vault
#   OWNER=postgres:postgres             optional; applied when the user exists
#   DIR_MODE=0700
#   SERVICE=postgresql.service          the unit that needs the volume
#   VAULT_URL=https://10.0.2.101:8200   vault-cert only: the Vault API
#   CERT_NAME=keycloak                  vault-cert only: $TLS_DIR/<name>.{crt,key}
#   CERT_ROLE=keycloak-host             vault-cert only: Vault cert auth role
#
# The key never touches disk: it is fetched from Vault and piped straight into
# `cryptsetup ... --key-file=-`. Key sources:
#   vault-approle  the Vault host itself: AppRole login on https://127.0.0.1:8200
#                  with the loopback-bound role id / secret id that
#                  scripts/vault/vault-setup.sh wrote under /etc/pii-firewall/vault.
#   backend-m2m    the Backend: luks_key.py (in the app venv) mints the Backend's
#                  IdP M2M token (Cognito or Keycloak), logs in to Vault with it and
#                  prints the key.
#   vault-cert     the Keycloak host (keycloak mode): Vault TLS-certificate login with
#                  the host's own key (CN pii-firewall-keycloak, token bound to its
#                  IP), then a read of its one LUKS key. curl + jq only; the token
#                  travels in a header read from a pipe, never on a command line.
#
# Subcommands
#   setup <name>   Deploy time. Converges from any state; the decision table is
#                  scripts/luks/luks_decide.py (unit-tested):
#                    - Vault unreachable / refusing, or no key at the path: refuse,
#                      touch nothing.
#                    - LUKS header the key in Vault opens: open it (never reformat).
#                    - LUKS header the key in Vault does NOT open (the Vault that keyed
#                      it was replaced and re-initialised, so that key is gone):
#                      one WARN line naming the volume, then reformat it as a NEW
#                      LUKS2 volume with the current key. Its old data is discarded.
#                    - no signature at all: format (first use).
#                    - any other signature (a file system with data): refuse.
#                  Format = LUKS2, aes-xts-plain64, 512-bit key, argon2id, XFS; on a
#                  (re)format any existing contents of MOUNTPOINT on the root volume
#                  are copied onto it and the old directory is kept as
#                  MOUNTPOINT.pre-luks.<timestamp>. Then opens + mounts it. The key is
#                  read from Vault ONCE per run, so a Vault blip between two reads
#                  can never make a good volume look "wrong-keyed".
#                  Prints LUKS_FORMATTED|LUKS_REFORMATTED|LUKS_EXISTING, LUKS_MIGRATED
#                  and LUKS_OPEN.
#   open <name>    Boot time (ExecStart of the unit). Retries until Vault answers
#                  (OPEN_TIMEOUT seconds, default 900), then opens and mounts. Never
#                  formats. If it fails the unit fails and SERVICE does not start.
#   close <name>   Unmount and close (ExecStop of the unit).
#   status <name>  Prints LUKS_STATUS=open type=<luks2> cipher=<...> mounted=<dir>
#                  or LUKS_STATUS=locked. Never prints key material.
# =============================================================================
set -euo pipefail
umask 077

CONF_DIR="${CONF_DIR:-/etc/pii-firewall/luks}"
VAULT_STATE_DIR="${VAULT_STATE_DIR:-/etc/pii-firewall/vault}"
TLS_DIR="${TLS_DIR:-/etc/pii-firewall/tls}"
KEY_HELPER="${KEY_HELPER:-/usr/local/lib/pii-firewall/luks_key.py}"
BACKEND_PYTHON="${BACKEND_PYTHON:-/opt/pii-firewall/venv/bin/python3}"
BACKEND_ENV_FILE="${BACKEND_ENV_FILE:-/etc/pii-firewall.env}"
OPEN_TIMEOUT="${OPEN_TIMEOUT:-900}"
DECIDE="${DECIDE:-/usr/local/lib/pii-firewall/luks_decide.py}"
RUN_DIR=/run/pii-firewall-luks
# A base64 key of 64 random bytes is 88 characters; anything shorter is refused.
MIN_KEY_CHARS=64

die() { printf '[luks][ERROR] %s\n' "$*" >&2; exit 1; }
log() { printf '[luks] %s\n' "$*" >&2; }

load_conf() {
  NAME="${1:-}"
  [[ "$NAME" =~ ^[a-z][a-z0-9-]{0,30}$ ]] || die "bad volume name '$NAME'"
  local conf="$CONF_DIR/$NAME.conf" line key value
  [[ -f "$conf" ]] || die "missing $conf"
  VOLUME_ID="" MOUNTPOINT="" KEY_SOURCE="" VAULT_KEY_PATH="" OWNER="" DIR_MODE="0700" SERVICE=""
  VAULT_URL="" CERT_NAME="" CERT_ROLE=""
  # Parsed, not sourced: the file is data, never executed.
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    key="${line%%=*}"
    value="${line#*=}"
    case "$key" in
      VOLUME_ID) VOLUME_ID="$value" ;;
      MOUNTPOINT) MOUNTPOINT="$value" ;;
      KEY_SOURCE) KEY_SOURCE="$value" ;;
      VAULT_KEY_PATH) VAULT_KEY_PATH="$value" ;;
      OWNER) OWNER="$value" ;;
      DIR_MODE) DIR_MODE="$value" ;;
      SERVICE) SERVICE="$value" ;;
      VAULT_URL) VAULT_URL="$value" ;;
      CERT_NAME) CERT_NAME="$value" ;;
      CERT_ROLE) CERT_ROLE="$value" ;;
      *) die "unknown key '$key' in $conf" ;;
    esac
  done < "$conf"
  [[ "$VOLUME_ID" =~ ^vol-[0-9a-f]{8,17}$ ]] || die "bad VOLUME_ID"
  [[ "$MOUNTPOINT" =~ ^/var/lib/[a-z][a-z0-9_-]*$ ]] || die "bad MOUNTPOINT"
  [[ "$KEY_SOURCE" == vault-approle || "$KEY_SOURCE" == backend-m2m || "$KEY_SOURCE" == vault-cert ]] \
    || die "bad KEY_SOURCE"
  if [[ "$KEY_SOURCE" == vault-cert ]]; then
    [[ "$VAULT_URL" =~ ^https://([0-9]{1,3}\.){3}[0-9]{1,3}:8200$ ]] || die "bad VAULT_URL"
    [[ "$CERT_NAME" =~ ^[a-z][a-z0-9-]{0,30}$ ]] || die "bad CERT_NAME"
    [[ "$CERT_ROLE" =~ ^[a-z][a-z0-9-]{0,62}$ ]] || die "bad CERT_ROLE"
  fi
  [[ "$VAULT_KEY_PATH" =~ ^pii-firewall/luks/[a-z][a-z0-9-]*$ ]] || die "bad VAULT_KEY_PATH"
  [[ -z "$OWNER" || "$OWNER" =~ ^[a-z_][a-z0-9_-]*:[a-z_][a-z0-9_-]*$ ]] || die "bad OWNER"
  [[ "$DIR_MODE" =~ ^0[0-7]{3}$ ]] || die "bad DIR_MODE"
  [[ -z "$SERVICE" || "$SERVICE" =~ ^[A-Za-z0-9@._-]+\.service$ ]] || die "bad SERVICE"
  MAPPER="piifw-$NAME"
}

# Nitro instances expose EBS volumes as NVMe devices whose serial is the volume id
# without its hyphen (vol-0abc... -> vol0abc...); udev names a by-id link after it.
# VOLUME_ID comes from the instance's /dev/sdf block device mapping (deploy.py,
# DescribeInstances). The device is accepted only if its serial matches and it is
# not the disk that holds the root file system.
resolve_device() {
  local serial="${VOLUME_ID//-/}" link i root_src root_disk
  link="/dev/disk/by-id/nvme-Amazon_Elastic_Block_Store_${serial}"
  DEVICE=""
  for ((i = 0; i < 60; i++)); do
    if [[ -e "$link" ]]; then
      DEVICE="$(readlink -f "$link")"
      break
    fi
    sleep 2
  done
  [[ -n "${DEVICE:-}" ]] || die "volume $VOLUME_ID is not attached to this host (no $link)"
  [[ "$(lsblk -dno SERIAL "$DEVICE" | tr -d '[:space:]')" == "$serial" ]] \
    || die "$DEVICE does not carry the serial $serial of volume $VOLUME_ID"
  root_src="$(findmnt -n -o SOURCE /)"
  root_disk="$(lsblk -no PKNAME "$root_src" 2>/dev/null | head -n 1)"
  [[ -n "$root_disk" ]] || root_disk="$(basename "$root_src")"
  [[ "$(basename "$DEVICE")" != "$root_disk" ]] \
    || die "$DEVICE is the root disk; refusing to use it as a data volume"
}

# kv_key <base url> <token> <curl TLS args...>: print the KV v2 field "key" of
# kv/$VAULT_KEY_PATH. Exit 0 = printed, 3 = Vault answered 404 (no key at the path),
# 1 = anything else (unreachable, refused, malformed). The token is read by curl
# from a pipe; the body (holding the key) only ever goes into a pipe.
kv_key() {
  local base="$1" token="$2" out code
  shift 2
  out="$(printf 'X-Vault-Token: %s\n' "$token" | curl -sS "$@" -H @- -w '\n%{http_code}' \
      "$base/v1/kv/data/$VAULT_KEY_PATH" 2>/dev/null)" || return 1
  code="${out##*$'\n'}"
  case "$code" in
    200) printf '%s' "${out%$'\n'*}" | jq -je '.data.data.key // empty | select(length > 0)' \
           || return 1 ;;
    404) return 3 ;;
    *) return 1 ;;
  esac
}

# Writes the key (base64 text, no newline) to stdout. Nothing else is printed.
# Exit 0 = key, 3 = no key at the path, 1 = Vault unavailable (see kv_key).
fetch_key() {
  case "$KEY_SOURCE" in
    vault-approle)
      local token rc=0
      export VAULT_ADDR="https://127.0.0.1:8200" VAULT_CACERT="$TLS_DIR/ca.crt"
      unset VAULT_TOKEN
      token="$(vault write -field=token auth/approle/login \
        role_id=@"$VAULT_STATE_DIR/luks-approle.role-id" \
        secret_id=@"$VAULT_STATE_DIR/luks-approle.secret-id" 2>/dev/null)" || return 1
      kv_key "$VAULT_ADDR" "$token" --cacert "$TLS_DIR/ca.crt" || rc=$?
      VAULT_TOKEN="$token" vault token revoke -self >/dev/null 2>&1 || true
      return "$rc"
      ;;
    backend-m2m)
      # luks_key.py exits 3 when Vault has no key at the path.
      "$BACKEND_PYTHON" "$KEY_HELPER" --env-file "$BACKEND_ENV_FILE" "$VAULT_KEY_PATH"
      ;;
    vault-cert)
      local token rc=0
      local -a tls=(--cacert "$TLS_DIR/ca.crt" --cert "$TLS_DIR/$CERT_NAME.crt"
                    --key "$TLS_DIR/$CERT_NAME.key")
      token="$(jq -n --arg r "$CERT_ROLE" '{name: $r}' \
        | curl -fsS "${tls[@]}" -H 'X-Vault-Request: true' --data @- \
            "$VAULT_URL/v1/auth/cert/login" 2>/dev/null \
        | jq -r '.auth.client_token // empty')" || return 1
      [[ -n "$token" ]] || return 1
      kv_key "$VAULT_URL" "$token" "${tls[@]}" || rc=$?
      printf 'X-Vault-Token: %s\n' "$token" | curl -fsS "${tls[@]}" -H @- -X POST \
          "$VAULT_URL/v1/auth/token/revoke-self" >/dev/null 2>&1 || true
      return "$rc"
      ;;
  esac
}

open_mapper() {
  [[ -e "/dev/mapper/$MAPPER" ]] && return 0
  fetch_key | cryptsetup open --type luks2 --key-file=- "$DEVICE" "$MAPPER"
}

apply_owner() {
  local dir="$1"
  if [[ -n "$OWNER" ]] && id "${OWNER%%:*}" >/dev/null 2>&1; then
    chown "$OWNER" "$dir"
  fi
  chmod "$DIR_MODE" "$dir"
  if command -v restorecon >/dev/null 2>&1; then restorecon -R "$dir" >/dev/null 2>&1 || true; fi
}

mount_volume() {
  install -d -m "$DIR_MODE" "$MOUNTPOINT"
  if ! mountpoint -q "$MOUNTPOINT"; then
    mount -o noatime,nodev,nosuid "/dev/mapper/$MAPPER" "$MOUNTPOINT"
  fi
  apply_owner "$MOUNTPOINT"
}

# Close whatever currently uses the device (deploy-time reformat only).
release_device() {
  if [[ -n "$SERVICE" ]] && systemctl is-active --quiet "$SERVICE"; then
    systemctl stop "$SERVICE"
  fi
  if mountpoint -q "$MOUNTPOINT"; then umount "$MOUNTPOINT"; fi
  if [[ -e "/dev/mapper/$MAPPER" ]]; then cryptsetup close "$MAPPER"; fi
}

cmd_setup() {
  load_conf "$1"
  resolve_device
  command -v cryptsetup >/dev/null 2>&1 || dnf install -y cryptsetup >/dev/null
  [[ -f "$DECIDE" ]] || die "missing $DECIDE"

  # The facts. The key is fetched ONCE and kept in memory for this run.
  local luks_key="" rc=0 key_state luks=no opens=na blank=na decision action reason
  luks_key="$(fetch_key)" || rc=$?
  if [[ "$rc" == 0 && "${#luks_key}" -ge "$MIN_KEY_CHARS" ]]; then
    key_state=ok
  elif [[ "$rc" == 3 ]]; then
    key_state=missing
  else
    key_state=unavailable
  fi
  if cryptsetup isLuks "$DEVICE"; then
    luks=yes
    opens=no
    if [[ "$key_state" == ok ]] \
        && printf '%s' "$luks_key" | cryptsetup open --test-passphrase --type luks2 \
          --key-file=- "$DEVICE" >/dev/null 2>&1; then
      opens=yes
    fi
  else
    # blkid -p exits 2 when it finds no signature at all.
    local brc=0
    blkid -p "$DEVICE" >/dev/null 2>&1 || brc=$?
    if [[ "$brc" == 2 ]]; then blank=yes; else blank=no; fi
  fi
  decision="$(python3 "$DECIDE" setup "$luks" "$key_state" "$opens" "$blank")" \
    || die "luks_decide.py failed"
  action="$(sed -n 's/^ACTION=//p' <<<"$decision")"
  reason="$(sed -n 's/^REASON=//p' <<<"$decision")"

  local formatted=0
  case "$action" in
    OPEN)
      echo "LUKS_EXISTING device=$DEVICE"
      ;;
    FORMAT | REFORMAT)
      if [[ "$action" == REFORMAT ]]; then
        printf '[luks][WARN] volume %s (%s on %s): %s; reformatting it as a new LUKS2 volume - its old data is DISCARDED\n' \
          "$NAME" "$VOLUME_ID" "$DEVICE" "$reason" >&2
        release_device
      fi
      printf '%s' "$luks_key" | cryptsetup luksFormat --batch-mode --type luks2 \
        --cipher aes-xts-plain64 --key-size 512 --hash sha256 --pbkdf argon2id \
        --label "piifw-$NAME" --key-file=- "$DEVICE"
      formatted=1
      if [[ "$action" == REFORMAT ]]; then
        echo "LUKS_REFORMATTED name=$NAME volume=$VOLUME_ID device=$DEVICE"
      else
        echo "LUKS_FORMATTED device=$DEVICE"
      fi
      ;;
    *)
      die "not touching $NAME ($VOLUME_ID on $DEVICE): $reason"
      ;;
  esac
  if [[ ! -e "/dev/mapper/$MAPPER" ]]; then
    printf '%s' "$luks_key" | cryptsetup open --type luks2 --key-file=- "$DEVICE" "$MAPPER"
  fi
  luks_key=""
  if [[ "$formatted" == 1 ]]; then
    mkfs.xfs -q -L "piifw-$NAME" "/dev/mapper/$MAPPER"
  fi

  # First mount over a directory that already has data: copy it onto the
  # encrypted volume, keep the original until an operator removes it.
  if [[ "$formatted" == 1 ]] && [[ -d "$MOUNTPOINT" ]] && ! mountpoint -q "$MOUNTPOINT" \
      && [[ -n "$(ls -A "$MOUNTPOINT")" ]]; then
    local was_active=0 stage owner mode backup
    if [[ -n "$SERVICE" ]] && systemctl is-active --quiet "$SERVICE"; then
      was_active=1
      systemctl stop "$SERVICE"
    fi
    install -d -m 0700 "$RUN_DIR"
    stage="$RUN_DIR/$NAME"
    install -d -m 0700 "$stage"
    mount "/dev/mapper/$MAPPER" "$stage"
    cp -a "$MOUNTPOINT/." "$stage/"
    owner="$(stat -c '%U:%G' "$MOUNTPOINT")"
    mode="$(stat -c '%a' "$MOUNTPOINT")"
    chown "$owner" "$stage"
    chmod "$mode" "$stage"
    sync
    umount "$stage"
    rmdir "$stage"
    backup="$MOUNTPOINT.pre-luks.$(date -u +%Y%m%dT%H%M%SZ)"
    mv "$MOUNTPOINT" "$backup"
    chmod 0700 "$backup"
    install -d -m "$mode" "$MOUNTPOINT"
    chown "$owner" "$MOUNTPOINT"
    mount_volume
    echo "LUKS_MIGRATED from=$backup"
    if [[ "$was_active" == 1 ]]; then systemctl start "$SERVICE"; fi
  else
    mount_volume
  fi
  echo "LUKS_OPEN name=$NAME mount=$MOUNTPOINT"
}

cmd_open() {
  load_conf "$1"
  resolve_device
  cryptsetup isLuks "$DEVICE" || die "$DEVICE is not a LUKS volume; run the deploy's setup step"
  local deadline=$((SECONDS + OPEN_TIMEOUT))
  until open_mapper 2>/dev/null; do
    ((SECONDS < deadline)) || die "could not unlock $NAME (Vault unreachable or key refused); $SERVICE stays stopped"
    log "Vault not ready for $NAME; retrying in 10s"
    sleep 10
  done
  mount_volume
  echo "LUKS_OPEN name=$NAME mount=$MOUNTPOINT"
}

cmd_close() {
  load_conf "$1"
  if mountpoint -q "$MOUNTPOINT"; then umount "$MOUNTPOINT"; fi
  if [[ -e "/dev/mapper/$MAPPER" ]]; then cryptsetup close "$MAPPER"; fi
  echo "LUKS_CLOSED name=$NAME"
}

cmd_status() {
  load_conf "$1"
  if [[ -e "/dev/mapper/$MAPPER" ]]; then
    local type cipher mounted
    type="$(cryptsetup status "$MAPPER" | awk '$1 == "type:" { print $2 }')"
    cipher="$(cryptsetup status "$MAPPER" | awk '$1 == "cipher:" { print $2 }')"
    mounted="$(findmnt -n -o TARGET "/dev/mapper/$MAPPER" || true)"
    echo "LUKS_STATUS=open name=$NAME type=${type:-?} cipher=${cipher:-?} mounted=${mounted:-none}"
  else
    echo "LUKS_STATUS=locked name=$NAME"
  fi
}

case "${1:-}" in
  setup) cmd_setup "${2:-}" ;;
  open) cmd_open "${2:-}" ;;
  close) cmd_close "${2:-}" ;;
  status) cmd_status "${2:-}" ;;
  *) die "usage: luks-volume.sh setup|open|close|status <name>" ;;
esac
