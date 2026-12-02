#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# =============================================================================
# vault-setup.sh - install, initialise, unseal and configure HashiCorp Vault ON
# the Vault host.
#
# scripts/deploy.py ships this file with ssm_put_file and runs its subcommands
# over SSM. The script contains no secret and neither does any SSM command that
# runs it: the unseal key, the (temporary) root token, the HMAC key, the LUKS keys
# and the AppRole secret id are all generated here, written root-only (0600) under
# $STATE_DIR or straight into Vault, and never printed. stdout carries only
# PASS/FAIL markers.
#
# Licensing: Vault is BUSL 1.1. It is installed at deploy time from HashiCorp's
# own Amazon Linux repository; nothing from it is redistributed in this repo.
#
# Subcommands
#   install       Import HashiCorp's package-signing key (fingerprint pinned
#                 below, checked before use), add the official repo, install the
#                 pinned vault RPM (+ jq), write the server config (Raft storage,
#                 TLS listener on 0.0.0.0:8200, UI off), the systemd drop-in that
#                 auto-unseals on every start, and logrotate for the audit log.
#                 (Re)starts or reloads Vault. Prints VAULT_INSTALLED.
#   init          Initialise once (Shamir, 1 share / threshold 1) and unseal.
#                 Unseal key -> $STATE_DIR/unseal.key, root token ->
#                 $STATE_DIR/root.token, both 0600, neither printed.
#                 Prints VAULT_INIT=new|existing and VAULT_UNSEALED.
#   unseal-boot   Used by the systemd drop-in (ExecStartPost): wait for the
#                 listener and unseal from $STATE_DIR/unseal.key. Always exits 0:
#                 a failure leaves Vault sealed, which is the fail-closed state.
#   configure     Needs BACKEND_CIDR. Gets a root token (the one from init, or a
#                 fresh one generated with the on-host unseal key), then
#                 idempotently: KV v2 at kv/, file audit device, the Backend
#                 policy, create-only random keys (HMAC, LUKS), the loopback-only
#                 AppRole the host uses to unlock its own LUKS volume, and - when
#                 OIDC_ISSUER is set (Cognito mode) - the JWT auth method + Backend
#                 role (see configure-jwt). Keycloak mode (KEYCLOAK_IP + BACKEND_IP
#                 set): the TLS-certificate auth roles below and the Keycloak
#                 host's LUKS key. Finally revokes the root token
#                 (`token revoke -self`) and deletes it, so only the unseal key
#                 stays on disk. Prints VAULT_CONFIGURED and ROOT_TOKEN_REVOKED.
#   configure-jwt Needs BACKEND_CIDR, OIDC_ISSUER, OIDC_JWKS_URL, M2M_CLIENT_ID
#                 (+ IDP_PROVIDER, OIDC_JWKS_CA_FILE for Keycloak). Only the JWT
#                 auth method and the Backend's JWT role, with the same root-token
#                 handling. Keycloak mode runs this AFTER Keycloak is up, because
#                 Vault fetches the JWKS when the config is written. Prints
#                 VAULT_JWT_CONFIGURED and ROOT_TOKEN_REVOKED.
#   configure-database
#                 Run once PostgreSQL is up on this host. (Re)writes the Backend
#                 policy (database/creds/$DB_APP_ROLE among its paths), then the
#                 database secrets
#                 engine at database/ with the PostgreSQL plugin: a PostgreSQL role
#                 $VAULT_DB_ADMIN (LOGIN CREATEROLE, ADMIN of the app group role
#                 $DB_GROUP_ROLE, member of pg_signal_backend) that Vault connects as over TLS on 127.0.0.1
#                 (sslmode=verify-full, the deploy CA); its password is generated
#                 here, handed to Vault on stdin and then rotated by Vault
#                 (rotate-root), so only Vault knows it. The role $DB_APP_ROLE
#                 creates a login role that is a member of $DB_GROUP_ROLE and runs
#                 as it (SET role), with default_ttl 1h and max_ttl 24h; when the
#                 lease ends it ends the role's sessions and drops the role. An existing configuration that still issues a
#                 credential is kept; otherwise (a fresh PostgreSQL) it is rewritten.
#                 Ends by issuing and revoking one credential, with the same
#                 root-token handling as configure. Prints VAULT_DB_CONFIG=kept|written,
#                 VAULT_DB_CONFIGURED and ROOT_TOKEN_REVOKED.
#   check         Needs VAULT_IP. Live checks with no token: initialised and
#                 unsealed (sys/health 200 over TLS at the private IP, verified
#                 against the deploy CA), an unauthenticated KV read is refused,
#                 the UI is not served, no root token on disk, the unseal key is
#                 root 0600, the audit log exists. Prints VAULT_CHECK_OK.
#
# PRODUCTION NOTE: one Shamir share kept on the same host as Vault means anyone
# who is root on this host can unseal it and mint a root token. That keeps this
# prototype free of external dependencies (no KMS auto-unseal), but a production
# deployment should use split-knowledge Shamir unseal held by several key
# custodians, or an HSM-backed seal, instead of this file.
#
# Env (defaults shown)
#   VAULT_VERSION=2.2.1      pinned RPM version (vault-$VAULT_VERSION-1)
#   STATE_DIR=/etc/pii-firewall/vault
#   TLS_DIR=/etc/pii-firewall/tls
#   VAULT_IP=                private IP (api_addr; check)
#   BACKEND_CIDR=            token_bound_cidrs for the Backend role
#   OIDC_ISSUER=             e.g. https://cognito-idp.<region>.amazonaws.com/<pool>
#   OIDC_JWKS_URL=           e.g. $OIDC_ISSUER/.well-known/jwks.json
#   M2M_CLIENT_ID=           the Backend's M2M client id (pinned in the role)
#   VAULT_SCOPE=pii-firewall/vault
#   IDP_PROVIDER=cognito     cognito | keycloak (selects the JWT role's claims)
#   OIDC_JWKS_CA_FILE=       CA bundle for the JWKS URL (Keycloak's in-VPC address)
#   VAULT_AUDIENCE=pii-firewall-vault   Keycloak only: the aud the vault scope adds
#   KEYCLOAK_IP= BACKEND_IP= Keycloak mode: bind the certificate logins to these
#   DB_NAME=piifw  DB_GROUP_ROLE=pii_firewall  PG_PORT=5432   configure-database
#
# Keycloak mode: TLS-certificate auth (the bootstrap that does not need an IdP token)
#   keycloak-host      CN pii-firewall-keycloak, token bound to KEYCLOAK_IP/32.
#                      Writes kv/pii-firewall/idp/clients (the two client secrets
#                      Keycloak generates) and kv/pii-firewall/idp/keycloak-admin
#                      (its bootstrap admin), reads kv/pii-firewall/luks/keycloak.
#                      It cannot read any client secret back.
#   backend-bootstrap  CN pii-firewall-backend, token bound to BACKEND_IP/32. Reads
#                      kv/pii-firewall/idp/clients and nothing else. This is how the
#                      Backend gets the M2M secret it needs for its JWT login (which
#                      in turn needs an M2M token): every other Vault path still
#                      requires the JWT login. The admin credential is readable by
#                      no role at all (operators: a root token from the unseal key).
#   Both trust only the current per-deploy CA (re-written on every configure).
# =============================================================================
set -euo pipefail
umask 077

VAULT_VERSION="${VAULT_VERSION:-2.2.1}"
STATE_DIR="${STATE_DIR:-/etc/pii-firewall/vault}"
TLS_DIR="${TLS_DIR:-/etc/pii-firewall/tls}"
VAULT_IP="${VAULT_IP:-}"
BACKEND_CIDR="${BACKEND_CIDR:-}"
OIDC_ISSUER="${OIDC_ISSUER:-}"
OIDC_JWKS_URL="${OIDC_JWKS_URL:-}"
M2M_CLIENT_ID="${M2M_CLIENT_ID:-}"
VAULT_SCOPE="${VAULT_SCOPE:-pii-firewall/vault}"
IDP_PROVIDER="${IDP_PROVIDER:-cognito}"
OIDC_JWKS_CA_FILE="${OIDC_JWKS_CA_FILE:-}"
VAULT_AUDIENCE="${VAULT_AUDIENCE:-pii-firewall-vault}"
KEYCLOAK_IP="${KEYCLOAK_IP:-}"
BACKEND_IP="${BACKEND_IP:-}"
DB_NAME="${DB_NAME:-piifw}"
DB_GROUP_ROLE="${DB_GROUP_ROLE:-pii_firewall}"
PG_PORT="${PG_PORT:-5432}"

# HashiCorp's Linux package-signing key, rotated 2026-09-09 (HCSEC-2026-33).
# Verified against https://www.hashicorp.com/official-packaging-guide before use.
HASHICORP_GPG_URL="https://rpm.releases.hashicorp.com/gpg"
HASHICORP_GPG_FPR="D55C0D1AC78A8D8126CB631CFC9CA96ACA026560"
HASHICORP_REPO_URL="https://rpm.releases.hashicorp.com/AmazonLinux/latest/\$basearch/stable"

CONF_DIR=/etc/vault.d
MAIN_CONF="$CONF_DIR/pii-firewall.hcl"
RUNTIME_CONF="$CONF_DIR/pii-firewall-runtime.hcl"
DROPIN_DIR=/etc/systemd/system/vault.service.d
RAFT_DIR=/opt/vault/data
AUDIT_DIR=/var/log/vault
AUDIT_LOG="$AUDIT_DIR/audit.log"
SELF=/usr/local/sbin/pii-firewall-vault

UNSEAL_FILE="$STATE_DIR/unseal.key"
ROOT_FILE="$STATE_DIR/root.token"
INIT_FILE="$STATE_DIR/init.json"
APPROLE_ROLE_ID_FILE="$STATE_DIR/luks-approle.role-id"
APPROLE_SECRET_ID_FILE="$STATE_DIR/luks-approle.secret-id"

BACKEND_ROLE=pii-firewall-backend
BACKEND_POLICY=pii-firewall-backend
LUKS_ROLE=luks-vault
LUKS_POLICY=pii-firewall-luks-vault
KEYCLOAK_CERT_ROLE=keycloak-host
KEYCLOAK_POLICY=pii-firewall-keycloak
BOOTSTRAP_CERT_ROLE=backend-bootstrap
BOOTSTRAP_POLICY=pii-firewall-backend-bootstrap
DB_MOUNT=database
DB_CONFIG=piifw
DB_APP_ROLE=piifw-app
VAULT_DB_ADMIN=piifw_vault

export VAULT_ADDR="https://127.0.0.1:8200"
export VAULT_CACERT="$TLS_DIR/ca.crt"
# Never let an inherited token or a token helper file leak into this run.
unset VAULT_TOKEN
export VAULT_FORMAT=table

die() { printf '[vault-setup][ERROR] %s\n' "$*" >&2; exit 1; }
log() { printf '[vault-setup] %s\n' "$*" >&2; }

[[ "$VAULT_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "unsafe VAULT_VERSION"
[[ "$VAULT_SCOPE" =~ ^[A-Za-z0-9._/-]+$ ]] || die "unsafe VAULT_SCOPE"
[[ "$IDP_PROVIDER" == cognito || "$IDP_PROVIDER" == keycloak ]] || die "unsafe IDP_PROVIDER"
[[ "$VAULT_AUDIENCE" =~ ^[A-Za-z0-9._-]+$ ]] || die "unsafe VAULT_AUDIENCE"
[[ -z "$KEYCLOAK_IP" || "$KEYCLOAK_IP" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || die "unsafe KEYCLOAK_IP"
[[ -z "$BACKEND_IP" || "$BACKEND_IP" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || die "unsafe BACKEND_IP"
[[ "$DB_NAME" =~ ^[a-z_][a-z0-9_]*$ ]] || die "unsafe DB_NAME"
[[ "$DB_GROUP_ROLE" =~ ^[a-z_][a-z0-9_]*$ ]] || die "unsafe DB_GROUP_ROLE"
[[ "$PG_PORT" =~ ^[0-9]{1,5}$ ]] || die "unsafe PG_PORT"

# -----------------------------------------------------------------------------
# install
# -----------------------------------------------------------------------------
cmd_install() {
  [[ "$VAULT_IP" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || die "install: VAULT_IP must be an IPv4 address"
  command -v gpg >/dev/null 2>&1 || dnf install -y gnupg2 >/dev/null
  install -d -m 0700 -o root -g root "$STATE_DIR"

  local key_file="$STATE_DIR/hashicorp.gpg.download" fpr
  rm -f "$key_file"
  curl -fsSL --proto '=https' --tlsv1.2 -o "$key_file" "$HASHICORP_GPG_URL"
  fpr="$(gpg --batch --with-colons --show-keys "$key_file" 2>/dev/null \
    | awk -F: '$1 == "fpr" { print $10; exit }')"
  if [[ "$fpr" != "$HASHICORP_GPG_FPR" ]]; then
    rm -f "$key_file"
    die "HashiCorp signing key fingerprint mismatch (got '${fpr:-none}'); refusing to install"
  fi
  install -m 0644 "$key_file" /etc/pki/rpm-gpg/RPM-GPG-KEY-hashicorp
  rm -f "$key_file"
  rpm --import /etc/pki/rpm-gpg/RPM-GPG-KEY-hashicorp

  cat > /etc/yum.repos.d/hashicorp.repo <<REPO
[hashicorp]
name=HashiCorp Stable - \$basearch
baseurl=$HASHICORP_REPO_URL
enabled=1
gpgcheck=1
gpgkey=file:///etc/pki/rpm-gpg/RPM-GPG-KEY-hashicorp
REPO
  chmod 0644 /etc/yum.repos.d/hashicorp.repo

  # gpgcheck=1: dnf verifies the RPM signature against the pinned key above.
  local before after
  before="$(rpm -q vault 2>/dev/null || true)"
  dnf install -y "vault-${VAULT_VERSION}-1" jq >/dev/null
  after="$(rpm -q vault)"
  vault version | grep -q "Vault v${VAULT_VERSION}" || die "installed vault is not v${VAULT_VERSION}"

  # The per-deploy TLS material from scripts/vault/tls.sh (run first by deploy.py).
  [[ -s "$TLS_DIR/vault.crt" && -s "$TLS_DIR/vault.key" && -s "$TLS_DIR/ca.crt" ]] \
    || die "missing $TLS_DIR/vault.{crt,key} or ca.crt; run tls.sh tls first"
  chown vault:vault "$TLS_DIR/vault.key" "$TLS_DIR/vault.crt"
  chmod 0600 "$TLS_DIR/vault.key"

  install -d -m 0750 -o vault -g vault "$RAFT_DIR"
  install -d -m 0700 -o vault -g vault "$AUDIT_DIR"

  # Raft integrated storage on the root volume. It is NOT on a LUKS volume: Vault
  # cannot hold the key that unlocks its own storage. Raft data is protected by
  # Vault's barrier encryption (AES-256-GCM, keyed by the root key that the unseal
  # key protects) and sits on an EBS-encrypted volume.
  cat > "$MAIN_CONF" <<HCL
# Managed by pii-firewall scripts/vault/vault-setup.sh
ui            = false
disable_mlock = true
api_addr      = "https://$VAULT_IP:8200"
cluster_addr  = "https://127.0.0.1:8201"

storage "raft" {
  path    = "$RAFT_DIR"
  node_id = "pii-firewall-vault-1"
}

# Reachable from the Backend security group (and, in keycloak mode, the Keycloak
# host's) only (see infra template); every request needs a Vault token: the
# Backend's IdP M2M token, or in keycloak mode a certificate login bound to one IP.
listener "tcp" {
  address         = "0.0.0.0:8200"
  cluster_address = "127.0.0.1:8201"
  tls_cert_file   = "$TLS_DIR/vault.crt"
  tls_key_file    = "$TLS_DIR/vault.key"
  tls_min_version = "tls12"
}
HCL
  # Toggled by `configure` only while it generates a root token (Vault 2.x makes
  # sys/generate-root an authenticated endpoint unless listed here).
  [[ -f "$RUNTIME_CONF" ]] || write_runtime_conf "[]"
  # The RPM's own default config (file storage, its own TLS paths) is not used.
  if [[ -f "$CONF_DIR/vault.hcl" ]] && ! grep -q 'pii-firewall' "$CONF_DIR/vault.hcl"; then
    mv -f "$CONF_DIR/vault.hcl" "$CONF_DIR/vault.hcl.rpm-default"
  fi
  printf '# Unused. Vault reads %s and %s (see %s).\n' \
    "$MAIN_CONF" "$RUNTIME_CONF" "$DROPIN_DIR/pii-firewall.conf" > "$CONF_DIR/vault.hcl"
  chown root:vault "$MAIN_CONF" "$RUNTIME_CONF" "$CONF_DIR/vault.hcl"
  chmod 0640 "$MAIN_CONF" "$RUNTIME_CONF" "$CONF_DIR/vault.hcl"

  install -m 0700 -o root -g root "$0" "$SELF"
  install -d -m 0755 "$DROPIN_DIR"
  cat > "$DROPIN_DIR/pii-firewall.conf" <<UNIT
# Managed by pii-firewall scripts/vault/vault-setup.sh
[Unit]
ConditionFileNotEmpty=
ConditionFileNotEmpty=$MAIN_CONF

[Service]
ExecStart=
ExecStart=/usr/bin/vault server -config=$MAIN_CONF -config=$RUNTIME_CONF
# Auto-unseal on EVERY start (boot, crash restart, upgrade) from the root-only
# unseal key on this host. "+" runs it as root; the server itself stays the vault
# user. It always exits 0: if unsealing fails Vault simply stays sealed.
ExecStartPost=+$SELF unseal-boot
TimeoutStartSec=300
UNIT

  cat > /etc/logrotate.d/pii-firewall-vault <<ROT
$AUDIT_LOG {
  daily
  rotate 14
  compress
  delaycompress
  missingok
  notifempty
  create 0600 vault vault
  postrotate
    /usr/bin/systemctl kill -s HUP vault.service >/dev/null 2>&1 || true
  endscript
}
ROT
  chmod 0644 /etc/logrotate.d/pii-firewall-vault

  systemctl daemon-reload
  systemctl enable vault.service >/dev/null 2>&1
  if systemctl is-active --quiet vault.service && [[ "$before" != "$after" ]]; then
    # A new binary needs a restart; the drop-in unseals it again on start.
    systemctl restart vault.service
  elif systemctl is-active --quiet vault.service; then
    # SIGHUP reloads the listener certificate (re-issued on every deploy).
    systemctl reload vault.service
  else
    systemctl start vault.service
  fi
  wait_for_listener 60 || die "Vault is not answering on 127.0.0.1:8200"
  echo "VAULT_INSTALLED version=${VAULT_VERSION}"
}

write_runtime_conf() {
  printf '# Managed by pii-firewall scripts/vault/vault-setup.sh\nenable_unauthenticated_access = %s\n' \
    "$1" > "$RUNTIME_CONF.new"
  chown root:vault "$RUNTIME_CONF.new" 2>/dev/null || true
  chmod 0640 "$RUNTIME_CONF.new"
  mv -f "$RUNTIME_CONF.new" "$RUNTIME_CONF"
}

# vault status: exit 0 = unsealed, 2 = sealed, 1 = error / not reachable.
vault_status_code() {
  local rc=0
  vault status >/dev/null 2>&1 || rc=$?
  echo "$rc"
}

wait_for_listener() {
  local tries="$1" i rc
  for ((i = 0; i < tries; i++)); do
    rc="$(vault_status_code)"
    [[ "$rc" == 0 || "$rc" == 2 ]] && return 0
    sleep 2
  done
  return 1
}

# sys/health answers 200 once the node is unsealed AND the active (Raft leader) node,
# which takes a few seconds after an unseal.
wait_for_active() {
  local tries="$1" i code
  for ((i = 0; i < tries; i++)); do
    code="$(curl -s -o /dev/null -w '%{http_code}' --cacert "$VAULT_CACERT" \
      "$VAULT_ADDR/v1/sys/health" || true)"
    [[ "$code" == 200 ]] && return 0
    sleep 2
  done
  return 1
}

initialized() {
  curl -fsS --cacert "$VAULT_CACERT" "$VAULT_ADDR/v1/sys/init" | jq -e '.initialized == true' >/dev/null
}

sealed() {
  curl -fsS --cacert "$VAULT_CACERT" "$VAULT_ADDR/v1/sys/seal-status" | jq -e '.sealed == true' >/dev/null
}

# The key goes to Vault in a request BODY read from stdin, never on a command line.
unseal_once() {
  [[ -s "$UNSEAL_FILE" ]] || return 1
  jq -n --rawfile k "$UNSEAL_FILE" '{key: ($k | rtrimstr("\n"))}' \
    | curl -fsS --cacert "$VAULT_CACERT" -X PUT --data @- "$VAULT_ADDR/v1/sys/unseal" >/dev/null
  ! sealed
}

# -----------------------------------------------------------------------------
# init / unseal
# -----------------------------------------------------------------------------
cmd_init() {
  wait_for_listener 60 || die "Vault is not answering on 127.0.0.1:8200"
  install -d -m 0700 -o root -g root "$STATE_DIR"
  if ! initialized; then
    # One share, threshold one: the whole key lives in $UNSEAL_FILE (see the
    # PRODUCTION NOTE at the top). Output goes straight to a 0600 file.
    vault operator init -key-shares=1 -key-threshold=1 -format=json > "$INIT_FILE"
    chmod 0600 "$INIT_FILE"
    echo "VAULT_INIT=new"
  else
    echo "VAULT_INIT=existing"
  fi
  # Split the init output into the two files the other subcommands use (also
  # recovers from a run that stopped between `operator init` and this point).
  if [[ -s "$INIT_FILE" ]]; then
    jq -j '.unseal_keys_b64[0]' "$INIT_FILE" > "$UNSEAL_FILE.new"
    jq -j '.root_token' "$INIT_FILE" > "$ROOT_FILE.new"
    chmod 0600 "$UNSEAL_FILE.new" "$ROOT_FILE.new"
    mv -f "$UNSEAL_FILE.new" "$UNSEAL_FILE"
    mv -f "$ROOT_FILE.new" "$ROOT_FILE"
    rm -f "$INIT_FILE"
  fi
  [[ -s "$UNSEAL_FILE" ]] \
    || die "Vault is initialised but $UNSEAL_FILE is missing; unseal it by hand (operator action)"
  chmod 0600 "$UNSEAL_FILE"
  if sealed; then
    unseal_once || die "unseal failed"
  fi
  echo "VAULT_UNSEALED"
}

cmd_unseal_boot() {
  if ! wait_for_listener 90; then
    log "listener did not come up; Vault stays sealed"
    return 0
  fi
  if sealed; then
    unseal_once || log "unseal failed; Vault stays sealed"
  fi
  return 0
}

# -----------------------------------------------------------------------------
# configure
# -----------------------------------------------------------------------------
# Vault 2.x: generate-root needs a token unless the endpoint family is listed in
# enable_unauthenticated_access. It is listed only for the few seconds this takes
# (the listener is reachable from the Backend SG only), then removed again.
generate_root_token() {
  local otp nonce encoded rc=0
  write_runtime_conf '["generate-root"]'
  systemctl reload vault.service
  sleep 2
  vault operator generate-root -cancel >/dev/null 2>&1 || true
  {
    otp="$(vault operator generate-root -generate-otp)" &&
    nonce="$(vault operator generate-root -init -otp="$otp" -format=json | jq -r '.nonce')" &&
    encoded="$(tr -d '\n' < "$UNSEAL_FILE" \
      | vault operator generate-root -nonce="$nonce" -format=json - | jq -r '.encoded_token')" &&
    printf '%s' "$encoded" | vault operator generate-root -decode=- -otp="$otp" \
      | tr -d '\n' > "$ROOT_FILE.new"
  } || rc=$?
  write_runtime_conf "[]"
  systemctl reload vault.service
  sleep 1
  if [[ "$rc" != 0 || ! -s "$ROOT_FILE.new" ]]; then
    rm -f "$ROOT_FILE.new"
    vault operator generate-root -cancel >/dev/null 2>&1 || true
    die "could not generate a root token from the on-host unseal key"
  fi
  chmod 0600 "$ROOT_FILE.new"
  mv -f "$ROOT_FILE.new" "$ROOT_FILE"
}

revoke_root() {
  if [[ -s "$ROOT_FILE" ]]; then
    VAULT_TOKEN="$(cat "$ROOT_FILE")" vault token revoke -self >/dev/null 2>&1 \
      || log "root token revoke failed; deleting the file anyway"
  fi
  rm -f "$ROOT_FILE"
}

# Create-only random key (base64 of N bytes) at kv/<path>, field "key". The value
# goes from /dev/urandom to Vault on stdin; an existing key is never replaced.
ensure_random_key() {
  local path="$1" bytes="$2"
  if vault kv metadata get "kv/$path" >/dev/null 2>&1; then
    echo "KEY_KEPT path=kv/$path"
    return 0
  fi
  head -c "$bytes" /dev/urandom | base64 -w0 | vault kv put -cas=0 "kv/$path" key=- >/dev/null
  echo "KEY_CREATED path=kv/$path"
}

check_jwt_inputs() {
  [[ "$BACKEND_CIDR" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}/[0-9]{1,2}$ ]] || die "$1: bad BACKEND_CIDR"
  [[ "$OIDC_ISSUER" =~ ^https://[A-Za-z0-9./_:-]+$ ]] || die "$1: OIDC_ISSUER must be https"
  [[ "$OIDC_JWKS_URL" =~ ^https://[A-Za-z0-9./_:-]+$ ]] || die "$1: OIDC_JWKS_URL must be https"
  [[ "$M2M_CLIENT_ID" =~ ^[A-Za-z0-9_-]{1,128}$ ]] || die "$1: bad M2M_CLIENT_ID"
  [[ -z "$OIDC_JWKS_CA_FILE" || -s "$OIDC_JWKS_CA_FILE" ]] || die "$1: OIDC_JWKS_CA_FILE not found"
}

# Root token for this run (the one from init, or a fresh one from the unseal key),
# revoked on every exit path by the EXIT trap.
acquire_root() {
  sealed && die "Vault is sealed; run init first"
  wait_for_active 60 || die "Vault is unsealed but not active yet (Raft leader election)"
  if [[ ! -s "$ROOT_FILE" ]]; then
    generate_root_token
  fi
  trap revoke_root EXIT
  VAULT_TOKEN="$(cat "$ROOT_FILE")"
  export VAULT_TOKEN
}

release_root() {
  unset VAULT_TOKEN
  trap - EXIT
  revoke_root
  [[ ! -e "$ROOT_FILE" ]] || die "root token file still present"
  echo "ROOT_TOKEN_REVOKED"
}

# JWT auth bound to the configured IdP, and the Backend's role. The JWKS is fetched
# by Vault when the config is written, so the IdP must already be serving it.
configure_jwt_auth() {
  vault auth list -format=json | jq -e 'has("jwt/")' >/dev/null \
    || vault auth enable jwt >/dev/null
  if [[ -n "$OIDC_JWKS_CA_FILE" ]]; then
    # Keycloak: the JWKS URL is its private address with a per-deploy CA cert,
    # while bound_issuer is the PUBLIC realm URL that appears in "iss".
    vault write auth/jwt/config jwks_url="$OIDC_JWKS_URL" bound_issuer="$OIDC_ISSUER" \
      jwks_ca_pem=@"$OIDC_JWKS_CA_FILE" jwt_supported_algs=RS256 >/dev/null
  else
    vault write auth/jwt/config jwks_url="$OIDC_JWKS_URL" bound_issuer="$OIDC_ISSUER" \
      jwt_supported_algs=RS256 >/dev/null
  fi

  if [[ "$IDP_PROVIDER" == keycloak ]]; then
    # Keycloak access tokens carry "aud" (Vault then REQUIRES bound_audiences), name
    # the client in "azp", mark access tokens with typ=Bearer, and put a service
    # account UUID in "sub". The pii-firewall/vault client scope adds the audience
    # $VAULT_AUDIENCE through an audience mapper, so a token has that audience only
    # when the vault scope was granted - the same guarantee Cognito's exact scope
    # match gives.
    jq -n --arg cid "$M2M_CLIENT_ID" --arg aud "$VAULT_AUDIENCE" --arg cidr "$BACKEND_CIDR" \
          --arg policy "$BACKEND_POLICY" '{
        role_type: "jwt",
        user_claim: "azp",
        bound_audiences: [$aud],
        bound_claims_type: "string",
        bound_claims: {azp: $cid, typ: "Bearer"},
        token_policies: [$policy],
        token_ttl: "15m",
        token_max_ttl: "1h",
        token_bound_cidrs: [$cidr],
        token_type: "service"
      }' | vault write "auth/jwt/role/$BACKEND_ROLE" - >/dev/null
  else
    # The role pins the M2M client (sub + client_id), the token type and the exact
    # scope, and ties the resulting Vault token to the Backend subnet. Cognito access
    # tokens carry no "aud" claim, so no bound_audiences. Short TTLs; the Backend
    # renews (orchestrator/vault_client.py).
    jq -n --arg cid "$M2M_CLIENT_ID" --arg scope "$VAULT_SCOPE" --arg cidr "$BACKEND_CIDR" \
          --arg policy "$BACKEND_POLICY" '{
        role_type: "jwt",
        user_claim: "client_id",
        bound_subject: $cid,
        bound_claims_type: "string",
        bound_claims: {client_id: $cid, token_use: "access", scope: $scope},
        token_policies: [$policy],
        token_ttl: "15m",
        token_max_ttl: "1h",
        token_bound_cidrs: [$cidr],
        token_type: "service"
      }' | vault write "auth/jwt/role/$BACKEND_ROLE" - >/dev/null
  fi
}

# Keycloak mode: TLS-certificate logins for the Keycloak host and the Backend's
# bootstrap read (see the header). Trust = the current per-deploy CA only.
configure_cert_auth() {
  vault auth list -format=json | jq -e 'has("cert/")' >/dev/null \
    || vault auth enable cert >/dev/null
  vault policy write "$KEYCLOAK_POLICY" - >/dev/null <<'HCL'
# The Keycloak host: write the client secrets and its bootstrap admin; it cannot
# read any secret value back except its own LUKS key.
path "kv/data/pii-firewall/idp/clients" {
  capabilities = ["create", "update"]
}
path "kv/data/pii-firewall/idp/keycloak-admin" {
  capabilities = ["create", "update"]
}
path "kv/metadata/pii-firewall/idp/clients" {
  capabilities = ["read"]
}
path "kv/data/pii-firewall/luks/keycloak" {
  capabilities = ["read"]
}
HCL
  vault policy write "$BOOTSTRAP_POLICY" - >/dev/null <<'HCL'
# The Backend before its JWT login: the two Keycloak client secrets, nothing else.
path "kv/data/pii-firewall/idp/clients" {
  capabilities = ["read"]
}
HCL
  vault write "auth/cert/certs/$KEYCLOAK_CERT_ROLE" display_name=keycloak-host \
    certificate=@"$TLS_DIR/ca.crt" allowed_common_names=pii-firewall-keycloak \
    token_policies="$KEYCLOAK_POLICY" token_no_default_policy=true \
    token_ttl=5m token_max_ttl=15m token_bound_cidrs="$KEYCLOAK_IP/32" >/dev/null
  vault write "auth/cert/certs/$BOOTSTRAP_CERT_ROLE" display_name=backend-bootstrap \
    certificate=@"$TLS_DIR/ca.crt" allowed_common_names=pii-firewall-backend \
    token_policies="$BOOTSTRAP_POLICY" token_no_default_policy=true \
    token_ttl=2m token_max_ttl=5m token_bound_cidrs="$BACKEND_IP/32" >/dev/null
  ensure_random_key pii-firewall/luks/keycloak 64
  echo "VAULT_CERT_AUTH_CONFIGURED"
}

# Cognito mode after a switch back from Keycloak: the certificate logins are removed.
remove_cert_auth() {
  if vault auth list -format=json | jq -e 'has("cert/")' >/dev/null; then
    vault delete "auth/cert/certs/$KEYCLOAK_CERT_ROLE" >/dev/null 2>&1 || true
    vault delete "auth/cert/certs/$BOOTSTRAP_CERT_ROLE" >/dev/null 2>&1 || true
  fi
}

# The Backend's policy. Written by configure and again by configure-database, so the
# database step converges it even when configure did not run in this deploy.
write_backend_policy() {
  vault policy write "$BACKEND_POLICY" - >/dev/null <<'HCL'
# The Backend: the session token map, the HMAC key (read), its own LUKS key (read),
# short-lived PostgreSQL credentials, and revoking its own credential lease.
path "database/creds/piifw-app" {
  capabilities = ["read"]
}
path "sys/leases/revoke" {
  capabilities = ["update"]
}
path "kv/data/pii-firewall/tokens/*" {
  capabilities = ["create", "read", "update"]
}
path "kv/metadata/pii-firewall/tokens/*" {
  capabilities = ["list", "delete"]
}
path "kv/data/pii-firewall/hmac" {
  capabilities = ["read"]
}
path "kv/data/pii-firewall/luks/backend" {
  capabilities = ["read"]
}
HCL
}

cmd_configure_jwt() {
  check_jwt_inputs configure-jwt
  acquire_root
  configure_jwt_auth
  echo "VAULT_JWT_CONFIGURED"
  release_root
}

cmd_configure() {
  [[ "$BACKEND_CIDR" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}/[0-9]{1,2}$ ]] || die "configure: bad BACKEND_CIDR"
  if [[ -n "$OIDC_ISSUER" ]]; then
    check_jwt_inputs configure
  fi
  if [[ -n "$KEYCLOAK_IP" ]]; then
    [[ -n "$BACKEND_IP" ]] || die "configure: KEYCLOAK_IP needs BACKEND_IP"
  fi
  acquire_root

  # Secrets engine: KV v2 at kv/.
  vault secrets list -format=json | jq -e 'has("kv/")' >/dev/null \
    || vault secrets enable -path=kv -version=2 kv >/dev/null

  # Audit device: every request, with secret values HMAC'd by Vault (no plaintext).
  vault audit list -format=json 2>/dev/null | jq -e 'has("file/")' >/dev/null \
    || vault audit enable file file_path="$AUDIT_LOG" mode=0600 >/dev/null

  write_backend_policy

  # JWT auth against the configured IdP. Cognito: here, as before. Keycloak: later,
  # with configure-jwt, once Keycloak serves its JWKS.
  if [[ -n "$OIDC_ISSUER" ]]; then
    configure_jwt_auth
  fi

  # Keys, generated here once and never overwritten.
  ensure_random_key pii-firewall/hmac 32
  ensure_random_key pii-firewall/luks/backend 64
  ensure_random_key pii-firewall/luks/vault 64

  # This host's own LUKS unlock at boot (scripts/luks/luks-volume.sh). It cannot
  # use the IdP (this host holds no M2M secret), so it uses an AppRole whose
  # secret id AND tokens are usable from 127.0.0.1 only: no network caller can use
  # it even with the files. Policy: read its one LUKS key.
  vault auth list -format=json | jq -e 'has("approle/")' >/dev/null \
    || vault auth enable approle >/dev/null
  vault policy write "$LUKS_POLICY" - >/dev/null <<'HCL'
path "kv/data/pii-firewall/luks/vault" {
  capabilities = ["read"]
}
HCL
  vault write "auth/approle/role/$LUKS_ROLE" token_policies="$LUKS_POLICY" \
    token_no_default_policy=true token_ttl=5m token_max_ttl=10m \
    secret_id_bound_cidrs=127.0.0.1/32 token_bound_cidrs=127.0.0.1/32 \
    secret_id_ttl=0 secret_id_num_uses=0 >/dev/null
  vault read -field=role_id "auth/approle/role/$LUKS_ROLE/role-id" > "$APPROLE_ROLE_ID_FILE.new"
  mv -f "$APPROLE_ROLE_ID_FILE.new" "$APPROLE_ROLE_ID_FILE"
  if [[ ! -s "$APPROLE_SECRET_ID_FILE" ]]; then
    vault write -f -field=secret_id "auth/approle/role/$LUKS_ROLE/secret-id" \
      > "$APPROLE_SECRET_ID_FILE.new"
    mv -f "$APPROLE_SECRET_ID_FILE.new" "$APPROLE_SECRET_ID_FILE"
  fi
  chmod 0600 "$APPROLE_ROLE_ID_FILE" "$APPROLE_SECRET_ID_FILE"

  if [[ -n "$KEYCLOAK_IP" ]]; then
    configure_cert_auth
  else
    remove_cert_auth
  fi
  echo "VAULT_CONFIGURED"
  release_root
}

# -----------------------------------------------------------------------------
# configure-database
# -----------------------------------------------------------------------------
# Issue one credential and revoke it again: proves the configuration works end to
# end (Vault -> TLS -> PostgreSQL -> CREATE ROLE ... -> DROP ROLE). No value printed.
db_test_credential() {
  local lease
  lease="$(vault read -format=json "$DB_MOUNT/creds/$DB_APP_ROLE" 2>/dev/null \
    | jq -r '.lease_id // empty')" || return 1
  [[ -n "$lease" ]] || return 1
  vault lease revoke "$lease" >/dev/null 2>&1 || log "test lease revoke failed; it expires on its own"
}

# The login role definition. The group role name was checked as an identifier above.
db_write_role() {
  local create revoke
  create="CREATE ROLE \"{{name}}\" WITH LOGIN PASSWORD '{{password}}' VALID UNTIL '{{expiration}}' IN ROLE \"$DB_GROUP_ROLE\"; ALTER ROLE \"{{name}}\" SET role = '$DB_GROUP_ROLE';"
  # End the login's open sessions first, so a revoked credential stops working at
  # once instead of when the Backend's pool recycles the connection.
  revoke="SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE usename = '{{name}}'; DROP ROLE IF EXISTS \"{{name}}\";"
  vault write "$DB_MOUNT/roles/$DB_APP_ROLE" db_name="$DB_CONFIG" \
    default_ttl=1h max_ttl=24h \
    creation_statements="$create" revocation_statements="$revoke" >/dev/null
}

# (Re)create Vault's own PostgreSQL role with a fresh password and hand it to Vault,
# which then rotates it. The password is hex only, reaches psql on stdin (a
# here-document) and Vault on stdin, never a command line, and is not kept.
db_write_config() {
  local pw
  pw="$(openssl rand -hex 24)"
  [[ "$pw" =~ ^[0-9a-f]{48}$ ]] || die "configure-database: could not generate a password"
  sudo -u postgres psql -p "$PG_PORT" -X -q -v ON_ERROR_STOP=1 \
    -v admin="$VAULT_DB_ADMIN" -v grp="$DB_GROUP_ROLE" >/dev/null <<SQL
SELECT format('CREATE ROLE %I WITH LOGIN CREATEROLE', :'admin')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'admin')
\gexec
SELECT format('ALTER ROLE %I WITH LOGIN CREATEROLE NOSUPERUSER PASSWORD %L', :'admin', '$pw')
\gexec
SELECT format('GRANT %I TO %I WITH ADMIN OPTION', :'grp', :'admin')
\gexec
SELECT format('GRANT pg_signal_backend TO %I', :'admin')
WHERE NOT pg_has_role(:'admin', 'pg_signal_backend', 'MEMBER')
\gexec
SQL
  printf '%s' "$pw" | vault write "$DB_MOUNT/config/$DB_CONFIG" \
    plugin_name=postgresql-database-plugin \
    connection_url="postgresql://{{username}}:{{password}}@127.0.0.1:$PG_PORT/$DB_NAME?sslmode=verify-full&sslrootcert=$TLS_DIR/ca.crt" \
    username="$VAULT_DB_ADMIN" password=- password_authentication=scram-sha-256 \
    allowed_roles="$DB_APP_ROLE" verify_connection=true >/dev/null
  unset pw
  vault write -f "$DB_MOUNT/rotate-root/$DB_CONFIG" >/dev/null
}

cmd_configure_database() {
  acquire_root
  write_backend_policy
  vault secrets list -format=json | jq -e 'has("database/")' >/dev/null \
    || vault secrets enable -path="$DB_MOUNT" database >/dev/null
  if vault read "$DB_MOUNT/config/$DB_CONFIG" >/dev/null 2>&1 \
      && db_write_role && db_test_credential; then
    echo "VAULT_DB_CONFIG=kept"
  else
    db_write_config
    db_write_role
    db_test_credential || die "configure-database: Vault could not issue a PostgreSQL credential"
    echo "VAULT_DB_CONFIG=written"
  fi
  echo "VAULT_DB_CONFIGURED"
  release_root
}

# -----------------------------------------------------------------------------
# check (no token used)
# -----------------------------------------------------------------------------
cmd_check() {
  [[ "$VAULT_IP" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || die "check: VAULT_IP must be an IPv4 address"
  local base="https://$VAULT_IP:8200" code mode
  # 200 = initialised, unsealed, active. The certificate must verify for the IP.
  code="$(curl -s -o /dev/null -w '%{http_code}' --cacert "$VAULT_CACERT" "$base/v1/sys/health" || true)"
  [[ "$code" == 200 ]] || die "sys/health at $base answered $code (sealed, uninitialised or TLS mismatch)"
  # Verify denial: no token, no data.
  code="$(curl -s -o /dev/null -w '%{http_code}' --cacert "$VAULT_CACERT" \
    "$base/v1/kv/data/pii-firewall/hmac" || true)"
  [[ "$code" == 403 || "$code" == 401 ]] || die "an unauthenticated KV read answered $code"
  code="$(curl -s -o /dev/null -w '%{http_code}' --cacert "$VAULT_CACERT" "$base/ui/" || true)"
  [[ "$code" != 200 ]] || die "the Vault UI is being served"
  [[ ! -e "$ROOT_FILE" && ! -e "$INIT_FILE" ]] || die "a root token is still on disk"
  mode="$(stat -c '%a %U' "$UNSEAL_FILE")"
  [[ "$mode" == "600 root" ]] || die "unseal key file is '$mode', expected '600 root'"
  [[ -s "$AUDIT_LOG" ]] || die "audit log $AUDIT_LOG is missing or empty"
  ss -ltn | grep -q ':8200 ' || die "nothing listening on :8200"
  echo "VAULT_CHECK_OK"
}

case "${1:-}" in
  install) cmd_install ;;
  init) cmd_init ;;
  unseal-boot) cmd_unseal_boot ;;
  configure) cmd_configure ;;
  configure-jwt) cmd_configure_jwt ;;
  configure-database) cmd_configure_database ;;
  check) cmd_check ;;
  *) die "usage: vault-setup.sh install|init|unseal-boot|configure|configure-jwt|configure-database|check" ;;
esac
