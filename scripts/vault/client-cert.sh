#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# =============================================================================
# client-cert.sh - a TLS key that never leaves this host, and the certificate the
# deploy CA signs for it (keycloak mode).
#
# Used on two hosts by scripts/deploy.py:
#   Keycloak host  name=keycloak      CN=pii-firewall-keycloak  Keycloak's HTTPS
#                  certificate (8443) and its Vault certificate login (writes the
#                  client secrets Keycloak generates, reads its own LUKS key).
#   Backend        name=vault-client  CN=pii-firewall-backend   the Backend's Vault
#                  certificate login, which may read the Keycloak client secrets
#                  and nothing else (the bootstrap step before its JWT login).
#
# Only PUBLIC material crosses SSM: the CSR (printed by `csr`) goes to the Vault
# host, where scripts/vault/tls.sh signs it with the per-deploy CA, and
# the signed certificate comes back. The private key is generated here, 0600, and
# is never printed.
#
# Subcommands
#   csr <name> <cn>        Create $TLS_DIR/<name>.key once (RSA 2048, kept on later
#                          runs) and print a CSR for /O=PII Firewall/CN=<cn> between
#                          PIIFW_CSR_BEGIN / PIIFW_CSR_END.
#   install <name> <ca>    Install $STAGE_DIR/certs/<name>.crt as $TLS_DIR/<name>.crt
#                          after checking that it chains to <ca> and that its public
#                          key is this host's key. Prints CERT_INSTALLED name=<name>.
#
# Env (defaults shown)
#   TLS_DIR=/etc/pii-firewall/tls
#   STAGE_DIR=/var/lib/pii-firewall/stage
#   KEY_GROUP=              optional group allowed to read the key (0640), e.g.
#                           keycloak for the Keycloak server process
# =============================================================================
set -euo pipefail
umask 077

TLS_DIR="${TLS_DIR:-/etc/pii-firewall/tls}"
STAGE_DIR="${STAGE_DIR:-/var/lib/pii-firewall/stage}"
KEY_GROUP="${KEY_GROUP:-}"

die() { printf '[client-cert][ERROR] %s\n' "$*" >&2; exit 1; }

check_name() {
  [[ "$1" =~ ^[a-z][a-z0-9-]{0,30}$ ]] || die "bad name '$1'"
}

apply_key_mode() {
  local key="$1"
  if [[ -n "$KEY_GROUP" ]] && getent group "$KEY_GROUP" >/dev/null 2>&1; then
    chown "root:$KEY_GROUP" "$key"
    chmod 0640 "$key"
  else
    chmod 0600 "$key"
  fi
}

cmd_csr() {
  local name="${1:-}" cn="${2:-}" key
  check_name "$name"
  [[ "$cn" =~ ^[a-z][a-z0-9-]{0,62}$ ]] || die "bad CN '$cn'"
  [[ -z "$KEY_GROUP" || "$KEY_GROUP" =~ ^[a-z_][a-z0-9_-]*$ ]] || die "bad KEY_GROUP"
  install -d -m 0755 "$TLS_DIR"
  key="$TLS_DIR/$name.key"
  if [[ ! -s "$key" ]]; then
    openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:2048 -out "$key.new" 2>/dev/null
    mv -f "$key.new" "$key"
  fi
  apply_key_mode "$key"
  echo "PIIFW_CSR_BEGIN"
  openssl req -new -sha256 -key "$key" -subj "/O=PII Firewall/CN=$cn"
  echo "PIIFW_CSR_END"
}

cmd_install() {
  local name="${1:-}" ca="${2:-}" staged key cert_pub key_pub
  check_name "$name"
  [[ -s "$ca" ]] || die "missing CA certificate '$ca'"
  staged="$STAGE_DIR/certs/$name.crt"
  key="$TLS_DIR/$name.key"
  [[ -s "$staged" ]] || die "missing staged certificate $staged"
  [[ -s "$key" ]] || die "missing $key (run csr first)"
  openssl verify -CAfile "$ca" "$staged" >/dev/null || die "$name certificate does not chain to $ca"
  cert_pub="$(openssl x509 -in "$staged" -noout -pubkey)"
  key_pub="$(openssl pkey -in "$key" -pubout)"
  [[ "$cert_pub" == "$key_pub" ]] || die "$name certificate is not for this host's key"
  install -m 0644 "$staged" "$TLS_DIR/$name.crt"
  rm -f "$staged"
  apply_key_mode "$key"
  echo "CERT_INSTALLED name=$name"
}

case "${1:-}" in
  csr) shift; cmd_csr "$@" ;;
  install) shift; cmd_install "$@" ;;
  *) die "usage: client-cert.sh csr <name> <cn> | install <name> <ca-file>" ;;
esac
