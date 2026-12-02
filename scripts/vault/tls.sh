#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# =============================================================================
# tls.sh - issue the per-deploy CA and the server certificates ON the Vault host.
#
# scripts/deploy.py ships this file with ssm_put_file and runs it over SSM. The
# script itself contains no secret, and neither does the SSM command that runs it:
# every private key below is generated here, stays on this host, and is never
# printed. The only thing written to stdout (and so into SSM command output) is the
# PUBLIC CA certificate, which deploy.py forwards to the Backend.
#
# Subcommand
#   tls <vault-private-ip>
#       Issue a fresh per-deploy CA, a PostgreSQL server certificate (SAN = the
#       private IP the Backend dials with sslmode=verify-full, plus 127.0.0.1 and
#       localhost for Vault's own connection on this host) and a HashiCorp Vault
#       listener certificate (SAN = the private IP the Backend dials + 127.0.0.1 and
#       localhost for the host's own CLI and boot-time unlock). The CA private key
#       exists only in a 0700 work directory for the few seconds it takes to sign,
#       then is deleted, so every deploy is also a key rotation. Prints the CA
#       certificate between PIIFW_CA_CERT_BEGIN / PIIFW_CA_CERT_END and TLS_OK.
#
#       Keycloak mode (IdentityProvider=keycloak) also signs, with the same CA and in
#       the same run, certificate requests whose keys never left their own hosts
#       (scripts/vault/client-cert.sh csr). deploy.py stages the public CSRs under
#       $STAGE_DIR/csr/; each is checked (its own signature, and the exact subject
#       expected for that name) before it is signed, and the signed certificate is
#       printed between PIIFW_CERT_BEGIN <name> / PIIFW_CERT_END <name>:
#         keycloak      KEYCLOAK_IP set. CN=pii-firewall-keycloak, SAN = KEYCLOAK_IP +
#                       127.0.0.1 + localhost, serverAuth (Keycloak's HTTPS on 8443)
#                       and clientAuth (its Vault certificate login).
#         vault-client  SIGN_BACKEND_CLIENT=1. CN=pii-firewall-backend, clientAuth
#                       only: the Backend's Vault certificate login, whose policy can
#                       read the Keycloak client secrets and nothing else.
#
#       OpenSSL 3 refuses to build a chain to a CA without a Subject Key Identifier
#       ("Missing Authority Key Identifier"), so the CA carries SKI + keyCertSign
#       and each leaf carries SKI + AKI, set explicitly rather than left to the
#       system openssl.cnf.
#
# Env (defaults shown)
#   TLS_DIR=/etc/pii-firewall/tls
#   STAGE_DIR=/var/lib/pii-firewall/stage
#   KEYCLOAK_IP=                 sign csr/keycloak.csr (keycloak mode)
#   SIGN_BACKEND_CLIENT=0        1: sign csr/vault-client.csr (keycloak mode)
# =============================================================================
set -euo pipefail
umask 077

TLS_DIR="${TLS_DIR:-/etc/pii-firewall/tls}"
STAGE_DIR="${STAGE_DIR:-/var/lib/pii-firewall/stage}"
KEYCLOAK_IP="${KEYCLOAK_IP:-}"
SIGN_BACKEND_CLIENT="${SIGN_BACKEND_CLIENT:-0}"

die() { printf '[tls][ERROR] %s\n' "$*" >&2; exit 1; }

[[ -z "$KEYCLOAK_IP" || "$KEYCLOAK_IP" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || die "unsafe KEYCLOAK_IP"
[[ "$SIGN_BACKEND_CLIENT" == 0 || "$SIGN_BACKEND_CLIENT" == 1 ]] || die "unsafe SIGN_BACKEND_CLIENT"
command -v openssl >/dev/null 2>&1 || die "openssl not found"

# Root-owned files when run as root (always, under SSM). The ownership flags are
# dropped for a non-root dry run of `tls` into a scratch TLS_DIR.
OWN=()
[[ "${EUID:-$(id -u)}" -eq 0 ]] && OWN=(-o root -g root)

WORK_DIR=""
_cleanup_work() {
  local rc=$?
  [[ -n "$WORK_DIR" ]] && rm -rf "$WORK_DIR"
  exit "$rc"
}

cmd_tls() {
  local ip="${1:-}"
  [[ "$ip" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || die "tls: expected an IPv4 address, got '$ip'"

  install -d -m 0755 "$TLS_DIR"
  install -d -m 0755 "$STAGE_DIR"
  local work
  work="$(mktemp -d "$STAGE_DIR/tls.XXXXXX")"   # 0700 under umask 077
  # Removes the CA private key on every exit path, keeping the script's exit status.
  WORK_DIR="$work"
  trap _cleanup_work EXIT

  cat > "$work/ca.cnf" <<'CNF'
[req]
distinguished_name = dn
prompt = no
x509_extensions = v3_ca
[dn]
O = PII Firewall
CN = PII Firewall deploy CA
[v3_ca]
basicConstraints = critical,CA:TRUE,pathlen:0
keyUsage = critical,keyCertSign,cRLSign,digitalSignature
subjectKeyIdentifier = hash
CNF
  # Leaf requests carry only a subject; every extension comes from leaf.cnf at
  # signing time so nothing is inherited from the system openssl.cnf.
  cat > "$work/csr.cnf" <<'CNF'
[req]
distinguished_name = dn
prompt = no
[dn]
O = PII Firewall
CN = leaf
CNF
  cat > "$work/leaf.cnf" <<CNF
[pg]
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature,keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = IP:$ip,IP:127.0.0.1,DNS:localhost
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid:always
[vault]
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature,keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = IP:$ip,IP:127.0.0.1,DNS:localhost
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid:always
[keycloak]
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature,keyEncipherment
extendedKeyUsage = serverAuth,clientAuth
subjectAltName = IP:${KEYCLOAK_IP:-127.0.0.1},IP:127.0.0.1,DNS:localhost
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid:always
[vault-client]
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature
extendedKeyUsage = clientAuth
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid:always
CNF

  openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:2048 -out "$work/ca.key" 2>/dev/null
  openssl req -x509 -new -sha256 -days 1095 -config "$work/ca.cnf" \
    -key "$work/ca.key" -set_serial "0x$(openssl rand -hex 16)" -out "$work/ca.crt"

  local leaf
  for leaf in pg vault; do
    openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:2048 -out "$work/$leaf.key" 2>/dev/null
    openssl req -new -sha256 -config "$work/csr.cnf" -key "$work/$leaf.key" \
      -subj "/O=PII Firewall/CN=$ip" -out "$work/$leaf.csr"
    openssl x509 -req -sha256 -days 365 -in "$work/$leaf.csr" \
      -CA "$work/ca.crt" -CAkey "$work/ca.key" -set_serial "0x$(openssl rand -hex 16)" \
      -extfile "$work/leaf.cnf" -extensions "$leaf" -out "$work/$leaf.crt" 2>/dev/null
    openssl verify -CAfile "$work/ca.crt" "$work/$leaf.crt" >/dev/null \
      || die "tls: issued $leaf certificate does not verify against the new CA"
  done

  install -m 0644 ${OWN[@]+"${OWN[@]}"} "$work/ca.crt" "$TLS_DIR/ca.crt"
  install -m 0644 ${OWN[@]+"${OWN[@]}"} "$work/pg.crt" "$TLS_DIR/pg.crt"
  install -m 0600 ${OWN[@]+"${OWN[@]}"} "$work/pg.key" "$TLS_DIR/pg.key"
  install -m 0644 ${OWN[@]+"${OWN[@]}"} "$work/vault.crt" "$TLS_DIR/vault.crt"
  install -m 0600 ${OWN[@]+"${OWN[@]}"} "$work/vault.key" "$TLS_DIR/vault.key"
  # PostgreSQL refuses a key it does not own. The postgres user exists only once
  # postgresql16-server is installed, so on a first deploy deploy.py repeats this
  # chown after the install; on a redeploy it already exists and it happens here.
  if id postgres >/dev/null 2>&1; then
    chown postgres:postgres "$TLS_DIR/pg.key" "$TLS_DIR/pg.crt"
  fi
  # Same for the vault user, which the HashiCorp Vault RPM creates
  # (scripts/vault/vault-setup.sh repeats this after installing it).
  if id vault >/dev/null 2>&1; then
    chown vault:vault "$TLS_DIR/vault.key" "$TLS_DIR/vault.crt"
  fi

  # Keycloak mode: sign the staged requests while the CA key still exists.
  if [[ -n "$KEYCLOAK_IP" ]]; then
    sign_request "$work" keycloak pii-firewall-keycloak
  fi
  if [[ "$SIGN_BACKEND_CLIENT" == 1 ]]; then
    sign_request "$work" vault-client pii-firewall-backend
  fi

  echo "PIIFW_CA_CERT_BEGIN"
  cat "$TLS_DIR/ca.crt"
  echo "PIIFW_CA_CERT_END"
  echo "TLS_OK"
}

# sign_request <work dir> <name> <expected CN>: verify $STAGE_DIR/csr/<name>.csr and
# sign it with the [<name>] extensions. Only public material is read or printed.
sign_request() {
  local work="$1" name="$2" cn="$3" csr subject
  csr="$STAGE_DIR/csr/$name.csr"
  [[ -s "$csr" ]] || die "tls: missing certificate request $csr"
  openssl req -in "$csr" -noout -verify >/dev/null 2>&1 \
    || die "tls: $name request has a bad self-signature"
  subject="$(openssl req -in "$csr" -noout -subject -nameopt RFC2253)"
  [[ "$subject" == "subject=CN=$cn,O=PII Firewall" ]] \
    || die "tls: $name request has subject '$subject', expected CN=$cn,O=PII Firewall"
  openssl x509 -req -sha256 -days 365 -in "$csr" \
    -CA "$work/ca.crt" -CAkey "$work/ca.key" -set_serial "0x$(openssl rand -hex 16)" \
    -extfile "$work/leaf.cnf" -extensions "$name" -out "$work/$name.crt" 2>/dev/null
  openssl verify -CAfile "$work/ca.crt" "$work/$name.crt" >/dev/null \
    || die "tls: signed $name certificate does not verify against the new CA"
  echo "PIIFW_CERT_BEGIN $name"
  cat "$work/$name.crt"
  echo "PIIFW_CERT_END $name"
}

case "${1:-}" in
  tls) shift; cmd_tls "$@" ;;
  *) die "usage: tls.sh tls <vault-private-ip>" ;;
esac
