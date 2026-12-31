#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Download and cryptographically verify a pinned official Quicksilver `qpk` release archive.
# Verifies:
#   1. `ssh-keygen` supports `-Y verify` (OpenSSH 8.1+/8.2+).
#   2. SHA256SUMS.sig is a valid SSH signature (namespace `qpk-release`, principal `quicksilver-ai`)
#      by the pinned official Quicksilver Ed25519 release key over SHA256SUMS (never trusts
#      release.pub or legacy OpenSSL release.pem signatures).
#   3. qpk-<version>-<target>.tar.gz matches its exact entry in SHA256SUMS.
#   4. Unpacked `qpk --version` matches <version> and refuses `[test-key]` builds.
#
# Usage:
#   scripts/ci/install-pinned-qpk.sh --bin-dir <dir> [--version <ver>] [--target <target>]
set -euo pipefail

# Official Quicksilver publisher Ed25519 public key (matches quicksilver-ai/quicksilver
# packages/quickpack/release-keys.pub and scripts/install-qpk.sh).
readonly PINNED_OFFICIAL_PUBKEY="ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICzOYXa9xiLVIIrMg7TVTrf6qOQjgP+sOxoWqZ8Ovc/u"
readonly PINNED_PRINCIPAL="quicksilver-ai"
readonly PINNED_NAMESPACE="qpk-release"
readonly DEFAULT_QPK_VERSION="0.7.0"
readonly DEFAULT_TARGET="linux-x86_64"
readonly RELEASE_BASE_URL="https://github.com/quicksilver-ai/quicksilver/releases/download"

fail() {
  echo "install-pinned-qpk: $*" >&2
  exit 1
}

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

check_ssh_keygen() {
  if ! command -v ssh-keygen >/dev/null 2>&1; then
    fail "ssh-keygen (OpenSSH 8.2+) is required to verify official qpk releases"
  fi
  local probe
  probe=$(ssh-keygen -Y verify </dev/null 2>&1 || true)
  if grep -Eiq '(unknown|illegal|invalid|unrecognized) option' <<<"$probe"; then
    fail "ssh-keygen does not support -Y verify (OpenSSH 8.2+ required)"
  fi
}

download_file() {
  local url="$1"
  local out="$2"
  local attempt
  for attempt in 1 2 3; do
    rm -f "$out"
    if curl --proto '=https' --tlsv1.2 -fsSL --connect-timeout 30 "$url" -o "$out"; then
      return 0
    fi
    rm -f "$out"
    if [[ "$attempt" -lt 3 ]]; then
      sleep 1
    fi
  done
  fail "failed to download $url"
}

bin_dir=""
qpk_version="$DEFAULT_QPK_VERSION"
target="$DEFAULT_TARGET"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin-dir) bin_dir="${2:-}"; shift 2 ;;
    --version) qpk_version="${2:-}"; shift 2 ;;
    --target) target="${2:-}"; shift 2 ;;
    -h|--help)
      echo "usage: install-pinned-qpk.sh --bin-dir <dir> [--version <ver>] [--target <target>]"
      exit 0
      ;;
    *) fail "unknown argument: $1" ;;
  esac
done

[[ -n "$bin_dir" ]] || fail "--bin-dir is required"
[[ "$qpk_version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || fail "invalid --version: $qpk_version"
case "$target" in
  linux-x86_64|linux-arm64|darwin-arm64) ;;
  *) fail "unsupported --target: $target" ;;
esac

check_ssh_keygen

tag="qpk-v${qpk_version}"
archive="qpk-${qpk_version}-${target}.tar.gz"
base="${RELEASE_BASE_URL}/${tag}"

tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/install-pinned-qpk.XXXXXX")
trap 'rm -rf "$tmp_dir"' EXIT

for name in SHA256SUMS SHA256SUMS.sig "$archive"; do
  download_file "${base}/${name}" "${tmp_dir}/${name}"
done

# 1. Refuse legacy OpenSSL (release.pem) or non-SSH signatures.
if ! grep -Fqa -- "-----BEGIN SSH SIGNATURE-----" "${tmp_dir}/SHA256SUMS.sig"; then
  fail "${tag} SHA256SUMS.sig is not an SSH signature (legacy OpenSSL release.pem signatures are not accepted)"
fi

# 2. Verify SSH signature over SHA256SUMS against the pinned official Ed25519 key.
printf '%s %s\n' "$PINNED_PRINCIPAL" "$PINNED_OFFICIAL_PUBKEY" > "${tmp_dir}/allowed_signers"
if ! ssh-keygen -Y verify \
  -f "${tmp_dir}/allowed_signers" \
  -I "$PINNED_PRINCIPAL" \
  -n "$PINNED_NAMESPACE" \
  -s "${tmp_dir}/SHA256SUMS.sig" \
  < "${tmp_dir}/SHA256SUMS" >/dev/null 2>&1; then
  fail "SHA256SUMS.sig verification failed against pinned official Ed25519 key"
fi

# 3. Verify exact SHA-256 entry for the target archive in SHA256SUMS.
matches=$(awk -v f="$archive" '$2 == f { print $1 }' "${tmp_dir}/SHA256SUMS")
count=$(printf '%s\n' "$matches" | sed '/^$/d' | wc -l | tr -d ' ')
[[ "$count" -eq 1 ]] || fail "expected exactly 1 SHA256SUMS entry for $archive, found $count"
got=$(sha256_file "${tmp_dir}/${archive}")
if [[ "$got" != "$matches" ]]; then
  fail "SHA-256 mismatch for $archive (got $got, expected $matches)"
fi

mkdir -p "$bin_dir"
tar -xzf "${tmp_dir}/${archive}" -C "$bin_dir"
[[ -x "${bin_dir}/qpk" ]] || fail "extracted archive missing executable ${bin_dir}/qpk"

got_ver=$("${bin_dir}/qpk" --version 2>&1)
if ! grep -Fq "qpk ${qpk_version}" <<<"$got_ver"; then
  fail "extracted qpk --version ('$got_ver') disagrees with expected 'qpk ${qpk_version}'"
fi
if [[ "$got_ver" == *"[test-key]"* ]]; then
  fail "refusing [test-key] qpk build ('$got_ver')"
fi

echo "install-pinned-qpk: verified ${got_ver} (${target}) against official Ed25519 key (${PINNED_PRINCIPAL}/${PINNED_NAMESPACE})"
