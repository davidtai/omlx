#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Download and cryptographically verify a pinned official Quicksilver `qpk` release archive.
# Verifies:
#   1. release.pem DER SHA-256 equals the compiled-in official Quicksilver publisher fingerprint.
#   2. SHA256SUMS.sig is a valid OpenSSL SHA-256 signature by release.pem over SHA256SUMS.
#   3. Both release.pem and qpk-<version>-<target>.tar.gz match their exact entries in SHA256SUMS.
#   4. Unpacked `qpk --version` matches <version> and refuses `[test-key]` builds.
#
# Usage:
#   scripts/ci/install-pinned-qpk.sh --bin-dir <dir> [--version <ver>] [--target <target>]
set -euo pipefail

# Official Quicksilver publisher key DER SHA-256 (matches quicksilver-ai/quicksilver scripts/install-qpk.sh).
readonly PINNED_KEY_SHA256="7b1855a75b5fce05ee98f6effcc7746973a9a70f287806249dbd0a70ec69d97f"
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

sha256_stdin() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum | awk '{print $1}'
  else
    shasum -a 256 | awk '{print $1}'
  fi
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

tag="qpk-v${qpk_version}"
archive="qpk-${qpk_version}-${target}.tar.gz"
base="${RELEASE_BASE_URL}/${tag}"

tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/install-pinned-qpk.XXXXXX")
trap 'rm -rf "$tmp_dir"' EXIT

for name in SHA256SUMS SHA256SUMS.sig release.pem "$archive"; do
  curl --proto '=https' --tlsv1.2 -fsSL --retry 3 "${base}/${name}" -o "${tmp_dir}/${name}" \
    || fail "failed to download ${base}/${name}"
done

# 1. Verify release.pem matches the pinned official Quicksilver publisher fingerprint.
actual_key_sha=$(openssl pkey -pubin -in "${tmp_dir}/release.pem" -outform DER | sha256_stdin)
if [[ "$actual_key_sha" != "$PINNED_KEY_SHA256" ]]; then
  fail "release.pem DER SHA-256 ($actual_key_sha) disagrees with pinned official key ($PINNED_KEY_SHA256)"
fi

# 2. Verify OpenSSL SHA-256 signature over SHA256SUMS.
openssl dgst -sha256 -verify "${tmp_dir}/release.pem" \
  -signature "${tmp_dir}/SHA256SUMS.sig" "${tmp_dir}/SHA256SUMS" >/dev/null \
  || fail "SHA256SUMS.sig verification failed against release.pem"

# 3. Verify exact SHA-256 entry for the target archive (and release.pem if listed in SHA256SUMS).
matches=$(awk -v f="$archive" '$2 == f { print $1 }' "${tmp_dir}/SHA256SUMS")
count=$(printf '%s\n' "$matches" | sed '/^$/d' | wc -l | tr -d ' ')
[[ "$count" -eq 1 ]] || fail "expected exactly 1 SHA256SUMS entry for $archive, found $count"
got=$(sha256_file "${tmp_dir}/${archive}")
if [[ "$got" != "$matches" ]]; then
  fail "SHA-256 mismatch for $archive (got $got, expected $matches)"
fi

pem_matches=$(awk '$2 == "release.pem" { print $1 }' "${tmp_dir}/SHA256SUMS")
pem_count=$(printf '%s\n' "$pem_matches" | sed '/^$/d' | wc -l | tr -d ' ')
if [[ "$pem_count" -gt 1 ]]; then
  fail "expected at most 1 SHA256SUMS entry for release.pem, found $pem_count"
elif [[ "$pem_count" -eq 1 ]]; then
  got_pem=$(sha256_file "${tmp_dir}/release.pem")
  if [[ "$got_pem" != "$pem_matches" ]]; then
    fail "SHA-256 mismatch for release.pem (got $got_pem, expected $pem_matches)"
  fi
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

echo "install-pinned-qpk: verified ${got_ver} (${target}) against official key ${PINNED_KEY_SHA256:0:12}..."
