#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build a deterministic Quickpack closure source archive for quicksilver-ai/omlx.
#
# Usage:
#   scripts/package-qpk-source.sh [output-path] [git-ref]
#
# Packs ONLY the serving runtime closure required by packages/omlx/quickpack.yaml
# (subdir: packages/omlx):
#   LICENSE, NOTICE, pyproject.toml, setup.py, packages/omlx/, omlx/, and
#   apps/omlx-web/omlx_web/ (offline /admin web UI, fonts, and JS/CSS assets).
# Excludes non-serving trees (tests/, apps/omlx-mac/, apps/omlx-web/tests/, docs/,
# README*.md, Formula/, .github/) and large offline eval/benchmark/quantization
# data files (omlx/eval/data/, omlx/admin/bench_corpora/,
# omlx/oq*_calibration_data.json), which remain intact in the full repository and
# Homebrew distributions.
set -euo pipefail

REPO_ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)"
GIT_REF="${2:-HEAD}"

VERSION="$(git -C "$REPO_ROOT" show "$GIT_REF:omlx/_version.py" | sed -n 's/^__version__ = "\([^"]*\)"$/\1/p')"
if [ -z "$VERSION" ]; then
    printf 'package-qpk-source.sh: failed to read __version__ from %s:omlx/_version.py\n' "$GIT_REF" >&2
    exit 1
fi

OUT_PATH="${1:-$REPO_ROOT/omlx-$VERSION-source.tar.gz}"
case "$OUT_PATH" in
    /*) ;;
    *) OUT_PATH="$PWD/$OUT_PATH" ;;
esac

mkdir -p "$(dirname -- "$OUT_PATH")"

# Use a fixed mtime from the commit and gzip -n for byte-for-byte reproducibility.
TMP_TAR="$OUT_PATH.tmp.$$"
trap 'rm -f "$TMP_TAR"' EXIT INT TERM

git -C "$REPO_ROOT" archive \
    --format=tar \
    "$GIT_REF" \
    -- \
    LICENSE \
    NOTICE \
    pyproject.toml \
    setup.py \
    packages/omlx \
    omlx \
    apps/omlx-web/omlx_web \
    ':(exclude)omlx/eval/data' \
    ':(exclude)omlx/admin/bench_corpora' \
    ':(exclude)omlx/oq_calibration_data.json' \
    ':(exclude)omlx/oqe_calibration_data.json' \
    ':(exclude)omlx/oqe_refine_calibration_data.json' \
    | gzip -n -9 > "$TMP_TAR"

mv "$TMP_TAR" "$OUT_PATH"
trap - EXIT INT TERM

printf '%s\n' "$OUT_PATH"
