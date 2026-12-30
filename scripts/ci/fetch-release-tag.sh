#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Fetches the release tag <tag> from origin and checks that it is the signed annotated tag of <commit>.
# Every job that publishes from a tag runs this first: actions/checkout writes the commit into
# refs/tags/<tag>, so the tag object, with its signature and message, is missing after a checkout.
#
# GitHub's answer proves only that the signing key belongs to the account of the tagger. That the tagger may
# release comes from the repository settings: only admins can push a release tag (ruleset "release tags"), and
# each publish job waits for an approval (environment qpk-release).
#
# usage: GH_TOKEN=... GITHUB_REPOSITORY=<owner/repo> scripts/ci/fetch-release-tag.sh <tag> <commit>
set -euo pipefail

fail() {
  echo "fetch-release-tag: $*" >&2
  exit 1
}

[[ $# -eq 2 && -n "$1" && -n "$2" ]] || fail "usage: fetch-release-tag.sh <tag> <commit>"
tag=$1
commit=$2
ref="refs/tags/$tag"

git fetch --quiet --force --no-tags origin "+$ref:$ref"
type=$(git cat-file -t "$ref")
[[ "$type" == tag ]] || fail "$tag is not an annotated tag, it names a $type"
body=$(git cat-file tag "$ref")
[[ "$body" == "object $commit"$'\n'* ]] || fail "$tag does not name commit $commit"
[[ "$body" == *"-----BEGIN SSH SIGNATURE-----"* ]] || fail "$tag has no SSH signature"
object=$(git rev-parse "$ref")
verified=$(gh api "repos/$GITHUB_REPOSITORY/git/tags/$object" --jq .verification.verified)
[[ "$verified" == true ]] || fail "GitHub does not accept the signature of $tag"
echo "fetch-release-tag: $tag is the signed tag $object of commit $commit"
