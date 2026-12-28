# SPDX-License-Identifier: Apache-2.0
"""Tests for Quickpack packaging metadata, hash-pinned requirements, and launcher."""

from __future__ import annotations

import os
import re
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
OMLX_DIR = REPO_ROOT / "omlx"
QPK_PKG_DIR = REPO_ROOT / "packages" / "omlx"
MANIFEST_PATH = QPK_PKG_DIR / "quickpack.yaml"
LAUNCHER_PATH = QPK_PKG_DIR / "bin" / "0mlx"
BUILD_REQS_PATH = QPK_PKG_DIR / "qpk-build-requirements.txt"
RUNTIME_REQS_PATH = QPK_PKG_DIR / "qpk-requirements.txt"
PACKAGE_SCRIPT_PATH = REPO_ROOT / "scripts" / "package-qpk-source.sh"

_SHA256_RE = re.compile(r"--hash=sha256:[0-9a-f]{64}\b")
_GIT_SHA_RE = re.compile(
    r"([A-Za-z0-9_.-]+)\s*@\s*git\+https://github\.com/([^/@]+/[^/@]+)@([0-9a-f]{40})"
)


def _parse_logical_requirement_lines(path: Path) -> list[str]:
    """Join backslash-continued requirement entries, stripping comments and blanks."""
    entries: list[str] = []
    buf: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            if buf:
                entries.append(" ".join(buf))
                buf = []
            continue
        if line.endswith("\\"):
            buf.append(line[:-1].strip())
        else:
            buf.append(line)
            entries.append(" ".join(buf))
            buf = []
    if buf:
        entries.append(" ".join(buf))
    return entries


def test_quickpack_manifest_contract():
    assert MANIFEST_PATH.is_file()
    raw_text = MANIFEST_PATH.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)

    pkg = data["package"]
    assert pkg["name"] == "omlx"
    assert pkg["publish"] is True
    assert pkg["kind"] == "lib"
    assert pkg["license"] == "Apache-2.0"

    version_text = (OMLX_DIR / "_version.py").read_text(encoding="utf-8")
    m = re.search(r'^__version__\s*=\s*"([^"]+)"', version_text, re.MULTILINE)
    assert m is not None
    assert pkg["version"] == m.group(1)

    assert data["bin"] == {"0mlx": "bin/0mlx"}
    # Zero waivers policy: no security.waive or licenses.waive entries.
    assert "security" not in data
    assert "waive" not in raw_text


def test_launcher_is_regular_executable_file():
    st = os.lstat(LAUNCHER_PATH)
    assert stat.S_ISREG(st.st_mode), "omlx/bin/0mlx must be a regular file, not a symlink"
    assert (st.st_mode & 0o111) != 0, "omlx/bin/0mlx must have executable permission bits"

    script_st = os.lstat(PACKAGE_SCRIPT_PATH)
    assert stat.S_ISREG(script_st.st_mode)
    assert (script_st.st_mode & 0o111) != 0


@pytest.mark.parametrize("reqs_path", [BUILD_REQS_PATH, RUNTIME_REQS_PATH])
def test_requirements_are_fully_hash_pinned(reqs_path: Path):
    assert reqs_path.is_file()
    entries = _parse_logical_requirement_lines(reqs_path)
    assert entries, f"{reqs_path.name} must not be empty"

    for entry in entries:
        assert "git+" not in entry, f"git+ URLs are not hash-pinnable: {entry}"
        assert "file://" not in entry, f"local file URLs are forbidden: {entry}"
        hashes = _SHA256_RE.findall(entry)
        assert hashes, f"requirement missing --hash=sha256:<64hex>: {entry}"
        req_spec = entry.split("--hash=", 1)[0].strip()
        assert "==" in req_spec or " @ https://github.com/" in req_spec, (
            f"requirement must be pinned with == or immutable GitHub archive URL: {req_spec}"
        )


def test_github_archive_pins_match_pyproject_commits():
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    # Inspect only [project] dependencies block (before [project.optional-dependencies]).
    deps_section = pyproject_text.split("[project.optional-dependencies]", 1)[0]
    expected = {
        name.lower(): (repo, sha)
        for name, repo, sha in _GIT_SHA_RE.findall(deps_section)
    }
    assert expected, "expected git-pinned dependencies in pyproject.toml"

    runtime_text = RUNTIME_REQS_PATH.read_text(encoding="utf-8")
    for name, (repo, sha) in expected.items():
        archive_url = f"https://github.com/{repo}/archive/{sha}.tar.gz"
        assert archive_url in runtime_text, (
            f"{RUNTIME_REQS_PATH.name} missing pinned archive {archive_url} for {name}"
        )


def test_launcher_fails_closed_on_invalid_python():
    env = os.environ.copy()
    env["ZEROMLX_PYTHON"] = "/usr/bin/false"
    proc = subprocess.run(
        [str(LAUNCHER_PATH), "--help"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode != 0
    assert "ZEROMLX_PYTHON" in proc.stderr


def test_missing_bench_corpus_names_file_and_source(monkeypatch, tmp_path):
    import omlx.admin.benchmark as bench

    bench._load_bench_corpus.cache_clear()
    monkeypatch.setattr(bench, "_BENCH_CORPUS_DIR", tmp_path)
    try:
        with pytest.raises(FileNotFoundError, match=r"code_python\.txt.*quicksilver-ai/omlx"):
            bench._load_bench_corpus(bench.BenchmarkContextProfile.CODE_PYTHON)
    finally:
        bench._load_bench_corpus.cache_clear()


def test_missing_eval_dataset_names_file_and_source(tmp_path):
    from omlx.eval.datasets import load_jsonl

    missing = tmp_path / "kmmlu_test.jsonl"
    with pytest.raises(FileNotFoundError, match=r"kmmlu_test\.jsonl.*quicksilver-ai/omlx"):
        load_jsonl(missing)


def test_missing_calibration_corpus_names_file_and_source(monkeypatch):
    import omlx.oq as oq

    real_exists = Path.exists

    def fake_exists(self):
        if self.name in {
            "oq_calibration_data.json",
            "oqe_calibration_data.json",
            "oqe_refine_calibration_data.json",
        }:
            return False
        return real_exists(self)

    monkeypatch.setattr(Path, "exists", fake_exists)
    with pytest.raises(FileNotFoundError, match=r"oqe_calibration_data\.json.*quicksilver-ai/omlx"):
        oq._load_calibration_data(tokenizer=None, dataset=oq._OQE_CALIB_DATASET)
    with pytest.raises(FileNotFoundError, match=r"oq_calibration_data\.json.*quicksilver-ai/omlx"):
        oq._load_calibration_data(tokenizer=None, dataset="code_multilingual")
