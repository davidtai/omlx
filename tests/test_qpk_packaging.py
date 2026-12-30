# SPDX-License-Identifier: Apache-2.0
"""Tests for Quickpack packaging metadata, hash-pinned requirements, and launcher."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import subprocess
import tarfile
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
    # Zero license waivers; security waivers are strictly limited to exact
    # SHA-256-pinned offline web UI JS files verified against files on disk.
    assert "licenses" not in data
    waivers = data.get("security", {}).get("waive", [])
    expected_waived_paths = {
        "apps/omlx-web/omlx_web/static/js/cluster.js",
        "apps/omlx-web/omlx_web/static/js/dashboard.js",
        "apps/omlx-web/omlx_web/static/js/highlight.min.js",
        "apps/omlx-web/omlx_web/static/js/hljs-bash.min.js",
    }
    assert {w["path"] for w in waivers} == expected_waived_paths
    assert len(waivers) == len(expected_waived_paths)
    for w in waivers:
        target = REPO_ROOT / w["path"]
        assert target.is_file(), f"waived file missing: {target}"
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        assert w["sha256"] == digest, f"waiver sha256 mismatch for {w['path']}"
        assert isinstance(w.get("reason"), str) and w["reason"].strip()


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


def test_runtime_requirements_pins_quicksilver_mlx_wheels_and_forbids_mlx_metal():
    """qpk-requirements.txt must pin Quicksilver MLX wheels for all 3 Python ABIs
    (3.11, 3.12, 3.13) with SHA-256 hashes and must never include stock mlx or mlx-metal."""
    entries = _parse_logical_requirement_lines(RUNTIME_REQS_PATH)
    req_names = [re.split(r"[\s=;@<>!~]", e, maxsplit=1)[0].lower() for e in entries]
    assert "mlx-metal" not in req_names, (
        "qpk-requirements.txt must not install stock mlx-metal beside Quicksilver MLX"
    )
    assert "mlx_metal" not in req_names

    mlx_entries = [e for e, name in zip(entries, req_names) if name == "mlx"]
    assert len(mlx_entries) == 3, f"expected 3 ABI-pinned Quicksilver mlx wheels, got {mlx_entries}"

    seen_abis: set[str] = set()
    for entry in mlx_entries:
        assert not entry.startswith("mlx=="), f"stock PyPI mlx== pin is forbidden: {entry}"
        assert "https://github.com/quicksilver-ai/quicksilver/releases/download/mlx-v0.33.0-qs.1/" in entry
        assert "%2Bquicksilver.1-" in entry
        assert _SHA256_RE.findall(entry), f"missing SHA-256 hash on {entry}"
        m = re.search(r'python_version\s*==\s*"(3\.1[123])"', entry)
        assert m is not None, f"missing python_version marker on {entry}"
        py_ver = m.group(1)
        cp_tag = "cp" + py_ver.replace(".", "")
        assert f"-{cp_tag}-{cp_tag}-macosx_27_0_arm64.whl" in entry, (
            f"wheel ABI tag mismatch for {py_ver}: {entry}"
        )
        seen_abis.add(py_ver)

    assert seen_abis == {"3.11", "3.12", "3.13"}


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


def _make_staged_launcher_tree(tmp_path: Path, cli_body: str) -> tuple[Path, Path, Path, str]:
    """Create a minimal Quickpack closure tree and matching pre-stamped venv."""
    import hashlib
    import shutil
    import sys

    pkg_root = tmp_path / "pkg"
    qpk_dir = pkg_root / "packages" / "omlx"
    bin_dir = qpk_dir / "bin"
    omlx_dir = pkg_root / "omlx"
    bin_dir.mkdir(parents=True)
    omlx_dir.mkdir(parents=True)

    launcher = bin_dir / "0mlx"
    shutil.copy2(LAUNCHER_PATH, launcher)
    os.chmod(launcher, 0o755)
    shutil.copy2(MANIFEST_PATH, qpk_dir / "quickpack.yaml")
    build_reqs = qpk_dir / "qpk-build-requirements.txt"
    runtime_reqs = qpk_dir / "qpk-requirements.txt"
    build_reqs.write_text(
        "# minimal build reqs for launcher unit test\n"
        "pip==26.3.1 \\\n"
        "    --hash=sha256:5a08f47025d7d2502ca1434017098ba9ad26ab253cbfde8065aa4accc0d22afb\n",
        encoding="utf-8",
    )
    runtime_reqs.write_text("# empty runtime reqs for launcher unit test\n", encoding="utf-8")
    (omlx_dir / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy2(OMLX_DIR / "backend_guard.py", omlx_dir / "backend_guard.py")
    (omlx_dir / "cli.py").write_text(cli_body, encoding="utf-8")

    py_tag = f"py{sys.version_info[0]}{sys.version_info[1]}"
    h = hashlib.sha256()
    h.update(py_tag.encode("utf-8") + b"\0")
    h.update(build_reqs.read_bytes() + b"\0")
    h.update(runtime_reqs.read_bytes() + b"\0")
    venv_key = h.hexdigest()[:16]

    venv_dir = tmp_path / "venv"
    venv_bin = venv_dir / "bin"
    site_packages = (
        venv_dir
        / "lib"
        / f"python{sys.version_info[0]}.{sys.version_info[1]}"
        / "site-packages"
    )
    venv_bin.mkdir(parents=True)
    site_packages.mkdir(parents=True)
    # Create a real minimal pyvenv.cfg so sysconfig.get_path("purelib") resolves
    # inside tmp_path/venv rather than the host Python installation.
    (venv_dir / "pyvenv.cfg").write_text(
        f"home = {os.path.dirname(os.path.realpath(sys.executable))}\n"
        "include-system-site-packages = false\n",
        encoding="utf-8",
    )
    os.symlink(os.path.realpath(sys.executable), venv_bin / "python")
    (venv_dir / ".qpk-ready").write_text(f"{venv_key}\n", encoding="utf-8")
    return pkg_root, launcher, venv_dir, venv_key


def test_launcher_runs_updated_source_without_reinstalling_and_beats_pythonpath(tmp_path):
    pkg_root, launcher, venv_dir, _ = _make_staged_launcher_tree(
        tmp_path,
        "def main():\n    print('REV-1')\n",
    )
    decoy = tmp_path / "decoy"
    (decoy / "omlx").mkdir(parents=True)
    (decoy / "omlx" / "__init__.py").write_text("", encoding="utf-8")
    (decoy / "omlx" / "cli.py").write_text("def main():\n    print('DECOY')\n", encoding="utf-8")

    env = os.environ.copy()
    env["ZEROMLX_PYTHON"] = os.path.realpath(str(venv_dir / "bin" / "python"))
    env["ZEROMLX_VENV_DIR"] = str(venv_dir)
    env["PYTHONPATH"] = str(decoy)

    r1 = subprocess.run([str(launcher)], env=env, capture_output=True, text=True, timeout=15)
    assert r1.returncode == 0, r1.stderr
    assert r1.stdout.strip() == "REV-1"

    # Modify source under PKG_ROOT with the same version and same venv stamp:
    # the next invocation must run REV-2 immediately.
    (pkg_root / "omlx" / "cli.py").write_text("def main():\n    print('REV-2')\n", encoding="utf-8")
    r2 = subprocess.run([str(launcher)], env=env, capture_output=True, text=True, timeout=15)
    assert r2.returncode == 0, r2.stderr
    assert r2.stdout.strip() == "REV-2"


def test_launcher_ignores_cwd_shadow_modules(tmp_path):
    _, launcher, venv_dir, _ = _make_staged_launcher_tree(
        tmp_path,
        "def main():\n    print('CHECKED-TREE')\n",
    )
    hostile_cwd = tmp_path / "hostile-cwd"
    (hostile_cwd / "omlx").mkdir(parents=True)
    (hostile_cwd / "hashlib.py").write_text(
        "raise RuntimeError('cwd hashlib must not run')\n", encoding="utf-8"
    )
    (hostile_cwd / "omlx" / "__init__.py").write_text("", encoding="utf-8")
    (hostile_cwd / "omlx" / "cli.py").write_text(
        "def main():\n    raise RuntimeError('cwd omlx must not run')\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["ZEROMLX_PYTHON"] = os.path.realpath(str(venv_dir / "bin" / "python"))
    env["ZEROMLX_VENV_DIR"] = str(venv_dir)
    r = subprocess.run(
        [str(launcher)],
        cwd=str(hostile_cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "CHECKED-TREE"


def test_launcher_refuses_venv_dir_inside_pkg_root(tmp_path):
    pkg_root, launcher, venv_dir, _ = _make_staged_launcher_tree(
        tmp_path,
        "def main():\n    print('OK')\n",
    )
    env = os.environ.copy()
    env["ZEROMLX_PYTHON"] = os.path.realpath(str(venv_dir / "bin" / "python"))
    env["ZEROMLX_VENV_DIR"] = str(pkg_root / "nested-venv")
    r = subprocess.run([str(launcher)], env=env, capture_output=True, text=True, timeout=15)
    assert r.returncode != 0
    assert "inside installed package tree" in r.stderr


def test_package_script_fails_closed_on_bad_ref(tmp_path):
    out = tmp_path / "bad.tar.gz"
    r = subprocess.run(
        [str(PACKAGE_SCRIPT_PATH), str(out), "nonexistent-ref-000000"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert r.returncode != 0
    assert not out.exists()


def test_package_script_includes_omlx_web_and_excludes_non_serving_trees(tmp_path):
    out = tmp_path / "omlx-test-source.tar.gz"
    r = subprocess.run(
        [str(PACKAGE_SCRIPT_PATH), str(out), "HEAD"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    with tarfile.open(out, "r:gz") as tf:
        names = set(tf.getnames())
    for required in (
        "LICENSE",
        "NOTICE",
        "packages/omlx/quickpack.yaml",
        "packages/omlx/bin/0mlx",
        "omlx/_version.py",
        "apps/omlx-web/omlx_web/__init__.py",
        "apps/omlx-web/omlx_web/THIRD-PARTY-LICENSES.txt",
        "apps/omlx-web/omlx_web/templates/dashboard.html",
        "apps/omlx-web/omlx_web/static/css/tailwind.css",
        "apps/omlx-web/omlx_web/static/js/highlight.min.js",
    ):
        assert required in names, f"missing {required} from Quickpack archive"
    with tarfile.open(out, "r:gz") as tf:
        lic_fh = tf.extractfile("apps/omlx-web/omlx_web/THIRD-PARTY-LICENSES.txt")
        assert lic_fh is not None
        lic_text = lic_fh.read().decode("utf-8")
    for comp in (
        "Alpine.js",
        "Lucide",
        "Marked",
        "marked-highlight",
        "Highlight.js",
        "KaTeX",
        "Gridstack",
        "DOMPurify",
        "Tailwind CSS",
        "Inter Font",
        "Noto Sans",
        "SIL OPEN FONT LICENSE",
    ):
        assert comp in lic_text, f"missing {comp} in THIRD-PARTY-LICENSES.txt"
    assert not any(n.startswith("apps/omlx-web/tests/") for n in names)
    assert not any(n.startswith("apps/omlx-mac/") for n in names)
    assert not any(n.startswith("tests/") for n in names)


def test_launcher_registers_omlx_web_in_pth_when_present(tmp_path):
    pkg_root, launcher, venv_dir, _ = _make_staged_launcher_tree(
        tmp_path,
        (
            "import subprocess, sys, omlx_web\n"
            "def main():\n"
            "    child = subprocess.check_output(\n"
            "        [sys.executable, '-c', 'import omlx_web; print(omlx_web.MARKER)'],\n"
            "        text=True,\n"
            "    ).strip()\n"
            "    print(f'WEB:{omlx_web.MARKER}:{child}')\n"
        ),
    )
    web_pkg = pkg_root / "apps" / "omlx-web" / "omlx_web"
    web_pkg.mkdir(parents=True)
    (web_pkg / "__init__.py").write_text("MARKER = 'OMLX_WEB_OK'\n", encoding="utf-8")

    env = os.environ.copy()
    env["ZEROMLX_PYTHON"] = os.path.realpath(str(venv_dir / "bin" / "python"))
    env["ZEROMLX_VENV_DIR"] = str(venv_dir)
    r = subprocess.run([str(launcher)], env=env, capture_output=True, text=True, timeout=15)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "WEB:OMLX_WEB_OK:OMLX_WEB_OK"


def test_launcher_writes_nothing_into_readonly_pkg_root(tmp_path):
    pkg_root, launcher, venv_dir, _ = _make_staged_launcher_tree(
        tmp_path,
        (
            "import subprocess, sys\n"
            "def main():\n"
            "    out = subprocess.check_output(\n"
            "        [sys.executable, '-m', 'omlx.child_worker'], text=True\n"
            "    ).strip()\n"
            "    print(f'RO-OK:{out}')\n"
        ),
    )
    (pkg_root / "omlx" / "child_worker.py").write_text(
        "import os, omlx\n"
        "print('CHILD-OK:' + os.environ.get('PYTHONPATH', 'UNSET'))\n",
        encoding="utf-8",
    )
    before = sorted(p.relative_to(pkg_root).as_posix() for p in pkg_root.rglob("*"))

    # Make the entire package tree read-only (simulating an immutable qpk store).
    for root_dir, dirs, files in os.walk(pkg_root, topdown=False):
        for fn in files:
            p = Path(root_dir) / fn
            mode = p.stat().st_mode
            os.chmod(p, mode & ~0o222)
        for dn in dirs:
            p = Path(root_dir) / dn
            os.chmod(p, 0o555)
    os.chmod(pkg_root, 0o555)

    try:
        decoy = tmp_path / "decoy_child"
        (decoy / "omlx").mkdir(parents=True)
        (decoy / "omlx" / "__init__.py").write_text("", encoding="utf-8")
        (decoy / "omlx" / "child_worker.py").write_text(
            "raise RuntimeError('decoy child must not run')\n", encoding="utf-8"
        )
        env = os.environ.copy()
        env["ZEROMLX_PYTHON"] = os.path.realpath(str(venv_dir / "bin" / "python"))
        env["ZEROMLX_VENV_DIR"] = str(venv_dir)
        env["PYTHONPATH"] = str(decoy)
        env.pop("PYTHONDONTWRITEBYTECODE", None)
        r = subprocess.run(
            [str(launcher)],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == "RO-OK:CHILD-OK:UNSET"
        after = sorted(p.relative_to(pkg_root).as_posix() for p in pkg_root.rglob("*"))
        assert after == before
    finally:
        for root_dir, dirs, files in os.walk(pkg_root):
            os.chmod(root_dir, 0o755)
            for fn in files:
                p = Path(root_dir) / fn
                os.chmod(p, p.stat().st_mode | 0o200)


def test_launcher_refuses_non_empty_unmanaged_venv_dir(tmp_path):
    _, launcher, venv_dir, _ = _make_staged_launcher_tree(
        tmp_path,
        "def main():\n    print('OK')\n",
    )
    user_dir = tmp_path / "existing-user-project"
    user_dir.mkdir()
    sentinel = user_dir / "important.txt"
    sentinel.write_text("do not delete", encoding="utf-8")

    env = os.environ.copy()
    env["ZEROMLX_PYTHON"] = os.path.realpath(str(venv_dir / "bin" / "python"))
    env["ZEROMLX_VENV_DIR"] = str(user_dir)
    r = subprocess.run([str(launcher)], env=env, capture_output=True, text=True, timeout=15)
    assert r.returncode != 0
    assert "refusing to overwrite" in r.stderr
    assert sentinel.read_text(encoding="utf-8") == "do not delete"


def test_launcher_reclaims_stale_dead_pid_lock(tmp_path):
    _, launcher, venv_dir, _ = _make_staged_launcher_tree(
        tmp_path,
        "def main():\n    print('RECLAIMED-OK')\n",
    )
    # Remove stamp so launcher enters provision_venv, then plant a stale lock
    # whose owner PID is guaranteed dead (use a finished child process's PID).
    (venv_dir / ".qpk-ready").unlink()
    target_venv = tmp_path / "fresh-venv"
    lock_dir = tmp_path / "fresh-venv.lock"
    lock_dir.mkdir()
    dead_proc = subprocess.Popen(["/usr/bin/true"])
    dead_proc.wait()
    (lock_dir / "pid").write_text(f"{dead_proc.pid}\n", encoding="utf-8")

    import sys

    # Use a fake python wrapper that satisfies version check and creates a real
    # venv (with a no-op pip stub so no network is touched) to exercise the real
    # lock takeover + .pth registration end-to-end.
    fake_py = tmp_path / "fake-py"
    real_py = os.path.realpath(str(venv_dir / "bin" / "python"))
    sp_rel = f"lib/python{sys.version_info[0]}.{sys.version_info[1]}/site-packages"
    fake_py.write_text(
        f"#!/bin/sh\n"
        f"if [ \"$1\" = \"-I\" ] && [ \"$2\" = \"-m\" ] && [ \"$3\" = \"venv\" ]; then\n"
        f"    \"{real_py}\" -I -m venv --without-pip \"$4\"\n"
        f"    mkdir -p \"$4/{sp_rel}/pip\" \"$4/{sp_rel}/mlx\"\n"
        f"    printf 'raise SystemExit(0)\\n' > \"$4/{sp_rel}/pip/__main__.py\"\n"
        f"    printf '' > \"$4/{sp_rel}/mlx/__init__.py\"\n"
        f"    printf '__version__ = \"0.33.0+quicksilver\"\\n' > \"$4/{sp_rel}/mlx/core.py\"\n"
        f"    exit 0\n"
        f"fi\n"
        f"exec \"{real_py}\" \"$@\"\n",
        encoding="utf-8",
    )
    os.chmod(fake_py, 0o755)

    env = os.environ.copy()
    env.pop("ZEROMLX_ALLOW_STOCK_MLX", None)
    env["ZEROMLX_PYTHON"] = str(fake_py)
    env["ZEROMLX_VENV_DIR"] = str(target_venv)
    r = subprocess.run([str(launcher)], env=env, capture_output=True, text=True, timeout=15)
    assert r.returncode == 0, r.stderr
    assert "reclaiming stale venv lock" in r.stderr
    assert r.stdout.strip() == "RECLAIMED-OK"
    assert not lock_dir.exists()


def test_launcher_provision_refuses_stock_mlx_unless_explicitly_opted_in(tmp_path):
    _, launcher, venv_dir, _ = _make_staged_launcher_tree(
        tmp_path,
        "def main():\n    print('LAUNCHED-OK')\n",
    )
    (venv_dir / ".qpk-ready").unlink()
    target_venv = tmp_path / "stock-venv"

    import sys

    fake_py = tmp_path / "fake-stock-py"
    real_py = os.path.realpath(str(venv_dir / "bin" / "python"))
    sp_rel = f"lib/python{sys.version_info[0]}.{sys.version_info[1]}/site-packages"
    fake_py.write_text(
        f"#!/bin/sh\n"
        f"if [ \"$1\" = \"-I\" ] && [ \"$2\" = \"-m\" ] && [ \"$3\" = \"venv\" ]; then\n"
        f"    \"{real_py}\" -I -m venv --without-pip \"$4\"\n"
        f"    mkdir -p \"$4/{sp_rel}/pip\" \"$4/{sp_rel}/mlx\"\n"
        f"    printf 'raise SystemExit(0)\\n' > \"$4/{sp_rel}/pip/__main__.py\"\n"
        f"    printf '' > \"$4/{sp_rel}/mlx/__init__.py\"\n"
        f"    printf '__version__ = \"0.33.0\"\\n' > \"$4/{sp_rel}/mlx/core.py\"\n"
        f"    exit 0\n"
        f"fi\n"
        f"exec \"{real_py}\" \"$@\"\n",
        encoding="utf-8",
    )
    os.chmod(fake_py, 0o755)

    env = os.environ.copy()
    env.pop("ZEROMLX_ALLOW_STOCK_MLX", None)
    env["ZEROMLX_PYTHON"] = str(fake_py)
    env["ZEROMLX_VENV_DIR"] = str(target_venv)
    r_refused = subprocess.run(
        [str(launcher)], env=env, capture_output=True, text=True, timeout=15
    )
    assert r_refused.returncode != 0
    assert "stock MLX" in r_refused.stderr
    assert not (target_venv / ".qpk-ready").exists()

    env["ZEROMLX_ALLOW_STOCK_MLX"] = "1"
    r_opt_in = subprocess.run(
        [str(launcher)], env=env, capture_output=True, text=True, timeout=15
    )
    assert r_opt_in.returncode == 0, r_opt_in.stderr
    assert r_opt_in.stdout.strip() == "LAUNCHED-OK"
    assert (target_venv / ".qpk-ready").is_file()


def test_build_requirements_pins_pip_and_launcher_bootstraps_pip_first(tmp_path):
    """qpk-build-requirements.txt pins pip>=26.0 with SHA-256 and 0mlx upgrades pip
    before installing build or runtime requirements (avoids pip 24.1..25.3
    InvalidVersion('music') failure on mlx-audio Metadata-Version 2.4 markers)."""
    entries = _parse_logical_requirement_lines(BUILD_REQS_PATH)
    pip_entries = [e for e in entries if e.startswith("pip==")]
    assert len(pip_entries) == 1, f"expected one pip== entry in {BUILD_REQS_PATH}, got {pip_entries}"
    pip_ver = pip_entries[0].split("pip==", 1)[1].split()[0]
    major = int(pip_ver.split(".", 1)[0])
    assert major >= 26, f"pinned pip must be >=26.0 (got {pip_ver})"
    assert _SHA256_RE.findall(pip_entries[0])

    # Exercise live launcher provisioning with a recording fake pip stub and verify exact order:
    #   call 1: extracted pip-only bootstrap req (contains ONLY pip==)
    #   call 2: qpk-build-requirements.txt
    #   call 3: qpk-requirements.txt
    pkg_root, launcher, venv_dir, _ = _make_staged_launcher_tree(
        tmp_path,
        "def main():\n    print('BOOT-ORDER-OK')\n",
    )
    (venv_dir / ".qpk-ready").unlink()
    target_venv = tmp_path / "order-venv"
    call_log = tmp_path / "pip-calls.txt"

    import sys

    fake_py = tmp_path / "fake-order-py"
    real_py = os.path.realpath(str(venv_dir / "bin" / "python"))
    sp_rel = f"lib/python{sys.version_info[0]}.{sys.version_info[1]}/site-packages"
    fake_py.write_text(
        f"#!/bin/sh\n"
        f"if [ \"$1\" = \"-I\" ] && [ \"$2\" = \"-m\" ] && [ \"$3\" = \"venv\" ]; then\n"
        f"    \"{real_py}\" -I -m venv --without-pip \"$4\"\n"
        f"    mkdir -p \"$4/{sp_rel}/pip\" \"$4/{sp_rel}/mlx\"\n"
        f"    cat > \"$4/{sp_rel}/pip/__main__.py\" <<'EOF_PIP'\n"
        f"import pathlib, sys\n"
        f"req_file = sys.argv[sys.argv.index('-r') + 1]\n"
        f"body = pathlib.Path(req_file).read_text(encoding='utf-8').strip()\n"
        f"with open({str(call_log)!r}, 'a', encoding='utf-8') as fh:\n"
        f"    fh.write(f'{{pathlib.Path(req_file).name}}|{{body.splitlines()[0]}}\\n')\n"
        f"EOF_PIP\n"
        f"    printf '' > \"$4/{sp_rel}/mlx/__init__.py\"\n"
        f"    printf '__version__ = \"0.33.0+quicksilver.1\"\\n' > \"$4/{sp_rel}/mlx/core.py\"\n"
        f"    exit 0\n"
        f"fi\n"
        f"exec \"{real_py}\" \"$@\"\n",
        encoding="utf-8",
    )
    os.chmod(fake_py, 0o755)

    env = os.environ.copy()
    env.pop("ZEROMLX_ALLOW_STOCK_MLX", None)
    env["ZEROMLX_PYTHON"] = str(fake_py)
    env["ZEROMLX_VENV_DIR"] = str(target_venv)
    r = subprocess.run([str(launcher)], env=env, capture_output=True, text=True, timeout=15)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "BOOT-ORDER-OK"
    calls = call_log.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 3, f"expected 3 pip install calls, got {calls}"
    assert calls[0] == ".qpk-pip-bootstrap.txt|pip==26.3.1 \\", calls
    assert calls[1].startswith("qpk-build-requirements.txt|"), calls
    assert calls[2].startswith("qpk-requirements.txt|"), calls

    # Negative: missing pip== in qpk-build-requirements.txt fails closed before pip runs.
    (pkg_root / "packages" / "omlx" / "qpk-build-requirements.txt").write_text(
        "wheel==0.48.0 --hash=sha256:3217dcc807155e45db462d7ef2431f5ddda0d7273b700d05a67b271ceb1287ab\n",
        encoding="utf-8",
    )
    env["ZEROMLX_VENV_DIR"] = str(tmp_path / "missing-pip-venv")
    r_bad = subprocess.run([str(launcher)], env=env, capture_output=True, text=True, timeout=15)
    assert r_bad.returncode != 0
    assert "missing hash-pinned pip==" in r_bad.stderr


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


def test_release_omlx_workflow_and_scripts_contract():
    """Verify release-omlx.yml is check/rehearse-only (no signing key in CI) and pins actions."""
    pinned_ed25519_key = (
        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICzOYXa9xiLVIIrMg7TVTrf6qOQjgP+sOxoWqZ8Ovc/u"
    )
    legacy_rsa_sha256 = "7b1855a75b5fce05ee98f6effcc7746973a9a70f287806249dbd0a70ec69d97f"
    install_script = REPO_ROOT / "scripts" / "ci" / "install-pinned-qpk.sh"
    workflow_path = REPO_ROOT / ".github" / "workflows" / "release-omlx.yml"

    st = os.lstat(install_script)
    assert stat.S_ISREG(st.st_mode), f"{install_script} must be a regular file"
    assert (st.st_mode & 0o111) != 0, f"{install_script} must be executable"

    install_text = install_script.read_text(encoding="utf-8")
    assert pinned_ed25519_key in install_text
    assert 'PINNED_PRINCIPAL="quicksilver-ai"' in install_text
    assert 'PINNED_NAMESPACE="qpk-release"' in install_text
    assert "ssh-keygen -Y verify" in install_text
    assert 'DEFAULT_QPK_VERSION="0.7.0"' in install_text
    assert "[test-key]" in install_text
    assert legacy_rsa_sha256 not in install_text
    assert "openssl " not in install_text
    assert "release.pub" not in install_text.replace("never trusts\n#      release.pub", "")

    wf_text = workflow_path.read_text(encoding="utf-8")
    wf = yaml.safe_load(wf_text)
    assert wf["on"]["push"]["tags"] == ["omlx-v*"]
    assert wf["on"]["workflow_dispatch"] == {}
    assert wf["permissions"] == {"contents": "read"}

    # No private signing keys, no qpk-release environment, and no publish job in CI.
    assert set(wf["jobs"].keys()) == {"stage"}
    assert "QPK_SIGNING_KEY_PEM" not in wf_text
    assert "qpk-release" not in wf_text
    assert "contents: write" not in wf_text

    stage_runs = "\n".join(s.get("run", "") for s in wf["jobs"]["stage"]["steps"])
    assert "--noconftest" in stage_runs
    assert "pytest==" in stage_runs and "PyYAML==" in stage_runs
    assert 'qpk" publish --check --no-sign' in stage_runs
    assert 'qpk" publish --apply' not in stage_runs
    assert "--package omlx" in stage_runs

    # Every third-party action in release-omlx.yml must be pinned to a 40-hex commit SHA.
    uses_refs = re.findall(r"^\s*-?\s*uses:\s*([^\s#]+)", wf_text, re.MULTILINE)
    assert uses_refs, "expected action references in release-omlx.yml"
    for ref in uses_refs:
        assert re.search(r"@[0-9a-f]{40}$", ref), f"action not SHA-pinned: {ref}"


def test_upstream_release_workflows_do_not_run_on_quicksilver_fork():
    """Upstream PyPI/Homebrew release workflows must not fire on quicksilver-ai/omlx releases."""
    for name in ("build-wheels.yml", "update-formula.yml"):
        wf = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))
        for job_name, job in wf["jobs"].items():
            cond = str(job.get("if", ""))
            assert "github.repository == 'jundot/omlx'" in cond, (
                f"{name}:{job_name} must guard against firing on quicksilver-ai/omlx releases"
            )

