# SPDX-License-Identifier: Apache-2.0
"""Tests for fail-closed Quicksilver MLX backend enforcement."""

from __future__ import annotations

import types
import pytest

from omlx import backend_guard, cli, server
from omlx.backend_guard import (
    ALLOW_STOCK_MLX_ENV,
    QuicksilverBackendRequiredError,
    check_macos_version,
    is_quicksilver_mlx,
    require_quicksilver_backend,
    stock_mlx_allowed,
)
from omlx.cluster import collective_worker, inference_worker, worker


def test_quicksilver_version_passes():
    assert is_quicksilver_mlx("0.33.0+quicksilver") is True
    assert is_quicksilver_mlx("0.33.0+quicksilver.1") is True
    assert is_quicksilver_mlx("0.33.0") is False
    assert is_quicksilver_mlx("") is False
    assert (
        require_quicksilver_backend(
            version="0.33.0+quicksilver.1", macos_version="27.2", env={}
        )
        == "0.33.0+quicksilver.1"
    )


def test_stock_mlx_fails_closed():
    for bad in ("0.33.0", "0.32.5"):
        with pytest.raises(QuicksilverBackendRequiredError) as exc_info:
            require_quicksilver_backend(version=bad, macos_version="27.2", env={})
        msg = str(exc_info.value)
        assert "libquicksilver.dylib" in msg
        assert "--allow-stock-mlx" in msg
        assert ALLOW_STOCK_MLX_ENV in msg


def test_failed_mlx_import_fails_closed_even_with_opt_in():
    with pytest.raises(QuicksilverBackendRequiredError) as exc_info:
        require_quicksilver_backend(
            allow_stock_mlx=True,
            version="",
            import_error="ImportError: dlopen failed",
            macos_version="27.2",
            env={ALLOW_STOCK_MLX_ENV: "1"},
        )
    msg = str(exc_info.value)
    assert "ImportError: dlopen failed" in msg
    assert "failed to load mlx.core" in msg


def test_macos_older_than_27_2_refused_with_clear_message():
    for old in ("27.1", "27.0", "26.4", "15.5"):
        with pytest.raises(QuicksilverBackendRequiredError) as exc_info:
            check_macos_version(macos_version=old)
        msg = str(exc_info.value)
        assert "requires macOS 27.2 or newer" in msg
        assert f"macOS {old}" in msg
    # 27.2 and newer pass cleanly.
    for ok in ("27.2", "27.2.1", "27.3", "28.0"):
        check_macos_version(macos_version=ok)


@pytest.mark.parametrize("raw", ["0", "false", "no", "", "   ", "off"])
def test_falsy_env_values_still_fail_closed(raw):
    assert stock_mlx_allowed(env={ALLOW_STOCK_MLX_ENV: raw}) is False
    with pytest.raises(QuicksilverBackendRequiredError):
        require_quicksilver_backend(
            version="0.33.0", macos_version="27.2", env={ALLOW_STOCK_MLX_ENV: raw}
        )


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", " Yes "])
def test_explicit_env_opt_in_allows_stock_mlx(raw, caplog):
    assert stock_mlx_allowed(env={ALLOW_STOCK_MLX_ENV: raw}) is True
    with caplog.at_level("WARNING"):
        ver = require_quicksilver_backend(
            version="0.33.0", macos_version="27.2", env={ALLOW_STOCK_MLX_ENV: raw}
        )
    assert ver == "0.33.0"
    assert "stock Apple MLX" in caplog.text


def test_explicit_flag_opt_in_allows_stock_mlx(caplog):
    with caplog.at_level("WARNING"):
        ver = require_quicksilver_backend(
            allow_stock_mlx=True, version="0.33.0", macos_version="27.2", env={}
        )
    assert ver == "0.33.0"
    assert "explicit opt-in" in caplog.text


def test_cli_serve_flushes_backend_banner_to_piped_stdout(tmp_path):
    """When stdout is redirected to a pipe/file (block-buffered), `0mlx serve`
    must flush the Backend banner line immediately before uvicorn starts."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    stub = tmp_path / "stub_site"
    (stub / "mlx").mkdir(parents=True)
    (stub / "mlx" / "__init__.py").write_text("", encoding="utf-8")
    (stub / "mlx" / "core.py").write_text(
        '__version__ = "0.33.0+quicksilver.1"\n', encoding="utf-8"
    )
    repo_root = str(Path(__file__).resolve().parents[1])
    driver = (
        "import os, sys, types\n"
        f"sys.path.insert(0, {repo_root!r})\n"
        f"sys.path.insert(0, {str(stub)!r})\n"
        "from omlx import backend_guard, cli, process_title, settings\n"
        "backend_guard.detect_mlx_metal_version = lambda: None\n"
        "backend_guard.check_macos_version = lambda macos_version=None: None\n"
        "process_title.set_process_title = lambda: None\n"
        "def _stop_after_banner(*a, **kw):\n"
        "    # Exit abruptly via os._exit so Python does NOT flush stdio buffers on shutdown!\n"
        "    os._exit(0)\n"
        "settings.init_settings = _stop_after_banner\n"
        "args = types.SimpleNamespace(allow_stock_mlx=False, base_path=None)\n"
        "cli.serve_command(args)\n"
    )
    env = os.environ.copy()
    env.pop("PYTHONUNBUFFERED", None)
    proc = subprocess.run(
        [sys.executable, "-c", driver],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Backend: Quicksilver (mlx 0.33.0+quicksilver.1)" in proc.stdout


def test_cli_serve_command_fails_closed_on_stock_mlx(monkeypatch, capsys):
    monkeypatch.delenv(ALLOW_STOCK_MLX_ENV, raising=False)
    monkeypatch.setattr(backend_guard, "probe_mlx_runtime", lambda: ("0.33.0", None))
    args = types.SimpleNamespace(allow_stock_mlx=False)
    with pytest.raises(SystemExit) as exc_info:
        cli.serve_command(args)
    assert exc_info.value.code == 1
    assert "libquicksilver.dylib" in capsys.readouterr().err


def test_cli_lifecycle_start_restart_reject_flag_and_fail_closed(monkeypatch, capsys):
    monkeypatch.delenv(ALLOW_STOCK_MLX_ENV, raising=False)
    monkeypatch.setattr(backend_guard, "probe_mlx_runtime", lambda: ("0.33.0", None))
    # start/restart must not expose --allow-stock-mlx (managed services do not inherit it).
    for cmd in ("start", "restart"):
        monkeypatch.setattr("sys.argv", ["0mlx", cmd, "--allow-stock-mlx"])
        with pytest.raises(SystemExit) as exc_info:
            cli.main()
        assert exc_info.value.code == 2
        capsys.readouterr()

    start_args = types.SimpleNamespace(command="start", timeout=1.0, no_wait=True)
    assert cli.lifecycle_command(start_args) == 1
    assert "libquicksilver.dylib" in capsys.readouterr().err

    # `stop` must never be blocked by the backend guard.
    monkeypatch.setattr("omlx.utils.install.is_app_bundle", lambda: False)
    monkeypatch.setattr("omlx.utils.install.is_homebrew", lambda: False)
    stop_args = types.SimpleNamespace(command="stop", timeout=1.0)
    assert cli.lifecycle_command(stop_args) == 1
    err = capsys.readouterr().err
    assert "libquicksilver.dylib" not in err


def test_server_main_fails_closed_on_stock_mlx(monkeypatch, capsys):
    monkeypatch.delenv(ALLOW_STOCK_MLX_ENV, raising=False)
    monkeypatch.setattr(backend_guard, "probe_mlx_runtime", lambda: ("0.33.0", None))
    monkeypatch.setattr("sys.argv", ["omlx.server", "--model-dir", "/tmp"])
    with pytest.raises(SystemExit) as exc_info:
        server.main()
    assert exc_info.value.code == 1
    assert "libquicksilver.dylib" in capsys.readouterr().err


def test_cluster_workers_fail_closed_on_stock_mlx(monkeypatch, capsys):
    monkeypatch.delenv(ALLOW_STOCK_MLX_ENV, raising=False)
    monkeypatch.setattr(backend_guard, "probe_mlx_runtime", lambda: ("0.33.0", None))

    assert worker.main(["--stdio", "--rank", "0"]) == 1
    assert "libquicksilver.dylib" in capsys.readouterr().err

    assert collective_worker.main() == 1
    assert "libquicksilver.dylib" in capsys.readouterr().err

    assert (
        inference_worker.main(
            [
                "--model",
                "/tmp/nonexistent-model",
                "--backend",
                "ring",
                "--port",
                "19000",
                "--deployment-id",
                "dep1",
                "--plan-hash",
                "abc",
                "--plan",
                "/tmp/plan.json",
            ]
        )
        == 1
    )
    assert "libquicksilver.dylib" in capsys.readouterr().err


def test_all_omlx_process_entrypoints_enforce_quicksilver_backend():
    """Walk every process entrypoint under omlx/ and verify it is either MLX-free
    or enforces require_quicksilver_backend()."""
    import ast
    from pathlib import Path

    omlx_root = Path(__file__).resolve().parents[1] / "omlx"
    non_mlx_allowlist = {
        "_hf_download_worker.py",
    }
    found_guarded: set[str] = set()
    found_non_mlx: set[str] = set()

    for py_path in sorted(omlx_root.rglob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path))
        has_main_block = any(
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
            for node in tree.body
        )
        if not has_main_block:
            continue

        rel = py_path.relative_to(omlx_root).as_posix()
        imports_mlx = any(
            (
                isinstance(node, ast.Import)
                and any(
                    a.name == "mlx" or a.name.startswith("mlx.") for a in node.names
                )
            )
            or (
                isinstance(node, ast.ImportFrom)
                and node.module is not None
                and (node.module == "mlx" or node.module.startswith("mlx."))
            )
            for node in ast.walk(tree)
        )
        calls_guard = any(
            isinstance(node, ast.Call)
            and (
                (isinstance(node.func, ast.Name) and node.func.id == "require_quicksilver_backend")
                or (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "require_quicksilver_backend"
                )
            )
            for node in ast.walk(tree)
        )

        if rel in non_mlx_allowlist:
            assert not imports_mlx, f"allowlisted non-MLX entrypoint {rel} imports mlx"
            found_non_mlx.add(rel)
        else:
            assert calls_guard, (
                f"omlx process entrypoint {rel} has __main__ without require_quicksilver_backend()"
            )
            found_guarded.add(rel)

    assert found_non_mlx == non_mlx_allowlist
    assert {
        "cli.py",
        "server.py",
        "prefill_helper/worker.py",
        "patches/deepseek_v41/convert.py",
        "cluster/worker.py",
        "cluster/collective_worker.py",
        "cluster/inference_worker.py",
        "cluster/pipeline_smoke_worker.py",
        "cluster/minimax_decode_smoke_worker.py",
        "cluster/performance_worker.py",
    }.issubset(found_guarded)


def test_deepseek_v41_convert_main_fails_closed_on_stock_mlx(monkeypatch, capsys):
    from omlx.patches.deepseek_v41 import convert as dsv41_convert

    monkeypatch.delenv(ALLOW_STOCK_MLX_ENV, raising=False)
    monkeypatch.setattr(backend_guard, "probe_mlx_runtime", lambda: ("0.33.0", None))

    called = {"convert": False}
    monkeypatch.setattr(
        dsv41_convert,
        "convert",
        lambda *a, **kw: called.__setitem__("convert", True),
    )
    rc = dsv41_convert.main(["--hf-path", "/tmp/hf", "--mlx-path", "/tmp/mlx"])
    assert rc == 1
    assert "libquicksilver.dylib" in capsys.readouterr().err
    assert not called["convert"]


def test_prefill_helper_worker_main_fails_closed_before_load_first(monkeypatch, capsys):
    import io
    from omlx.prefill_helper import worker as ph_worker

    monkeypatch.delenv(ALLOW_STOCK_MLX_ENV, raising=False)
    monkeypatch.setattr(backend_guard, "probe_mlx_runtime", lambda: ("0.33.0", None))

    called = {"replace": False, "load_first": False}
    monkeypatch.setattr(
        ph_worker,
        "_replace_running_helper",
        lambda *a, **kw: called.__setitem__("replace", True),
    )

    class _FakeAdapter:
        def load_first(self, *a, **kw):
            called["load_first"] = True
            raise AssertionError("load_first must not be called on stock MLX")

    monkeypatch.setattr(
        "omlx.prefill_helper.adapters.adapter_for", lambda _mt: _FakeAdapter()
    )
    monkeypatch.setattr("sys.stdin", io.StringIO("secret-token\n"))

    rc = ph_worker.main(
        [
            "--model",
            "/tmp/fake-model",
            "--model-type",
            "deepseek_v41",
            "--layers",
            "4",
            "--bind",
            "127.0.0.1",
        ]
    )
    assert rc == 1
    assert "libquicksilver.dylib" in capsys.readouterr().err
    assert not called["replace"]
    assert not called["load_first"]


def test_mixed_mlx_metal_alongside_quicksilver_fails_closed(monkeypatch):
    with pytest.raises(QuicksilverBackendRequiredError) as exc_info:
        require_quicksilver_backend(
            version="0.33.0+quicksilver.1",
            macos_version="27.2",
            mlx_metal_version="0.33.0",
            env={},
        )
    msg = str(exc_info.value)
    assert "mlx-metal" in msg
    assert "0.33.0" in msg
    assert "pip uninstall -y mlx mlx-metal" in msg

    # Runtime auto-probe path (version=None) also fails closed when mlx-metal is installed.
    monkeypatch.setattr(
        backend_guard, "probe_mlx_runtime", lambda: ("0.33.0+quicksilver.1", None)
    )
    monkeypatch.setattr(backend_guard, "detect_mlx_metal_version", lambda: "0.33.0")
    with pytest.raises(QuicksilverBackendRequiredError) as exc_info:
        require_quicksilver_backend(macos_version="27.2", env={})
    assert "mlx-metal" in str(exc_info.value)

    # Clean Quicksilver install (no mlx-metal distribution) passes.
    monkeypatch.setattr(backend_guard, "detect_mlx_metal_version", lambda: None)
    assert (
        require_quicksilver_backend(macos_version="27.2", env={})
        == "0.33.0+quicksilver.1"
    )


def test_prefill_helper_launcher_incompatible_checks_quicksilver_mlx(monkeypatch):
    from omlx import __version__ as omlx_version
    from omlx.prefill_helper import launcher as ph_launcher

    assert "'mlx_version'" in ph_launcher._INFO
    monkeypatch.delenv(ALLOW_STOCK_MLX_ENV, raising=False)

    assert (
        ph_launcher.incompatible(
            {"version": omlx_version, "mlx_version": "0.33.0+quicksilver.1"},
            None,
            "helper-mac",
        )
        is None
    )

    stock_msg = ph_launcher.incompatible(
        {"version": omlx_version, "mlx_version": "0.33.0"},
        None,
        "helper-mac",
    )
    assert stock_msg is not None
    assert "+quicksilver" in stock_msg
    assert "0.33.0" in stock_msg

    missing_msg = ph_launcher.incompatible(
        {"version": omlx_version},
        None,
        "helper-mac",
    )
    assert missing_msg is not None
    assert "+quicksilver" in missing_msg

    monkeypatch.setenv(ALLOW_STOCK_MLX_ENV, "1")
    assert (
        ph_launcher.incompatible(
            {"version": omlx_version, "mlx_version": "0.33.0"},
            None,
            "helper-mac",
        )
        is None
    )
