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
