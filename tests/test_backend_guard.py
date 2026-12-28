# SPDX-License-Identifier: Apache-2.0
"""Tests for fail-closed Quicksilver MLX backend enforcement."""

from __future__ import annotations

import types
import pytest

from omlx import backend_guard, cli, server
from omlx.backend_guard import (
    ALLOW_STOCK_MLX_ENV,
    QuicksilverBackendRequiredError,
    is_quicksilver_mlx,
    require_quicksilver_backend,
    stock_mlx_allowed,
)


def test_quicksilver_version_passes():
    assert is_quicksilver_mlx("0.33.0+quicksilver") is True
    assert is_quicksilver_mlx("0.33.0") is False
    assert is_quicksilver_mlx("") is False
    assert (
        require_quicksilver_backend(version="0.33.0+quicksilver", env={})
        == "0.33.0+quicksilver"
    )


def test_stock_and_missing_mlx_fail_closed():
    for bad in ("0.33.0", "0.32.5", ""):
        with pytest.raises(QuicksilverBackendRequiredError) as exc_info:
            require_quicksilver_backend(version=bad, env={})
        msg = str(exc_info.value)
        assert "libquicksilver.dylib" in msg
        assert "--allow-stock-mlx" in msg
        assert ALLOW_STOCK_MLX_ENV in msg


@pytest.mark.parametrize("raw", ["0", "false", "no", "", "   ", "off"])
def test_falsy_env_values_still_fail_closed(raw):
    assert stock_mlx_allowed(env={ALLOW_STOCK_MLX_ENV: raw}) is False
    with pytest.raises(QuicksilverBackendRequiredError):
        require_quicksilver_backend(version="0.33.0", env={ALLOW_STOCK_MLX_ENV: raw})


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", " Yes "])
def test_explicit_env_opt_in_allows_stock_mlx(raw, caplog):
    assert stock_mlx_allowed(env={ALLOW_STOCK_MLX_ENV: raw}) is True
    with caplog.at_level("WARNING"):
        ver = require_quicksilver_backend(
            version="0.33.0", env={ALLOW_STOCK_MLX_ENV: raw}
        )
    assert ver == "0.33.0"
    assert "stock Apple MLX" in caplog.text


def test_explicit_flag_opt_in_allows_stock_mlx(caplog):
    with caplog.at_level("WARNING"):
        ver = require_quicksilver_backend(
            allow_stock_mlx=True, version="0.33.0", env={}
        )
    assert ver == "0.33.0"
    assert "explicit opt-in" in caplog.text


def test_cli_serve_command_fails_closed_on_stock_mlx(monkeypatch, capsys):
    monkeypatch.delenv(ALLOW_STOCK_MLX_ENV, raising=False)
    monkeypatch.setattr(backend_guard, "detect_mlx_version", lambda: "0.33.0")
    args = types.SimpleNamespace(allow_stock_mlx=False)
    with pytest.raises(SystemExit) as exc_info:
        cli.serve_command(args)
    assert exc_info.value.code == 1
    assert "libquicksilver.dylib" in capsys.readouterr().err


def test_cli_lifecycle_start_fails_closed_but_stop_does_not(monkeypatch, capsys):
    monkeypatch.delenv(ALLOW_STOCK_MLX_ENV, raising=False)
    monkeypatch.setattr(backend_guard, "detect_mlx_version", lambda: "0.33.0")
    start_args = types.SimpleNamespace(
        command="start", timeout=1.0, no_wait=True, allow_stock_mlx=False
    )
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
    monkeypatch.setattr(backend_guard, "detect_mlx_version", lambda: "0.33.0")
    monkeypatch.setattr("sys.argv", ["omlx.server", "--model-dir", "/tmp"])
    with pytest.raises(SystemExit) as exc_info:
        server.main()
    assert exc_info.value.code == 1
    assert "libquicksilver.dylib" in capsys.readouterr().err
