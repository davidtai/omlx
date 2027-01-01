# SPDX-License-Identifier: Apache-2.0
"""Tests for admin reload models functionality."""

import asyncio
import json
import shutil
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import omlx.server  # noqa: F401 — ensure server module is imported first
import omlx.admin.routes as admin_routes
from omlx.engine_pool import EnginePool
from omlx.model_settings import (
    InitialSettingsResult,
    ModelSettings,
    ModelSettingsManager,
)
from omlx.settings import GlobalSettings


def _setup_mocks(
    engine_pool=None,
    settings_manager=None,
    global_settings=None,
):
    """Patch module-level getters and return originals for restoration."""
    originals = {
        "pool": admin_routes._get_engine_pool,
        "settings_manager": admin_routes._get_settings_manager,
        "global_settings": admin_routes._get_global_settings,
    }
    admin_routes._get_engine_pool = lambda: engine_pool
    admin_routes._get_settings_manager = lambda: settings_manager
    admin_routes._get_global_settings = lambda: global_settings
    return originals


def _restore_mocks(originals):
    admin_routes._get_engine_pool = originals["pool"]
    admin_routes._get_settings_manager = originals["settings_manager"]
    admin_routes._get_global_settings = originals["global_settings"]


class TestReloadModels:
    """Tests for _reload_models() helper."""

    def test_reload_success(self):
        """Successful reload: re-reads settings, re-discovers, preloads pinned."""
        pool = MagicMock()
        pool.model_count = 5
        pool.preload_pinned_models = AsyncMock()

        settings_manager = MagicMock()
        settings_manager._load = MagicMock()
        settings_manager.get_pinned_model_ids = MagicMock(return_value=[])

        global_settings = MagicMock()
        global_settings.model.model_dirs = ["/path/to/models"]
        global_settings.model.model_dir = "/path/to/models"
        global_settings.get_effective_model_dirs = MagicMock(
            return_value=["/path/to/models"]
        )

        originals = _setup_mocks(pool, settings_manager, global_settings)

        mock_server_state = MagicMock()
        mock_server_state.engine_pool = pool
        mock_server_state.settings_manager = settings_manager

        try:
            with patch.object(omlx.server, "_server_state", mock_server_state):
                with patch(
                    "omlx.admin.routes._apply_model_dirs_runtime",
                    new_callable=AsyncMock,
                    return_value=(
                        True,
                        "Re-discovered 5 models from 1 directory",
                        InitialSettingsResult([], []),
                    ),
                ) as mock_apply:
                    success, msg, _ = asyncio.run(admin_routes._reload_models())

                    assert success is True
                    assert "5 models" in msg
                    settings_manager._load.assert_called_once()
                    mock_apply.assert_called_once_with(
                        ["/path/to/models"], writable=False
                    )
                    pool.preload_pinned_models.assert_called_once()
        finally:
            _restore_mocks(originals)

    def test_reload_engine_pool_none(self):
        """Reload fails when engine pool is not initialized."""
        mock_server_state = MagicMock()
        mock_server_state.engine_pool = None

        originals = _setup_mocks(
            engine_pool=None,
            settings_manager=None,
            global_settings=MagicMock(),
        )

        try:
            with patch.object(omlx.server, "_server_state", mock_server_state):
                success, msg, _ = asyncio.run(admin_routes._reload_models())
                assert success is False
                assert "not initialized" in msg
        finally:
            _restore_mocks(originals)

    def test_reload_global_settings_none(self):
        """Reload fails when global settings is not available."""
        pool = MagicMock()

        mock_server_state = MagicMock()
        mock_server_state.engine_pool = pool

        originals = _setup_mocks(
            engine_pool=pool,
            settings_manager=None,
            global_settings=None,
        )

        try:
            with patch.object(omlx.server, "_server_state", mock_server_state):
                success, msg, _ = asyncio.run(admin_routes._reload_models())
                assert success is False
                assert "not initialized" in msg
        finally:
            _restore_mocks(originals)

    def test_reload_apply_dirs_fails(self):
        """Reload propagates error from _apply_model_dirs_runtime."""
        pool = MagicMock()
        pool.preload_pinned_models = AsyncMock()

        settings_manager = MagicMock()
        settings_manager._load = MagicMock()

        global_settings = MagicMock()
        global_settings.model.model_dirs = ["/bad/path"]
        global_settings.model.model_dir = "/bad/path"
        global_settings.get_effective_model_dirs = MagicMock(return_value=["/bad/path"])

        originals = _setup_mocks(pool, settings_manager, global_settings)

        mock_server_state = MagicMock()
        mock_server_state.engine_pool = pool

        try:
            with patch.object(omlx.server, "_server_state", mock_server_state):
                with patch(
                    "omlx.admin.routes._apply_model_dirs_runtime",
                    new_callable=AsyncMock,
                    return_value=(
                        False,
                        "Model directory does not exist: /bad/path",
                        InitialSettingsResult([], []),
                    ),
                ):
                    success, msg, _ = asyncio.run(admin_routes._reload_models())
                    assert success is False
                    assert "does not exist" in msg
                    pool.preload_pinned_models.assert_not_called()
        finally:
            _restore_mocks(originals)

    def test_reload_fallback_to_model_dir(self):
        """When model_dirs is empty, falls back to model_dir."""
        pool = MagicMock()
        pool.preload_pinned_models = AsyncMock()

        settings_manager = MagicMock()
        settings_manager._load = MagicMock()

        global_settings = MagicMock()
        global_settings.model.model_dirs = []
        global_settings.model.model_dir = "/fallback/path"
        global_settings.get_effective_model_dirs = MagicMock(
            return_value=["/fallback/path"]
        )

        originals = _setup_mocks(pool, settings_manager, global_settings)

        mock_server_state = MagicMock()
        mock_server_state.engine_pool = pool

        try:
            with patch.object(omlx.server, "_server_state", mock_server_state):
                with patch(
                    "omlx.admin.routes._apply_model_dirs_runtime",
                    new_callable=AsyncMock,
                    return_value=(
                        True,
                        "Re-discovered 3 models from 1 directory",
                        InitialSettingsResult([], []),
                    ),
                ) as mock_apply:
                    success, msg, _ = asyncio.run(admin_routes._reload_models())
                    assert success is True
                    mock_apply.assert_called_once_with(
                        ["/fallback/path"], writable=False
                    )
        finally:
            _restore_mocks(originals)


class TestApplyModelDirsRuntime:
    """Tests for runtime model directory application."""

    def test_rejects_unreadable_model_dir(self, tmp_path, monkeypatch):
        """Unreadable model dirs should return a user-facing error."""
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        original_iterdir = Path.iterdir

        def fake_iterdir(path):
            if path == model_dir.resolve():
                raise PermissionError("Operation not permitted")
            return original_iterdir(path)

        monkeypatch.setattr(Path, "iterdir", fake_iterdir)

        mock_server_state = MagicMock()
        mock_server_state.engine_pool = MagicMock()
        mock_server_state.settings_manager = None

        with patch.object(omlx.server, "_server_state", mock_server_state):
            success, msg, _ = asyncio.run(
                admin_routes._apply_model_dirs_runtime([str(model_dir)])
            )

        assert success is False
        assert "not readable" in msg
        mock_server_state.engine_pool.discover_models.assert_not_called()

    def test_skips_unreadable_secondary_model_dir(self, tmp_path, monkeypatch):
        """Unreadable secondary dirs should not block applying the primary dir."""
        primary = tmp_path / "primary"
        secondary = tmp_path / "secondary"
        primary.mkdir()
        secondary.mkdir()

        original_iterdir = Path.iterdir

        def fake_iterdir(path):
            if path == secondary.resolve():
                raise PermissionError("Operation not permitted")
            return original_iterdir(path)

        monkeypatch.setattr(Path, "iterdir", fake_iterdir)
        monkeypatch.setattr(admin_routes, "_hf_downloader", None)
        monkeypatch.setattr(admin_routes, "_ms_downloader", None)
        monkeypatch.setattr(admin_routes, "_oq_manager", None)
        monkeypatch.setattr(admin_routes, "_hf_uploader", None)

        pool = MagicMock()
        pool.get_loaded_model_ids.return_value = []
        pool.model_count = 0
        mock_server_state = MagicMock()
        mock_server_state.engine_pool = pool
        mock_server_state.settings_manager = None

        with patch.object(omlx.server, "_server_state", mock_server_state):
            success, msg, _ = asyncio.run(
                admin_routes._apply_model_dirs_runtime(
                    [str(primary), str(secondary)]
                )
            )

        assert success is True
        assert "from 1 directory" in msg
        pool.discover_models.assert_called_once_with([str(primary.resolve())], [])

    @pytest.mark.parametrize("writable", [True, False])
    def test_creates_missing_primary_model_dir(self, tmp_path, monkeypatch, writable):
        """The primary download target should be created if it is missing."""
        primary = tmp_path / "new-primary"

        monkeypatch.setattr(admin_routes, "_hf_downloader", None)
        monkeypatch.setattr(admin_routes, "_ms_downloader", None)
        monkeypatch.setattr(admin_routes, "_oq_manager", None)
        monkeypatch.setattr(admin_routes, "_hf_uploader", None)

        pool = MagicMock()
        pool.get_loaded_model_ids.return_value = []
        pool.model_count = 0
        mock_server_state = MagicMock()
        mock_server_state.engine_pool = pool
        mock_server_state.settings_manager = None

        with patch.object(omlx.server, "_server_state", mock_server_state):
            success, msg, _ = asyncio.run(
                admin_routes._apply_model_dirs_runtime(
                    [str(primary)], writable=writable
                )
            )

        assert success is True
        assert "from 1 directory" in msg
        assert primary.is_dir()
        pool.discover_models.assert_called_once_with([str(primary.resolve())], [])

    def test_rescan_allows_read_only_primary(self, tmp_path, monkeypatch):
        primary = tmp_path / "primary"
        primary.mkdir()

        monkeypatch.setattr(admin_routes, "_hf_downloader", None)
        monkeypatch.setattr(admin_routes, "_ms_downloader", None)
        monkeypatch.setattr(admin_routes, "_oq_manager", None)
        monkeypatch.setattr(admin_routes, "_hf_uploader", None)

        def fail_write_check(*args, **kwargs):
            return f"Model directory is not writable: {args[0]}"

        monkeypatch.setattr(
            "omlx.admin.routes.model_directory_write_error",
            fail_write_check,
        )

        pool = MagicMock()
        pool.get_loaded_model_ids.return_value = []
        pool.model_count = 0
        mock_server_state = MagicMock()
        mock_server_state.engine_pool = pool
        mock_server_state.settings_manager = None

        with patch.object(omlx.server, "_server_state", mock_server_state):
            success, msg, _ = asyncio.run(
                admin_routes._apply_model_dirs_runtime(
                    [str(primary)], writable=False
                )
            )
        assert success is True
        pool.discover_models.assert_called_once_with([str(primary.resolve())], [])

    @pytest.mark.parametrize(
        ("primary", "error"),
        [("locked/models", "Permission denied"), ("link", "Broken symlink")],
    )
    def test_rescan_reports_unavailable_primary(self, tmp_path, primary, error):
        locked = tmp_path / "locked"
        locked.mkdir()
        target = tmp_path / "unmounted"
        (tmp_path / "link").symlink_to(target)
        mock_server_state = MagicMock()

        locked.chmod(0o000)
        try:
            with patch.object(omlx.server, "_server_state", mock_server_state):
                success, msg, _ = asyncio.run(
                    admin_routes._apply_model_dirs_runtime(
                        [str(tmp_path / primary)], writable=False
                    )
                )
        finally:
            locked.chmod(0o700)

        assert success is False
        assert error in msg
        assert not target.exists()
        mock_server_state.engine_pool.discover_models.assert_not_called()


def _reload_client(tmp_path, monkeypatch):
    models = tmp_path / "models"
    model = models / "model-a"
    model.mkdir(parents=True)
    (model / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (model / "generation_config.json").write_text(
        json.dumps({"temperature": 0.6, "top_p": 0.9, "top_k": -1})
    )
    (model / "model.safetensors").write_bytes(b"0" * 1024)

    settings_dir = tmp_path / "settings"
    settings_dir.mkdir()
    manager = ModelSettingsManager(settings_dir)
    pool = EnginePool()

    global_settings = MagicMock()
    global_settings.get_effective_model_dirs.return_value = [str(models)]
    state = MagicMock()
    state.engine_pool = pool
    state.settings_manager = manager
    monkeypatch.setattr(omlx.server, "_server_state", state)
    monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: global_settings)
    monkeypatch.setattr(admin_routes, "_get_engine_pool", lambda: pool)
    monkeypatch.setattr(admin_routes, "_get_settings_manager", lambda: manager)
    for name in ("_hf_downloader", "_ms_downloader", "_oq_manager", "_hf_uploader"):
        monkeypatch.setattr(admin_routes, name, None)

    async def _fake_require_admin():
        return True

    app = FastAPI()
    app.include_router(admin_routes.router)
    app.dependency_overrides[admin_routes.require_admin] = _fake_require_admin
    return TestClient(app), pool, manager


class TestReloadSettingsPersistence:
    def test_reload_reports_initial_settings_that_were_not_saved(
        self, tmp_path, monkeypatch
    ):
        client, pool, manager = _reload_client(tmp_path, monkeypatch)
        manager.settings_file.write_text("{not json")

        response = client.post("/admin/api/reload")

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["settings_pending"] == ["model-a"]
        assert body["settings_error"]
        assert pool.get_model_ids() == ["model-a"]
        assert not manager.has_settings("model-a")


def _default_model_client(tmp_path, monkeypatch, default, saved=False):
    """Two models, model-a and model-b, behind a real ServerState."""
    client, pool, manager = _reload_client(tmp_path, monkeypatch)
    models = tmp_path / "models"
    shutil.copytree(models / "model-a", models / "model-b")
    global_settings = admin_routes._get_global_settings()
    global_settings.get_effective_model_dirs.return_value = [models]
    pool.discover_models(str(models))
    if saved:
        manager.set_settings(default, ModelSettings(is_default=True))
    state = omlx.server.ServerState(
        engine_pool=pool, settings_manager=manager, default_model=default
    )
    monkeypatch.setattr(omlx.server, "_server_state", state)
    monkeypatch.setattr(admin_routes, "_get_server_state", lambda: state)
    return client, state, global_settings


class TestDefaultModelFollowsThePool:
    @pytest.mark.parametrize("saved", [False, True])
    def test_deleting_the_default_selects_another(self, tmp_path, monkeypatch, saved):
        client, state, _ = _default_model_client(
            tmp_path, monkeypatch, "model-a", saved
        )

        assert client.delete("/admin/api/hf/models/model-a").status_code == 200
        assert state.default_model == "model-b"

        assert client.delete("/admin/api/hf/models/model-b").status_code == 200
        assert state.default_model is None

    def test_deleting_another_model_keeps_the_default(self, tmp_path, monkeypatch):
        client, state, _ = _default_model_client(tmp_path, monkeypatch, "model-b")
        models = tmp_path / "models"
        shutil.copytree(models / "model-a", models / "model-c")

        assert client.delete("/admin/api/hf/models/model-c").status_code == 200

        assert state.default_model == "model-b"

    def test_a_default_the_user_turned_off_stays_off(self, tmp_path, monkeypatch):
        client, state, _ = _default_model_client(
            tmp_path, monkeypatch, "model-a", saved=True
        )
        settings_url = "/admin/api/models/model-a/settings"

        assert client.put(settings_url, json={"is_default": False}).status_code == 200
        assert client.delete("/admin/api/hf/models/model-b").status_code == 200
        assert state.default_model is None
        assert client.post("/admin/api/reload").status_code == 200
        assert state.default_model is None

        assert client.put(settings_url, json={"is_default": True}).status_code == 200
        assert client.post("/admin/api/reload").status_code == 200
        assert state.default_model == "model-a"

    @pytest.mark.parametrize("saved", [False, True])
    def test_a_default_turned_off_stays_off_after_a_restart(
        self, tmp_path, monkeypatch, saved
    ):
        client, state, _ = _default_model_client(
            tmp_path, monkeypatch, "model-a", saved
        )
        url = "/admin/api/models/model-{}/settings"

        def restart():
            restarted = omlx.server.ServerState(
                engine_pool=state.engine_pool,
                settings_manager=ModelSettingsManager(state.settings_manager.base_path),
            )
            restarted.select_default_model()
            return restarted.default_model

        assert restart() == "model-a"
        off = client.put(url.format("a"), json={"is_default": False})
        assert off.status_code == 200
        assert restart() is None
        assert client.put(url.format("b"), json={"top_k": 5}).status_code == 200
        assert restart() is None

        assert client.put(url.format("b"), json={"is_default": True}).status_code == 200
        assert restart() == "model-b"
        assert client.delete("/admin/api/hf/models/model-b").status_code == 200
        assert restart() == "model-a"

    def test_changed_model_dirs_select_another_until_the_saved_one_is_back(
        self, tmp_path, monkeypatch
    ):
        client, state, global_settings = _default_model_client(
            tmp_path, monkeypatch, "model-b", saved=True
        )
        other = tmp_path / "other"
        shutil.copytree(tmp_path / "models" / "model-a", other / "model-x")

        global_settings.get_effective_model_dirs.return_value = [other]
        assert client.post("/admin/api/reload").status_code == 200
        assert state.default_model == "model-x"

        global_settings.get_effective_model_dirs.return_value = [tmp_path / "models"]
        assert client.post("/admin/api/reload").status_code == 200
        assert state.default_model == "model-b"

    def test_a_failed_rescan_leaves_no_stale_default(self, tmp_path, monkeypatch):
        _, state, _ = _default_model_client(tmp_path, monkeypatch, "model-a")

        def fail(*args, **kwargs):
            raise OSError("disk gone")

        monkeypatch.setattr(state.engine_pool, "discover_models", fail)
        success, _, _ = asyncio.run(
            admin_routes._apply_model_dirs_runtime([str(tmp_path / "models")])
        )

        assert success is False
        assert state.engine_pool.get_model_ids() == []
        assert state.default_model is None


def test_global_settings_reports_initial_settings_pending(monkeypatch, tmp_path):
    gs = GlobalSettings(base_path=tmp_path)
    monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: gs)
    monkeypatch.setattr(omlx.server._server_state, "engine_pool", MagicMock())

    async def fake_apply_model_dirs_runtime(effective_dirs, **kwargs):
        return (
            True,
            "Re-discovered 1 models from 1 directory",
            InitialSettingsResult([], ["model-a"], "Permission denied"),
        )

    monkeypatch.setattr(
        admin_routes, "_apply_model_dirs_runtime", fake_apply_model_dirs_runtime
    )
    result = asyncio.run(
        admin_routes.update_global_settings(
            admin_routes.GlobalSettingsRequest(model_dirs=[str(tmp_path / "models")]),
            is_admin=True,
        )
    )

    assert result["settings_pending"] == ["model-a"]
    assert result["settings_error"] == "Permission denied"


def test_model_dirs_change_after_empty_start_selects_default(tmp_path, monkeypatch):
    _, state, _ = _default_model_client(tmp_path, monkeypatch, None)
    state.engine_pool._entries.clear()

    asyncio.run(admin_routes._apply_model_dirs_runtime([str(tmp_path / "models")]))

    assert state.default_model == "model-a"


def test_cleared_default_stays_cleared_after_a_download(tmp_path, monkeypatch):
    client, state, _ = _default_model_client(tmp_path, monkeypatch, "model-a", True)
    off = client.put("/admin/api/models/model-a/settings", json={"is_default": False})
    assert off.status_code == 200

    asyncio.run(omlx.server._refresh_models_after_download())

    assert state.default_model is None
