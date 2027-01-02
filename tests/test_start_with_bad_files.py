# SPDX-License-Identifier: Apache-2.0
"""A damaged file or a locked folder must not stop the start."""

import argparse
import asyncio
import json
import os
import stat
import sys
from contextlib import contextmanager

import pytest
from fastapi import HTTPException

from omlx import server, server_metrics
from omlx.admin import routes as admin_routes
from omlx.api.responses_utils import ResponseStore
from omlx.cli import _activate_runtimes, _limit_unprotected_network_address
from omlx.cluster.pairing import DEVICE_SCHEMA_VERSION, KEY_SCHEMA_VERSION
from omlx.cluster.registry import REGISTRY_SCHEMA_VERSION
from omlx.server_metrics import ServerMetrics
from omlx.settings import GlobalSettings
from omlx.torch_runtime import latest_transformers

needs_permissions = pytest.mark.skipif(
    os.geteuid() == 0, reason="root can write to a locked folder"
)


@contextmanager
def _locked(path, mode=0o500):
    before = stat.S_IMODE(path.stat().st_mode)
    path.chmod(mode)
    try:
        yield
    finally:
        path.chmod(before)


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(server_metrics, "_server_metrics", None)
    server.app.middleware_stack = None
    folder = tmp_path / "base"
    folder.mkdir()
    return folder


def _start(base, tmp_path):
    settings = GlobalSettings.load(base_path=str(base), move_corrupt=True)
    settings.model.model_dirs = [str(tmp_path / "models")]
    settings.ensure_directories()
    server.init_server(settings.model.model_dirs, global_settings=settings)
    return settings


@needs_permissions
@pytest.mark.parametrize("missing", [False, True])
def test_the_server_starts_when_nothing_can_be_written(base, tmp_path, missing):
    with _locked(base):
        settings = _start(base / "omlx" if missing else base, tmp_path)

        assert settings.auth.secret_key
        assert settings.cache.is_ssd_cache_dir_unavailable(settings.base_path)
        assert settings.to_scheduler_config().paged_ssd_cache_dir is None
        store = server.get_server_state().responses_store
        store.put("resp_1", {"id": "resp_1", "output": []})
        assert store.get("resp_1")["id"] == "resp_1"


@pytest.mark.parametrize("content", [b"{not json", b"[]", b'"text"', b"null", b"\xff"])
def test_the_server_starts_with_damaged_files(base, tmp_path, content):
    names = [
        "settings.json",
        "model_settings.json",
        "model_profiles.json",
        "global_templates.json",
        "stats.json",
        "usage.sqlite3",
        "hf_download_tasks.json",
        "ms_download_tasks.json",
        "cache/response-state/resp_1.json",
        "cluster/deployments.json",
        "cluster/devices.json",
        "cluster/identity.json",
        "cluster/pairing-keys.json",
        "cluster/strategy-benchmarks.json",
    ]
    for name in names:
        (base / name).parent.mkdir(parents=True, exist_ok=True)
        (base / name).write_bytes(content)

    _start(base, tmp_path)

    assert server.get_server_state().settings_manager.get_all_settings() == {}


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    "content", [b"{not json", b"[]", b'"text"', b"null", b"\xff", b"{}"]
)
def test_damaged_runtime_files_do_not_stop_the_start(base, content, enabled):
    runtimes = base / "runtimes"
    (runtimes / "transformers-9.0").mkdir(parents=True)
    (runtimes / "transformers-boot.json").write_bytes(content)
    (runtimes / "transformers-9.0" / "installed.json").write_bytes(content)
    settings = GlobalSettings.load(base_path=str(base))
    settings.integrations.latest_transformers_enabled = enabled
    path = list(sys.path)

    assert _activate_runtimes(settings) == ""

    assert sys.path == path
    status = latest_transformers(settings.base_path).status()
    assert (status["state"], status["failure"]) == ("not_installed", "")


def test_the_server_starts_with_damaged_cluster_records(base, tmp_path, caplog):
    cluster = base / "cluster"
    cluster.mkdir()
    files = {
        "deployments.json": (REGISTRY_SCHEMA_VERSION, "deployments", [5]),
        "devices.json": (DEVICE_SCHEMA_VERSION, "devices", [5]),
        "pairing-keys.json": (KEY_SCHEMA_VERSION, "keys", {"node": 5}),
        "strategy-benchmarks.json": (1, "benchmarks", [5]),
    }
    for name, (version, key, records) in files.items():
        content = {"schema_version": version, key: records}
        (cluster / name).write_text(json.dumps(content))

    _start(base, tmp_path)

    for name in files:
        assert caplog.text.count(f"{name} is not used: ") == 1


@needs_permissions
def test_a_folder_that_works_again_stores_responses(tmp_path):
    folder = tmp_path / "cache"
    folder.mkdir()
    with _locked(folder):
        store = ResponseStore(state_dir=folder / "response-state")
    (folder / "response-state").mkdir()

    store.put("resp_1", {"id": "resp_1", "output": []})

    assert len(ResponseStore(state_dir=folder / "response-state")) == 1


@pytest.mark.parametrize(
    "bad",
    [
        [],
        {"response_id": 5},
        {"response_id": "bad", "public_response": []},
        {"response_id": "bad", "public_response": {}, "created_at": "today"},
    ],
)
def test_a_damaged_response_does_not_hide_the_others(tmp_path, bad):
    ResponseStore(state_dir=tmp_path).put(
        "resp_1", {"id": "resp_1", "output": [], "created_at": 1}
    )
    (tmp_path / "bad.json").write_text(json.dumps(bad))

    store = ResponseStore(state_dir=tmp_path)

    assert len(store) == 1
    assert store.get("resp_1")["id"] == "resp_1"


def test_damaged_statistics_are_kept_aside(tmp_path):
    path = tmp_path / "stats.json"
    content = json.dumps({"total_requests": 7, "per_model": {"a": 5}})
    path.write_text(content)

    metrics = ServerMetrics(stats_path=path)
    metrics.record_request_complete(prompt_tokens=1, completion_tokens=1)
    metrics.save_alltime()

    assert metrics.get_snapshot(scope="alltime")["total_requests"] == 1
    assert json.loads(path.read_text())["total_requests"] == 1
    (backup,) = tmp_path.glob("stats.json.corrupt-*")
    assert backup.read_text() == content


@needs_permissions
def test_statistics_that_cannot_be_read_are_not_replaced(tmp_path):
    path = tmp_path / "stats.json"
    path.write_text(json.dumps({"total_requests": 7}))
    with _locked(path, 0o000):
        metrics = ServerMetrics(stats_path=path)
        metrics.record_request_complete(prompt_tokens=1, completion_tokens=1)
        metrics.save_alltime()
    assert json.loads(path.read_text()) == {"total_requests": 7}


@needs_permissions
def test_statistics_stay_when_their_file_cannot_be_deleted(tmp_path, monkeypatch):
    metrics = ServerMetrics(stats_path=tmp_path / "stats.json")
    metrics.record_request_complete(prompt_tokens=1, completion_tokens=1)
    metrics.save_alltime()
    monkeypatch.setattr(server_metrics, "_server_metrics", metrics)
    with _locked(tmp_path), pytest.raises(HTTPException) as error:
        asyncio.run(admin_routes.clear_alltime_stats(is_admin=True))

    assert error.value.status_code == 503
    assert "stats.json" in error.value.detail
    assert metrics.get_snapshot(scope="alltime")["total_requests"] == 1


@needs_permissions
@pytest.mark.parametrize("notice_name", ["notice.txt", "base/notice.txt"])
def test_an_unprotected_address_is_limited_when_it_cannot_be_saved(
    base, tmp_path, monkeypatch, capsys, notice_name
):
    for name in ("OMLX_HOST", "OMLX_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    notice = tmp_path / notice_name
    monkeypatch.setenv("OMLX_STARTUP_NOTICE_PATH", str(notice))
    (base / "settings.json").write_text('{"server": {"host": "0.0.0.0"}}')
    settings = GlobalSettings.load(base_path=str(base))
    with _locked(base):
        _limit_unprotected_network_address(settings, argparse.Namespace(host=None))

    assert settings.server.host == "127.0.0.1"
    assert "could not be saved" in capsys.readouterr().out
    if notice.parent == base:
        assert not notice.exists()
    else:
        assert "could not be saved" in notice.read_text()
