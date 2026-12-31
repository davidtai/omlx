# SPDX-License-Identifier: Apache-2.0
"""Tests for failed saves and unreadable content in the model settings files."""

import errno
import json
import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from omlx import server
from omlx.admin import routes as admin_routes
from omlx.model_settings import ModelSettings, ModelSettingsManager
from omlx.utils import json_store
from tests.test_admin_profiles_api import client  # noqa: F401


@pytest.fixture
def lock(tmp_path):
    """Make the folder read-only, as on a locked disk."""

    def set_lock(on=True):
        tmp_path.chmod(0o500 if on else 0o700)

    yield set_lock
    set_lock(False)


def _write(path, key, records, version):
    path.write_text(json.dumps({"version": version, key: records}))


def _read(path, key):
    return json.loads(path.read_text())[key]


def _add_profile(manager, name="fast", **kwargs):
    return manager.save_profile("a", name, name, None, {"temperature": 0.1}, **kwargs)


def test_saves_keep_what_this_version_cannot_read(tmp_path):
    file = tmp_path / "model_settings.json"
    unreadable = {"temperature": 0.3, "max_concurrent_requests": 0}
    newer = {"temperature": 0.4, "field_of_a_newer_version": 1}
    _write(file, "models", {"a": unreadable, "b": newer, "c": 5}, 4)
    manager = ModelSettingsManager(tmp_path)

    manager.set_settings("d", ModelSettings(temperature=0.5))
    manager.set_settings("b", ModelSettings(top_k=3))
    manager.delete_settings("d")

    models = _read(file, "models")
    assert sorted(models) == ["a", "b", "c"]
    assert (models["a"], models["c"]) == (unreadable, 5)
    assert models["b"]["field_of_a_newer_version"] == 1
    assert models["b"]["top_k"] == 3
    assert "temperature" not in models["b"]


def test_an_unreadable_profile_does_not_hide_the_others(tmp_path):
    file = tmp_path / "model_profiles.json"
    _add_profile(ModelSettingsManager(tmp_path))
    profiles = _read(file, "profiles")
    profiles["a"]["broken"] = profiles["b"] = 5
    _write(file, "profiles", profiles, 3)

    manager = ModelSettingsManager(tmp_path)
    _add_profile(manager, "slow")

    assert [p["name"] for p in manager.list_profiles("a")] == ["fast", "slow"]
    saved = _read(file, "profiles")
    assert (saved["a"]["broken"], saved["b"]) == (5, 5)


@pytest.mark.parametrize("display_name", [5, ["x"], {"x": 1}])
def test_a_display_name_that_is_not_text_is_kept(tmp_path, display_name):
    file = tmp_path / "model_profiles.json"
    profile = {"name": "fast", "display_name": display_name, "settings": {}}
    _write(file, "profiles", {"b": {"fast": profile}}, 3)
    manager = ModelSettingsManager(tmp_path)
    assert manager.get_profile("b", "fast")["api_name"] == "fast"

    _write(file, "profiles", {"b": {"fast": profile}}, 3)
    _add_profile(manager)

    saved = _read(file, "profiles")
    assert sorted(saved) == ["a", "b"]
    assert saved["b"]["fast"]["display_name"] == display_name


def test_a_save_migrates_the_records_it_does_not_change(tmp_path):
    file = tmp_path / "model_settings.json"
    old = {"mtp_enabled": True, "mtp_adaptive_max_depth": 3}
    _write(file, "models", {"a": old, "b": {**old, "max_concurrent_requests": 0}}, 2)

    ModelSettingsManager(tmp_path).set_settings("c", ModelSettings())

    assert json.loads(file.read_text())["version"] == 4
    models = _read(file, "models")
    assert models["a"] == {"mtp_enabled": True}
    assert "mtp_adaptive_max_depth" not in models["b"]


def test_a_save_keeps_the_version_of_a_newer_file(tmp_path):
    file = tmp_path / "model_settings.json"
    _write(file, "models", {"a": {"temperature": 0.3}}, 99)
    ModelSettingsManager(tmp_path).set_settings("b", ModelSettings())
    assert json.loads(file.read_text())["version"] == 99


@pytest.mark.parametrize(
    "change",
    [
        lambda m: m.set_settings("a", ModelSettings(top_k=1)),
        lambda m: m.delete_settings("a"),
        lambda m: _add_profile(m, "new"),
        lambda m: m.update_profile("a", "fast", new_name="new"),
        lambda m: m.delete_profile("a", "fast"),
        lambda m: m.save_template("new", "New", None, {}),
        lambda m: m.update_template("coding", new_name="new"),
        lambda m: m.delete_template("coding"),
        lambda m: m.apply_template("a", "coding"),
    ],
)
def test_a_failed_save_changes_nothing(tmp_path, lock, change):
    manager = ModelSettingsManager(tmp_path)
    manager.save_template("coding", "Coding", None, {"temperature": 0.2})
    _add_profile(manager, source_template="coding")
    manager.apply_profile("a", "fast")

    def state(m):
        return m.get_all_settings(), m.list_profiles("a"), m.list_templates()

    before = state(manager)
    lock()
    with pytest.raises(OSError):
        change(manager)
    lock(False)

    assert state(manager) == before
    assert state(ModelSettingsManager(tmp_path)) == before


def test_a_full_disk_changes_no_file(tmp_path, monkeypatch):
    manager = ModelSettingsManager(tmp_path)
    _add_profile(manager)
    manager.apply_profile("a", "fast")
    files = (manager.profiles_file, manager.settings_file)
    before = [file.read_bytes() for file in files]
    write = json_store._write_temporary
    space = 3

    def fill_disk(path, content, temporaries):
        nonlocal space
        if not space:
            raise OSError(errno.ENOSPC, "No space left on device")
        space -= 1
        return write(path, content, temporaries)

    monkeypatch.setattr(json_store, "_write_temporary", fill_disk)
    with pytest.raises(OSError, match="No space left"):
        manager.update_profile("a", "fast", new_name="new")

    assert [file.read_bytes() for file in files] == before
    assert manager.get_profile("a", "fast")
    assert not list(tmp_path.glob("*.tmp"))


def test_the_log_names_a_file_that_cannot_be_restored(tmp_path, monkeypatch, caplog):
    manager = ModelSettingsManager(tmp_path)
    _add_profile(manager)
    manager.apply_profile("a", "fast")
    replace = os.replace
    written = []

    def fail(source, target):
        if target == manager.settings_file:
            raise OSError("first error")
        if target in written:
            raise OSError("restore error")
        written.append(target)
        replace(source, target)

    monkeypatch.setattr("omlx.utils.json_store.os.replace", fail)
    with pytest.raises(OSError, match="first error"):
        manager.update_profile("a", "fast", new_name="new")
    assert f"Could not restore {manager.profiles_file}" in caplog.text


def test_two_managers_keep_the_changes_of_each_other(tmp_path):
    first, second = ModelSettingsManager(tmp_path), ModelSettingsManager(tmp_path)
    first.set_settings("a", ModelSettings(top_k=1))
    second.set_settings("b", ModelSettings(top_k=2))
    first.save_template("t", "T", None, {})
    second.save_template("u", "U", None, {})

    restarted = ModelSettingsManager(tmp_path)
    assert set(restarted.get_all_settings()) == {"a", "b"}
    assert {t["name"] for t in restarted.list_templates()} == {"t", "u"}


def test_a_returned_record_is_a_copy(tmp_path):
    manager = ModelSettingsManager(tmp_path)
    manager.set_settings("a", ModelSettings(chat_template_kwargs={"x": 1}))
    _add_profile(manager)
    manager.save_template("t", "T", None, {"temperature": 0.1})

    manager.get_settings("a").chat_template_kwargs["x"] = 2
    manager.get_profile("a", "fast")["settings"]["temperature"] = 2
    manager.list_profiles("a")[0]["settings"]["temperature"] = 2
    manager.get_template("t")["settings"]["temperature"] = 2
    manager.list_templates()[0]["settings"]["temperature"] = 2

    assert manager.get_settings("a").chat_template_kwargs == {"x": 1}
    assert manager.get_profile("a", "fast")["settings"] == {"temperature": 0.1}
    assert manager.get_template("t")["settings"] == {"temperature": 0.1}


def test_two_damaged_files_in_one_second_keep_two_copies(tmp_path):
    manager = ModelSettingsManager(tmp_path)
    for content in ("{one", "{two"):
        manager.settings_file.write_text(content)
        manager.set_settings("a", ModelSettings())
    backups = tmp_path.glob("model_settings.json.corrupt-*")
    assert sorted(backup.read_text() for backup in backups) == ["{one", "{two"]


def test_a_failed_migration_keeps_the_profiles(tmp_path, lock):
    file = tmp_path / "model_profiles.json"
    _add_profile(ModelSettingsManager(tmp_path))
    profiles = _read(file, "profiles")
    profiles["a"]["fast"]["settings"]["ttl_seconds"] = 60
    _write(file, "profiles", profiles, 3)
    lock()
    manager = ModelSettingsManager(tmp_path)
    lock(False)

    assert manager.get_profile("a", "fast")["settings"] == {"temperature": 0.1}
    _add_profile(manager, "slow")
    saved = _read(file, "profiles")["a"]
    assert sorted(saved) == ["fast", "slow"]
    assert saved["fast"]["settings"] == {"temperature": 0.1}


def test_a_save_keeps_a_copy_of_a_damaged_file(tmp_path):
    file = tmp_path / "model_settings.json"
    file.write_text("{not json")
    manager = ModelSettingsManager(tmp_path)
    assert file.read_text() == "{not json"

    manager.set_settings("a", ModelSettings(temperature=0.5))

    assert _read(file, "models")["a"]["temperature"] == 0.5
    (backup,) = tmp_path.glob("model_settings.json.corrupt-*")
    assert backup.read_text() == "{not json"


def test_a_file_that_was_damaged_later_gets_all_settings_back(tmp_path):
    manager = ModelSettingsManager(tmp_path)
    manager.set_settings("a", ModelSettings(temperature=0.5))
    manager.settings_file.write_text("{not json")

    manager.set_settings("b", ModelSettings())

    assert ModelSettingsManager(tmp_path).get_settings("a").temperature == 0.5


@pytest.mark.parametrize("method", ["post", "put"])
def test_a_profile_is_saved_together_with_its_template(client, method):  # noqa: F811
    c, manager = client
    manager.save_profile("model-a", "old", "Old", None, {"temperature": 0.1})
    before = manager.list_profiles("model-a")
    manager.templates_file.mkdir()
    url = "/admin/api/models/model-a/profiles"
    body = {"settings": {"temperature": 0.9}, "also_save_as_template": True}
    with pytest.raises(OSError):
        if method == "post":
            c.post(url, json={"name": "new", "display_name": "New", **body})
        else:
            c.put(f"{url}/old", json=body)
    assert manager.list_profiles("model-a") == before


def test_the_settings_page_saves_the_active_profile_with_the_model(
    client,  # noqa: F811
):
    c, manager = client
    manager.save_profile("model-a", "p", "P", None, {"temperature": 0.1})
    manager.apply_profile("model-a", "p")
    url = "/admin/api/models/model-a/settings"
    assert c.put(url, json={"top_k": 5}).status_code == 200
    assert manager.get_profile("model-a", "p")["settings"]["top_k"] == 5

    manager.settings_file.unlink()
    manager.settings_file.mkdir()
    with pytest.raises(OSError):
        c.put(url, json={"top_p": 0.5})
    for instance in (manager, ModelSettingsManager(manager.base_path)):
        assert "top_p" not in instance.get_profile("model-a", "p")["settings"]


def test_a_failed_save_names_the_file(client):  # noqa: F811
    _, manager = client
    app = FastAPI(exception_handlers=server.app.exception_handlers)
    app.include_router(admin_routes.router)
    app.dependency_overrides[admin_routes.require_admin] = lambda: True
    manager.templates_file.mkdir()

    response = TestClient(app, raise_server_exceptions=False).post(
        "/admin/api/profile-templates",
        json={"name": "new", "display_name": "New", "settings": {}},
    )

    assert response.status_code == 500
    assert "global_templates.json" in response.json()["detail"]
