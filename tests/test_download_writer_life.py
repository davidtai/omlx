# SPDX-License-Identifier: Apache-2.0
"""A cancelled download stops writing, whatever happens to its row or folder."""

import asyncio
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import omlx.admin.hf_downloader as hf
import omlx.admin.ms_downloader as ms
import omlx.admin.routes as admin_routes
from omlx.admin.hf_downloader import DownloadStatus

REPO = "owner/model"


async def _wait_for(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "Timed out waiting for download state"
        await asyncio.sleep(0.01)


class _Writer:
    """The first transfer writes until its progress callback stops it.

    It waits for ``resume`` before its first chunk, so a test can finish its
    clicks between two chunks. Later transfers complete at once.
    """

    def __init__(self):
        self.started = threading.Event()
        self.resume = threading.Event()
        self.stopped = threading.Event()
        self.release = threading.Event()
        self.aborted = False
        self.folders = []

    def run(self, local_dir: str, on_chunk) -> None:
        self.folders.append(Path(local_dir))
        if self.started.is_set():
            return
        staging = Path(local_dir) / ".cache" / "huggingface" / "download"
        try:
            staging.mkdir(parents=True)
            (staging / "model.incomplete").write_bytes(b"0")
            (Path(local_dir) / "config.json").write_text('{"model_type": "llama"}')
            self.started.set()
            self.resume.wait(3)
            # An end of its own: a failing test must not hang in the teardown.
            deadline = time.monotonic() + 3
            while not self.release.is_set() and time.monotonic() < deadline:
                Path(local_dir).mkdir(parents=True, exist_ok=True)
                (Path(local_dir) / "model.part").write_bytes(b"0")
                time.sleep(0.2)  # A caller that does not wait returns first.
                on_chunk()
        except BaseException:
            self.aborted = True
            raise
        finally:
            self.stopped.set()


@pytest.fixture
def writer():
    writer = _Writer()
    yield writer
    writer.resume.set()
    writer.release.set()


@pytest.fixture
def hubs(tmp_path, monkeypatch, writer):
    """Both downloaders on fake transfers, wired like the server does it."""
    models = tmp_path / "models"
    models.mkdir()

    def hf_download(**kwargs):
        if kwargs.get("dry_run"):
            return []
        bar = kwargs["tqdm_class"](disable=True)
        writer.run(kwargs["local_dir"], lambda: bar.update(1))

    api = MagicMock()
    api.return_value.model_info.return_value = MagicMock(siblings=[])
    monkeypatch.setattr(hf, "HfApi", api)
    monkeypatch.setattr(hf, "snapshot_download", hf_download)
    # Plain HTTP: there is no xet session to abort.
    monkeypatch.setattr(hf, "abort_xet_session", lambda: None)
    monkeypatch.setattr(hf, "_REAP_INTERVAL", 0.05)

    def ms_download(**kwargs):
        (callback,) = kwargs["progress_callbacks"]
        progress = callback("model.safetensors", 1)
        writer.run(kwargs["local_dir"], lambda: progress.update(1))

    monkeypatch.setattr(ms, "MS_SDK_AVAILABLE", True)
    monkeypatch.setattr(ms, "_get_ms_api", lambda: None)
    monkeypatch.setattr(ms, "ms_snapshot_download", ms_download)

    writers = {}
    hubs = {
        "hf": hf.HFDownloader(model_dir=str(models), writers=writers),
        "ms": ms.MSDownloader(model_dir=str(models), writers=writers),
    }
    monkeypatch.setattr(admin_routes, "_hf_downloader", hubs["hf"])
    monkeypatch.setattr(admin_routes, "_ms_downloader", hubs["ms"])

    pool = MagicMock()
    pool.get_loaded_model_ids.return_value = []
    pool.get_entry.return_value = None
    settings = MagicMock()
    settings.get_effective_model_dirs.return_value = [models]
    monkeypatch.setattr(admin_routes, "_get_engine_pool", lambda: pool)
    monkeypatch.setattr(admin_routes, "_get_settings_manager", lambda: None)
    monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: settings)
    return hubs


@pytest.fixture(params=["hf", "ms"])
def downloader(request, hubs):
    return hubs[request.param]


async def _start(downloader, writer):
    task = await downloader.start_download(REPO)
    await _wait_for(writer.started.is_set)
    return task


async def _change_model_dir(downloader, tmp_path):
    """A new primary folder; the old one stays in the list."""
    new = tmp_path / "new"
    new.mkdir()
    downloader.update_model_dir(str(new))
    settings = admin_routes._get_global_settings()
    settings.get_effective_model_dirs.return_value = [new, tmp_path / "models"]


async def _delete_model_and_check(writer, target):
    writer.resume.set()
    result = await admin_routes.delete_hf_model("model", is_admin=True)

    assert result["success"] is True
    assert writer.stopped.is_set(), "the model was deleted under a running writer"
    assert writer.aborted
    assert not target.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("then", ["remove", "retry"])
async def test_cancelled_writer_stops_after_its_row_is_gone(downloader, writer, then):
    task = await _start(downloader, writer)
    assert await downloader.cancel_download(task.task_id)
    if then == "remove":
        assert downloader.remove_task(task.task_id)
        following = await downloader.start_download("owner/other")
    else:
        following = await downloader.retry_download(task.task_id)

    writer.resume.set()

    await _wait_for(writer.stopped.is_set)
    assert writer.aborted
    await _wait_for(lambda: following.status == DownloadStatus.COMPLETED)


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["nothing", "cancel", "cancel and remove"])
async def test_delete_waits_for_the_writer(downloader, writer, tmp_path, first):
    task = await _start(downloader, writer)
    if first != "nothing":
        assert await downloader.cancel_download(task.task_id)
    if first == "cancel and remove":
        assert downloader.remove_task(task.task_id)

    await _delete_model_and_check(writer, tmp_path / "models" / REPO)


@pytest.mark.asyncio
async def test_delete_waits_for_the_writer_after_a_folder_change(
    downloader, writer, tmp_path
):
    await _start(downloader, writer)
    await _change_model_dir(downloader, tmp_path)

    await _delete_model_and_check(writer, tmp_path / "models" / REPO)


@pytest.mark.asyncio
@pytest.mark.parametrize("downloader", ["hf"], indirect=True)
async def test_cancel_cleans_the_folder_of_the_writer(downloader, writer, tmp_path):
    task = await _start(downloader, writer)
    running = downloader._writers[task.task_id].runner
    await _change_model_dir(downloader, tmp_path)

    assert await downloader.cancel_download(task.task_id)
    writer.resume.set()
    await asyncio.gather(running, return_exceptions=True)

    assert writer.aborted
    assert not list((tmp_path / "models").rglob("*.incomplete"))


@pytest.mark.asyncio
async def test_queued_download_follows_a_folder_change(downloader, writer, tmp_path):
    first = await _start(downloader, writer)
    queued = await downloader.start_download("owner/other")
    await _change_model_dir(downloader, tmp_path)

    assert await downloader.cancel_download(first.task_id)
    writer.resume.set()
    await _wait_for(lambda: queued.status == DownloadStatus.COMPLETED)

    assert writer.folders == [tmp_path / "models" / REPO, tmp_path / "new/owner/other"]


@pytest.mark.asyncio
async def test_cancel_before_the_first_step_leaves_no_writer(downloader):
    task = await downloader.start_download(REPO)
    assert await downloader.cancel_download(task.task_id)

    await _wait_for(lambda: not downloader._writers)


@pytest.mark.asyncio
@pytest.mark.parametrize(("first", "second"), [("hf", "ms"), ("ms", "hf")])
async def test_one_folder_has_one_writer_across_hubs(hubs, writer, first, second):
    task = await _start(hubs[first], writer)
    with pytest.raises(ValueError, match="already in progress"):
        await hubs[second].start_download("Owner/Model")

    assert await hubs[first].cancel_download(task.task_id)
    following = await hubs[second].start_download(REPO)
    await asyncio.sleep(0.1)
    assert following.status == DownloadStatus.PENDING
    assert len(writer.folders) == 1

    writer.resume.set()
    await _wait_for(lambda: following.status == DownloadStatus.COMPLETED)
    assert writer.stopped.is_set()


@pytest.mark.asyncio
async def test_sleep_of_the_mac_is_not_a_stall(downloader, writer, monkeypatch):
    monkeypatch.setattr(hf, "_PROGRESS_POLL_INTERVAL", 0.01)
    task = await _start(downloader, writer)
    now = time.time
    monkeypatch.setattr(time, "time", lambda: now() + 600)

    await asyncio.sleep(0.1)

    assert task.status == DownloadStatus.DOWNLOADING
    assert await downloader.cancel_download(task.task_id)


@pytest.mark.asyncio
async def test_modelscope_may_hash_before_its_first_write(hubs, writer, monkeypatch):
    monkeypatch.setattr(hf, "_PROGRESS_POLL_INTERVAL", 0.01)
    monkeypatch.setattr(hf, "_STARTUP_STALL_TIMEOUT", 0.03)
    task = await _start(hubs["ms"], writer)

    await asyncio.sleep(0.2)

    assert task.status == DownloadStatus.DOWNLOADING
    assert await hubs["ms"].cancel_download(task.task_id)


@pytest.mark.asyncio
async def test_second_cancel_waits_for_the_http_fallback(hubs, tmp_path, monkeypatch):
    """Shutdown cancels again while the child still ignores the first signal."""
    ready = tmp_path / "ready"
    code = (
        "import pathlib, signal, sys, time;"
        "signal.signal(signal.SIGINT, signal.SIG_IGN);"
        "pathlib.Path(sys.argv[1]).touch();"
        "time.sleep(30)"
    )
    spawn = asyncio.create_subprocess_exec
    children = []

    async def spawn_stubborn_child(*args, **kwargs):
        child = await spawn(sys.executable, "-c", code, str(ready), **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(hf.asyncio, "create_subprocess_exec", spawn_stubborn_child)
    monkeypatch.setattr(hf, "_SUBPROCESS_TERMINATE_TIMEOUT", 0.3)
    fallback = asyncio.create_task(hubs["hf"]._run_http_fallback("t1", {}))
    await _wait_for(ready.exists, timeout=10)

    fallback.cancel()
    await asyncio.sleep(0.05)
    fallback.cancel()
    with pytest.raises(asyncio.CancelledError):
        await fallback

    assert children[0].returncode is not None


@pytest.mark.asyncio
async def test_cancel_after_shutdown_finds_a_stopped_writer(downloader):
    task = await downloader.start_download(REPO)
    await downloader.shutdown()
    await _wait_for(lambda: not downloader._writers)

    assert await downloader.cancel_download(task.task_id)


@pytest.mark.asyncio
async def test_modelscope_stall_keeps_the_partial_files(
    hubs, writer, tmp_path, monkeypatch
):
    monkeypatch.setattr(hf, "_PROGRESS_POLL_INTERVAL", 0.01)
    monkeypatch.setattr(hf, "_STARTUP_STALL_TIMEOUT", 0.05)
    monkeypatch.setattr(hf, "_STALL_TIMEOUT", 0.05)
    # Client 1.28.0 resumes from its own temporary folder, the current one
    # from the .incomplete file that the fake transfer leaves.
    old_partial = tmp_path / "models" / REPO / "._____temp" / "model.safetensors"
    old_partial.parent.mkdir(parents=True)
    old_partial.write_bytes(b"0")

    task = await _start(hubs["ms"], writer)
    await _wait_for(lambda: task.status == DownloadStatus.FAILED)
    assert "stalled" in task.error

    writer.resume.set()
    await _wait_for(writer.stopped.is_set)
    assert writer.aborted
    retry = await hubs["ms"].retry_download(task.task_id)
    await _wait_for(lambda: retry.status == DownloadStatus.COMPLETED)
    assert old_partial.exists()
    assert list((tmp_path / "models").rglob("model.incomplete"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("present", "status"),
    [(0, DownloadStatus.FAILED), (250, DownloadStatus.COMPLETED)],
)
async def test_modelscope_checks_the_free_space(
    hubs, writer, tmp_path, monkeypatch, present, status
):
    api = MagicMock()
    api.get_model_files.return_value = [{"Path": "model.safetensors", "Size": 300}]
    monkeypatch.setattr(ms, "_get_ms_api", lambda: api)
    monkeypatch.setattr(hf, "_free_disk_bytes", lambda path: 100)
    target = tmp_path / "models" / REPO
    target.mkdir(parents=True)
    (target / "model.incomplete").write_bytes(b"0" * present)
    writer.started.set()  # Every transfer completes at once.

    task = await hubs["ms"].start_download(REPO)
    await _wait_for(lambda: task.status == status)

    refused = status == DownloadStatus.FAILED
    assert ("Not enough free space" in task.error) == refused
    assert writer.folders == ([] if refused else [target])
