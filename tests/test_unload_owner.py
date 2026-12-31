# SPDX-License-Identifier: Apache-2.0
"""Only EnginePool stops an engine, and never one that still has work."""

import ast
import asyncio
import io
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from starlette.requests import ClientDisconnect

import omlx
from omlx import server
from omlx.admin import accuracy_benchmark, benchmark, context_benchmark
from omlx.admin import routes as admin_routes
from omlx.api import audio_routes
from omlx.api.audio_models import AudioSpeechRequest
from omlx.engine.sts import STSEngine
from omlx.engine.stt import STTEngine
from omlx.engine.tts import TTSEngine
from omlx.engine_pool import EngineEntry, EnginePool
from omlx.exceptions import ModelBusyError
from omlx.settings import GlobalSettings

# The pool's clock runs this much faster, so its waits of seconds stay short.
CLOCK_SPEED = 20


class _Engine:
    """An engine that cannot abort, such as the embedding engine."""

    scheduler = None
    _engine = None

    def __init__(self):
        self.active = False
        self.stops = []

    def has_active_requests(self):
        return self.active

    async def stop(self):
        self.stops.append("busy" if self.active else "quiet")


@pytest.fixture
def pool(tmp_path, monkeypatch):
    clock = MagicMock(wraps=time)
    clock.monotonic.side_effect = lambda: time.monotonic() * CLOCK_SPEED
    settings = GlobalSettings(base_path=tmp_path / "base")
    for name in ("_hf_downloader", "_ms_downloader", "_oq_manager", "_hf_uploader"):
        monkeypatch.setattr(admin_routes, name, None)
    with (
        patch("omlx.engine_pool.time", clock),
        patch("omlx.engine_pool.mx") as pool_mx,
        patch("omlx.engine_pool.get_phys_footprint", return_value=0),
        patch("omlx.engine_pool.get_global_settings", return_value=settings),
    ):
        pool_mx.get_active_memory.return_value = 0
        yield EnginePool()


@pytest.fixture
def short_wait(monkeypatch):
    # raising=False: without the constant the tests must fail on behaviour.
    monkeypatch.setattr("omlx.engine_pool.UNLOAD_WAIT_S", 0.2, raising=False)


def _add_entry(pool, engine, model_type="embedding"):
    entry = EngineEntry("busy-model", "/models/m", model_type, model_type, 1024)
    entry.engine = engine
    pool._entries["busy-model"] = entry
    pool._current_model_memory = 1024
    return entry


def _discover(pool, models_dir, write_gguf, kind):
    """Put one loaded model with files on disk into the pool."""
    if kind == "gguf":
        path = models_dir / "org" / "Q-Q4_K_M.gguf"
        write_gguf(path, {"general.architecture": "qwen35"}, size=100)
    else:
        path = models_dir / "model-a" / "model.safetensors"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"0" * 1000)
        (path.parent / "config.json").write_text('{"model_type": "llama"}')
    pool.discover_models([str(models_dir)])
    (entry,) = pool._entries.values()
    entry.engine = _Engine()
    pool._current_model_memory = entry.estimated_size
    assert entry.estimated_size > 0
    return entry, path


async def _request(pool, entry, finish):
    """A request that holds a lease and computes until ``finish`` is set."""
    engine = entry.engine
    entry.in_use += 1
    engine.active = True
    try:
        await finish.wait()
        return "vectors"
    finally:
        engine.active = False
        await pool.release_engine(entry.model_id)


def _admin_state(pool, models_dir):
    settings = MagicMock()
    settings.get_effective_model_dirs.return_value = [models_dir]
    return (
        patch.multiple(
            admin_routes,
            _get_global_settings=lambda: settings,
            _get_engine_pool=lambda: pool,
            _get_settings_manager=lambda: None,
        ),
        patch.multiple(
            server._server_state, engine_pool=pool, settings_manager=None
        ),
    )


def _run_route(route, entry, models_dir):
    if route == "cache":
        return admin_routes._apply_cache_settings_runtime(False, GlobalSettings())
    if route == "reload":
        return admin_routes._apply_model_dirs_runtime([str(models_dir)])
    return admin_routes.delete_hf_model(entry.model_id, is_admin=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["cache", "reload", "delete", "delete gguf"])
async def test_admin_route_lets_a_long_request_finish(
    pool, tmp_path, write_gguf, route
):
    kind = "gguf" if route == "delete gguf" else "mlx"
    entry, path = _discover(pool, tmp_path / "models", write_gguf, kind)
    engine = entry.engine
    finish = asyncio.Event()
    admin, state = _admin_state(pool, tmp_path / "models")
    with admin, state:
        request = asyncio.create_task(_request(pool, entry, finish))
        await asyncio.sleep(0)
        change = asyncio.create_task(_run_route(route, entry, tmp_path / "models"))
        # 10 s on the pool's clock. The old wait was 5 s.
        await asyncio.sleep(10 / CLOCK_SPEED)
        assert engine.stops == []

        finish.set()
        assert await asyncio.wait_for(request, timeout=5) == "vectors"
        result = await asyncio.wait_for(change, timeout=5)

    assert engine.stops == ["quiet"]
    assert entry.engine is None
    assert pool._current_model_memory == 0
    if route == "cache":
        assert result == (
            True,
            "Cache settings updated. Unloaded 0 models. "
            "1 busy models unload when their requests finish.",
        )
    elif route == "reload":
        assert result[0] is True
        assert set(pool._entries) == {"model-a"}
    else:
        assert not path.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["mlx", "gguf"])
async def test_delete_of_a_busy_model_keeps_its_files(
    pool, short_wait, tmp_path, write_gguf, kind
):
    entry, path = _discover(pool, tmp_path / "models", write_gguf, kind)
    engine = entry.engine
    finish = asyncio.Event()
    admin, state = _admin_state(pool, tmp_path / "models")
    with admin, state:
        request = asyncio.create_task(_request(pool, entry, finish))
        await asyncio.sleep(0)
        with pytest.raises(HTTPException) as exc_info:
            await _run_route("delete", entry, tmp_path / "models")

        assert exc_info.value.status_code == 409
        assert "No file was deleted" in exc_info.value.detail
        assert path.exists()
        assert engine.stops == []
        finish.set()
        await request
    assert engine.stops == ["quiet"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["mlx", "gguf"])
async def test_delete_of_a_loading_model_keeps_its_files(
    pool, tmp_path, write_gguf, kind
):
    entry, path = _discover(pool, tmp_path / "models", write_gguf, kind)
    entry.engine = None
    entry.is_loading = True
    admin, state = _admin_state(pool, tmp_path / "models")
    with admin, state, pytest.raises(HTTPException) as exc_info:
        await _run_route("delete", entry, tmp_path / "models")

    assert exc_info.value.status_code == 409
    assert "still loading" in exc_info.value.detail
    assert path.exists()
    assert pool._entries == {entry.model_id: entry}


@pytest.mark.asyncio
async def test_reload_with_a_busy_model_changes_nothing(
    pool, short_wait, tmp_path, write_gguf
):
    entry, _ = _discover(pool, tmp_path / "models", write_gguf, "mlx")
    finish = asyncio.Event()
    admin, state = _admin_state(pool, tmp_path / "models")
    with admin, state:
        request = asyncio.create_task(_request(pool, entry, finish))
        await asyncio.sleep(0)
        success, message, _ = await _run_route("reload", entry, tmp_path / "models")

        assert success is False
        assert "The model list was not changed" in message
        assert pool._entries == {"model-a": entry}
        assert pool._current_model_memory == entry.estimated_size
        finish.set()
        await request


@pytest.mark.asyncio
async def test_reload_keeps_a_model_that_is_loading(pool, tmp_path, write_gguf):
    entry, _ = _discover(pool, tmp_path / "models", write_gguf, "mlx")
    entry.engine = None
    entry.is_loading = True
    admin, state = _admin_state(pool, tmp_path / "models")
    with admin, state:
        success, message, _ = await _run_route("reload", entry, tmp_path / "models")

    assert success is False
    assert "The model list was not changed" in message
    assert pool._entries == {"model-a": entry}
    assert pool._current_model_memory == entry.estimated_size


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "module, run_benchmark, request_",
    [
        (
            accuracy_benchmark,
            accuracy_benchmark.run_accuracy_benchmark,
            accuracy_benchmark.AccuracyBenchmarkRequest(
                model_id="target", benchmarks={"mmlu": 10}
            ),
        ),
        (
            benchmark,
            benchmark.run_benchmark,
            benchmark.BenchmarkRequest(
                model_id="target", prompt_lengths=[1024], batch_sizes=[2]
            ),
        ),
        (
            context_benchmark,
            context_benchmark.run_context_benchmark,
            context_benchmark.ContextBenchmarkRequest(model_id="target"),
        ),
    ],
    ids=["accuracy", "throughput", "context"],
)
async def test_benchmark_does_not_start_beside_a_busy_model(
    pool, short_wait, module, run_benchmark, request_
):
    entry = _add_entry(pool, _Engine())
    engine = entry.engine
    finish = asyncio.Event()
    request = asyncio.create_task(_request(pool, entry, finish))
    await asyncio.sleep(0)
    run = module.create_run(request_)

    await asyncio.wait_for(run_benchmark(run, pool), timeout=10)

    assert run.status == "error"
    assert "'busy-model' is busy" in run.error_message
    assert engine.stops == []
    finish.set()
    await request


@pytest.mark.asyncio
async def test_unload_or_raise_shares_one_wait_between_the_models(pool, short_wait):
    pool.request_unload = AsyncMock(
        side_effect=lambda model_id, **_: model_id == "idle"
    )
    with pytest.raises(ModelBusyError, match="'a' is busy"):
        await pool.unload_or_raise(["idle", "a", "b"], reason="benchmark")

    calls = pool.request_unload.await_args_list
    # Every model gets its abort before the wait for the first one starts.
    assert [(c.args[0], "wait_s" in c.kwargs) for c in calls] == [
        ("idle", False),
        ("a", False),
        ("b", False),
        ("a", True),
    ]
    assert calls[-1].kwargs["wait_s"] <= 0.2


def _wav() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 160)
    return buffer.getvalue()


def _speech_entry(pool, engine_class, model_type):
    engine = MagicMock(spec=engine_class)
    engine.has_active_requests = MagicMock(return_value=False)
    engine.stop = AsyncMock()
    return _add_entry(pool, engine, model_type)


@pytest.fixture
def speech_state(pool):
    with (
        patch.object(audio_routes, "_get_engine_pool", return_value=pool),
        patch.object(audio_routes, "_resolve_model", side_effect=lambda m: m),
        patch.object(audio_routes, "_get_settings_manager", return_value=None),
    ):
        yield


def _upload_route(kind, upload):
    if kind == "process":
        return audio_routes.process_audio(file=upload, model="busy-model")
    return audio_routes.create_transcription(
        file=upload,
        model="busy-model",
        language=None,
        prompt=None,
        response_format="json",
        temperature=0.0,
        stream=False,
        max_tokens=None,
        word_timestamps=False,
        chunking_strategy=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["transcription", "process"])
async def test_unload_during_an_upload_waits_for_the_answer(pool, speech_state, kind):
    if kind == "process":
        entry = _speech_entry(pool, STSEngine, "audio_sts")
        entry.engine.process = AsyncMock(return_value=_wav())
    else:
        entry = _speech_entry(pool, STTEngine, "audio_stt")
        entry.engine.transcribe = AsyncMock(return_value={"text": "hello"})
    engine = entry.engine
    reading, go_on = asyncio.Event(), asyncio.Event()
    chunks = [_wav(), b""]

    async def read(_size):
        reading.set()
        await go_on.wait()
        return chunks.pop(0)

    upload = SimpleNamespace(filename="a.wav", read=read)
    answer = asyncio.create_task(_upload_route(kind, upload))
    await asyncio.wait_for(reading.wait(), timeout=5)

    assert await pool.request_unload("busy-model") is False
    engine.stop.assert_not_awaited()

    go_on.set()
    response = await asyncio.wait_for(answer, timeout=5)
    if kind == "process":
        assert response.body == _wav()
    else:
        assert response.text == "hello"
    engine.stop.assert_awaited_once()
    assert entry.engine is None


@pytest.mark.asyncio
async def test_unload_between_two_sentences_waits_for_the_stream(pool, speech_state):
    entry = _speech_entry(pool, TTSEngine, "audio_tts")
    engine = entry.engine
    engine.supports_native_tts_streaming.return_value = False
    engine.synthesize = AsyncMock(return_value=_wav())
    sent = []

    async def send(message):
        sent.append(message)

    with patch.object(audio_routes, "_split_tts_text", return_value=["One.", "Two."]):
        response = await audio_routes.create_speech(
            AudioSpeechRequest(model="busy-model", input="One. Two.", stream=True)
        )
        assert engine.synthesize.await_count == 1
        assert await pool.request_unload("busy-model") is False
        engine.stop.assert_not_awaited()

        scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
        never = asyncio.Event()
        await asyncio.wait_for(response(scope, never.wait, send), timeout=5)

    assert engine.synthesize.await_count == 2
    pcm = b"".join(m["body"] for m in sent if m["type"] == "http.response.body")
    assert pcm.count(b"\x00\x00" * 160) == 2
    engine.stop.assert_awaited_once()
    assert entry.engine is None


@pytest.mark.asyncio
async def test_speech_stream_returns_its_lease_when_the_client_leaves(
    pool, speech_state
):
    entry = _speech_entry(pool, TTSEngine, "audio_tts")
    entry.engine.supports_native_tts_streaming.return_value = False
    entry.engine.synthesize = AsyncMock(return_value=_wav())

    async def send(message):
        if message["type"] == "http.response.body":
            raise OSError("client left")

    response = await audio_routes.create_speech(
        AudioSpeechRequest(model="busy-model", input="One.", stream=True)
    )
    assert entry.in_use == 1
    scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
    with pytest.raises(ClientDisconnect):
        await asyncio.wait_for(response(scope, asyncio.Event().wait, send), timeout=5)

    assert entry.in_use == 0


@pytest.mark.asyncio
async def test_failed_speech_request_returns_its_lease(pool, speech_state):
    entry = _speech_entry(pool, TTSEngine, "audio_tts")
    entry.engine.synthesize = AsyncMock(side_effect=RuntimeError("no voice"))

    with pytest.raises(HTTPException, match="no voice"):
        await audio_routes.create_speech(
            AudioSpeechRequest(model="busy-model", input="One.")
        )

    assert entry.in_use == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["speech", "transcription", "process"])
async def test_speech_request_during_an_unload_gets_409(pool, speech_state, kind):
    entry = _speech_entry(pool, TTSEngine, "audio_tts")
    entry.in_use = 1
    assert await pool.request_unload("busy-model") is False

    if kind == "speech":
        request = audio_routes.create_speech(
            AudioSpeechRequest(model="busy-model", input="One.")
        )
    else:
        request = _upload_route(kind, SimpleNamespace(filename="a.wav"))
    with pytest.raises(HTTPException) as exc_info:
        await request

    assert exc_info.value.status_code == 409
    assert "unload is pending" in exc_info.value.detail
    assert entry.in_use == 1
    await pool.release_engine("busy-model")


def _direct_unloads(source: str) -> list[int]:
    return [
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Attribute) and node.attr == "_unload_engine"
    ]


def test_only_the_pool_uses_unload_engine():
    planted = "async def f(pool):\n    await pool._unload_engine('m')\n"
    assert _direct_unloads(planted) == [2]

    root = Path(omlx.__file__).parent
    owner = root / "engine_pool.py"
    assert _direct_unloads(owner.read_text(encoding="utf-8"))
    found = {
        str(path.relative_to(root)): lines
        for path in root.rglob("*.py")
        if path != owner
        and (lines := _direct_unloads(path.read_text(encoding="utf-8")))
    }
    assert found == {}, "Call EnginePool.request_unload or unload_or_raise instead"
