# SPDX-License-Identifier: Apache-2.0
"""The memory enforcer keeps working while a model load holds the pool lock."""

import asyncio
import json
import logging
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from omlx.engine_pool import EnginePool
from tests.test_process_memory_enforcer import _make_enforcer

GB = 1024**3


async def _until(condition):
    async with asyncio.timeout(3):
        while not condition():
            await asyncio.sleep(0.005)


class _Server:
    """A real pool and enforcer loop. Each engine starts when its gate opens."""

    def __init__(self, model_dir, ttl_seconds):
        for name in ("model-a", "model-b", "model-c"):
            (model_dir / name).mkdir()
            (model_dir / name / "config.json").write_text(
                json.dumps({"model_type": "llama"})
            )
            (model_dir / name / "model.safetensors").write_bytes(b"0" * 1024)
        self.usage = 10 * GB
        self.reads = 0
        self.gates = defaultdict(asyncio.Event)
        self.loads = []
        self.pool = EnginePool()
        self.pool._get_final_ceiling = lambda: 100 * GB
        self.pool.discover_models(str(model_dir))
        settings_manager = MagicMock()
        settings_manager.get_settings.return_value.ttl_seconds = ttl_seconds
        self.enforcer = _make_enforcer(
            self.pool,
            ceiling=100 * GB,
            poll_interval=0.01,
            soft_threshold=0.85,
            hard_threshold=0.95,
            settings_manager=settings_manager,
            prefill_memory_guard=False,
        )
        self.enforcer._loaded_idle_poll_interval = 0.01
        self.enforcer._current_usage_bytes = self._read_usage
        self.pool._process_memory_enforcer = self.enforcer

    def _read_usage(self):
        self.reads += 1
        return self.usage

    def create_engine(self, *args, **kwargs):
        engine = MagicMock()
        engine.start = AsyncMock(
            side_effect=self.gates[Path(kwargs["model_name"]).name].wait
        )
        engine.stop = AsyncMock()
        engine.has_active_requests.return_value = False
        engine.scheduler = SimpleNamespace()
        engine._vlm_model = None
        return engine

    def entry(self, name):
        return self.pool._entries[name]

    def start_load(self, name):
        self.loads.append(asyncio.create_task(self.pool.get_engine(name)))
        return self.loads[-1]

    async def load(self, name):
        self.gates[name].set()
        return await self.start_load(name)

    async def begin_load(self, name):
        load = self.start_load(name)
        await _until(lambda: self.entry(name).is_loading)
        return load

    async def next_rounds(self):
        seen = self.reads
        await _until(lambda: self.reads >= seen + 3)


@asynccontextmanager
async def _running(model_dir, ttl_seconds=None):
    server = _Server(model_dir, ttl_seconds)
    with patch("omlx.engine_pool.BatchedEngine", side_effect=server.create_engine):
        server.enforcer.start()
        try:
            yield server
        finally:
            for name in server.pool._entries:
                server.gates[name].set()
            await asyncio.gather(*server.loads, return_exceptions=True)
            await server.enforcer.stop()


@pytest.mark.asyncio
async def test_limits_of_a_loaded_model_follow_the_ceiling(tmp_path):
    async with _running(tmp_path) as server:
        scheduler = (await server.load("model-a")).scheduler
        await server.begin_load("model-b")
        for ceiling in (90 * GB, 80 * GB, 70 * GB):
            before = scheduler._memory_hard_limit_bytes
            server.enforcer._get_ceiling_breakdown = lambda value=ceiling: (
                dict.fromkeys(("static", "dynamic", "metal_cap", "hard_limit"), value)
            )
            await _until(lambda old=before: scheduler._memory_hard_limit_bytes < old)
        assert server.entry("model-b").is_loading


@pytest.mark.asyncio
async def test_new_requests_are_held_back_and_let_in_again(tmp_path):
    async with _running(tmp_path) as server:
        scheduler = (await server.load("model-a")).scheduler
        await server.begin_load("model-b")
        server.usage = 90 * GB
        await _until(lambda: scheduler._admission_paused)
        server.usage = 10 * GB
        await _until(lambda: not scheduler._admission_paused)
        assert server.entry("model-b").is_loading


@pytest.mark.asyncio
async def test_a_queued_second_load_gets_the_lock(tmp_path):
    async with _running(tmp_path) as server:
        scheduler = (await server.load("model-a")).scheduler
        first = await server.begin_load("model-b")
        second = server.start_load("model-c")
        await server.next_rounds()
        server.gates["model-b"].set()
        await _until(lambda: server.entry("model-c").is_loading)
        assert await first is server.entry("model-b").engine

        server.usage = 90 * GB
        await _until(lambda: scheduler._admission_paused)
        server.usage = 10 * GB
        await _until(lambda: not scheduler._admission_paused)
        server.gates["model-c"].set()
        assert await second is server.entry("model-c").engine


@pytest.mark.asyncio
async def test_a_model_that_expires_during_a_load_is_unloaded_after_it(tmp_path):
    async with _running(tmp_path, ttl_seconds=60) as server:
        idle = await server.load("model-a")
        await server.begin_load("model-b")
        server.entry("model-a").last_access = time.time() - 100
        await server.next_rounds()
        idle.stop.assert_not_awaited()

        server.gates["model-b"].set()
        await _until(lambda: server.entry("model-a").engine is None)
        idle.stop.assert_awaited_once()
        assert server.entry("model-b").engine is not None


@pytest.mark.asyncio
async def test_a_load_above_the_hard_mark_succeeds_and_its_peak_is_logged(
    tmp_path, caplog
):
    caplog.set_level(logging.INFO, logger="omlx.process_memory_enforcer")

    def peaks():
        return [m for m in caplog.messages if m.startswith("Highest memory use")]

    async with _running(tmp_path) as server:
        load = await server.begin_load("model-b")
        for usage in (60 * GB, 97 * GB, 20 * GB):
            server.usage = usage
            await server.next_rounds()
        assert not peaks()

        server.gates["model-b"].set()
        engine = await load
        await _until(peaks)
        await server.next_rounds()
        engine.stop.assert_not_awaited()
        assert server.entry("model-b").engine is engine
    (line,) = peaks()
    assert "'model-b'" in line and "97.0" in line and "100.0" in line
