# SPDX-License-Identifier: Apache-2.0
"""External prefill encodes the next chunk while the current one runs."""

from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx_lm.models.cache import KVCache

import omlx.scheduler as scheduler_module
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig, _PrefillAbortedError


class _TokenModel:
    """Store the input tokens in KV, so the cache shows what was computed."""

    def __init__(self):
        self.layers = [SimpleNamespace()]
        self.args = SimpleNamespace(num_hidden_layers=1)

    def __call__(self, inputs, cache=None, **kwargs):
        values = inputs[:, None, :, None].astype(mx.float32)
        cache[0].update_and_fetch(values, values)
        return mx.zeros((1, inputs.shape[1], 8))

    def make_cache(self):
        return [KVCache()]

    def parameters(self):
        return {}


PROMPT = list(range(100, 121))  # 20 tokens in 5 chunks of 4, then the last token


@pytest.fixture
def run(mock_tokenizer, monkeypatch):
    """Prefill PROMPT and return the scheduler, the events in order and the KV tokens."""
    scheduler = Scheduler(
        model=_TokenModel(),
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(prefill_step_size=4),
    )
    request = Request(
        request_id="req-overlap", prompt=PROMPT, sampling_params=SamplingParams()
    )
    request.prompt_token_ids = PROMPT
    request.num_prompt_tokens = len(PROMPT)
    request.remaining_tokens = PROMPT
    scheduler.requests[request.request_id] = request

    events = []
    real_async, real_clear = mx.async_eval, Scheduler._clear_cache
    monkeypatch.setattr(
        scheduler_module.mx,
        "async_eval",
        lambda *a: (events.append("submit"), real_async(*a))[1],
    )
    monkeypatch.setattr(
        Scheduler,
        "_clear_cache",
        lambda self: (events.append("clear"), real_clear(self))[1],
    )
    monkeypatch.setattr(
        scheduler,
        "_record_chunk_transient",
        lambda *a, **kw: events.append("learn"),
    )

    def prefill():
        cache, last = scheduler._do_external_prefill(request, PROMPT, None)
        keys = cache[0].keys[0, 0, : cache[0].offset, 0]
        return [int(v) for v in keys.tolist()], last

    return SimpleNamespace(scheduler=scheduler, events=events, prefill=prefill)


def test_middle_chunks_overlap_and_nothing_is_cleared_under_them(run):
    tokens, last = run.prefill()
    assert tokens == PROMPT[:-1]
    assert last == PROMPT[-1:]
    # Clear, chunk 1 alone, chunks 2 to 4 overlapped, chunk 5 settled, final clear.
    assert run.events == [
        "clear", "learn", "clear", "submit", "submit", "submit", "clear", "clear",
    ]  # fmt: skip


@pytest.mark.parametrize("reason", ["decode", "memory"])
def test_a_running_decode_or_high_memory_keeps_the_settled_path(
    run, monkeypatch, reason
):
    if reason == "decode":
        monkeypatch.setattr(run.scheduler, "_decode_contention", lambda: True)
    else:
        run.scheduler._memory_limit_bytes = 100
        monkeypatch.setattr(run.scheduler, "_current_usage_bytes", lambda **kw: 50)
    tokens, _ = run.prefill()
    assert tokens == PROMPT[:-1]
    assert "submit" not in run.events
    assert run.events.count("learn") >= 5


def test_a_cancel_during_an_overlapped_chunk_stops_and_the_next_run_is_whole(
    run, monkeypatch
):
    checks = []

    def abort_at_third(uids):
        checks.append(1)
        return [7] if len(checks) == 3 else []

    monkeypatch.setattr(
        run.scheduler, "_check_pending_aborts_for_uids", abort_at_third
    )
    with pytest.raises(_PrefillAbortedError):
        run.prefill()
    assert run.events[-2:] == ["submit", "clear"]
    tokens, _ = run.prefill()
    assert tokens == PROMPT[:-1]
