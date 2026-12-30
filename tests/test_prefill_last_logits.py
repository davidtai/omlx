# SPDX-License-Identifier: Apache-2.0
import gc
import weakref

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches.prefill_last_logits import cache_only_prefill, last_logits_only


class _Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(16, 32)


class _LM(nn.Module):
    def __init__(self, tied):
        super().__init__()
        self.model = _Body()
        if not tied:
            self.lm_head = nn.Linear(32, 16, bias=False)

    def __call__(self, ids):
        h = self.model.embed_tokens(ids)
        return self.lm_head(h) if "lm_head" in self else self.model.embed_tokens.as_linear(h)


class _FakeKVCache:
    __module__ = "mlx_lm.models.cache"
    __qualname__ = "KVCache"

    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        self.keys = keys if self.keys is None else mx.concatenate([self.keys, keys], axis=2)
        self.values = (
            values if self.values is None else mx.concatenate([self.values, values], axis=2)
        )
        self.offset += int(keys.shape[2])
        return self.keys, self.values

    @property
    def state(self):
        return self.keys, self.values


_FakeKVCache.__name__ = "KVCache"


class _FakeRotatingKVCache(_FakeKVCache):
    __module__ = "mlx_vlm.models.cache"
    __qualname__ = "RotatingKVCache"

    def __init__(self, max_size=4):
        super().__init__()
        self.max_size = max_size


_FakeRotatingKVCache.__name__ = "RotatingKVCache"


class _FakeArraysCache:
    __module__ = "mlx_lm.models.cache"

    def __init__(self):
        self.state = [None]

    def update(self, x):
        self.state[0] = x


_FakeArraysCache.__name__ = "ArraysCache"


class _FakeQuantizedKVCache(_FakeKVCache):
    __module__ = "mlx_lm.models.cache"


_FakeQuantizedKVCache.__name__ = "QuantizedKVCache"


class _TwoLayerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Body()
        self.lm_head = nn.Linear(32, 16, bias=False)
        self.post_kv_calls = []

    def __call__(self, ids, cache=None):
        h = self.model.embed_tokens(ids)
        for idx, c in enumerate(cache):
            if hasattr(c, "update_and_fetch"):
                k = h[:, None, :, :]
                v = h[:, None, :, :] * (idx + 2)
                c.update_and_fetch(k, v)
                self.post_kv_calls.append(idx)
            else:
                c.update(h + idx)
                self.post_kv_calls.append(idx)
            h = h + 1.0
        self.post_kv_calls.append("lm_head")
        return self.lm_head(h)


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("quantized", [False, True])
def test_only_the_last_position_is_projected(tied, quantized):
    model, ids = _LM(tied), mx.array([[1, 2, 3]])
    if quantized:
        nn.quantize(model, group_size=32, bits=4, class_predicate=lambda p, m: hasattr(m, "weight"))
    full = model(ids)
    with pytest.raises(RuntimeError), last_logits_only(model):
        inside = model(ids)
        raise RuntimeError  # a failed chunk must restore the model too
    assert inside.shape == (1, 1, 16)
    assert mx.allclose(inside, full[:, -1:], atol=1e-5)
    assert mx.array_equal(model(ids), full)


@pytest.mark.parametrize("last_cls", [_FakeKVCache, _FakeRotatingKVCache])
def test_stop_after_last_kv_cache_matches_full_and_restores(last_cls):
    model = _TwoLayerModel()
    ids = mx.array([[1, 2, 3]])

    ref_cache = [_FakeArraysCache(), last_cls()]
    model(ids, cache=ref_cache)

    model.post_kv_calls.clear()
    stop_cache = [_FakeArraysCache(), last_cls()]
    orig_cls = type(stop_cache[-1])
    out = "sentinel"
    with cache_only_prefill(model, stop_cache):
        out = model(ids, cache=stop_cache)

    assert out == "sentinel"
    assert model.post_kv_calls == [0]  # layer 0 finished; layer 1 post-KV & lm_head skipped
    assert type(stop_cache[-1]) is orig_cls
    assert mx.array_equal(stop_cache[0].state[0], ref_cache[0].state[0])
    assert mx.array_equal(stop_cache[1].keys, ref_cache[1].keys)
    assert mx.array_equal(stop_cache[1].values, ref_cache[1].values)
    assert stop_cache[1].offset == ref_cache[1].offset

    # Next full forward (e.g., final prompt token or decode) runs untouched.
    model.post_kv_calls.clear()
    logits = model(mx.array([[4]]), cache=stop_cache)
    assert logits.shape == (1, 1, 16)
    assert model.post_kv_calls == [0, 1, "lm_head"]


def test_non_kv_and_opt_out_cases_fall_back_to_last_logits_only():
    ids = mx.array([[1, 2, 3]])

    # Hybrid ending on ArraysCache -> does not stop early.
    model = _TwoLayerModel()
    hybrid_ssm_end = [_FakeKVCache(), _FakeArraysCache()]
    with cache_only_prefill(model, hybrid_ssm_end):
        out = model(ids, cache=hybrid_ssm_end)
    assert out.shape == (1, 1, 16)
    assert model.post_kv_calls == [0, 1, "lm_head"]

    # Non-plain QuantizedKVCache -> does not stop early.
    model = _TwoLayerModel()
    quant_cache = [_FakeKVCache(), _FakeQuantizedKVCache()]
    with cache_only_prefill(model, quant_cache):
        out = model(ids, cache=quant_cache)
    assert out.shape == (1, 1, 16)
    assert model.post_kv_calls == [0, 1, "lm_head"]

    # Shared last cache entry -> does not stop early.
    model = _TwoLayerModel()
    shared = _FakeKVCache()
    with cache_only_prefill(model, [shared, shared]):
        out = model(ids, cache=[shared, shared])
    assert out.shape == (1, 1, 16)
    assert model.post_kv_calls == [0, 1, "lm_head"]

    # allow_stop=False (e.g., DFlash hidden capture) -> does not stop early.
    model = _TwoLayerModel()
    kv_cache = [_FakeKVCache(), _FakeKVCache()]
    with cache_only_prefill(model, kv_cache, allow_stop=False):
        out = model(ids, cache=kv_cache)
    assert out.shape == (1, 1, 16)
    assert model.post_kv_calls == [0, 1, "lm_head"]

    # MTP prompt priming active -> does not stop early.
    model = _TwoLayerModel()
    model._omlx_mtp_decode_enabled = True
    kv_cache = [_FakeKVCache(), _FakeKVCache()]
    with cache_only_prefill(model, kv_cache):
        out = model(ids, cache=kv_cache)
    assert out.shape == (1, 1, 16)
    assert model.post_kv_calls == [0, 1, "lm_head"]

    # Outer mlx-lm wrapper with `.language_model` (e.g. Qwen3.5/3.6 TextModel):
    # stops early when plain, and opts out (falling back to last_logits_only)
    # when the inner model carries `_omlx_mtp_decode_enabled` or `_omlx_mtp_prime_ctx`.
    class _LanguageModelWrapper:
        def __init__(self, lm):
            self.language_model = lm

        def __call__(self, *args, **kwargs):
            return self.language_model(*args, **kwargs)

    lm_outer_plain = _TwoLayerModel()
    outer_plain = _LanguageModelWrapper(lm_outer_plain)
    outer_plain_cache = [_FakeArraysCache(), _FakeKVCache()]
    with cache_only_prefill(outer_plain, outer_plain_cache):
        outer_plain(ids, cache=outer_plain_cache)
    assert lm_outer_plain.post_kv_calls == [0]

    lm_outer_mtp = _TwoLayerModel()
    lm_outer_mtp._omlx_mtp_decode_enabled = True
    outer_mtp = _LanguageModelWrapper(lm_outer_mtp)
    outer_mtp_cache = [_FakeKVCache(), _FakeKVCache()]
    out = None
    with cache_only_prefill(outer_mtp, outer_mtp_cache):
        out = outer_mtp(ids, cache=outer_mtp_cache)
    assert out is not None and out.shape == (1, 1, 16)
    assert lm_outer_mtp.post_kv_calls == [0, 1, "lm_head"]

    lm_outer_prime = _TwoLayerModel()
    lm_outer_prime._omlx_mtp_prime_ctx = object()
    outer_prime = _LanguageModelWrapper(lm_outer_prime)
    outer_prime_cache = [_FakeKVCache(), _FakeKVCache()]
    out = None
    with cache_only_prefill(outer_prime, outer_prime_cache):
        out = outer_prime(ids, cache=outer_prime_cache)
    assert out is not None and out.shape == (1, 1, 16)
    assert lm_outer_prime.post_kv_calls == [0, 1, "lm_head"]

    # VLMModelAdapter always defines a forwarding prefetch_engram shim: must
    # still stop early when _language_model has no prefetch_engram, and opt out
    # only when _language_model itself defines prefetch_engram.
    class _VlmShim:
        def __init__(self, lm):
            self._language_model = lm

        def prefetch_engram(self, *args, **kwargs):
            hook = getattr(self._language_model, "prefetch_engram", None)
            if hook is not None:
                hook(*args, **kwargs)

        def __call__(self, *args, **kwargs):
            return self._language_model(*args, **kwargs)

    lm_plain = _TwoLayerModel()
    vlm_plain = _VlmShim(lm_plain)
    vlm_cache = [_FakeArraysCache(), _FakeKVCache()]
    with cache_only_prefill(vlm_plain, vlm_cache):
        vlm_plain(ids, cache=vlm_cache)
    assert lm_plain.post_kv_calls == [0]

    lm_engram = _TwoLayerModel()
    lm_engram.prefetch_engram = lambda *a, **kw: None
    vlm_engram = _VlmShim(lm_engram)
    engram_cache = [_FakeKVCache(), _FakeKVCache()]
    with cache_only_prefill(vlm_engram, engram_cache):
        out = vlm_engram(ids, cache=engram_cache)
    assert out.shape == (1, 1, 16)
    assert lm_engram.post_kv_calls == [0, 1, "lm_head"]


def test_real_exception_propagates_and_restores_cache_class():
    class _BrokenKVCache(_FakeKVCache):
        __module__ = "mlx_lm.models.cache"

        def update_and_fetch(self, keys, values):
            raise ValueError("boom")

    _BrokenKVCache.__name__ = "KVCache"
    model = _TwoLayerModel()
    cache = [_FakeKVCache(), _BrokenKVCache()]
    orig_cls = type(cache[-1])
    with pytest.raises(ValueError, match="boom"):
        with cache_only_prefill(model, cache):
            model(mx.array([[1, 2]]), cache=cache)
    assert type(cache[-1]) is orig_cls


def test_packed_prefill_stops_only_after_last_row_last_cache():
    model = _TwoLayerModel()
    ids_rows = [mx.array([[1, 2]]), mx.array([[3, 4, 5]])]

    ref_caches = [[_FakeArraysCache(), _FakeKVCache()] for _ in ids_rows]
    for ids, c in zip(ids_rows, ref_caches):
        model(ids, cache=c)

    stop_caches = [[_FakeArraysCache(), _FakeKVCache()] for _ in ids_rows]
    post_events = []

    def run_packed():
        hs = [model.model.embed_tokens(ids) for ids in ids_rows]
        for layer_idx in range(2):
            for row_idx, (h, c) in enumerate(zip(hs, stop_caches)):
                if layer_idx == 0:
                    c[0].update(h + layer_idx)
                    post_events.append((layer_idx, row_idx))
                else:
                    c[1].update_and_fetch(h[:, None, :, :], h[:, None, :, :] * (layer_idx + 2))
                    post_events.append((layer_idx, row_idx))
            hs = [h + 1.0 for h in hs]
        post_events.append("lm_head")

    with cache_only_prefill(model, stop_caches, packed=True):
        run_packed()

    assert post_events == [(0, 0), (0, 1), (1, 0)]
    for stop_c, ref_c in zip(stop_caches, ref_caches):
        assert type(stop_c[1]) is _FakeKVCache
        assert mx.array_equal(stop_c[0].state[0], ref_c[0].state[0])
        assert mx.array_equal(stop_c[1].keys, ref_c[1].keys)
        assert mx.array_equal(stop_c[1].values, ref_c[1].values)
        assert stop_c[1].offset == ref_c[1].offset


def test_a_stopped_prefill_leaves_nothing_for_the_garbage_collector():
    model = _TwoLayerModel()
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:

        def prefill():
            cache = [_FakeArraysCache(), _FakeKVCache()]
            with cache_only_prefill(model, cache):
                model(mx.array([[1, 2, 3]]), cache=cache)
            return weakref.ref(cache[0])

        assert prefill()() is None
    finally:
        if enabled:
            gc.enable()
