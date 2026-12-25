# SPDX-License-Identifier: Apache-2.0
"""Bit-exact cache parity and dead-work-elimination tests for cache-only MTP priming.

Covers every model family that folds prompt chunks through
``prompt_priming._capture_single`` / ``_flush_deferred_history``:
1. ``prompt_priming`` routing + fail-closed fallback when ``mtp_update_cache_only``
   returns ``False`` or is absent.
2. Qwen4 35B (``qwen4_exp``): ``QSAKVCache`` and ``QSAQuantizedKVCache``,
   below / crossing / above budget.
3. GLM 5.3 Flash (``glm5_next`` VLM + mlx-lm wrapper): ``[KVCache, PoolingCache]``
   across short (<= 8) and multi-window (> 8) chunks.
4. Qwen 3.8 Flash / Qwen 3.5 (mlx-lm ``qwen3_5``, mlx-vlm ``qwen3_5``,
   mlx-vlm ``qwen3_5_moe``): ``KVCache`` + end-to-end ``prompt_priming.maybe_capture``.
5. GLM-5 DSA (``glm_moe_dsa``): ``[KVCache, KVCache]`` (latent KV + indexer KV).
6. DeepSeek V4 (``deepseek_v4``): ``LocalAttention``, ``CompressedAttention``,
   and ``SparseCompressedAttention`` caches, plus DSpark fail-closed refusal.
"""

from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_lm.models.cache import BatchKVCache, KVCache

from omlx.patches.mlx_lm_mtp import (
    apply_mlx_lm_mtp_patch,
    prompt_priming,
    set_mtp_active,
)


def _iter_arrays(obj):
    if isinstance(obj, mx.array):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from _iter_arrays(item)


def _bits_equal(a, b) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
        assert type(a) is type(b) and len(a) == len(b)
        return all(_bits_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float, bool)) and isinstance(b, (int, float, bool)):
        return a == b
    assert a.shape == b.shape, f"shape mismatch: {a.shape} vs {b.shape}"
    assert a.dtype == b.dtype, f"dtype mismatch: {a.dtype} vs {b.dtype}"
    if a.dtype in (mx.bfloat16, mx.float16):
        return bool(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item())
    if a.dtype == mx.float32:
        return bool(mx.array_equal(a.view(mx.uint32), b.view(mx.uint32)).item())
    return bool(mx.array_equal(a, b).item())


def _assert_cache_arrays_bit_equal(cand_cache, ref_cache) -> int:
    """Compare only ``mx.array`` slots in ``cand_cache`` vs ``ref_cache``.

    Walks composite ``CacheList`` sub-caches via ``.caches`` so non-array
    serialization metadata (such as ``CacheList.state`` class-name strings
    and ``meta_state`` tuples) is skipped rather than passed to
    ``_bits_equal``; sub-cache types and ``offset`` values are checked
    explicitly instead. Returns the count of compared ``mx.array`` tensors
    (and fails if zero arrays were compared).
    """
    cand_subs = list(cand_cache.caches) if hasattr(cand_cache, "caches") else [cand_cache]
    ref_subs = list(ref_cache.caches) if hasattr(ref_cache, "caches") else [ref_cache]
    assert len(cand_subs) == len(ref_subs)
    compared = 0
    for cc, rc in zip(cand_subs, ref_subs):
        assert type(cc).__name__ == type(rc).__name__
        assert cc.offset == rc.offset
        # Compare only mx.array / None slots in each leaf cache's .state;
        # skip non-array metadata fields (str class tags, dict keys, etc.).
        c_state = cc.state
        r_state = rc.state
        if isinstance(c_state, (tuple, list)) and isinstance(r_state, (tuple, list)):
            assert len(c_state) == len(r_state)
            for cx, rx in zip(c_state, r_state):
                if cx is None and rx is None:
                    continue
                if isinstance(cx, mx.array) or isinstance(rx, mx.array):
                    assert isinstance(cx, mx.array) and isinstance(rx, mx.array)
                    assert _bits_equal(cx, rx)
                    compared += 1
        elif isinstance(c_state, mx.array) or isinstance(r_state, mx.array):
            assert isinstance(c_state, mx.array) and isinstance(r_state, mx.array)
            assert _bits_equal(c_state, r_state)
            compared += 1
    assert compared > 0, "expected at least one mx.array field in cache state"
    return compared


def _eval_caches(caches) -> None:
    arrs = []
    for c in caches:
        if c is None:
            continue
        state = getattr(c, "state", None)
        if state is not None:
            arrs.extend(_iter_arrays(state))
        for attr in ("_pooled_index_keys", "pooled", "remainder_k", "remainder_gate"):
            v = getattr(c, attr, None)
            if isinstance(v, mx.array):
                arrs.append(v)
    if arrs:
        mx.eval(*arrs)


def _forbidden(name: str, calls: list[str]):
    def _boom(*args, **kwargs):
        calls.append(name)
        raise AssertionError(f"{name} must not run during cache-only MTP priming")

    return _boom


def test_prompt_priming_uses_cache_only_and_falls_back_cleanly():
    events = []

    class _CacheOnlyHost:
        _omlx_mtp_decode_enabled = True
        _omlx_mtp_chain = True
        mtp = object()

        def __init__(self, accept: bool):
            self.accept = accept

        def make_mtp_cache(self):
            return [KVCache()]

        def mtp_update_cache_only(self, h, tok, cache, **kwargs):
            events.append(("cache_only", tuple(h.shape), tuple(tok.shape), kwargs))
            return self.accept

        def mtp_forward(self, h, tok, cache, logits_keep=0, **kwargs):
            events.append(
                ("mtp_forward", tuple(h.shape), tuple(tok.shape), logits_keep, kwargs)
            )
            return mx.zeros((1, 1, 4))

    anchor = SimpleNamespace(offset=5)
    inputs = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    normed = mx.ones((1, 5, 8), dtype=mx.bfloat16)

    # Cache-only accepted -> mtp_forward must not be called.
    host_ok = _CacheOnlyHost(accept=True)
    prompt_priming.maybe_capture(host_ok, inputs, normed, [anchor])
    assert events == [("cache_only", (1, 4, 8), (1, 4), {})]

    # Cache-only declined -> falls back to mtp_forward(..., logits_keep=1).
    events.clear()
    host_fb = _CacheOnlyHost(accept=False)
    prompt_priming.maybe_capture(host_fb, inputs, normed, [anchor])
    assert events == [
        ("cache_only", (1, 4, 8), (1, 4), {}),
        ("mtp_forward", (1, 4, 8), (1, 4), 1, {}),
    ]

    # _flush_deferred_history also routes through _fold_into_cache.
    events.clear()
    ctx = prompt_priming._PrimeCtx(mtp_cache=[KVCache()])
    ctx.deferred_pairs = [(mx.ones((1, 3, 8)), mx.array([[1, 2, 3]], dtype=mx.int32))]
    prompt_priming._flush_deferred_history(host_ok, ctx)
    assert events == [("cache_only", (1, 3, 8), (1, 3), {})]


def _tiny_qwen4_mtp_lm():
    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    q4_language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
    qwen4_exp = importlib.import_module("mlx_vlm.models.qwen4_exp")

    text_config = qwen4_exp.TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=3,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=64,
        moe_intermediate_size=64,
        rms_norm_eps=1e-6,
        vocab_size=64,
        max_position_embeddings=4096,
        hc_count=2,
        hc_lowrank=16,
        layer_types=["linear_attention", "full_attention"],
        ple_layer_ids=[],
        ple_embed_dim=32,
        ple_conv_kernel_size=3,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=4,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=16,
        indexer_compress_ratio=4,
        eos_token_id=1,
        rope_parameters={
            "type": "default",
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000_000,
        },
    )
    model_config = qwen4_exp.ModelConfig(
        text_config=text_config,
        vision_config=None,
        model_type="qwen4_exp",
    )
    mx.random.seed(1636)
    lm = q4_language.LanguageModel(text_config, model_config)
    lm.mtp = q4_language.Qwen4ExpMTPModule(text_config)
    lm.set_dtype(mx.bfloat16)
    mx.eval(lm.parameters())
    return q4_language, lm


def _assert_qsa_cache_bits_equal(ref_cache, cand_cache):
    assert cand_cache.offset == ref_cache.offset
    assert getattr(cand_cache, "_omlx_last_prefill_gathered", None) == getattr(
        ref_cache, "_omlx_last_prefill_gathered", None
    )
    rk, rv, rik, rip = ref_cache.state
    ck, cv, cik, cip = cand_cache.state
    assert _bits_equal(ck, rk), "Qwen4 MTP KV keys differ"
    assert _bits_equal(cv, rv), "Qwen4 MTP KV values differ"
    assert _bits_equal(cik, rik), "Qwen4 MTP indexer keys differ"
    assert _bits_equal(cip, rip), "Qwen4 MTP indexer position_ids differ"
    if ref_cache._pooled_index_keys is not None:
        assert cand_cache._pooled_index_keys is not None
        assert cand_cache._pooled_index_offset == ref_cache._pooled_index_offset
        assert _bits_equal(
            cand_cache._pooled_index_keys[:, : cand_cache._pooled_index_offset],
            ref_cache._pooled_index_keys[:, : ref_cache._pooled_index_offset],
        ), "Qwen4 MTP pooled indexer keys differ"


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize(
    "chunks,quantized",
    [
        ((8, 4), False),    # below budget (12 <= 16)
        ((12, 8), False),   # crosses budget (12 -> 20 > 16)
        ((20, 6), False),   # above budget
        ((12, 8), True),    # quantized cache crossing budget
    ],
)
def test_qwen4_mtp_prime_cache_only_bit_identical(
    monkeypatch, chunks: tuple[int, int], quantized: bool
):
    q4_language, lm = _tiny_qwen4_mtp_lm()
    mtp_layer = lm.mtp.layers[0]
    mtp_attn = mtp_layer["self_attn"]
    width = lm.args.hc_count * lm.args.hidden_size

    def _make_cache():
        if quantized:
            return [q4_language.QSAQuantizedKVCache(group_size=64, bits=4)]
        return lm.make_mtp_cache()

    mx.random.seed(41)
    pair_chunks = [
        (
            mx.random.normal((1, n, width)).astype(mx.bfloat16),
            mx.array([[(i * 7 + j + 1) % 60 for j in range(n)]], dtype=mx.int32),
        )
        for i, n in enumerate(chunks)
    ]
    decode_h = mx.random.normal((1, 1, width)).astype(mx.bfloat16)
    decode_t = mx.array([[5]], dtype=mx.int32)
    mx.eval(*(a for pair in pair_chunks for a in pair), decode_h, decode_t)

    # Reference: full mtp_forward per chunk.
    ref_cache = _make_cache()
    for h, t in pair_chunks:
        _ = lm.mtp_forward(h, t, ref_cache, logits_keep=1)
        _eval_caches(ref_cache)

    # Candidate: mtp_update_cache_only per chunk with dead ops poisoned.
    cand_cache = _make_cache()
    skipped: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(mtp_attn, "q_proj", _forbidden("q_proj", skipped))
        mp.setattr(mtp_attn, "o_proj", _forbidden("o_proj", skipped))
        mp.setitem(mtp_layer, "mlp", _forbidden("mlp", skipped))
        mp.setattr(
            lm.mtp,
            "hyper_connection_mixer",
            _forbidden("hyper_connection_mixer", skipped),
        )
        mp.setattr(lm, "lm_head", _forbidden("lm_head", skipped))
        for h, t in pair_chunks:
            assert lm.mtp_update_cache_only(h, t, cand_cache) is True
            _eval_caches(cand_cache)

    assert skipped == []
    _assert_qsa_cache_bits_equal(ref_cache[0], cand_cache[0])

    # Subsequent decode step produces bit-identical logits.
    ref_logits = lm.mtp_forward(decode_h, decode_t, ref_cache, logits_keep=1)
    cand_logits = lm.mtp_forward(decode_h, decode_t, cand_cache, logits_keep=1)
    mx.eval(ref_logits, cand_logits)
    assert _bits_equal(cand_logits, ref_logits)

    # Fail-closed on unsupported cache / batch > 1 / forwarded kwargs / multi-layer.
    batch_cache = [q4_language.BatchQSAKVCache([0, 0])]
    h2 = mx.zeros((2, 4, width), dtype=mx.bfloat16)
    t2 = mx.zeros((2, 4), dtype=mx.int32)
    assert lm.mtp_update_cache_only(h2, t2, batch_cache) is False
    assert batch_cache[0].index_offset == 0
    kw_cache = _make_cache()
    assert lm.mtp_update_cache_only(decode_h, decode_t, kw_cache, rope_deltas=mx.zeros((1, 1))) is False
    assert kw_cache[0].offset == 0
    orig_layers = lm.mtp.layers
    try:
        lm.mtp.layers = [orig_layers[0], orig_layers[0]]
        two_cache = [_make_cache()[0], _make_cache()[0]]
        assert lm.mtp_update_cache_only(decode_h, decode_t, two_cache) is False
        assert two_cache[0].offset == 0 and two_cache[1].offset == 0
    finally:
        lm.mtp.layers = orig_layers


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_glm5_next_mtp_prime_cache_only_bit_identical(monkeypatch):
    pytest.importorskip("mlx_vlm.models.deepseek_v4")
    from omlx.patches.mlx_vlm_glm5_next_compat import (
        apply_mlx_vlm_glm5_next_compat_patch,
    )
    from omlx.patches.mlx_vlm_mtp import glm5_next_vlm_runtime

    if not apply_mlx_vlm_glm5_next_compat_patch():
        pytest.importorskip("mlx_vlm.models.glm5_next")
    assert glm5_next_vlm_runtime.apply()
    from mlx_vlm.models.glm5_next import language as g5_lang
    from mlx_vlm.models.glm5_next.config import TextConfig

    cfg_dict = {
        "model_type": "glm5_next_text",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_nextn_predict_layers": 1,
        "intermediate_size": 128,
        "moe_intermediate_size": 32,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "first_k_dense_replace": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 0,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 0,
        "v_head_dim": 16,
        "kv_lora_rank": 32,
        "q_lora_rank": 32,
        "index_head_dim": 16,
        "index_n_heads": 4,
        "index_topk": 16,
        "index_kpool": 4,
        "index_kpool_compress": True,
        "index_kpool_always_select_tail": True,
        "index_share_for_mtp_iteration": True,
        "indexer_rope_interleave": True,
        "hc_mult": 4,
        "hc_eps": 1e-6,
        "hc_sinkhorn_iters": 20,
        "rms_norm_eps": 1e-5,
        "vocab_size": 128,
        "tie_word_embeddings": False,
        "swiglu_limit": 10.0,
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
        "n_group": 1,
        "topk_group": 1,
        "scoring_func": "sigmoid",
        "attention_bias": False,
        "max_position_embeddings": 1024,
        "layer_types": ["linear_attention", "deepseek_sparse_attention"],
        "mlp_layer_types": ["dense", "sparse"],
        "linear_attn_config": {
            "num_heads": 4,
            "head_dim": 16,
            "gate_lower_bound": 0.0,
            "short_conv_kernel_size": 4,
            "kda_layers": [0],
            "full_attn_layers": [1],
        },
    }
    config = TextConfig.from_dict(cfg_dict)
    mx.random.seed(53)
    set_mtp_active(True)
    try:
        lm = g5_lang.LanguageModel(config)
    finally:
        set_mtp_active(False)
    lm.set_dtype(mx.bfloat16)
    mx.eval(lm.parameters())

    # Include short (<= 8) and longer (> 8, crossing kpool=4 windows) chunks.
    pair_chunks = [
        (
            mx.random.normal((1, n, config.hidden_size)).astype(mx.bfloat16),
            mx.array([[(i * 11 + j + 1) % 120 for j in range(n)]], dtype=mx.int32),
        )
        for i, n in enumerate((3, 13))
    ]
    decode_h = mx.random.normal((1, 1, config.hidden_size)).astype(mx.bfloat16)
    decode_t = mx.array([[7]], dtype=mx.int32)
    mx.eval(*(a for pair in pair_chunks for a in pair), decode_h, decode_t)

    ref_cache = lm.make_mtp_cache()
    for h, t in pair_chunks:
        _ = lm.mtp_forward(h, t, ref_cache, logits_keep=1)
        _eval_caches(ref_cache)

    cand_cache = lm.make_mtp_cache()
    mtp_blk = lm.mtp[0].block
    attn = mtp_blk.self_attn
    skipped: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(attn, "q_a_proj", _forbidden("q_a_proj", skipped))
        mp.setattr(attn, "q_b_proj", _forbidden("q_b_proj", skipped))
        mp.setattr(attn, "o_proj", _forbidden("o_proj", skipped))
        mp.setattr(attn.indexer, "wq_b", _forbidden("indexer.wq_b", skipped))
        mp.setattr(
            attn.indexer, "weights_proj", _forbidden("indexer.weights_proj", skipped)
        )
        mp.setattr(mtp_blk, "mlp", _forbidden("mlp", skipped))
        mp.setattr(lm, "lm_head", _forbidden("lm_head", skipped))
        for h, t in pair_chunks:
            assert lm.mtp_update_cache_only(h, t, cand_cache) is True
            _eval_caches(cand_cache)

    assert skipped == []
    assert cand_cache[0].offset == ref_cache[0].offset
    assert _bits_equal(cand_cache[0].state, ref_cache[0].state)
    assert cand_cache[1].offset == ref_cache[1].offset
    assert _bits_equal(cand_cache[1].state, ref_cache[1].state)

    ref_logits = lm.mtp_forward(decode_h, decode_t, ref_cache, logits_keep=1)
    cand_logits = lm.mtp_forward(decode_h, decode_t, cand_cache, logits_keep=1)
    mx.eval(ref_logits, cand_logits)
    assert _bits_equal(cand_logits, ref_logits)

    # Fail-closed on B > 1, missing caches, forwarded kwargs, or multi-layer.
    assert (
        lm.mtp_update_cache_only(
            mx.zeros((2, 4, config.hidden_size), dtype=mx.bfloat16),
            mx.zeros((2, 4), dtype=mx.int32),
            lm.make_mtp_cache(),
        )
        is False
    )
    assert lm.mtp_update_cache_only(decode_h, decode_t, None) is False
    kw_cache = lm.make_mtp_cache()
    assert lm.mtp_update_cache_only(decode_h, decode_t, kw_cache, rope_deltas=mx.zeros((1, 1))) is False
    assert kw_cache[0].offset == 0 and kw_cache[1].offset == 0
    orig_mtp = lm.mtp
    try:
        lm.mtp = [orig_mtp[0], orig_mtp[0]]
        two_cache = lm.make_mtp_cache()
        assert lm.mtp_update_cache_only(decode_h, decode_t, two_cache) is False
        assert all(c.offset == 0 for c in two_cache)
    finally:
        lm.mtp = orig_mtp


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_qwen35_mlx_lm_mtp_prime_cache_only_bit_identical(monkeypatch):
    apply_mlx_lm_mtp_patch()
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs

    cfg = {
        "model_type": "qwen3_5",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 128,
        "linear_num_value_heads": 2,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 3,
        "full_attention_interval": 2,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-5,
        "head_dim": 32,
        "rope_theta": 1000.0,
        "partial_rotary_factor": 0.5,
        "max_position_embeddings": 256,
        "mtp_num_hidden_layers": 1,
    }
    mx.random.seed(38)
    set_mtp_active(True)
    try:
        model = TextModel(TextModelArgs.from_dict(cfg))
    finally:
        set_mtp_active(False)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    pair_chunks = [
        (
            mx.random.normal((1, n, 64)).astype(mx.bfloat16),
            mx.array([[(i * 9 + j + 1) % 120 for j in range(n)]], dtype=mx.int32),
        )
        for i, n in enumerate((7, 11))
    ]
    decode_h = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
    decode_t = mx.array([[3]], dtype=mx.int32)
    mx.eval(*(a for pair in pair_chunks for a in pair), decode_h, decode_t)

    ref_cache = model.make_mtp_cache()
    for h, t in pair_chunks:
        _ = model.mtp_forward(h, t, ref_cache, logits_keep=1)
        _eval_caches(ref_cache)

    cand_cache = model.make_mtp_cache()
    layer = model.mtp.layers[0]
    skipped: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(layer.self_attn, "q_proj", _forbidden("q_proj", skipped))
        mp.setattr(layer.self_attn, "o_proj", _forbidden("o_proj", skipped))
        mp.setattr(layer, "mlp", _forbidden("mlp", skipped))
        mp.setattr(model, "lm_head", _forbidden("lm_head", skipped))
        for h, t in pair_chunks:
            assert model.mtp_update_cache_only(h, t, cand_cache) is True
            _eval_caches(cand_cache)

    assert skipped == []
    assert cand_cache[0].offset == ref_cache[0].offset
    assert _bits_equal(cand_cache[0].state, ref_cache[0].state)

    ref_logits = model.mtp_forward(decode_h, decode_t, ref_cache, logits_keep=1)
    cand_logits = model.mtp_forward(decode_h, decode_t, cand_cache, logits_keep=1)
    mx.eval(ref_logits, cand_logits)
    assert _bits_equal(cand_logits, ref_logits)

    # Fail-closed on BatchKVCache / B > 1 / forwarded kwargs / multi-layer.
    batch_c = [BatchKVCache.merge([KVCache(), KVCache()])]
    assert (
        model.mtp_update_cache_only(
            mx.zeros((2, 4, 64), dtype=mx.bfloat16),
            mx.zeros((2, 4), dtype=mx.int32),
            batch_c,
        )
        is False
    )
    kw_cache = model.make_mtp_cache()
    assert model.mtp_update_cache_only(decode_h, decode_t, kw_cache, rope_deltas=mx.zeros((1, 1))) is False
    assert kw_cache[0].offset == 0
    orig_layers = model.mtp.layers
    try:
        model.mtp.layers = [orig_layers[0], orig_layers[0]]
        two_cache = [KVCache(), KVCache()]
        assert model.mtp_update_cache_only(decode_h, decode_t, two_cache) is False
        assert two_cache[0].offset == 0 and two_cache[1].offset == 0
    finally:
        model.mtp.layers = orig_layers


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("moe", [False, True])
def test_qwen35_vlm_mtp_prime_cache_only_bit_identical(monkeypatch, moe: bool):
    from omlx.patches import mlx_vlm_mtp

    if moe:
        pytest.importorskip("mlx_vlm.models.qwen3_5_moe.language")
        from omlx.patches.mlx_vlm_mtp import qwen35_moe_vlm_runtime

        assert qwen35_moe_vlm_runtime.apply()
        lang = importlib.import_module("mlx_vlm.models.qwen3_5_moe.language")
        cfg_kwargs = dict(
            model_type="qwen3_5_moe_text",
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            linear_num_value_heads=2,
            linear_num_key_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=3,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            vocab_size=128,
            tie_word_embeddings=False,
            rms_norm_eps=1e-5,
            full_attention_interval=2,
            max_position_embeddings=256,
            mtp_num_hidden_layers=1,
            rope_parameters={
                "type": "default",
                "mrope_interleaved": True,
                "mrope_section": [2, 3, 3],
                "partial_rotary_factor": 0.5,
                "rope_theta": 1000.0,
            },
        )
    else:
        pytest.importorskip("mlx_vlm.models.qwen3_5.language")
        from omlx.patches.mlx_vlm_mtp import qwen35_vlm_runtime

        assert qwen35_vlm_runtime.apply()
        lang = importlib.import_module("mlx_vlm.models.qwen3_5.language")
        cfg_kwargs = dict(
            model_type="qwen3_5_text",
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            linear_num_value_heads=2,
            linear_num_key_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=3,
            vocab_size=128,
            tie_word_embeddings=False,
            rms_norm_eps=1e-5,
            full_attention_interval=2,
            max_position_embeddings=256,
            mtp_num_hidden_layers=1,
            rope_parameters={
                "type": "default",
                "mrope_interleaved": True,
                "mrope_section": [2, 3, 3],
                "partial_rotary_factor": 0.5,
                "rope_theta": 1000.0,
            },
        )

    text_cfg = lang.TextConfig.from_dict(cfg_kwargs)
    mx.random.seed(381 if moe else 380)
    prev_attach = mlx_vlm_mtp.is_mtp_attach_enabled()
    mlx_vlm_mtp.set_mtp_attach_enabled(True)
    set_mtp_active(True)
    try:
        lm = lang.LanguageModel(text_cfg)
    finally:
        set_mtp_active(False)
        mlx_vlm_mtp.set_mtp_attach_enabled(prev_attach)
    lm.set_dtype(mx.bfloat16)
    mx.eval(lm.parameters())

    pair_chunks = [
        (
            mx.random.normal((1, n, 64)).astype(mx.bfloat16),
            mx.array([[(i * 5 + j + 1) % 120 for j in range(n)]], dtype=mx.int32),
        )
        for i, n in enumerate((6, 10))
    ]
    decode_h = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
    decode_t = mx.array([[4]], dtype=mx.int32)
    mx.eval(*(a for pair in pair_chunks for a in pair), decode_h, decode_t)

    ref_cache = lm.make_mtp_cache()
    for h, t in pair_chunks:
        _ = lm.mtp_forward(h, t, ref_cache, logits_keep=1)
        _eval_caches(ref_cache)

    cand_cache = lm.make_mtp_cache()
    layer = lm.mtp.layers[0]
    skipped: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(layer.self_attn, "q_proj", _forbidden("q_proj", skipped))
        mp.setattr(layer.self_attn, "o_proj", _forbidden("o_proj", skipped))
        mp.setattr(layer, "mlp", _forbidden("mlp", skipped))
        mp.setattr(lm, "lm_head", _forbidden("lm_head", skipped))
        for h, t in pair_chunks:
            assert lm.mtp_update_cache_only(h, t, cand_cache) is True
            _eval_caches(cand_cache)

    assert skipped == []
    assert cand_cache[0].offset == ref_cache[0].offset
    assert _bits_equal(cand_cache[0].state, ref_cache[0].state)

    ref_logits = lm.mtp_forward(decode_h, decode_t, ref_cache, logits_keep=1)
    cand_logits = lm.mtp_forward(decode_h, decode_t, cand_cache, logits_keep=1)
    mx.eval(ref_logits, cand_logits)
    assert _bits_equal(cand_logits, ref_logits)

    kw_cache = lm.make_mtp_cache()
    assert lm.mtp_update_cache_only(decode_h, decode_t, kw_cache, rope_deltas=mx.zeros((1, 1))) is False
    assert kw_cache[0].offset == 0


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_glm_moe_dsa_mtp_prime_cache_only_bit_identical(monkeypatch):
    from test_glm_moe_dsa_patch import _glm_generate_patch_installed

    from omlx.patches.glm_moe_dsa import apply_glm_moe_dsa_patch

    with _glm_generate_patch_installed():
        apply_glm_moe_dsa_patch()
    apply_mlx_lm_mtp_patch()
    glm = sys.modules["mlx_lm.models.glm_moe_dsa"]

    cfg = dict(
        model_type="glm_moe_dsa",
        vocab_size=128,
        hidden_size=64,
        index_head_dim=32,
        index_n_heads=4,
        index_topk=16,
        intermediate_size=96,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=4,
        routed_scaling_factor=1.0,
        kv_lora_rank=32,
        q_lora_rank=48,
        qk_rope_head_dim=16,
        v_head_dim=32,
        qk_nope_head_dim=24,
        topk_method="noaux_tc",
        scoring_func="sigmoid",
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        num_experts_per_tok=2,
        moe_layer_freq=1,
        first_k_dense_replace=1,
        max_position_embeddings=512,
        rms_norm_eps=1e-5,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        attention_bias=False,
        index_topk_freq=1,
        index_skip_topk_offset=0,
        indexer_types=["full", "full"],
        num_nextn_predict_layers=1,
    )
    mx.random.seed(52)
    set_mtp_active(True)
    try:
        model = glm.Model(glm.ModelArgs.from_dict(cfg))
    finally:
        set_mtp_active(False)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    pair_chunks = [
        (
            mx.random.normal((1, n, 64)).astype(mx.bfloat16),
            mx.array([[(i * 7 + j + 1) % 120 for j in range(n)]], dtype=mx.int32),
        )
        for i, n in enumerate((6, 12))
    ]
    decode_h = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
    decode_t = mx.array([[9]], dtype=mx.int32)
    mx.eval(*(a for pair in pair_chunks for a in pair), decode_h, decode_t)

    ref_cache = model.make_mtp_cache()
    for h, t in pair_chunks:
        _ = model.mtp_forward(h, t, ref_cache, logits_keep=1)
        _eval_caches(ref_cache)

    cand_cache = model.make_mtp_cache()
    blk = model.mtp[0].block
    attn = blk.self_attn
    skipped: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(attn, "q_a_proj", _forbidden("q_a_proj", skipped))
        mp.setattr(attn, "q_b_proj", _forbidden("q_b_proj", skipped))
        mp.setattr(attn, "o_proj", _forbidden("o_proj", skipped))
        if attn.indexer is not None:
            mp.setattr(attn.indexer, "wq_b", _forbidden("indexer.wq_b", skipped))
            if attn.indexer.weights_proj is not None:
                mp.setattr(
                    attn.indexer,
                    "weights_proj",
                    _forbidden("indexer.weights_proj", skipped),
                )
        mp.setattr(blk, "mlp", _forbidden("mlp", skipped))
        mp.setattr(model, "lm_head", _forbidden("lm_head", skipped))
        for h, t in pair_chunks:
            assert model.mtp_update_cache_only(h, t, cand_cache) is True
            _eval_caches(cand_cache)

    assert skipped == []
    for rc, cc in zip(ref_cache, cand_cache):
        assert cc.offset == rc.offset
        assert _bits_equal(cc.state, rc.state)

    ref_logits = model.mtp_forward(decode_h, decode_t, ref_cache, logits_keep=1)
    cand_logits = model.mtp_forward(decode_h, decode_t, cand_cache, logits_keep=1)
    mx.eval(ref_logits, cand_logits)
    assert _bits_equal(cand_logits, ref_logits)

    kw_cache = model.make_mtp_cache()
    assert model.mtp_update_cache_only(decode_h, decode_t, kw_cache, rope_deltas=mx.zeros((1, 1))) is False
    assert all(c.offset == 0 for c in kw_cache)


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize(
    "mtp_compress_ratio,expected_cls_name,chunks",
    [
        (0, "LocalAttention", (6, 12)),
        (128, "CompressedAttention", (64, 70)),
        (4, "SparseCompressedAttention", (20, 20)),
    ],
)
def test_deepseek_v4_mtp_prime_cache_only_bit_identical(
    monkeypatch,
    mtp_compress_ratio: int,
    expected_cls_name: str,
    chunks: tuple[int, int],
):
    from omlx.patches.deepseek_v4 import apply_deepseek_v4_patch

    apply_deepseek_v4_patch()
    apply_mlx_lm_mtp_patch()
    dsv4 = sys.modules["mlx_lm.models.deepseek_v4"]

    # v4_attention_factory: 0 -> LocalAttention, 128 -> CompressedAttention,
    # other non-zero -> SparseCompressedAttention.
    cfg = dict(
        model_type="deepseek_v4",
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        n_shared_experts=1,
        n_routed_experts=4,
        routed_scaling_factor=1.0,
        q_lora_rank=32,
        qk_rope_head_dim=16,
        num_experts_per_tok=2,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        head_dim=32,
        compress_ratios=[0, 4, mtp_compress_ratio],
        hc_mult=2,
        hc_sinkhorn_iters=5,
        num_hash_layers=0,
        sliding_window=32,
        o_groups=2,
        o_lora_rank=32,
        index_n_heads=4,
        index_head_dim=16,
        index_topk=8,
        num_nextn_predict_layers=1,
    )
    mx.random.seed(410 + mtp_compress_ratio)
    args = dsv4.ModelArgs.from_dict(cfg)
    # Non-DSpark ModelArgs.from_dict truncates compress_ratios to num_hidden_layers
    # and pads MTP layers with 0; override the MTP entry so all three attention
    # classes (LocalAttention, CompressedAttention, SparseCompressedAttention) run.
    args.compress_ratios = [0, 4, mtp_compress_ratio]
    set_mtp_active(True)
    try:
        model = dsv4.Model(args)
    finally:
        set_mtp_active(False)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    blk = model.mtp[0].block
    attn = blk.attn
    assert type(attn).__name__ == expected_cls_name

    pair_chunks = [
        (
            mx.random.normal((1, n, 2, 64)).astype(mx.bfloat16),
            mx.array([[(i * 7 + j + 1) % 120 for j in range(n)]], dtype=mx.int32),
        )
        for i, n in enumerate(chunks)
    ]
    decode_h = mx.random.normal((1, 1, 2, 64)).astype(mx.bfloat16)
    decode_t = mx.array([[5]], dtype=mx.int32)
    mx.eval(*(a for pair in pair_chunks for a in pair), decode_h, decode_t)

    ref_cache = model.make_mtp_cache()
    for h, t in pair_chunks:
        _ = model.mtp_forward(h, t, ref_cache, logits_keep=1)
        _eval_caches(ref_cache)

    cand_cache = model.make_mtp_cache()
    skipped: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(attn, "wq_a", _forbidden("wq_a", skipped))
        mp.setattr(attn, "wq_b", _forbidden("wq_b", skipped))
        if hasattr(attn, "indexer"):
            mp.setattr(attn.indexer, "wq_b", _forbidden("indexer.wq_b", skipped))
            mp.setattr(
                attn.indexer,
                "weights_proj",
                _forbidden("indexer.weights_proj", skipped),
            )
        mp.setattr(blk, "ffn", _forbidden("ffn", skipped))
        mp.setattr(model.mtp[0], "hc_head", _forbidden("hc_head", skipped))
        mp.setattr(model, "lm_head", _forbidden("lm_head", skipped))
        for h, t in pair_chunks:
            assert model.mtp_update_cache_only(h, t, cand_cache) is True
            _eval_caches(cand_cache)

    assert skipped == []
    # CacheList.state includes non-array metadata (sub-cache class-name strings);
    # walk .caches and compare only mx.array state fields + sub-cache types/offsets.
    _assert_cache_arrays_bit_equal(cand_cache[0], ref_cache[0])

    ref_logits = model.mtp_forward(decode_h, decode_t, ref_cache, logits_keep=1)
    cand_logits = model.mtp_forward(decode_h, decode_t, cand_cache, logits_keep=1)
    mx.eval(ref_logits, cand_logits)
    assert _bits_equal(cand_logits, ref_logits)

    # DSpark mode and forwarded kwargs refuse mtp_update_cache_only cleanly.
    kw_cache = model.make_mtp_cache()
    assert model.mtp_update_cache_only(decode_h, decode_t, kw_cache, rope_deltas=mx.zeros((1, 1))) is False
    anchor = kw_cache[0][0] if hasattr(kw_cache[0], "caches") else kw_cache[0]
    assert anchor.offset == 0
    monkeypatch.setattr(model, "_omlx_dspark_decode_enabled", True)
    assert model.mtp_update_cache_only(decode_h, decode_t, cand_cache) is False
