# SPDX-License-Identifier: Apache-2.0
"""Regression tests for eager prefill waste fixes (#1515).

Covers:
1. Deferring ``x_tok[row_map]`` across ``fused_gate_up_activation`` and every
   row-mapped MoE caller when the fused kernel reads ``x_tok`` in place.
2. Deferring ``mx.minimum(complete_counts, block_budget)`` in ``qsa_fast``
   below the NAX/native sparse GQA early returns.
3. Skipping discarded final-layer attention, O-projection, MoE, and
   hyper-connection work on Qwen4 ``skip_logits=True`` prefill chunks while
   preserving 0-ULP bit-identical KV/indexer caches (plain + quantized,
   gathered + forced generic, below/crossing/above budget) and follow-on logits.
"""

from __future__ import annotations

import importlib
import types

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches import m5_gather_qmm
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
from omlx.patches import qwen35_moe_gate_up, qwen35_moe_weighted_sum
from omlx.patches.deepseek_v4 import switch_layers as ds4_switch
from omlx.patches.glm_moe_dsa import switch_layers as glm_switch
from omlx.patches.inkling2 import model as inkling2_model
from omlx.patches.mistral_large5 import moe as mistral5_moe

compat.apply_mlx_vlm_qwen4_exp_compat_patch()
q4_language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
q4_qsa_fast = importlib.import_module("mlx_vlm.models.qwen4_exp.qsa_fast")
qwen4_exp = importlib.import_module("mlx_vlm.models.qwen4_exp")


class _FakeQuantSwitchProj(dict):
    """Minimal QuantizedSwitchLinear-like mapping for fused_gate_up_activation."""

    def __init__(
        self,
        e: int = 4,
        n: int = 128,
        k: int = 64,
        *,
        bits: int = 4,
        group_size: int = 64,
        mode: str = "affine",
    ):
        super().__init__()
        self.bits = bits
        self.group_size = group_size
        self.mode = mode
        self["weight"] = mx.zeros((e, n, k // 8), dtype=mx.uint32)
        self["scales"] = mx.ones((e, n, k // group_size), dtype=mx.bfloat16)
        self["biases"] = mx.zeros((e, n, k // group_size), dtype=mx.bfloat16)


def _iter_arrays(obj):
    if isinstance(obj, mx.array):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from _iter_arrays(item)


def _bits_equal(a, b) -> bool:
    if isinstance(a, tuple) or isinstance(b, tuple):
        assert isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b)
        return all(_bits_equal(x, y) for x, y in zip(a, b))
    assert a.shape == b.shape, f"shape mismatch: {a.shape} vs {b.shape}"
    assert a.dtype == b.dtype, f"dtype mismatch: {a.dtype} vs {b.dtype}"
    if a.dtype in (mx.bfloat16, mx.float16):
        return bool(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item())
    if a.dtype == mx.float32:
        return bool(mx.array_equal(a.view(mx.uint32), b.view(mx.uint32)).item())
    return bool(mx.array_equal(a, b).item())


def _enable_m5_reroute(monkeypatch):
    def _dummy_gather_qmm(*args, **kwargs):
        raise AssertionError("mx.gather_qmm should not be called")

    _dummy_gather_qmm._omlx_m5_reroute = True
    monkeypatch.setattr(mx, "gather_qmm", _dummy_gather_qmm)
    monkeypatch.setattr(m5_gather_qmm, "_on_nax_host", lambda: True)


def test_fused_gate_up_activation_defers_row_gather(monkeypatch):
    _enable_m5_reroute(monkeypatch)
    swiglu = ds4_switch.SwiGLU()
    proj = _FakeQuantSwitchProj(e=4, n=128, k=64)
    x_tok = mx.ones((8, 1, 64), dtype=mx.bfloat16)
    row_map = mx.arange(32, dtype=mx.uint32) % 8
    idx = mx.zeros((32,), dtype=mx.uint32)

    seen_calls = []
    expected = mx.full((32, 1, 64), 3.0, dtype=mx.bfloat16)

    def _spy_swiglu(x, w, scales, biases, indices, **kwargs):
        seen_calls.append((x.shape, kwargs.get("row_map") is not None))
        if kwargs.get("row_map") is not None:
            return expected
        raise AssertionError("unmapped fallback should not run when row_map hit")

    monkeypatch.setattr(m5_gather_qmm._nax, "sorted_gather_qmm_swiglu", _spy_swiglu)

    # 1. Row-mapped hit with x=None never gathers x_tok[row_map].
    out = m5_gather_qmm.fused_gate_up_activation(
        proj, None, idx, swiglu, token_rows=(x_tok, row_map)
    )
    assert out is expected
    assert seen_calls == [((8, 1, 64), True)]

    # 2. Unsupported weight layout returns None without gathering x_tok[row_map]
    #    for a guaranteed-to-fail unmapped call.
    seen_calls.clear()
    bad_proj = _FakeQuantSwitchProj(e=4, n=96, k=64)  # N % 64 != 0

    def _spy_none(x, w, scales, biases, indices, **kwargs):
        seen_calls.append((x.shape, kwargs.get("row_map") is not None))
        return None

    monkeypatch.setattr(m5_gather_qmm._nax, "sorted_gather_qmm_swiglu", _spy_none)
    out2 = m5_gather_qmm.fused_gate_up_activation(
        bad_proj, None, idx, swiglu, token_rows=(x_tok, row_map)
    )
    assert out2 is None
    assert seen_calls == [((8, 1, 64), True)]

    # 3. Non-uint32 row_map declines row-mapped path and falls back to x_tok[row_map].
    seen_calls.clear()

    def _spy_unmapped_hit(x, w, scales, biases, indices, **kwargs):
        seen_calls.append((x.shape, kwargs.get("row_map") is not None))
        return None if kwargs.get("row_map") is not None else expected

    monkeypatch.setattr(m5_gather_qmm._nax, "sorted_gather_qmm_swiglu", _spy_unmapped_hit)
    out3 = m5_gather_qmm.fused_gate_up_activation(
        proj, None, idx, swiglu, token_rows=(x_tok, row_map.astype(mx.int32))
    )
    assert out3 is expected
    assert seen_calls == [((8, 1, 64), True), ((32, 1, 64), False)]


def test_moe_callers_pass_none_instead_of_eager_row_gather(monkeypatch):
    """Every row-mapped MoE caller passes x=None and avoids eager x_tok[row_map]."""
    captured_x_args = []

    def _spy_fused(proj, x, indices, activation, token_rows=None, min_rows_per_expert=4):
        captured_x_args.append((x is None, token_rows is not None))
        return mx.ones((int(indices.size), 1, 16), dtype=mx.bfloat16)

    # A. m5_gather_qmm.nax_sorted_switch
    monkeypatch.setattr(m5_gather_qmm, "fused_gate_up_activation", _spy_fused)
    monkeypatch.setattr(
        m5_gather_qmm._nax,
        "sorted_gather_qmm",
        lambda x_act, *a, **kw: x_act,
    )
    sw = {
        "gate_up_proj": _FakeQuantSwitchProj(e=4, n=64, k=32),
        "down_proj": _FakeQuantSwitchProj(e=4, n=32, k=32),
    }

    class _SwitchObj(dict):
        activation = staticmethod(nn.silu)

    sw_obj = _SwitchObj(sw)
    x_tok = mx.ones((8, 1, 32), dtype=mx.bfloat16)
    row_map = mx.arange(16, dtype=mx.uint32) % 8
    idx = mx.zeros((16,), dtype=mx.uint32)
    out = m5_gather_qmm.nax_sorted_switch(sw_obj, x_tok, row_map, idx)
    assert out is not None
    assert captured_x_args == [(True, True)]

    # B. qwen35_moe_weighted_sum._native_switch_weighted_sum
    captured_x_args.clear()
    monkeypatch.setattr(qwen35_moe_weighted_sum, "fused_gate_up_activation", _spy_fused)
    monkeypatch.setattr(qwen35_moe_weighted_sum, "try_routed_a8", lambda *a, **kw: None)

    class _FakeSwitchMLP:
        training = False
        gate_up_proj = object()
        activation = staticmethod(nn.silu)

        def get(self, name):
            return None

        def down_proj(self, x_act, indices, sorted_indices=True):
            assert sorted_indices
            return x_act

    x = mx.ones((1, 8, 32), dtype=mx.bfloat16)
    inds = mx.zeros((1, 8, 2), dtype=mx.uint32)
    scores = mx.full((1, 8, 2), 0.5, dtype=mx.float32)
    out = qwen35_moe_weighted_sum._native_switch_weighted_sum(
        _FakeSwitchMLP(),
        x,
        inds,
        scores,
        lambda xs, inv, sc: xs,
    )
    assert out.shape == (16, 1, 16)
    assert captured_x_args == [(True, True)]

    # C. qwen35_moe_gate_up._make_patched_call
    captured_x_args.clear()
    monkeypatch.setattr(qwen35_moe_gate_up, "fused_gate_up_activation", _spy_fused)
    monkeypatch.setattr(qwen35_moe_gate_up, "try_routed_a8", lambda *a, **kw: None)
    patched = qwen35_moe_gate_up._make_patched_call(lambda self, x, idx: None)
    big_x = mx.ones((1, 32, 32), dtype=mx.bfloat16)
    big_inds = mx.zeros((1, 32, 2), dtype=mx.uint32)
    out = patched(_FakeSwitchMLP(), big_x, big_inds)
    assert out.shape == (1, 32, 2, 16)
    assert captured_x_args == [(True, True)]

    # D. glm_moe_dsa.switch_layers.SwitchGLU
    captured_x_args.clear()
    monkeypatch.setattr(glm_switch, "fused_gate_up_activation", _spy_fused)
    glm_mod = types.SimpleNamespace(
        training=False,
        inverse_scatter=False,
        gate_up_proj=object(),
        activation=nn.silu,
        down_proj=lambda x_act, idx, sorted_indices=True: x_act,
    )
    out = glm_switch.SwitchGLU.__call__(glm_mod, big_x, big_inds)
    assert out.shape == (1, 32, 2, 16)
    assert captured_x_args == [(True, True)]

    # E. deepseek_v4.switch_layers.SwitchGLU
    captured_x_args.clear()
    monkeypatch.setattr(ds4_switch, "fused_gate_up_activation", _spy_fused)
    qsl = ds4_switch.QuantizedSwitchLinear(
        32, 32, 4, bias=False, group_size=32, bits=4
    )
    ds4_mod = types.SimpleNamespace(
        training=False,
        gate_up_proj=qsl,
        down_proj=lambda x_act, idx, sorted_indices=True, block_plan=None: x_act,
        activation=nn.silu,
        projections=lambda: (qsl, qsl),
    )
    monkeypatch.setattr(qsl, "_native_block_kind", lambda *a, **kw: None)
    out = ds4_switch.SwitchGLU.__call__(ds4_mod, big_x, big_inds)
    assert out.shape == (1, 32, 2, 16)
    assert captured_x_args == [(True, True)]

    # F. mistral_large5.moe.SwitchClampedReLU2MLP
    m5_calls = []

    def _spy_sorted_rows(x_tok, row_map, *a, **kw):
        m5_calls.append(x_tok.shape)
        return mx.ones((int(row_map.shape[0]), 1, 16), dtype=mx.bfloat16)

    monkeypatch.setattr(mistral5_moe, "sorted_gather_qmm_rows", _spy_sorted_rows)
    monkeypatch.setattr(mistral5_moe, "_can_fuse_relu2", lambda *a, **kw: False)
    monkeypatch.setattr(mistral5_moe, "_sort_experts", lambda idx: True)
    q1 = mistral5_moe.QuantizedSwitchLinear(
        32, 16, 4, bias=False, group_size=32, bits=4
    )
    m5_mod = types.SimpleNamespace(
        training=False,
        w1=q1,
        w2=lambda h, idx, sorted_indices=True: h,
        clamp_scale=7.0,
    )
    out = mistral5_moe.SwitchClampedReLU2MLP.__call__(m5_mod, big_x, big_inds)
    assert out.shape == (1, 32, 2, 16)
    assert m5_calls == [(32, 1, 32)]

    # G. inkling2.model.ExpertProj with x=None and token_rows
    ink_calls = []

    def _spy_ink_rows(x_tok, row_map, *a, **kw):
        ink_calls.append(x_tok.shape)
        return mx.ones((int(row_map.shape[0]), 1, 16), dtype=mx.bfloat16)

    monkeypatch.setattr(inkling2_model, "sorted_gather_qmm_rows", _spy_ink_rows)
    ep = inkling2_model.ExpertProj(
        4, 16, 32, {"bits": 4, "group_size": 32, "mode": "affine"}
    )
    out = ep(None, idx, True, token_rows=(x_tok, row_map))
    assert out.shape == (16, 1, 16)
    assert ink_calls == [(8, 1, 32)]


def test_qsa_fast_skips_dead_minimum_on_nax_path(monkeypatch):
    """When _nax_sparse_gqa_attention succeeds, mx.minimum must not be called."""
    ratio = 4
    budget = 16
    length = 8
    past_len = 24
    total_len = past_len + length
    q = mx.zeros((1, 4, length, 32), dtype=mx.bfloat16)
    k = mx.zeros((1, 2, total_len, 32), dtype=mx.bfloat16)
    v = mx.zeros_like(k)
    iq = mx.zeros((1, length, 2, 16), dtype=mx.bfloat16)
    ik = mx.zeros((1, total_len, 16), dtype=mx.bfloat16)
    ipos = mx.arange(total_len, dtype=mx.int32)[None]
    pooled = mx.zeros((1, total_len // ratio, 16), dtype=mx.bfloat16)

    nax_calls = []

    def _fake_nax(q_chunk, *a, **kw):
        nax_calls.append(q_chunk.shape)
        return mx.zeros(
            (1, q_chunk.shape[2], q_chunk.shape[1], q_chunk.shape[3]),
            dtype=q_chunk.dtype,
        )

    monkeypatch.setattr(q4_qsa_fast, "_nax_sparse_gqa_attention", _fake_nax)

    orig_minimum = mx.minimum
    min_calls = []

    def _spy_minimum(*args, **kwargs):
        min_calls.append(args)
        return orig_minimum(*args, **kwargs)

    monkeypatch.setattr(mx, "minimum", _spy_minimum)

    out = q4_qsa_fast.contiguous_causal_gathered_qsa(
        q,
        k,
        v,
        iq,
        ik,
        ipos,
        num_query_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        indexer_head_dim=16,
        compress_ratio=ratio,
        token_budget=budget,
        index_key_norm=lambda x: x,
        apply_index_rope=lambda x, p: x,
        pooled_index_keys=pooled,
    )
    mx.eval(out)
    assert len(nax_calls) >= 1
    assert min_calls == [], f"dead mx.minimum was still invoked {len(min_calls)} time(s)"


def _tiny_qwen4_language_model():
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
    mx.random.seed(1515)
    lm = q4_language.LanguageModel(text_config, model_config)
    lm.set_dtype(mx.bfloat16)
    mx.eval(lm.parameters())
    return lm


def _make_cache(lm, *, quantized: bool):
    caches = lm.make_cache()
    if quantized:
        caches[-1] = q4_language.QSAQuantizedKVCache(group_size=64, bits=4)
    return caches


def _assert_qsa_cache_bits_equal(ref_cache, cand_cache):
    assert cand_cache.offset == ref_cache.offset
    assert getattr(cand_cache, "_omlx_last_prefill_gathered", None) == getattr(
        ref_cache, "_omlx_last_prefill_gathered", None
    )
    rk, rv, rik, rip = ref_cache.state
    ck, cv, cik, cip = cand_cache.state
    assert _bits_equal(ck, rk), "KV keys differ"
    assert _bits_equal(cv, rv), "KV values differ"
    assert _bits_equal(cik, rik), "indexer keys differ"
    assert _bits_equal(cip, rip), "indexer position_ids differ"
    if ref_cache._pooled_index_keys is not None:
        assert cand_cache._pooled_index_keys is not None
        assert cand_cache._pooled_index_offset == ref_cache._pooled_index_offset
        assert _bits_equal(
            cand_cache._pooled_index_keys[:, : cand_cache._pooled_index_offset],
            ref_cache._pooled_index_keys[:, : ref_cache._pooled_index_offset],
        ), "pooled indexer keys differ"


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize(
    "chunk1_len,chunk2_len,quantized,force_generic",
    [
        (8, 4, False, False),    # plain cache, below budget (gathered=False)
        (12, 8, False, False),   # plain cache, chunk 2 crosses budget (12 -> 20 > 16)
        (24, 6, False, False),   # plain cache, above budget (gathered=True)
        (24, 6, False, True),    # plain cache, forced generic above budget (prep_qk path)
        (12, 8, True, False),    # quantized cache, chunk 2 crosses budget
        (24, 6, True, False),    # quantized cache, above budget (gathered=True)
    ],
)
def test_qwen4_last_layer_skip_logits_cache_bit_identical(
    monkeypatch,
    chunk1_len: int,
    chunk2_len: int,
    quantized: bool,
    force_generic: bool,
):
    """skip_logits=True skips final-layer attention/O/MoE/mixer with 0-ULP cache & logit parity."""
    lm = _tiny_qwen4_language_model()
    last_layer = lm.model.layers[-1]
    last_attn = last_layer["self_attn"]
    if force_generic:
        monkeypatch.setattr(
            last_attn, "_gathered_text_prefill_eligible", lambda *a, **kw: False
        )
    tokens1 = mx.array([list(range(1, chunk1_len + 1))], dtype=mx.int32)
    tokens2 = mx.array([list(range(10, 10 + chunk2_len))], dtype=mx.int32)

    # Reference: full forward on chunk 1.
    ref_cache = _make_cache(lm, quantized=quantized)
    ref_out1 = lm(tokens1, cache=ref_cache, skip_logits=False)
    mx.eval(
        ref_out1.logits,
        *(a for c in ref_cache for a in _iter_arrays(c.state)),
    )

    # Candidate: skip_logits=True on chunk 1, then normal chunk 2.
    cand_cache = _make_cache(lm, quantized=quantized)
    skipped_calls = []

    def _forbidden(name):
        def _boom(*args, **kwargs):
            skipped_calls.append(name)
            raise AssertionError(f"{name} must not run during skip_logits=True chunk")

        return _boom

    with monkeypatch.context() as mp:
        mp.setattr(last_attn, "q_proj", _forbidden("q_proj"))
        mp.setattr(last_attn, "o_proj", _forbidden("o_proj"))
        mp.setitem(last_layer, "mlp", _forbidden("mlp"))
        mp.setattr(
            lm.model, "hyper_connection_mixer", _forbidden("hyper_connection_mixer")
        )
        cand_out1 = lm(tokens1, cache=cand_cache, skip_logits=True)
        assert cand_out1.logits is None
        mx.eval(*(a for c in cand_cache for a in _iter_arrays(c.state)))

    assert skipped_calls == []
    _assert_qsa_cache_bits_equal(ref_cache[-1], cand_cache[-1])

    ref_out2 = lm(tokens2, cache=ref_cache, skip_logits=False)
    cand_out2 = lm(tokens2, cache=cand_cache, skip_logits=False)
    mx.eval(ref_out2.logits, cand_out2.logits)
    assert _bits_equal(cand_out2.logits, ref_out2.logits)


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_qwen4_skip_logits_safety_gates_and_batch_fallback():
    """return_hidden / capture_layer_ids / BatchQSAKVCache keep the full last-layer path."""
    lm = _tiny_qwen4_language_model()
    tokens = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)

    # 1. return_hidden=True with skip_logits=True still produces hidden states.
    cache_h = lm.make_cache()
    out_h = lm(tokens, cache=cache_h, skip_logits=True, return_hidden=True)
    assert out_h.logits is None
    assert out_h.hidden_states is not None and len(out_h.hidden_states) >= 1
    mx.eval(out_h.hidden_states[0])

    # 2. capture_layer_ids=[1] with skip_logits=True still captures layer 1.
    cache_c = lm.make_cache()
    out_c = lm(tokens, cache=cache_c, skip_logits=True, capture_layer_ids=[1])
    assert out_c.logits is None
    assert out_c.hidden_states is not None and len(out_c.hidden_states) == 1
    mx.eval(out_c.hidden_states[0])

    # 3. Unsupported cache type returns False cleanly without mutating cache.
    batch_cache = q4_language.BatchQSAKVCache([0, 0])
    x2 = mx.zeros((2, 4, lm.args.hidden_size), dtype=mx.bfloat16)
    attn = lm.model.layers[-1]["self_attn"]
    assert hasattr(attn, "update_cache_only")
    assert not attn.update_cache_only(x2, cache=batch_cache)
    assert batch_cache.index_offset == 0
