# SPDX-License-Identifier: Apache-2.0
"""Zero-ext port parity, edge-case, negative-contract, and routing tests for
``omlx.custom_kernels.attention.fast.packed_sparse_attention``."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from omlx.custom_kernels.attention import fast as attention_fast
from omlx.patches.deepseek_v41.kernels import packed_sparse_attention as ref_packed_attention
from omlx.patches.deepseek_v41.quantization import pack_activation

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="Metal GPU required"
)


@pytest.fixture()
def zero_ext(monkeypatch):
    monkeypatch.setattr(attention_fast, "_ext", None)
    assert attention_fast.has_symbol("packed_sparse_attention") is False
    assert attention_fast.has_kernel("packed_sparse_attention") is True


def _make_inputs(
    seed: int,
    *,
    batch: int = 1,
    q_len: int = 16,
    start: int = 0,
    pooled_count: int = 0,
    topk_count: int = 0,
    local_window: int = 128,
    transposed_q: bool = True,
):
    rng = np.random.default_rng(seed)
    if transposed_q:
        q = mx.array(rng.standard_normal((batch, q_len, 64, 512)).astype(np.float32)).astype(
            mx.bfloat16
        ).transpose(0, 2, 1, 3)
    else:
        q = mx.array(rng.standard_normal((batch, 64, q_len, 512)).astype(np.float32)).astype(
            mx.bfloat16
        )
    old = min(start, local_window)
    local_raw = mx.array(rng.standard_normal((batch, old + q_len, 512)).astype(np.float32))
    local_kv = pack_activation(local_raw)[:, None]
    if pooled_count:
        pooled_raw = mx.array(rng.standard_normal((batch, pooled_count, 512)).astype(np.float32))
        pooled = pack_activation(pooled_raw, 4, 16, True)
    else:
        pooled = mx.zeros((batch, 0, 288), dtype=mx.uint8)
    if topk_count:
        picks = rng.integers(
            0, max(pooled_count + 2, 2), size=(batch, 1, q_len, topk_count), dtype=np.uint32
        )
        topk = mx.array(picks)
    else:
        topk = mx.zeros((batch, 1, q_len, 0), dtype=mx.uint32)
    sinks = mx.array(rng.uniform(-4.0, 4.0, size=(64,)).astype(np.float32))
    return q, local_kv, pooled, topk, sinks


@pytest.mark.parametrize(
    "q_len,start,pooled_count,topk_count",
    [
        # Staged (qL <= 8) with tiny topk (< 8 elements -> device-buffer padding)
        (2, 16, 8, 1),
        (2, 16, 8, 3),
        (3, 64, 16, 2),
        # Local-only prefill (pooledL == 0, topkN == 0) across DirectQ and UnpackedKV
        (16, 0, 0, 0),
        (256, 0, 0, 0),
        (300, 128, 0, 0),
        # Sparse prefill with UnpackedKV (qL >= 256)
        (256, 256, 64, 16),
    ],
)
def test_packed_sparse_attention_port_regimes_and_edge_cases(
    zero_ext, q_len, start, pooled_count, topk_count
):
    q, local_kv, pooled, topk, sinks = _make_inputs(
        101 + q_len + topk_count,
        q_len=q_len,
        start=start,
        pooled_count=pooled_count,
        topk_count=topk_count,
    )
    out = attention_fast.packed_sparse_attention(
        q, local_kv, pooled, topk, sinks, 512**-0.5, start, 4, 128
    )
    out_rep = attention_fast.packed_sparse_attention(
        q, local_kv, pooled, topk, sinks, 512**-0.5, start, 4, 128
    )
    out_contig = attention_fast.packed_sparse_attention(
        mx.contiguous(q), local_kv, pooled, topk, sinks, 512**-0.5, start, 4, 128
    )
    mx.eval(out, out_rep, out_contig)

    assert out.shape == (1, 64, q_len, 512)
    assert out.dtype == mx.bfloat16
    assert mx.all(mx.isfinite(out)).item()
    # Deterministic and invariant to transposed vs contiguous Q strides (0-ULP).
    assert mx.array_equal(out, out_rep).item()
    assert mx.array_equal(out, out_contig).item()

    # Cross-check against independent DeepSeek V4.1 reference path.
    old = min(start, 128)
    positions = mx.arange(start, start + q_len)
    local = positions[:, None] - 127 + mx.arange(128)
    wi = mx.where(local >= max(0, start - old), local - (start - old), -1)[None]
    ci_i32 = topk[:, 0].astype(mx.int32)
    valid = (
        (ci_i32 >= 0)
        & (ci_i32 < pooled_count)
        & (ci_i32 < ((positions + 1) // 4)[None, :, None])
    )
    masked = mx.where(valid, ci_i32, -1)
    ref = ref_packed_attention(
        q.transpose(0, 2, 1, 3), local_kv[:, 0], pooled, wi, masked, sinks, 512**-0.5
    )
    np.testing.assert_allclose(
        out.transpose(0, 2, 1, 3).astype(mx.float32),
        ref.astype(mx.float32),
        atol=0.008,
        rtol=0.008,
    )


def test_packed_sparse_attention_port_unpacked_matches_inline_0ulp(zero_ext):
    """UnpackedKV (two-pass BF16 pre-unpack) must be 0-ULP bit-exact to
    DirectQ inline packed decoding on identical inputs."""
    q, local_kv, pooled, topk, sinks = _make_inputs(
        303, q_len=256, start=131, pooled_count=40, topk_count=16
    )
    unpacked_out = attention_fast.packed_sparse_attention(
        q, local_kv, pooled, topk, sinks, 512**-0.5, 131, 4, 128
    )
    # Invoke the DirectQ inline variant directly on the exact same inputs.
    meta = mx.array([1, 64, 256, local_kv.shape[2], 40, 16, 128, 4, 131], dtype=mx.int32)
    (inline_out,) = attention_fast._packed_sparse_kernel()(
        inputs=[
            q,
            local_kv,
            pooled,
            topk,
            mx.contiguous(sinks.astype(mx.float32)),
            meta,
            mx.array(512**-0.5, dtype=mx.float32),
        ],
        template=[
            ("T", mx.bfloat16),
            ("BK", 64),
            ("DC", 32),
            ("H", 64),
            ("D", 512),
            ("WM", 8),
            ("IndexT", mx.uint32),
            ("AccumType", mx.float32),
            ("DirectQ", True),
            ("UnpackedKV", False),
        ],
        grid=(256 * 32, 8, 1),
        threadgroup=(32, 8, 1),
        output_shapes=[q.shape],
        output_dtypes=[mx.bfloat16],
    )
    mx.eval(unpacked_out, inline_out)
    assert mx.array_equal(unpacked_out, inline_out).item()


def test_packed_sparse_attention_port_batch_matches_single_0ulp(zero_ext):
    """B=2 across both staged/DirectQ and UnpackedKV matches independent B=1 slices 0-ULP."""
    for q_len in (16, 256):
        q, local_kv, pooled, topk, sinks = _make_inputs(
            404 + q_len, batch=2, q_len=q_len, start=64, pooled_count=20, topk_count=8
        )
        batched = attention_fast.packed_sparse_attention(
            q, local_kv, pooled, topk, sinks, 512**-0.5, 64, 4, 128
        )
        parts = [
            attention_fast.packed_sparse_attention(
                q[b : b + 1],
                local_kv[b : b + 1],
                pooled[b : b + 1],
                topk[b : b + 1],
                sinks,
                512**-0.5,
                64,
                4,
                128,
            )
            for b in range(2)
        ]
        single = mx.concatenate(parts, axis=0)
        mx.eval(batched, single)
        assert mx.array_equal(batched, single).item()


def test_packed_sparse_attention_port_negative_contracts(zero_ext):
    """Invalid ranks, shapes, dtypes, parameters, and CPU stream fail closed with ValueError."""
    q, local_kv, pooled, topk, sinks = _make_inputs(505, q_len=4, pooled_count=4, topk_count=2)

    with pytest.raises(ValueError, match="incompatible ranks"):
        attention_fast.packed_sparse_attention(
            q[0], local_kv, pooled, topk, sinks, 512**-0.5, 0, 4, 128
        )
    with pytest.raises(ValueError, match="incompatible shapes"):
        attention_fast.packed_sparse_attention(
            q[:, :32], local_kv, pooled, topk, sinks[:32], 512**-0.5, 0, 4, 128
        )
    with pytest.raises(ValueError, match="topk_indices must be uint32"):
        attention_fast.packed_sparse_attention(
            q, local_kv, pooled, topk.astype(mx.int32), sinks, 512**-0.5, 0, 4, 128
        )
    with pytest.raises(ValueError, match="expected bf16 queries"):
        attention_fast.packed_sparse_attention(
            q.astype(mx.float16), local_kv, pooled, topk, sinks, 512**-0.5, 0, 4, 128
        )
    with pytest.raises(ValueError, match="unsupported DeepSeek V4.1"):
        attention_fast.packed_sparse_attention(
            q[:, :, :1], local_kv, pooled, topk[:, :, :1], sinks, 512**-0.5, 0, 4, 128
        )
    with pytest.raises(ValueError, match="unsupported DeepSeek V4.1"):
        attention_fast.packed_sparse_attention(
            q, local_kv, pooled, topk, sinks, 512**-0.5, -1, 4, 128
        )
    with pytest.raises(ValueError, match="unsupported DeepSeek V4.1"):
        attention_fast.packed_sparse_attention(
            q, local_kv, pooled, topk, sinks, 512**-0.5, 0, 0, 128
        )
    with pytest.raises(ValueError, match="unsupported DeepSeek V4.1"):
        attention_fast.packed_sparse_attention(
            q, local_kv, pooled, topk, sinks, 512**-0.5, 0, 4, 0
        )
    with pytest.raises(ValueError, match="unsupported DeepSeek V4.1"):
        attention_fast.packed_sparse_attention(
            q, local_kv, pooled, topk, sinks, 512**-0.5, 0, 4, 128, stream=mx.cpu
        )


def test_packed_sparse_attention_port_unpack_budget_gate(zero_ext, monkeypatch):
    """UnpackedKV triggers only for qL >= 256 within the 80-512 MiB budget,
    matching packed_sparse_attention.cpp:158-165."""
    unpack_calls = 0
    orig_unpack = attention_fast._packed_sparse_unpack_kernel

    def counting_unpack():
        nonlocal unpack_calls
        unpack_calls += 1
        return orig_unpack()

    monkeypatch.setattr(attention_fast, "_packed_sparse_unpack_kernel", counting_unpack)

    # qL=255 -> DirectQ inline (no unpack pass)
    q, local_kv, pooled, topk, sinks = _make_inputs(601, q_len=255, pooled_count=0, topk_count=0)
    out = attention_fast.packed_sparse_attention(
        q, local_kv, pooled, topk, sinks, 512**-0.5, 0, 4, 128
    )
    mx.eval(out)
    assert unpack_calls == 0

    # qL=256 -> DirectQ + UnpackedKV (runs unpack pass)
    q, local_kv, pooled, topk, sinks = _make_inputs(602, q_len=256, pooled_count=0, topk_count=0)
    out = attention_fast.packed_sparse_attention(
        q, local_kv, pooled, topk, sinks, 512**-0.5, 0, 4, 128
    )
    mx.eval(out)
    assert unpack_calls == 1


def test_deepseek_v41_language_routes_local_only_prefill_to_port(zero_ext, monkeypatch):
    """Under zero-ext, ``deepseek_v41.language.Attention.__call__`` on a
    local-only layer (``compress_ratios[layer] == 0``, ``qL > 8``, ``H=64``,
    ``D=512``, bf16) dispatches to ``attention_fast._port_packed_sparse_attention``
    instead of falling back to ``fused_mma_attention``."""
    from omlx.patches.deepseek_v41 import language as dsv41_lang
    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
    from omlx.patches.deepseek_v41.config import ModelConfig

    port_calls = 0
    orig_port = attention_fast._port_packed_sparse_attention

    def spy_port(*a, **kw):
        nonlocal port_calls
        port_calls += 1
        return orig_port(*a, **kw)

    monkeypatch.setattr(attention_fast, "_port_packed_sparse_attention", spy_port)

    def fail_fallback(*a, **kw):
        raise AssertionError("expected ported packed_sparse_attention, not fallback")

    monkeypatch.setattr(dsv41_lang, "packed_sparse_attention", fail_fallback)

    cfg = ModelConfig(
        vocab_size=64,
        dim=64,
        moe_inter_dim=64,
        n_layers=1,
        n_heads=64,
        q_lora_rank=64,
        head_dim=512,
        rope_head_dim=64,
        o_groups=8,
        o_lora_rank=16,
        index_n_heads=8,
        index_head_dim=64,
        index_topk=4,
        n_routed_experts=2,
        n_activated_experts=1,
        window_size=128,
        dtype="bf16",
        expert_dtype=None,
        n_mtp_layers=0,
        max_seq_len=512,
        max_batch_size=1,
        hc_sinkhorn_iters=1,
        compress_ratios=(0,),
    )
    attn = dsv41_lang.Attention(cfg, 0)
    attn.set_dtype(mx.bfloat16)
    attn.attn_sink = mx.zeros((64,), dtype=mx.float32)
    cache = DeepseekV41Cache()
    mx.random.seed(603)
    x = mx.random.normal((1, 16, 64)).astype(mx.bfloat16)
    out = attn(x, cache, {}, start=0)
    mx.eval(out)
    assert port_calls == 1
    assert out.shape == (1, 16, 64)
    assert mx.all(mx.isfinite(out)).item()


def test_packed_sparse_attention_port_uses_precise_math_matching_aot():
    """Ported header and kernel body must rewrite unqualified metal::exp and
    division to metal::precise::* to match AOT -fno-fast-math metallibs."""
    hdr = attention_fast._packed_sparse_header()
    assert "metal::precise::exp(" in hdr
    assert "metal::exp(" not in hdr
    assert "metal::precise::divide(x, y)" in hdr

    body = attention_fast._match_aot_precise_math(
        attention_fast._metal_port.kernel_body(
            attention_fast._DIR,
            attention_fast._PACKED_SPARSE_FILE,
            "deepseek_v41_packed_attention",
        )
    )
    assert "metal::precise::exp(" in body
    assert "metal::exp(" not in body
