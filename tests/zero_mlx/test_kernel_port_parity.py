# SPDX-License-Identifier: Apache-2.0
"""Bit parity of the ``metal_kernel`` ports with the native extension kernels.

Both paths run in one process on the same seeded inputs at the Qwen4-35B-A3B
served shapes. Needs Metal and the native extensions built against the
installed mlx. ``python tests/zero_mlx/test_kernel_port_parity.py`` prints one
line per case and exits 1 on any FAIL.
"""

from __future__ import annotations

import sys

import mlx.core as mx
import numpy as np

try:
    import pytest
except ImportError:  # run as a script on a box venv without pytest
    pytest = None

from omlx.custom_kernels.attention import fast as attention_fast
from omlx.custom_kernels.quant_matmul import fast as quant_fast
from omlx.custom_kernels.sparse_index import fast as index_fast

# Qwen4-35B-A3B: 16 query / 2 KV heads of 256, indexer 4 x 128, 512 of 4-token
# blocks, 8 of 256 experts, hidden 2048.
HEADS, KV_HEADS, HEAD_DIM = 16, 2, 256
INDEX_HEADS, INDEX_DIM, RATIO, BLOCK_TOPK = 4, 128, 4, 512
EXPERTS_PER_TOKEN, HIDDEN = 8, 2048
POOLED_SENTINEL = np.frombuffer(np.uint32(0xFF7FFFFF).tobytes(), np.float32)[0]


def _normal(rng, shape, dtype=mx.bfloat16):
    return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(dtype)


def _bits(a: mx.array) -> np.ndarray:
    if a.dtype in (mx.bfloat16, mx.float16):
        a = a.view(mx.uint16)
    elif a.dtype == mx.float32:
        a = a.view(mx.uint32)
    return np.array(a)


def _dims(a: mx.array) -> str:
    return "x".join(str(d) for d in a.shape)


# -- sdpa_decode -------------------------------------------------------------


def _sdpa_case(
    seed,
    q_len,
    kv_len,
    *,
    causal=False,
    mask=None,
    sinks=False,
    transposed_q=False,
    strided_kv=False,
):
    rng = np.random.default_rng(seed)
    if transposed_q:
        q = _normal(rng, (1, q_len, HEADS, HEAD_DIM)).transpose(0, 2, 1, 3)
    else:
        q = _normal(rng, (1, HEADS, q_len, HEAD_DIM))
    rows = kv_len + 64 if strided_kv else kv_len
    k = _normal(rng, (1, KV_HEADS, rows, HEAD_DIM))[:, :, :kv_len]
    v = _normal(rng, (1, KV_HEADS, rows, HEAD_DIM))[:, :, :kv_len]
    m = None
    if mask == "bool":
        keep = rng.random((1, HEADS, q_len, kv_len)) < 0.7
        keep[..., 0] = True
        m = mx.array(keep)
    elif mask == "float":
        m = _normal(rng, (1, 1, q_len, kv_len))
    s = _normal(rng, (HEADS,)) if sinks else None
    args = (q, k, v, HEAD_DIM**-0.5, causal, m, s)
    label = f"q{_dims(q)} kv{_dims(k)}"
    flags = [
        name
        for name, on in (
            ("causal", causal),
            (f"{mask}-mask", mask),
            ("sinks", sinks),
            ("q-transposed", transposed_q),
            ("kv-strided", strided_kv),
        )
        if on
    ]
    if flags:
        label += " " + ",".join(flags)
    return (
        "sdpa_decode",
        label,
        q.dtype,
        lambda: attention_fast._ext.sdpa_decode(*args, None),
        lambda: attention_fast._port_sdpa_decode(*args),
    )


def _sdpa_cases():
    # QSA decode and per-row MTP verify read token_budget + 0..3 tail rows.
    yield _sdpa_case(1, 1, 2048 + 3)
    yield _sdpa_case(2, 1, 2048)
    yield _sdpa_case(3, 1, 1000)
    yield _sdpa_case(4, 1, 9000, strided_kv=True)
    yield _sdpa_case(5, 4, 2051, causal=True, transposed_q=True)
    yield _sdpa_case(6, 2, 2051, mask="bool")
    yield _sdpa_case(7, 2, 2051, mask="float")
    yield _sdpa_case(8, 1, 2051, sinks=True)
    yield _sdpa_case(9, 1, 777, sinks=True)


# -- sparse_gqa_attention ----------------------------------------------------


def _selected_blocks(rng, q_offset, rows):
    out = np.empty((1, rows, BLOCK_TOPK), dtype=np.uint32)
    for r in range(rows):
        complete = (q_offset + r + 1) // RATIO
        if complete <= BLOCK_TOPK:
            out[0, r] = np.arange(BLOCK_TOPK)
        else:
            out[0, r] = np.sort(rng.choice(complete, BLOCK_TOPK, replace=False))
    return mx.array(out)


def _sparse_gqa_case(seed, start, rows, chunk, kv_len, key_tile=64, dim_tile=64):
    rng = np.random.default_rng(seed)
    q_full = _normal(rng, (1, HEADS, chunk, HEAD_DIM))
    q = q_full[:, :, start : start + rows]
    k = _normal(rng, (1, KV_HEADS, kv_len + 128, HEAD_DIM))[:, :, :kv_len]
    v = _normal(rng, (1, KV_HEADS, kv_len + 128, HEAD_DIM))[:, :, :kv_len]
    q_offset = kv_len - chunk + start
    blocks = mx.contiguous(_selected_blocks(rng, q_offset, rows)[:, None])
    args = (q, k, v, blocks, HEAD_DIM**-0.5, q_offset, key_tile, dim_tile)
    return (
        "sparse_gqa_attention",
        f"q{_dims(q)} kv{_dims(k)} off{q_offset} bk{key_tile} dc{dim_tile}",
        q.dtype,
        lambda: attention_fast._ext.sparse_gqa_attention(*args),
        lambda: attention_fast._port_sparse_gqa_attention(*args),
    )


def _sparse_gqa_cases():
    yield _sparse_gqa_case(11, 0, 24, 24, 4096)
    yield _sparse_gqa_case(12, 1024, 1024, 4096, 8192)
    yield _sparse_gqa_case(13, 0, 4096, 4096, 4096)
    yield _sparse_gqa_case(14, 7, 100, 4096, 12000, key_tile=128, dim_tile=32)


# -- packed_sparse_attention -------------------------------------------------


def _packed_sparse_case(
    seed,
    batch,
    q_len,
    start,
    pooled_count,
    topk_count,
    *,
    local_window=128,
    compress_ratio=4,
    transposed_q=True,
):
    from omlx.patches.deepseek_v41.quantization import pack_activation

    rng = np.random.default_rng(seed)
    if transposed_q:
        q = _normal(rng, (batch, q_len, 64, 512)).transpose(0, 2, 1, 3)
    else:
        q = _normal(rng, (batch, 64, q_len, 512))
    old = min(start, local_window)
    local_raw = _normal(rng, (batch, old + q_len, 512), dtype=mx.float32)
    local_kv = pack_activation(local_raw)[:, None]
    if pooled_count:
        pooled_raw = _normal(rng, (batch, pooled_count, 512), dtype=mx.float32)
        pooled = pack_activation(pooled_raw, 4, 16, True)
    else:
        pooled = mx.zeros((batch, 0, 288), dtype=mx.uint8)
    if topk_count:
        hi = max(pooled_count + 3, 2)
        picks = rng.integers(0, hi, size=(batch, 1, q_len, topk_count), dtype=np.uint32)
        topk = mx.array(picks)
    else:
        topk = mx.zeros((batch, 1, q_len, 0), dtype=mx.uint32)
    sinks = mx.array(rng.uniform(-4.0, 4.0, size=(64,)).astype(np.float32))
    args = (q, local_kv, pooled, topk, sinks, 512**-0.5, start, compress_ratio, local_window)
    regime = "unpacked" if q_len >= 256 else ("directq" if q_len > 8 else "staged")
    label = (
        f"b{batch} qL{q_len} off{start} p{pooled_count} k{topk_count} "
        f"{regime}{',qT' if transposed_q else ''}"
    )
    return (
        "packed_sparse_attention",
        label,
        q.dtype,
        lambda: attention_fast._ext.packed_sparse_attention(*args),
        lambda: attention_fast._port_packed_sparse_attention(*args),
    )


def _packed_sparse_cases():
    # Staged (qL <= 8), including empty pooled/topk and tiny topk (< 8 elems)
    yield _packed_sparse_case(41, 1, 2, 0, 0, 0)
    yield _packed_sparse_case(42, 1, 2, 16, 8, 1)
    yield _packed_sparse_case(43, 1, 7, 131, 40, 6)
    # DirectQ (8 < qL < 256), local-only and sparse
    yield _packed_sparse_case(44, 1, 16, 0, 0, 0)
    yield _packed_sparse_case(45, 1, 32, 131, 64, 16)
    yield _packed_sparse_case(46, 2, 16, 64, 32, 8, transposed_q=False)
    # DirectQ + UnpackedKV (qL >= 256), local-only (compress_ratios==0) and sparse
    yield _packed_sparse_case(47, 1, 256, 0, 0, 0)
    yield _packed_sparse_case(48, 1, 300, 131, 40, 16)


# -- qsa_indexer_scores / qsa_topk_indices -----------------------------------


def _indexer_case(seed, rows, blocks, mask_q_offset):
    rng = np.random.default_rng(seed)
    # The caller passes its [B, M, H, D] index queries transposed.
    q = _normal(rng, (1, rows, INDEX_HEADS, INDEX_DIM)).transpose(0, 2, 1, 3)
    k = _normal(rng, (1, blocks, INDEX_DIM))[:, None]
    args = (q, k, RATIO, mask_q_offset)
    return (
        "qsa_indexer_scores",
        f"q{_dims(q)} k{_dims(k)} off{mask_q_offset}",
        q.dtype,
        lambda: index_fast._ext.qsa_indexer_scores(*args),
        lambda: index_fast._port_qsa_indexer_scores(*args),
    )


def _indexer_cases():
    yield _indexer_case(21, 4096, 2048, 4096)
    yield _indexer_case(22, 4096, 8192, 28672)
    yield _indexer_case(23, 32, 1024, 4064)
    yield _indexer_case(24, 37, 777, 3071)


def _topk_case(seed, rows, blocks, mask_q_offset, ties=False):
    rng = np.random.default_rng(seed)
    scores = rng.standard_normal((1, rows, blocks), dtype=np.float32)
    if ties:
        scores = np.round(scores, 1)
    visible = (mask_q_offset + np.arange(rows) + 1) // RATIO
    scores[0, np.arange(blocks)[None] >= visible[:, None]] = POOLED_SENTINEL
    s = mx.array(scores)
    label = f"s{_dims(s)} off{mask_q_offset}" + (" ties" if ties else "")
    return (
        "qsa_topk_indices",
        label,
        s.dtype,
        lambda: index_fast._ext.qsa_topk_indices(s, BLOCK_TOPK),
        lambda: index_fast._port_qsa_topk_indices(s, BLOCK_TOPK),
    )


def _topk_cases():
    yield _topk_case(31, 4096, 2048, 4096)
    yield _topk_case(32, 4096, 8192, 28672)
    yield _topk_case(33, 8, 12500, 49992)
    yield _topk_case(34, 64, 4096, 16320, ties=True)


# -- moe_weighted_sum --------------------------------------------------------


def _moe_case(seed, tokens):
    rng = np.random.default_rng(seed)
    routes = tokens * EXPERTS_PER_TOKEN
    x_sorted = _normal(rng, (routes, 1, HIDDEN))
    inv_order = mx.array(rng.permutation(routes).astype(np.uint32))
    logits = rng.standard_normal((1, tokens, EXPERTS_PER_TOKEN), dtype=np.float32)
    weights = np.exp(logits)
    scores = mx.array(weights / weights.sum(-1, keepdims=True))
    args = (x_sorted, inv_order, scores)
    return (
        "moe_weighted_sum",
        f"x{_dims(x_sorted)} s{_dims(scores)}",
        x_sorted.dtype,
        lambda: quant_fast._ext.moe_weighted_sum(*args),
        lambda: quant_fast._port_moe_weighted_sum(*args),
    )


def _moe_cases():
    yield _moe_case(41, 1024)
    yield _moe_case(42, 4096)


# -- affine_q{2,4,5,6,8}_qmm_t ----------------------------------------------


def _affine_qmm_case(
    seed,
    bits,
    m,
    k,
    n,
    *,
    batch=1,
    group_size=64,
    dtype=mx.bfloat16,
    variant=8,
    use_nax=True,
    nax_variant=0,
    half_tile=False,
):
    rng = np.random.default_rng(seed)
    x = _normal(rng, (batch, m, k), dtype=mx.float16 if half_tile else dtype)
    w_f = _normal(rng, (n, k), dtype=dtype) * 0.05
    w, scales, biases = mx.quantize(w_f, group_size=group_size, bits=bits, mode="affine")
    scales = scales.astype(dtype)
    biases = biases.astype(dtype)
    fn_name = f"affine_q{bits}_qmm_t"

    def native():
        kwargs = {}
        if bits != 2 and quant_fast._EXT_HAS_NAX:
            kwargs["use_nax"] = use_nax
            kwargs["nax_variant"] = nax_variant
        if quant_fast._EXT_HAS_QMM_GROUP_SIZE:
            kwargs["group_size"] = group_size
        return getattr(quant_fast._ext, fn_name)(x, w, scales, biases, variant, **kwargs)

    def port():
        return quant_fast._port_affine_qmm_t(
            bits,
            x,
            w,
            scales,
            biases,
            variant=variant,
            use_nax=use_nax,
            nax_variant=nax_variant,
            group_size=group_size,
        )

    mode = "half" if half_tile else (f"nax{nax_variant}" if use_nax else f"cls{variant}")
    btag = f"b{batch}x" if batch != 1 else ""
    return (
        fn_name,
        f"{btag}m{m}xk{k}xn{n} gs{group_size} {mode}",
        dtype,
        native,
        port,
    )


def _affine_qmm_cases():
    has_nax = quant_fast.is_nax_available() and quant_fast.nax_qmm_kernels_built()
    if has_nax:
        # Exact Muse Glimmer k_proj/v_proj prefill shape (N=256, M=2048 -> tiles=128 <= _NAX_UNSPLIT_TILES).
        yield _affine_qmm_case(50, 4, 2048, 6656, 256, group_size=64, dtype=mx.bfloat16, use_nax=True, nax_variant=0)
        yield _affine_qmm_case(51, 5, 192, 512, 256, group_size=64, dtype=mx.bfloat16, use_nax=True, nax_variant=0)
        yield _affine_qmm_case(52, 6, 192, 512, 256, group_size=64, dtype=mx.float16, use_nax=True, nax_variant=0)
        yield _affine_qmm_case(53, 8, 192, 512, 256, group_size=64, dtype=mx.bfloat16, use_nax=True, nax_variant=0)
        for nv in range(1, 6):
            yield _affine_qmm_case(54 + nv, 4, 192, 512, 256, group_size=64, dtype=mx.bfloat16, use_nax=True, nax_variant=nv)
        # Non-multiple-of-tile M tails (70 and 1000) across NAX variants 0 (bm=64), 1 (bm=32), 2 (bm=128).
        for idx, (m_tail, nv) in enumerate(((70, 0), (1000, 0), (70, 1), (1000, 1), (70, 2), (1000, 2))):
            yield _affine_qmm_case(200 + idx, 4, m_tail, 512, 256, group_size=64, dtype=mx.bfloat16, use_nax=True, nax_variant=nv)
        # Batch > 1 (M = x.size / K = 140).
        yield _affine_qmm_case(210, 4, 70, 512, 256, batch=2, group_size=64, dtype=mx.bfloat16, use_nax=True, nax_variant=0)
        if quant_fast._EXT_HAS_QMM_GROUP_SIZE:
            yield _affine_qmm_case(60, 4, 70, 512, 256, group_size=128, dtype=mx.bfloat16, use_nax=True, nax_variant=0)
            yield _affine_qmm_case(61, 8, 192, 512, 256, group_size=128, dtype=mx.float16, use_nax=True, nax_variant=0)
    # Classic variants: cover all 0..9 + Q4/5/6/8 + half_tile + Q2 + gs128 + batch > 1.
    for v in range(10):
        yield _affine_qmm_case(220 + v, 4, 70, 256, 128, group_size=64, dtype=mx.bfloat16, variant=v, use_nax=False)
    yield _affine_qmm_case(71, 5, 70, 256, 128, group_size=64, dtype=mx.float16, variant=3, use_nax=False)
    yield _affine_qmm_case(72, 6, 70, 256, 128, group_size=64, dtype=mx.bfloat16, variant=8, use_nax=False)
    yield _affine_qmm_case(73, 8, 70, 256, 128, group_size=64, dtype=mx.bfloat16, variant=8, use_nax=False)
    yield _affine_qmm_case(74, 4, 70, 256, 128, group_size=64, dtype=mx.bfloat16, variant=8, use_nax=False, half_tile=True)
    yield _affine_qmm_case(77, 4, 70, 256, 128, batch=2, group_size=64, dtype=mx.bfloat16, variant=8, use_nax=False)
    if quant_fast._EXT_HAS_QMM_GROUP_SIZE:
        yield _affine_qmm_case(75, 2, 70, 256, 128, group_size=64, dtype=mx.bfloat16, variant=8, use_nax=False)
        yield _affine_qmm_case(76, 4, 70, 256, 128, group_size=128, dtype=mx.bfloat16, variant=8, use_nax=False)


# -- oq_a8_quantize / oq_a8_decode_weights / oq_a8_qmm_t ---------------------


def _oq_quantize_case(seed, m, k, *, batch=1, act_mode=0, dtype=mx.bfloat16, zero_row=False):
    rng = np.random.default_rng(seed)
    arr = rng.standard_normal((batch, m, k), dtype=np.float32)
    if zero_row:
        arr[0, 0, :] = 0.0
    x = mx.array(arr).astype(dtype)
    label = f"x{_dims(x)} am{act_mode}" + (" zero-row" if zero_row else "")
    return (
        "oq_a8_quantize",
        label,
        dtype,
        lambda: tuple(quant_fast._ext.oq_a8_quantize(x, act_mode)),
        lambda: quant_fast._port_oq_a8_quantize(x, act_mode),
    )


def _oq_quantize_cases():
    yield _oq_quantize_case(80, 128, 512, act_mode=0, dtype=mx.bfloat16, zero_row=True)
    yield _oq_quantize_case(81, 128, 512, act_mode=1, dtype=mx.bfloat16)
    yield _oq_quantize_case(82, 67, 256, act_mode=0, dtype=mx.float16)
    yield _oq_quantize_case(83, 67, 256, act_mode=1, dtype=mx.float16)
    yield _oq_quantize_case(84, 70, 256, batch=2, act_mode=0, dtype=mx.bfloat16)


def _oq_decode_cases():
    for idx, bits in enumerate((4, 5, 6, 8)):
        rng = np.random.default_rng(90 + idx)
        w_f = _normal(rng, (64, 256), dtype=mx.bfloat16)
        w, _, _ = mx.quantize(w_f, group_size=64, bits=bits, mode="affine")
        yield (
            "oq_a8_decode_weights",
            f"q{bits} w{_dims(w)}",
            mx.int8,
            lambda w=w, bits=bits: quant_fast._ext.oq_a8_decode_weights(w, bits, 4),
            lambda w=w, bits=bits: quant_fast._port_oq_a8_decode_weights(w, bits, 4),
        )


def _oq_qmm_case(
    seed,
    bits,
    m,
    k,
    n,
    *,
    batch=1,
    act_mode=0,
    dtype=mx.bfloat16,
    variant=800,
    packed=False,
):
    rng = np.random.default_rng(seed)
    x = _normal(rng, (batch, m, k), dtype=dtype)
    w_f = _normal(rng, (n, k), dtype=dtype) * 0.05
    w, scales, biases = mx.quantize(w_f, group_size=64, bits=bits, mode="affine")
    scales = scales.astype(dtype)
    biases = biases.astype(dtype)
    if bits == 8:
        qa, sa, ra = quant_fast.oq_a8_stage_a_natural(x, act_mode)
    else:
        qa, sa, ra = quant_fast.oq_a8_stage_a_v8(x, act_mode)
        if packed:
            groups = k // 64
            w = mx.contiguous(
                w.reshape(n // 128, 128, groups, 8)
                .transpose(0, 2, 1, 3)
                .reshape(n, -1)
            )
            scales = mx.contiguous(
                scales.reshape(n // 128, 128, groups // 4, 4).transpose(0, 2, 1, 3)
            )
            biases = mx.contiguous(
                biases.reshape(n // 128, 128, groups // 4, 4).transpose(0, 2, 1, 3)
            )
        else:
            scales = mx.contiguous(scales.T)
            biases = mx.contiguous(biases.T)
    btag = f"b{batch}x" if batch != 1 else ""
    label = f"q{bits} {btag}m{m}xk{k}xn{n} am{act_mode} v{variant}" + (" packed" if packed else "")
    return (
        "oq_a8_qmm_t",
        label,
        dtype,
        lambda: quant_fast._ext.oq_a8_qmm_t(
            qa, sa, ra, w, scales, biases, bits, act_mode, variant, packed=packed
        ),
        lambda: quant_fast._port_oq_a8_qmm_t(
            qa, sa, ra, w, scales, biases, bits, act_mode, variant, packed=packed
        ),
    )


def _oq_qmm_cases():
    if not quant_fast.oq_a8_available():
        return
    # Q4, Q5, Q6 normal + Q4 packed + batch > 1 + tiny M=3 (<8 sa/ra device-buffer guard)
    yield _oq_qmm_case(100, 4, 131, 512, 256, act_mode=0, dtype=mx.bfloat16, variant=806)
    yield _oq_qmm_case(101, 4, 131, 512, 256, act_mode=1, dtype=mx.float16, variant=800)
    yield _oq_qmm_case(102, 5, 131, 512, 256, act_mode=0, dtype=mx.bfloat16, variant=800)
    yield _oq_qmm_case(103, 6, 131, 512, 256, act_mode=1, dtype=mx.bfloat16, variant=802)
    yield _oq_qmm_case(104, 4, 131, 512, 256, act_mode=0, dtype=mx.bfloat16, variant=806, packed=True)
    yield _oq_qmm_case(105, 4, 3, 64, 128, act_mode=1, dtype=mx.bfloat16, variant=800)
    yield _oq_qmm_case(109, 4, 70, 256, 128, batch=2, act_mode=0, dtype=mx.bfloat16, variant=800)
    # Q8 wide (M <= 1024), narrow (M > 1024), and batch > 1, both act modes.
    yield _oq_qmm_case(106, 8, 131, 512, 256, act_mode=0, dtype=mx.bfloat16)
    yield _oq_qmm_case(107, 8, 131, 512, 256, act_mode=1, dtype=mx.bfloat16)
    yield _oq_qmm_case(108, 8, 1025, 256, 128, act_mode=1, dtype=mx.float16)
    yield _oq_qmm_case(110, 8, 70, 256, 128, batch=2, act_mode=1, dtype=mx.bfloat16)


# -- sparse_index DSA kernels ------------------------------------------------


def _dsa_indexer_case(
    seed,
    batch,
    heads,
    m,
    n,
    *,
    dtype=mx.bfloat16,
    causal=False,
    weights_lh=True,
    causal_q_offset=-1,
    mask_ratio=0,
    mask_q_offset=0,
    transposed_q=False,
):
    rng = np.random.default_rng(seed)
    if transposed_q:
        q_raw = _normal(rng, (batch, m, heads, 128), dtype=dtype)
        q = q_raw.transpose(0, 2, 1, 3)
    else:
        q = _normal(rng, (batch, heads, m, 128), dtype=dtype)
    k = _normal(rng, (batch, 1, n, 128), dtype=dtype)
    w_shape = (batch, m, heads) if weights_lh else (batch, heads, m, 1)
    w = _normal(rng, w_shape, dtype=dtype) * 0.1
    kwargs = dict(
        causal=causal,
        causal_q_offset=causal_q_offset,
        mask_ratio=mask_ratio,
        mask_q_offset=mask_q_offset,
    )

    def native():
        if index_fast._EXT_MASK_FOLD:
            return index_fast._ext.dsa_indexer_scores(q, k, w, **kwargs)
        return index_fast._ext.dsa_indexer_scores(
            q, k, w, causal=causal, causal_q_offset=causal_q_offset
        )

    def port():
        return index_fast._port_dsa_indexer_scores(q, k, w, **kwargs)

    flags = []
    if causal:
        flags.append(f"c@{causal_q_offset}")
    if not weights_lh:
        flags.append("w4d")
    if mask_ratio:
        flags.append(f"mr{mask_ratio}@{mask_q_offset}")
    if transposed_q:
        flags.append("tq")
    ftag = (" " + ",".join(flags)) if flags else ""
    return (
        "dsa_indexer_scores",
        f"b{batch}xh{heads}xm{m}xn{n}{ftag}",
        dtype,
        native,
        port,
    )


def _dsa_indexer_cases():
    # GLM-5.3 prefill shapes (H=32, bf16/fp16, transposed Q, non-64 tails, batch>1)
    yield _dsa_indexer_case(301, 1, 32, 128, 512, dtype=mx.bfloat16, causal=False, transposed_q=True)
    yield _dsa_indexer_case(302, 1, 32, 70, 520, dtype=mx.float16, causal=False)
    yield _dsa_indexer_case(303, 2, 32, 67, 256, dtype=mx.bfloat16, causal=False)
    # 4D weights, causal (default & explicit offset), pooled-ratio mask fold
    yield _dsa_indexer_case(304, 1, 32, 75, 192, dtype=mx.bfloat16, causal=True, weights_lh=False)
    yield _dsa_indexer_case(305, 1, 32, 70, 200, dtype=mx.float16, causal=True, causal_q_offset=80)
    if index_fast._EXT_MASK_FOLD:
        yield _dsa_indexer_case(
            306, 1, 32, 70, 192, dtype=mx.bfloat16, causal=False, mask_ratio=4, mask_q_offset=256
        )
    # Remaining supported head counts: H=16 (Hy4) and H=64 (DeepSeek V4)
    yield _dsa_indexer_case(307, 1, 16, 64, 128, dtype=mx.bfloat16, causal=False)
    yield _dsa_indexer_case(308, 1, 64, 64, 128, dtype=mx.bfloat16, causal=False)


def _dsa_decode_case(
    seed,
    batch,
    s_len,
    *,
    dtype=mx.bfloat16,
    fp32_scores=False,
    weights_3d=False,
    capacity_slice=False,
):
    rng = np.random.default_rng(seed)
    q = _normal(rng, (batch, 32, 1, 128), dtype=dtype)
    if capacity_slice:
        k_full = _normal(rng, (batch, 1, s_len + 128, 128), dtype=dtype)
        k = k_full[:, :, :s_len, :]
    else:
        k = _normal(rng, (batch, 1, s_len, 128), dtype=dtype)
    w_shape = (batch, 1, 32) if weights_3d else (batch, 32)
    w = _normal(rng, w_shape, dtype=dtype) * 0.1
    flags = []
    if fp32_scores:
        flags.append("f32")
    if weights_3d:
        flags.append("w3d")
    if capacity_slice:
        flags.append("slice")
    ftag = (" " + ",".join(flags)) if flags else ""
    return (
        "dsa_decode_scores",
        f"b{batch}xs{s_len}{ftag}",
        dtype,
        lambda: index_fast._ext.dsa_decode_scores(q, k, w, fp32_scores=fp32_scores),
        lambda: index_fast._port_dsa_decode_scores(q, k, w, fp32_scores=fp32_scores),
    )


def _dsa_decode_cases():
    yield _dsa_decode_case(321, 1, 1024, dtype=mx.bfloat16, fp32_scores=False)
    yield _dsa_decode_case(322, 1, 4103, dtype=mx.bfloat16, fp32_scores=True, weights_3d=True)
    yield _dsa_decode_case(323, 2, 2051, dtype=mx.float16, fp32_scores=False, capacity_slice=True)
    yield _dsa_decode_case(324, 3, 1500, dtype=mx.bfloat16, fp32_scores=True, capacity_slice=True)


def _dsa_topk_case(
    seed,
    batch,
    length,
    keys,
    topk,
    *,
    dtype=mx.bfloat16,
    causal_valid_prefix=False,
    ties=False,
    with_nan=False,
):
    rng = np.random.default_rng(seed)
    arr = rng.standard_normal((batch, 1, length, keys), dtype=np.float32)
    if ties:
        arr = np.round(arr * 4.0) / 4.0
        arr[..., ::7] = -1e30
    if with_nan:
        arr[0, 0, 0, 7] = np.nan
    scores = mx.array(arr).astype(dtype)
    flags = []
    if causal_valid_prefix:
        flags.append("cvp")
    if ties:
        flags.append("ties")
    if with_nan:
        flags.append("nan")
    ftag = (" " + ",".join(flags)) if flags else ""
    return (
        "dsa_topk_indices",
        f"b{batch}xl{length}xk{keys} top{topk}{ftag}",
        dtype,
        lambda: index_fast._ext.dsa_topk_indices(
            scores, topk, bucketed=False, causal_valid_prefix=causal_valid_prefix
        ),
        lambda: index_fast._port_dsa_topk_indices(
            scores, topk, bucketed=False, causal_valid_prefix=causal_valid_prefix
        ),
    )


def _dsa_topk_cases():
    yield _dsa_topk_case(341, 1, 16, 4096, 512, dtype=mx.bfloat16, ties=True, with_nan=True)
    yield _dsa_topk_case(342, 2, 8, 4099, 512, dtype=mx.float16, ties=True)
    yield _dsa_topk_case(343, 1, 12, 4096, 2048, dtype=mx.bfloat16, ties=True)
    yield _dsa_topk_case(344, 1, 8, 2060, 2048, dtype=mx.float16, causal_valid_prefix=True)
    yield _dsa_topk_case(345, 1, 6, 516, 512, dtype=mx.bfloat16, causal_valid_prefix=True)
    # Row-parallel boundary: native _ext dispatches DSATopKRowParallelPrimitive
    # when bucketed=False, rows <= 8, and K >= 29,777 + 10,007 * (rows - 1):
    #   rows=1 floor 29,777; rows=2 floor 39,784; rows=4 floor 59,798.
    # Single-TG metal_kernel port must match both paths 0-ULP bit-for-bit.
    yield _dsa_topk_case(346, 1, 1, 66000, 512, dtype=mx.bfloat16, ties=True)
    # Below rows=4 floor (36,000 < 59,798): stays on native single-TG at long K.
    yield _dsa_topk_case(347, 1, 4, 36000, 2048, dtype=mx.bfloat16, ties=True)
    # Above rows=2 (39,784) and rows=4 (59,798) floors: native runs row-parallel.
    yield _dsa_topk_case(348, 1, 2, 50000, 512, dtype=mx.bfloat16, ties=True)
    yield _dsa_topk_case(349, 1, 4, 66000, 512, dtype=mx.bfloat16, ties=True, with_nan=True)
    yield _dsa_topk_case(350, 1, 4, 66000, 2048, dtype=mx.bfloat16, ties=True)


# -- driver ------------------------------------------------------------------

_SUITES = (
    (attention_fast, "packed_sparse_attention", _packed_sparse_cases),
    (attention_fast, "sdpa_decode", _sdpa_cases),
    (attention_fast, "sparse_gqa_attention", _sparse_gqa_cases),
    (index_fast, "qsa_indexer_scores", _indexer_cases),
    (index_fast, "qsa_topk_indices", _topk_cases),
    (index_fast, "dsa_indexer_scores", _dsa_indexer_cases),
    (index_fast, "dsa_decode_scores", _dsa_decode_cases),
    (index_fast, "dsa_topk_indices", _dsa_topk_cases),
    (quant_fast, "moe_weighted_sum", _moe_cases),
    (quant_fast, "affine_q4_qmm_t", _affine_qmm_cases),
    (quant_fast, "oq_a8_quantize", _oq_quantize_cases),
    (quant_fast, "oq_a8_decode_weights", _oq_decode_cases),
    (quant_fast, "oq_a8_qmm_t", _oq_qmm_cases),
)


def _as_tuple(val):
    return val if isinstance(val, tuple) else (val,)


def run_cases() -> list[tuple[str, str, str, str, str]]:
    """Run every case; rows are (kernel, shape, dtype, verdict, detail)."""
    results = []
    for module, kernel, cases in _SUITES:
        if not module.has_symbol(kernel):
            results.append((kernel, "-", "-", "SKIP", "native kernel not built"))
            continue
        suite_cases = list(cases())
        if not suite_cases:
            results.append((kernel, "-", "-", "SKIP", "0 cases yielded"))
            continue
        for name, shape, dtype, native, port in suite_cases:
            try:
                expected = native()
                actual = port()
                if actual is None:
                    results.append((name, shape, str(dtype), "FAIL", "port failed"))
                    continue
                exp_t, act_t = _as_tuple(expected), _as_tuple(actual)
                if len(exp_t) != len(act_t):
                    results.append((name, shape, str(dtype), "FAIL", f"len {len(exp_t)} vs {len(act_t)}"))
                    continue
                mx.eval(*exp_t, *act_t)
            except Exception as exc:
                msg = str(exc).splitlines()[0] if str(exc) else ""
                results.append((name, shape, str(dtype), "FAIL", f"{type(exc).__name__}: {msg[:160]}"))
                continue
            mismatch = None
            for idx, (ea, aa) in enumerate(zip(exp_t, act_t)):
                a, b = _bits(ea), _bits(aa)
                if a.shape != b.shape or a.dtype != b.dtype:
                    mismatch = f"out[{idx}] native {a.shape}/{a.dtype} port {b.shape}/{b.dtype}"
                    break
                if not np.array_equal(a, b):
                    diff = np.argwhere(a != b)
                    first = tuple(int(i) for i in diff[0])
                    mismatch = f"out[{idx}] first diff {first} ({len(diff)} of {a.size} differ)"
                    break
            if mismatch is None:
                results.append((name, shape, str(dtype), "PASS", "-"))
            else:
                results.append((name, shape, str(dtype), "FAIL", mismatch))
    return results


def _available() -> bool:
    return mx.metal.is_available() and any(
        module.has_symbol(kernel) for module, kernel, _ in _SUITES
    )


def test_kernel_port_parity():
    failures = [row for row in run_cases() if row[3] == "FAIL"]
    assert failures == []


def main() -> int:
    strict = "--strict" in sys.argv[1:]
    if not mx.metal.is_available():
        print("Metal is unavailable")
        return 1
    results = run_cases()
    counts: dict[str, list[int]] = {}
    for kernel, shape, dtype, verdict, detail in results:
        print(f"{kernel:21s} {shape:56s} {dtype:14s} {verdict:4s} {detail}")
        c = counts.setdefault(kernel, [0, 0, 0])
        c[0 if verdict == "PASS" else (1 if verdict == "FAIL" else 2)] += 1
    print("--- per-kernel summary (PASS / FAIL / SKIP) ---")
    for kernel, (p, f, s) in counts.items():
        print(f"{kernel:21s} PASS={p:2d} FAIL={f:2d} SKIP={s:2d}")
    has_fail = any(row[3] == "FAIL" for row in results)
    has_skip = any(row[3] == "SKIP" for row in results)
    return 1 if (has_fail or (strict and has_skip)) else 0


if __name__ == "__main__":
    sys.exit(main())


if pytest is not None:
    test_kernel_port_parity = pytest.mark.slow(
        pytest.mark.skipif(not _available(), reason="needs Metal and the native kernels")(test_kernel_port_parity)
    )
