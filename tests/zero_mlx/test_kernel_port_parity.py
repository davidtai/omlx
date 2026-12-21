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
# Projections the Qwen quantized prefill patch routes: gated q and GDN qkv
# (8192), GDN z (4096), k/v and the 512-wide shared expert, o/out (4096 in).
QKV, Z_DIM, KV_DIM, SHARED, O_IN = 8192, 4096, 512, 512, 4096
QMM_VARIANT = 8  # qwen35_q4_mlp._QMM_VARIANT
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


# -- affine_q{bits}_qmm_t ----------------------------------------------------


def _native_nax_qmm() -> bool:
    ext = quant_fast._ext
    return bool(
        hasattr(ext, "nax_qmm_kernels_built")
        and ext.is_nax_available()
        and ext.nax_qmm_kernels_built()
    )


def _qmm_case(seed, bits, group_size, rows, k, n, nax, dtype=mx.bfloat16):
    name = f"affine_q{bits}_qmm_t"
    path = "nax" if nax else "classic"
    label = f"x1x{rows}x{k} w{n}x{k} gs{group_size} {path}"
    if nax and not _native_nax_qmm():
        return name, label, dtype, None, "native NAX qmm kernels unavailable"
    rng = np.random.default_rng(seed)
    x = _normal(rng, (1, rows, k), dtype)
    w, scales, biases = mx.quantize(
        _normal(rng, (n, k), dtype), group_size=group_size, bits=bits
    )
    args = (x, w, scales, biases)
    nax_variant = quant_fast.QMM_NAX_VARIANT

    def native():
        y = getattr(quant_fast._ext, name)(
            *args,
            QMM_VARIANT,
            use_nax=nax,
            nax_variant=nax_variant,
            group_size=group_size,
        )
        mx.eval(y)
        # A failed NAX launch falls back to the classic kernel.
        return None if nax and not quant_fast._ext.nax_qmm_runtime_active() else y

    def port():
        y = quant_fast._port_affine_qmm_t(
            *args, bits, QMM_VARIANT, nax, nax_variant, group_size
        )
        ran_nax = quant_fast._port_nax_ready() and quant_fast._port_nax_qmm_ok
        return None if nax and not ran_nax else y

    return name, label, dtype, native, port


def _qmm_cases():
    seed = 50
    for nax in (False, True):
        shapes = [
            # 8-bit gs64: attention and GDN projections of the oQ4e pack.
            (8, 64, 8192, HIDDEN, QKV),
            (8, 64, 8192, HIDDEN, Z_DIM),
            (8, 64, 2048, O_IN, HIDDEN),
            (8, 64, 2051, HIDDEN, KV_DIM),
            # 8-bit gs128: its shared expert gate/up and down.
            (8, 128, 8192, HIDDEN, SHARED),
            (8, 128, 2051, SHARED, HIDDEN),
            # 4-bit: the pack default, gs64 and gs128.
            (4, 64, 2048, HIDDEN, SHARED),
            (4, 64, 8192, SHARED, HIDDEN),
            (4, 64, 2051, HIDDEN, QKV),
            (4, 128, 2048, HIDDEN, SHARED),
            (5, 64, 2051, HIDDEN, SHARED),
            (6, 64, 2051, HIDDEN, SHARED),
        ]
        if not nax:  # NAX is never requested for 2-bit
            shapes.append((2, 64, 2048, HIDDEN, SHARED))
        for bits, group_size, rows, k, n in shapes:
            seed += 1
            yield _qmm_case(seed, bits, group_size, rows, k, n, nax)
        seed += 1
        yield _qmm_case(seed, 4, 64, 2051, HIDDEN, SHARED, nax, mx.float16)


# -- driver ------------------------------------------------------------------

_SUITES = (
    (attention_fast, "sdpa_decode", _sdpa_cases),
    (attention_fast, "sparse_gqa_attention", _sparse_gqa_cases),
    (index_fast, "qsa_indexer_scores", _indexer_cases),
    (index_fast, "qsa_topk_indices", _topk_cases),
    (quant_fast, "moe_weighted_sum", _moe_cases),
    (quant_fast, "affine_q4_qmm_t", _qmm_cases),
)


def run_cases() -> list[tuple[str, str, str, str, str]]:
    """Run every case; rows are (kernel, shape, dtype, verdict, detail)."""
    results = []
    for module, kernel, cases in _SUITES:
        if not module.has_symbol(kernel):
            results.append((kernel, "-", "-", "SKIP", "native kernel not built"))
            continue
        for name, shape, dtype, native, port in cases():
            if native is None:
                results.append((name, shape, str(dtype), "SKIP", port))
                continue
            expected = native()
            if expected is None:
                results.append((name, shape, str(dtype), "FAIL", "native failed"))
                continue
            actual = port()
            if actual is None:
                results.append((name, shape, str(dtype), "FAIL", "port failed"))
                continue
            mx.eval(expected, actual)
            a, b = _bits(expected), _bits(actual)
            if a.shape != b.shape or a.dtype != b.dtype:
                detail = f"native {a.shape}/{a.dtype} port {b.shape}/{b.dtype}"
                results.append((name, shape, str(dtype), "FAIL", detail))
                continue
            if np.array_equal(a, b):
                results.append((name, shape, str(dtype), "PASS", "-"))
                continue
            diff = np.argwhere(a != b)
            first = tuple(int(i) for i in diff[0])
            detail = f"first diff {first} ({len(diff)} of {a.size} differ)"
            results.append((name, shape, str(dtype), "FAIL", detail))
    return results


def _available() -> bool:
    return mx.metal.is_available() and any(
        module.has_symbol(kernel) for module, kernel, _ in _SUITES
    )


def test_kernel_port_parity():
    failures = [row for row in run_cases() if row[3] == "FAIL"]
    assert failures == []


def main() -> int:
    if not mx.metal.is_available():
        print("Metal is unavailable")
        return 1
    results = run_cases()
    for kernel, shape, dtype, verdict, detail in results:
        print(f"{kernel:21s} {shape:56s} {dtype:14s} {verdict:4s} {detail}")
    return 1 if any(row[3] == "FAIL" for row in results) else 0


if __name__ == "__main__":
    sys.exit(main())


if pytest is not None:
    test_kernel_port_parity = pytest.mark.slow(
        pytest.mark.skipif(not _available(), reason="needs Metal and the native kernels")(test_kernel_port_parity)
    )
