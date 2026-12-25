# SPDX-License-Identifier: Apache-2.0
"""Tests for the metal_kernel ports of sparse_index DSA kernels."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from omlx.custom_kernels.sparse_index import fast

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="Metal GPU required"
)


def _ref_indexer_scores(q, k, w, *, causal=False, causal_q_offset=-1, mask_ratio=0, mask_q_offset=0):
    """FP32 reference for head-summed ReLU indexer scores."""
    b, h, m, _ = q.shape
    n = k.shape[2]
    qf = q.astype(mx.float32)
    kf = k.astype(mx.float32)
    # [B, H, M, N]
    dots = qf @ kf.swapaxes(-1, -2)
    wf = w.astype(mx.float32)
    if wf.ndim == 3:
        # [B, M, H] -> [B, H, M, 1]
        wf = wf.transpose(0, 2, 1)[..., None]
    acc = mx.sum(mx.maximum(dots, 0.0) * wf, axis=1, keepdims=True)
    out = acc.astype(q.dtype)
    if causal:
        q_off = causal_q_offset if causal_q_offset >= 0 else n - m
        rows = mx.arange(m)[:, None]
        cols = mx.arange(n)[None, :]
        future = cols > (q_off + rows)
        out = mx.where(future[None, None], mx.array(float("-inf"), dtype=q.dtype), out)
    elif mask_ratio > 0:
        rows = mx.arange(m)[:, None]
        cols = mx.arange(n)[None, :]
        masked = cols >= (mask_q_offset + rows + 1) // mask_ratio
        out = mx.where(masked[None, None], mx.finfo(q.dtype).min, out)
    return out


def _ref_deterministic_topk_16(scores_np: np.ndarray, topk: int, *, causal_valid_prefix: bool = False):
    """Exact numpy reference matching dsa_topk_indices_16bit (bucketed=False)."""
    b, _, length, k_dim = scores_np.shape
    out = np.empty((b, 1, length, topk), dtype=np.uint32)
    for bi in range(b):
        for li in range(length):
            row = scores_np[bi, 0, li]
            bits = row.view(np.uint16).astype(np.uint32)
            keys = np.where((bits & 0x8000) != 0, (~bits) & 0xFFFF, bits | 0x8000)
            limit = k_dim
            if causal_valid_prefix:
                valid = min(k_dim, max(0, k_dim - length + li + 1))
                if valid <= topk:
                    out[bi, 0, li, :valid] = np.arange(valid, dtype=np.uint32)
                    out[bi, 0, li, valid:] = 0
                    continue
                limit = valid
            sub = keys[:limit]
            # Threshold key is the topk-th largest key.
            thresh = np.partition(sub, limit - topk)[limit - topk]
            greater = np.flatnonzero(sub > thresh).astype(np.uint32)
            ties = np.flatnonzero(sub == thresh).astype(np.uint32)
            need = topk - len(greater)
            out[bi, 0, li, : len(greater)] = greater
            out[bi, 0, li, len(greater) :] = ties[:need]
    return out


def test_has_kernel_reports_dsa_ports():
    assert fast.has_kernel("dsa_indexer_scores") is True
    assert fast.has_kernel("dsa_decode_scores") is True
    assert fast.has_kernel("dsa_topk_indices") is True
    assert fast.has_kernel("nonexistent_sparse_kernel") is False


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("heads", [16, 32, 64])
def test_port_dsa_indexer_scores_matches_fp32_reference(dtype, heads):
    mx.random.seed(11 + heads)
    q = (mx.random.normal((1, heads, 70, 128)) * 0.25).astype(dtype)
    k = (mx.random.normal((1, 1, 192, 128)) * 0.25).astype(dtype)
    w = (mx.random.normal((1, 70, heads)) * 0.1).astype(dtype)
    got = fast._port_dsa_indexer_scores(q, k, w, causal=False)
    ref = _ref_indexer_scores(q, k, w, causal=False)
    mx.eval(got, ref)
    assert got.shape == (1, 1, 70, 192)
    assert got.dtype == dtype
    atol = 0.08 if dtype == mx.bfloat16 else 0.02
    assert mx.allclose(got, ref, atol=atol, rtol=0.02).item()


def test_port_dsa_indexer_scores_causal_and_mask_fold():
    mx.random.seed(19)
    q = (mx.random.normal((1, 32, 70, 128)) * 0.2).astype(mx.bfloat16)
    k = (mx.random.normal((1, 1, 192, 128)) * 0.2).astype(mx.bfloat16)
    w4 = (mx.random.normal((1, 32, 70, 1)) * 0.1).astype(mx.bfloat16)

    got_causal = fast._port_dsa_indexer_scores(q, k, w4, causal=True, causal_q_offset=80)
    ref_causal = _ref_indexer_scores(q, k, w4, causal=True, causal_q_offset=80)
    mx.eval(got_causal, ref_causal)
    rows = mx.arange(70)[:, None]
    cols = mx.arange(192)[None, :]
    future = (cols > (80 + rows))[None, None]
    assert mx.all(mx.where(future, mx.isneginf(got_causal), True)).item()
    assert mx.allclose(
        mx.where(future, 0.0, got_causal.astype(mx.float32)),
        mx.where(future, 0.0, ref_causal.astype(mx.float32)),
        atol=0.08,
        rtol=0.02,
    ).item()

    w3 = w4[:, :, :, 0].transpose(0, 2, 1)
    got_mask = fast._port_dsa_indexer_scores(
        q, k, w3, causal=False, mask_ratio=4, mask_q_offset=256
    )
    mx.eval(got_mask)
    masked = (cols >= (256 + rows + 1) // 4)[None, None]
    sentinel_bits = mx.array(mx.finfo(mx.bfloat16).min, dtype=mx.bfloat16).view(mx.uint16)
    assert mx.all(mx.where(masked, got_mask.view(mx.uint16) == sentinel_bits, True)).item()


def test_port_dsa_indexer_scores_empty_and_transposed():
    mx.random.seed(23)
    q_bmhd = (mx.random.normal((2, 65, 32, 128)) * 0.2).astype(mx.bfloat16)
    q = q_bmhd.transpose(0, 2, 1, 3)  # non-contiguous view
    k = (mx.random.normal((2, 1, 128, 128)) * 0.2).astype(mx.bfloat16)
    w = (mx.random.normal((2, 65, 32)) * 0.1).astype(mx.bfloat16)
    got = fast._port_dsa_indexer_scores(q, k, w, causal=False)
    ref = fast._port_dsa_indexer_scores(mx.contiguous(q), k, w, causal=False)
    mx.eval(got, ref)
    assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item()

    empty = fast._port_dsa_indexer_scores(
        mx.zeros((1, 32, 0, 128), dtype=mx.bfloat16),
        mx.zeros((1, 1, 64, 128), dtype=mx.bfloat16),
        mx.zeros((1, 0, 32), dtype=mx.bfloat16),
    )
    assert empty.shape == (1, 1, 0, 64)
    assert empty.dtype == mx.bfloat16


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("fp32_scores", [False, True])
def test_port_dsa_decode_scores_matches_reference(dtype, fp32_scores):
    mx.random.seed(31)
    q = (mx.random.normal((2, 32, 1, 128)) * 0.25).astype(dtype)
    k = (mx.random.normal((2, 1, 1500, 128)) * 0.25).astype(dtype)
    w = (mx.random.normal((2, 1, 32)) * 0.1).astype(dtype)
    got = fast._port_dsa_decode_scores(q, k, w, fp32_scores=fp32_scores)
    ref_f32 = mx.sum(
        mx.maximum(q.astype(mx.float32) @ k.astype(mx.float32).swapaxes(-1, -2), 0.0)
        * w.astype(mx.float32).transpose(0, 2, 1)[..., None],
        axis=1,
        keepdims=True,
    )
    ref = ref_f32 if fp32_scores else ref_f32.astype(dtype)
    mx.eval(got, ref)
    assert got.shape == (2, 1, 1, 1500)
    assert got.dtype == (mx.float32 if fp32_scores else dtype)
    atol = 1e-3 if fp32_scores else (0.05 if dtype == mx.bfloat16 else 0.01)
    assert mx.allclose(got, ref, atol=atol, rtol=1e-2).item()


@pytest.mark.parametrize("topk", [512, 2048])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_port_dsa_topk_indices_exact_tie_policy(topk, dtype):
    rng = np.random.default_rng(41 + topk)
    raw = np.round(rng.standard_normal((2, 1, 5, topk + 1024), dtype=np.float32) * 4.0) / 4.0
    raw[..., ::11] = -1e30
    scores = mx.array(raw).astype(dtype)
    mx.eval(scores)
    scores_np = np.asarray(scores.view(mx.uint16))
    expected = _ref_deterministic_topk_16(scores_np, topk, causal_valid_prefix=False)
    got = fast._port_dsa_topk_indices(scores, topk, bucketed=False, causal_valid_prefix=False)
    mx.eval(got)
    assert got.dtype == mx.uint32
    np.testing.assert_array_equal(np.asarray(got), expected)


def test_port_dsa_topk_indices_causal_valid_prefix_and_bucketed():
    rng = np.random.default_rng(53)
    raw = rng.standard_normal((1, 1, 6, 516), dtype=np.float32)
    scores = mx.array(raw).astype(mx.bfloat16)
    mx.eval(scores)
    expected = _ref_deterministic_topk_16(
        np.asarray(scores.view(mx.uint16)), 512, causal_valid_prefix=True
    )
    got = fast._port_dsa_topk_indices(scores, 512, bucketed=False, causal_valid_prefix=True)
    mx.eval(got)
    np.testing.assert_array_equal(np.asarray(got), expected)

    # bucketed=True on strictly distinct scores produces the exact same index set.
    distinct = mx.arange(1024, dtype=mx.float16).reshape(1, 1, 1, 1024)
    got_b = fast._port_dsa_topk_indices(distinct, 512, bucketed=True)
    mx.eval(got_b)
    np.testing.assert_array_equal(
        np.sort(np.asarray(got_b)[0, 0, 0]), np.arange(512, 1024, dtype=np.uint32)
    )


def test_port_validation_and_stream_handling():
    q = mx.zeros((1, 32, 64, 128), dtype=mx.bfloat16)
    k = mx.zeros((1, 1, 64, 128), dtype=mx.bfloat16)
    w = mx.zeros((1, 64, 32), dtype=mx.bfloat16)
    qd = mx.zeros((1, 32, 1, 128), dtype=mx.bfloat16)
    kd = mx.zeros((1, 1, 1024, 128), dtype=mx.bfloat16)
    wd = mx.zeros((1, 32), dtype=mx.bfloat16)
    sc = mx.zeros((1, 1, 2, 512), dtype=mx.bfloat16)

    # CPU streams rejected cleanly with ValueError.
    for cpu_arg in (mx.cpu, mx.Device(mx.cpu), mx.default_stream(mx.cpu)):
        with pytest.raises(ValueError):
            fast._port_dsa_indexer_scores(q, k, w, stream=cpu_arg)
        with pytest.raises(ValueError):
            fast._port_dsa_decode_scores(qd, kd, wd, stream=cpu_arg)
        with pytest.raises(ValueError):
            fast._port_dsa_topk_indices(sc, 512, stream=cpu_arg)

    # Mixed fp16 + bf16 promotes to fp32 -> rejected.
    with pytest.raises(ValueError):
        fast._port_dsa_indexer_scores(q, k.astype(mx.float16), w)
    with pytest.raises(ValueError):
        fast._port_dsa_decode_scores(qd, kd.astype(mx.float16), wd)

    # Unsupported shapes & invalid args.
    with pytest.raises(ValueError):
        fast._port_dsa_indexer_scores(mx.zeros((1, 8, 64, 128), dtype=mx.bfloat16), k, mx.zeros((1, 64, 8), dtype=mx.bfloat16))
    with pytest.raises(ValueError):
        fast._port_dsa_indexer_scores(q, mx.zeros((1, 1, 32, 128), dtype=mx.bfloat16), w)
    with pytest.raises(ValueError):
        fast._port_dsa_indexer_scores(q, k, w, mask_ratio=-1)
    with pytest.raises(ValueError):
        fast._port_dsa_indexer_scores(q, k, w, mask_ratio=4, mask_q_offset=-1)
    with pytest.raises(ValueError):
        fast._port_dsa_decode_scores(qd, mx.zeros((1, 1, 512, 128), dtype=mx.bfloat16), wd)
    with pytest.raises(ValueError):
        fast._port_dsa_decode_scores(qd, kd, mx.zeros((1, 2, 32), dtype=mx.bfloat16))
    with pytest.raises(ValueError):
        fast._port_dsa_topk_indices(sc, 1024)
    with pytest.raises(ValueError):
        fast._port_dsa_topk_indices(sc, 512, stream="not-a-stream")

    # Explicit GPU stream, Device, DeviceType, and with mx.stream(s2) context all work.
    s2 = mx.new_stream(mx.gpu)
    for gpu_arg in (mx.gpu, mx.Device(mx.gpu), s2):
        o1 = fast._port_dsa_indexer_scores(q, k, w, causal=False, stream=gpu_arg)
        o2 = fast._port_dsa_decode_scores(qd, kd, wd, stream=gpu_arg)
        o3 = fast._port_dsa_topk_indices(sc, 512, stream=gpu_arg)
        mx.eval(o1, o2, o3)

    with mx.stream(s2):
        assert fast._resolve_gpu_stream(None) == s2
        o1 = fast._port_dsa_indexer_scores(q, k, w, causal=False)
        o2 = fast._port_dsa_decode_scores(qd, kd, wd)
        o3 = fast._port_dsa_topk_indices(sc, 512)
        mx.eval(o1, o2, o3)
