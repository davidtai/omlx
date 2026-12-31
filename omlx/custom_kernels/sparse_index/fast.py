"""Sparse-attention index kernels: indexer scores and top-k selection."""

from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import Any

import mlx.core as mx

from .. import _metal_port
from .._loader import load_extension
from .._loader import native_stream_kwargs as _native_stream_kwargs

_DIR = Path(__file__).parent
_ext, _IMPORT_ERROR = load_extension(__package__, _DIR)

_QSA_FILE = "steel_dsa_indexer_score.h"
_DSA_DECODE_FILE = "dsa_indexer.metal"
_PORTED_KERNELS = {
    "qsa_indexer_scores": (_QSA_FILE, ("qwen4_qsa_indexer_score",)),
    "qsa_topk_indices": (_QSA_FILE, ("dspark_fp32_topk_indices",)),
    "dsa_indexer_scores": (_QSA_FILE, ("dsa_indexer_score",)),
    "dsa_decode_scores": (_DSA_DECODE_FILE, ("dsa_decode_scores_kernel",)),
    "dsa_topk_indices": (_QSA_FILE, ("dsa_topk_indices_16bit",)),
}


def _resolve_gpu_stream(stream):
    """Resolve ``stream`` (None, DeviceType, Device, or Stream) to a GPU
    ``mx.Stream``, or return ``None`` if it does not target the GPU."""
    if stream is None:
        stream_obj = mx.default_stream(mx.default_device())
    elif isinstance(stream, mx.Stream):
        stream_obj = stream
    elif isinstance(stream, mx.Device):
        stream_obj = mx.default_stream(stream)
    elif isinstance(stream, mx.DeviceType):
        stream_obj = mx.default_stream(mx.Device(stream))
    else:
        return None
    return stream_obj if stream_obj.device.type == mx.DeviceType.gpu else None


def is_native_available() -> bool:
    return _ext is not None


def import_error() -> Exception | None:
    return _IMPORT_ERROR


def has_symbol(name: str) -> bool:
    return hasattr(_ext, name)


def ported_kernels() -> frozenset[str]:
    """Kernel names backed by ``mx.fast.metal_kernel`` ports in this package."""
    return frozenset(_PORTED_KERNELS)


def has_kernel(name: str) -> bool:
    """True when ``name`` runs natively or through its ``metal_kernel`` port."""
    if has_symbol(name):
        return True
    return name in _PORTED_KERNELS and _metal_port.sources_present(
        _DIR, *_PORTED_KERNELS[name]
    )


def _probe_mask_fold(ext) -> bool:
    """True iff the built extension accepts the mask-fold kwargs.

    ``dsa_indexer_scores`` grew ``mask_ratio``/``mask_q_offset`` after the
    first native builds shipped. An older ``_ext`` parses no such kwargs, so
    passing them unconditionally raises ``TypeError`` for every caller —
    including GLM-5.2's historical unmasked path. Nanobind renders named
    args into ``__doc__``, so probe the signature once at import; callers
    on older builds keep the historical call signature and the mask is
    applied in a second pass with identical sentinel semantics.
    """
    fn = getattr(ext, "dsa_indexer_scores", None)
    if fn is None:
        return False
    doc = getattr(fn, "__doc__", None) or ""
    return "mask_ratio" in doc and "mask_q_offset" in doc


_EXT_MASK_FOLD = _probe_mask_fold(_ext)


def _probe_mma_score(ext) -> bool:
    """True iff the built extension exposes the v25 M2 MMA score kernel."""
    return getattr(ext, "dsa_indexer_scores_mma", None) is not None


_EXT_MMA_SCORE = _probe_mma_score(_ext)


def dsa_indexer_scores_mma(
    queries: mx.array,
    keys: mx.array,
    weights: mx.array,
    mask_ratio: int = 0,
    mask_q_offset: int = 0,
    *,
    stream=None,
) -> mx.array:
    """v25 M2 from-scratch MMA indexer scores (~1.37x over the Steel kernel).

    Serves ONLY bf16, H=64, D=128, weights rank 3 ([B, L, H]), non-causal;
    the extension raises on anything else — callers gate and fall back to
    ``dsa_indexer_scores``. Same fused pooled-ratio mask semantics
    (``mask_ratio``/``mask_q_offset``) and bit-exact output vs the Steel
    kernel. No slow-path fallback: requires a local extension build that
    exposes the symbol (probe with ``_EXT_MMA_SCORE``).
    """
    if not (_ext is not None and _EXT_MMA_SCORE):
        raise RuntimeError(
            "dsa_indexer_scores_mma requires a local extension build that "
            "exposes the v25 MMA score kernel"
        )
    return _ext.dsa_indexer_scores_mma(
        queries,
        keys,
        weights,
        mask_ratio=mask_ratio,
        mask_q_offset=mask_q_offset,
        **_native_stream_kwargs(stream),
    )


def dsa_indexer_scores(
    queries: mx.array,
    keys: mx.array,
    weights: mx.array,
    causal: bool = True,
    unused_causal_prefix_topk: int = 0,
    skip_causal_future_store: bool = False,
    causal_q_offset: int = -1,
    mask_ratio: int = 0,
    mask_q_offset: int = 0,
    *,
    stream=None,
) -> mx.array:
    """Head-summed DSA indexer scores.

    ``mask_ratio > 0`` folds the pooled-ratio causal mask into the kernel
    epilogue: pooled column ``c`` is masked for query row ``r`` iff
    ``c >= (mask_q_offset + r + 1) // mask_ratio`` and receives the
    ``finfo(dtype).min`` sentinel — bit-identical to applying
    ``mx.where(mask, scores, finfo.min)`` in a second pass. ``mask_ratio=0``
    (default) is the historical unmasked behavior. On extension builds
    predating the fold kwargs, the historical call signature is kept and
    the same mask is applied in a second pass with identical semantics.
    """
    if _ext is not None and _EXT_MASK_FOLD:
        return _ext.dsa_indexer_scores(
            queries,
            keys,
            weights,
            causal=causal,
            unused_causal_prefix_topk=unused_causal_prefix_topk,
            skip_causal_future_store=skip_causal_future_store,
            causal_q_offset=causal_q_offset,
            mask_ratio=mask_ratio,
            mask_q_offset=mask_q_offset,
            **_native_stream_kwargs(stream),
        )
    if _ext is None or not hasattr(_ext, "dsa_indexer_scores"):
        return _port_dsa_indexer_scores(
            queries,
            keys,
            weights,
            causal=causal,
            unused_causal_prefix_topk=unused_causal_prefix_topk,
            skip_causal_future_store=skip_causal_future_store,
            causal_q_offset=causal_q_offset,
            mask_ratio=mask_ratio,
            mask_q_offset=mask_q_offset,
            stream=stream,
        )
    # Older build without the mask-fold kwargs: keep the historical
    # call signature; the mask is applied in a second pass below.
    scores = _ext.dsa_indexer_scores(
        queries,
        keys,
        weights,
        causal=causal,
        unused_causal_prefix_topk=unused_causal_prefix_topk,
        skip_causal_future_store=skip_causal_future_store,
        causal_q_offset=causal_q_offset,
        **_native_stream_kwargs(stream),
    )
    if mask_ratio > 0:
        # Preserve the fused kernel's exact sentinel semantics on the
        # non-fused paths (same validity rule, same finfo.min sentinel).
        L = queries.shape[2]
        P = keys.shape[2]
        pool_idx = mx.arange(P)
        query_idx = mx.arange(mask_q_offset + 1, mask_q_offset + L + 1)
        mask = pool_idx < query_idx[:, None] // mask_ratio
        scores = mx.where(
            mask[None, None], scores, mx.finfo(scores.dtype).min
        )
    return scores


def dsa_decode_scores(
    queries: mx.array,
    keys: mx.array,
    weights: mx.array,
    fp32_scores: bool = False,
    *,
    stream=None,
) -> mx.array:
    if _ext is None or not hasattr(_ext, "dsa_decode_scores"):
        return _port_dsa_decode_scores(
            queries,
            keys,
            weights,
            fp32_scores=fp32_scores,
            stream=stream,
        )
    return _ext.dsa_decode_scores(
        queries,
        keys,
        weights,
        fp32_scores=fp32_scores,
        **_native_stream_kwargs(stream),
    )


def dsa_topk_indices(
    scores: mx.array,
    topk: int,
    bucketed: bool = False,
    causal_valid_prefix: bool = False,
    *,
    stream=None,
) -> mx.array:
    if _ext is not None and hasattr(_ext, "dsa_topk_indices"):
        return _ext.dsa_topk_indices(
            scores,
            topk,
            bucketed=bucketed,
            causal_valid_prefix=causal_valid_prefix,
            **_native_stream_kwargs(stream),
        )
    return _port_dsa_topk_indices(
        scores,
        topk,
        bucketed=bucketed,
        causal_valid_prefix=causal_valid_prefix,
        stream=stream,
    )


def fp32_topk_indices(
    scores: mx.array,
    topk: int = 512,
    *,
    stream=None,
) -> mx.array:
    if _ext is None or not hasattr(_ext, "fp32_topk_indices"):
        raise RuntimeError("fp32_topk_indices native kernel is unavailable")
    return _ext.fp32_topk_indices(
        scores,
        topk,
        **_native_stream_kwargs(stream),
    )


def qsa_indexer_scores(
    queries: mx.array,
    pooled_keys: mx.array,
    mask_ratio: int = 4,
    mask_q_offset: int = 0,
    *,
    stream=None,
) -> mx.array:
    """Fused, fp32 Qwen4 QSA block scores for the M3 prefill geometry.

    ``queries`` is ``[1, 4, M, 128]`` and ``pooled_keys`` is
    ``[1, 1, N, 128]`` in matching bf16/fp16. The result is fp32
    ``[1, M, N]`` after head-summed ReLU, ``1/sqrt(128)`` scaling, and the
    pooled-causal mask. The dedicated ABI intentionally has no implicit
    fallback; ``qsa_fast`` owns the portable float32 fallback.
    """
    if _ext is None or not hasattr(_ext, "qsa_indexer_scores"):
        return _port_qsa_indexer_scores(
            queries,
            pooled_keys,
            mask_ratio=mask_ratio,
            mask_q_offset=mask_q_offset,
            stream=stream,
        )
    return _ext.qsa_indexer_scores(
        queries,
        pooled_keys,
        mask_ratio=mask_ratio,
        mask_q_offset=mask_q_offset,
        **_native_stream_kwargs(stream),
    )


def qsa_topk_indices(
    scores: mx.array,
    topk: int = 512,
    *,
    stream=None,
) -> mx.array:
    """Select Qwen4's top 512 block indices from fp32 ``[1, M, N]`` scores.

    The native radix path returns only ``[1, M, 512]`` uint32 indices, avoiding
    the full-width index allocation made by ``mx.argpartition``. Exact cutoff
    ties retain their highest-index members, matching the set selected by the
    portable QSA expression. The ABI is deliberately fixed to ``topk=512`` and
    fails closed when the rebuilt extension or production geometry is absent.
    """
    if _ext is None or not hasattr(_ext, "qsa_topk_indices"):
        return _port_qsa_topk_indices(scores, topk, stream=stream)
    return _ext.qsa_topk_indices(
        scores,
        topk,
        **_native_stream_kwargs(stream),
    )


_QSA_HEADER = """
struct OMLXDSATopKParams {
  int rows;
  int L;
  int K;
  int topk;
  bool causal_valid_prefix;
};
"""

_QSA_SCORE_PROLOGUE = """\
  const int omlx_M = Q_shape[2];
  const int omlx_N = K_shape[2];
  const int omlx_D = Q_shape[3];
  const GEMMParams omlx_params = {
      omlx_M, omlx_N, omlx_D, omlx_D, omlx_D, omlx_N,
      (omlx_N + BN - 1) / BN, (omlx_M + BM - 1) / BM,
      int64_t(Q_shape[1]) * omlx_M * omlx_D, int64_t(omlx_N) * omlx_D,
      int64_t(omlx_M) * omlx_N, 0, omlx_D / BK, 1};
  const thread GEMMParams* params = &omlx_params;
  uint simd_lane_id = thread_index_in_simdgroup;
  uint simd_group_id = simdgroup_index_in_threadgroup;
  uint3 tid = threadgroup_position_in_grid;
  uint3 lid = thread_position_in_threadgroup;
"""

_QSA_TOPK_PROLOGUE = """\
  const OMLXDSATopKParams omlx_params = {
      scores_shape[1], scores_shape[1], scores_shape[2], TOPK, false};
  const thread OMLXDSATopKParams* params = &omlx_params;
  uint tid = thread_position_in_threadgroup.x;
  uint row = threadgroup_position_in_grid.x;
"""


_DSA_SCORE_PROLOGUE = """\
  const int omlx_M = Q_shape[2];
  const int omlx_N = K_shape[2];
  const int omlx_D = Q_shape[3];
  const int H = Q_shape[1];
  const bool skip_causal_future_store = omlx_skip_future != 0;
  const GEMMParams omlx_params = {
      omlx_M, omlx_N, omlx_D, omlx_D, omlx_D, omlx_N,
      (omlx_N + BN - 1) / BN, (omlx_M + BM - 1) / BM,
      int64_t(H) * omlx_M * omlx_D, int64_t(omlx_N) * omlx_D,
      int64_t(omlx_M) * omlx_N, 0, omlx_D / BK, 1};
  const thread GEMMParams* params = &omlx_params;
  uint simd_lane_id = thread_index_in_simdgroup;
  uint simd_group_id = simdgroup_index_in_threadgroup;
  uint3 tid = threadgroup_position_in_grid;
  uint3 lid = thread_position_in_threadgroup;
"""

_DSA_TOPK_PROLOGUE = """\
  const int omlx_L = scores_shape[2];
  const int omlx_K = scores_shape[3];
  const int omlx_rows = scores_shape[0] * omlx_L;
  const OMLXDSATopKParams omlx_params = {
      omlx_rows, omlx_L, omlx_K, TOPK, CAUSAL_VALID_PREFIX};
  const thread OMLXDSATopKParams* params = &omlx_params;
  uint tid = thread_position_in_threadgroup.x;
  uint row = threadgroup_position_in_grid.x;
"""

_DSA_DECODE_PROLOGUE = """\
  const int omlx_S = K_shape[2];
  const int64_t omlx_k_row_stride = int64_t(K_shape[3]);
  const int64_t omlx_k_batch_stride =
      K_shape[0] == 1 ? 0 : int64_t(omlx_S) * omlx_k_row_stride;
  const OMLXDSADecodeParams params = {
      omlx_S, omlx_k_batch_stride, omlx_k_row_stride};
  uint3 tid = threadgroup_position_in_grid;
  uint3 lid3 = thread_position_in_threadgroup;
  uint simd_lane = thread_index_in_simdgroup;
  uint simd_id = simdgroup_index_in_threadgroup;
"""


@functools.cache
def _qsa_kernel(
    kernel: str, prologue: str, input_names: tuple[str, ...], output_name: str
):
    return mx.fast.metal_kernel(
        name="omlx_" + kernel,
        input_names=list(input_names),
        output_names=[output_name],
        source=prologue + _metal_port.kernel_body(_DIR, _QSA_FILE, kernel),
        header=_metal_port.kernel_header(_DIR, _QSA_FILE) + _QSA_HEADER,
    )


@functools.cache
def _dsa_decode_kernel():
    return mx.fast.metal_kernel(
        name="omlx_dsa_decode_scores_kernel",
        input_names=["Q", "K", "W"],
        output_names=["OUT"],
        source=_DSA_DECODE_PROLOGUE
        + _metal_port.kernel_body(_DIR, _DSA_DECODE_FILE, "dsa_decode_scores_kernel"),
        header=_metal_port.kernel_header(_DIR, _DSA_DECODE_FILE),
    )


def _port_dsa_indexer_scores(
    queries: mx.array,
    keys: mx.array,
    weights: mx.array,
    causal: bool = True,
    unused_causal_prefix_topk: int = 0,
    skip_causal_future_store: bool = False,
    causal_q_offset: int = -1,
    mask_ratio: int = 0,
    mask_q_offset: int = 0,
    *,
    stream=None,
) -> mx.array:
    if queries.ndim != 4 or keys.ndim != 4 or weights.ndim not in (3, 4):
        raise ValueError(
            "[sparse_index.dsa_indexer_scores] expected q/k rank 4 and "
            f"weights rank 3 or 4, got {queries.shape}, {keys.shape}, "
            f"{weights.shape}."
        )
    if keys.shape[1] != 1:
        raise ValueError(
            "[sparse_index.dsa_indexer_scores] keys must have a singleton "
            "indexer head axis."
        )
    weights_lh = weights.ndim == 3
    if weights_lh:
        weights_match = (
            weights.shape[1] == queries.shape[2]
            and weights.shape[2] == queries.shape[1]
        )
    else:
        weights_match = (
            weights.shape[1] == queries.shape[1]
            and weights.shape[2] == queries.shape[2]
            and weights.shape[3] == 1
        )
    if (
        queries.shape[0] != keys.shape[0]
        or queries.shape[0] != weights.shape[0]
        or not weights_match
        or queries.shape[3] != keys.shape[3]
    ):
        raise ValueError(
            "[sparse_index.dsa_indexer_scores] incompatible q, k, weights "
            f"shapes: {queries.shape}, {keys.shape}, {weights.shape}."
        )
    final_type = mx.result_type(queries, keys, weights)
    if final_type not in (mx.float16, mx.bfloat16):
        raise ValueError(
            "[sparse_index.dsa_indexer_scores] expected float16 or bfloat16 "
            f"inputs, got {final_type}."
        )
    if unused_causal_prefix_topk < 0:
        raise ValueError(
            "[sparse_index.dsa_indexer_scores] unused_causal_prefix_topk must "
            f"be non-negative, got {unused_causal_prefix_topk}."
        )
    if causal_q_offset < -1:
        raise ValueError(
            "[sparse_index.dsa_indexer_scores] causal_q_offset must be -1 or "
            f"non-negative, got {causal_q_offset}."
        )
    if mask_ratio < 0:
        raise ValueError(
            "[sparse_index.dsa_indexer_scores] mask_ratio must be non-negative "
            f"(0 disables the fused pooled-causal mask), got {mask_ratio}."
        )
    if mask_ratio > 0 and mask_q_offset < 0:
        raise ValueError(
            "[sparse_index.dsa_indexer_scores] mask_q_offset must be "
            f"non-negative when mask_ratio > 0, got {mask_q_offset}."
        )
    stream_obj = _resolve_gpu_stream(stream)
    if (
        stream_obj is None
        or queries.shape[1] not in (16, 32, 64)
        or queries.shape[3] != 128
        or keys.shape[2] < 64
    ):
        raise ValueError(
            "[sparse_index.dsa_indexer_scores] unsupported M3 GLM shape."
        )
    b, _, m, _ = queries.shape
    n = keys.shape[2]
    if b == 0 or m == 0:
        return mx.zeros((b, 1, m, n), dtype=final_type, stream=stream_obj)
    q = queries.astype(final_type) if queries.dtype != final_type else queries
    k = keys.astype(final_type) if keys.dtype != final_type else keys
    w = weights.astype(final_type) if weights.dtype != final_type else weights

    bm, bn, bk, wm, wn = 64, 64, 16, 2, 2
    threads = wm * wn * 32
    tiles_m = (m + bm - 1) // bm
    tiles_n = (n + bn - 1) // bn
    key = ("dsa_indexer_scores", str(final_type), bool(causal), bool(weights_lh))
    if _metal_port.failed(key):
        raise RuntimeError("dsa_indexer_scores metal_kernel port failed")
    (scores,) = _qsa_kernel(
        "dsa_indexer_score",
        _DSA_SCORE_PROLOGUE,
        (
            "Q",
            "K",
            "W",
            "unused_causal_prefix_topk",
            "omlx_skip_future",
            "causal_q_offset",
            "mask_ratio",
            "mask_q_offset",
        ),
        "O",
    )(
        inputs=[
            q,
            k,
            w,
            mx.array(int(unused_causal_prefix_topk), dtype=mx.int32),
            mx.array(1 if skip_causal_future_store else 0, dtype=mx.int32),
            mx.array(int(causal_q_offset), dtype=mx.int32),
            mx.array(int(mask_ratio), dtype=mx.int32),
            mx.array(int(mask_q_offset), dtype=mx.int32),
        ],
        template=[
            ("T", final_type),
            ("BM", bm),
            ("BN", bn),
            ("BK", bk),
            ("WM", wm),
            ("WN", wn),
            ("do_causal", bool(causal)),
            ("weights_lh", bool(weights_lh)),
        ],
        grid=(tiles_n * threads, tiles_m, b),
        threadgroup=(threads, 1, 1),
        output_shapes=[(b, 1, m, n)],
        output_dtypes=[final_type],
        stream=stream_obj,
    )
    if not _metal_port.prove(key, scores):
        raise RuntimeError("dsa_indexer_scores metal_kernel port failed")
    return scores


def _port_dsa_decode_scores(
    queries: mx.array,
    keys: mx.array,
    weights: mx.array,
    fp32_scores: bool = False,
    *,
    stream=None,
) -> mx.array:
    if queries.ndim != 4 or keys.ndim != 4 or weights.ndim not in (2, 3):
        raise ValueError(
            "[sparse_index.dsa_decode_scores] expected q/k rank 4 and weights "
            f"rank 2 or 3, got {queries.shape}, {keys.shape}, {weights.shape}."
        )
    if queries.shape[2] != 1:
        raise ValueError(
            "[sparse_index.dsa_decode_scores] decode kernel expects a single "
            "query position (q shape [B,H,1,D])."
        )
    final_type = mx.result_type(queries, keys, weights)
    if final_type not in (mx.float16, mx.bfloat16):
        raise ValueError(
            "[sparse_index.dsa_decode_scores] expected float16 or bfloat16 "
            f"inputs, got {final_type}."
        )
    stream_obj = _resolve_gpu_stream(stream)
    w = weights.astype(final_type) if weights.dtype != final_type else weights
    if w.ndim == 3:
        if w.shape[1] != 1:
            raise ValueError(
                "[sparse_index.dsa_decode_scores] unsupported shape/dtype/layout."
            )
        w = w.reshape(w.shape[0], w.shape[2])
    if (
        stream_obj is None
        or queries.shape[1] != 32
        or queries.shape[3] != 128
        or keys.shape[0] != queries.shape[0]
        or keys.shape[1] != 1
        or keys.shape[3] != 128
        or w.shape[0] != queries.shape[0]
        or w.shape[1] != 32
        or keys.shape[2] < 1024
    ):
        raise ValueError(
            "[sparse_index.dsa_decode_scores] unsupported shape/dtype/layout."
        )
    b = queries.shape[0]
    s_len = keys.shape[2]
    out_dtype = mx.float32 if fp32_scores else final_type
    if b == 0:
        return mx.zeros((0, 1, 1, s_len), dtype=out_dtype, stream=stream_obj)
    q = queries.astype(final_type) if queries.dtype != final_type else queries
    k = keys.astype(final_type) if keys.dtype != final_type else keys

    threads = 256
    blocks = (s_len + threads - 1) // threads
    key = ("dsa_decode_scores", str(final_type), bool(fp32_scores))
    if _metal_port.failed(key):
        raise RuntimeError("dsa_decode_scores metal_kernel port failed")
    (scores,) = _dsa_decode_kernel()(
        inputs=[q, k, w],
        template=[
            ("T", final_type),
            ("OutT", out_dtype),
            ("HEADS", 32),
            ("DIM", 128),
            ("THREADS", threads),
        ],
        grid=(blocks * threads, 1, b),
        threadgroup=(threads, 1, 1),
        output_shapes=[(b, 1, 1, s_len)],
        output_dtypes=[out_dtype],
        stream=stream_obj,
    )
    if not _metal_port.prove(key, scores):
        raise RuntimeError("dsa_decode_scores metal_kernel port failed")
    return scores


def _port_dsa_topk_indices(
    scores: mx.array,
    topk: int,
    bucketed: bool = False,
    causal_valid_prefix: bool = False,
    *,
    stream=None,
) -> mx.array:
    if scores.ndim != 4 or scores.shape[1] != 1:
        raise ValueError(
            "[sparse_index.dsa_topk_indices] expected scores with shape "
            f"[B, 1, L, K], got {scores.shape}."
        )
    if topk <= 0 or topk > scores.shape[-1]:
        raise ValueError(
            f"[sparse_index.dsa_topk_indices] invalid topk {topk} for scores "
            f"with shape {scores.shape}."
        )
    stream_obj = _resolve_gpu_stream(stream)
    if (
        stream_obj is None
        or scores.dtype not in (mx.float16, mx.bfloat16)
        or topk not in (512, 2048)
        or scores.shape[-1] < topk
    ):
        raise ValueError(
            "[sparse_index.dsa_topk_indices] unsupported M3 GLM shape."
        )
    b, _, length, _ = scores.shape
    rows = b * length
    if rows == 0:
        return mx.zeros((b, 1, length, topk), dtype=mx.uint32, stream=stream_obj)
    threads = 1024
    key = (
        "dsa_topk_indices",
        str(scores.dtype),
        int(topk),
        bool(bucketed),
        bool(causal_valid_prefix),
    )
    if _metal_port.failed(key):
        raise RuntimeError("dsa_topk_indices metal_kernel port failed")
    (indices,) = _qsa_kernel(
        "dsa_topk_indices_16bit",
        _DSA_TOPK_PROLOGUE,
        ("scores",),
        "out",
    )(
        inputs=[scores],
        template=[
            ("T", scores.dtype),
            ("O", mx.uint32),
            ("TOPK", int(topk)),
            ("THREADS", threads),
            ("bucketed_topk_output", bool(bucketed)),
            ("CAUSAL_VALID_PREFIX", bool(causal_valid_prefix)),
        ],
        grid=(rows * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(b, 1, length, int(topk))],
        output_dtypes=[mx.uint32],
        stream=stream_obj,
    )
    if not _metal_port.prove(key, indices):
        raise RuntimeError("dsa_topk_indices metal_kernel port failed")
    return indices


def _port_qsa_indexer_scores(
    queries: mx.array,
    pooled_keys: mx.array,
    mask_ratio: int = 4,
    mask_q_offset: int = 0,
    *,
    stream=None,
) -> mx.array:
    if (
        queries.ndim != 4
        or pooled_keys.ndim != 4
        or queries.dtype != pooled_keys.dtype
        or queries.dtype not in (mx.float16, mx.bfloat16)
        or mask_ratio != 4
        or mask_q_offset < 0
        or queries.shape[0] != 1
        or queries.shape[1] != 4
        or queries.shape[2] <= 0
        or queries.shape[3] != 128
        or pooled_keys.shape[:2] != (1, 1)
        or pooled_keys.shape[2] <= 0
        or pooled_keys.shape[3] != 128
    ):
        raise ValueError(
            "[sparse_index.qsa_indexer_scores] expected float16/bfloat16 q "
            "[1,4,M,128] and k [1,1,N,128], mask_ratio=4 and a non-negative "
            f"mask_q_offset; got {queries.shape}, {pooled_keys.shape}, "
            f"{mask_ratio} and {mask_q_offset}."
        )
    bm, bn, wm, wn = 64, 64, 2, 2
    rows, blocks, dim = queries.shape[2], pooled_keys.shape[2], queries.shape[3]
    (scores,) = _qsa_kernel(
        "qwen4_qsa_indexer_score",
        _QSA_SCORE_PROLOGUE,
        ("Q", "K", "mask_ratio", "mask_q_offset", "score_divisor"),
        "O",
    )(
        inputs=[
            queries,
            pooled_keys,
            mx.array(mask_ratio, dtype=mx.int32),
            mx.array(mask_q_offset, dtype=mx.int32),
            mx.array(math.sqrt(dim), dtype=mx.float32),
        ],
        template=[
            ("T", queries.dtype),
            ("BM", bm),
            ("BN", bn),
            ("BK", 16),
            ("WM", wm),
            ("WN", wn),
        ],
        grid=((blocks + bn - 1) // bn * wm * wn * 32, (rows + bm - 1) // bm, 1),
        threadgroup=(wm * wn * 32, 1, 1),
        output_shapes=[(1, rows, blocks)],
        output_dtypes=[mx.float32],
        stream=_native_stream_kwargs(stream)["stream"],
    )
    return scores


def _port_qsa_topk_indices(
    scores: mx.array,
    topk: int = 512,
    *,
    stream=None,
) -> mx.array:
    if (
        scores.ndim != 3
        or scores.shape[0] != 1
        or scores.shape[1] < 1
        or scores.dtype != mx.float32
        or topk != 512
        or scores.shape[2] < topk
    ):
        raise ValueError(
            "[sparse_index.qsa_topk_indices] expected FP32 scores "
            f"[1, M>=1, N>=512] and topk=512, got {scores.shape}, topk={topk}."
        )
    threads = 256
    rows = scores.shape[1]
    (indices,) = _qsa_kernel(
        "dspark_fp32_topk_indices", _QSA_TOPK_PROLOGUE, ("scores",), "out"
    )(
        inputs=[scores],
        template=[("TOPK", topk), ("THREADS", threads), ("HIGHEST_INDEX_TIES", True)],
        grid=(rows * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(1, rows, topk)],
        output_dtypes=[mx.uint32],
        stream=_native_stream_kwargs(stream)["stream"],
    )
    return indices


def msa_block_topk(
    idx_queries: mx.array,
    idx_keys: mx.array,
    *,
    q_start: int,
    scale: float,
    block_size: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    stream=None,
) -> mx.array:
    if _ext is not None:
        return _ext.msa_block_topk(
            idx_queries,
            idx_keys,
            q_start,
            scale,
            block_size,
            topk,
            init_blocks,
            local_blocks,
            **_native_stream_kwargs(stream),
        )
    raise RuntimeError("msa_block_topk native kernel is unavailable")


def __getattr__(name: str) -> Any:
    if _ext is not None and hasattr(_ext, name):
        return getattr(_ext, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    names = set(globals())
    if _ext is not None:
        names.update(dir(_ext))
    return sorted(names)
