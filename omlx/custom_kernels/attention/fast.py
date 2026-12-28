"""Attention kernels: sparse, block-mask, FA-256, decode SDPA and verify GEMM."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import mlx.core as mx

from .. import _metal_port
from .._loader import load_extension
from .._loader import native_stream_kwargs as _native_stream_kwargs

_DIR = Path(__file__).parent
_ext, _IMPORT_ERROR = load_extension(__package__, _DIR)

_SDPA_DECODE_FILE = "sdpa_decode_kernels.h"
_SPARSE_GQA_FILE = "steel_sparse_gqa_attention.h"
_PACKED_SPARSE_FILE = "steel_packed_sparse_attention.h"
_PACKED_SPARSE_METAL_FILE = "packed_sparse_attention.metal"
# Each entry maps a ported kernel name to ((filename, kernel_names, require_header), ...).
_PORTED_KERNELS = {
    "packed_sparse_attention": (
        (_PACKED_SPARSE_FILE, ("deepseek_v41_packed_attention",), True),
        (_PACKED_SPARSE_METAL_FILE, ("deepseek_v41_prefill_unpack_kv",), False),
    ),
    "sdpa_decode": (
        (
            _SDPA_DECODE_FILE,
            ("omlx_sdpa_decode", "omlx_sdpa_decode_2pass_1", "omlx_sdpa_decode_2pass_2"),
            True,
        ),
    ),
    "sparse_gqa_attention": (
        (_SPARSE_GQA_FILE, ("qwen4_qsa_sparse_gqa_attention",), True),
    ),
}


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
    if name not in _PORTED_KERNELS:
        return False
    return all(
        _metal_port.sources_present(_DIR, filename, kernels, header=need_header)
        for filename, kernels, need_header in _PORTED_KERNELS[name]
    )


NATIVE_AVAILABLE = _ext is not None


def sparse_mla_attention(
    q_latent: mx.array,
    q_pe: mx.array,
    kv_latent: mx.array,
    k_pe: mx.array,
    topk_indices: mx.array,
    scale: float,
    causal: bool = True,
    topk_valid_prefix: bool = False,
    causal_prefix_indices: bool = False,
    topk_length: mx.array | None = None,
    causal_prefix_rows: int = 0,
    *,
    sinks: mx.array | None = None,
    stream=None,
) -> mx.array:
    if _ext is not None:
        extra = {} if sinks is None else {"sinks": sinks}
        return _ext.sparse_mla_attention(
            q_latent,
            q_pe,
            kv_latent,
            k_pe,
            topk_indices,
            scale,
            causal=causal,
            topk_valid_prefix=topk_valid_prefix,
            causal_prefix_indices=causal_prefix_indices,
            topk_length=topk_length,
            causal_prefix_rows=causal_prefix_rows,
            **extra,
            **_native_stream_kwargs(stream),
        )
    raise RuntimeError("sparse_mla_attention native kernel is unavailable")


def block_mask_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    block_mask: mx.array,
    block_token_mask: mx.array,
    scale: float,
    causal: bool = True,
    *,
    sinks: mx.array | None = None,
    stream=None,
) -> mx.array:
    if _ext is not None and hasattr(_ext, "block_mask_attention"):
        extra = {} if sinks is None else {"sinks": sinks}
        return _ext.block_mask_attention(
            q,
            k,
            v,
            block_mask,
            block_token_mask,
            scale,
            causal=causal,
            **extra,
            **_native_stream_kwargs(stream),
        )
    raise RuntimeError("block_mask_attention native kernel is unavailable")


def compressed_sparse_attention(
    q: mx.array,
    local_kv: mx.array,
    pooled: mx.array,
    topk_indices: mx.array,
    sinks: mx.array,
    scale: float,
    q_offset: int,
    compress_ratio: int,
    local_window: int,
    *,
    stream=None,
) -> mx.array:
    if _ext is not None and hasattr(_ext, "compressed_sparse_attention"):
        return _ext.compressed_sparse_attention(
            q,
            local_kv,
            pooled,
            topk_indices,
            sinks,
            scale,
            q_offset,
            compress_ratio,
            local_window,
            **_native_stream_kwargs(stream),
        )
    raise RuntimeError("compressed_sparse_attention native kernel is unavailable")


def packed_sparse_attention(
    q: mx.array,
    local_kv: mx.array,
    pooled: mx.array,
    topk_indices: mx.array,
    sinks: mx.array,
    scale: float,
    q_offset: int,
    compress_ratio: int,
    local_window: int,
    *,
    stream=None,
) -> mx.array:
    if _ext is not None and hasattr(_ext, "packed_sparse_attention"):
        return _ext.packed_sparse_attention(
            q,
            local_kv,
            pooled,
            topk_indices,
            sinks,
            scale,
            q_offset,
            compress_ratio,
            local_window,
            **_native_stream_kwargs(stream),
        )
    return _port_packed_sparse_attention(
        q,
        local_kv,
        pooled,
        topk_indices,
        sinks,
        scale,
        q_offset,
        compress_ratio,
        local_window,
        stream=stream,
    )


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


# Overload of deepseek_v41_bf16_row_slice for thread-address-space params
# constructed in the metal_kernel prologue (identical body to the constant*
# overload in steel_packed_sparse_attention.h).
_PACKED_SPARSE_THREAD_OVERLOAD = """\
template <typename T>
METAL_FUNC uint4 deepseek_v41_bf16_row_slice(
    int k_pos,
    const thread DeepseekV4SparseAttentionParams* params,
    const device uchar* local_base,
    const device uchar* pooled_base,
    int d) {
  if (k_pos < 0) return uint4(0);
  const bool is_pooled = k_pos >= params->localL;
  const device uchar* row = is_pooled
      ? pooled_base + size_t(k_pos - params->localL) * params->Pooled_strides[1]
      : local_base + size_t(k_pos) * params->Local_strides[2];
  return *reinterpret_cast<const device uint4*>(
      reinterpret_cast<const device T*>(row) + d);
}
"""

_PACKED_SPARSE_UNPACK_PROLOGUE = """\
  const int omlx_pooledL = omlx_meta[4];
  const DeepseekV4SparseAttentionParams omlx_params = {
      omlx_meta[0], omlx_meta[1], omlx_meta[2], omlx_meta[3], omlx_pooledL,
      omlx_meta[5], omlx_meta[6], omlx_meta[7], omlx_meta[8], 0.0f,
      {0, 0, 0},
      {local_strides[0],
       local_shape[1] == 1 ? 0 : local_strides[1],
       local_strides[2]},
      {omlx_pooledL > 0 ? pooled_strides[0] : 0,
       omlx_pooledL > 0 ? pooled_strides[1] : 0},
      {0, 0, 0},
      {0, 0, 0}};
  const thread DeepseekV4SparseAttentionParams* params = &omlx_params;
  uint index = thread_position_in_grid.x;
"""

_PACKED_SPARSE_PROLOGUE = """\
  const int omlx_B = omlx_meta[0];
  const int omlx_H = omlx_meta[1];
  const int omlx_qL = omlx_meta[2];
  const int omlx_localL = omlx_meta[3];
  const int omlx_pooledL = omlx_meta[4];
  const int omlx_topk = omlx_meta[5];
  const DeepseekV4SparseAttentionParams omlx_params = {
      omlx_B, omlx_H, omlx_qL, omlx_localL, omlx_pooledL, omlx_topk,
      omlx_meta[6], omlx_meta[7], omlx_meta[8],
      omlx_scale,
      {Q_strides[0], Q_strides[1], Q_strides[2]},
      {LocalKV_strides[0],
       LocalKV_shape[1] == 1 ? 0 : LocalKV_strides[1],
       LocalKV_strides[2]},
      {omlx_pooledL > 0 ? PooledKV_strides[0] : 0,
       omlx_pooledL > 0 ? PooledKV_strides[1] : 0},
      {omlx_topk > 0 ? Topk_strides[0] : 0,
       (omlx_topk > 0 && Topk_shape[1] != 1) ? Topk_strides[1] : 0,
       omlx_topk > 0 ? Topk_strides[2] : 0},
      {int64_t(omlx_H) * omlx_qL * 512,
       int64_t(omlx_qL) * 512,
       int64_t(512)}};
  const thread DeepseekV4SparseAttentionParams* params = &omlx_params;
  uint simd_lane_id = thread_index_in_simdgroup;
  uint simd_group_id = simdgroup_index_in_threadgroup;
  uint3 tid = threadgroup_position_in_grid;
"""


def _match_aot_precise_math(src: str, *, require_div: bool = False) -> str:
    """Match the AOT metallib's ``-fno-fast-math`` precise fp32 math inside
    ``mx.fast.metal_kernel`` (which compiles with ``MTLMathFloatingPointFunctionsFast``)."""
    out = src.replace("metal::exp(", "metal::precise::exp(")
    if out == src:
        raise RuntimeError(
            "packed_sparse_attention source missing expected metal::exp calls"
        )
    if require_div:
        div_out = out.replace("return x / y;", "return metal::precise::divide(x, y);")
        if div_out == out:
            raise RuntimeError(
                "packed_sparse_attention header missing expected DeepseekV41SparseDivOp"
            )
        out = div_out
    return out


@functools.cache
def _packed_sparse_header() -> str:
    hdr = _metal_port.kernel_header(_DIR, _PACKED_SPARSE_FILE)
    if hdr is None:
        raise RuntimeError("packed_sparse_attention kernel headers are unavailable")
    hdr = _match_aot_precise_math(hdr, require_div=True)
    return hdr + "\n" + _PACKED_SPARSE_THREAD_OVERLOAD


@functools.cache
def _packed_sparse_unpack_kernel():
    body = _metal_port.kernel_body(
        _DIR, _PACKED_SPARSE_METAL_FILE, "deepseek_v41_prefill_unpack_kv"
    )
    if body is None:
        raise RuntimeError("deepseek_v41_prefill_unpack_kv source is unavailable")
    return mx.fast.metal_kernel(
        name="omlx_deepseek_v41_prefill_unpack_kv",
        input_names=["local", "pooled", "omlx_meta"],
        output_names=["local_dense", "pooled_dense"],
        source=_PACKED_SPARSE_UNPACK_PROLOGUE + body,
        header=_packed_sparse_header(),
        ensure_row_contiguous=False,
    )


@functools.cache
def _packed_sparse_kernel():
    kernel = "deepseek_v41_packed_attention"
    body = _metal_port.kernel_body(_DIR, _PACKED_SPARSE_FILE, kernel)
    if body is None:
        raise RuntimeError("deepseek_v41_packed_attention source is unavailable")
    body = _match_aot_precise_math(body)
    return mx.fast.metal_kernel(
        name="omlx_" + kernel,
        input_names=[
            "Q",
            "LocalKV",
            "PooledKV",
            "Topk",
            "Sinks",
            "omlx_meta",
            "omlx_scale",
        ],
        output_names=["O"],
        source=_PACKED_SPARSE_PROLOGUE + body,
        header=_packed_sparse_header(),
        ensure_row_contiguous=False,
    )


def _port_packed_sparse_attention(
    q: mx.array,
    local_kv: mx.array,
    pooled: mx.array,
    topk_indices: mx.array,
    sinks: mx.array,
    scale: float,
    q_offset: int,
    compress_ratio: int,
    local_window: int,
    *,
    stream=None,
) -> mx.array:
    if (
        q.ndim != 4
        or local_kv.ndim != 4
        or pooled.ndim != 3
        or topk_indices.ndim != 4
        or sinks.ndim != 1
    ):
        raise ValueError(
            "[attention.packed_sparse_attention] incompatible ranks: "
            f"{q.shape}, {local_kv.shape}, {pooled.shape}, "
            f"{topk_indices.shape}, {sinks.shape}."
        )
    if (
        q.shape[0] != local_kv.shape[0]
        or q.shape[0] != pooled.shape[0]
        or q.shape[0] != topk_indices.shape[0]
        or q.shape[1] != 64
        or q.shape[3] != 512
        or local_kv.shape[1] != 1
        or local_kv.shape[3] != 528
        or pooled.shape[2] != 288
        or topk_indices.shape[1] != 1
        or topk_indices.shape[2] != q.shape[2]
        or sinks.shape[0] != q.shape[1]
    ):
        raise ValueError(
            "[attention.packed_sparse_attention] incompatible shapes: "
            f"{q.shape}, {local_kv.shape}, {pooled.shape}, "
            f"{topk_indices.shape}, {sinks.shape}."
        )
    if topk_indices.dtype != mx.uint32:
        raise ValueError(
            "[attention.packed_sparse_attention] topk_indices must be uint32, "
            f"got {topk_indices.dtype}."
        )
    if q.dtype != mx.bfloat16:
        raise ValueError(
            "[attention.packed_sparse_attention] expected bf16 queries, "
            f"got {q.dtype}."
        )
    stream_obj = _resolve_gpu_stream(stream)
    if (
        stream_obj is None
        or local_kv.dtype != mx.uint8
        or pooled.dtype != mx.uint8
        or q.shape[2] <= 1
        or local_kv.shape[2] < q.shape[2]
        or q_offset < 0
        or compress_ratio <= 0
        or local_window <= 0
    ):
        raise ValueError(
            "[attention.packed_sparse_attention] unsupported DeepSeek V4.1 "
            "packed attention shape."
        )

    B, H, qL, dim = q.shape
    localL = local_kv.shape[2]
    pooledL = pooled.shape[1]
    topkN = topk_indices.shape[3]
    wm = 8

    # Match packed_sparse_attention.cpp:150-166 exactly.
    direct_q = qL > 8
    unpack_bytes = B * (localL + max(pooledL, 1)) * dim * 2
    unpack_budget = min(512 * 1024 * 1024, max(80 * 1024 * 1024, qL * 80 * 1024))
    unpack_kv = qL >= 256 and unpack_bytes <= unpack_budget

    sinks_f32 = mx.contiguous(sinks.astype(mx.float32), stream=stream_obj)
    meta = mx.array(
        [
            B,
            H,
            qL,
            localL,
            pooledL,
            topkN,
            int(local_window),
            int(compress_ratio),
            int(q_offset),
        ],
        dtype=mx.int32,
    )
    pooled_arg = (
        pooled if pooled.size else mx.zeros((1, 1, 288), dtype=mx.uint8)
    )
    if topk_indices.size == 0:
        topk_arg = mx.zeros((1, 1, 1, 8), dtype=mx.uint32)
    elif topk_indices.size < 8:
        # mx.fast.metal_kernel binds tiny arrays in constant address space,
        # while the native body declares `const device IndexT* topk_base`.
        pad = (8 + B * qL - 1) // (B * qL) - topkN
        topk_arg = mx.pad(topk_indices, [(0, 0), (0, 0), (0, 0), (0, max(pad, 1))])
    else:
        topk_arg = topk_indices

    if unpack_kv:
        local_dense, pooled_dense = _packed_sparse_unpack_kernel()(
            inputs=[local_kv, pooled_arg, meta],
            grid=(B * (localL + pooledL) * dim, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(B, 1, localL, dim), (B, max(pooledL, 1), dim)],
            output_dtypes=[mx.bfloat16, mx.bfloat16],
            stream=stream_obj,
        )
        local_in = local_dense.view(mx.uint8)
        pooled_in = pooled_dense.view(mx.uint8)
    else:
        local_in = local_kv
        pooled_in = pooled_arg

    (out,) = _packed_sparse_kernel()(
        inputs=[
            q,
            local_in,
            pooled_in,
            topk_arg,
            sinks_f32,
            meta,
            mx.array(scale, dtype=mx.float32),
        ],
        template=[
            ("T", mx.bfloat16),
            ("BK", 64),
            ("DC", 32),
            ("H", 64),
            ("D", 512),
            ("WM", wm),
            ("IndexT", mx.uint32),
            ("AccumType", mx.float32),
            ("DirectQ", direct_q),
            ("UnpackedKV", unpack_kv),
        ],
        grid=(qL * 32, B * wm, 1),
        threadgroup=(32, wm, 1),
        output_shapes=[q.shape],
        output_dtypes=[mx.bfloat16],
        stream=stream_obj,
    )
    return out


def sparse_gqa_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    selected_blocks: mx.array,
    scale: float,
    q_offset: int,
    *,
    key_tile: int = 128,
    dimension_tile: int = 32,
    stream=None,
) -> mx.array:
    """Exact Qwen4 main GQA over query-specific selected cache rows.

    The narrow native ABI consumes 512 chronological uint32 block IDs directly,
    expands each to four tokens, appends the causal tail in-kernel, and
    keeps QK scores, online softmax state, and the weighted output in fp32.
    It supports the batch-one ``16q/2kv/D256`` and ``24q/2kv/D256`` Qwen4
    geometries; callers own the portable gathered fallback for every other shape.
    """

    if _ext is None or not hasattr(_ext, "sparse_gqa_attention"):
        return _port_sparse_gqa_attention(
            queries,
            keys,
            values,
            selected_blocks,
            scale,
            q_offset,
            key_tile,
            dimension_tile,
            stream=stream,
        )
    return _ext.sparse_gqa_attention(
        queries,
        keys,
        values,
        selected_blocks,
        scale,
        q_offset,
        key_tile,
        dimension_tile,
        **_native_stream_kwargs(stream),
    )


_SPARSE_GQA_TILES = ((32, 128), (32, 256), (64, 64), (64, 128))

_SPARSE_GQA_PROLOGUE = """\
  const Qwen4QSASparseGQAParams omlx_params = {
      1, Q_shape[1], K_shape[1], Q_shape[2], K_shape[2], Topk_shape[3],
      Q_shape[1] / K_shape[1], omlx_q_offset, omlx_scale,
      {Q_strides[0], Q_strides[1], Q_strides[2]},
      {K_strides[0], K_strides[1], K_strides[2]},
      {V_strides[0], V_strides[1], V_strides[2]},
      {Topk_strides[0], Topk_strides[1], Topk_strides[2]},
      {int64_t(Q_shape[1]) * Q_shape[2] * Q_shape[3],
       int64_t(Q_shape[2]) * Q_shape[3],
       int64_t(Q_shape[3])}};
  const thread Qwen4QSASparseGQAParams* params = &omlx_params;
  uint simd_lane_id = thread_index_in_simdgroup;
  uint simd_group_id = simdgroup_index_in_threadgroup;
  uint3 tid = threadgroup_position_in_grid;
"""


@functools.cache
def _sparse_gqa_kernel():
    kernel = "qwen4_qsa_sparse_gqa_attention"
    return mx.fast.metal_kernel(
        name="omlx_" + kernel,
        input_names=["Q", "K", "V", "Topk", "omlx_scale", "omlx_q_offset"],
        output_names=["O"],
        source=_SPARSE_GQA_PROLOGUE
        + _metal_port.kernel_body(_DIR, _SPARSE_GQA_FILE, kernel),
        header=_metal_port.kernel_header(_DIR, _SPARSE_GQA_FILE),
        ensure_row_contiguous=False,
    )


def _port_sparse_gqa_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    selected_blocks: mx.array,
    scale: float,
    q_offset: int,
    key_tile: int,
    dimension_tile: int,
    *,
    stream=None,
) -> mx.array:
    if (
        queries.dtype not in (mx.float16, mx.bfloat16)
        or keys.dtype != queries.dtype
        or values.dtype != queries.dtype
        or queries.ndim != 4
        or keys.ndim != 4
        or selected_blocks.dtype != mx.uint32
        or queries.shape[0] != 1
        or queries.shape[1] not in (16, 24)
        or queries.shape[2] <= 0
        or queries.shape[3] != 256
        or keys.shape[0] != 1
        or keys.shape[1] != 2
        or keys.shape[3] != 256
        or values.shape != keys.shape
        or selected_blocks.shape != (1, 1, queries.shape[2], 512)
        or q_offset < 0
        or q_offset + queries.shape[2] > keys.shape[2]
        or (dimension_tile, key_tile) not in _SPARSE_GQA_TILES
    ):
        raise ValueError(
            "[attention.sparse_gqa_attention] expected q=[1,16|24,M,256], "
            "k/v=[1,2,K,256], uint32 selected blocks=[1,1,M,512], q_offset>=0, "
            "(BK,DC) in {(128,32),(256,32),(64,64),(128,64)}; got "
            f"{queries.shape}, {keys.shape}, {values.shape}, "
            f"{selected_blocks.shape}."
        )
    query_rows, kv_heads = queries.shape[2], keys.shape[1]
    wm = 2
    (out,) = _sparse_gqa_kernel()(
        inputs=[
            queries,
            keys,
            values,
            selected_blocks,
            mx.array(scale, dtype=mx.float32),
            mx.array(q_offset, dtype=mx.int32),
        ],
        template=[
            ("T", queries.dtype),
            ("BK", key_tile),
            ("DC", dimension_tile),
            ("GQA", queries.shape[1] // kv_heads),
            ("H_PAD", 16),
            ("D", 256),
            ("WM", wm),
            ("IndexT", mx.uint32),
            ("AccumType", mx.float32),
        ],
        grid=(query_rows * 32, kv_heads * wm, 1),
        threadgroup=(32, wm, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
        stream=_native_stream_kwargs(stream)["stream"],
    )
    return out


def roll_rows(
    x: mx.array,
    shifts: mx.array,
    axis: int,
    length: int,
    max_shift: int,
    *,
    stream=None,
) -> mx.array:
    if _ext is None or not hasattr(_ext, "roll_rows"):
        raise RuntimeError("roll_rows native kernel is unavailable")
    return _ext.roll_rows(
        x,
        shifts,
        axis,
        length,
        max_shift,
        **_native_stream_kwargs(stream),
    )


def rowwise_gemm(
    lhs: mx.array,
    rhs: mx.array,
    transpose_rhs: bool,
    *,
    stream=None,
) -> mx.array:
    if _ext is None or not hasattr(_ext, "rowwise_gemm"):
        raise RuntimeError("rowwise_gemm native kernel is unavailable")
    return _ext.rowwise_gemm(
        lhs,
        rhs,
        transpose_rhs,
        **_native_stream_kwargs(stream),
    )


def ring_gemm(
    lhs: mx.array,
    source: mx.array,
    indices: mx.array,
    transpose_rhs: bool,
    *,
    stream=None,
) -> mx.array:
    if _ext is None or not hasattr(_ext, "ring_gemm"):
        raise RuntimeError("ring_gemm native kernel is unavailable")
    return _ext.ring_gemm(
        lhs,
        source,
        indices,
        transpose_rhs,
        **_native_stream_kwargs(stream),
    )


# Extensions built before the chunked-dispatch fix (issue #2225) reject the
# dispatch_budget kwarg, so only forward it when the rebuilt binding is
# present; those older builds keep the single-dispatch behavior.
_EXT_HAS_FA256_DISPATCH_BUDGET = _ext is not None and hasattr(
    _ext, "FA256_HAS_DISPATCH_BUDGET"
)


def fa256_supports_dispatch_budget() -> bool:
    return _EXT_HAS_FA256_DISPATCH_BUDGET


def fa256_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    scale: float,
    causal: bool = True,
    q_block: int = 32,
    k_block: int = 8,
    dispatch_budget: int = 0,
    *,
    stream=None,
) -> mx.array:
    if _ext is not None and hasattr(_ext, "fa256_attention"):
        budget_kwargs: dict[str, int] = {}
        if _EXT_HAS_FA256_DISPATCH_BUDGET:
            budget_kwargs["dispatch_budget"] = int(dispatch_budget)
        return _ext.fa256_attention(
            q,
            k,
            v,
            scale,
            causal=causal,
            q_block=q_block,
            k_block=k_block,
            **budget_kwargs,
            **_native_stream_kwargs(stream),
        )
    raise RuntimeError("fa256_attention native kernel is unavailable")


_SDPA_DECODE_KV = """\
  const int N = keys_shape[2];
  const size_t k_head_stride =
      keys_shape[1] == 1 ? keys_strides[0] : keys_strides[1];
  const size_t k_seq_stride = keys_strides[2];
  const size_t v_head_stride =
      values_shape[1] == 1 ? values_strides[0] : values_strides[1];
  const size_t v_seq_stride = values_strides[2];
"""

_SDPA_DECODE_MASK_STRIDES = """\
  const int mask_kv_seq_stride = mask_shape[3] > 1 ? mask_strides[3] : 0;
  const int mask_q_seq_stride = mask_shape[2] > 1 ? mask_strides[2] : 0;
  const int mask_head_stride = mask_shape[1] > 1
      ? mask_strides[1]
      : (mask_shape[0] > 1 ? mask_strides[0] : 0);
"""

_SDPA_DECODE_MASK = {
    None: """\
  const device bool* bmask = nullptr;
  const device T* fmask = nullptr;
  const int mask_kv_seq_stride = 0;
  const int mask_q_seq_stride = 0;
  const int mask_head_stride = 0;
""",
    "bool": "  auto bmask = mask;\n  const device T* fmask = nullptr;\n"
    + _SDPA_DECODE_MASK_STRIDES,
    "float": "  const device bool* bmask = nullptr;\n  auto fmask = mask;\n"
    + _SDPA_DECODE_MASK_STRIDES,
}

_SDPA_DECODE_1PASS = """\
  const int gqa_factor = queries_shape[1] / keys_shape[1];
  const int num_q_heads = queries_shape[1];
  uint3 tid = threadgroup_position_in_grid;
  uint3 tpg = threadgroups_per_grid;
  uint simd_gid = simdgroup_index_in_threadgroup;
  uint simd_lid = thread_index_in_simdgroup;
"""

_SDPA_DECODE_2PASS_1 = """\
  uint3 tptg = threads_per_threadgroup;
  uint3 tidtg = thread_position_in_threadgroup;
  uint3 tid = threadgroup_position_in_grid;
  uint3 tpg = threadgroups_per_grid;
  uint simd_lid = thread_index_in_simdgroup;
"""

_SDPA_DECODE_2PASS_2 = """\
  uint3 tid = threadgroup_position_in_grid;
  uint3 tpg = threadgroups_per_grid;
  uint simd_gid = simdgroup_index_in_threadgroup;
  uint simd_lid = thread_index_in_simdgroup;
"""


@functools.cache
def _gpu_arch_class() -> str:
    return str(mx.device_info().get("architecture", ""))[-1:]


def _sdpa_decode_blocks(arch: str, kv_len: int, n_simds: int) -> int:
    if arch == "s":
        if kv_len <= 1024 or n_simds <= 4:
            return 64
        if kv_len <= 8192:
            return 128
        if kv_len <= 32768:
            return 256
        return 512 if kv_len <= 65536 else 1024
    if arch == "d":
        b = (((kv_len + 255) // 256 + 31) // 32) * 32
        return min(256, max(64 if kv_len >= 4096 else 32, b))
    return 64 if n_simds >= 4 else 32


@functools.cache
def _sdpa_decode_kernel(kernel: str, mask_kind: str | None, has_sinks: bool):
    inputs = ["queries", "keys", "values", "scale"]
    prologue = _SDPA_DECODE_KV + _SDPA_DECODE_MASK[mask_kind]
    if mask_kind is not None:
        inputs.append("mask")
    if has_sinks:
        inputs.append("sinks")
    else:
        prologue += "  const device T* sinks = nullptr;\n"
    if kernel == "omlx_sdpa_decode":
        prologue += _SDPA_DECODE_1PASS
        outputs = ["out"]
    else:
        prologue += _SDPA_DECODE_2PASS_1
        outputs = ["out", "sums", "maxs"]
    return mx.fast.metal_kernel(
        name=f"{kernel}_{mask_kind or 'nomask'}{'_sinks' if has_sinks else ''}",
        input_names=inputs,
        output_names=outputs,
        source=prologue + _metal_port.kernel_body(_DIR, _SDPA_DECODE_FILE, kernel),
        header=_metal_port.kernel_header(_DIR, _SDPA_DECODE_FILE),
        ensure_row_contiguous=False,
    )


@functools.cache
def _sdpa_decode_reduce_kernel():
    kernel = "omlx_sdpa_decode_2pass_2"
    return mx.fast.metal_kernel(
        name=kernel,
        input_names=["partials", "sums", "maxs", "blocks"],
        output_names=["out"],
        source=_SDPA_DECODE_2PASS_2
        + _metal_port.kernel_body(_DIR, _SDPA_DECODE_FILE, kernel),
        header=_metal_port.kernel_header(_DIR, _SDPA_DECODE_FILE),
    )


def _port_sdpa_decode_supported(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    mask: mx.array | None = None,
    sinks: mx.array | None = None,
    stream=None,
) -> bool:
    stream = _native_stream_kwargs(stream)["stream"]
    device = mx.default_device() if stream is None else stream
    if isinstance(device, mx.Stream):
        device = device.device
    if device.type != mx.DeviceType.gpu or not has_kernel("sdpa_decode"):
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False
    if q.dtype not in (mx.float32, mx.float16, mx.bfloat16):
        return False
    if k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    qk_dim, v_dim = q.shape[-1], v.shape[-1]
    if k.shape[-1] != qk_dim or not (
        (qk_dim == v_dim and qk_dim in (64, 96, 128, 256))
        or (qk_dim == 192 and v_dim == 128)
    ):
        return False
    q_len, kv_len = q.shape[2], k.shape[2]
    if q_len < 1 or q_len > 8 or q_len > kv_len:
        return False
    if k.shape[0] != q.shape[0] or v.shape[:3] != k.shape[:3]:
        return False
    if q.shape[1] % k.shape[1] or q_len * (q.shape[1] // k.shape[1]) > 32:
        return False
    # The kernels read a float mask and the sinks as q's dtype.
    if mask is not None and (
        mask.ndim != 4 or mask.dtype not in (mx.bool_, q.dtype)
    ):
        return False
    return sinks is None or sinks.dtype == q.dtype


def _port_sdpa_decode(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    scale: float,
    causal: bool = False,
    mask: mx.array | None = None,
    sinks: mx.array | None = None,
    *,
    stream=None,
) -> mx.array | None:
    stream = _native_stream_kwargs(stream)["stream"]
    batch, heads, q_len, _ = q.shape
    kv_heads, kv_len = k.shape[1], k.shape[2]
    gqa_factor = heads // kv_heads
    arch = _gpu_arch_class()
    if arch == "d":
        two_pass = kv_len >= (1024 if gqa_factor > 1 else 32768)
    else:
        two_pass = (arch == "s" and kv_len >= 1024) or (
            gqa_factor > 1 and kv_len >= 4096
        )
    mask_kind = None
    if mask is not None:
        mask_kind = "bool" if mask.dtype == mx.bool_ else "float"
    has_sinks = sinks is not None
    do_causal = causal and q_len > 1
    blocks = (
        _sdpa_decode_blocks(arch, kv_len, gqa_factor * q_len) if two_pass else 0
    )
    key = ("sdpa_decode", str(q.dtype), q.shape[-1], v.shape[-1], mask_kind)
    key += (has_sinks, do_causal, blocks)
    if _metal_port.failed(key):
        return None

    # A row-contiguous query keeps the query_transposed constant false.
    inputs = [
        mx.contiguous(q, stream=stream),
        k,
        v,
        mx.array(scale, dtype=mx.float32),
    ]
    if mask is not None:
        inputs.append(mask)
    if has_sinks:
        inputs.append(mx.contiguous(sinks, stream=stream))
    template = [
        ("T", q.dtype),
        ("D", q.shape[-1]),
        ("V", v.shape[-1]),
        ("has_mask", mask is not None),
        ("query_transposed", False),
        ("do_causal", do_causal),
        ("bool_mask", mask_kind == "bool"),
        ("float_mask", mask_kind == "float"),
        ("has_sinks", has_sinks),
    ]
    out_shape = (batch, heads, q_len, v.shape[-1])
    if two_pass:
        partial_shape = (batch, heads, q_len, blocks)
        kernel = _sdpa_decode_kernel(
            "omlx_sdpa_decode_2pass_1", mask_kind, has_sinks
        )
        partials, sums, maxs = kernel(
            inputs=inputs,
            template=template + [("blocks", blocks)],
            grid=(kv_heads * 32, batch * gqa_factor, blocks * q_len),
            threadgroup=(32, gqa_factor, q_len),
            output_shapes=[
                partial_shape + (v.shape[-1],),
                partial_shape,
                partial_shape,
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
            stream=stream,
        )
        kernel = _sdpa_decode_reduce_kernel()
        inputs = [partials, sums, maxs, mx.array(blocks, dtype=mx.int32)]
        template = [("T", q.dtype), ("D", v.shape[-1])]
    else:
        kernel = _sdpa_decode_kernel("omlx_sdpa_decode", mask_kind, has_sinks)
    (out,) = kernel(
        inputs=inputs,
        template=template,
        grid=(batch * heads * 1024, q_len, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[q.dtype],
        stream=stream,
    )
    return out if _metal_port.prove(key, out) else None


def sdpa_decode_supported(q: mx.array, k: mx.array, v: mx.array) -> bool:
    """True when ``sdpa_decode`` runs a decode kernel for these inputs."""
    if _ext is not None:
        return bool(_ext.sdpa_decode_supported(q, k, v))
    return _port_sdpa_decode_supported(q, k, v)


def sdpa_decode(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    scale: float,
    causal: bool = False,
    mask: mx.array | None = None,
    sinks: mx.array | None = None,
    *,
    stream: mx.Stream | None = None,
    force_fallback: bool = False,
) -> mx.array:
    """Run native decode SDPA when its exact ABI accepts the inputs."""
    if not force_fallback:
        if _ext is not None:
            if _ext.sdpa_decode_supported(q, k, v, stream):
                return _ext.sdpa_decode(q, k, v, scale, causal, mask, sinks, stream)
        elif _port_sdpa_decode_supported(q, k, v, mask, sinks, stream):
            out = _port_sdpa_decode(
                q, k, v, scale, causal, mask, sinks, stream=stream
            )
            if out is not None:
                return out
    return mx.fast.scaled_dot_product_attention(
        q,
        k,
        v,
        scale=scale,
        mask="causal" if causal and mask is None else mask,
        sinks=sinks,
    )


def __getattr__(name: str) -> Any:
    if _ext is not None and hasattr(_ext, name):
        return getattr(_ext, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    names = set(globals())
    if _ext is not None:
        names.update(dir(_ext))
    return sorted(names)
