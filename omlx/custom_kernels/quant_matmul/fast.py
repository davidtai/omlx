"""Quantized matmul kernels, the MoE weighted sum and the NAX probes."""

from __future__ import annotations

import functools
import logging
import platform
import re
from pathlib import Path
from typing import Any

import mlx.core as mx

from .. import _metal_port
from .._loader import load_extension
from .._loader import native_stream_kwargs as _native_stream_kwargs

logger = logging.getLogger(__name__)
_DIR = Path(__file__).parent
_ext, _IMPORT_ERROR = load_extension(__package__, _DIR)

_MOE_WEIGHTED_SUM_FILE = "affine_quantized.h"
_QMM_FILE = "affine_qmm.metal"
_QMM_NAX_FILE = "affine_qmm_nax.metal"
# The qmm kernels are macros of bits; the classic one has a kernel per group
# size, the NAX one takes it as a parameter.
_QMM_KERNELS = {
    64: "qwen35_q##bits##_affine_qmm_t",
    128: "qwen35_q##bits##_affine_qmm128_t",
}
_QMM_NAX_KERNEL = "qwen35_q##bits##_affine_qmm##suffix##_t_nax"
_QMM_BITS = (2, 4, 5, 6, 8)
# The tiled kernel uses no helper of its file, so its port has no header.
_PORTED_KERNELS = {
    "moe_weighted_sum": (_MOE_WEIGHTED_SUM_FILE, ("moe_weighted_sum_tiled",), False),
    **{
        f"affine_q{bits}_qmm_t": (_QMM_FILE, tuple(_QMM_KERNELS.values()))
        for bits in _QMM_BITS
    },
}


def is_native_available() -> bool:
    return _ext is not None


def import_error() -> Exception | None:
    return _IMPORT_ERROR


def has_symbol(name: str) -> bool:
    return hasattr(_ext, name)


def has_kernel(name: str) -> bool:
    """True when ``name`` runs natively or through its ``metal_kernel`` port."""
    if has_symbol(name):
        return True
    return name in _PORTED_KERNELS and _metal_port.sources_present(
        _DIR, *_PORTED_KERNELS[name]
    )


def share_command_queue(stream) -> int | None:
    """Move the calling thread's encoder for ``stream`` onto the shared queue.

    Returns the encoder's queue id afterward (0 for a CPU stream), or None
    when the native extension lacks the call and the stream keeps its queue.
    """
    share = getattr(_ext, "share_command_queue", None)
    if share is None:
        return None
    return int(share(stream))


# Extensions built before the NAX split reject the use_nax/nax_variant kwargs,
# so only pass them when the rebuilt binding is present.
_EXT_HAS_NAX = _ext is not None and hasattr(_ext, "is_nax_available")


# Extensions built before the Bonsai group_size=128 support reject the
# group_size kwarg on the qmm bindings, so only forward it when the rebuilt
# binding is present.  The q2 binding ships in the same rebuild, so its
# presence marks the new ABI.  Older builds only carry gs=64 kernels; callers
# must keep gs!=64 layers on stock mlx (see qmm_supports_group_size).
_EXT_HAS_QMM_GROUP_SIZE = _ext is not None and hasattr(_ext, "affine_q2_qmm_t")


def _qmm_group_size_kwargs(group_size: int) -> dict:
    if _EXT_HAS_QMM_GROUP_SIZE:
        return {"group_size": group_size}
    return {}


def qmm_supports_group_size(group_size: int) -> bool:
    """True if the compiled extension can run qmm at this group size.

    gs=64 always works (the pre-group_size builds are gs=64-only).  Other
    group sizes require the rebuilt binding; routing a gs=128 layer through
    an old build would silently run the gs=64 kernel on gs=128 data.
    Without the native qmm, the ports run gs=64 and gs=128.
    """
    return (
        group_size == 64
        or _EXT_HAS_QMM_GROUP_SIZE
        or (group_size in _QMM_KERNELS and not has_symbol("affine_q4_qmm_t"))
    )


_NAX_ARCH_RE = re.compile(r"applegpu_g(\d+)([a-z])")


_NAX_KERNEL_NEEDLE = b"affine_qmm_t_nax"


_nax_available_cache: bool | None = None


_stock_nax_cache: bool | None = None


_qmm_nax_cache: bool | None = None


# Bundled NAX tiles (must match affine_qmm_nax_variant in affine_qmm.cpp):
#   0: 64x64x64 wm2 wn2 (stock MLX tile, default)   1: bm 32   2: bm 128
#   3: bn 128   4: bk 32   5: wm4 wn1
NAX_QMM_VARIANTS = range(6)


QMM_NAX_VARIANT = 0


def _nax_available_fallback(
    version: str | None = None, arch: str | None = None
) -> bool:
    """Python mirror of mlx metal::is_nax_available() for pre-NAX extensions."""
    if version is None or arch is None:
        if not mx.metal.is_available():
            return False
        if version is None:
            version = platform.mac_ver()[0]
        if arch is None:
            arch = str(mx.device_info().get("architecture", ""))
    try:
        release = tuple(int(part) for part in version.split(".")[:2])
    except ValueError:
        return False
    if len(release) < 2 or release < (26, 2):
        return False
    match = _NAX_ARCH_RE.fullmatch(arch)
    if match is None:
        return False
    gen = int(match.group(1))
    suffix = match.group(2)
    return gen >= (18 if suffix == "p" else 17)


def _stock_mlx_has_nax(lib_path: Path | None = None) -> bool:
    """True when the installed mlx wheel ships the NAX kernels.

    Wheels built for macOS < 26.2 are compiled with MLX_METAL_NO_NAX (e.g.
    the macosx_15 wheel in the sequoia app bundle): on those installs stock
    stays on the classic kernels even on M5 hardware, so route-to-stock
    decisions must not fire. Unreadable/absent metallibs (JIT builds) fall
    back to True, which reduces to the hardware-only gate.
    """
    global _stock_nax_cache
    if lib_path is None and _stock_nax_cache is not None:
        return _stock_nax_cache
    path = lib_path
    if path is None:
        core_file = getattr(mx, "__file__", None)
        if core_file is None:
            return True
        path = Path(core_file).parent / "lib" / "mlx.metallib"
    found = True
    try:
        if path.is_file():
            overlap = len(_NAX_KERNEL_NEEDLE) - 1
            tail = b""
            found = False
            with open(path, "rb") as f:
                while chunk := f.read(1 << 23):
                    if _NAX_KERNEL_NEEDLE in tail + chunk:
                        found = True
                        break
                    tail = chunk[-overlap:]
    except OSError:
        found = True
    if lib_path is None:
        _stock_nax_cache = found
    return found


def is_nax_available() -> bool:
    """True when stock MLX will dispatch to the M5 tensor-unit (NAX) kernels.

    Requires both NAX hardware (mirroring mlx metal::is_nax_available) and an
    mlx install whose metallib actually ships the NAX kernels.
    """
    global _nax_available_cache
    if _nax_available_cache is None:
        if _EXT_HAS_NAX:
            hardware = bool(_ext.is_nax_available())
        else:
            hardware = _nax_available_fallback()
        _nax_available_cache = hardware and _stock_mlx_has_nax()
    return _nax_available_cache


def nax_qmm_kernels_built() -> bool:
    if _EXT_HAS_NAX:
        return bool(_ext.nax_qmm_kernels_built())
    # Without the native qmm, the port compiles the NAX kernels at runtime.
    return not has_symbol("affine_q4_qmm_t") and _port_nax_sources_present()


def _qmm_use_nax() -> bool:
    global _qmm_nax_cache
    if _qmm_nax_cache is None:
        _qmm_nax_cache = (
            _EXT_HAS_NAX
            and bool(_ext.is_nax_available())
            and bool(_ext.nax_qmm_kernels_built())
        )
        if _qmm_nax_cache:
            logger.info(
                "Affine qmm NAX dispatch enabled (nax_variant=%d)",
                QMM_NAX_VARIANT,
            )
    return _qmm_nax_cache


def _qmm_nax_kwargs(bits: int) -> dict[str, object]:
    # The NAX metal kernel only defines bits 4/5/6/8 (affine_qmm_nax.metal).
    # Routing a q2 call through NAX anyway hits a kernel-lookup failure that
    # latches `nax_qmm_runtime_ok=false` process-wide, permanently demoting
    # every q4/q5/q6/q8 layer to the classic kernel for the rest of the
    # process. Never request NAX for bits==2.
    if bits == 2 or not _EXT_HAS_NAX:
        return {}
    return {"use_nax": _qmm_use_nax(), "nax_variant": QMM_NAX_VARIANT}


def affine_q2_qmm_t(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    variant: int = 8,
    group_size: int = 64,
    *,
    stream=None,
) -> mx.array:
    if _ext is not None and hasattr(_ext, "affine_q2_qmm_t"):
        return _ext.affine_q2_qmm_t(
            x,
            weight,
            scales,
            biases,
            variant,
            **_qmm_nax_kwargs(2),
            **_qmm_group_size_kwargs(group_size),
            **_native_stream_kwargs(stream),
        )
    if not has_kernel("affine_q2_qmm_t"):
        raise RuntimeError("affine_q2_qmm_t kernel is unavailable")
    return _port_qmm(2, x, weight, scales, biases, variant, group_size, stream)


# mlx: with more 64x64 output tiles than this, the NAX qmm does not split K.
_NAX_UNSPLIT_TILES = 128


def _stock_nax_qmm_matches(x: mx.array, weight: mx.array) -> bool:
    rows, out = x.shape[-2], weight.shape[0]
    return (
        rows >= 64
        and (out // 64) * ((rows + 63) // 64) > _NAX_UNSPLIT_TILES
        and is_nax_available()
    )


def _affine_qmm_t(
    bits: int,
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    variant: int,
    group_size: int,
    stream,
) -> mx.array:
    name = f"affine_q{bits}_qmm_t"
    if not has_kernel(name):
        raise RuntimeError(f"{name} kernel is unavailable")
    if _stock_nax_qmm_matches(x, weight):
        return mx.quantized_matmul(
            x,
            weight,
            scales,
            biases,
            group_size=group_size,
            bits=bits,
            **_native_stream_kwargs(stream),
        )
    if not has_symbol(name):
        return _port_qmm(bits, x, weight, scales, biases, variant, group_size, stream)
    return getattr(_ext, name)(
        x,
        weight,
        scales,
        biases,
        variant,
        **_qmm_nax_kwargs(bits),
        **_qmm_group_size_kwargs(group_size),
        **_native_stream_kwargs(stream),
    )


def affine_q4_qmm_t(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    variant: int = 8,
    group_size: int = 64,
    *,
    stream=None,
) -> mx.array:
    return _affine_qmm_t(4, x, weight, scales, biases, variant, group_size, stream)


def affine_q5_qmm_t(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    variant: int = 8,
    group_size: int = 64,
    *,
    stream=None,
) -> mx.array:
    return _affine_qmm_t(5, x, weight, scales, biases, variant, group_size, stream)


def affine_q6_qmm_t(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    variant: int = 8,
    group_size: int = 64,
    *,
    stream=None,
) -> mx.array:
    return _affine_qmm_t(6, x, weight, scales, biases, variant, group_size, stream)


def affine_q8_qmm_t(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    variant: int = 8,
    group_size: int = 64,
    *,
    stream=None,
) -> mx.array:
    return _affine_qmm_t(8, x, weight, scales, biases, variant, group_size, stream)


# affine_qmm_variant() in affine_qmm.cpp: (bm, bk, bn), 2 x 2 simdgroups.
_QMM_TILES = (
    (32, 32, 32),
    (32, 64, 32),
    (32, 64, 64),
    (64, 64, 64),
    (16, 64, 64),
    (64, 64, 128),
    (128, 64, 64),
    (128, 64, 32),
    (64, 32, 64),
    (128, 32, 64),
)

# affine_qmm_nax_variant(): (bm, bk, bn, wm, wn) of each NAX_QMM_VARIANTS.
_QMM_NAX_TILES = (
    (64, 64, 64, 2, 2),
    (32, 64, 64, 2, 2),
    (128, 64, 64, 2, 2),
    (64, 64, 128, 2, 2),
    (64, 32, 64, 2, 2),
    (64, 64, 64, 4, 1),
)

_QMM_PROLOGUE = """\
  uint3 tid = threadgroup_position_in_grid;
  uint lid = thread_index_in_threadgroup;
  uint simd_gid = simdgroup_index_in_threadgroup;
  uint simd_lid = thread_index_in_simdgroup;
"""

# nax_qmm_runtime_ok of affine_qmm.cpp: a failed NAX launch moves the process
# to the classic kernels.
_port_nax_qmm_ok = True


@functools.cache
def _port_nax_sources_present() -> bool:
    return _metal_port.sources_present(_DIR, _QMM_NAX_FILE, (_QMM_NAX_KERNEL,))


@functools.cache
def _port_nax_ready() -> bool:
    """is_nax_available() and nax_qmm_kernels_built() of the port."""
    return _nax_available_fallback() and _port_nax_sources_present()


def _port_qmm_nax_kwargs(bits: int) -> dict[str, object]:
    # _qmm_nax_kwargs() with _qmm_use_nax() for the port.
    if bits == 2:
        return {}
    return {"use_nax": _port_nax_ready(), "nax_variant": QMM_NAX_VARIANT}


@functools.cache
def _qmm_kernel(filename: str, kernel: str):
    return mx.fast.metal_kernel(
        name="omlx_" + kernel.replace("#", ""),
        input_names=["w", "scales", "biases", "x", "K", "N", "M"],
        output_names=["y"],
        source=_QMM_PROLOGUE + _metal_port.kernel_body(_DIR, filename, kernel),
        header=_metal_port.kernel_header(_DIR, filename),
    )


def _port_qmm(
    bits: int,
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    variant: int,
    group_size: int,
    stream,
) -> mx.array:
    y = _port_affine_qmm_t(
        x,
        weight,
        scales,
        biases,
        bits,
        variant,
        group_size=group_size,
        **_port_qmm_nax_kwargs(bits),
        stream=stream,
    )
    if y is not None:
        return y
    # Stock mlx computes the same product (to rounding) when the port fails.
    return mx.quantized_matmul(
        x,
        weight,
        scales,
        biases,
        group_size=group_size,
        bits=bits,
        **_native_stream_kwargs(stream),
    )


def _port_affine_qmm_t(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    bits: int,
    variant: int = 8,
    use_nax: bool = False,
    nax_variant: int = 0,
    group_size: int = 64,
    *,
    stream=None,
) -> mx.array | None:
    """``affine_qmm_t`` of affine_qmm.cpp; None when the kernel failed."""
    global _port_nax_qmm_ok
    op = f"[quant_matmul.affine_q{bits}_qmm_t]"
    if not 0 <= variant < len(_QMM_TILES):
        raise ValueError(f"Unsupported affine qmm variant {variant}.")
    if bits not in _QMM_BITS:
        raise ValueError(f"{op} unsupported bits.")
    if group_size not in _QMM_KERNELS:
        raise ValueError(f"{op} unsupported group_size {group_size}.")
    if x.ndim < 2 or weight.ndim != 2 or scales.ndim != 2 or biases.ndim != 2:
        raise ValueError(
            f"{op} expected x [...,K], packed weight, scales/biases "
            f"[N,K/{group_size}], got {x.shape}, {weight.shape}, "
            f"{scales.shape}, {biases.shape}."
        )
    K, N = x.shape[-1], weight.shape[0]
    if (
        K <= 0
        or N <= 0
        or K % group_size != 0
        or weight.shape[1] <= 0
        or weight.shape[1] * 32 != K * bits
        or scales.shape != (N, K // group_size)
        or biases.shape != scales.shape
    ):
        raise ValueError(
            f"{op} incompatible shapes: {x.shape}, {weight.shape}, "
            f"{scales.shape}, {biases.shape}."
        )
    if x.dtype not in (mx.float16, mx.bfloat16):
        raise ValueError(f"{op} expected float16 or bfloat16 input, got {x.dtype}.")
    if weight.dtype != mx.uint32 or scales.dtype != x.dtype or biases.dtype != x.dtype:
        raise ValueError(
            f"{op} expected uint32 weight and scale/bias dtype {x.dtype}, got "
            f"{weight.dtype}, {scales.dtype}, {biases.dtype}."
        )
    bm, bk, bn = _QMM_TILES[variant]
    if x.size <= 0 or K % bk != 0 or N % bn != 0:
        raise ValueError("[quant_matmul.affine_qmm_t] unsupported shape.")
    M = x.size // K
    # Demoted, as natively, when the NAX tile does not fit or NAX is absent.
    nax = use_nax and _port_nax_ready() and _port_nax_qmm_ok
    if nax:
        if nax_variant not in NAX_QMM_VARIANTS:
            raise ValueError(f"Unsupported affine qmm NAX variant {nax_variant}.")
        nbm, nbk, nbn, wm, wn = _QMM_NAX_TILES[nax_variant]
        nax = K % nbk == 0 and N % nbn == 0
    if nax and bits == 2:
        # affine_qmm_nax.metal has no 2-bit kernel: the native lookup fails
        # and moves the process to the classic kernels.
        _port_nax_qmm_ok = nax = False
    inputs = [
        weight,
        scales,
        biases,
        x,
        mx.array(K, dtype=mx.int32),
        mx.array(N, dtype=mx.int32),
        mx.array(M, dtype=mx.int32),
    ]
    out = {
        "output_shapes": [x.shape[:-1] + (N,)],
        "output_dtypes": [x.dtype],
        "stream": _native_stream_kwargs(stream)["stream"],
    }
    if nax:
        (y,) = _qmm_kernel(_QMM_NAX_FILE, _QMM_NAX_KERNEL)(
            inputs=inputs,
            template=[
                ("T", x.dtype),
                ("BM", nbm),
                ("BK", nbk),
                ("BN", nbn),
                ("WM", wm),
                ("WN", wn),
                ("bits", bits),
                ("group_size", group_size),
            ],
            grid=((N + nbn - 1) // nbn * 32, (M + nbm - 1) // nbm * wm, wn),
            threadgroup=(32, wm, wn),
            **out,
        )
        key = ("affine_qmm_t_nax", bits, group_size, str(x.dtype), nax_variant)
        if _metal_port.prove(key, y):
            return y
        _port_nax_qmm_ok = False
    key = ("affine_qmm_t", bits, group_size, str(x.dtype), variant)
    if _metal_port.failed(key):
        return None
    (y,) = _qmm_kernel(_QMM_FILE, _QMM_KERNELS[group_size])(
        inputs=inputs,
        template=[("T", x.dtype), ("BM", bm), ("BK", bk), ("BN", bn), ("bits", bits)],
        grid=((N + bn - 1) // bn * 32, (M + bm - 1) // bm * 2, 2),
        threadgroup=(32, 2, 2),
        **out,
    )
    return y if _metal_port.prove(key, y) else None


def moe_weighted_sum(
    x_sorted: mx.array,
    inv_order: mx.array,
    scores: mx.array,
    *,
    stream=None,
) -> mx.array:
    if _ext is not None and hasattr(_ext, "moe_weighted_sum"):
        return _ext.moe_weighted_sum(
            x_sorted,
            inv_order,
            scores,
            **_native_stream_kwargs(stream),
        )
    return _port_moe_weighted_sum(x_sorted, inv_order, scores, stream=stream)


_MOE_WEIGHTED_SUM_TOP_KS = (4, 6, 8, 10, 16)

_MOE_WEIGHTED_SUM_PROLOGUE = """\
  uint token = threadgroup_position_in_grid.x;
  uint lid = thread_index_in_threadgroup;
"""


@functools.cache
def _moe_weighted_sum_kernel():
    kernel = "moe_weighted_sum_tiled"
    return mx.fast.metal_kernel(
        name="omlx_" + kernel,
        input_names=["x_sorted", "inv_order", "scores", "tokens", "D"],
        output_names=["y"],
        source=_MOE_WEIGHTED_SUM_PROLOGUE
        + _metal_port.kernel_body(_DIR, _MOE_WEIGHTED_SUM_FILE, kernel),
    )


def _port_moe_weighted_sum(
    x_sorted: mx.array,
    inv_order: mx.array,
    scores: mx.array,
    *,
    stream=None,
) -> mx.array:
    if (
        x_sorted.ndim != 3
        or x_sorted.shape[-2] != 1
        or x_sorted.dtype not in (mx.float16, mx.bfloat16)
        or scores.ndim < 2
        or scores.shape[-1] not in _MOE_WEIGHTED_SUM_TOP_KS
        or scores.dtype != mx.float32
        or inv_order.ndim != 1
        or inv_order.dtype != mx.uint32
        or x_sorted.shape[0] != scores.size
        or inv_order.size != scores.size
    ):
        raise ValueError(
            "[quant_matmul.moe_weighted_sum] unsupported shape: "
            f"{x_sorted.shape}, {inv_order.shape}, {scores.shape}."
        )
    threads = 256
    topk = scores.shape[-1]
    tokens = scores.size // topk
    hidden = x_sorted.shape[-1]
    key = ("moe_weighted_sum", str(x_sorted.dtype), topk)
    if _metal_port.failed(key):
        raise RuntimeError("moe_weighted_sum metal_kernel port failed")
    (y,) = _moe_weighted_sum_kernel()(
        inputs=[
            x_sorted,
            inv_order,
            scores,
            mx.array(tokens, dtype=mx.int32),
            mx.array(hidden, dtype=mx.int32),
        ],
        template=[
            ("T", x_sorted.dtype),
            ("S", mx.float32),
            ("TOPK", topk),
            ("THREADS", threads),
        ],
        grid=(tokens * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[scores.shape[:-1] + (hidden,)],
        output_dtypes=[x_sorted.dtype],
        stream=_native_stream_kwargs(stream)["stream"],
    )
    if not _metal_port.prove(key, y):
        raise RuntimeError("moe_weighted_sum metal_kernel port failed")
    return y


def moe_weighted_sum_top_ks() -> tuple[int, ...]:
    """Top-k values ``moe_weighted_sum`` is built for; empty without the kernel."""
    if not has_symbol("moe_weighted_sum"):
        return ()
    top_ks = getattr(_ext, "moe_weighted_sum_top_ks", None)
    # Builds that predate the query have these three.
    return tuple(top_ks()) if top_ks is not None else (6, 8, 10)


def oq_a8_available() -> bool:
    """True when the INT8 NAX GEMM can actually run on this machine.

    Distinct from ``has_symbol``: the binding can exist in a build whose NAX
    metallib was skipped (SDK < 26.2) or on hardware without tensor units.
    """
    if _ext is None or not hasattr(_ext, "oq_a8_kernels_available"):
        return False
    try:
        return bool(_ext.oq_a8_kernels_available())
    except Exception:
        return False


def oq_a8_quantize(
    x: mx.array,
    act_mode: int = 0,
    *,
    stream=None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Stage A: BF16/FP16 activations -> (Qa int8, Sa float32, Ra int16).

    Run this once per shared activation and feed the result to every
    projection that consumes it, whatever their bit widths.
    """
    if _ext is None or not hasattr(_ext, "oq_a8_quantize"):
        raise RuntimeError("oq_a8_quantize native kernel is unavailable")
    qa, sa, ra = _ext.oq_a8_quantize(
        x,
        act_mode,
        **_native_stream_kwargs(stream),
    )
    return qa, sa, ra


def oq_a8_qmm_t(
    qa: mx.array,
    sa: mx.array,
    ra: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    bits: int,
    act_mode: int = 0,
    variant: int = 800,
    *,
    packed: bool = False,
    stream=None,
) -> mx.array:
    if _ext is None or not hasattr(_ext, "oq_a8_qmm_t"):
        raise RuntimeError("oq_a8_qmm_t native kernel is unavailable")
    return _ext.oq_a8_qmm_t(
        qa,
        sa,
        ra,
        weight,
        scales,
        biases,
        bits,
        act_mode,
        variant,
        packed=packed,
        **_native_stream_kwargs(stream),
    )


def oq_a8_linear(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    bits: int,
    act_mode: int = 0,
    variant: int = 800,
    *,
    stream=None,
) -> mx.array:
    """Convenience Stage-A + GEMM for a projection with no shared activation."""
    if bits == 8:
        qa, sa, ra = oq_a8_stage_a_natural(x, act_mode, stream=stream)
    else:
        qa, sa, ra = oq_a8_stage_a_v8(x, act_mode, stream=stream)
        scales, biases = mx.contiguous(scales.T), mx.contiguous(biases.T)
    return oq_a8_qmm_t(
        qa,
        sa,
        ra,
        weight,
        scales,
        biases,
        bits,
        act_mode,
        variant,
        stream=stream,
    )


def oq_a8_stage_a_v8(
    x: mx.array,
    act_mode: int = 0,
    *,
    stream=None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Reorder activations for the native GEMM and transpose group metadata.

    Within each GS64 group, slot ``16c + 4t + j`` holds
    ``k = 16c + 8*(t>>1) + 2j + (t&1)``. This permutation preserves the
    group sum and requires a temporary contiguous INT8 activation copy.
    """
    qa, sa, ra = oq_a8_quantize(x, act_mode, stream=stream)
    shape = qa.shape
    k = shape[-1]
    m = qa.size // k
    # Reshaped back to the input's own rank, not to [M, K]: the op derives the
    # output shape from Qa, so flattening a [B, S, K] activation here would
    # hand the caller a [B*S, N] result. With B == 1 that broadcasts against
    # the residual and hides; with B > 1 it is silently wrong.
    qa = mx.contiguous(
        qa.reshape(m, k // 64, 4, 2, 4, 2).transpose(0, 1, 2, 3, 5, 4).reshape(shape)
    )
    # Flattened to [M, groups] before transposing, not transposed in place:
    # mx.transpose reverses *every* axis, so a [B, S, groups] Ra would come
    # back as [groups, S, B] -- which is the layout the kernel wants only when
    # B == 1, and silently interleaves the sequences when it is not.
    ra = mx.contiguous(ra.reshape(m, -1).T)
    if act_mode != 0:
        sa = mx.contiguous(sa.reshape(m, -1).T)
    return qa, sa, ra


def oq_a8_stage_a_natural(
    x: mx.array,
    act_mode: int = 0,
    *,
    stream=None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Stage A for the Q8 kernel: activations stay in checkpoint K order.

    Q4-Q6 use :func:`oq_a8_stage_a_v8`. Only the group metadata is
    transposed here, so there is no INT8 activation copy.
    """
    qa, sa, ra = oq_a8_quantize(x, act_mode, stream=stream)
    ra = mx.contiguous(ra.reshape(qa.size // qa.shape[-1], -1).T)
    if act_mode != 0:
        sa = mx.contiguous(sa.reshape(qa.size // qa.shape[-1], -1).T)
    return qa, sa, ra


def oq_a8_decode_weights(
    weight: mx.array,
    bits: int,
    group_count: int,
    *,
    stream=None,
) -> mx.array:
    """Unpack Q4-Q6/Q8 codes to INT8 (Q8 centered to q - 128).

    Test helper only: the production path never materializes unpacked weights
    in device memory.
    """
    if _ext is None or not hasattr(_ext, "oq_a8_decode_weights"):
        raise RuntimeError(
            "oq_a8_decode_weights native kernel is unavailable"
        )
    return _ext.oq_a8_decode_weights(
        weight,
        bits,
        group_count,
        **_native_stream_kwargs(stream),
    )


def q8_head_flat_qmm(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    stream=None,
) -> mx.array:
    if _ext is not None and hasattr(_ext, "q8_head_flat_qmm"):
        return _ext.q8_head_flat_qmm(
            x,
            weight,
            scales,
            biases,
            **_native_stream_kwargs(stream),
        )
    raise RuntimeError("q8_head_flat_qmm native kernel is unavailable")


def mxfp4_gather_qmm_blocks(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    block_meta: mx.array,
    block_count: mx.array,
    variant: int = 0,
    *,
    stream=None,
) -> mx.array:
    if _ext is not None and hasattr(_ext, "mxfp4_gather_qmm_blocks"):
        return _ext.mxfp4_gather_qmm_blocks(
            x,
            weight,
            scales,
            block_meta,
            block_count,
            variant,
            **_native_stream_kwargs(stream),
        )
    raise RuntimeError("mxfp4_gather_qmm_blocks native kernel is unavailable")


def mxfp4_gather_qmm_pair_blocks(
    x: mx.array,
    weight0: mx.array,
    scales0: mx.array,
    weight1: mx.array,
    scales1: mx.array,
    block_meta: mx.array,
    block_count: mx.array,
    variant: int = 0,
    *,
    stream=None,
) -> mx.array:
    if _ext is not None and hasattr(_ext, "mxfp4_gather_qmm_pair_blocks"):
        return _ext.mxfp4_gather_qmm_pair_blocks(
            x,
            weight0,
            scales0,
            weight1,
            scales1,
            block_meta,
            block_count,
            variant,
            **_native_stream_kwargs(stream),
        )
    raise RuntimeError(
        "mxfp4_gather_qmm_pair_blocks native kernel is unavailable"
    )


def mxfp4_gather_qmm_pair_concat_blocks(
    x: mx.array,
    weight0: mx.array,
    scales0: mx.array,
    weight1: mx.array,
    scales1: mx.array,
    block_meta: mx.array,
    block_count: mx.array,
    variant: int = 0,
    *,
    stream=None,
) -> mx.array:
    if _ext is not None and hasattr(
        _ext, "mxfp4_gather_qmm_pair_concat_blocks"
    ):
        return _ext.mxfp4_gather_qmm_pair_concat_blocks(
            x,
            weight0,
            scales0,
            weight1,
            scales1,
            block_meta,
            block_count,
            variant,
            **_native_stream_kwargs(stream),
        )
    raise RuntimeError(
        "mxfp4_gather_qmm_pair_concat_blocks native kernel is unavailable"
    )


def affine_gather_qmm_blocks(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    block_meta: mx.array,
    block_count: mx.array,
    group_size: int,
    bits: int,
    variant: int = 0,
    *,
    stream=None,
) -> mx.array:
    if _ext is not None and hasattr(_ext, "affine_gather_qmm_blocks"):
        return _ext.affine_gather_qmm_blocks(
            x,
            weight,
            scales,
            biases,
            block_meta,
            block_count,
            group_size,
            bits,
            variant,
            **_native_stream_kwargs(stream),
        )
    raise RuntimeError("affine_gather_qmm_blocks native kernel is unavailable")


def nvfp4_gather_qmm_rhs(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    *,
    stream=None,
) -> mx.array:
    if _ext is not None and hasattr(_ext, "nvfp4_gather_qmm_rhs"):
        return _ext.nvfp4_gather_qmm_rhs(
            x,
            weight,
            scales,
            indices,
            **_native_stream_kwargs(stream),
        )
    raise RuntimeError("nvfp4_gather_qmm_rhs native kernel is unavailable")


def affine_gather_qmm_pair_concat_blocks(
    x: mx.array,
    weight0: mx.array,
    scales0: mx.array,
    biases0: mx.array,
    weight1: mx.array,
    scales1: mx.array,
    biases1: mx.array,
    block_meta: mx.array,
    block_count: mx.array,
    group_size: int,
    bits: int,
    variant: int = 0,
    *,
    stream=None,
) -> mx.array:
    if _ext is not None and hasattr(
        _ext, "affine_gather_qmm_pair_concat_blocks"
    ):
        return _ext.affine_gather_qmm_pair_concat_blocks(
            x,
            weight0,
            scales0,
            biases0,
            weight1,
            scales1,
            biases1,
            block_meta,
            block_count,
            group_size,
            bits,
            variant,
            **_native_stream_kwargs(stream),
        )
    raise RuntimeError(
        "affine_gather_qmm_pair_concat_blocks native kernel is unavailable"
    )


def mxfp8_qmv_pair(
    input: mx.array,
    weight_a: mx.array,
    scales_a: mx.array,
    weight_b: mx.array,
    scales_b: mx.array,
    *,
    stream=None,
) -> mx.array:
    if _ext is None or not hasattr(_ext, "mxfp8_qmv_pair"):
        raise RuntimeError("mxfp8_qmv_pair native kernel is unavailable")
    return _ext.mxfp8_qmv_pair(
        input,
        weight_a,
        scales_a,
        weight_b,
        scales_b,
        **_native_stream_kwargs(stream),
    )


def grouped_expert(gate, up, activation, down):
    """Submit one routed expert pipeline using its existing MLX primitives."""
    if _ext is not None and hasattr(_ext, "grouped_expert"):
        return _ext.grouped_expert(gate, up, activation, down)
    raise RuntimeError("grouped_expert native kernel is unavailable")


def __getattr__(name: str) -> Any:
    if _ext is not None and hasattr(_ext, name):
        return getattr(_ext, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    names = set(globals())
    if _ext is not None:
        names.update(dir(_ext))
    return sorted(names)
