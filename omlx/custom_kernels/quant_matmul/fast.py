"""Quantized matmul kernels, the MoE weighted sum and the NAX probes."""

from __future__ import annotations

import functools
import logging
import platform
import re
from pathlib import Path
from typing import Any

import mlx.core as mx

from omlx.utils.hardware import get_apple_gpu_generation

from .. import _metal_port
from .._loader import load_extension
from .._loader import native_stream_kwargs as _native_stream_kwargs

logger = logging.getLogger(__name__)
_DIR = Path(__file__).parent
_ext, _IMPORT_ERROR = load_extension(__package__, _DIR)

_MOE_WEIGHTED_SUM_FILE = "affine_quantized.h"
_AFFINE_QUANTIZED_FILE = "affine_quantized.h"
_OQ_A8_FILE = "oq_a8.metal"
_OQ_A8_NAX_FILE = "oq_a8_nax.metal"
_OQ_Q8_A8_NAX_FILE = "oq_q8_a8_nax.metal"
_AFFINE_QMM_NAX_MLX_HEADERS = (
    "mlx/backend/metal/kernels/steel/gemm/gemm.h",
    "mlx/backend/metal/kernels/steel/gemm/nax.h",
    "mlx/backend/metal/kernels/steel/gemm/loader.h",
    "mlx/backend/metal/kernels/quantized_nax.h",
)
_AFFINE_QMM_CLASSIC_MLX_HEADERS = ("mlx/backend/metal/kernels/steel/gemm/gemm.h",)
_AFFINE_QMM_NAMES = frozenset(
    f"affine_q{bits}_qmm_t" for bits in (2, 4, 5, 6, 8)
)
# The tiled kernel uses no helper of its file, so its port has no header.
_PORTED_KERNELS = {
    "moe_weighted_sum": (_MOE_WEIGHTED_SUM_FILE, ("moe_weighted_sum_tiled",), False),
    "oq_a8_quantize": (_OQ_A8_FILE, ("oq_a8_quantize",), True),
    "oq_a8_decode_weights": (_OQ_A8_FILE, ("oq_a8_decode_weights",), True),
}

# Classic tile table (must match affine_qmm_variant in affine_qmm.cpp): (bm, bk, bn).
_AFFINE_QMM_CLASSIC_VARIANTS = (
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

# NAX tile table (must match affine_qmm_nax_variant in affine_qmm.cpp): (bm, bk, bn, wm, wn).
_AFFINE_QMM_NAX_VARIANTS = (
    (64, 64, 64, 2, 2),
    (32, 64, 64, 2, 2),
    (128, 64, 64, 2, 2),
    (64, 64, 128, 2, 2),
    (64, 32, 64, 2, 2),
    (64, 64, 64, 4, 1),
)

# oQ A8 NAX tile table (must match oq_a8_nax_variant in oq_a8.cpp): (bm, bn, wm, wn), base 800.
_OQ_A8_NAX_VARIANTS = (
    (64, 64, 2, 2),
    (128, 64, 4, 2),
    (64, 128, 2, 4),
    (128, 128, 4, 4),
    (32, 128, 1, 4),
    (256, 64, 8, 2),
    (32, 64, 1, 2),
)

_OQ_GROUP_SIZE = 64
_OQ_PACKED_TILE_N = 128
_OQ_QUANT_SIMDGROUPS = 8
_OQ_Q8_WIDE_TILE_MAX_ROWS = 1024
_OQ_Q8_TILE_N = 64
_METAL_MIN_DEVICE_ELEMS = 8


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


@functools.cache
def _affine_qmm_nax_header() -> str | None:
    return _metal_port.read_mlx_headers(
        _AFFINE_QMM_NAX_MLX_HEADERS, strip_kernels=True
    )


@functools.cache
def _affine_qmm_classic_header() -> str | None:
    gemm = _metal_port.read_mlx_headers(_AFFINE_QMM_CLASSIC_MLX_HEADERS)
    aff = _metal_port.kernel_header(_DIR, _AFFINE_QUANTIZED_FILE)
    if gemm is None or aff is None:
        return None
    return gemm + "\n" + aff


def _affine_qmm_classic_port_available() -> bool:
    return mx.metal.is_available() and _affine_qmm_classic_header() is not None


def _nax_qmm_port_available() -> bool:
    return mx.metal.is_available() and _affine_qmm_nax_header() is not None


def _oq_a8_port_available() -> bool:
    return (
        is_nax_available()
        and mx.metal.is_available()
        and _metal_port.sources_present(_DIR, _OQ_A8_FILE, ("oq_a8_quantize",))
        and _metal_port.sources_present(_DIR, _OQ_A8_NAX_FILE, ("oq_a8_qmm_t_nax_v8",))
        and _metal_port.sources_present(
            _DIR, _OQ_Q8_A8_NAX_FILE, ("oq_q8_a8_qmm_t_nax",)
        )
    )


def is_native_available() -> bool:
    return _ext is not None


def import_error() -> Exception | None:
    return _IMPORT_ERROR


def has_symbol(name: str) -> bool:
    return hasattr(_ext, name)


def ported_kernels() -> frozenset[str]:
    """Kernel names backed by ``mx.fast.metal_kernel`` ports in this package."""
    return frozenset(_PORTED_KERNELS) | _AFFINE_QMM_NAMES | frozenset({"oq_a8_qmm_t"})


def has_kernel(name: str) -> bool:
    """True when ``name`` runs natively or through its ``metal_kernel`` port."""
    if has_symbol(name):
        return True
    if name in _PORTED_KERNELS:
        return _metal_port.sources_present(_DIR, *_PORTED_KERNELS[name])
    if name in _AFFINE_QMM_NAMES:
        return _affine_qmm_classic_port_available()
    if name == "oq_a8_qmm_t":
        return _oq_a8_port_available()
    return False


def share_command_queue(stream) -> int | None:
    """Move the calling thread's encoder for ``stream`` onto the shared queue.

    Returns the encoder's queue id afterward (0 for a CPU stream), or None
    when the native extension lacks the call and the stream keeps its queue.
    """
    share = getattr(_ext, "share_command_queue", None)
    if share is None:
        return None
    return int(share(stream))


def extract_tensors_bytes(arrays: list[mx.array]) -> list[bytes]:
    """Evaluate ``arrays`` in one batch and copy raw bytes without the GIL."""
    return _ext.extract_tensors_bytes(arrays)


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
    """True if the compiled extension or metal_kernel port can run qmm at this group size.

    gs=64 always works (the pre-group_size builds are gs=64-only).  Other
    group sizes require the rebuilt binding or the metal_kernel port; routing
    a gs=128 layer through an old build would silently run the gs=64 kernel on
    gs=128 data.
    """
    return (
        group_size == 64
        or _EXT_HAS_QMM_GROUP_SIZE
        or (group_size == 128 and _ext is None and has_kernel("affine_q4_qmm_t"))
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
    """True when the installed mlx runtime ships NAX kernels.

    Quicksilver MLX (``+quicksilver``) embeds AOT NAX kernels inside
    ``libquicksilver.dylib`` directly. Stock MLX wheels built for macOS < 26.2
    are compiled with MLX_METAL_NO_NAX (e.g. the macosx_15 wheel in the sequoia
    app bundle): on those installs stock stays on the classic kernels even on
    M5 hardware, so route-to-stock decisions must not fire. Unreadable/absent
    metallibs (stock JIT builds) fall back to True, reducing to the
    hardware-only gate.
    """
    global _stock_nax_cache
    if lib_path is None and _stock_nax_cache is not None:
        return _stock_nax_cache
    if lib_path is None:
        from ...backend_guard import is_quicksilver_mlx

        if is_quicksilver_mlx(str(getattr(mx, "__version__", "") or "")):
            _stock_nax_cache = True
            return True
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


def _has_nax_hardware() -> bool:
    if _EXT_HAS_NAX:
        return bool(_ext.is_nax_available())
    return _nax_available_fallback()


def mlx_lacks_nax_kernels() -> bool:
    """True when this Mac supports NAX but mlx.metallib has no NAX kernels."""
    return _has_nax_hardware() and not _stock_mlx_has_nax()


def is_nax_available() -> bool:
    """True when stock MLX will dispatch to the M5 tensor-unit (NAX) kernels.

    Requires both NAX hardware (mirroring mlx metal::is_nax_available) and an
    mlx install whose metallib actually ships the NAX kernels.
    """
    global _nax_available_cache
    if _nax_available_cache is None:
        _nax_available_cache = _has_nax_hardware() and _stock_mlx_has_nax()
    return _nax_available_cache


def nax_qmm_kernels_built() -> bool:
    if _EXT_HAS_NAX:
        return bool(_ext.nax_qmm_kernels_built())
    if _ext is None:
        return _nax_qmm_port_available()
    return False


def _qmm_use_nax() -> bool:
    global _qmm_nax_cache
    if _qmm_nax_cache is None:
        if _EXT_HAS_NAX:
            _qmm_nax_cache = bool(_ext.is_nax_available()) and bool(
                _ext.nax_qmm_kernels_built()
            )
        elif _ext is None:
            _qmm_nax_cache = is_nax_available() and _nax_qmm_port_available()
        else:
            _qmm_nax_cache = False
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
    if has_kernel("affine_q2_qmm_t"):
        return _port_affine_qmm_t(
            2,
            x,
            weight,
            scales,
            biases,
            variant=variant,
            use_nax=False,
            group_size=group_size,
            stream=stream,
        )
    raise RuntimeError("affine_q2_qmm_t native kernel is unavailable")


_HALF_TILE_VARIANT = 8
_HALF_TILE_SCALE = 16
_NATIVE_BF16_GENERATION = 15

# mlx: with more 64x64 output tiles than this, the NAX qmm does not split K.
_NAX_UNSPLIT_TILES = 128


def _stock_nax_qmm_matches(x: mx.array, weight: mx.array) -> bool:
    rows, out = x.shape[-2], weight.shape[0]
    return (
        rows >= 64
        and (out // 64) * ((rows + 63) // 64) > _NAX_UNSPLIT_TILES
        and is_nax_available()
    )


@functools.cache
def _ext_has_half_tiles() -> bool:
    if not has_symbol("affine_q4_qmm_t"):
        return _ext is None and has_kernel("affine_q4_qmm_t")
    scales = mx.zeros((64, 1), dtype=mx.bfloat16)
    try:
        _ext.affine_q4_qmm_t(
            mx.zeros((64, 64), dtype=mx.float16),
            mx.zeros((64, 8), dtype=mx.uint32),
            scales,
            scales,
            _HALF_TILE_VARIANT,
        )
    except ValueError:
        return False
    return True


def multiplies_half_tiles() -> bool:
    """Whether bf16 rows run on fp16 tiles, as on GPUs that emulate bf16."""
    emulated = 0 < get_apple_gpu_generation() < _NATIVE_BF16_GENERATION
    return emulated and _ext_has_half_tiles()


def _half_tile_rows(x: mx.array, variant: int) -> mx.array:
    half = variant == _HALF_TILE_VARIANT and multiplies_half_tiles()
    if not half or x.dtype != mx.bfloat16:
        return x
    return (x * (1 / _HALF_TILE_SCALE)).astype(mx.float16)


_AFFINE_QMM_NAX_SOURCE = """\
  uint3 tid = threadgroup_position_in_grid;
  uint lid = thread_index_in_threadgroup;
  uint simd_gid = simdgroup_index_in_threadgroup;
  uint simd_lid = thread_index_in_simdgroup;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Ws[BN * BK_padded];
  qmm_t_nax_tgp_impl<T, GROUP_SIZE, BITS, true, T, BM, BK, BN, WM, WN>(
      w, scales, biases, x, y, Ws, K, N, M, K, tid, lid, simd_gid, simd_lid);
"""

_AFFINE_QMM_CLASSIC_SOURCE = """\
  uint3 tid = threadgroup_position_in_grid;
  uint lid = thread_index_in_threadgroup;
  uint simd_gid = simdgroup_index_in_threadgroup;
  uint simd_lid = thread_index_in_simdgroup;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  qmm_t_impl<T, GROUP_SIZE, BITS, true, BM, BK, BN>(
      w, scales, biases, x, y, Xs, Ws, K, N, M, K, tid, lid, simd_gid, simd_lid);
"""

_AFFINE_QMM_HALF_TILE_SOURCE = """\
  uint3 tid = threadgroup_position_in_grid;
  uint lid = thread_index_in_threadgroup;
  uint simd_gid = simdgroup_index_in_threadgroup;
  uint simd_lid = thread_index_in_simdgroup;
  threadgroup half Xs[64 * 40];
  threadgroup half Ws[64 * 40];
  qmm_t_impl<bfloat16_t, GROUP_SIZE, BITS, true, 64, 32, 64, half>(
      w, scales, biases, x, y, Xs, Ws, K, N, M, K, tid, lid, simd_gid, simd_lid);
"""


@functools.cache
def _affine_qmm_nax_kernel():
    return mx.fast.metal_kernel(
        name="omlx_affine_qmm_t_nax",
        input_names=["w", "scales", "biases", "x", "K", "N", "M"],
        output_names=["y"],
        source=_AFFINE_QMM_NAX_SOURCE,
        header=_affine_qmm_nax_header(),
    )


@functools.cache
def _affine_qmm_classic_kernel():
    return mx.fast.metal_kernel(
        name="omlx_affine_qmm_t",
        input_names=["w", "scales", "biases", "x", "K", "N", "M"],
        output_names=["y"],
        source=_AFFINE_QMM_CLASSIC_SOURCE,
        header=_affine_qmm_classic_header(),
    )


@functools.cache
def _affine_qmm_half_tile_kernel():
    return mx.fast.metal_kernel(
        name="omlx_affine_qmm_t_half_tile",
        input_names=["w", "scales", "biases", "x", "K", "N", "M"],
        output_names=["y"],
        source=_AFFINE_QMM_HALF_TILE_SOURCE,
        header=_affine_qmm_classic_header(),
    )


def _port_affine_qmm_t(
    bits: int,
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    variant: int = 8,
    *,
    use_nax: bool | None = None,
    nax_variant: int | None = None,
    group_size: int = 64,
    stream=None,
) -> mx.array:
    if bits not in (2, 4, 5, 6, 8):
        raise ValueError(f"[quant_matmul.affine_q{bits}_qmm_t] unsupported bits.")
    if group_size not in (64, 128):
        raise ValueError(
            f"[quant_matmul.affine_q{bits}_qmm_t] unsupported group_size {group_size}."
        )
    if not (0 <= variant < len(_AFFINE_QMM_CLASSIC_VARIANTS)):
        raise ValueError(f"Unsupported affine qmm variant {variant}.")
    if (
        x.ndim < 2
        or weight.ndim != 2
        or scales.ndim != 2
        or biases.ndim != 2
    ):
        raise ValueError(
            f"[quant_matmul.affine_q{bits}_qmm_t] expected x [...,K], packed weight, "
            f"scales/biases [N,K/{group_size}], got {x.shape}, {weight.shape}, "
            f"{scales.shape}, {biases.shape}."
        )
    k = int(x.shape[-1])
    n = int(weight.shape[0])
    m = int(x.size) // k if k > 0 else 0
    half = (
        variant == _HALF_TILE_VARIANT
        and bits != 2
        and x.dtype == mx.float16
        and scales.dtype == mx.bfloat16
    )
    if x.dtype not in (mx.float16, mx.bfloat16):
        raise ValueError(
            f"[quant_matmul.affine_q{bits}_qmm_t] expected float16 or bfloat16 input, "
            f"got {x.dtype}."
        )
    if (
        weight.dtype != mx.uint32
        or biases.dtype != scales.dtype
        or (scales.dtype != x.dtype and not half)
    ):
        raise ValueError(
            f"[quant_matmul.affine_q{bits}_qmm_t] expected uint32 weight and "
            f"scale/bias dtype {x.dtype}, got {weight.dtype}, {scales.dtype}, {biases.dtype}."
        )
    bm_c, bk_c, bn_c = _AFFINE_QMM_CLASSIC_VARIANTS[variant]
    if (
        k <= 0
        or n <= 0
        or m <= 0
        or k % group_size != 0
        or k % bk_c != 0
        or n % bn_c != 0
        or int(weight.shape[1]) * 32 != k * bits
        or int(scales.shape[0]) != n
        or int(scales.shape[1]) != k // group_size
        or biases.shape != scales.shape
    ):
        raise ValueError("[quant_matmul.affine_qmm_t] unsupported shape.")

    stream_obj = _resolve_gpu_stream(stream)
    if stream_obj is None:
        raise ValueError("[quant_matmul.affine_qmm_t] unsupported shape.")

    out_shape = x.shape[:-1] + (n,)
    out_dtype = scales.dtype
    k_arr = mx.array(k, dtype=mx.int32)
    n_arr = mx.array(n, dtype=mx.int32)
    m_arr = mx.array(m, dtype=mx.int32)

    want_nax = (
        (bits != 2 and not half and _qmm_use_nax())
        if use_nax is None
        else bool(use_nax and bits != 2 and not half)
    )
    nv = QMM_NAX_VARIANT if nax_variant is None else int(nax_variant)
    if want_nax:
        if not (0 <= nv < len(_AFFINE_QMM_NAX_VARIANTS)):
            raise ValueError(f"Unsupported affine qmm NAX variant {nv}.")
        bm_n, bk_n, bn_n, wm_n, wn_n = _AFFINE_QMM_NAX_VARIANTS[nv]
        nax_key = ("affine_qmm_t_nax", bits, group_size, str(x.dtype), nv)
        if (
            is_nax_available()
            and _nax_qmm_port_available()
            and k % bk_n == 0
            and n % bn_n == 0
            and not _metal_port.failed(nax_key)
        ):
            (y,) = _affine_qmm_nax_kernel()(
                inputs=[weight, scales, biases, x, k_arr, n_arr, m_arr],
                template=[
                    ("T", x.dtype),
                    ("GROUP_SIZE", group_size),
                    ("BITS", bits),
                    ("BM", bm_n),
                    ("BK", bk_n),
                    ("BN", bn_n),
                    ("WM", wm_n),
                    ("WN", wn_n),
                ],
                grid=(
                    ((n + bn_n - 1) // bn_n) * 32,
                    ((m + bm_n - 1) // bm_n) * wm_n,
                    wn_n,
                ),
                threadgroup=(32, wm_n, wn_n),
                output_shapes=[out_shape],
                output_dtypes=[out_dtype],
                stream=stream_obj,
            )
            if _metal_port.prove(nax_key, y):
                return y

    if half:
        key = ("affine_qmm_t_half_tile", bits, group_size)
        if _metal_port.failed(key):
            raise RuntimeError("affine_qmm_t half_tile metal_kernel port failed")
        (y,) = _affine_qmm_half_tile_kernel()(
            inputs=[weight, scales, biases, x, k_arr, n_arr, m_arr],
            template=[("GROUP_SIZE", group_size), ("BITS", bits)],
            grid=(((n + 63) // 64) * 32, ((m + 63) // 64) * 2, 2),
            threadgroup=(32, 2, 2),
            output_shapes=[out_shape],
            output_dtypes=[out_dtype],
            stream=stream_obj,
        )
        if not _metal_port.prove(key, y):
            raise RuntimeError("affine_qmm_t half_tile metal_kernel port failed")
        return y

    key = ("affine_qmm_t", bits, group_size, str(x.dtype), variant)
    if _metal_port.failed(key):
        raise RuntimeError("affine_qmm_t metal_kernel port failed")
    (y,) = _affine_qmm_classic_kernel()(
        inputs=[weight, scales, biases, x, k_arr, n_arr, m_arr],
        template=[
            ("T", x.dtype),
            ("GROUP_SIZE", group_size),
            ("BITS", bits),
            ("BM", bm_c),
            ("BK", bk_c),
            ("BN", bn_c),
        ],
        grid=(((n + bn_c - 1) // bn_c) * 32, ((m + bm_c - 1) // bm_c) * 2, 2),
        threadgroup=(32, 2, 2),
        output_shapes=[out_shape],
        output_dtypes=[out_dtype],
        stream=stream_obj,
    )
    if not _metal_port.prove(key, y):
        raise RuntimeError("affine_qmm_t metal_kernel port failed")
    return y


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
        raise RuntimeError(f"{name} native kernel is unavailable")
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
    if has_symbol(name):
        return getattr(_ext, name)(
            _half_tile_rows(x, variant),
            weight,
            scales,
            biases,
            variant,
            **_qmm_nax_kwargs(bits),
            **_qmm_group_size_kwargs(group_size),
            **_native_stream_kwargs(stream),
        )
    return _port_affine_qmm_t(
        bits,
        _half_tile_rows(x, variant),
        weight,
        scales,
        biases,
        variant=variant,
        group_size=group_size,
        stream=stream,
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
    if has_symbol("moe_weighted_sum"):
        top_ks = getattr(_ext, "moe_weighted_sum_top_ks", None)
        # Builds that predate the query have these three.
        return tuple(top_ks()) if top_ks is not None else (6, 8, 10)
    if has_kernel("moe_weighted_sum"):
        return _MOE_WEIGHTED_SUM_TOP_KS
    return ()


def oq_a8_available() -> bool:
    """True when the INT8 NAX GEMM can actually run on this machine.

    Distinct from ``has_symbol``: the binding can exist in a build whose NAX
    metallib was skipped (SDK < 26.2) or on hardware without tensor units.
    """
    if _ext is not None:
        if not hasattr(_ext, "oq_a8_kernels_available"):
            return False
        try:
            return bool(_ext.oq_a8_kernels_available())
        except Exception:
            return False
    return _oq_a8_port_available()


_OQ_A8_QUANTIZE_PROLOGUE = """\
  uint tgid = threadgroup_position_in_grid.x;
  uint simd_gid = simdgroup_index_in_threadgroup;
  uint simd_lid = thread_index_in_simdgroup;
"""

_OQ_A8_DECODE_PROLOGUE = """\
  uint2 gid = thread_position_in_grid.xy;
"""

_OQ_A8_NAX_PROLOGUE = """\
  uint3 tid = threadgroup_position_in_grid;
  uint simd_gid = simdgroup_index_in_threadgroup;
"""


@functools.cache
def _oq_a8_quantize_kernel():
    return mx.fast.metal_kernel(
        name="omlx_oq_a8_quantize",
        input_names=["x", "K"],
        output_names=["qa", "sa", "ra"],
        source=_OQ_A8_QUANTIZE_PROLOGUE
        + _metal_port.kernel_body(_DIR, _OQ_A8_FILE, "oq_a8_quantize"),
        header=_metal_port.kernel_header(_DIR, _OQ_A8_FILE),
    )


@functools.cache
def _oq_a8_decode_weights_kernel():
    return mx.fast.metal_kernel(
        name="omlx_oq_a8_decode_weights",
        input_names=["w", "K"],
        output_names=["out"],
        source=_OQ_A8_DECODE_PROLOGUE
        + _metal_port.kernel_body(_DIR, _OQ_A8_FILE, "oq_a8_decode_weights"),
        header=_metal_port.kernel_header(_DIR, _OQ_A8_FILE),
    )


@functools.cache
def _oq_a8_qmm_nax_kernel():
    return mx.fast.metal_kernel(
        name="omlx_oq_a8_qmm_t_nax_v8",
        input_names=["qa", "sa", "ra", "w", "scales", "biases", "K", "N", "M"],
        output_names=["out"],
        source=_OQ_A8_NAX_PROLOGUE
        + _metal_port.kernel_body(_DIR, _OQ_A8_NAX_FILE, "oq_a8_qmm_t_nax_v8"),
        header=_metal_port.kernel_header(_DIR, _OQ_A8_NAX_FILE),
    )


@functools.cache
def _oq_q8_a8_qmm_nax_kernel():
    return mx.fast.metal_kernel(
        name="omlx_oq_q8_a8_qmm_t_nax",
        input_names=["qa", "sa", "ra", "w", "scales", "biases", "K", "N", "M"],
        output_names=["out"],
        source=_OQ_A8_NAX_PROLOGUE
        + _metal_port.kernel_body(_DIR, _OQ_Q8_A8_NAX_FILE, "oq_q8_a8_qmm_t_nax"),
        header=_metal_port.kernel_header(_DIR, _OQ_Q8_A8_NAX_FILE),
    )


def _ensure_device_buffer(arr: mx.array) -> mx.array:
    """Pad tiny (<8 elem) 1D+ inputs so metal_kernel binds them as ``device``."""
    if arr.size >= _METAL_MIN_DEVICE_ELEMS:
        return arr
    flat = arr.reshape(-1)
    pad = mx.zeros((_METAL_MIN_DEVICE_ELEMS - int(flat.size),), dtype=arr.dtype)
    return mx.concatenate([flat, pad], axis=0)


def _port_oq_a8_quantize(
    x: mx.array,
    act_mode: int = 0,
    *,
    stream=None,
) -> tuple[mx.array, mx.array, mx.array]:
    if x.ndim < 2:
        raise ValueError("[quant_matmul.oq_a8_quantize] expected rank >= 2.")
    if x.dtype not in (mx.float16, mx.bfloat16):
        raise ValueError(
            "[quant_matmul.oq_a8_quantize] expected float16 or bfloat16 input, "
            f"got {x.dtype}."
        )
    if act_mode not in (0, 1):
        raise ValueError(f"Unsupported oQ A8 activation mode {act_mode}.")
    k = int(x.shape[-1])
    if k <= 0 or k % _OQ_GROUP_SIZE != 0:
        raise ValueError(
            f"[quant_matmul.oq_a8_quantize] K={k} must be a positive multiple of "
            f"{_OQ_GROUP_SIZE}."
        )
    m = int(x.size) // k
    groups = k // _OQ_GROUP_SIZE
    stream_obj = _resolve_gpu_stream(stream)
    if stream_obj is None:
        raise ValueError("[quant_matmul.oq_a8_quantize] requires the GPU stream.")
    qa_shape = x.shape
    ra_shape = x.shape[:-1] + (groups,)
    sa_shape = (m,) if act_mode == 0 else ra_shape
    threads = 32 * _OQ_QUANT_SIMDGROUPS
    key = ("oq_a8_quantize", str(x.dtype), act_mode)
    if _metal_port.failed(key):
        raise RuntimeError("oq_a8_quantize metal_kernel port failed")
    qa, sa, ra = _oq_a8_quantize_kernel()(
        inputs=[x, mx.array(k, dtype=mx.int32)],
        template=[("T", x.dtype), ("ACT_MODE", act_mode)],
        grid=(m * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[qa_shape, sa_shape, ra_shape],
        output_dtypes=[mx.int8, mx.float32, mx.int16],
        stream=stream_obj,
    )
    if not _metal_port.prove(key, (qa, sa, ra)):
        raise RuntimeError("oq_a8_quantize metal_kernel port failed")
    return qa, sa, ra


def _port_oq_a8_qmm_t(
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
    if bits not in (4, 5, 6, 8):
        raise ValueError(
            f"[quant_matmul.oq_a8_qmm_t] bits {bits} unsupported "
            "(expected 4, 5, 6 or 8)."
        )
    if bits == 8 and packed:
        raise ValueError("[quant_matmul.oq_a8_qmm_t] Q8 has no packed layout.")
    if act_mode not in (0, 1):
        raise ValueError(f"Unsupported oQ A8 activation mode {act_mode}.")
    v_idx = variant - 800
    if not (0 <= v_idx < len(_OQ_A8_NAX_VARIANTS)):
        raise ValueError(f"Unsupported oQ A8 variant {variant}.")
    if qa.dtype != mx.int8 or sa.dtype != mx.float32 or ra.dtype != mx.int16:
        raise ValueError(
            "[quant_matmul.oq_a8_qmm_t] expected int8 Qa, float32 Sa and int16 Ra, "
            f"got {qa.dtype}, {sa.dtype}, {ra.dtype}."
        )
    if weight.dtype != mx.uint32:
        raise ValueError(
            "[quant_matmul.oq_a8_qmm_t] expected uint32 packed weight, "
            f"got {weight.dtype}."
        )
    out_dtype = scales.dtype
    if out_dtype not in (mx.float16, mx.bfloat16):
        raise ValueError(
            "[quant_matmul.oq_a8_qmm_t] expected float16 or bfloat16 scales, "
            f"got {out_dtype}."
        )
    if biases.dtype != out_dtype:
        raise ValueError(
            "[quant_matmul.oq_a8_qmm_t] scales and biases must share a dtype."
        )
    if qa.ndim < 2 or weight.ndim != 2 or (
        not packed and (scales.ndim != 2 or biases.ndim != 2)
    ):
        raise ValueError("[quant_matmul.oq_a8_qmm_t] unexpected input ranks.")
    k = int(qa.shape[-1])
    n = int(weight.shape[0])
    m = int(qa.size) // k if k > 0 else 0
    groups = k // _OQ_GROUP_SIZE
    if k <= 0 or n <= 0 or m <= 0 or k % _OQ_GROUP_SIZE != 0:
        raise ValueError(f"[quant_matmul.oq_a8_qmm_t] bad shape M={m} N={n} K={k}.")
    if int(weight.shape[1]) * 32 != k * bits:
        raise ValueError(
            f"[quant_matmul.oq_a8_qmm_t] packed weight {weight.shape} does not "
            f"match K={k} at {bits} bits."
        )
    if packed and (
        bits != 4
        or out_dtype != mx.bfloat16
        or n % _OQ_PACKED_TILE_N != 0
        or groups % 4 != 0
    ):
        raise ValueError(
            f"[quant_matmul.oq_a8_qmm_t] the packed layout needs Q4, bfloat16 "
            f"metadata, N % {_OQ_PACKED_TILE_N} == 0 and K % 256 == 0; got "
            f"bits={bits} N={n} K={k}."
        )
    sc_size = n * groups
    sc_ok = (
        (int(scales.size) == sc_size and int(biases.size) == sc_size)
        if packed
        else (
            (
                (int(scales.shape[0]) == n and int(scales.shape[1]) == groups)
                if bits == 8
                else (int(scales.shape[0]) == groups and int(scales.shape[1]) == n)
            )
            and biases.shape == scales.shape
        )
    )
    if not sc_ok:
        raise ValueError(
            f"[quant_matmul.oq_a8_qmm_t] scales {scales.shape} incompatible with "
            f"N={n} groups={groups}."
        )
    if int(ra.size) != m * groups:
        raise ValueError("[quant_matmul.oq_a8_qmm_t] Ra does not match [M, K/64].")
    expected_sa = m if act_mode == 0 else m * groups
    if int(sa.size) != expected_sa:
        raise ValueError(
            "[quant_matmul.oq_a8_qmm_t] Sa does not match the activation scale mode."
        )

    if bits == 8:
        bm, bn, wm, wn = (
            (64, _OQ_Q8_TILE_N, 2, 2)
            if m <= _OQ_Q8_WIDE_TILE_MAX_ROWS
            else (32, _OQ_Q8_TILE_N, 1, 2)
        )
    else:
        bm, bn, wm, wn = _OQ_A8_NAX_VARIANTS[v_idx]
    if n % bn != 0:
        raise ValueError(
            f"[quant_matmul.oq_a8_qmm_t] N={n} is not a multiple of the tile BN={bn}."
        )
    stream_obj = _resolve_gpu_stream(stream)
    if stream_obj is None:
        raise ValueError("[quant_matmul.oq_a8_qmm_t] requires the GPU stream.")
    if not _oq_a8_port_available():
        raise RuntimeError(
            "[quant_matmul.oq_a8_qmm_t] the NAX metal_kernel port is unavailable."
        )

    out_shape = qa.shape[:-1] + (n,)
    inputs = [
        qa,
        _ensure_device_buffer(sa),
        _ensure_device_buffer(ra),
        weight,
        scales,
        biases,
        mx.array(k, dtype=mx.int32),
        mx.array(n, dtype=mx.int32),
        mx.array(m, dtype=mx.int32),
    ]
    grid = ((n // bn) * 32, ((m + bm - 1) // bm) * wm, wn)
    threadgroup = (32, wm, wn)
    if bits == 8:
        key = ("oq_q8_a8_qmm_t_nax", act_mode, str(out_dtype), wm, wn)
        if _metal_port.failed(key):
            raise RuntimeError("oq_q8_a8_qmm_t_nax metal_kernel port failed")
        (out,) = _oq_q8_a8_qmm_nax_kernel()(
            inputs=inputs,
            template=[
                ("T", out_dtype),
                ("ACT_MODE", act_mode),
                ("WM", wm),
                ("WN", wn),
            ],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[out_shape],
            output_dtypes=[out_dtype],
            stream=stream_obj,
        )
    else:
        key = ("oq_a8_qmm_t_nax_v8", bits, act_mode, str(out_dtype), wm, wn, packed)
        if _metal_port.failed(key):
            raise RuntimeError("oq_a8_qmm_t_nax_v8 metal_kernel port failed")
        (out,) = _oq_a8_qmm_nax_kernel()(
            inputs=inputs,
            template=[
                ("T", out_dtype),
                ("BITS", bits),
                ("ACT_MODE", act_mode),
                ("WM", wm),
                ("WN", wn),
                ("PACKED", bool(packed)),
            ],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[out_shape],
            output_dtypes=[out_dtype],
            stream=stream_obj,
        )
    if not _metal_port.prove(key, out):
        raise RuntimeError("oq_a8_qmm_t metal_kernel port failed")
    return out


def _port_oq_a8_decode_weights(
    weight: mx.array,
    bits: int,
    group_count: int,
    *,
    stream=None,
) -> mx.array:
    if bits not in (4, 5, 6, 8):
        raise ValueError(
            f"[quant_matmul.oq_a8_decode_weights] bits {bits} unsupported "
            "(expected 4, 5, 6 or 8)."
        )
    if group_count <= 0:
        raise ValueError(
            f"[quant_matmul.oq_a8_decode_weights] group_count must be positive, "
            f"got {group_count}."
        )
    if weight.ndim != 2 or weight.dtype != mx.uint32:
        raise ValueError(
            "[quant_matmul.oq_a8_decode_weights] expected 2D uint32 packed weight."
        )
    k = group_count * _OQ_GROUP_SIZE
    n = int(weight.shape[0])
    if n <= 0 or int(weight.shape[1]) * 32 != k * bits:
        raise ValueError(
            f"[quant_matmul.oq_a8_decode_weights] weight shape {weight.shape} "
            f"does not match K={k} at {bits} bits."
        )
    stream_obj = _resolve_gpu_stream(stream)
    if stream_obj is None:
        raise ValueError(
            "[quant_matmul.oq_a8_decode_weights] requires the GPU stream."
        )
    key = ("oq_a8_decode_weights", bits)
    if _metal_port.failed(key):
        raise RuntimeError("oq_a8_decode_weights metal_kernel port failed")
    tg = min(group_count, 32)
    (out,) = _oq_a8_decode_weights_kernel()(
        inputs=[weight, mx.array(k, dtype=mx.int32)],
        template=[("BITS", bits)],
        grid=(group_count, n, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n, k)],
        output_dtypes=[mx.int8],
        stream=stream_obj,
    )
    if not _metal_port.prove(key, out):
        raise RuntimeError("oq_a8_decode_weights metal_kernel port failed")
    return out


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
    if _ext is not None and hasattr(_ext, "oq_a8_quantize"):
        qa, sa, ra = _ext.oq_a8_quantize(
            x,
            act_mode,
            **_native_stream_kwargs(stream),
        )
        return qa, sa, ra
    if has_kernel("oq_a8_quantize"):
        return _port_oq_a8_quantize(x, act_mode, stream=stream)
    raise RuntimeError("oq_a8_quantize native kernel is unavailable")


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
    if _ext is not None and hasattr(_ext, "oq_a8_qmm_t"):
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
    if has_kernel("oq_a8_qmm_t"):
        return _port_oq_a8_qmm_t(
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
            stream=stream,
        )
    raise RuntimeError("oq_a8_qmm_t native kernel is unavailable")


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
    if _ext is not None and hasattr(_ext, "oq_a8_decode_weights"):
        return _ext.oq_a8_decode_weights(
            weight,
            bits,
            group_count,
            **_native_stream_kwargs(stream),
        )
    if has_kernel("oq_a8_decode_weights"):
        return _port_oq_a8_decode_weights(
            weight,
            bits,
            group_count,
            stream=stream,
        )
    raise RuntimeError(
        "oq_a8_decode_weights native kernel is unavailable"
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
