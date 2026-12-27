# SPDX-License-Identifier: Apache-2.0
"""Shared bit-exact snapshot, ULP, and cross-runtime dump/compare helpers for parity tests."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np


def raw_bits(arr: mx.array) -> np.ndarray:
    """Return a contiguous numpy view of the exact bit representation of ``arr``."""
    mx.eval(arr)
    a = mx.contiguous(arr)
    mx.eval(a)
    if a.dtype in (mx.bfloat16, mx.float16):
        return np.array(a.view(mx.uint16), copy=True)
    if a.dtype == mx.float32:
        return np.array(a.view(mx.uint32), copy=True)
    if a.dtype in (mx.int32, mx.uint32, mx.int64, mx.uint8, mx.bool_):
        return np.array(a, copy=True)
    return np.array(a.astype(mx.float32).view(mx.uint32), copy=True)


def to_f32(raw: np.ndarray, dtype_str: str) -> np.ndarray:
    """Decode raw bit views returned by :func:`raw_bits` into float32 values."""
    if "bfloat16" in dtype_str:
        return (raw.astype(np.uint32) << 16).view(np.float32)
    if "float16" in dtype_str:
        return raw.view(np.float16).astype(np.float32)
    if "float32" in dtype_str:
        if raw.dtype == np.uint32:
            return raw.view(np.float32)
        return raw.astype(np.float32)
    return raw.astype(np.float32)


def ulp_distance(a_raw: np.ndarray, b_raw: np.ndarray, dtype_str: str) -> int:
    """Return max IEEE-754 ULP distance across ``a_raw`` and ``b_raw`` (sign-safe)."""
    if a_raw.size == 0:
        return 0
    if "float32" in dtype_str:
        ai = a_raw.view(np.uint32).astype(np.int64) if a_raw.dtype != np.uint32 else a_raw.astype(np.int64)
        bi = b_raw.view(np.uint32).astype(np.int64) if b_raw.dtype != np.uint32 else b_raw.astype(np.int64)
        ao = np.where(ai < 0x80000000, ai + 0x80000000, 0x80000000 - (ai & 0x7FFFFFFF))
        bo = np.where(bi < 0x80000000, bi + 0x80000000, 0x80000000 - (bi & 0x7FFFFFFF))
        return int(np.max(np.abs(ao - bo)))
    if "bfloat16" in dtype_str or "float16" in dtype_str:
        ai = a_raw.astype(np.int32)
        bi = b_raw.astype(np.int32)
        ao = np.where(ai < 0x8000, ai + 0x8000, 0x8000 - (ai & 0x7FFF))
        bo = np.where(bi < 0x8000, bi + 0x8000, 0x8000 - (bi & 0x7FFF))
        return int(np.max(np.abs(ao - bo)))
    return -1


def record_snap(
    snaps: dict[str, dict[str, Any]],
    snap_arrays: dict[str, np.ndarray],
    name: str,
    arr: mx.array,
    *,
    store_array: bool = True,
    slice_limit: int | None = None,
    check_finite: bool = True,
    include_max_abs: bool = False,
    extra: dict[str, Any] | None = None,
) -> mx.array:
    """Record SHA-256 metadata and optional bit-exact array payload for ``arr``."""
    u = raw_bits(arr)
    f32 = None
    if arr.dtype in (mx.bfloat16, mx.float16, mx.float32):
        f32 = to_f32(u, str(arr.dtype))
        if check_finite:
            assert np.all(np.isfinite(f32)), f"{name} produced non-finite values"
    info: dict[str, Any] = {
        "sha256": hashlib.sha256(u.tobytes()).hexdigest(),
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
    }
    if include_max_abs:
        vals = f32 if f32 is not None else to_f32(u, str(arr.dtype))
        info["max_abs"] = float(np.max(np.abs(vals))) if vals.size else 0.0
    if slice_limit is not None:
        info["saved"] = "slice"
    elif store_array:
        info["saved"] = "full"
    if extra:
        info["extra"] = extra
    snaps[name] = info
    if store_array:
        snap_arrays[name] = u.reshape(-1)[:slice_limit].copy() if slice_limit is not None else u
    return arr


def resolve_parity_dirs() -> tuple[Path | None, Path | None]:
    """Return ``(dump_dir, ref_dir)`` from env, refusing identical paths."""
    dump_raw = os.environ.get("OMLX_PARITY_DUMP")
    ref_raw = os.environ.get("OMLX_PARITY_REF")
    dump_dir = Path(dump_raw).expanduser().resolve() if dump_raw else None
    ref_dir = Path(ref_raw).expanduser().resolve() if ref_raw else None
    if dump_dir is not None and ref_dir is not None:
        same = dump_dir == ref_dir
        if not same and dump_dir.exists() and ref_dir.exists():
            same = os.path.samefile(dump_dir, ref_dir)
        if same:
            raise ValueError(
                f"OMLX_PARITY_DUMP and OMLX_PARITY_REF must not point to the same folder: {dump_dir}"
            )
    return dump_dir, ref_dir


def compare_or_dump(
    tag: str,
    snaps: dict[str, dict[str, Any]],
    snap_arrays: dict[str, np.ndarray],
    *,
    meta_extra: dict[str, Any] | None = None,
    dispatch: dict[str, int] | None = None,
    strict_dispatch: bool = False,
    require_stock_ref: bool = False,
    require_stock_native_ref: bool = False,
) -> None:
    """Compare checkpoints against ``OMLX_PARITY_REF`` (first) and/or write to ``OMLX_PARITY_DUMP``."""
    dump_dir, ref_dir = resolve_parity_dirs()

    payload: dict[str, Any] = {"mlx_version": str(mx.__version__)}
    if meta_extra:
        payload.update(meta_extra)
    if dispatch is not None:
        payload["dispatch"] = dict(sorted(dispatch.items()))
    payload["snaps"] = snaps

    if ref_dir is not None:
        ref_meta = json.loads((ref_dir / f"{tag}.json").read_text())
        ref_npz = np.load(ref_dir / f"{tag}.npz")
        if require_stock_ref or require_stock_native_ref:
            ref_ver = ref_meta.get("mlx_version")
            assert isinstance(ref_ver, str) and ref_ver, f"[{tag}] ref_meta missing mlx_version"
            if require_stock_native_ref:
                assert isinstance(ref_meta.get("quant_native"), bool), (
                    f"[{tag}] ref_meta missing quant_native"
                )
            if "+quicksilver" in str(mx.__version__) and not os.environ.get(
                "OMLX_PARITY_ALLOW_SAME_BACKEND"
            ):
                assert "+quicksilver" not in ref_ver, (
                    f"[{tag}] expected stock MLX reference, got mlx_version={ref_ver!r}"
                )
                if require_stock_native_ref:
                    assert ref_meta["quant_native"] is True, (
                        f"[{tag}] expected native _ext in stock reference, got quant_native={ref_meta['quant_native']!r}"
                    )

        ref_snaps = ref_meta["snaps"]
        assert list(snaps.keys()) == list(ref_snaps.keys()), (
            f"[{tag}] checkpoint keys differ: "
            f"ours={list(snaps.keys())} ref={list(ref_snaps.keys())}"
        )

        diffs: list[str] = []
        for name, info in snaps.items():
            rinfo = ref_snaps[name]
            if info["shape"] != rinfo["shape"] or info["dtype"] != rinfo["dtype"]:
                diffs.append(
                    f"{name}: metadata mismatch ours=({info['shape']}, {info['dtype']}) "
                    f"ref=({rinfo['shape']}, {rinfo['dtype']})"
                )
                continue
            if info["sha256"] != rinfo["sha256"]:
                if name in snap_arrays and name in ref_npz:
                    a_raw = snap_arrays[name]
                    b_raw = ref_npz[name]
                    if a_raw.shape != b_raw.shape:
                        diffs.append(
                            f"{name}: shape mismatch ours={a_raw.shape} ref={b_raw.shape}"
                        )
                        continue
                    diff_mask = a_raw != b_raw
                    n_diff = int(np.sum(diff_mask))
                    if n_diff:
                        a_f = to_f32(a_raw, info["dtype"])
                        b_f = to_f32(b_raw, rinfo["dtype"])
                        max_abs = float(np.max(np.abs(a_f - b_f)))
                        max_ulp = ulp_distance(
                            a_raw[diff_mask], b_raw[diff_mask], info["dtype"]
                        )
                        first_idx = tuple(int(i) for i in np.argwhere(diff_mask)[0])
                        diffs.append(
                            f"{name}: {n_diff}/{a_raw.size} elems differ "
                            f"(max_abs={max_abs:.6g}, max_ulp={max_ulp}, "
                            f"first_idx={first_idx}, ours={a_f[first_idx]:.6g} ref={b_f[first_idx]:.6g})"
                        )
                    else:
                        diffs.append(
                            f"{name}: sha256 differs (stored slice matched; "
                            f"ours={info['sha256'][:12]} ref={rinfo['sha256'][:12]})"
                        )
                else:
                    diffs.append(
                        f"{name}: sha256 differs ours={info['sha256'][:12]} ref={rinfo['sha256'][:12]}"
                    )

        if strict_dispatch and dispatch is not None and dict(dispatch) != ref_meta.get("dispatch"):
            diffs.insert(
                0,
                f"dispatch counts differ: ours={dict(sorted(dispatch.items()))} "
                f"ref={ref_meta.get('dispatch')}",
            )

        assert not diffs, (
            f"[{tag}] cross-runtime parity failed ({len(diffs)} mismatches; first is root cause):\n  "
            + "\n  ".join(diffs[:20])
        )

    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)
        (dump_dir / f"{tag}.json").write_text(json.dumps(payload, indent=2))
        np.savez(dump_dir / f"{tag}.npz", **snap_arrays)
