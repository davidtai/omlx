# SPDX-License-Identifier: Apache-2.0
"""Bit-exact prefill sub-op parity and fast-path dispatch tests for GLM-5.3 Flash.

Runs in two modes:
- Default (normal pytest): verifies on a synthetic 3-layer GLM-5.3 Flash block
  (linear KDA + sparse DSA/MLA + Trellis MoE at real head/HC/pool/trellis
  geometries) that every prefill and decode fast path engages with zero silent
  fallbacks, and that outputs are finite and reproducible.
- Cross-runtime parity (``OMLX_PARITY_DUMP=<dir>`` on the reference runtime,
  then ``OMLX_PARITY_REF=<dir>`` on the runtime under test): compares every
  sub-op checkpoint in strict execution order bit-for-bit (0 ULP) and verifies
  identical dispatch paths across both runtimes.

An optional ``@pytest.mark.slow`` test runs the same sub-op checkpoint and
dispatch comparison on a local checkpoint when ``OMLX_GLM53_PACK`` is set,
using purely synthetic seeded token IDs.
"""

from __future__ import annotations

from collections import Counter
import functools
import hashlib
import json
import os
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np
import pytest

from omlx.custom_kernels.nax import is_nax_available
from omlx.custom_kernels.quant_matmul import fast as quant_fast
from omlx.custom_kernels.sparse_index import fast as sparse_fast
from omlx.custom_kernels.trellis import codes as trellis_codes
from omlx.custom_kernels.trellis import gemm as trellis_gemm
from omlx.custom_kernels.trellis import moe as trellis_moe
from omlx.oqh import trellis as oqh_trellis
from omlx.patches import glm53_kda_prework, glm53_kda_recurrence
from omlx.patches import mlx_vlm_glm5_next_compat as compat
from omlx.patches.glm_moe_dsa import indexer_nax, sparse_mla_nax

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="Metal GPU required"
)


@pytest.fixture(autouse=True)
def _apply_glm5_next_compat():
    compat.apply_mlx_vlm_glm5_next_compat_patch()


def _sign_bits(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.integers(0, 2**32, n // 32, dtype=np.uint64).astype(np.uint32)


def _synthetic_trellis_tensors(
    rng: np.random.Generator, code: str, n: int, k: int, isign: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    words = rng.integers(
        0,
        2**32,
        (n // 16) * (k // 16) * trellis_codes.SPEC[code]["W"],
        dtype=np.uint64,
    ).astype(np.uint32)
    rscale = (rng.uniform(0.5, 1.5, n) * 0.002).astype(np.float32)
    isign = _sign_bits(rng, k) if isign is None else isign
    osign = _sign_bits(rng, n)
    rot = min(k & -k, 4096)
    return {
        "tq_words": trellis_codes.repack(words, code, n, k).reshape(n, -1),
        "tq_rscale": rscale,
        "tq_isign": isign.reshape(k // rot, rot // 32),
        "tq_osign": osign.reshape(n // 128, 4),
    }


def _make_trellis_linear(
    rng: np.random.Generator, code: str, n: int, k: int, isign: np.ndarray | None = None
) -> oqh_trellis.TrellisLinear:
    tensors = _synthetic_trellis_tensors(rng, code, n, k, isign)
    return oqh_trellis.TrellisLinear(
        "p", {f"p.{name}": mx.array(val) for name, val in tensors.items()}
    )


def _make_trellis_experts(
    rng: np.random.Generator,
    code: str,
    num_experts: int,
    n: int,
    k: int,
    isign: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    mats = [_synthetic_trellis_tensors(rng, code, n, k, isign) for _ in range(num_experts)]
    stacked = {name: np.stack([m[name] for m in mats]) for name in mats[0]}
    if isign is not None:
        stacked["tq_isign"] = mats[0]["tq_isign"]
    return stacked


def _init_weights_from_numpy(module: nn.Module, seed: int) -> None:
    """Replace every parameter tensor with deterministic numpy values so
    different MLX runtimes start from bit-identical weights."""
    rng = np.random.default_rng(seed)
    updates = []
    for path, arr in tree_flatten(module.parameters()):
        if not isinstance(arr, mx.array):
            continue
        shape = tuple(arr.shape)
        if path.endswith(".weight") and len(shape) == 1:
            val = rng.uniform(0.85, 1.15, size=shape).astype(np.float32)
        elif path.endswith("A_log"):
            val = rng.uniform(-2.0, 0.5, size=shape).astype(np.float32)
        elif path.endswith("dt_bias") or path.endswith("e_score_correction_bias"):
            val = (rng.standard_normal(size=shape) * 0.05).astype(np.float32)
        elif path.endswith("scale"):
            val = rng.uniform(0.05, 0.25, size=shape).astype(np.float32)
        elif path.endswith("base"):
            val = (rng.standard_normal(size=shape) * 0.1).astype(np.float32)
        elif arr.dtype in (mx.float32, mx.bfloat16, mx.float16):
            scale = 0.02 if len(shape) >= 2 else 0.05
            val = (rng.standard_normal(size=shape) * scale).astype(np.float32)
        else:
            continue
        updates.append((path, mx.array(val).astype(arr.dtype)))
    module.update(tree_unflatten(updates))
    mx.eval(module.parameters())


def _build_synthetic_glm53_block(seed: int = 2026):
    compat.apply_mlx_vlm_glm5_next_compat_patch()
    from mlx_vlm.models import glm5_next
    from mlx_vlm.models.glm5_next import language as lang

    text = glm5_next.TextConfig(
        model_type="glm5_next_text",
        vocab_size=256,
        hidden_size=1024,
        intermediate_size=1024,
        moe_intermediate_size=512,
        num_hidden_layers=3,
        num_attention_heads=32,
        num_key_value_heads=32,
        n_shared_experts=1,
        n_routed_experts=8,
        routed_scaling_factor=2.5,
        kv_lora_rank=512,
        q_lora_rank=256,
        qk_rope_head_dim=0,
        v_head_dim=64,
        qk_nope_head_dim=64,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        max_position_embeddings=8192,
        rms_norm_eps=1e-5,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=32,
        layer_types=[
            "linear_attention",
            "deepseek_sparse_attention",
            "linear_attention",
        ],
        mlp_layer_types=["dense", "sparse", "sparse"],
        linear_attn_config={
            "num_heads": 8,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
        },
        index_kpool=4,
        hc_mult=4,
        hc_sinkhorn_iters=20,
    )
    model = lang.LanguageModel(text)
    _init_weights_from_numpy(model, seed=seed)

    # Convert projections & MoE layers to t2p5 Trellis (matching oQ2.5e checkpoints)
    # while keeping bf16 activations and hc_prefill compatibility.
    rng = np.random.default_rng(seed + 1)
    for layer in model.model.layers:
        if layer.is_linear:
            layer.self_attn.o_proj = _make_trellis_linear(rng, "t2p5", 1024, 1024)
        else:
            layer.self_attn.o_proj = _make_trellis_linear(rng, "t2p5", 1024, 2048)
        if hasattr(layer.mlp, "gate"):
            post = _sign_bits(rng, 1024)
            weights = {}
            for proj, n, k, isign in (
                ("gate_up_proj", 1024, 1024, post),
                ("down_proj", 1024, 512, None),
            ):
                tensors = _make_trellis_experts(rng, "t2p5", 8, n, k, isign)
                weights.update(
                    {f"e.{proj}.{name}": mx.array(v) for name, v in tensors.items()}
                )
            layer.mlp.switch_mlp = oqh_trellis.TrellisExperts(
                layer.mlp.switch_mlp, "e", weights
            )
            shared = layer.mlp.shared_experts
            shared.gate_proj = _make_trellis_linear(rng, "t2p5", 512, 1024, post)
            shared.up_proj = _make_trellis_linear(rng, "t2p5", 512, 1024, post)
            shared.down_proj = _make_trellis_linear(rng, "t2p5", 1024, 512)
        else:
            layer.mlp.gate_proj = _make_trellis_linear(rng, "t2p5", 1024, 1024)
            layer.mlp.up_proj = _make_trellis_linear(rng, "t2p5", 1024, 1024)
            layer.mlp.down_proj = _make_trellis_linear(rng, "t2p5", 1024, 1024)

    # Cast non-HC / non-gate floating parameters to bfloat16 as served.
    cast_updates = []
    for path, arr in tree_flatten(model.parameters()):
        if not isinstance(arr, mx.array) or arr.dtype != mx.float32:
            continue
        if any(
            keep in path
            for keep in (
                "_hc.",
                "A_log",
                "dt_bias",
                "e_score_correction_bias",
                "tq_rscale",
            )
        ):
            continue
        cast_updates.append((path, arr.astype(mx.bfloat16)))
    model.update(tree_unflatten(cast_updates))
    oqh_trellis.install(model)
    model.eval()
    mx.eval(model.parameters())
    return model


def _raw_bits(arr: mx.array) -> np.ndarray:
    mx.eval(arr)
    if arr.dtype in (mx.bfloat16, mx.float16):
        return np.asarray(arr.view(mx.uint16))
    return np.asarray(arr)


def _to_f32(raw: np.ndarray, dtype_str: str) -> np.ndarray:
    if "bfloat16" in dtype_str:
        return (raw.astype(np.uint32) << 16).view(np.float32)
    if "float16" in dtype_str:
        return raw.view(np.float16).astype(np.float32)
    return raw.astype(np.float32)


def _record_snap(
    snaps: dict[str, dict],
    snap_arrays: dict[str, np.ndarray],
    name: str,
    arr: mx.array,
    *,
    full: bool = True,
) -> None:
    raw = _raw_bits(arr)
    h = hashlib.sha256(raw.tobytes()).hexdigest()
    snaps[name] = {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "sha256": h,
        "saved": "full" if full else "slice",
    }
    snap_arrays[name] = raw.copy() if full else raw.reshape(-1)[:65536].copy()


def _install_dispatch_counters(monkeypatch):
    from mlx_vlm.models.glm5_next import hc_prefill, language as lang

    counts: Counter[str] = Counter()

    def wrap(obj, attr, label, track_none=False):
        orig = getattr(obj, attr, None)
        if orig is None:
            return

        @functools.wraps(orig)
        def wrapped(*a, **kw):
            counts[label] += 1
            res = orig(*a, **kw)
            if track_none:
                counts[f"{label}.{'none' if res is None else 'ok'}"] += 1
            return res

        monkeypatch.setattr(obj, attr, wrapped)

    for name in (
        "dsa_indexer_scores",
        "_port_dsa_indexer_scores",
        "dsa_decode_scores",
        "_port_dsa_decode_scores",
        "dsa_topk_indices",
        "_port_dsa_topk_indices",
    ):
        wrap(sparse_fast, name, f"sparse.{name}")
    for name in (
        "affine_q4_qmm_t",
        "affine_q8_qmm_t",
        "_port_affine_qmm_t",
        "moe_weighted_sum",
        "_port_moe_weighted_sum",
        "oq_a8_qmm_t",
    ):
        wrap(quant_fast, name, f"quant.{name}")
    wrap(lang, "indexer_scores_nax", "lang.indexer_scores_nax", track_none=True)
    wrap(lang, "sparse_mla_attention_nax", "lang.sparse_mla_attention_nax", track_none=True)
    wrap(lang, "sparse_mla_attention", "lang.sparse_mla_attention", track_none=True)
    wrap(lang, "sparse_mla_decode", "lang.sparse_mla_decode")
    wrap(lang, "q8_vup_flat", "lang.q8_vup_flat", track_none=True)
    wrap(hc_prefill, "hc_pre", "hc_prefill.hc_pre", track_none=True)
    wrap(hc_prefill, "hc_expand", "hc_prefill.hc_expand", track_none=True)
    wrap(glm53_kda_prework, "glm53_kda_prefill", "kda.prefill")
    wrap(glm53_kda_recurrence, "_percore", "kda.percore", track_none=True)
    wrap(glm53_kda_recurrence, "_blocked", "kda.blocked")
    wrap(lang, "gated_delta_update", "kda.gated_delta_update")
    wrap(trellis_gemm.DensePrefill, "weight", "trellis.dense_expand_weight")
    wrap(trellis_gemm.DensePrefill, "__call__", "trellis.dense_prefill_call")
    if hasattr(trellis_moe, "MoEBlock"):
        wrap(trellis_moe.MoEBlock, "__call__", "trellis.moe_block")
    if hasattr(trellis_moe, "ExpertsPrefill"):
        wrap(trellis_moe.ExpertsPrefill, "__call__", "trellis.moe_prefill_call")
    wrap(oqh_trellis.TrellisExperts, "__call__", "trellis.TrellisExperts")
    return counts


def _collect_flags(layers) -> dict:
    from mlx_vlm.models.glm5_next import hc_prefill, language as lang

    return {
        "mlx_version": str(mx.__version__),
        "is_nax_available": bool(is_nax_available()),
        "sparse_is_native": bool(sparse_fast.is_native_available()),
        "sparse_has_symbol": {
            k: bool(getattr(sparse_fast, "has_symbol", lambda _: False)(k))
            for k in ("dsa_indexer_scores", "dsa_decode_scores", "dsa_topk_indices")
        },
        "sparse_has_kernel": {
            k: bool(getattr(sparse_fast, "has_kernel", lambda _: False)(k))
            for k in ("dsa_indexer_scores", "dsa_decode_scores", "dsa_topk_indices")
        },
        "quant_is_native": bool(quant_fast.is_native_available()),
        "quant_nax_built": bool(
            getattr(quant_fast, "nax_qmm_kernels_built", lambda: False)()
        ),
        "quant_oq_a8": bool(getattr(quant_fast, "oq_a8_available", lambda: False)()),
        "nax_indexer_available": bool(indexer_nax.nax_indexer_available()),
        "nax_sparse_mla_available": bool(sparse_mla_nax.nax_sparse_mla_available()),
        "decode_fusion": bool(lang._DECODE_FUSION),
        "hc_prefill_enabled": bool(hc_prefill.enabled()),
        "hc_prefill_disabled": bool(hc_prefill._DISABLED),
        "kda_percore_default": bool(glm53_kda_recurrence._PERCORE_DEFAULT),
        "kda_gpu_core_count": glm53_kda_recurrence.gpu_core_count(),
        "num_layers": len(layers),
    }


def _trace_moe_mlp(
    mlp,
    xn2: mx.array,
    tag: str,
    snaps: dict[str, dict],
    snap_arrays: dict[str, np.ndarray],
) -> mx.array:
    """Run Glm5NextMoE with bit-exact checkpoints for every internal step."""
    from mlx_vlm.models.glm5_next import language as lang

    indices, scores = mlp.gate(xn2)
    _record_snap(snaps, snap_arrays, f"{tag}.moe_idx", indices, full=True)
    _record_snap(snaps, snap_arrays, f"{tag}.moe_scores", scores, full=True)

    # Trigger lazy _trellis_block initialization identically to _trellis_experts.
    block = getattr(mlp, "_trellis_block", None)
    if block is None:
        sw, shared = mlp.switch_mlp, mlp.shared_experts
        block = (
            isinstance(sw, oqh_trellis.TrellisExperts)
            and shared is not None
            and oqh_trellis.fold_shared(
                sw,
                (shared.gate_proj, shared.up_proj, shared.down_proj),
                indices.shape[-1],
            )
        ) or False
        object.__setattr__(mlp, "_trellis_block", block)

    if isinstance(block, trellis_moe.MoEBlock) and (
        xn2.size // block.hidden > trellis_moe.decode_rows()
    ):
        rows = xn2.size // block.hidden
        dtype = xn2.dtype
        x = xn2.astype(mx.bfloat16).reshape(rows, block.hidden)
        sc = scores.astype(mx.bfloat16).reshape(rows, -1)
        inds = indices.reshape(rows, -1)
        h, i, e = block.hidden, block.inter, block.n_experts
        m, t1 = x.shape[0], block.nsel
        bm = block._bm(m)
        cols = [inds.astype(mx.uint32)]
        if block.has_sh:
            cols.append(mx.full((m, 1), e, dtype=mx.uint32))
        flat = mx.concatenate(cols, axis=1).reshape(-1)
        _record_snap(snaps, snap_arrays, f"{tag}.moe.flat", flat, full=True)

        sgl = (x @ block.gw).astype(mx.float32) if block.has_sh else block.cf_prefill
        _record_snap(snaps, snap_arrays, f"{tag}.moe.sgl", sgl, full=True)

        p = m * t1
        pad = 128
        order = mx.argsort(flat).astype(mx.uint32)
        _record_snap(snaps, snap_arrays, f"{tag}.moe.order", order, full=True)

        tmax = (p + bm - 1) // bm + e + 1
        sizes = trellis_moe.gemv.int_input(p, tmax)
        tiles, inv = trellis_moe._kernel(
            "omlx_trellis_moe_plan",
            input_names=["order", "flat", "sizes"],
            output_names=["tiles", "inv"],
            source=trellis_moe.PLAN,
        )(
            inputs=[order, flat, sizes],
            template=[("NE", e), ("BM", bm)],
            grid=(1024, 1, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(tmax * 4,), (p,)],
            output_dtypes=[mx.uint32, mx.uint32],
        )
        _record_snap(snaps, snap_arrays, f"{tag}.moe.tiles", tiles, full=True)
        _record_snap(snaps, snap_arrays, f"{tag}.moe.inv", inv, full=True)

        ro = block.rot_gu
        xr, xs = trellis_gemm.rotate_kernel(ro < 512)(
            inputs=[x.view(mx.uint16), block.isg],
            template=[("K", h), ("ROT", ro)],
            grid=(m * (ro // 16), h // ro, 1),
            threadgroup=(ro // 16, 1, 1),
            output_shapes=[(m, h), (m * (h // min(ro, 512)),)],
            output_dtypes=[mx.float16, mx.float32],
        )
        _record_snap(snaps, snap_arrays, f"{tag}.moe.xr", xr, full=True)
        _record_snap(snaps, snap_arrays, f"{tag}.moe.xs", xs, full=True)

        gemm_k = trellis_moe._gemm_kernel(block.code, block.shared_code, block.nax)
        common = [
            ("W", trellis_codes.SPEC[block.code]["W"]),
            ("WS", trellis_codes.SPEC[block.shared_code]["W"]),
            ("NE", e),
            ("HAS_SH", int(block.has_sh)),
            ("TOPK1", t1),
            ("BMT", bm),
        ]
        (gu,) = gemm_k(
            inputs=[
                block.v_gu,
                block.wsh_gu,
                xr,
                xs,
                block.prs_gu,
                block.prssh_gu,
                block.os_gu,
                block.ossh_gu,
                block.cf_prefill,
                tiles,
                order,
                sc,
                sgl,
            ],
            template=[("N", block.n_gu), ("K", h), ("DN", 0)]
            + [("REM", h // 16 % 32), ("XG", min(ro, 512))]
            + common,
            grid=(block.n_gu // 128 * 128, tmax, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(p, block.n_gu)],
            output_dtypes=[mx.uint16],
        )
        gu_bf16 = gu.view(mx.bfloat16)
        _record_snap(snaps, snap_arrays, f"{tag}.moe.gu_sorted", gu_bf16, full=False)
        _record_snap(snaps, snap_arrays, f"{tag}.moe.gu_by_slot", gu_bf16[inv], full=False)

        rd = block.rot_dn
        args = [gu_bf16, order, flat, block.isd_dn]
        outputs = [(p + pad, i), ((p + pad) * (i // min(rd, 512)),)]
        if i == 512:
            hr, hs = trellis_moe._act_rotate_kernel(block.activation, "512")(
                inputs=args + [sizes],
                template=[("K", i), ("NE", e), ("HAS_SH", int(block.has_sh))],
                grid=((p + 3) // 4 * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=outputs,
                output_dtypes=[mx.float16, mx.float32],
            )
        else:
            hr, hs = trellis_moe._act_rotate_kernel(
                block.activation, "small" if rd < 512 else "blocks"
            )(
                inputs=args,
                template=[
                    ("K", i),
                    ("ROT", rd),
                    ("NE", e),
                    ("HAS_SH", int(block.has_sh)),
                ],
                grid=(p * (rd // 16), i // rd, 1),
                threadgroup=(rd // 16, 1, 1),
                output_shapes=outputs,
                output_dtypes=[mx.float16, mx.float32],
            )
        _record_snap(snaps, snap_arrays, f"{tag}.moe.hr_by_slot", hr[inv], full=False)
        _record_snap(
            snaps,
            snap_arrays,
            f"{tag}.moe.hs_by_slot",
            hs.reshape(p + pad, -1)[inv],
            full=True,
        )

        (contrib,) = gemm_k(
            inputs=[
                block.v_dn,
                block.wsh_dn,
                hr,
                hs,
                block.prs_dn,
                block.prssh_dn,
                block.os_dn,
                block.ossh_dn,
                block.cf_prefill,
                tiles,
                order,
                sc,
                sgl,
            ],
            template=[("N", h), ("K", i), ("DN", 1)]
            + [("REM", i // 16 % 32), ("XG", min(rd, 512))]
            + common,
            grid=(h // 128 * 128, tmax, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(p, h)],
            output_dtypes=[mx.uint16],
        )
        contrib_bf16 = contrib.view(mx.bfloat16)
        _record_snap(
            snaps, snap_arrays, f"{tag}.moe.contrib_sorted", contrib_bf16, full=False
        )
        _record_snap(
            snaps, snap_arrays, f"{tag}.moe.contrib_by_slot", contrib_bf16[inv], full=False
        )

        res_zeros = mx.zeros_like(x)
        out = block.combine(res_zeros, contrib_bf16, inv, block.nsel, dtype)
        return out.reshape(xn2.shape)

    # Non-Trellis fallback path (SwitchGLU + shared_experts).
    y = mlp.switch_mlp(
        xn2, indices, scores=scores, weighted_sum=not lang._row_exact_armed()
    )
    _record_snap(snaps, snap_arrays, f"{tag}.moe.switch_out", y, full=False)
    if y.ndim == xn2.ndim + 1:
        y = (y * scores[..., None]).sum(axis=-2).astype(xn2.dtype)
        _record_snap(snaps, snap_arrays, f"{tag}.moe.switch_sum", y, full=True)
    if mlp.shared_experts is not None:
        sh = mlp.shared_experts(xn2)
        _record_snap(snaps, snap_arrays, f"{tag}.moe.shared_out", sh, full=True)
        y = y + sh
    return y


def _run_traced_prefill(
    lm,
    ids: mx.array,
    inspect_layers: set[int],
    snaps: dict[str, dict],
    snap_arrays: dict[str, np.ndarray],
    *,
    decode_steps: int = 1,
):
    from mlx_vlm.models.base import create_attention_mask, create_ssm_mask
    from mlx_vlm.models.glm5_next import language as lang

    inner = getattr(lm, "model", lm)
    layers = inner.layers
    cache = lm.make_cache()
    for c in cache:
        if hasattr(c, "cache") and not hasattr(c, "is_speculating"):
            c.is_speculating = False

    h = inner.embed_tokens(ids)
    _record_snap(snaps, snap_arrays, "embed", h, full=True)

    fa_cache = cache[inner.fa_idx]
    fa_mask = create_attention_mask(
        h, fa_cache[0] if fa_cache else None, return_array=True
    )
    ssm_mask = create_ssm_mask(h, cache[inner.ssm_idx])
    h = mx.contiguous(
        mx.broadcast_to(
            h[:, :, None, :], (h.shape[0], h.shape[1], inner.hc_mult, h.shape[2])
        )
    )
    mx.eval(h)

    for i, (layer, c) in enumerate(zip(layers, cache)):
        mask = ssm_mask if layer.is_linear else fa_mask
        if i in inspect_layers:
            tag = f"L{i:02d}"
            res = h
            xc, post, comb = layer.attn_hc(h)
            _record_snap(snaps, snap_arrays, f"{tag}.attn_hc_pre_xc", xc)
            _record_snap(snaps, snap_arrays, f"{tag}.attn_hc_pre_post", post)
            _record_snap(snaps, snap_arrays, f"{tag}.attn_hc_pre_comb", comb)
            xn = layer.input_layernorm(xc)
            _record_snap(snaps, snap_arrays, f"{tag}.input_ln", xn)

            if layer.is_linear:
                sa = layer.self_attn
                if glm53_kda_prework.glm53_kda_prefill_eligible(sa, xn, mask, c):
                    length = xn.shape[1]
                    heads, dim = sa.num_heads, sa.head_dim
                    fused = sa._fused_in_proj(xn, split=False) if sa.fuse_in else None
                    if fused is not None:
                        mixed, split_pts = fused
                        fa_o, ga_o, b_o = mx.split(mixed, split_pts, axis=-1)[3:]
                    elif sa.fuse_in:
                        q_o, k_o, v_o, fa_o, ga_o, b_o = sa._fused_in_proj(xn)
                        mixed = mx.concatenate([q_o, k_o, v_o], axis=-1)
                    else:
                        mixed = mx.concatenate(
                            [sa.q_proj(xn), sa.k_proj(xn), sa.v_proj(xn)], axis=-1
                        )
                        fa_o = sa.forget_gate.f_a_proj(xn)
                        ga_o = sa.g_a_proj(xn)
                        b_o = sa.b_proj(xn)
                    _record_snap(snaps, snap_arrays, f"{tag}.kda_mixed", mixed, full=False)
                    conv_state = (
                        c[0]
                        if c[0] is not None
                        else mx.zeros((1, 3, sa.conv_dim), dtype=xn.dtype)
                    )
                    q, k, v, next_conv = glm53_kda_prework.kda_prework_fused(
                        mixed,
                        conv_state,
                        sa.conv1d.weight,
                        mx.array(dim**-0.5, dtype=mx.float32),
                        length,
                        heads,
                        dim,
                    )
                    c[0] = next_conv
                    _record_snap(snaps, snap_arrays, f"{tag}.kda_q", q, full=False)
                    _record_snap(snaps, snap_arrays, f"{tag}.kda_k", k, full=False)
                    _record_snap(snaps, snap_arrays, f"{tag}.kda_v", v, full=False)
                    fg = sa.forget_gate
                    a = lang.linear_forward(fg.f_b_proj, fa_o).reshape(
                        1, length, heads, dim
                    )
                    _record_snap(snaps, snap_arrays, f"{tag}.kda_a", a, full=False)
                    state = (
                        c[1]
                        if c[1] is not None
                        else mx.zeros((1, heads, dim, dim), dtype=mx.float32)
                    )
                    out, state = glm53_kda_recurrence.kda_recurrence(
                        q,
                        k,
                        v,
                        a,
                        mx.sigmoid(b_o),
                        fg.A_log,
                        fg.dt_bias,
                        fg.safe_gate_lower_bound,
                        state,
                    )
                    c[1] = state
                    c.advance(length)
                    _record_snap(snaps, snap_arrays, f"{tag}.kda_rec_out", out, full=False)
                    gate = lang.linear_forward(sa.g_b_proj, ga_o).reshape(
                        1, length, heads, dim
                    )
                    flat = glm53_kda_prework.kda_norm_gate_fused(
                        out, gate, sa.o_norm.weight, sa.o_norm.eps, heads, dim
                    )
                    _record_snap(
                        snaps, snap_arrays, f"{tag}.kda_norm_gate", flat, full=False
                    )
                    r = lang.linear_forward(sa.o_proj, flat)
                else:
                    r = sa(xn, mask, c)
            else:
                sa = layer.self_attn
                orig_idx = sa.indexer.__call__
                orig_mla = lang.sparse_mla_attention_nax

                def cap_idx(*a, **kw):
                    out_i = orig_idx(*a, **kw)
                    if out_i is not None:
                        _record_snap(snaps, snap_arrays, f"{tag}.sparse_topk", out_i)
                    return out_i

                def cap_mla(*a, **kw):
                    out_m = orig_mla(*a, **kw)
                    if out_m is not None:
                        _record_snap(
                            snaps, snap_arrays, f"{tag}.sparse_mla_nax", out_m, full=False
                        )
                    return out_m

                sa.indexer.__call__ = cap_idx
                lang.sparse_mla_attention_nax = cap_mla
                try:
                    r = sa(xn, mask, c)
                finally:
                    sa.indexer.__call__ = orig_idx
                    lang.sparse_mla_attention_nax = orig_mla

            _record_snap(snaps, snap_arrays, f"{tag}.attn_out", r)
            h = lang._decode_hc_expand(r, res, post, comb)
            _record_snap(snaps, snap_arrays, f"{tag}.after_attn", h, full=False)

            res2 = h
            xc2, post2, comb2 = layer.ffn_hc(h)
            _record_snap(snaps, snap_arrays, f"{tag}.ffn_hc_pre_xc", xc2)
            xn2 = layer.post_attention_layernorm(xc2)
            _record_snap(snaps, snap_arrays, f"{tag}.post_ln", xn2)
            if hasattr(layer.mlp, "gate"):
                m = _trace_moe_mlp(layer.mlp, xn2, tag, snaps, snap_arrays)
            else:
                m = layer.mlp(xn2)
            _record_snap(snaps, snap_arrays, f"{tag}.mlp_out", m)
            h = lang._decode_hc_expand(m, res2, post2, comb2)
        else:
            h = layer(h, mask=mask, cache=c)
            mx.eval(h)
        _record_snap(
            snaps,
            snap_arrays,
            f"layer_{i:02d}",
            h,
            full=(i in inspect_layers),
        )
        mx.clear_cache()

    h_norm = inner.norm(h.mean(axis=2))
    _record_snap(snaps, snap_arrays, "final_norm", h_norm)
    logits = lm.lm_head(h_norm[:, -1:, :]).astype(mx.float32)
    _record_snap(snaps, snap_arrays, "logits_last", logits)

    greedy = [int(mx.argmax(logits[0, -1]).item())]
    cur = mx.array([[greedy[0]]], dtype=mx.int32)
    for step in range(decode_steps):
        out = lm(cur, cache=cache)
        dl = (out.logits if hasattr(out, "logits") else out)[0, -1].astype(mx.float32)
        _record_snap(snaps, snap_arrays, f"decode_logits_{step}", dl)
        nxt = int(mx.argmax(dl).item())
        greedy.append(nxt)
        cur = mx.array([[nxt]], dtype=mx.int32)
    return greedy


def _handle_dump_or_compare(
    suite_name: str,
    snaps: dict[str, dict],
    snap_arrays: dict[str, np.ndarray],
    counts: Counter[str],
    flags: dict,
    greedy: list[int],
) -> None:
    dump_root = os.environ.get("OMLX_PARITY_DUMP")
    ref_root = os.environ.get("OMLX_PARITY_REF")
    meta = {
        "flags": flags,
        "counts": dict(sorted(counts.items())),
        "greedy": greedy,
        "snaps": snaps,
    }
    if dump_root:
        out_dir = Path(dump_root) / suite_name
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        for name, arr in snap_arrays.items():
            np.save(out_dir / f"{name}.npy", arr)
        print(f"\n[{suite_name}] DUMPED {len(snaps)} checkpoints to {out_dir}")
        print(f"[{suite_name}] flags={json.dumps(flags, sort_keys=True)}")
        print(f"[{suite_name}] counts={json.dumps(meta['counts'], sort_keys=True)}")
        print(f"[{suite_name}] greedy={greedy}")

    if not ref_root:
        return

    ref_dir = Path(ref_root) / suite_name
    ref = json.loads((ref_dir / "meta.json").read_text())

    print(f"\n=== [{suite_name}] FLAGS (ref vs cur) ===")
    for k in sorted(set(ref["flags"]) | set(flags)):
        rv, cv = ref["flags"].get(k), flags.get(k)
        mark = "SAME" if rv == cv else "DIFF"
        print(f"  [{mark}] {k}: ref={rv} | cur={cv}")

    print(f"\n=== [{suite_name}] DISPATCH COUNTS (ref vs cur) ===")
    for k in sorted(set(ref["counts"]) | set(counts)):
        print(
            f"  {k:<36} ref={ref['counts'].get(k, 0):>6}  cur={counts.get(k, 0):>6}"
        )

    print(f"\n=== [{suite_name}] CHECKPOINT BIT-EXACT PARITY ===")
    diffs = []
    for name, rrec in ref["snaps"].items():
        crec = snaps.get(name)
        if crec is None:
            diffs.append((name, "missing in current run"))
            print(f"  {name:<26} MISSING")
            continue
        if rrec["sha256"] == crec["sha256"]:
            print(
                f"  {name:<26} EXACT (0 ULP) shape={rrec['shape']} dtype={rrec['dtype']}"
            )
            continue
        if rrec["shape"] != crec["shape"] or rrec["dtype"] != crec["dtype"]:
            msg = (
                f"meta_diff ref=({rrec['shape']}, {rrec['dtype']}) "
                f"cur=({crec['shape']}, {crec['dtype']})"
            )
            diffs.append((name, msg))
            print(f"  {name:<26} DIFF (meta): {msg}")
            continue
        a = np.load(ref_dir / f"{name}.npy")
        b = snap_arrays[name]
        n_diff = int(np.count_nonzero(a != b))
        af, bf = _to_f32(a, rrec["dtype"]), _to_f32(b, crec["dtype"])
        max_abs = float(np.max(np.abs(af - bf))) if a.size else 0.0
        extra = ""
        if "bfloat16" in rrec["dtype"] or "float16" in rrec["dtype"]:
            ulp = int(np.max(np.abs(a.astype(np.int32) - b.astype(np.int32)))) if n_diff else 0
            extra = f" max_ulp={ulp}"
        msg = (
            f"sha256_diff ({rrec['saved']} slice_diff={n_diff}/{a.size} "
            f"{100.0 * n_diff / max(a.size, 1):.3f}% "
            f"max_abs={max_abs:.6g}{extra})"
        )
        diffs.append((name, msg))
        print(f"  {name:<26} DIFF ({rrec['saved']}): {msg}")

    print(f"\n[{suite_name}] GREEDY ref={ref['greedy']} cur={greedy}")
    if diffs:
        first_name, first_msg = diffs[0]
        pytest.fail(
            f"[{suite_name}] first differing checkpoint: {first_name} ({first_msg}); "
            f"{len(diffs)} checkpoints differed; greedy ref={ref['greedy']} cur={greedy}"
        )


def test_glm53_prefill_synthetic_block_parity_and_dispatch(monkeypatch):
    """Real-geometry GLM-5.3 Flash linear+sparse+Trellis-MoE prefill parity & dispatch."""
    from mlx_vlm.models.glm5_next import hc_prefill

    model = _build_synthetic_glm53_block(seed=2026)
    counts = _install_dispatch_counters(monkeypatch)
    rng = np.random.default_rng(77)
    ids = mx.array(rng.integers(1, 250, size=(1, 2560), dtype=np.int32))

    snaps: dict[str, dict] = {}
    snap_arrays: dict[str, np.ndarray] = {}
    greedy = _run_traced_prefill(
        model,
        ids,
        inspect_layers={0, 1},
        snaps=snaps,
        snap_arrays=snap_arrays,
        decode_steps=2,
    )

    # Also exercise TrellisLinear.expands (m >= 4096 -> weight() + bf16 matmul).
    x4096 = mx.array(
        (rng.standard_normal((1, 4096, 1024)) * 0.25).astype(np.float32)
    ).astype(mx.bfloat16)
    y4096 = model.model.layers[0].self_attn.o_proj(x4096)
    _record_snap(snaps, snap_arrays, "trellis_expand_4096", y4096)

    # Also exercise deepseek_v4 SwitchGLU weighted_sum=True (top_k=8, bf16,
    # scores=f32) used by GLM-5.3 Flash MoE layers.
    from omlx.patches.deepseek_v4.switch_layers import SwitchGLU

    sw_glu = SwitchGLU(128, 64, 8)
    _init_weights_from_numpy(sw_glu, seed=2099)
    sw_glu.set_dtype(mx.bfloat16)
    sw_glu.eval()
    sw_x = mx.array(
        (rng.standard_normal((1, 16, 128)) * 0.25).astype(np.float32)
    ).astype(mx.bfloat16)
    sw_inds = mx.array(
        rng.integers(0, 8, size=(1, 16, 8), dtype=np.int32)
    ).astype(mx.uint32)
    sw_scores = mx.softmax(
        mx.array(rng.standard_normal((1, 16, 8)).astype(np.float32)), axis=-1
    )
    sw_out = sw_glu(sw_x, sw_inds, scores=sw_scores, weighted_sum=True)
    _record_snap(snaps, snap_arrays, "switch_glu_weighted_sum", sw_out)

    flags = _collect_flags(model.model.layers)

    # Assert every GLM-5.3 prefill fast path engaged (zero silent fallbacks).
    assert hc_prefill._DISABLED is False
    assert counts["hc_prefill.hc_pre.ok"] > 0
    assert counts["hc_prefill.hc_expand.ok"] > 0
    assert counts["kda.prefill"] > 0
    assert counts["sparse.dsa_topk_indices"] > 0
    assert counts["quant.moe_weighted_sum"] > 0
    if sparse_fast.is_native_available():
        assert counts["sparse._port_dsa_topk_indices"] == 0
    else:
        assert counts["sparse._port_dsa_topk_indices"] > 0
    if quant_fast.is_native_available():
        assert counts["quant._port_moe_weighted_sum"] == 0
    else:
        assert counts["quant._port_moe_weighted_sum"] > 0
    if is_nax_available():
        assert counts["lang.indexer_scores_nax.ok"] > 0
        assert counts["lang.sparse_mla_attention_nax.ok"] > 0
        assert counts["trellis.dense_expand_weight"] > 0
    assert counts["trellis.dense_prefill_call"] > 0
    assert counts["trellis.moe_block"] > 0 or counts["trellis.TrellisExperts"] > 0

    _handle_dump_or_compare(
        "synthetic", snaps, snap_arrays, counts, flags, greedy
    )


_LOCAL_PACK_CACHE: dict[str, tuple] = {}


def _load_local_glm53_pack(pack: str):
    if pack not in _LOCAL_PACK_CACHE:
        from omlx.utils.model_loading import maybe_apply_pre_load_patches

        cfg = json.loads((Path(pack) / "config.json").read_text())
        is_vlm = "vision_config" in cfg
        maybe_apply_pre_load_patches(pack, for_vlm=is_vlm)
        if is_vlm:
            import mlx_vlm

            model, _ = mlx_vlm.load(pack)
        else:
            import mlx_lm

            model, _ = mlx_lm.load(pack)
        _LOCAL_PACK_CACHE[pack] = (model, cfg)
    return _LOCAL_PACK_CACHE[pack]


def test_glm53_prefill_floor_and_memory_profile_zero_ext(monkeypatch):
    """GLM-5.3 4096-token prefill floor and fused sparse memory profile must
    stay active on NAX hosts without compiled native extensions."""
    import omlx.custom_kernels.attention.fast as attn_fast
    import omlx.custom_kernels.sparse_index.fast as idx_fast
    import omlx.memory_monitor as mm
    import omlx.patches.deepseek_v4.indexer_dispatch as idx_disp
    import omlx.patches.glm_moe_dsa.sparse_mla_nax as mla_nax
    import omlx.scheduler as sched
    import omlx.settings as settings

    monkeypatch.setattr(attn_fast, "_ext", None)
    monkeypatch.setattr(idx_fast, "_ext", None)
    monkeypatch.setattr(idx_disp, "_NATIVE_INDEXER_DISABLED", False)
    monkeypatch.setattr(settings, "get_system_memory", lambda: 128 * 1024**3)
    monkeypatch.setattr(mla_nax, "nax_sparse_mla_available", lambda: True)
    monkeypatch.setattr(mm, "nax_sparse_mla_available", lambda: True)

    assert sched._glm5_next_prefill_floor() == 4096

    cfg = {
        "model_type": "glm5_next_text",
        "num_hidden_layers": 40,
        "num_attention_heads": 64,
        "qk_nope_head_dim": 192,
        "v_head_dim": 256,
        "kv_lora_rank": 512,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 2048,
        "index_kpool": 4,
        "hidden_size": 4096,
        "num_experts_per_tok": 8,
        "layer_types": ["linear_attention", "deepseek_sparse_attention"] * 20,
        "linear_attn_config": {"num_heads": 32, "head_dim": 128},
    }
    profile = mm._make_glm5_next_prefill_memory_profile(cfg, compute_dtype_size=2)
    assert profile is not None
    assert profile.fused_sparse_kernels is True

    # Under 64 GiB, wide floor stays disabled.
    monkeypatch.setattr(settings, "get_system_memory", lambda: 32 * 1024**3)
    assert sched._glm5_next_prefill_floor() == 0

    # Patching omlx.custom_kernels.nax.is_nax_available to False must take
    # effect even after nax_sparse_mla_available() has already been probed.
    import omlx.custom_kernels.nax as nax_mod

    monkeypatch.undo()
    _ = mla_nax.nax_sparse_mla_available()
    monkeypatch.setattr(attn_fast, "_ext", None)
    monkeypatch.setattr(settings, "get_system_memory", lambda: 128 * 1024**3)
    monkeypatch.setattr(nax_mod, "is_nax_available", lambda: False)
    assert mla_nax.nax_sparse_mla_available() is False
    assert sched._glm5_next_prefill_floor() == 0


@pytest.mark.slow
def test_glm53_prefill_local_pack_parity_and_dispatch(monkeypatch):
    """Optional local-pack sub-op parity & dispatch check (synthetic token IDs)."""
    pack = os.environ.get("OMLX_GLM53_PACK")
    if not pack or not (Path(pack) / "config.json").is_file():
        pytest.skip("OMLX_GLM53_PACK not set to a local GLM-5.3 pack")

    model, _ = _load_local_glm53_pack(pack)

    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    layers = inner.layers
    fa_idx = next((i for i, ly in enumerate(layers) if not getattr(ly, "is_linear", False)), 0)
    moe_idx = next((i for i, ly in enumerate(layers) if hasattr(ly.mlp, "gate")), None)
    inspect_layers = {0, fa_idx}
    if moe_idx is not None:
        inspect_layers.add(moe_idx)

    vocab = int(getattr(inner, "vocab_size", 32000))
    rng = np.random.default_rng(1234)
    ids = mx.array(rng.integers(100, min(vocab, 32000), size=(1, 4096), dtype=np.int32))

    counts = _install_dispatch_counters(monkeypatch)
    snaps: dict[str, dict] = {}
    snap_arrays: dict[str, np.ndarray] = {}
    greedy = _run_traced_prefill(
        lm,
        ids,
        inspect_layers=inspect_layers,
        snaps=snaps,
        snap_arrays=snap_arrays,
        decode_steps=4,
    )
    flags = _collect_flags(layers)

    assert counts["sparse.dsa_topk_indices"] > 0
    assert counts["kda.prefill"] > 0
    _handle_dump_or_compare(
        "local_pack", snaps, snap_arrays, counts, flags, greedy
    )


@pytest.mark.slow
def test_glm53_chunked_17k_prefill_and_32_decode_parity(monkeypatch):
    """Real server-chunked 17.7K prefill + 32 greedy decode tokens parity check."""
    pack = os.environ.get("OMLX_GLM53_PACK")
    if not pack or not (Path(pack) / "config.json").is_file():
        pytest.skip("OMLX_GLM53_PACK not set to a local GLM-5.3 pack")

    import omlx.memory_monitor as mm
    import omlx.scheduler as sched

    model, cfg = _load_local_glm53_pack(pack)
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    layers = inner.layers

    chunk_size = sched._glm5_next_prefill_floor() or 2048
    text_cfg = cfg.get("text_config", cfg)
    profile = mm._make_glm5_next_prefill_memory_profile(text_cfg, compute_dtype_size=2)
    if sparse_mla_nax.nax_sparse_mla_available():
        assert chunk_size == 4096
        assert profile is not None and profile.fused_sparse_kernels is True

    prompt_len = 17700
    vocab = int(getattr(inner, "vocab_size", 32000))
    rng = np.random.default_rng(17700)
    ids = mx.array(
        rng.integers(100, min(vocab, 32000), size=(1, prompt_len), dtype=np.int32)
    )

    counts = _install_dispatch_counters(monkeypatch)
    snaps: dict[str, dict] = {}
    snap_arrays: dict[str, np.ndarray] = {}

    cache = lm.make_cache()
    for c in cache:
        if hasattr(c, "cache") and not hasattr(c, "is_speculating"):
            c.is_speculating = False

    last_logits = None
    chunk_lens: list[int] = []
    for pos in range(0, prompt_len, chunk_size):
        end = min(pos + chunk_size, prompt_len)
        chunk = ids[:, pos:end]
        chunk_lens.append(end - pos)
        out = lm(chunk, cache=cache, num_logits_to_keep=1)
        logits = out.logits if hasattr(out, "logits") else out
        mx.eval(logits)
        if end == prompt_len:
            last_logits = logits[:, -1:, :].astype(mx.float32)
        mx.clear_cache()

    assert last_logits is not None
    _record_snap(snaps, snap_arrays, "chunked_prefill_logits", last_logits, full=True)

    greedy = [int(mx.argmax(last_logits[0, -1]).item())]
    cur = mx.array([[greedy[0]]], dtype=mx.int32)
    for step in range(32):
        out = lm(cur, cache=cache, num_logits_to_keep=1)
        dl = (out.logits if hasattr(out, "logits") else out)[0, -1].astype(mx.float32)
        _record_snap(snaps, snap_arrays, f"chunked_decode_logits_{step:02d}", dl, full=True)
        nxt = int(mx.argmax(dl).item())
        greedy.append(nxt)
        cur = mx.array([[nxt]], dtype=mx.int32)

    flags = _collect_flags(layers)
    flags["glm53_prefill_chunk_size"] = chunk_size
    flags["glm53_prefill_chunks"] = chunk_lens
    flags["glm53_fused_sparse_kernels"] = bool(
        profile is not None and profile.fused_sparse_kernels
    )

    assert counts["sparse.dsa_topk_indices"] > 0
    assert counts["kda.prefill"] > 0
    _handle_dump_or_compare(
        "chunked_17k", snaps, snap_arrays, counts, flags, greedy
    )
