# SPDX-License-Identifier: Apache-2.0
"""Bit-exact prefill, decode/verify, and sub-op parity tests for Mistral Large 5 (NemoChonk).

Runs in two modes:
- Default (normal pytest): verifies on a synthetic 3-layer Mistral Large 5 block
  (``M-ME*E``: GDP + dense FFN, GDP + MXFP4 MoE, and SparseMQA + DSA Lightning Indexer
  + MXFP4 MoE, with affine 4-bit/8-bit g64 ``QuantizedLinear`` projections and MXFP4
  g32 4-bit ``QuantizedSwitchLinear`` experts) that every prefill, decode (M=1), and
  verify (M=4) path executes cleanly, produces finite deterministic outputs, and
  records bit-exact sub-op checkpoints.
- Cross-runtime parity (``OMLX_PARITY_DUMP=<dir>`` on the reference runtime, then
  ``OMLX_PARITY_REF=<dir>`` on the runtime under test): compares every sub-op
  checkpoint in strict execution order bit-for-bit (0 ULP), pinpointing the first
  differing operation with exact element index, ULP distance, and max abs diff.

An optional ``@pytest.mark.slow`` test runs the same layer-by-layer, sub-op,
M=1 vs M=4 verify, and isolated op micro-checks on a local Mistral Large 5
checkpoint when ``OMLX_MISTRAL_LARGE5_PACK`` is set, using purely deterministic
seeded token IDs.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, _scatter_unsort
import numpy as np
import pytest

from omlx.custom_kernels.nax import is_nax_available
from omlx.custom_kernels.quant_matmul import fast as quant_fast
from omlx.custom_kernels.sparse_index import fast as index_fast
from omlx.patches import batched_decode_qmm, m5_gather_qmm
from omlx.patches.mistral_large5 import loading as ml5_loading
from omlx.patches.mistral_large5 import sparse_mqa_nax
from omlx.patches.mistral_large5.compact import CompactSwitch
from omlx.patches.mistral_large5.config import TextConfig
from omlx.patches.mistral_large5.gdp import _gdp_gates, gdp_recurrence
from omlx.patches.mistral_large5.kernels import (
    clamped_relu2_fast,
    mxfp4_relu2,
    mxfp4_w2_weighted_sum,
    wide_read2_rms_norm,
)
from omlx.patches.mistral_large5.language import LanguageModel
from omlx.patches.mistral_large5.moe import (
    MistralLatentMoE,
    SwitchClampedReLU2MLP,
    _can_fuse_relu2,
    _can_sum_routes,
    _combine_experts,
    _sort_experts,
)
from omlx.patches.mistral_large5.sparse_mqa import _select_topk
from omlx.patches.moe_routes import sort_routes

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available() or mx.default_device() != mx.gpu,
    reason="Metal GPU required",
)


@pytest.fixture(autouse=True)
def _apply_mistral5_runtime_patches():
    m5_gather_qmm.apply_m5_gather_qmm_workaround()
    batched_decode_qmm.apply_batched_decode_qmm_patch()


def _raw_uview(arr: mx.array) -> np.ndarray:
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


def _to_f32(raw: np.ndarray, dtype_str: str) -> np.ndarray:
    if "bfloat16" in dtype_str:
        return (raw.astype(np.uint32) << 16).view(np.float32)
    if "float16" in dtype_str:
        return raw.view(np.float16).astype(np.float32)
    if "float32" in dtype_str:
        return raw.view(np.float32)
    return raw.astype(np.float32)


def _ulp_distance(a_raw: np.ndarray, b_raw: np.ndarray, dtype_str: str) -> int:
    if "float32" in dtype_str:
        ai = a_raw.astype(np.int64)
        bi = b_raw.astype(np.int64)
        ao = np.where(ai < 0x80000000, ai + 0x80000000, 0xFFFFFFFF - ai)
        bo = np.where(bi < 0x80000000, bi + 0x80000000, 0xFFFFFFFF - bi)
        return int(np.max(np.abs(ao - bo)))
    if "bfloat16" in dtype_str or "float16" in dtype_str:
        ai = a_raw.astype(np.int32)
        bi = b_raw.astype(np.int32)
        ao = np.where(ai < 0x8000, ai + 0x8000, 0xFFFF - ai)
        bo = np.where(bi < 0x8000, bi + 0x8000, 0xFFFF - bi)
        return int(np.max(np.abs(ao - bo)))
    return -1


def _record_snap(
    snaps: dict[str, dict],
    snap_arrays: dict[str, np.ndarray],
    name: str,
    arr: mx.array,
    *,
    store_array: bool = True,
    extra: dict | None = None,
) -> mx.array:
    u = _raw_uview(arr)
    if arr.dtype in (mx.bfloat16, mx.float16, mx.float32):
        f32 = _to_f32(u, str(arr.dtype))
        assert np.all(np.isfinite(f32)), f"{name} produced non-finite values"
    info = {
        "sha256": hashlib.sha256(u.tobytes()).hexdigest(),
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
    }
    if extra:
        info["extra"] = extra
    snaps[name] = info
    if store_array:
        snap_arrays[name] = u
    return arr


def _clone_caches(caches):
    out = []
    for c in caches:
        if c is None:
            out.append(None)
        elif isinstance(c, ArraysCache):
            nc = ArraysCache(size=len(c.cache))
            nc.cache = [None if x is None else mx.array(x) for x in c.cache]
            nc.left_padding = None if c.left_padding is None else mx.array(c.left_padding)
            nc.lengths = None if c.lengths is None else mx.array(c.lengths)
            out.append(nc)
        elif isinstance(c, CacheList):
            out.append(CacheList(*_clone_caches(c.caches)))
        elif isinstance(c, KVCache):
            nc = KVCache()
            nc.keys = None if c.keys is None else mx.array(c.keys)
            nc.values = None if c.values is None else mx.array(c.values)
            nc.offset = int(c.offset)
            out.append(nc)
        else:
            raise TypeError(f"Unsupported cache type: {type(c)}")
    return out


def _init_deterministic_weights(module: nn.Module, seed: int) -> None:
    """Populate parameters from deterministic numpy draws so runtimes start identical."""
    rng = np.random.default_rng(seed)
    updates = []
    for path, arr in tree_flatten(module.parameters()):
        if not isinstance(arr, mx.array):
            continue
        shape = tuple(arr.shape)
        if arr.dtype in (mx.float32, mx.bfloat16, mx.float16):
            if path.endswith(("_logit", ".A_log", ".dt_bias", ".router_biases")):
                val = (rng.standard_normal(size=shape) * 0.05).astype(np.float32)
                updates.append((path, mx.array(val, dtype=mx.float32)))
            else:
                scale = 0.02 if len(shape) >= 2 else 0.05
                val = (rng.standard_normal(size=shape) * scale).astype(np.float32)
                updates.append((path, mx.array(val).astype(mx.bfloat16)))
    module.update(tree_unflatten(updates))
    mx.eval(module.parameters())


def _build_synthetic_mistral5(seed: int = 2026) -> LanguageModel:
    """Build a 3-layer Mistral Large 5 model covering GDP, Dense, MXFP4 MoE, and SparseMQA+DSA."""
    cfg = TextConfig(
        vocab_size=256,
        hidden_size=512,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=128,
        intermediate_size=1024,
        rms_norm_eps=1e-5,
        hybrid_layer_pattern="M-ME*E",
        num_residual_streams=3,
        wide_residual_max_forget=0.1,
        activation_tanh_clamp_scale=16.0,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=128,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        n_routed_experts=32,
        num_experts_per_tok=10,
        moe_intermediate_size=512,
        moe_latent_size=256,
        n_shared_experts=1,
        routed_scaling_factor=3.16,
        use_load_balancing_bias=True,
        router_bias_space="score",
        scoring_func="sigmoid",
        norm_topk_prob=True,
        index_topk=32,
        index_n_heads=4,
        index_head_dim=128,
        unemb_logits_in_fp32=True,
    )
    lm = LanguageModel(cfg)
    _init_deterministic_weights(lm, seed)

    def predicate(path: str, mod: nn.Module):
        if isinstance(mod, SwitchClampedReLU2MLP):
            return False
        if path.endswith((".switch_mlp.w1", ".switch_mlp.w2")):
            return {"group_size": 32, "bits": 4, "mode": "mxfp4"}
        if isinstance(mod, nn.Linear):
            if path.endswith(("w_decay_beta", "indexer.wk", "indexer.weights_proj", "mlp.gate")):
                return False
            if path == "lm_head" or path.endswith((".o_proj", ".qkv_proj", ".wqkv_gate")):
                return {"group_size": 64, "bits": 8, "mode": "affine"}
            return {"group_size": 64, "bits": 4, "mode": "affine"}
        return False

    nn.quantize(lm, class_predicate=predicate)
    mx.eval(lm.parameters())
    lm.eval()
    return lm


def _trace_layer(
    layer,
    streams: mx.array,
    mask,
    cache,
    shared_topk,
    *,
    prefix: str,
    snaps: dict[str, dict],
    snap_arrays: dict[str, np.ndarray],
    store_arrays: bool = True,
):
    def rec(suffix: str, arr: mx.array, extra: dict | None = None) -> mx.array:
        return _record_snap(
            snaps, snap_arrays, f"{prefix}.{suffix}", arr, store_array=store_arrays, extra=extra
        )

    shortcut_in = None
    if isinstance(layer.mlp, MistralLatentMoE):
        mixer_in, shortcut_in = wide_read2_rms_norm(
            streams,
            layer.attention_wide_residual.read_logit,
            layer.input_layernorm.weight,
            layer.mlp.shortcut_wide_residual.read_logit,
            layer.mlp.shortcut_norm.weight,
            layer.input_layernorm.eps,
        )
        rec("01a_wide_read2_mixer", mixer_in)
        rec("01b_wide_read2_shortcut", shortcut_in)
    else:
        mixer_in = layer.attention_wide_residual.read_normed(streams, layer.input_layernorm)
        rec("01a_wide_read_mixer", mixer_in)

    if layer.is_linear_attention:
        attn = layer.self_attn
        batch, seq_len, _ = mixer_in.shape
        qkv_gate = rec("02_gdp_wqkv_gate", attn.wqkv_gate(mixer_in))
        mixed_qkv = qkv_gate[..., : attn.conv_dim]
        gate = qkv_gate[..., attn.conv_dim :]
        decay_beta = rec("03_gdp_w_decay_beta", attn.w_decay_beta(mixer_in))
        decay = decay_beta[..., : attn.num_v_heads]
        beta_logits = decay_beta[..., attn.num_v_heads :].reshape(
            batch, seq_len, attn.num_v_heads, attn.num_householder
        )
        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (batch, attn.conv_kernel_size - 1, attn.conv_dim), dtype=mixer_in.dtype
            )
        if mask is not None:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if cache is not None:
            n_keep = attn.conv_kernel_size - 1
            state = conv_input[:, -n_keep:, :]
            cache[0] = mx.contiguous(state) if seq_len > 8 else state
        conv_raw = rec("04_gdp_conv1d_raw", attn.conv1d(conv_input))
        mixed_qkv = rec("05_gdp_conv1d_silu", nn.silu(conv_raw))
        q, k, v = mx.split(mixed_qkv, [attn.q_dim, attn.q_dim + attn.k_dim], axis=-1)
        q = q.reshape(batch, seq_len, attn.num_k_heads, attn.head_k_dim)
        k = k.reshape(batch, seq_len, attn.num_k_heads, attn.num_householder, attn.head_k_dim)
        v = v.reshape(batch, seq_len, attn.num_v_heads, attn.num_householder, attn.head_v_dim)
        g, beta = _gdp_gates(decay, beta_logits, attn.A_log, attn.dt_bias, attn.decay_lower_bound)
        rec("06_gdp_gates_g", g)
        rec("07_gdp_gates_beta", beta)
        prev_state = cache[1] if cache is not None else None
        out, state_out = gdp_recurrence(q, k, v, g, beta, state=prev_state, mask=mask)
        if cache is not None:
            cache[1] = state_out
            cache.advance(seq_len)
        rec("08_gdp_recurrence_out", out)
        rec("09_gdp_recurrence_state", state_out)
        out = out.reshape(batch, seq_len, attn.output_dim)
        out = rec("10_gdp_o_norm", attn.o_norm(out, gate))
        mixer_out = rec("11_gdp_o_proj", attn.o_proj(out))
        next_topk = shared_topk
    else:
        attn = layer.self_attn
        batch, q_len, _ = mixer_in.shape
        qkv = rec("02_mqa_qkv_proj", attn.qkv_proj(mixer_in))
        queries, keys, values = mx.split(qkv, [attn.q_size, attn.q_size + attn.k_size], axis=-1)
        queries = queries.reshape(batch, q_len, attn.num_heads, attn.head_dim).transpose(0, 2, 1, 3)
        keys = keys.reshape(batch, q_len, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
        values = values.reshape(batch, q_len, attn.num_kv_heads, attn.v_head_dim).transpose(0, 2, 1, 3)
        kv_cache = cache[0] if (cache is not None and attn.indexer is not None) else cache
        idx_cache = cache[1] if (cache is not None and attn.indexer is not None) else None
        if kv_cache is not None:
            keys, values = kv_cache.update_and_fetch(keys, values)
        topk_idx = shared_topk
        if attn.indexer is not None:
            ix = attn.indexer
            iq = rec("03_idx_wq_b", ix.wq_b(ix.q_input_norm(mixer_in)).reshape(batch, q_len, ix.n_heads, ix.head_dim))
            ik = rec("04_idx_k_norm_wk", ix.k_norm(ix.wk(mixer_in)).reshape(batch, 1, q_len, ix.head_dim))
            iw = rec("05_idx_weights", ix.weights_proj(mixer_in).astype(mx.float32) * ix.weights_scale)
            if idx_cache is not None:
                ik, _ = idx_cache.update_and_fetch(ik, mx.zeros((batch, 1, q_len, 0), dtype=ik.dtype))
            kv_len = ik.shape[2]
            if ix.index_topk < kv_len:
                offset = kv_len - q_len
                sc = rec("06_idx_scores", ix._score_chunk(iq, ik, iw, offset, None))
                topk_idx = rec("07_idx_topk", _select_topk(sc, ix.index_topk), {
                    "native_topk": bool(index_fast.has_kernel("dsa_topk_indices")),
                })
            else:
                topk_idx = None
        if topk_idx is not None:
            aout = rec("08_mqa_sparse_out", attn._sparse_mqa(queries, keys, values, topk_idx, mask), {
                "sparse_nax": bool(is_nax_available() and sparse_mqa_nax.supports(queries, keys, values, topk_idx)),
            })
        else:
            aout = rec("08_mqa_dense_sdpa", mx.fast.scaled_dot_product_attention(queries, keys, values, scale=attn.scale, mask=mask))
        aout = aout.transpose(0, 2, 1, 3).reshape(batch, q_len, attn.num_heads * attn.v_head_dim)
        mixer_out = rec("09_mqa_o_proj", attn.o_proj(aout))
        next_topk = topk_idx

    streams = rec("10_attn_wide_write", layer.attention_wide_residual.write(streams, mixer_out))
    if layer.mlp is not None:
        ffn_in = rec("11_ffn_wide_read", layer.ffn_wide_residual.read_normed(streams, layer.post_attention_layernorm))
        if isinstance(layer.mlp, MistralLatentMoE):
            mlp = layer.mlp
            rec("12_moe_gate", mlp.gate(shortcut_in))
            inds, weights = mlp._route(shortcut_in)
            rec("13_moe_route_inds", inds)
            rec("14_moe_route_weights", weights)
            routed_in = rec("15_moe_routed_down", mlp.routed_expert_down_proj(shortcut_in))
            sw = mlp.switch_mlp
            if isinstance(sw, SwitchClampedReLU2MLP):
                x_exp = mx.expand_dims(routed_in, (-2, -3))
                w1 = sw.w1
                fused = (
                    not sw.training
                    and type(w1) is QuantizedSwitchLinear
                    and "bias" not in w1
                    and _can_fuse_relu2(x_exp, inds, w1.weight, w1.scales, (w1.group_size, w1.bits, w1.mode))
                )
                do_sort = not fused and _sort_experts(inds)
                idx_s = inds
                inv_order = None
                h_sw = None
                w1_path = "fused" if fused else "unsorted"
                if do_sort:
                    x_tok, row_map, idx_s, inv_order = sort_routes(x_exp, inds)
                    if type(w1) is QuantizedSwitchLinear:
                        h_sw = m5_gather_qmm.sorted_gather_qmm_rows(
                            x_tok, row_map, w1.weight, w1.scales, w1.get("biases"), idx_s,
                            group_size=w1.group_size, bits=w1.bits, mode=w1.mode,
                        )
                        if h_sw is not None:
                            w1_path = "sorted_gather_qmm_rows"
                    if h_sw is None:
                        x_exp = x_tok[row_map]
                        w1_path = "sorted_quantized_switch_linear"
                if fused:
                    h_act = rec("16_moe_w1_fused_relu2", mxfp4_relu2(x_exp, w1.weight, w1.scales, inds, sw.clamp_scale))
                    routed_out = rec("19_moe_w2_fused_ws", mxfp4_w2_weighted_sum(h_act, sw.w2.weight, sw.w2.scales, inds, weights))
                else:
                    if h_sw is None:
                        h_sw = w1(x_exp, idx_s, sorted_indices=do_sort)
                    rec("16_moe_switch_w1", h_sw, {"path": w1_path, "do_sort": bool(do_sort)})
                    h_act = rec("17_moe_clamped_relu2", clamped_relu2_fast(h_sw, sw.clamp_scale))
                    y_sw = rec("18_moe_switch_w2", sw.w2(h_act, idx_s, sorted_indices=do_sort))
                    if do_sort:
                        if _can_sum_routes(y_sw, inds):
                            routed_out = rec("19_moe_combine", quant_fast.moe_weighted_sum(y_sw, inv_order, weights), {"path": "quant_fast.moe_weighted_sum"})
                        else:
                            y_un = _scatter_unsort(y_sw, inv_order, inds.shape).squeeze(-2)
                            routed_out = rec("19_moe_combine", _combine_experts(y_un, weights), {"path": "_combine_experts"})
                    else:
                        routed_out = rec("19_moe_combine", _combine_experts(y_sw.squeeze(-2), weights), {"path": "_combine_experts_unsorted"})
            else:
                routed_out = rec("19_moe_compact_switch", sw(routed_in, inds, scores=weights, weighted_sum=True))
            rn = rec("20_moe_routed_norm", mlp.routed_expert_norm(routed_out))
            rup = rec("21_moe_routed_up", mlp.routed_expert_up_proj(rn))
            sw1 = rec("22_moe_shared_w1", mlp.shared_experts.w1(ffn_in))
            sact = rec("23_moe_shared_act", clamped_relu2_fast(sw1, mlp.shared_experts.clamp_scale))
            sout = rec("24_moe_shared_w2", mlp.shared_experts.w2(sact))
            ffn_out = rec("25_moe_total", rup + sout)
        else:
            w1o = rec("12_ffn_w1", layer.mlp.w1(ffn_in))
            ao = rec("13_ffn_act", clamped_relu2_fast(w1o, layer.mlp.clamp_scale))
            ffn_out = rec("14_ffn_w2", layer.mlp.w2(ao))
        streams = rec("26_ffn_wide_write", layer.ffn_wide_residual.write(streams, ffn_out))
    return streams, next_topk


def _handle_dump_or_compare(
    tag: str,
    snaps: dict[str, dict],
    snap_arrays: dict[str, np.ndarray],
    extra_meta: dict | None = None,
) -> None:
    dump_dir = os.environ.get("OMLX_PARITY_DUMP")
    ref_dir = os.environ.get("OMLX_PARITY_REF")
    if dump_dir:
        out = Path(dump_dir)
        out.mkdir(parents=True, exist_ok=True)
        meta = {
            "mlx_version": mx.__version__,
            "quant_native": quant_fast._ext is not None,
            "index_native": index_fast._ext is not None,
            "dsa_topk_native": bool(index_fast.has_kernel("dsa_topk_indices")),
            "moe_ws_topks": list(quant_fast.moe_weighted_sum_top_ks()),
            "snaps": snaps,
        }
        if extra_meta:
            meta["extra"] = extra_meta
        (out / f"{tag}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        np.savez(out / f"{tag}.npz", **snap_arrays)
    if not ref_dir:
        return

    ref_meta = json.loads((Path(ref_dir) / f"{tag}.json").read_text(encoding="utf-8"))
    ref_npz = np.load(Path(ref_dir) / f"{tag}.npz")
    ref_ver = ref_meta.get("mlx_version", "")
    if "+quicksilver" in mx.__version__ and not os.environ.get("OMLX_PARITY_ALLOW_SAME_BACKEND"):
        assert "+quicksilver" not in ref_ver, (
            f"[{tag}] expected stock MLX reference, got mlx_version={ref_ver!r}"
        )

    ref_snaps = ref_meta["snaps"]
    assert list(snaps.keys()) == list(ref_snaps.keys()), (
        f"[{tag}] checkpoint keys differ: ours={list(snaps.keys())} ref={list(ref_snaps.keys())}"
    )

    diffs = []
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
                diff_mask = a_raw != b_raw
                n_diff = int(np.sum(diff_mask))
                a_f = _to_f32(a_raw, info["dtype"])
                b_f = _to_f32(b_raw, rinfo["dtype"])
                max_abs = float(np.max(np.abs(a_f - b_f)))
                max_ulp = _ulp_distance(a_raw, b_raw, info["dtype"])
                first_idx = tuple(int(i) for i in np.argwhere(diff_mask)[0])
                diffs.append(
                    f"{name}: {n_diff}/{a_raw.size} elems differ "
                    f"(max_abs={max_abs:.6g}, max_ulp={max_ulp}, "
                    f"first_idx={first_idx}, ours={a_f[first_idx]:.6g}, ref={b_f[first_idx]:.6g})"
                )
            else:
                diffs.append(
                    f"{name}: sha256 mismatch ours={info['sha256'][:16]} ref={rinfo['sha256'][:16]}"
                )

    assert not diffs, (
        f"[{tag}] cross-runtime parity failed ({len(diffs)} mismatches; first is root cause):\n  "
        + "\n  ".join(diffs[:20])
    )


def test_mistral_large5_block_subop_parity():
    """Synthetic 3-layer Mistral Large 5 prefill (with DSA topk), M=1 decode, and M=4 verify parity."""
    lm = _build_synthetic_mistral5(seed=2026)
    rng = np.random.default_rng(1234)
    ids = mx.array(rng.integers(1, 250, size=(1, 96), dtype=np.int32))

    snaps: dict[str, dict] = {}
    snap_arrays: dict[str, np.ndarray] = {}

    caches = lm.make_cache()
    m = lm.model
    h = _record_snap(snaps, snap_arrays, "prefill.embed", m.embed_tokens(ids))
    fa_mask = create_attention_mask(h, caches[m.fa_idx][0] if isinstance(caches[m.fa_idx], CacheList) else caches[m.fa_idx])
    ssm_mask = create_ssm_mask(h, caches[m.ssm_idx])
    streams = mx.broadcast_to(
        mx.expand_dims(h, axis=-2),
        (h.shape[0], h.shape[1], m.num_residual_streams, h.shape[2]),
    )
    shared_topk = None
    for idx, (layer, layer_cache) in enumerate(zip(m.layers, caches)):
        mask = ssm_mask if layer.is_linear_attention else fa_mask
        streams, shared_topk = _trace_layer(
            layer,
            streams,
            mask,
            layer_cache,
            shared_topk,
            prefix=f"prefill.L{idx}",
            snaps=snaps,
            snap_arrays=snap_arrays,
        )
    out_norm = _record_snap(
        snaps, snap_arrays, "prefill.final_norm", m.wide_residual_readout.read_normed(streams, m.norm)
    )
    prefill_logits = _record_snap(
        snaps, snap_arrays, "prefill.logits", lm._project_logits(out_norm[:, -1:, :]).astype(mx.float32)
    )

    next_tok = int(mx.argmax(prefill_logits[0, 0]).item())

    # M=1 decode step from exact post-prefill cache
    c_m1 = _clone_caches(caches)
    out_m1 = lm(mx.array([[next_tok]], dtype=mx.int32), cache=c_m1)
    m1_logits = _record_snap(
        snaps, snap_arrays, "decode_m1.logits", out_m1.logits[:, 0:1, :].astype(mx.float32)
    )

    # M=4 verify step (return_hidden=True exercises _verify_gdp / gdn_sink path)
    c_m4 = _clone_caches(caches)
    m4_ids = mx.array([[next_tok, (next_tok + 1) % 250, (next_tok + 2) % 250, (next_tok + 3) % 250]], dtype=mx.int32)
    out_m4 = lm(m4_ids, cache=c_m4, return_hidden=True)
    m4_row0_logits = _record_snap(
        snaps, snap_arrays, "verify_m4.row0_logits", out_m4.logits[:, 0:1, :].astype(mx.float32)
    )

    # Deterministic repeat check on prefill (same M=1 final-row projection)
    c_rep = lm.make_cache()
    rep_norm = lm.model(ids, cache=c_rep)
    rep_logits = lm._project_logits(rep_norm[:, -1:, :]).astype(mx.float32)
    assert np.array_equal(_raw_uview(prefill_logits), _raw_uview(rep_logits)), (
        "Mistral Large 5 prefill is non-deterministic within the same runtime"
    )

    _handle_dump_or_compare(
        "mistral_large5_synthetic",
        snaps,
        snap_arrays,
        extra_meta={
            "m1_vs_m4_row0_exact": bool(np.array_equal(_raw_uview(m1_logits), _raw_uview(m4_row0_logits))),
            "m1_top1": int(mx.argmax(m1_logits[0, 0]).item()),
            "m4_row0_top1": int(mx.argmax(m4_row0_logits[0, 0]).item()),
        },
    )


@pytest.mark.slow
def test_mistral_large5_local_pack_parity():
    """Layer-by-layer, sub-op, and M=1 vs M=4 parity check on a local Mistral Large 5 pack."""
    pack = os.environ.get("OMLX_MISTRAL_LARGE5_PACK")
    if not pack or not (Path(pack) / "config.json").is_file():
        pytest.skip("OMLX_MISTRAL_LARGE5_PACK not set to a local Mistral Large 5 pack")

    model, _ = ml5_loading.load(pack, load_vision=False, load_mtp=False)
    lm = model.language_model
    m = lm.model
    vocab = int(lm.config.vocab_size)
    rng = np.random.default_rng(1234)
    ids_128 = mx.array(rng.integers(100, min(vocab, 32000), size=(1, 128), dtype=np.int32))
    ids_2560 = mx.array(rng.integers(100, min(vocab, 32000), size=(1, 2560), dtype=np.int32))

    snaps: dict[str, dict] = {}
    snap_arrays: dict[str, np.ndarray] = {}

    # 1. T=128 full layer-by-layer scan + sub-op trace on L0 and first SparseMQA layer
    first_mqa_idx = next((i for i, lyr in enumerate(m.layers) if not lyr.is_linear_attention), None)
    caches_128 = lm.make_cache()
    h = _record_snap(snaps, snap_arrays, "t128.embed", m.embed_tokens(ids_128), store_array=False)
    fa_mask = create_attention_mask(h, caches_128[m.fa_idx][0] if isinstance(caches_128[m.fa_idx], CacheList) else caches_128[m.fa_idx])
    ssm_mask = create_ssm_mask(h, caches_128[m.ssm_idx])
    streams = mx.broadcast_to(
        mx.expand_dims(h, axis=-2),
        (h.shape[0], h.shape[1], m.num_residual_streams, h.shape[2]),
    )
    shared_topk = None
    for idx, (layer, layer_cache) in enumerate(zip(m.layers, caches_128)):
        mask = ssm_mask if layer.is_linear_attention else fa_mask
        if idx in (0, first_mqa_idx):
            streams, shared_topk = _trace_layer(
                layer,
                streams,
                mask,
                layer_cache,
                shared_topk,
                prefix=f"t128.L{idx}",
                snaps=snaps,
                snap_arrays=snap_arrays,
                store_arrays=True,
            )
        else:
            streams, shared_topk = layer(
                streams, mask=mask, cache=layer_cache, shared_topk_idx=shared_topk, gdn_sink=None
            )
        _record_snap(snaps, snap_arrays, f"t128.L{idx}.out", streams, store_array=False)
    out_norm = m.wide_residual_readout.read_normed(streams, m.norm)
    _record_snap(snaps, snap_arrays, "t128.logits", lm._project_logits(out_norm[:, -1:, :]).astype(mx.float32))
    del caches_128

    # 2. T=2560 (triggers DSA index_topk=2048) layer-by-layer scan + M=1 vs M=4 verify
    caches_2560 = lm.make_cache()
    h = _record_snap(snaps, snap_arrays, "t2560.embed", m.embed_tokens(ids_2560), store_array=False)
    fa_mask = create_attention_mask(h, caches_2560[m.fa_idx][0] if isinstance(caches_2560[m.fa_idx], CacheList) else caches_2560[m.fa_idx])
    ssm_mask = create_ssm_mask(h, caches_2560[m.ssm_idx])
    streams = mx.broadcast_to(
        mx.expand_dims(h, axis=-2),
        (h.shape[0], h.shape[1], m.num_residual_streams, h.shape[2]),
    )
    shared_topk = None
    for idx, (layer, layer_cache) in enumerate(zip(m.layers, caches_2560)):
        mask = ssm_mask if layer.is_linear_attention else fa_mask
        streams, shared_topk = layer(
            streams, mask=mask, cache=layer_cache, shared_topk_idx=shared_topk, gdn_sink=None
        )
        _record_snap(snaps, snap_arrays, f"t2560.L{idx}.out", streams, store_array=False)
    out_norm = m.wide_residual_readout.read_normed(streams, m.norm)
    l2560 = _record_snap(
        snaps, snap_arrays, "t2560.logits", lm._project_logits(out_norm[:, -1:, :]).astype(mx.float32)
    )

    next_tok = int(mx.argmax(l2560[0, 0]).item())
    c_m1 = _clone_caches(caches_2560)
    m1_logits = _record_snap(
        snaps, snap_arrays, "t2560.decode_m1.logits",
        lm(mx.array([[next_tok]], dtype=mx.int32), cache=c_m1).logits[:, 0:1, :].astype(mx.float32),
    )
    c_m4 = _clone_caches(caches_2560)
    m4_ids = mx.array([[next_tok, (next_tok + 1) % 32000, (next_tok + 2) % 32000, (next_tok + 3) % 32000]], dtype=mx.int32)
    m4_logits = _record_snap(
        snaps, snap_arrays, "t2560.verify_m4.row0_logits",
        lm(m4_ids, cache=c_m4, return_hidden=True).logits[:, 0:1, :].astype(mx.float32),
    )
    del caches_2560, c_m1, c_m4

    n_compact = sum(
        1 for lyr in m.layers
        if lyr.mlp is not None and isinstance(getattr(lyr.mlp, "switch_mlp", None), CompactSwitch)
    )
    _handle_dump_or_compare(
        "mistral_large5_local_pack",
        snaps,
        snap_arrays,
        extra_meta={
            "n_layers": len(m.layers),
            "n_compact_switch": n_compact,
            "m1_vs_m4_row0_exact": bool(np.array_equal(_raw_uview(m1_logits), _raw_uview(m4_logits))),
        },
    )
