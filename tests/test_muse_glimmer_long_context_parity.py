# SPDX-License-Identifier: Apache-2.0
"""Bit-exact per-block and long-context (256K/512K) parity tests for Muse Glimmer 1.5.

Runs in two modes:
- Default (normal pytest): verifies on a synthetic 2-layer Muse Glimmer 1.5 block
  (1 ``sliding_attention`` layer with ``sliding_window=2048`` + RoPE, and 1
  ``full_attention`` NoPE layer, at the real 32Q / 2KV / D=128 geometry with
  4-bit affine ``QuantizedLinear`` projections and ``apply_muse_glimmer_q4_prefill_patch``)
  that every prefill and decode fast path engages with zero silent fallbacks and
  that outputs are finite and reproducible.
- Cross-runtime parity (``OMLX_PARITY_DUMP=<dir>`` on the reference runtime,
  then ``OMLX_PARITY_REF=<dir>`` on the runtime under test): compares every
  sub-op checkpoint bit-for-bit (0 ULP) and verifies identical dispatch paths
  across both runtimes.

An optional ``@pytest.mark.slow`` test exercises the exact long-context shapes
at 256K (``SK=262144``) and 512K (``SK=524288``):
- ``sliding_attention`` RoPE at ``offset=260096`` and ``522240`` plus
  ``window_size=2048`` causal SDPA over a rotated ``RotatingKVCache``,
- ``full_attention`` causal prefill (``SQ=2048``) and decode (``SQ=1``) over
  ``SK=262144`` and ``SK=524288``,
- 4-bit quantized prefill MLP and attention projections via
  ``apply_muse_glimmer_q4_prefill_patch()``.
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

from omlx.custom_kernels.quant_matmul import fast as quant_fast
from omlx.patches import mlx_vlm_muse_glimmer_compat as glimmer_compat
from omlx.patches import qwen35_q4_mlp
from omlx.patches.mlx_vlm_muse_glimmer_compat import norm_kernels, span_attention

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="Metal GPU required"
)


@pytest.fixture(autouse=True)
def _apply_glimmer_patches():
    glimmer_compat.apply_mlx_vlm_muse_glimmer_compat_patch()
    qwen35_q4_mlp.apply_muse_glimmer_q4_prefill_patch()


def _init_weights_from_numpy(module: nn.Module, seed: int) -> None:
    """Replace every parameter tensor with deterministic numpy values so
    different MLX runtimes start from bit-identical weights."""
    rng = np.random.default_rng(seed)
    updates = []
    for path, arr in tree_flatten(module.parameters()):
        if not isinstance(arr, mx.array):
            continue
        shape = tuple(arr.shape)
        if arr.dtype in (mx.float32, mx.bfloat16, mx.float16):
            scale = 0.02 if len(shape) >= 2 else 0.05
            val = (rng.standard_normal(size=shape) * scale).astype(np.float32)
            updates.append((path, mx.array(val).astype(mx.bfloat16)))
    module.update(tree_unflatten(updates))
    mx.eval(module.parameters())


def _build_synthetic_glimmer_block(
    *,
    hidden_size: int = 1024,
    intermediate_size: int = 2048,
    seed: int = 2026,
):
    """Build a 2-layer Muse Glimmer 1.5 block at real head geometry
    (32 Q heads, 2 KV heads, head_dim=128, sliding_window=2048, NoPE on full)."""
    glimmer_compat.apply_mlx_vlm_muse_glimmer_compat_patch()
    from mlx_vlm.models.muse_glimmer import config as gcfg
    from mlx_vlm.models.muse_glimmer import language as glang

    text = gcfg.TextConfig(
        model_type="muse_glimmer_text",
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=2,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=524288,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        sliding_window=2048,
        layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 0],
        qk_scale_factor=3.87,
        output_multiplier=0.19611613513818404,
        final_logit_softcapping=20.0,
    )
    model = glang.LanguageModel(text)
    _init_weights_from_numpy(model, seed=seed)

    # Quantize all decoder projections to 4-bit affine (group_size=64), matching
    # oQ4e served checkpoints so apply_muse_glimmer_q4_prefill_patch() engages.
    for layer in model.model.layers:
        nn.quantize(
            layer,
            group_size=64,
            bits=4,
            mode="affine",
            class_predicate=lambda _path, m: isinstance(m, nn.Linear),
        )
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
) -> None:
    raw = _raw_bits(arr)
    h = hashlib.sha256(raw.tobytes()).hexdigest()
    f32 = _to_f32(raw, str(arr.dtype))
    assert np.all(np.isfinite(f32)), f"{name} has non-finite values"
    snaps[name] = {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "sha256": h,
        "max_abs": float(np.max(np.abs(f32))) if f32.size else 0.0,
    }
    snap_arrays[name] = raw


def _compare_or_dump(
    tag: str,
    snaps: dict[str, dict],
    snap_arrays: dict[str, np.ndarray],
    dispatch: dict[str, int],
    *,
    strict_dispatch: bool = True,
) -> None:
    dump_dir = os.environ.get("OMLX_PARITY_DUMP")
    ref_dir = os.environ.get("OMLX_PARITY_REF")
    if dump_dir:
        out = Path(dump_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{tag}.json").write_text(
            json.dumps(
                {
                    "mlx_version": mx.__version__,
                    "quant_native": quant_fast.is_native_available(),
                    "quant_has_q4": quant_fast.has_kernel("affine_q4_qmm_t"),
                    "dispatch": dispatch,
                    "snaps": snaps,
                },
                indent=2,
            )
        )
        np.savez(out / f"{tag}.npz", **snap_arrays)
    if not ref_dir:
        return

    ref_meta = json.loads((Path(ref_dir) / f"{tag}.json").read_text())
    ref_npz = np.load(Path(ref_dir) / f"{tag}.npz")
    ref_ver = ref_meta.get("mlx_version")
    assert isinstance(ref_ver, str) and ref_ver, f"[{tag}] ref_meta missing mlx_version"
    assert isinstance(ref_meta.get("quant_native"), bool), f"[{tag}] ref_meta missing quant_native"
    if "+quicksilver" in mx.__version__:
        assert "+quicksilver" not in ref_ver, (
            f"[{tag}] expected stock MLX reference, got mlx_version={ref_ver!r}"
        )
        assert ref_meta["quant_native"] is True, (
            f"[{tag}] expected native _ext in stock reference, got quant_native={ref_meta['quant_native']!r}"
        )
    ref_snaps = ref_meta["snaps"]
    assert list(snaps.keys()) == list(ref_snaps.keys()), (
        f"[{tag}] checkpoint keys differ: "
        f"ours={list(snaps.keys())} ref={list(ref_snaps.keys())}"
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
            a_raw = snap_arrays[name]
            b_raw = ref_npz[name]
            if a_raw.shape != b_raw.shape:
                diffs.append(
                    f"{name}: shape mismatch ours={a_raw.shape} ref={b_raw.shape}"
                )
                continue
            diff_mask = a_raw != b_raw
            n_diff = int(np.sum(diff_mask))
            a_f = _to_f32(a_raw, info["dtype"])
            b_f = _to_f32(b_raw, rinfo["dtype"])
            max_abs = float(np.max(np.abs(a_f - b_f)))
            if "bfloat16" in info["dtype"] or "float16" in info["dtype"]:
                ulp = np.abs(a_raw.astype(np.int32) - b_raw.astype(np.int32))
                max_ulp = int(np.max(ulp[diff_mask]))
            else:
                max_ulp = -1
            first_idx = tuple(int(i) for i in np.argwhere(diff_mask)[0])
            diffs.append(
                f"{name}: {n_diff}/{a_raw.size} elems differ "
                f"(max_abs={max_abs:.6g}, max_ulp={max_ulp}, "
                f"first_idx={first_idx}, ours={a_f[first_idx]:.6g} ref={b_f[first_idx]:.6g})"
            )

    if strict_dispatch and dispatch != ref_meta["dispatch"]:
        diffs.insert(
            0,
            f"dispatch counts differ: ours={dispatch} ref={ref_meta['dispatch']}",
        )
    assert not diffs, (
        f"[{tag}] cross-runtime parity failed ({len(diffs)} mismatches):\n  "
        + "\n  ".join(diffs)
    )


def _run_instrumented_step(
    model,
    x: mx.array,
    caches,
    *,
    prefix: str,
    snaps: dict[str, dict],
    snap_arrays: dict[str, np.ndarray],
) -> mx.array:
    """Run one Muse Glimmer forward pass recording every sub-op checkpoint."""
    from mlx_vlm.models.muse_glimmer import language as glang

    text_model = model.model
    h = x
    full_mask, sliding_mask = text_model._masks(
        h, caches, h.shape[1] <= glang._MAX_VERIFY_ROWS
    )
    _record_snap(snaps, snap_arrays, f"{prefix}.in", h)

    for idx, (layer, layer_cache) in enumerate(zip(text_model.layers, caches)):
        tag = f"{prefix}.L{idx}_{'sliding' if layer.is_sliding else 'full'}"
        mask = sliding_mask if layer.is_sliding else full_mask
        residual = h
        attn_in = layer.input_layernorm(h)
        _record_snap(snaps, snap_arrays, f"{tag}.input_norm", attn_in)

        attn = layer.self_attn
        attn_out = attn(attn_in, mask=mask, cache=layer_cache)
        _record_snap(snaps, snap_arrays, f"{tag}.attn_out", attn_out)

        if norm_kernels.fits(attn_out):
            residual, mlp_in = norm_kernels.norm_add_norm(
                residual,
                attn_out,
                layer.post_attention_layernorm,
                layer.pre_feedforward_layernorm,
            )
            _record_snap(snaps, snap_arrays, f"{tag}.post_attn_res", residual)
            _record_snap(snaps, snap_arrays, f"{tag}.mlp_in", mlp_in)
            mlp_out = layer.mlp(mlp_in)
            _record_snap(snaps, snap_arrays, f"{tag}.mlp_out", mlp_out)
            h = norm_kernels.norm_add_norm(
                residual, mlp_out, layer.post_feedforward_layernorm
            )
        else:
            residual, mlp_in = glang._prepare_mlp_input(
                residual,
                attn_out,
                layer.post_attention_layernorm.weight,
                layer.pre_feedforward_layernorm.weight,
                layer.post_attention_layernorm.eps,
                layer.pre_feedforward_layernorm.eps,
            )
            _record_snap(snaps, snap_arrays, f"{tag}.post_attn_res", residual)
            _record_snap(snaps, snap_arrays, f"{tag}.mlp_in", mlp_in)
            mlp_out = layer.mlp(mlp_in)
            _record_snap(snaps, snap_arrays, f"{tag}.mlp_out", mlp_out)
            h = glang._finish_mlp(
                residual,
                mlp_out,
                layer.post_feedforward_layernorm.weight,
                layer.post_feedforward_layernorm.eps,
            )
        _record_snap(snaps, snap_arrays, f"{tag}.layer_out", h)

    normed = text_model.norm(h)
    _record_snap(snaps, snap_arrays, f"{prefix}.final_norm", normed)
    logits = model.lm_head(normed) * model.output_multiplier
    softcap = model.final_logit_softcapping
    logits = mx.tanh(logits / softcap) * softcap
    _record_snap(snaps, snap_arrays, f"{prefix}.logits", logits)
    return logits


def test_muse_glimmer_block_dispatch_and_parity(monkeypatch):
    """Chunked 2x2048 prefill + 4 greedy decode steps on a 2-layer Muse Glimmer
    block (sliding window=2048 + full NoPE) with 4-bit QMM prefill patch."""
    assert quant_fast.has_kernel("affine_q4_qmm_t")
    assert qwen35_q4_mlp._MUSE_PATCHED

    model = _build_synthetic_glimmer_block(seed=2026)
    caches = model.make_cache()
    real_caches = model.make_cache()

    counts: Counter[str] = Counter()

    def _spy(obj, attr, key):
        orig = getattr(obj, attr)

        @functools.wraps(orig)
        def wrapped(*args, **kwargs):
            counts[key] += 1
            return orig(*args, **kwargs)

        monkeypatch.setattr(obj, attr, wrapped)

    _spy(quant_fast, "affine_q4_qmm_t", "affine_q4_qmm_t")
    _spy(norm_kernels, "norm_add_norm", "norm_add_norm")
    _spy(span_attention, "span_attention", "span_attention")

    snaps: dict[str, dict] = {}
    snap_arrays: dict[str, np.ndarray] = {}

    # Two 2048-token prefill chunks (total 4096): chunk 2 triggers RotatingKVCache
    # rotation (keys.shape[2] == 4095) and window_size=2048 causal SDPA!
    rng = np.random.default_rng(12345)
    prompt_ids = rng.integers(0, 256, size=(1, 4096), dtype=np.int32)
    for chunk_idx, start in enumerate((0, 2048)):
        ids = mx.array(prompt_ids[:, start : start + 2048])
        embeds = model.model.embed_norm(model.model.embed_tokens(ids))
        logits = _run_instrumented_step(
            model,
            embeds,
            caches,
            prefix=f"prefill_c{chunk_idx}",
            snaps=snaps,
            snap_arrays=snap_arrays,
        )
        real_logits = model(None, cache=real_caches, inputs_embeds=embeds).logits
        assert np.array_equal(_raw_bits(logits), _raw_bits(real_logits)), (
            f"prefill_c{chunk_idx}: instrumented logits drifted from real LanguageModel.__call__"
        )

    # 4 greedy decode steps (triggers decode SDPA + RotatingKVCache + KVCache).
    next_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    decode_tokens = [next_tok]
    for step in range(4):
        tok_arr = mx.array([[next_tok]], dtype=mx.int32)
        embeds = model.model.embed_norm(model.model.embed_tokens(tok_arr))
        logits = _run_instrumented_step(
            model,
            embeds,
            caches,
            prefix=f"decode_s{step}",
            snaps=snaps,
            snap_arrays=snap_arrays,
        )
        real_logits = model(None, cache=real_caches, inputs_embeds=embeds).logits
        assert np.array_equal(_raw_bits(logits), _raw_bits(real_logits)), (
            f"decode_s{step}: instrumented logits drifted from real LanguageModel.__call__"
        )
        next_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        decode_tokens.append(next_tok)

    _record_snap(
        snaps,
        snap_arrays,
        "decode_tokens",
        mx.array(decode_tokens, dtype=mx.int32),
    )

    # 2 chunks x 2 layers x (5 attention projs + 3 MLP projs) = 32 calls per pass
    # (64 across instrumented + real LanguageModel.__call__ parity pass).
    assert counts["affine_q4_qmm_t"] == 64, f"expected 64 affine_q4_qmm_t calls, got {dict(counts)}"
    assert counts["norm_add_norm"] > 0

    _compare_or_dump("glimmer_block_4k", snaps, snap_arrays, dict(counts))


def test_muse_glimmer_subop_rope_and_window_sdpa_parity():
    """Direct sub-op checkpoints for Muse Glimmer's long-context sensitive ops:
    RoPE at 16K/256K/512K offsets, sliding-window=2048 causal SDPA (SQ=2048 & SQ=1),
    and full-attention SDPA at 16K."""
    from mlx_lm.models.rope_utils import initialize_rope

    snaps: dict[str, dict] = {}
    snap_arrays: dict[str, np.ndarray] = {}

    rng = np.random.default_rng(777)
    rope = initialize_rope(
        128,
        base=500000.0,
        traditional=False,
        scaling_config={"rope_type": "default", "rope_theta": 500000.0},
        max_position_embeddings=524288,
    )
    scale = 128**-0.5

    # 1. RoPE at 0, 16384, 260096 (256K chunk), 262144 (256K decode),
    #    522240 (512K chunk), 524288 (512K decode).
    q_base = mx.array(
        (rng.standard_normal((1, 32, 2048, 128)) * 0.25).astype(np.float32)
    ).astype(mx.bfloat16)
    k_base = mx.array(
        (rng.standard_normal((1, 2, 2048, 128)) * 0.25).astype(np.float32)
    ).astype(mx.bfloat16)
    q_dec = q_base[:, :, :1, :]
    mx.eval(q_base, k_base, q_dec)

    for off in (0, 16384, 260096, 522240):
        _record_snap(snaps, snap_arrays, f"rope_q_prefill_off{off}", rope(q_base, offset=off))
        _record_snap(snaps, snap_arrays, f"rope_k_prefill_off{off}", rope(k_base, offset=off))
    for off in (16384, 262144, 524288):
        _record_snap(snaps, snap_arrays, f"rope_q_decode_off{off}", rope(q_dec, offset=off))

    # 2. Sliding-window=2048 causal SDPA (exact RotatingKVCache chunk shape SQ=2048, SK=4095)
    #    and decode shape (SQ=1, SK=2048).
    k_win = mx.array(
        (rng.standard_normal((1, 2, 4095, 128)) * 0.25).astype(np.float32)
    ).astype(mx.bfloat16)
    v_win = mx.array(
        (rng.standard_normal((1, 2, 4095, 128)) * 0.25).astype(np.float32)
    ).astype(mx.bfloat16)
    mx.eval(k_win, v_win)

    out_win_prefill = mx.fast.scaled_dot_product_attention(
        q_base, k_win, v_win, scale=scale, mask="causal", window_size=2048
    )
    _record_snap(snaps, snap_arrays, "sdpa_sliding_w2048_prefill_2048x4095", out_win_prefill)

    out_win_decode = mx.fast.scaled_dot_product_attention(
        q_dec, k_win[:, :, :2048, :], v_win[:, :, :2048, :], scale=scale, mask="causal", window_size=2048
    )
    _record_snap(snaps, snap_arrays, "sdpa_sliding_w2048_decode_1x2048", out_win_decode)

    # 3. Full-attention SDPA at 16K (prefill SQ=2048, SK=16384 and decode SQ=1, SK=16384).
    k_16k = mx.array(
        (rng.standard_normal((1, 2, 16384, 128)) * 0.25).astype(np.float32)
    ).astype(mx.bfloat16)
    v_16k = mx.array(
        (rng.standard_normal((1, 2, 16384, 128)) * 0.25).astype(np.float32)
    ).astype(mx.bfloat16)
    mx.eval(k_16k, v_16k)

    out_full_16k_pre = mx.fast.scaled_dot_product_attention(
        q_base, k_16k, v_16k, scale=scale, mask="causal", window_size=-1
    )
    _record_snap(snaps, snap_arrays, "sdpa_full_16k_prefill_2048x16384", out_full_16k_pre)

    out_full_16k_dec = mx.fast.scaled_dot_product_attention(
        q_dec, k_16k, v_16k, scale=scale, mask="causal", window_size=-1
    )
    _record_snap(snaps, snap_arrays, "sdpa_full_16k_decode_1x16384", out_full_16k_dec)

    _compare_or_dump("glimmer_subops_16k", snaps, snap_arrays, {}, strict_dispatch=False)


@pytest.mark.slow
def test_muse_glimmer_256k_512k_long_context_parity():
    """Exact 256K (SK=262144) and 512K (SK=524288) Muse Glimmer full-attention
    prefill (SQ=2048) and decode (SQ=1) SDPA + full-width 6656->19968->6656 Q4
    MLP prefill checkpoints."""
    snaps: dict[str, dict] = {}
    snap_arrays: dict[str, np.ndarray] = {}

    scale = 128**-0.5
    rng = np.random.default_rng(20260512)

    q_pre = mx.array(
        (rng.standard_normal((1, 32, 2048, 128)) * 0.25).astype(np.float32)
    ).astype(mx.bfloat16)
    q_dec = q_pre[:, :, :1, :]
    # Build deterministic 512K KV by tiling a 4096-token seeded base with distinct
    # per-block scale factors (fast host construction, full 512K non-repeating keys).
    k_seed = mx.array(
        (rng.standard_normal((1, 2, 4096, 128)) * 0.25).astype(np.float32)
    ).astype(mx.bfloat16)
    v_seed = mx.array(
        (rng.standard_normal((1, 2, 4096, 128)) * 0.25).astype(np.float32)
    ).astype(mx.bfloat16)
    block_scales = mx.array(
        rng.uniform(0.6, 1.4, size=(128, 1, 1, 1)).astype(np.float32)
    ).astype(mx.bfloat16)
    k_512k = (k_seed[None] * block_scales[:, None]).transpose(1, 2, 0, 3, 4).reshape(1, 2, 524288, 128)
    v_512k = (v_seed[None] * block_scales[:, None]).transpose(1, 2, 0, 3, 4).reshape(1, 2, 524288, 128)
    mx.eval(q_pre, q_dec, k_512k, v_512k)

    span_avail = span_attention.available()
    span_recorded: list[str] = []
    for sk in (65536, 262144, 524288):
        # Strided KVCache view: k_512k has capacity >= sk (non-contiguous when sk < 524288,
        # plus explicit +256 padding slice at 524288 to mirror KVCache.step over-allocation).
        if sk == 524288:
            pad = mx.zeros((1, 2, 256, 128), dtype=mx.bfloat16)
            k_backing = mx.concatenate([k_512k, pad], axis=2)
            v_backing = mx.concatenate([v_512k, pad], axis=2)
            mx.eval(k_backing, v_backing)
            k_sl = k_backing[:, :, :sk, :]
            v_sl = v_backing[:, :, :sk, :]
        else:
            k_sl = k_512k[:, :, :sk, :]
            v_sl = v_512k[:, :, :sk, :]

        # Full-attention prefill chunk (SQ=2048, SK=sk, strided KV)
        out_pre = mx.fast.scaled_dot_product_attention(
            q_pre, k_sl, v_sl, scale=scale, mask="causal", window_size=-1
        )
        _record_snap(snaps, snap_arrays, f"sdpa_full_{sk}_prefill_2048", out_pre)

        # Full-attention single-token decode (SQ=1, SK=sk; triggers 1024-block 2-pass on M5 Ultra)
        out_dec = mx.fast.scaled_dot_product_attention(
            q_dec, k_sl, v_sl, scale=scale, mask="causal", window_size=-1
        )
        _record_snap(snaps, snap_arrays, f"sdpa_full_{sk}_decode_1", out_dec)

        # Served BatchKVCache decode path (span_attention over strided KV at SK=sk).
        # On NAX GPUs (span_attention.available() is True), fits() MUST hold so span_attention
        # is never silently skipped; non-NAX GPUs skip explicitly below after SDPA/MLP parity.
        if span_avail:
            assert span_attention.fits(q_dec, k_sl, None), (
                f"span_attention.fits() unexpectedly false on NAX GPU at SK={sk}"
            )
            spans = span_attention.query_spans(((0, sk),), 1, None)
            out_span = span_attention.span_attention(q_dec, k_sl, v_sl, scale, spans)
            key = f"span_attn_full_{sk}_decode_1"
            _record_snap(snaps, snap_arrays, key, out_span)
            span_recorded.append(f"{key}={snaps[key]['sha256'][:16]}")

    # Full-width Muse Glimmer 30B MLP (6656 -> 19968 -> 6656, 4-bit) at SQ=2048
    from mlx_vlm.models.muse_glimmer import config as gcfg
    from mlx_vlm.models.muse_glimmer import language as glang

    mlp_cfg = gcfg.TextConfig(hidden_size=6656, intermediate_size=19968)
    mlp = glang.MLP(mlp_cfg)
    _init_weights_from_numpy(mlp, seed=9001)
    nn.quantize(mlp, group_size=64, bits=4, mode="affine")
    mx.eval(mlp.parameters())
    x_mlp = mx.array(
        (rng.standard_normal((1, 2048, 6656)) * 0.1).astype(np.float32)
    ).astype(mx.bfloat16)
    mx.eval(x_mlp)
    y_mlp = mlp(x_mlp)
    _record_snap(snaps, snap_arrays, "glimmer_real_mlp_6656x19968_sq2048", y_mlp)

    _compare_or_dump("glimmer_longctx_256k_512k", snaps, snap_arrays, {}, strict_dispatch=False)
    if span_avail:
        print("span_attention_checkpoints:", " ".join(span_recorded))
    else:
        pytest.skip("span_attention batch=1 row=1 decode skipped on non-NAX GPU")
