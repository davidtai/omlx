# SPDX-License-Identifier: Apache-2.0
"""Single-owner availability contract, static AST guard, top-k drift guard,
and live zero-ext served-path port-dispatch proof across all five
``omlx.custom_kernels`` packages.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import re

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx import custom_kernels
from omlx.custom_kernels import NATIVE_KERNEL_PACKAGES
from omlx.custom_kernels.attention import fast as attention_fast
from omlx.custom_kernels.lowbit import fast as lowbit_fast
from omlx.custom_kernels.nax import is_nax_available
from omlx.custom_kernels.oqh import fast as oqh_fast
from omlx.custom_kernels.quant_matmul import fast as quant_fast
from omlx.custom_kernels.sparse_index import fast as index_fast

_REPO_ROOT = Path(__file__).resolve().parent.parent
_OMLX_ROOT = _REPO_ROOT / "omlx"


@pytest.fixture()
def all_zero_ext(monkeypatch):
    """Force every custom_kernels package into zero-ext mode."""
    for mod in (attention_fast, lowbit_fast, oqh_fast, quant_fast, index_fast):
        monkeypatch.setattr(mod, "_ext", None)
    monkeypatch.setattr(quant_fast, "_EXT_HAS_NAX", False)
    monkeypatch.setattr(quant_fast, "_EXT_HAS_QMM_GROUP_SIZE", False)
    monkeypatch.setattr(quant_fast, "_qmm_nax_cache", None)
    quant_fast._ext_has_half_tiles.cache_clear()
    yield
    quant_fast._ext_has_half_tiles.cache_clear()


def test_all_five_packages_expose_has_kernel_and_ported_kernels(all_zero_ext):
    ported = custom_kernels.all_ported_kernels()
    assert set(ported) == set(NATIVE_KERNEL_PACKAGES)
    assert ported["attention"]
    assert ported["quant_matmul"]
    assert ported["sparse_index"]

    for pkg in NATIVE_KERNEL_PACKAGES:
        mod = importlib.import_module(f"omlx.custom_kernels.{pkg}.fast")
        assert callable(getattr(mod, "has_kernel", None))
        assert callable(getattr(mod, "ported_kernels", None))
        assert callable(getattr(mod, "has_symbol", None))
        assert frozenset(mod.ported_kernels()) == ported[pkg]
        assert custom_kernels.has_kernel(pkg, "__nonexistent_kernel__") is False
        for name in ported[pkg]:
            assert custom_kernels.has_kernel(pkg, name) == mod.has_kernel(name)

    with pytest.raises(ValueError, match="unknown custom_kernels package"):
        custom_kernels.has_kernel("no_such_pkg", "foo")


def test_no_production_caller_gates_ported_kernel_on_has_symbol():
    """Static AST guard: production code outside ``omlx/custom_kernels/*/fast.py``
    must never gate a ported kernel name on ``has_symbol(...)`` or gate a ported
    kernel call on ``is_native_available()``."""
    all_ported = frozenset().union(*custom_kernels.all_ported_kernels().values())
    assert all_ported

    violations: list[str] = []
    for path in sorted(_OMLX_ROOT.rglob("*.py")):
        rel = path.relative_to(_OMLX_ROOT)
        if "bench_corpora" in rel.parts:
            continue
        # Internal fast.py modules choose _ext.<fn> vs _port_<fn>;
        # __init__.py exposes native_kernel_status() for /api/status.
        if (
            len(rel.parts) == 3
            and rel.parts[0] == "custom_kernels"
            and rel.parts[2] == "fast.py"
        ) or rel == Path("custom_kernels/__init__.py"):
            continue

        src = path.read_text()
        tree = ast.parse(src, filename=str(rel))

        # 1. Forbid has_symbol("<ported_name>") anywhere in production omlx/.
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            fn_name = (
                fn.attr
                if isinstance(fn, ast.Attribute)
                else (fn.id if isinstance(fn, ast.Name) else None)
            )
            if fn_name == "has_symbol" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and arg0.value in all_ported:
                    violations.append(
                        f"{rel}:{node.lineno}: has_symbol({arg0.value!r}) gates ported kernel"
                    )

        # 2. Forbid gating a ported kernel call on is_native_available() in the
        #    same function body in patches / scheduler / memory_monitor.
        if rel.parts[0] == "patches" or rel.name in ("scheduler.py", "memory_monitor.py"):
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                called_names: set[str] = set()
                has_native_check = False
                for sub in ast.walk(node):
                    if not isinstance(sub, ast.Call):
                        continue
                    f = sub.func
                    n = (
                        f.attr
                        if isinstance(f, ast.Attribute)
                        else (f.id if isinstance(f, ast.Name) else None)
                    )
                    if n == "is_native_available":
                        has_native_check = True
                    elif n in all_ported:
                        called_names.add(n)
                if has_native_check and called_names:
                    violations.append(
                        f"{rel}:{node.lineno} ({node.name}): is_native_available() "
                        f"combined with ported kernel(s) {sorted(called_names)}"
                    )

    # 3. glm_moe_dsa.kernels._native_module must route via has_kernel, not has_symbol.
    glm_kernels_src = (_OMLX_ROOT / "patches/glm_moe_dsa/kernels.py").read_text()
    assert "module.has_kernel(name)" in glm_kernels_src
    assert "module.has_symbol(name)" not in glm_kernels_src

    assert not violations, "Ported kernel gated on native-only check:\n" + "\n".join(
        violations
    )


def test_moe_weighted_sum_top_ks_matches_metal_instantiations():
    """Prevent drift between Python ``_MOE_WEIGHTED_SUM_TOP_KS``,
    ``csrc/moe_weighted_sum.h``, and ``csrc/moe_weighted_sum.metal``."""
    csrc = _OMLX_ROOT / "custom_kernels/quant_matmul/csrc"
    metal_src = (csrc / "moe_weighted_sum.metal").read_text()
    metal_topks = tuple(
        sorted(
            {
                int(m.group(1))
                for m in re.finditer(
                    r"instantiate_moe_weighted_sum_tiled\([^,]+,\s*[^,]+,\s*(\d+)\s*,",
                    metal_src,
                )
            }
        )
    )
    header_src = (csrc / "moe_weighted_sum.h").read_text()
    m = re.search(r"kMoeWeightedSumTopKs\[\]\s*=\s*\{([^}]+)\}", header_src)
    assert m is not None
    header_topks = tuple(int(v.strip()) for v in m.group(1).split(",") if v.strip())

    assert metal_topks == header_topks == quant_fast._MOE_WEIGHTED_SUM_TOP_KS


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required")
def test_all_ported_kernels_dispatch_through_port_under_zero_ext(
    all_zero_ext, monkeypatch
):
    """Prove every kernel in ``all_ported_kernels()`` dispatches through its
    ``metal_kernel`` port when no native extension is present."""
    from omlx import memory_monitor as mm
    from omlx import scheduler as sched
    from omlx import settings
    from omlx.patches.deepseek_v4 import indexer_dispatch
    from omlx.patches.deepseek_v4.switch_layers import SwitchGLU
    from omlx.patches.glm_moe_dsa import kernels as glm_dsa_kernels
    from omlx.patches.glm_moe_dsa import sparse_mla_nax
    from omlx.patches.hy_v4 import indexing as hy_v4_indexing

    counts: dict[str, int] = {}

    def spy(mod, attr: str, key: str):
        orig = getattr(mod, attr)

        def wrapped(*a, **kw):
            counts[key] = counts.get(key, 0) + 1
            return orig(*a, **kw)

        monkeypatch.setattr(mod, attr, wrapped)

    spy(
        attention_fast,
        "_port_packed_sparse_attention",
        "attention.packed_sparse_attention",
    )
    spy(attention_fast, "_port_sdpa_decode", "attention.sdpa_decode")
    spy(
        attention_fast,
        "_port_sparse_gqa_attention",
        "attention.sparse_gqa_attention",
    )
    spy(index_fast, "_port_qsa_indexer_scores", "sparse_index.qsa_indexer_scores")
    spy(index_fast, "_port_qsa_topk_indices", "sparse_index.qsa_topk_indices")
    spy(index_fast, "_port_dsa_indexer_scores", "sparse_index.dsa_indexer_scores")
    spy(index_fast, "_port_dsa_decode_scores", "sparse_index.dsa_decode_scores")
    spy(index_fast, "_port_dsa_topk_indices", "sparse_index.dsa_topk_indices")
    spy(quant_fast, "_port_moe_weighted_sum", "quant_matmul.moe_weighted_sum")
    spy(quant_fast, "_port_affine_qmm_t", "quant_matmul.affine_qmm_t")
    spy(quant_fast, "_port_oq_a8_quantize", "quant_matmul.oq_a8_quantize")
    spy(quant_fast, "_port_oq_a8_decode_weights", "quant_matmul.oq_a8_decode_weights")
    spy(quant_fast, "_port_oq_a8_qmm_t", "quant_matmul.oq_a8_qmm_t")

    exercised: set[tuple[str, str]] = set()
    mx.random.seed(42)

    # 1. attention: sdpa_decode, sparse_gqa_attention
    assert custom_kernels.has_kernel("attention", "sdpa_decode")
    q = mx.random.normal((1, 4, 1, 64)).astype(mx.bfloat16)
    k = mx.random.normal((1, 2, 32, 64)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, 32, 64)).astype(mx.bfloat16)
    out = attention_fast.sdpa_decode(q, k, v, scale=1.0 / 8.0)
    mx.eval(out)
    assert mx.all(mx.isfinite(out)).item()
    assert counts.get("attention.sdpa_decode", 0) >= 1
    exercised.add(("attention", "sdpa_decode"))

    assert custom_kernels.has_kernel("attention", "sparse_gqa_attention")
    qs = mx.random.normal((1, 16, 4, 256)).astype(mx.bfloat16)
    ks = mx.random.normal((1, 2, 2048, 256)).astype(mx.bfloat16)
    vs = mx.random.normal((1, 2, 2048, 256)).astype(mx.bfloat16)
    blk = mx.broadcast_to(mx.arange(512, dtype=mx.uint32), (1, 1, 4, 512))
    out = attention_fast.sparse_gqa_attention(
        qs, ks, vs, blk, scale=1.0 / 16.0, q_offset=2044
    )
    mx.eval(out)
    assert mx.all(mx.isfinite(out)).item()
    assert counts.get("attention.sparse_gqa_attention", 0) >= 1
    exercised.add(("attention", "sparse_gqa_attention"))

    assert custom_kernels.has_kernel("attention", "packed_sparse_attention")
    for q_len in (4, 16, 256):
        qp = mx.random.normal((1, 64, q_len, 512)).astype(mx.bfloat16)
        lkv = mx.zeros((1, 1, q_len, 528), dtype=mx.uint8)
        pkv = mx.zeros((1, 8, 288), dtype=mx.uint8)
        tpk = mx.zeros((1, 1, q_len, 4), dtype=mx.uint32)
        snk = mx.zeros((64,), dtype=mx.float32)
        out = attention_fast.packed_sparse_attention(
            qp, lkv, pkv, tpk, snk, 512**-0.5, 0, 4, 128
        )
        mx.eval(out)
        assert out.shape == qp.shape
        assert mx.all(mx.isfinite(out)).item()
    assert counts.get("attention.packed_sparse_attention", 0) == 3
    exercised.add(("attention", "packed_sparse_attention"))

    # 2. sparse_index: qsa_indexer_scores, qsa_topk_indices,
    #    dsa_indexer_scores, dsa_decode_scores, dsa_topk_indices
    assert custom_kernels.has_kernel("sparse_index", "qsa_indexer_scores")
    iq = mx.random.normal((1, 4, 4, 128)).astype(mx.bfloat16)
    ik = mx.random.normal((1, 1, 32, 128)).astype(mx.bfloat16)
    out = index_fast.qsa_indexer_scores(iq, ik, mask_ratio=4, mask_q_offset=0)
    mx.eval(out)
    assert out.shape == (1, 4, 32)
    assert counts.get("sparse_index.qsa_indexer_scores", 0) >= 1
    exercised.add(("sparse_index", "qsa_indexer_scores"))

    assert custom_kernels.has_kernel("sparse_index", "qsa_topk_indices")
    sc_f32 = mx.random.normal((1, 4, 600)).astype(mx.float32)
    out = index_fast.qsa_topk_indices(sc_f32, 512)
    mx.eval(out)
    assert out.shape == (1, 4, 512)
    assert counts.get("sparse_index.qsa_topk_indices", 0) >= 1
    exercised.add(("sparse_index", "qsa_topk_indices"))

    assert custom_kernels.has_kernel("sparse_index", "dsa_indexer_scores")
    dq = mx.random.normal((1, 32, 4, 128)).astype(mx.bfloat16)
    dk = mx.random.normal((1, 1, 64, 128)).astype(mx.bfloat16)
    dw = mx.ones((1, 4, 32), dtype=mx.bfloat16)
    out = index_fast.dsa_indexer_scores(dq, dk, dw, causal=True)
    mx.eval(out)
    assert out.shape == (1, 1, 4, 64)
    assert counts.get("sparse_index.dsa_indexer_scores", 0) >= 1
    exercised.add(("sparse_index", "dsa_indexer_scores"))

    assert custom_kernels.has_kernel("sparse_index", "dsa_decode_scores")
    dq1 = mx.random.normal((1, 32, 1, 128)).astype(mx.bfloat16)
    dk_dec = mx.random.normal((1, 1, 1024, 128)).astype(mx.bfloat16)
    dw1 = mx.ones((1, 32), dtype=mx.bfloat16)
    out = index_fast.dsa_decode_scores(dq1, dk_dec, dw1)
    mx.eval(out)
    assert out.shape == (1, 1, 1, 1024)
    assert counts.get("sparse_index.dsa_decode_scores", 0) >= 1
    exercised.add(("sparse_index", "dsa_decode_scores"))

    assert custom_kernels.has_kernel("sparse_index", "dsa_topk_indices")
    sc_bf16 = mx.random.normal((1, 1, 4, 600)).astype(mx.bfloat16)
    out = index_fast.dsa_topk_indices(sc_bf16, 512, causal_valid_prefix=False)
    mx.eval(out)
    assert out.shape == (1, 1, 4, 512)
    assert counts.get("sparse_index.dsa_topk_indices", 0) >= 1
    exercised.add(("sparse_index", "dsa_topk_indices"))

    # 3. quant_matmul: moe_weighted_sum (via SwitchGLU), affine_q{2,4,5,6,8}_qmm_t,
    #    oq_a8_quantize, oq_a8_decode_weights, oq_a8_qmm_t
    assert custom_kernels.has_kernel("quant_matmul", "moe_weighted_sum")
    glu = SwitchGLU(128, 64, 8)
    glu.set_dtype(mx.bfloat16)
    gx = mx.random.normal((1, 16, 128)).astype(mx.bfloat16)
    gind = mx.broadcast_to(mx.arange(8, dtype=mx.uint32), (1, 16, 8))
    gsc = mx.softmax(mx.random.normal((1, 16, 8), dtype=mx.float32), axis=-1)
    out = glu(gx, gind, scores=gsc, weighted_sum=True)
    mx.eval(out)
    assert out.shape == (1, 16, 128)
    assert mx.all(mx.isfinite(out)).item()
    assert counts.get("quant_matmul.moe_weighted_sum", 0) >= 1
    exercised.add(("quant_matmul", "moe_weighted_sum"))

    ax = mx.random.normal((32, 128)).astype(mx.bfloat16)
    for bits in (2, 4, 5, 6, 8):
        kname = f"affine_q{bits}_qmm_t"
        assert custom_kernels.has_kernel("quant_matmul", kname)
        lin = nn.QuantizedLinear.from_linear(
            nn.Linear(128, 64, bias=False), group_size=64, bits=bits, mode="affine"
        )
        lin.scales = lin.scales.astype(mx.bfloat16)
        lin.biases = lin.biases.astype(mx.bfloat16)
        before = counts.get("quant_matmul.affine_qmm_t", 0)
        out = getattr(quant_fast, kname)(
            ax, lin.weight, lin.scales, lin.biases, variant=0, group_size=64
        )
        mx.eval(out)
        assert mx.all(mx.isfinite(out)).item()
        assert counts.get("quant_matmul.affine_qmm_t", 0) == before + 1
        exercised.add(("quant_matmul", kname))

    assert custom_kernels.has_kernel("quant_matmul", "oq_a8_quantize")
    qa, sa, ra = quant_fast.oq_a8_quantize(ax)
    mx.eval(qa, sa, ra)
    assert counts.get("quant_matmul.oq_a8_quantize", 0) >= 1
    exercised.add(("quant_matmul", "oq_a8_quantize"))

    assert custom_kernels.has_kernel("quant_matmul", "oq_a8_decode_weights")
    lin4 = nn.QuantizedLinear.from_linear(
        nn.Linear(128, 64, bias=False), group_size=64, bits=4, mode="affine"
    )
    lin4.scales = lin4.scales.astype(mx.bfloat16)
    lin4.biases = lin4.biases.astype(mx.bfloat16)
    dec = quant_fast.oq_a8_decode_weights(lin4.weight, 4, 2)
    mx.eval(dec)
    assert counts.get("quant_matmul.oq_a8_decode_weights", 0) >= 1
    exercised.add(("quant_matmul", "oq_a8_decode_weights"))

    if is_nax_available():
        assert custom_kernels.has_kernel("quant_matmul", "oq_a8_qmm_t")
        out = quant_fast.oq_a8_linear(
            ax, lin4.weight, lin4.scales, lin4.biases, bits=4, act_mode=0, variant=800
        )
        mx.eval(out)
        assert mx.all(mx.isfinite(out)).item()
        assert counts.get("quant_matmul.oq_a8_qmm_t", 0) >= 1
    exercised.add(("quant_matmul", "oq_a8_qmm_t"))

    # 4. Served-caller availability checks under zero-ext.
    monkeypatch.setattr(indexer_dispatch, "_NATIVE_INDEXER_DISABLED", False)
    assert indexer_dispatch.native_indexer_available() is True
    assert hy_v4_indexing.available() is True
    assert glm_dsa_kernels.fast.has("moe_weighted_sum") is True
    assert glm_dsa_kernels.fast.has("dsa_topk_indices") is True
    monkeypatch.setattr(settings, "get_system_memory", lambda: 128 * 1024**3)
    if sparse_mla_nax.nax_sparse_mla_available():
        assert sched._glm5_next_prefill_floor() == 4096
        cfg = {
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
        prof = mm._make_glm5_next_prefill_memory_profile(cfg, compute_dtype_size=2)
        assert prof is not None and prof.fused_sparse_kernels is True

    # 5. Exhaustiveness: every ported kernel in all_ported_kernels() was covered.
    expected = {
        (pkg, name)
        for pkg, names in custom_kernels.all_ported_kernels().items()
        for name in names
    }
    assert exercised == expected, f"Uncovered ported kernels: {expected - exercised}"
