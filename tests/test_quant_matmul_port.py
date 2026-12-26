# SPDX-License-Identifier: Apache-2.0
"""Tests for the zero-extension metal_kernel ports of quant_matmul prefill kernels."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.custom_kernels.quant_matmul import fast
from omlx.patches import qwen35_q4_mlp as q4patch


@pytest.fixture
def zero_ext(monkeypatch):
    """Simulate a runtime without the compiled native quant_matmul extension."""
    monkeypatch.setattr(fast, "_ext", None)
    monkeypatch.setattr(fast, "_EXT_HAS_NAX", False)
    monkeypatch.setattr(fast, "_EXT_HAS_QMM_GROUP_SIZE", False)
    monkeypatch.setattr(fast, "_qmm_nax_cache", None)
    fast._ext_has_half_tiles.cache_clear()
    yield
    fast._ext_has_half_tiles.cache_clear()


def test_zero_ext_availability_gates(zero_ext):
    if not mx.metal.is_available():
        pytest.skip("Metal unavailable")
    for bits in (2, 4, 5, 6, 8):
        assert fast.has_kernel(f"affine_q{bits}_qmm_t") is True
    assert fast.qmm_supports_group_size(64) is True
    assert fast.qmm_supports_group_size(128) is True
    assert fast.has_kernel("oq_a8_quantize") is True
    assert fast.has_kernel("oq_a8_decode_weights") is True
    assert fast._affine_qmm_nax_header().endswith("\n")
    assert fast._affine_qmm_classic_header().endswith("\n")
    assert fast._metal_port.kernel_header(fast._DIR, fast._OQ_A8_FILE).endswith("\n")
    assert fast._metal_port.kernel_header(fast._DIR, fast._OQ_A8_NAX_FILE).endswith("\n")
    assert fast._metal_port.kernel_header(fast._DIR, fast._OQ_Q8_A8_NAX_FILE).endswith("\n")
    assert q4patch._has_native_qmm() is True
    if fast.is_nax_available():
        assert fast.nax_qmm_kernels_built() is True
        assert fast.oq_a8_available() is True
        assert fast.has_kernel("oq_a8_qmm_t") is True


@pytest.mark.parametrize("bits", [4, 5, 6, 8])
def test_zero_ext_affine_qmm_t_runs_and_matches_quantized_matmul(zero_ext, bits):
    if not mx.metal.is_available():
        pytest.skip("Metal unavailable")
    mx.random.seed(10 + bits)
    # Small tile count (N=128, M=64 -> 2 tiles <= _NAX_UNSPLIT_TILES) forces the port path.
    x = mx.random.normal((1, 64, 256)).astype(mx.bfloat16)
    w_f = (mx.random.normal((128, 256)) * 0.05).astype(mx.bfloat16)
    w, scales, biases = mx.quantize(w_f, group_size=64, bits=bits, mode="affine")
    scales, biases = scales.astype(mx.bfloat16), biases.astype(mx.bfloat16)

    got = getattr(fast, f"affine_q{bits}_qmm_t")(x, w, scales, biases, 8, 64)
    ref = mx.quantized_matmul(
        x, w, scales=scales, biases=biases, transpose=True, group_size=64, bits=bits
    )
    mx.eval(got, ref)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert mx.allclose(got, ref, rtol=2e-2, atol=2e-2).item()


def test_zero_ext_affine_q2_qmm_t_runs_and_matches_quantized_matmul(zero_ext):
    if not mx.metal.is_available():
        pytest.skip("Metal unavailable")
    mx.random.seed(22)
    x = mx.random.normal((1, 64, 256)).astype(mx.bfloat16)
    w_f = (mx.random.normal((128, 256)) * 0.05).astype(mx.bfloat16)
    w, scales, biases = mx.quantize(w_f, group_size=64, bits=2, mode="affine")
    scales, biases = scales.astype(mx.bfloat16), biases.astype(mx.bfloat16)

    got = fast.affine_q2_qmm_t(x, w, scales, biases, 8, 64)
    ref = mx.quantized_matmul(
        x, w, scales=scales, biases=biases, transpose=True, group_size=64, bits=2
    )
    mx.eval(got, ref)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert mx.allclose(got, ref, rtol=2e-2, atol=2e-2).item()


@pytest.mark.parametrize("bits", [4, 5, 6, 8])
def test_zero_ext_oq_a8_decode_and_quantize_round_trip(zero_ext, bits):
    if not mx.metal.is_available():
        pytest.skip("Metal unavailable")
    mx.random.seed(30 + bits)
    x = mx.random.normal((1, 16, 256)).astype(mx.bfloat16)
    qa, sa, ra = fast.oq_a8_quantize(x, act_mode=0)
    mx.eval(qa, sa, ra)
    assert qa.shape == (1, 16, 256) and qa.dtype == mx.int8
    assert sa.shape == (16,) and sa.dtype == mx.float32
    assert ra.shape == (1, 16, 4) and ra.dtype == mx.int16

    w_f = (mx.random.normal((64, 256)) * 0.05).astype(mx.bfloat16)
    w, _, _ = mx.quantize(w_f, group_size=64, bits=bits, mode="affine")
    decoded = fast.oq_a8_decode_weights(w, bits, 4)
    mx.eval(decoded)
    assert decoded.shape == (64, 256) and decoded.dtype == mx.int8


@pytest.mark.parametrize("bits", [4, 5, 6, 8])
def test_zero_ext_oq_a8_linear_matches_quantized_matmul(zero_ext, bits):
    if not fast.oq_a8_available():
        pytest.skip("oQ A8 NAX kernels unavailable")
    mx.random.seed(40 + bits)
    x = mx.random.normal((1, 64, 256)).astype(mx.bfloat16)
    w_f = (mx.random.normal((128, 256)) * 0.05).astype(mx.bfloat16)
    w, scales, biases = mx.quantize(w_f, group_size=64, bits=bits, mode="affine")
    scales, biases = scales.astype(mx.bfloat16), biases.astype(mx.bfloat16)
    act_mode = 1 if bits == 8 else 0
    got = fast.oq_a8_linear(x, w, scales, biases, bits, act_mode=act_mode)
    ref = mx.quantized_matmul(
        x, w, scales=scales, biases=biases, transpose=True, group_size=64, bits=bits
    )
    mx.eval(got, ref)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    # Dynamic INT8 activation quantization is within ~2% relative error of BF16 ref.
    rel = float(
        (
            mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).mean()
            / (mx.abs(ref.astype(mx.float32)).mean() + 1e-6)
        ).item()
    )
    assert rel < 0.03


def test_zero_ext_port_validation_errors(zero_ext):
    if not mx.metal.is_available():
        pytest.skip("Metal unavailable")
    x = mx.zeros((1, 16, 64), dtype=mx.bfloat16)
    w = mx.zeros((64, 8), dtype=mx.uint32)
    s = mx.zeros((64, 1), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="unsupported bits"):
        fast._port_affine_qmm_t(3, x, w, s, s)
    with pytest.raises(ValueError, match="Unsupported affine qmm variant"):
        fast._port_affine_qmm_t(4, x, w, s, s, variant=99)
    with pytest.raises(ValueError, match="Q8 has no packed layout"):
        qa, sa, ra = fast.oq_a8_stage_a_natural(x, 0)
        fast._port_oq_a8_qmm_t(qa, sa, ra, mx.zeros((64, 16), dtype=mx.uint32), s, s, 8, 0, 800, packed=True)
    with pytest.raises(ValueError, match="unsupported"):
        fast.oq_a8_decode_weights(w, 3, 1)
    # Default stream (None), DeviceType, Device, and explicit GPU Stream resolve;
    # CPU stream / DeviceType must be refused with ValueError.
    assert getattr(fast._resolve_gpu_stream, "cache_info", None) is None
    assert getattr(fast._affine_qmm_nax_header, "cache_info", None) is not None
    s1 = fast._resolve_gpu_stream(None)
    assert s1 is not None
    s2 = mx.new_stream(mx.gpu)
    with mx.stream(s2):
        assert fast._resolve_gpu_stream(None) == s2
    assert fast._resolve_gpu_stream(mx.gpu) is not None
    assert fast._resolve_gpu_stream(mx.Device(mx.gpu)) is not None
    assert fast._resolve_gpu_stream(mx.default_stream(mx.gpu)) is not None
    assert fast._resolve_gpu_stream(mx.cpu) is None
    assert fast._resolve_gpu_stream(mx.Device(mx.cpu)) is None
    assert fast._resolve_gpu_stream(mx.default_stream(mx.cpu)) is None
    with pytest.raises(ValueError):
        fast._port_affine_qmm_t(4, x, w, s, s, stream=mx.cpu)
    with pytest.raises(ValueError, match="GPU stream"):
        fast._port_oq_a8_quantize(x, stream=mx.cpu)
    with pytest.raises(ValueError, match="GPU stream"):
        fast._port_oq_a8_decode_weights(w, 4, 1, stream=mx.default_stream(mx.cpu))


def test_zero_ext_q4_linear_patch_routes_without_extension(zero_ext):
    if not mx.metal.is_available():
        pytest.skip("Metal unavailable")
    linear = nn.QuantizedLinear.from_linear(
        nn.Linear(256, 128, bias=False), group_size=64, bits=4, mode="affine"
    )
    linear.scales = linear.scales.astype(mx.bfloat16)
    linear.biases = linear.biases.astype(mx.bfloat16)
    x = mx.random.normal((1, 64, 256)).astype(mx.bfloat16)
    assert q4patch._is_supported_affine_linear(linear, x) is True
    got = q4patch._linear_qmm(linear, x, 8)
    ref = linear(x)
    mx.eval(got, ref)
    assert mx.allclose(got, ref, rtol=2e-2, atol=2e-2).item()


def test_zero_ext_moe_weighted_sum_top_ks_and_switch_glu(zero_ext, monkeypatch):
    if not mx.metal.is_available():
        pytest.skip("Metal unavailable")
    from omlx.patches.deepseek_v4.switch_layers import SwitchGLU

    assert fast.has_symbol("moe_weighted_sum") is False
    assert fast.has_kernel("moe_weighted_sum") is True
    assert fast.moe_weighted_sum_top_ks() == (4, 6, 8, 10, 16)

    called = {"port": 0}
    orig_port = fast._port_moe_weighted_sum

    def spy(*a, **kw):
        called["port"] += 1
        return orig_port(*a, **kw)

    monkeypatch.setattr(fast, "_port_moe_weighted_sum", spy)
    mx.random.seed(31)
    glu = SwitchGLU(128, 64, 8)
    glu.set_dtype(mx.bfloat16)
    x = mx.random.normal((1, 16, 128)).astype(mx.bfloat16)
    inds = mx.broadcast_to(mx.arange(8, dtype=mx.uint32), (1, 16, 8))
    scores = mx.softmax(mx.random.normal((1, 16, 8), dtype=mx.float32), axis=-1)
    out = glu(x, inds, scores=scores, weighted_sum=True)
    mx.eval(out)
    assert called["port"] == 1
    assert out.shape == (1, 16, 128)
    assert out.dtype == mx.bfloat16

    monkeypatch.setattr(fast, "has_kernel", lambda name: False)
    assert fast.moe_weighted_sum_top_ks() == ()
