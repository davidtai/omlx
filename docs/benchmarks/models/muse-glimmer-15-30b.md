# Muse Glimmer 1.5 30B (`Muse-Glimmer-1.5-30B-oQ4e`)

[← Back to All Models & Benchmark Index](../README.md)

- **Quantization:** `oQ4e` (4-bit, speculative decoding off)
- **Tuning Status:** **Untuned** (drop-in out-of-the-box Quicksilver compatibility layer)
- **Output Parity:** `3/3` identical greedy text at 16K and identical greedy text at 256K, with zero kernel fallback warnings
- **Highlight:** Clear example of **untuned out-of-the-box behavior** — faster prefill at 16K (`+0.5%`), **-2.5% to -18.0% lower peak memory** (`-5.31 GiB` at 256K), and near-parity / slightly slower 16K decode (`-0.4%`)

---

## Old vs New Benchmarks (Apple M5 Ultra, 512 GB, macOS 27.2)

### 16K / 1024 Coding Workload & 256K Sweep (Cold Prefill, Greedy, Spec Off)

| Context | Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Peak Mem Δ | Text |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **16K** | Old (Stock oMLX + native `_ext`) | 2,109.6 | 47.57 | 7.92 | 29.43 | - | 23.60 | baseline | baseline |
| **16K** | **New (0MLX, untuned)** | **2,121.2 (+0.5%)** | 47.39 (-0.4%) | **7.88** | 29.47 | - | **23.00** | **-0.60 GiB (-2.5%)** | **3/3 identical** |
| **256K** | Old (Stock oMLX + native `_ext`) | 1,472.0 | 36.42 | 164.62 | 298.21 | - | 29.52 | baseline | baseline |
| **256K** | **New (0MLX, untuned)** | 1,454.8 (-1.2%) | **36.62 (+0.5%)** | 166.56 | 299.44 | - | **24.21** | **-5.31 GiB (-18.0%)** | **identical** |

---

## Why This Matters for Untuned Models

Muse Glimmer 1.5 30B runs on 0MLX via Quicksilver's drop-in `mlx` compatibility runtime and ported `mx.fast.metal_kernel` operators with **no per-model custom tuning** and **no native C++/Xcode `_ext` build**:

- At 16K, prefill is slightly faster (`+0.5%`), peak memory is lower (`-2.5%`), and decode is `-0.4%` (`47.39` vs `47.57 tok/s`).
- At 256K, peak memory drops by **18.0%** (`24.21` vs `29.52 GiB`), decode is `+0.5%`, and prefill is within `-1.2%` (`1,454.8` vs `1,472.0 tok/s`) with identical greedy text.

---

## Run with `qpk`

```bash
qpk install -g github:quicksilver-ai/omlx//packages/omlx
0mlx serve --model-dir ~/models
```

Place `Muse-Glimmer-1.5-30B-oQ4e` inside `~/models`.

---

**Other tested models:** [Qwen4 35B A3B](qwen4-35b-a3b.md) · [Qwen 3.8 Flash](qwen38-flash.md) · [NemoChonk Nano 95B](nemochonk-nano-95b.md) · [GLM-5.3 Flash](glm-53-flash.md) · [Inkling 2 Mini](inkling-2-mini.md) · [DeepSeek-V4.1-Flash](deepseek-v41-flash.md)
