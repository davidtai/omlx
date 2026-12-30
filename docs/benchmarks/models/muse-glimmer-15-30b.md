# Muse Glimmer 1.5 30B (`Muse-Glimmer-1.5-30B-oQ4e`)

[← Back to All Models & Benchmark Index](../README.md)

- **Quantization:** `oQ4e` (4-bit, speculative decoding off)
- **Tuning Status:** **Untuned** (drop-in out-of-the-box Quicksilver compatibility layer)
- **Output Parity:** Identical greedy text at 256K, with zero kernel fallback warnings
- **Highlight:** Clear example of **untuned out-of-the-box behavior** — **-18.0% lower peak `phys_footprint`** (`-5.31 GiB` at 256K) and `+0.5%` decode, with slightly slower 256K prefill (`-1.2%`)

---

## Old vs New Benchmarks (Apple M5 Ultra, 512 GB, macOS 27.2)

### 256K Context Sweep (Single Run, 4,867 Out, Cold Prefill, Greedy)

| Context | Out (tok) | Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Peak Mem Δ | Text |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **256K** | 4,867 | Old (Stock oMLX + native `_ext`) | 1,472.0 | 36.42 | 164.62 | 298.21 | - | 29.52 | baseline | baseline |
| **256K** | 4,867 | **New (0MLX, untuned)** | 1,454.8 (-1.2%) | **36.62 (+0.5%)** | 166.56 | 299.44 | - | **24.21** | **-5.31 GiB (-18.0%)** | **identical** |

*Provenance: `omlx@01571cef` / `quicksilver@f5a732c0` vs `omlx@01571cef` + native + stock MLX `0.33.0`. Both arms report macOS `/usr/bin/time -l` `peak memory footprint` (`phys_footprint`, bytes `/ 1024^3`).*

---

## Why This Matters for Untuned Models

Muse Glimmer 1.5 30B runs on 0MLX via Quicksilver's drop-in `mlx` compatibility runtime and ported `mx.fast.metal_kernel` operators with **no per-model custom tuning** and **no native C++/Xcode `_ext` build**:

- At 256K (same `omlx@01571cef` commit in both arms), peak memory drops by **18.0%** (`24.21` vs `29.52 GiB`), decode is `+0.5%` (`36.62` vs `36.42 tok/s`), and prefill is `-1.2%` (`1,454.8` vs `1,472.0 tok/s`) with identical greedy text.

---

## Run with `qpk`

```bash
qpk add -g github:quicksilver-ai/omlx//packages/omlx@^0.8.10
0mlx serve --model-dir ~/models
```

Place `Muse-Glimmer-1.5-30B-oQ4e` inside `~/models`.

---

**Other tested models:** [Qwen4 35B A3B](qwen4-35b-a3b.md) · [Qwen 3.8 Flash](qwen38-flash.md) · [NemoChonk Nano 95B](nemochonk-nano-95b.md) · [GLM-5.3 Flash](glm-53-flash.md) · [Inkling 2 Mini](inkling-2-mini.md) · [DeepSeek-V4.1-Flash](deepseek-v41-flash.md)
