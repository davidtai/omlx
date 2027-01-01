# Qwen 3.8 Flash (`Qwen3.8-Flash-Next-oQ4e-mtp`)

[← Back to All Models & Benchmark Index](../README.md)

- **Quantization:** `oQ4e-mtp` (4-bit with MTP speculative decoding head)
- **Tuning Status:** Tuned
- **Output Parity:** `3/3` identical greedy text on the 16K/1024 coding workload
- **Highlight:** **+16.6%** faster prefill (`5,385.7` vs `4,617.0 tok/s`), **+2.2%** faster decode (`131.09` vs `128.31 tok/s`), **-0.55 s** TTFT, slightly lower peak `phys_footprint` (`-0.19 GiB`)

---

## Old vs New Benchmarks (Apple M5 Ultra, 512 GB, macOS 27.2)

### 16K / 1024 Coding Workload (Cold Prefill, Greedy, MTP, 3 Prompts `A B B A A B`, 1,024 Out)

| Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Text |
|---|---:|---:|---:|---:|---:|---:|---|
| Old (Stock oMLX + Apple MLX 0.33.0 + native `_ext`) | 4,617.0 | 128.31 | 3.85 | 11.84 | 69.8 | 107.86 | baseline |
| **New (0MLX on Quicksilver, zero native `_ext`)** | **5,385.7 (+16.6%)** | **131.09 (+2.2%)** | **3.30 (-14.3%)** | **11.12 (-6.1%)** | 69.7 | **107.67 (-0.2%)** | **3/3 identical** |

*Provenance: `omlx@bd4138ad` / `quicksilver@c7bf6b3b` vs `omlx@bd4138ad` + native + stock MLX `0.33.0`. Peak memory is macOS `/usr/bin/time -l` `peak memory footprint` (`phys_footprint`, bytes `/ 1024^3`) in both arms.*

### Long-Context Sweeps (64K & 128K, `max_position_embeddings = 262,144`, Cold Prefill, Greedy, MTP)

| Context | Out (tok) | Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Peak Mem Δ | Text |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **64K** | 13,657 | Old (Stock + native) | 5,582.0 | 121.54 | 11.75 | 124.12 | 75.9 | 110.30 | baseline | baseline |
| **64K** | 13,657 | **New (0MLX 0.8.10)** | **5,891.6 (+5.5%)** | **124.38 (+2.3%)** | **11.13** | **120.93** | 75.2 | **109.12** | **-1.18 GiB (-1.1%)** | **identical** |
| **128K** | 9,234 | Old (Stock + native) | 5,734.3 | 105.48 | 22.86 | 110.40 | 76.1 | 117.63 | baseline | baseline |
| **128K** | 9,234 | **New (0MLX 0.8.10)** | **5,894.1 (+2.8%)** | 103.50 (-1.9%) | **22.24** | 111.46 | 75.6 | **111.49** | **-6.14 GiB (-5.2%)** | **identical** |

*Provenance: `omlx@fb1a46d6` (`0.8.10`) / `mlx-0.33.0+quicksilver.1` `cp312` wheel (`quicksilver@a0f39988`, `sha256=52e72ccab08fa71de7c292f16224d94bd6d48a3a7d7c89951e09ec1c17d2b61f`) vs `omlx@fb1a46d6` + native `_ext` + stock MLX `0.33.0`.*

---

## Indexed Comparison (Old = 100)

| Metric | Old (Stock + native) | New (0MLX) | Indexed (Old = 100) |
|---|---:|---:|---:|
| Prefill throughput | 4,617.0 tok/s | 5,385.7 tok/s | **116.6** (+16.6%) |
| Decode throughput | 128.31 tok/s | 131.09 tok/s | **102.2** (+2.2%) |
| Peak memory (lower better) | 107.86 GiB | 107.67 GiB | **99.8** (-0.2%) |
| Wall time (lower better) | 11.84 s | 11.12 s | **93.9** (-6.1%) |

---

## Run with `qpk`

```bash
qpk add -g github:quicksilver-ai/omlx//packages/omlx@^0.8.11
0mlx serve --model-dir ~/models
```

Place `Qwen3.8-Flash-Next-oQ4e-mtp` inside `~/models`.

---

**Other tested models:** [Qwen4 35B A3B](qwen4-35b-a3b.md) · [NemoChonk Nano 95B](nemochonk-nano-95b.md) · [GLM-5.3 Flash](glm-53-flash.md) · [Inkling 2 Mini](inkling-2-mini.md) · [Muse Glimmer 1.5 30B](muse-glimmer-15-30b.md) · [DeepSeek-V4.1-Flash](deepseek-v41-flash.md)
