# NemoChonk Nano 95B A7B (`NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`)

[← Back to All Models & Benchmark Index](../README.md)

- **Quantization:** `oQ4e-mtp` (4-bit with MTP speculative decoding head)
- **Tuning Status:** Tuned
- **Output Parity:** End-to-end text parity is not claimed under adaptive `dspark` (see speculative depth note below)
- **Highlight:** **+13.1%** faster prefill (`5,101` vs `4,511 tok/s`), **+3.6%** faster decode (`135.4` vs `130.7 tok/s`), and **-1.2 GiB (-2.0%)** lower peak `phys_footprint` (`58.4` vs `59.6 GiB`)

---

## Old vs New Benchmarks (Apple M5 Ultra, 512 GB, macOS 27.2)

### 16K / 1024 Coding Workload (Cold Prefill, Greedy, MTP, 6/6 Valid Runs, 1,024 Out)

| Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Old (Stock oMLX + Apple MLX 0.33.0 + native `_ext`) | 4,511 | 130.7 | n/r | n/r | n/r | 59.6 | `2.19 tok/rnd` under adaptive `dspark` |
| **New (0MLX on Quicksilver, zero native `_ext`)** | **5,101 (+13.1%)** | **135.4 (+3.6%)** | n/r | n/r | n/r | **58.4 (-2.0%)** | `2.00 tok/rnd` under adaptive `dspark` |

*Provenance: `omlx@ec591097` / `quicksilver@f5a732c0` vs `omlx@ec591097` + native + stock MLX `0.33.0`. Peak memory is macOS `/usr/bin/time -l` `peak memory footprint` (`phys_footprint`, bytes `/ 1024^3`) in both arms. `n/r` indicates fields omitted from the summary line; tokens per round (`2.00` vs `2.19 tok/rnd`) is reported in Notes rather than the hit-rate column.*

### Long-Context Sweeps (64K & 256K, Cold Prefill, Greedy, MTP)

| Context | Out (tok) | Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Peak Mem Δ | Text |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **64K** | 5,678 | Old (Stock + native) | 4,978.7 | 150.62 | 12.35 | 50.04 | 72.9 | 60.33 | baseline | baseline |
| **64K** | 4,826 | **New (0MLX 0.8.10)** | **5,336.7 (+7.2%)** | 148.75 (-1.2%) | **11.52** | 43.96 | **73.3** | **58.26** | **-2.07 GiB (-3.4%)** | diverged *(near-tie `value`/`item` ~tok 149; wall times not comparable: 852 fewer tokens)* |
| **256K** | 168 | Old (Stock + native) | 4,684.8 | 297.08 | 52.68 | 53.24 | 96.6 | 62.71 | baseline | baseline |
| **256K** | 168 | **New (0MLX 0.8.10)** | **4,884.5 (+4.3%)** | 286.63 (-3.5%) | **50.53** | **51.11** | **96.6** | **60.43** | **-2.28 GiB (-3.6%)** | **identical** |

*Provenance: `omlx@fb1a46d6` (`0.8.10`) / `mlx-0.33.0+quicksilver.1` `cp312` wheel (`quicksilver@a0f39988`, `sha256=52e72ccab08fa71de7c292f16224d94bd6d48a3a7d7c89951e09ec1c17d2b61f`) vs `omlx@fb1a46d6` + native `_ext` + stock MLX `0.33.0`.*

---

## Speculative Depth Note

When adaptive `dspark` speculative decoding is enabled (`depth_fixed=False`), oMLX's `_DepthController` adjusts draft depth dynamically based on wall-clock cycle latency (`time.monotonic()`). Because multi-row verify blocks can differ slightly from single-token decode steps even on stock Apple MLX, wall-clock timing differences can pick a different draft depth sequence (`2.00` vs `2.19 tok/rnd`) and change greedy tie-breaks. Therefore end-to-end text parity is not claimed for this adaptive `dspark` run.

---

## Run with `qpk`

```bash
qpk add -g github:quicksilver-ai/omlx//packages/omlx@^0.8.10
0mlx serve --model-dir ~/models
```

Place `NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` inside `~/models`.

---

**Other tested models:** [Qwen4 35B A3B](qwen4-35b-a3b.md) · [Qwen 3.8 Flash](qwen38-flash.md) · [GLM-5.3 Flash](glm-53-flash.md) · [Inkling 2 Mini](inkling-2-mini.md) · [Muse Glimmer 1.5 30B](muse-glimmer-15-30b.md) · [DeepSeek-V4.1-Flash](deepseek-v41-flash.md)
