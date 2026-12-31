# Qwen4 35B A3B (`Qwen4-35B-A3B-oQ4e-mtp`)

[← Back to All Models & Benchmark Index](../README.md)

- **Quantization:** `oQ4e-mtp` (4-bit with MTP speculative decoding head)
- **Tuning Status:** Tuned — the 16K/1024 A/B below ran on the measured `mlx-0.33.0+quicksilver.1` wheel (`0MLX as installed by qpk`, `quicksilver@a0f39988`, same Mac code as the published `0c16a248` build); the 256K–1M sweeps ran on `quicksilver@f5a732c0` (with the untuned baseline shown below for comparison)
- **Output Parity:** Identical greedy text on `3/3` prompts at 16K (`a748f5ac1d32`, `120abd59f3eb`, `785bd3ce7b2a`) and across `256K`, `512K`, `1M`
- **Highlight:** **+12.4%** prefill (`10,306.0` vs `9,171.5 tok/s`), **+2.4%** decode (`239.15` vs `233.56 tok/s`), **-11.3%** TTFT (`1.72` vs `1.94 s`), **-4.9%** wall time (`6.01` vs `6.32 s`), and **-0.6%** 16K peak memory on the shipped `qpk` install (faster on `3/3` prompts); **-41.8% to -71.0%** lower peak `phys_footprint` at 256K–1M (saving up to **150.78 GiB** at 1M)

![Qwen4 35B A3B Context Scaling 16K to 1M](../charts/model-qwen4-35b-a3b.svg)

---

## Old vs New Benchmarks (Apple M5 Ultra, 512 GB, macOS 27.2)

### 16K / 1024 Interleaved A/B — Shipped Wheel (3 Prompts `A B B A A B`, 1,024 Out, Trust Remote Code OFF)

| Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Text |
|---|---:|---:|---:|---:|---:|---:|---|
| **Stock MLX 0.33.0 with oMLX's native kernels** | 9,171.5 | 233.56 | 1.94 | 6.32 | 76.6 | 37.87 | baseline |
| **0MLX as installed by qpk** | **10,306.0 (+12.4%)** | **239.15 (+2.4%)** | **1.72 (-11.3%)** | **6.01 (-4.9%)** | **76.6** | **37.66 (-0.6%)** | **3/3 identical** |

*Provenance: `omlx@563529f2` (`0MLX as installed by qpk`, clean-HOME zero-Zig/zero-Xcode install running the `mlx-0.33.0+quicksilver.1` `cp312` wheel measured at `quicksilver@a0f39988`, `sha256=52e72ccab08fa71de7c292f16224d94bd6d48a3a7d7c89951e09ec1c17d2b61f`, zero native `_ext`; published `mlx-v0.33.0-qs.1` wheels are built from `quicksilver@0c16a248` with zero changes under `src/mlx_compat/`, `bindings/mlx/`, `src/pool.zig`, or Metal kernels) vs `omlx@563529f2` (`stock MLX 0.33.0 with oMLX's native kernels`). All 6 runs valid (`RUN_CTX=32768`, `OMLX_SPEC=dspark`, `temperature=0`, `seed=1234`); 0MLX is faster on 3/3 prompts for both prefill (`+14.0%`, `+11.6%`, `+11.6%`) and decode (`+2.7%`, `+2.5%`, `+2.0%`). Both arms report macOS `/usr/bin/time -l` `peak memory footprint` (`phys_footprint`, bytes `/ 1024^3`).*

### 16K / 1024 Coding Workload — Untuned Baseline (3 Prompts `A B B A A B`, 1,024 Out)

| Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Text |
|---|---:|---:|---:|---:|---:|---:|---|
| Old (`oMLX 0.8.5` + stock Apple MLX `0.33.0`) | 9,031.0 | 225.10 | 1.97 | 6.51 | 78.3 | 37.44 | baseline |
| New (`oMLX 0.8.5` on Quicksilver — **untuned baseline**) | **9,447.2 (+4.6%)** | 202.66 (-10.0%) | **1.88** | 6.93 | 78.3 | **36.88 (-1.5%)** | **3/3 identical** |

*Provenance: `oMLX 0.8.5` / `quicksilver@1f44e4dab` vs stock MLX `0.33.0` (`40.2 -> 39.6 GB` decimal `/usr/bin/time -l` `peak memory footprint` converted to GiB).*

### Long-Context Sweep (64K – 1M, Cold Prefill, Greedy, MTP, Single Run per Point)

| Context | Out (tok) | Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Peak Mem Δ | Text |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **64K** | 2,295 | Old (Stock + native) | 10,521.3 | 232.47 | 6.23 | 16.10 | 85.3 | 40.79 | baseline | baseline |
| **64K** | 2,295 | **New (0MLX 0.8.10)** | **11,226.7 (+6.7%)** | **251.21 (+8.1%)** | **5.84** | **14.97** | **85.3** | **38.76** | **-2.03 GiB (-5.0%)** | identical |
| **256K** | 3,322 | Old (Stock + native) | 10,267.0 | 146.43 | 25.53 | 48.22 | 82.6 | 76.00 | baseline | baseline |
| **256K** | 3,322 | **New (0MLX)** | **10,433.5 (+1.6%)** | **161.14 (+10.0%)** | **25.13** | **45.74** | 81.9 | **44.24** | **-31.76 GiB (-41.8%)** | identical |
| **512K** | 2,976 | Old (Stock + native) | 9,098.8 | 118.36 | 57.62 | 82.76 | 86.3 | 180.49 | baseline | baseline |
| **512K** | 2,976 | **New (0MLX)** | **9,235.2 (+1.5%)** | **129.80 (+9.7%)** | **56.77** | **79.69** | 83.1 | **52.43** | **-128.06 GiB (-71.0%)** | identical |
| **1M** | 2,927 | Old (Stock + native) | 7,180.6 | 84.81 | 143.75 | 178.25 | 85.9 | 219.51 | baseline | baseline |
| **1M** | 2,927 | **New (0MLX)** | **7,347.3 (+2.3%)** | **90.42 (+6.6%)** | **140.49** | **172.85** | 86.0 | **68.73** | **-150.78 GiB (-68.7%)** | identical |

*Provenance: 64K ran on `omlx@fb1a46d6` (`0.8.10`) / the same wheel as the 16K A/B above (`sha256=52e72ccab08fa71de7c292f16224d94bd6d48a3a7d7c89951e09ec1c17d2b61f`) vs `omlx@fb1a46d6` + native `_ext` + stock MLX `0.33.0`; 256K–1M ran on `omlx@01571cef` / `quicksilver@f5a732c0` vs `omlx@01571cef` + native + stock MLX `0.33.0`. Both arms report macOS `/usr/bin/time -l` `peak memory footprint` (`phys_footprint`, bytes `/ 1024^3`).*

---

## Untuned Baseline vs Tuned Decode & Why Peak Memory Drops

1. **Untuned baseline (`16K*`):** Before Quicksilver's decode-order tuning, 0MLX was already **+4.6% faster on prefill** (`9,447.2` vs `9,031.0 tok/s`) and **-1.5% lower peak memory** (`36.88` vs `37.44 GiB`), while decode was **-10.0% slower** (`202.66` vs `225.10 tok/s`, `+6.4%` wall time) with `3/3` identical text.
2. **Shipped `qpk` wheel (`16K`) & tuned sweeps (`256K–1M`):** On the measured `mlx-0.33.0+quicksilver.1` wheel (`a0f39988`, same Mac code as the published `0c16a248` build), `0MLX as installed by qpk` leads `stock MLX 0.33.0 with oMLX's native kernels` by **+12.4% prefill** and **+2.4% decode** (`3/3` prompts, `3/3` identical text), and leads by `+1.5%` to `+2.3%` prefill and `+6.6%` to `+10.0%` decode at 256K–1M.
3. **Why Old peak `phys_footprint` grows `76.00 → 180.49 → 219.51 GiB` while New stays `44.24 → 52.43 → 68.73 GiB`:** On a 512 GB Mac Studio, stock Apple MLX `0.33.0`'s Metal buffer cache retains freed prefill/KV-growth buffers up to a large default cache limit unless `mx.clear_cache()` runs. Quicksilver's `MemPool` (`src/pool.zig`, shipped in wheel commit `a0f39988`) caps pooled slabs at `DEFAULT_MAX_POOL_BYTES = 16 GiB` (with `UNPOOLED_TRIM_FLOOR_BYTES = 4 GiB` for `>1 GiB` buffers and immediate `MTLResidencySet` eviction + release on final hold drop).

---

## Run with `qpk`

```bash
qpk add -g github:quicksilver-ai/omlx//packages/omlx@^0.8.10
0mlx serve --model-dir ~/models
```

Place `Qwen4-35B-A3B-oQ4e-mtp` (or `Qwen4-35B-A3B-oQ2e-mtp`) inside `~/models`. 0MLX pins both CRLF and LF Qwen4 tokenizer file hashes so models load cleanly with Trust Remote Code OFF.

---

**Other tested models:** [Qwen 3.8 Flash](qwen38-flash.md) · [NemoChonk Nano 95B](nemochonk-nano-95b.md) · [GLM-5.3 Flash](glm-53-flash.md) · [Inkling 2 Mini](inkling-2-mini.md) · [Muse Glimmer 1.5 30B](muse-glimmer-15-30b.md) · [DeepSeek-V4.1-Flash](deepseek-v41-flash.md)
