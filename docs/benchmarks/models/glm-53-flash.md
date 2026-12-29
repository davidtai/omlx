# GLM-5.3 Flash (`GLM-5.3-Flash-oQ2.5e-mtp`)

[← Back to All Models & Benchmark Index](../README.md)

- **Quantization:** `oQ2.5e-mtp` (2.5-bit with MTP / `dspark` speculative decoding)
- **Tuning Status:** Tuned
- **Output Parity:** `3/3` bit-identical greedy text against stock oMLX + native `_ext` with speculative drafting off (`OMLX_SPEC=off`), plus `4/4` unit parity tests including 17.7K chunked prefill + 32 greedy decode tokens
- **Highlight:** **+6.3%** faster prefill (`spec off`) / **+7.5%** faster prefill (`dspark`), **+0.2%** decode (`spec off`, at least as fast on every prompt), `+0.4%` to `+0.5%` higher peak memory (`+0.52` to `+0.58 GiB`)

---

## Old vs New Benchmarks (Apple M5 Ultra, 512 GB, macOS 27.2)

### 16K / 1024 Coding Workload — Repeatable Parity Arm (`OMLX_SPEC=off`, Cold Prefill, Greedy, 1,024 Out)

| Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Text |
|---|---:|---:|---:|---:|---:|---:|---|
| Old (Stock oMLX + Apple MLX 0.33.0 + native `_ext`) | 1,938.8 | 54.27 | 8.49 | 27.34 | - | 119.16 | baseline |
| **New (0MLX on Quicksilver, zero native `_ext`)** | **2,060.9 (+6.3%)** | **54.37 (+0.2%)** | **7.99 (-5.9%)** | **26.80 (-2.0%)** | - | 119.74 (+0.5%) | **3/3 identical** |

### 16K / 1024 Coding Workload — Adaptive `dspark` MTP Arm (Cold Prefill, Greedy, 1,024 Out)

| Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Text |
|---|---:|---:|---:|---:|---:|---:|---|
| Old (Stock oMLX + Apple MLX 0.33.0 + native `_ext`) | 1,905.8 | 79.30 | 8.64 | 21.55 | 74.2 | 123.22 | baseline |
| **New (0MLX on Quicksilver, zero native `_ext`)** | **2,048.1 (+7.5%)** | 83.88 *(n/c)* | **8.04 (-6.9%)** | **20.25 (-6.0%)** | **75.1** | 123.74 (+0.4%) | n/a *(non-repeatable on stock too)* |

### Baseline Repeatability Control (`dspark`, Stock vs Identical Stock, 1,024 Out)

| Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Text |
|---|---:|---:|---:|---:|---:|---:|---|
| Stock A (Apple MLX 0.33.0 + native `_ext`) | 1,906.6 | 81.85 | 8.63 | 21.14 | 75.1 | 123.23 | baseline |
| Stock B (identical build, fresh restart) | 1,907.3 | 80.41 | 8.63 | 21.38 | 75.4 | 123.21 | **0/3 identical** |

*Provenance: `omlx@8d8a2149` / `quicksilver@d6715cad` vs `omlx@8d8a2149` + native + stock MLX `0.33.0` across all three tables. Peak memory is macOS `/usr/bin/time -l` `peak memory footprint` (`phys_footprint`, bytes `/ 1024^3`) in both arms.*

> **Why `dspark` decode is marked `n/c` (not claimed):** On Apple M5 NAX hardware, upstream oMLX disables exact single-row verify (`_omlx_mtp_row_exact_verify`) because multi-row verify blocks use different matrix kernels than `M=1` steps, while `dspark`'s depth controller adapts draft depth from wall-clock `time.monotonic()` cycle latency. Even two runs of the **identical** stock oMLX build differ in greedy text (`0/3` match) and vary up to `4.6%` per prompt. With drafting disabled (`OMLX_SPEC=off`), 0MLX matches stock oMLX `3/3` bit-identically with `+6.3%` prefill and `+0.2%` decode.

---

## Run with `qpk`

```bash
qpk install -g github:quicksilver-ai/omlx//packages/omlx
0mlx serve --model-dir ~/models
```

Place `GLM-5.3-Flash-oQ2.5e-mtp` inside `~/models`.

---

**Other tested models:** [Qwen4 35B A3B](qwen4-35b-a3b.md) · [Qwen 3.8 Flash](qwen38-flash.md) · [NemoChonk Nano 95B](nemochonk-nano-95b.md) · [Inkling 2 Mini](inkling-2-mini.md) · [Muse Glimmer 1.5 30B](muse-glimmer-15-30b.md) · [DeepSeek-V4.1-Flash](deepseek-v41-flash.md)
