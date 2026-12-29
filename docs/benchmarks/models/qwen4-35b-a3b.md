# Qwen4 35B A3B (`Qwen4-35B-A3B-oQ4e-mtp`)

[← Back to All Models & Benchmark Index](../README.md)

- **Quantization:** `oQ4e-mtp` (4-bit with MTP speculative decoding head)
- **Tuning Status:** Tuned (with untuned baseline shown below for comparison)
- **Output Parity:** Identical greedy text across all tested lengths (`16K`, `256K`, `512K`, `1M`)
- **Highlight:** **+14.6%** prefill, **+7.0%** decode at 16K; **-41.8% to -71.0%** peak memory at 256K–1M (saving up to **150.78 GiB** at 1M)

![Qwen4 35B A3B Context Scaling 16K to 1M](../charts/model-qwen4-35b-a3b.svg)

---

## Old vs New Benchmarks (Apple M5 Ultra, 512 GB, macOS 27.2)

### 16K / 1024 Coding Workload (Cold Prefill, Greedy, MTP)

| Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Text |
|---|---:|---:|---:|---:|---:|---:|---|
| Old (Stock oMLX + Apple MLX 0.33.0 + native `_ext`) | 9,031.0 | 225.10 | 1.97 | 6.51 | 78.3 | 37.44 | baseline |
| New (0MLX on Quicksilver — **untuned baseline**) | 9,447.2 (+4.6%) | 202.66 (-10.0%) | 1.88 | 6.93 | 78.3 | 36.88 (-1.5%) | 3/3 identical |
| **New (0MLX on Quicksilver — tuned)** | **10,346.0 (+14.6%)** | **240.75 (+7.0%)** | — | **5.97** | — | — | 3/3 identical |

### Long-Context Sweep (256K – 1M, Cold Prefill, Greedy, MTP)

| Context | Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Peak Mem Δ | Text |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **256K** | Old (Stock + native) | 10,267.0 | 146.43 | 25.53 | 48.22 | 82.6 | 76.00 | baseline | baseline |
| **256K** | **New (0MLX)** | **10,433.5 (+1.6%)** | **161.14 (+10.0%)** | **25.13** | **45.74** | 81.9 | **44.24** | **-31.76 GiB (-41.8%)** | identical |
| **512K** | Old (Stock + native) | 9,098.8 | 118.36 | 57.62 | 82.76 | 86.3 | 180.49 | baseline | baseline |
| **512K** | **New (0MLX)** | **9,235.2 (+1.5%)** | **129.80 (+9.7%)** | **56.77** | **79.69** | 83.1 | **52.43** | **-128.06 GiB (-71.0%)** | identical |
| **1M** | Old (Stock + native) | 7,180.6 | 84.81 | 143.75 | 178.25 | 85.9 | 219.51 | baseline | baseline |
| **1M** | **New (0MLX)** | **7,347.3 (+2.3%)** | **90.42 (+6.6%)** | **140.49** | **172.85** | 86.0 | **68.73** | **-150.78 GiB (-68.7%)** | identical |

---

## Untuned Baseline vs Tuned Decode

Qwen4 35B A3B is the clearest illustration of how models behave on Quicksilver before vs after targeted decode tuning:

1. **Before decode-order tuning (untuned baseline):** Prefill was already **+4.6% faster** (`9,447.2` vs `9,031.0 tok/s`) and peak memory was **-1.5% lower** (`36.88` vs `37.44 GiB`), while decode was **-10.0% slower** (`202.66` vs `225.10 tok/s`) due to command/work-order scheduling overhead on small decode steps.
2. **After Quicksilver decode-order and long-context memory tuning:** Prefill climbed to **+14.6%** at 16K, decode flipped to **+7.0% to +10.0% faster** across 16K–512K, and long-context peak memory dropped by **41.8% to 71.0%** (`219.51 -> 68.73 GiB` at 1M) with bit-identical greedy text.

---

## Run with `qpk`

```bash
qpk install -g github:quicksilver-ai/omlx//packages/omlx
0mlx serve --model-dir ~/models
```

Place `Qwen4-35B-A3B-oQ4e-mtp` (or `Qwen4-35B-A3B-oQ2e-mtp`) inside `~/models`. 0MLX pins both CRLF and LF Qwen4 tokenizer file hashes so models load cleanly with Trust Remote Code OFF.

---

**Other tested models:** [Qwen 3.8 Flash](qwen38-flash.md) · [NemoChonk Nano 95B](nemochonk-nano-95b.md) · [GLM-5.3 Flash](glm-53-flash.md) · [Inkling 2 Mini](inkling-2-mini.md) · [Muse Glimmer 1.5 30B](muse-glimmer-15-30b.md) · [DeepSeek-V4.1-Flash](deepseek-v41-flash.md)
