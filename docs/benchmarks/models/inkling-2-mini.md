# Inkling 2 Mini (`Inkling-2-Mini-MLX-8bit`)

[← Back to All Models & Benchmark Index](../README.md)

- **Quantization:** `MLX-8bit` (with MTP speculative decoding)
- **Tuning Status:** Tuned across 16K–256K; untuned long-context decode tail at 512K–1M
- **Output Parity:** Identical greedy text across the entire sweep (`16K`, `64K`, `256K`, `512K`, `1M`)
- **Highlight:** **+13.0%** prefill at 16K and **+12.2%** at 64K, **-11.3% to -43.9%** lower peak `phys_footprint` (saving **30.73 GiB** at 512K)

![Inkling 2 Mini Context Scaling 16K to 1M](../charts/model-inkling-2-mini.svg)

---

## Old vs New Benchmarks (Apple M5 Ultra, 512 GB, macOS 27.2)

### Context Sweep: 16K to 1M (`sweep.sh`, Variable Completion Lengths, Cold Prefill, Greedy, MTP)

| Context | Out (tok) | Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Peak Mem Δ | Text |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **16K** | ~6,515 | Old (Stock + native) | 5,157.8 | 150.00 | 3.18 | 46.64 | 73.4 | 23.84 | baseline | baseline |
| **16K** | ~6,515 | **New (0MLX)** *(pre-tune)* | **5,828.2 (+13.0%)** | 148.65 (-0.9%)* | **2.81** | 46.64 | **73.6** | **21.14** | **-2.70 GiB (-11.3%)** | 11/11 identical |
| **64K** | ~10,136 | Old (Stock + native) | 4,882.2 | 145.00 | 13.42 | 83.32 | 76.1 | 26.82 | baseline | baseline |
| **64K** | ~10,136 | **New (0MLX)** | **5,478.4 (+12.2%)** | **148.53 (+2.4%)** | **11.96** | **80.20** | 75.1 | **22.72** | **-4.10 GiB (-15.3%)** | identical |
| **256K** | ~5,550 | Old (Stock + native) | 3,335.5 | 97.78 | 78.59 | 135.35 | 73.2 | 52.43 | baseline | baseline |
| **256K** | ~5,550 | **New (0MLX)** | **3,489.1 (+4.6%)** | **98.50 (+0.7%)** | **75.13** | **131.47** | 73.2 | **29.62** | **-22.81 GiB (-43.5%)** | identical |
| **512K** | ~16,384 | Old (Stock + native) | 2,289.4 | 106.11 | 229.01 | 383.41 | 71.7 | 69.94 | baseline | baseline |
| **512K** | ~16,384 | **New (0MLX)** | **2,323.6 (+1.5%)** | 105.49 (-0.6%) | **225.63** | **380.94** | 71.7 | **39.21** | **-30.73 GiB (-43.9%)** | identical |
| **1M** | ~2,832 | Old (Stock + native) | 1,402.5 | 45.30 | 735.98 | 798.51 | 76.8 | 55.60 | baseline | baseline |
| **1M** | ~2,832 | **New (0MLX)** | **1,407.2 (+0.3%)** | 44.98 (-0.7%) | **733.49** | **796.46** | **77.3** | **53.36** | **-2.24 GiB (-4.0%)** | identical |

*Provenance: 16K = `omlx@bd4138ad` / `quicksilver@d6715cad` (`25.6 -> 22.7 GB` decimal converted to GiB); 64K & 256K = `omlx@01571cef` / `quicksilver@f5a732c0`; 512K & 1M = `omlx@bd4138ad` / `quicksilver@6093a54a`. All rows compare against stock MLX `0.33.0` + native `_ext` on the same `omlx` commit. Both arms report macOS `/usr/bin/time -l` `peak memory footprint` (`phys_footprint`, bytes `/ 1024^3`). `~` marks completion counts derived from `(wall_s - ttft_s) × decode_tok_s` under `sweep.sh` (`max_tokens=16384`).*

*\*Note: The 16K sweep row above was recorded before Quicksilver's early-step decode scheduling fix; after that fix, 16K decode improved from `-0.9%` to `+1.3%` ahead of stock oMLX + native `_ext`, and 64K/256K sweeps reached `+2.4%` and `+0.7%` decode. At 512K and 1M (without per-regime long-context decode tuning), 0MLX remains faster on prefill (`+1.5%` / `+0.3%`) and uses substantially less peak memory (`-43.9%` / `-4.0%`, due to Quicksilver's `16 GiB` bounded `MemPool` in `src/pool.zig` vs stock MLX's large Metal buffer cache) with slightly slower decode (`-0.6%` / `-0.7%`).*

---

## Run with `qpk`

```bash
qpk install -g github:quicksilver-ai/omlx//packages/omlx
0mlx serve --model-dir ~/models
```

Place `Inkling-2-Mini-MLX-8bit` inside `~/models`.

---

**Other tested models:** [Qwen4 35B A3B](qwen4-35b-a3b.md) · [Qwen 3.8 Flash](qwen38-flash.md) · [NemoChonk Nano 95B](nemochonk-nano-95b.md) · [GLM-5.3 Flash](glm-53-flash.md) · [Muse Glimmer 1.5 30B](muse-glimmer-15-30b.md) · [DeepSeek-V4.1-Flash](deepseek-v41-flash.md)
