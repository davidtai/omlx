# 0MLX Benchmarks & Tested Models

Measured comparisons on **Apple M5 Ultra (512 GB unified memory, macOS 27.2)** comparing:

- **Old:** Stock [oMLX](https://github.com/jundot/omlx) + Apple MLX `0.33.0` + compiled native C++/Metal `_ext` extensions
- **New:** **0MLX (`quicksilver-ai/omlx`)** on Quicksilver's `libquicksilver.dylib` drop-in `mlx` runtime, with **zero native `_ext` C++ builds** (all custom kernels ported to `mx.fast.metal_kernel`)

> [!IMPORTANT]
> **What to expect on models with vs without per-model tuning (and where 0MLX is slower):**
> On tuned models with the shipped `mlx-0.33.0+quicksilver.1` wheel (for example [Qwen4 35B A3B](models/qwen4-35b-a3b.md) as installed by `qpk`: **+12.4%** prefill, **+2.4%** decode, **-0.6%** 16K peak memory, `3/3` identical text, faster on every prompt), 0MLX beats stock MLX `0.33.0` with oMLX's native kernels on both prefill and decode at 16K. At longer contexts some tuned models decode slower (listed below). Models running out of the box on 0MLX / Quicksilver **without** per-model decode tuning are typically **faster on prefill** and **use less memory** (especially at long context, where Quicksilver's `16 GiB` bounded `MemPool` keeps OS `phys_footprint` far below stock Apple MLX's large default Metal buffer cache), with **slightly slower decode** (`0.6%` to `10.0%` slower in the untuned measurements below before decode-order or kernel tuning).
>
> **Measured cases where 0MLX is slower (or uses slightly more memory) than stock MLX 0.33.0 with oMLX's native kernels:**
> - **Untuned decode:** [Qwen4 35B A3B](models/qwen4-35b-a3b.md#untuned-baseline-vs-tuned-decode--why-peak-memory-drops) before decode-order tuning (`-10.0%` decode, `202.66` vs `225.10 tok/s`, `+6.4%` wall time; flipped to `+2.4%` at 16K, `+8.1%` at 64K, and `+6.6%`–`+10.0%` at 256K–1M on the shipped `qpk` wheel), [Inkling 2 Mini](models/inkling-2-mini.md) at 16K pre-tuning (`-0.9%`) and at 512K/1M (`-0.6%` / `-0.7%` decode), and [NemoChonk Nano 95B](models/nemochonk-nano-95b.md) at 64K/256K (`-1.2%` / `-3.5%` decode while speeding up prefill `+7.2%` / `+4.3%` and lowering peak memory `-3.4%` / `-3.6%`).
> - **Qwen 3.8 Flash at 128K (tuned):** `-1.9%` decode and `+1.0%` wall time (single run), while prefill is `+2.8%` faster and peak memory `-5.2%` lower.
> - **Muse Glimmer 1.5 30B (untuned):** `-3.5%` / `-0.6%` / `-1.2%` prefill and `-0.4%` / `-0.5%` decode at 16K/64K (improving `+0.5%` decode at 256K), while lowering peak memory `-3.3%` / `-4.5%` / `-18.0%` with identical text at all three contexts.
> - **DeepSeek-V4.1-Flash pre-PR #4 16K prefill:** `-9.1%` slower prefill (`2,083` vs `2,291 tok/s`) prior to merging the zero-ext `packed_sparse_attention` Metal port; post-PR #4 on `0mlx 0.8.10` speed is **not decided**: a new 16K A/B was run, but every second run was about half as fast in both arms on a nearly full machine, so it is not used, and the 64K/256K rows below are single runs under the same conditions (identical text).
> - **GLM-5.3 Flash long-context & memory:** `+0.4%` to `+0.9%` peak memory across 16K–256K (`+0.52` to `+1.09 GiB`), and `-2.7%` / `-3.3%` prefill (`-2.3%` decode at 256K) on 64K/256K `spec off`.

---

## Install & Run via `qpk`

```bash
# 1. Install qpk 0.7.0 or newer (if not already installed)
brew install quicksilver-ai/tap/qpk

# 2. Install 0MLX (provisions hash-pinned Python dependencies + prebuilt Quicksilver MLX wheel)
qpk add -g github:quicksilver-ai/omlx//packages/omlx@^0.8.10

# 3. Serve any supported model directory on Quicksilver (libquicksilver.dylib)
0mlx serve --model-dir ~/models
```

Requires **qpk 0.7.0+**, Apple Silicon on **macOS 27.2+**, and Python 3.11–3.13. 0MLX **fails closed** if stock Apple MLX or `mlx-metal` is detected instead of Quicksilver (`+quicksilver`) unless you explicitly pass `--allow-stock-mlx` or set `ZEROMLX_ALLOW_STOCK_MLX=1` (on macOS older than 27.2, that opt-in only applies to a user-installed stock Apple MLX, not the shipped Quicksilver wheel).

---

## 16K Indexed Overview (Old = 100, Same-Context Pairs Only)

Every row below compares Old and New at the **same 16K context length** (no cross-context mixing).

![Old vs New 16K Indexed Comparison (Stock oMLX = 100)](charts/overview-indexed-delta.svg)

| Model | Workload | Tuning Status | Text Parity | Prefill Index (Old=100) | Decode Index (Old=100) | 16K Peak Mem Index (Old=100, lower better) |
|---|---|---|---|---:|---:|---:|
| [**Qwen4 35B A3B** *(qpk wheel)*](models/qwen4-35b-a3b.md) | 16K / 1024 (interleaved 3-prompt A/B) | Tuned (shipped `0.33.0+quicksilver.1`) | 3/3 identical | **112.4** (+12.4%) | **102.4** (+2.4%) | **99.4** (-0.6%) |
| [**Qwen4 35B A3B** *(untuned)*](models/qwen4-35b-a3b.md#untuned-baseline-vs-tuned-decode--why-peak-memory-drops) | 16K / 1024 (interleaved 3-prompt A/B) | Untuned baseline | 3/3 identical | **104.6** (+4.6%) | 90.0 (-10.0%) | **98.5** (-1.5%) |
| [**Qwen 3.8 Flash**](models/qwen38-flash.md) | 16K / 1024 (interleaved 3-prompt A/B) | Tuned | 3/3 identical | **116.6** (+16.6%) | **102.2** (+2.2%) | **99.8** (-0.2%) |
| [**NemoChonk Nano 95B A7B**](models/nemochonk-nano-95b.md) | 16K / 1024 (interleaved 3-prompt A/B) | Tuned | Not claimed *(adaptive `dspark`)* | **113.1** (+13.1%) | **103.6** (+3.6%) | **98.0** (-2.0%) |
| [**GLM-5.3 Flash**](models/glm-53-flash.md) *(spec off)* | 16K / 1024 (interleaved 3-prompt A/B) | Tuned | 3/3 identical | **106.3** (+6.3%) | **100.2** (+0.2%) | 100.5 (+0.5%) |
| [**DeepSeek-V4.1-Flash**](models/deepseek-v41-flash.md) *(pre-PR #4)* | 16K / 1024 (interleaved 3-prompt A/B) | Pre-PR #4 *(post-PR #4 not decided)* | Identical at 64K/256K | 90.9 (-9.1%) | **102.5** (+2.5%) | 100.0 (0.0%) |
| [**Muse Glimmer 1.5 30B**](models/muse-glimmer-15-30b.md) *(untuned)* | 16K / 1024 (interleaved 3-prompt A/B) | Untuned (`omlx 0.8.10`) | 3/3 identical | 96.5 (-3.5%) | 99.6 (-0.4%) | **96.7** (-3.3%) |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) *(sweep)* | 16K context sweep (out: n/r) | Pre-decode-tuning sweep | 11/11 identical | **113.0** (+13.0%) | 99.1 (-0.9%) | **88.7** (-11.3%) |

---

## 16K / 1024 Interleaved A/B (3 Prompts, `A B B A A B`)

All rows use **1,024 completion tokens**, cold prefill (`--no-cache`, 0 cached tokens), and greedy decoding (`temperature=0`):

![16K Prefill Throughput: Old vs New](charts/prefill-16k-old-vs-new.svg)

![16K Decode Throughput: Old vs New](charts/decode-16k-old-vs-new.svg)

| Model | Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) *(shipped wheel)* | Stock MLX 0.33.0 with oMLX's native kernels | 9,171.5 | 233.56 | 1.94 | 6.32 | 76.6 | 37.87 | Interleaved baseline (`omlx@563529f2`) |
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) *(shipped wheel)* | **0MLX as installed by qpk** | **10,306.0 (+12.4%)** | **239.15 (+2.4%)** | **1.72** | **6.01** | **76.6** | **37.66 (-0.6%)** | Shipped `cp312` wheel (`a0f39988`); faster on 3/3 prompts, 3/3 identical text |
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) *(untuned)* | Old (`oMLX 0.8.5` + stock MLX `0.33.0`) | 9,031.0 | 225.10 | 1.97 | 6.51 | 78.3 | 37.44 | Baseline (`40.2 GB`) |
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) *(untuned)* | New (0MLX, untuned) | **9,447.2 (+4.6%)** | 202.66 (-10.0%) | **1.88** | 6.93 | 78.3 | **36.88 (-1.5%)** | Pre-decode-order tuning (`39.6 GB`), 3/3 identical text |
| [**Qwen 3.8 Flash**](models/qwen38-flash.md) | Old (Stock + native) | 4,617.0 | 128.31 | 3.85 | 11.84 | 69.8 | 107.86 | Baseline |
| [**Qwen 3.8 Flash**](models/qwen38-flash.md) | **New (0MLX)** | **5,385.7 (+16.6%)** | **131.09 (+2.2%)** | **3.30** | **11.12** | 69.7 | **107.67 (-0.2%)** | 3/3 identical text |
| [**NemoChonk Nano 95B A7B**](models/nemochonk-nano-95b.md) | Old (Stock + native) | 4,511 | 130.7 | n/r | n/r | n/r | 59.6 | `2.19 tok/rnd` under adaptive `dspark` |
| [**NemoChonk Nano 95B A7B**](models/nemochonk-nano-95b.md) | **New (0MLX)** | **5,101 (+13.1%)** | **135.4 (+3.6%)** | n/r | n/r | n/r | **58.4 (-2.0%)** | `2.00 tok/rnd` under adaptive `dspark` *(see model page)* |
| [**GLM-5.3 Flash**](models/glm-53-flash.md) *(spec off)* | Old (Stock + native) | 1,938.8 | 54.27 | 8.49 | 27.34 | - | 119.16 | Repeatable parity baseline |
| [**GLM-5.3 Flash**](models/glm-53-flash.md) *(spec off)* | **New (0MLX)** | **2,060.9 (+6.3%)** | **54.37 (+0.2%)** | **7.99** | **26.80** | - | 119.74 (+0.5%) | 3/3 identical text |
| [**GLM-5.3 Flash**](models/glm-53-flash.md) *(`dspark`)* | Old (Stock + native) | 1,905.8 | 79.30 | 8.64 | 21.55 | 74.2 | 123.22 | Non-repeatable text under `dspark` |
| [**GLM-5.3 Flash**](models/glm-53-flash.md) *(`dspark`)* | **New (0MLX)** | **2,048.1 (+7.5%)** | 83.88 *(n/c)* | **8.04** | **20.25** | 75.1 | 123.74 (+0.4%) | Decode delta not claimed *(see model page)* |
| [**DeepSeek-V4.1-Flash**](models/deepseek-v41-flash.md) *(pre-PR #4)* | Old (Stock + native) | 2,291 | 81.4 | n/r | n/r | 83.8 | 331 | Baseline |
| [**DeepSeek-V4.1-Flash**](models/deepseek-v41-flash.md) *(pre-PR #4)* | New (0MLX, pre-PR #4) | 2,083 (-9.1%) | **83.4 (+2.5%)** | n/r | n/r | 82.6 | 331 (0.0%) | Pre-PR #4 16K; post-PR #4 speed not decided |
| [**Muse Glimmer 1.5 30B**](models/muse-glimmer-15-30b.md) *(untuned)* | Old (Stock + native) | 2,101.7 | 47.62 | 7.95 | 29.43 | - | 21.96 | Baseline (`omlx 0.8.10`) |
| [**Muse Glimmer 1.5 30B**](models/muse-glimmer-15-30b.md) *(untuned)* | **New (0MLX 0.8.10)** | 2,027.4 (-3.5%) | 47.42 (-0.4%) | 8.25 | 29.82 | - | **21.23 (-3.3%)** | 3/3 identical text |

**Row provenance (oMLX commit / Quicksilver commit or wheel SHA-256):**
- Qwen4 35B A3B (shipped wheel): `omlx@563529f2` (`0MLX as installed by qpk`, clean-HOME zero-Zig/zero-Xcode, `mlx-0.33.0+quicksilver.1` `cp312` wheel measured at `quicksilver@a0f39988`, `sha256=52e72ccab08fa71de7c292f16224d94bd6d48a3a7d7c89951e09ec1c17d2b61f`, zero native `_ext`; published `mlx-v0.33.0-qs.1` wheels are built from `quicksilver@0c16a248` with zero changes under `src/mlx_compat/`, `bindings/mlx/`, `src/pool.zig`, or Metal kernels) vs `omlx@563529f2` (`stock MLX 0.33.0 with oMLX's native kernels`).
- Qwen4 35B A3B (untuned): `oMLX 0.8.5` / `quicksilver@1f44e4dab` vs `oMLX 0.8.5` + stock MLX `0.33.0`.
- Qwen 3.8 Flash: `omlx@bd4138ad` / `quicksilver@c7bf6b3b` (Old: stock MLX `0.33.0` + native).
- NemoChonk Nano 95B: `omlx@ec591097` / `quicksilver@f5a732c0` (Old: stock MLX `0.33.0` + native).
- GLM-5.3 Flash (`spec off` & `dspark`): `omlx@8d8a2149` / `quicksilver@d6715cad` (Old: stock MLX `0.33.0` + native).
- DeepSeek-V4.1-Flash (pre-PR #4): `omlx@ec591097` / `quicksilver@f5a732c0` (Old: stock MLX `0.33.0` + native).
- Muse Glimmer 1.5 30B (16K): `omlx@fb1a46d6` (`0.8.10`) / the same `mlx-0.33.0+quicksilver.1` `cp312` wheel as the Qwen4 row above (`sha256=52e72ccab08fa71de7c292f16224d94bd6d48a3a7d7c89951e09ec1c17d2b61f`) vs `omlx@fb1a46d6` + native + stock MLX `0.33.0`.

---

## Context Sweeps (16K – 1M, Variable Completion Lengths)

Sweep rows run a single request per context length (`max_tokens=16384`, cold prefill, greedy). Because completion lengths vary by prompt (shown in **Out (tok)** where recorded in the run log, or `n/r` otherwise), they are listed separately from the fixed 1,024-token interleaved A/B table above.

### Peak Memory Metric & Why Old Spikes at 256K–1M

- **Exact metric (identical in both arms):** Both Old and New arms are measured by macOS `/usr/bin/time -l` `peak memory footprint` (`phys_footprint`), converted to GiB (`bytes / 1024^3`; earlier runs that logged decimal GB are converted by `GB × 10^9 / 1024^3`).
- **Why Old jumps `76.00 → 180.49 → 219.51 GiB` on Qwen4 256K–1M while New stays `44.24 → 52.43 → 68.73 GiB`:** On a 512 GB Mac Studio, stock Apple MLX `0.33.0`'s Metal buffer cache defaults to a large fraction of `maxRecommendedWorkingSetSize` and retains freed transient prefill/KV-growth buffers across chunks unless `mx.clear_cache()` runs, causing OS `phys_footprint` to grow far above live KV size. Quicksilver's `MemPool` (`src/pool.zig`, shipped in wheel build commit `a0f39988`) caps pooled Metal slabs at `DEFAULT_MAX_POOL_BYTES = 16 GiB` (with `UNPOOLED_TRIM_FLOOR_BYTES = 4 GiB` for `>1 GiB` allocations and immediate `MTLResidencySet` eviction + `MTLBuffer` release on final hold drop), keeping OS `phys_footprint` bounded near live weights + KV.

![Long-Context Peak Memory Footprint (64K to 1M)](charts/long-context-memory-savings.svg)

| Model & Context | Out (tok) | Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Peak Mem Δ | Text |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) @ 64K | 2,295 | Old | 10,521.3 | 232.47 | 6.23 | 16.10 | 85.3 | 40.79 | baseline | baseline |
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) @ 64K | 2,295 | **New (0.8.10)** | **11,226.7 (+6.7%)** | **251.21 (+8.1%)** | **5.84** | **14.97** | **85.3** | **38.76** | **-2.03 GiB (-5.0%)** | identical |
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) @ 256K | 3,322 | Old | 10,267.0 | 146.43 | 25.53 | 48.22 | 82.6 | 76.00 | baseline | baseline |
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) @ 256K | 3,322 | **New** | **10,433.5 (+1.6%)** | **161.14 (+10.0%)** | **25.13** | **45.74** | 81.9 | **44.24** | **-31.76 GiB (-41.8%)** | identical |
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) @ 512K | 2,976 | Old | 9,098.8 | 118.36 | 57.62 | 82.76 | 86.3 | 180.49 | baseline | baseline |
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) @ 512K | 2,976 | **New** | **9,235.2 (+1.5%)** | **129.80 (+9.7%)** | **56.77** | **79.69** | 83.1 | **52.43** | **-128.06 GiB (-71.0%)** | identical |
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) @ 1M | 2,927 | Old | 7,180.6 | 84.81 | 143.75 | 178.25 | 85.9 | 219.51 | baseline | baseline |
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) @ 1M | 2,927 | **New** | **7,347.3 (+2.3%)** | **90.42 (+6.6%)** | **140.49** | **172.85** | 86.0 | **68.73** | **-150.78 GiB (-68.7%)** | identical |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) @ 16K | n/r | Old | 5,157.8 | 150.00 | 3.18 | 46.64 | 73.4 | 23.84 | baseline | baseline |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) @ 16K | n/r | **New** *(pre-tune)* | **5,828.2 (+13.0%)** | 148.65 (-0.9%) | **2.81** | 46.64 | 73.6 | **21.14** | **-2.70 GiB (-11.3%)** | identical (11/11) |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) @ 64K | n/r | Old | 4,882.2 | 145.00 | 13.42 | 83.32 | 76.1 | 26.82 | baseline | baseline |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) @ 64K | n/r | **New** | **5,478.4 (+12.2%)** | **148.53 (+2.4%)** | **11.96** | **80.20** | 75.1 | **22.72** | **-4.10 GiB (-15.3%)** | identical |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) @ 256K | n/r | Old | 3,335.5 | 97.78 | 78.59 | 135.35 | 73.2 | 52.43 | baseline | baseline |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) @ 256K | n/r | **New** | **3,489.1 (+4.6%)** | **98.50 (+0.7%)** | **75.13** | **131.47** | 73.2 | **29.62** | **-22.81 GiB (-43.5%)** | identical |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) @ 512K | n/r | Old | 2,289.4 | 106.11 | 229.01 | 383.41 | 71.7 | 69.94 | baseline | baseline |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) @ 512K | n/r | **New** | **2,323.6 (+1.5%)** | 105.49 (-0.6%) | **225.63** | **380.94** | 71.7 | **39.21** | **-30.73 GiB (-43.9%)** | identical |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) @ 1M | n/r | Old | 1,402.5 | 45.30 | 735.98 | 798.51 | 76.8 | 55.60 | baseline | baseline |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) @ 1M | n/r | **New** | **1,407.2 (+0.3%)** | 44.98 (-0.7%) | **733.49** | **796.46** | 77.3 | **53.36** | **-2.24 GiB (-4.0%)** | identical |
| [**Qwen 3.8 Flash**](models/qwen38-flash.md) @ 64K | 13,657 | Old | 5,582.0 | 121.54 | 11.75 | 124.12 | 75.9 | 110.30 | baseline | baseline |
| [**Qwen 3.8 Flash**](models/qwen38-flash.md) @ 64K | 13,657 | **New (0.8.10)** | **5,891.6 (+5.5%)** | **124.38 (+2.3%)** | **11.13** | **120.93** | 75.2 | **109.12** | **-1.18 GiB (-1.1%)** | identical |
| [**Qwen 3.8 Flash**](models/qwen38-flash.md) @ 128K | 9,234 | Old | 5,734.3 | 105.48 | 22.86 | 110.40 | 76.1 | 117.63 | baseline | baseline |
| [**Qwen 3.8 Flash**](models/qwen38-flash.md) @ 128K | 9,234 | **New (0.8.10)** | **5,894.1 (+2.8%)** | 103.50 (-1.9%) | **22.24** | 111.46 | 75.6 | **111.49** | **-6.14 GiB (-5.2%)** | identical |
| [**NemoChonk Nano 95B**](models/nemochonk-nano-95b.md) @ 64K | 5,678 / 4,826 | Old | 4,978.7 | 150.62 | 12.35 | 50.04 | 72.9 | 60.33 | baseline | baseline |
| [**NemoChonk Nano 95B**](models/nemochonk-nano-95b.md) @ 64K | 5,678 / 4,826 | **New (0.8.10)** | **5,336.7 (+7.2%)** | 148.75 (-1.2%) | **11.52** | 43.96 | **73.3** | **58.26** | **-2.07 GiB (-3.4%)** | diverged *(near-tie ~tok 149; wall times not comparable: 852 fewer tokens)* |
| [**NemoChonk Nano 95B**](models/nemochonk-nano-95b.md) @ 256K | 168 | Old | 4,684.8 | 297.08 | 52.68 | 53.24 | 96.6 | 62.71 | baseline | baseline |
| [**NemoChonk Nano 95B**](models/nemochonk-nano-95b.md) @ 256K | 168 | **New (0.8.10)** | **4,884.5 (+4.3%)** | 286.63 (-3.5%) | **50.53** | **51.11** | **96.6** | **60.43** | **-2.28 GiB (-3.6%)** | identical |
| [**GLM-5.3 Flash**](models/glm-53-flash.md) @ 64K *(spec off)* | 16,384 | Old | 2,167.5 | 53.21 | 30.24 | 338.12 | - | 119.76 | baseline | baseline |
| [**GLM-5.3 Flash**](models/glm-53-flash.md) @ 64K *(spec off)* | 16,384 | **New (0.8.10)** | 2,109.0 (-2.7%) | 53.21 (0.0%) | 31.07 | 338.99 | - | 120.32 | +0.56 GiB (+0.5%) | diverged *(near-tie ~tok 391)* |
| [**GLM-5.3 Flash**](models/glm-53-flash.md) @ 256K *(spec off)* | 16,384 | Old | 2,120.1 | 50.64 | 123.65 | 447.16 | - | 123.13 | baseline | baseline |
| [**GLM-5.3 Flash**](models/glm-53-flash.md) @ 256K *(spec off)* | 16,384 | **New (0.8.10)** | 2,049.8 (-3.3%) | 49.45 (-2.3%) | 127.89 | 459.17 | - | 124.22 | +1.09 GiB (+0.9%) | diverged *(near-tie ~tok 298)* |
| [**Muse Glimmer 1.5 30B**](models/muse-glimmer-15-30b.md) @ 64K | 3,850 | Old | 2,013.3 | 44.42 | 29.91 | 116.60 | - | 22.84 | baseline | baseline |
| [**Muse Glimmer 1.5 30B**](models/muse-glimmer-15-30b.md) @ 64K | 3,850 | **New (0.8.10, untuned)** | 2,000.5 (-0.6%) | 44.20 (-0.5%) | 30.11 | 117.22 | - | **21.82** | **-1.02 GiB (-4.5%)** | identical |
| [**Muse Glimmer 1.5 30B**](models/muse-glimmer-15-30b.md) @ 256K | 4,867 | Old | 1,472.0 | 36.42 | 164.62 | 298.21 | - | 29.52 | baseline | baseline |
| [**Muse Glimmer 1.5 30B**](models/muse-glimmer-15-30b.md) @ 256K | 4,867 | **New** *(untuned)* | 1,454.8 (-1.2%) | **36.62 (+0.5%)** | 166.56 | 299.44 | - | **24.21** | **-5.31 GiB (-18.0%)** | identical |
| [**DeepSeek-V4.1-Flash**](models/deepseek-v41-flash.md) @ 64K *(post-PR #4)* | 536 | Old | 3,439.9 | 127.56 | 19.05 | 23.25 | 95.1 | 330.78 | baseline | baseline |
| [**DeepSeek-V4.1-Flash**](models/deepseek-v41-flash.md) @ 64K *(post-PR #4)* | 536 | New (0.8.10) | 3,540.2 *(not decided)* | 131.92 *(not decided)* | 18.51 | 22.57 | 95.1 | 328.36 | -2.42 GiB (-0.7%) | identical |
| [**DeepSeek-V4.1-Flash**](models/deepseek-v41-flash.md) @ 256K *(post-PR #4)* | 613 | Old | 3,510.0 | 116.69 | 74.68 | 79.93 | 94.2 | 331.32 | baseline | baseline |
| [**DeepSeek-V4.1-Flash**](models/deepseek-v41-flash.md) @ 256K *(post-PR #4)* | 613 | New (0.8.10) | 3,642.9 *(not decided)* | 120.05 *(not decided)* | 71.96 | 77.06 | 94.2 | 328.93 | -2.39 GiB (-0.7%) | identical |

**Row provenance (oMLX commit / Quicksilver commit):**
- New 0.8.10 sweep rows (Qwen4 64K, Qwen 3.8 Flash 64K/128K, NemoChonk Nano 64K/256K, GLM-5.3 Flash 64K/256K, Muse Glimmer 64K, DeepSeek-V4.1-Flash post-PR #4 64K/256K): `omlx@fb1a46d6` (`0.8.10`) / `mlx-0.33.0+quicksilver.1` `cp312` wheel (`quicksilver@a0f39988`, `sha256=52e72ccab08fa71de7c292f16224d94bd6d48a3a7d7c89951e09ec1c17d2b61f`, zero native `_ext`; not the published wheel file, see the Qwen4 row of the 16K table) vs `omlx@fb1a46d6` + native `_ext` + stock MLX `0.33.0`.
- Qwen4 35B A3B (256K, 512K, 1M) & Muse Glimmer 1.5 30B (256K): `omlx@01571cef` / `quicksilver@f5a732c0` (Old: `01571cef` + native + stock MLX `0.33.0`).
- Inkling 2 Mini (16K): `omlx@bd4138ad` / `quicksilver@d6715cad` (pre-decode-tuning sweep).
- Inkling 2 Mini (64K, 256K): `omlx@01571cef` / `quicksilver@f5a732c0`.
- Inkling 2 Mini (512K, 1M): `omlx@bd4138ad` / `quicksilver@6093a54a`.
- *(`n/r` marks completion token counts omitted from the recorded run summary table; exact integers are taken directly from the run log.)*

---

## Per-Model Reports

- [Qwen4 35B A3B (`oQ4e-mtp`)](models/qwen4-35b-a3b.md) — 16K untuned baseline, 256K/512K/1M scaling, up to **-71.0%** peak `phys_footprint`
- [Qwen 3.8 Flash (`oQ4e-mtp`)](models/qwen38-flash.md) — **+16.6%** prefill, **+2.2%** decode, 3/3 identical text
- [NemoChonk Nano 95B A7B (`oQ4e-mtp`)](models/nemochonk-nano-95b.md) — **+13.1%** prefill, **+3.6%** decode, **-1.2 GiB** peak footprint
- [GLM-5.3 Flash (`oQ2.5e-mtp`)](models/glm-53-flash.md) — **+6.3% / +7.5%** prefill, 3/3 identical text (`spec off`), `dspark` repeatability control
- [Inkling 2 Mini (`MLX-8bit`)](models/inkling-2-mini.md) — full 16K → 1M sweep, **+13.0%** prefill, up to **-43.9%** peak `phys_footprint`
- [Muse Glimmer 1.5 30B (`oQ4e`)](models/muse-glimmer-15-30b.md) — untuned baseline reference at 256K: **-18.0%** peak memory, **+0.5%** decode, **-1.2%** prefill, identical text
- [DeepSeek-V4.1-Flash (`oQ2.5e-mtp`)](models/deepseek-v41-flash.md) — pre-PR #4 baseline & merged zero-ext `packed_sparse_attention` Metal kernel

---

## Methodology & Single Source of Truth

- **Hardware:** Apple M5 Ultra, 512 GB unified memory, macOS 27.2.
- **Cold prefill:** Prompt cache disabled (`0` cached tokens), greedy decoding (`temperature=0`), Trust Remote Code OFF.
- **Metric definitions:**
  - **Prefill tok/s:** Prompt tokens divided by TTFT.
  - **Decode tok/s:** Decode window only — `(completion_tokens - 1) / (last_token_time - first_token_time)`.
  - **TTFT (s) & Wall time (s):** Measured end-to-end by the client.
  - **Spec-decode hit rate (%):** Accepted draft tokens divided by drafted tokens (`-` when speculative decoding is off; `n/r` when omitted from a run summary line).
  - **Peak memory (GiB):** macOS `/usr/bin/time -l` `peak memory footprint` (`phys_footprint`), bytes `/ 1024^3`, identical in both arms (`n/c` marks metrics not claimed due to non-repeatable baseline variance).
- **Chart data & verification script:** Chart series live in [`docs/benchmarks/data.json`](data.json). Regenerate charts with `python3 docs/benchmarks/generate_charts.py`, and run `python3 docs/benchmarks/generate_charts.py --check` to verify that all 6 SVGs match `data.json` byte-for-byte and that every Old/New prefill, decode, and peak-memory value in `data.json` appears in `README.md`, `docs/benchmarks/README.md`, and the corresponding `docs/benchmarks/models/<slug>.md` page (supplemental rows outside `data.json`, such as the GLM `dspark`/control tables and Qwen4 per-prompt deltas, are verified directly against their run logs).
