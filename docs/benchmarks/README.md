# 0MLX Benchmarks & Tested Models

Measured comparisons on **Apple M5 Ultra (512 GB unified memory, macOS 27.2)** comparing:

- **Old:** Stock [oMLX](https://github.com/jundot/omlx) + Apple MLX `0.33.0` + compiled native C++/Metal `_ext` extensions
- **New:** **0MLX (`quicksilver-ai/omlx`)** installed via Quickpack (`qpk`) or Homebrew (`zeromlx`) on Quicksilver's `libquicksilver.dylib` drop-in `mlx` runtime (`0.33.0+quicksilver.1`), with **zero native `_ext` C++ builds** (all custom kernels ported to `mx.fast.metal_kernel`)

> [!IMPORTANT]
> **What to expect on models without per-model tuning (and where 0MLX is slower):**
> Models running out of the box on 0MLX / Quicksilver without per-model decode tuning are typically **faster on prefill** and **use less memory** (especially at long context, where peak memory drops by **15–71%**), with **slightly slower decode** (`~0.4%` to `~10%` slower before decode-order or kernel tuning).
>
> **Measured cases where 0MLX is slower (or uses slightly more memory) than Stock oMLX + native `_ext`:**
> - **Untuned decode:** [Qwen4 35B A3B](models/qwen4-35b-a3b.md#untuned-baseline-vs-tuned-decode) before decode-order tuning (`-10.0%` decode, `202.66` vs `225.10 tok/s`, `+6.4%` wall time; flipped to `+7.0%` decode after tuning), [Inkling 2 Mini](models/inkling-2-mini.md) at 16K pre-tuning (`-0.9%`, improved to `+1.3%` after tuning) and at 512K/1M (`-0.6%` / `-0.7%` decode), and [Muse Glimmer 1.5 30B](models/muse-glimmer-15-30b.md) at 16K (`-0.4%` decode, `47.39` vs `47.57 tok/s`).
> - **Muse Glimmer 1.5 30B @ 256K prefill:** `-1.2%` slower prefill (`1,454.8` vs `1,472.0 tok/s`, TTFT `166.56 s` vs `164.62 s`), while using `-18.0%` less memory and `+0.5%` faster decode.
> - **DeepSeek-V4.1-Flash pre-PR #4 prefill:** `-9.1%` slower prefill (`2,083` vs `2,291 tok/s`) prior to merging the zero-ext `packed_sparse_attention` Metal kernel port (post-port A/B re-run pending).
> - **GLM-5.3 Flash 16K peak memory:** `+0.5%` (`+0.58 GiB`, `119.74` vs `119.16 GiB`) with `spec off` and `+0.4%` (`+0.52 GiB`, `123.74` vs `123.22 GiB`) with `dspark`.

---

## Install & Run via `qpk`

```bash
# 1. Install qpk (if not already installed)
brew install quicksilver-ai/tap/qpk

# 2. Install 0MLX (ships signed prebuilt Quicksilver MLX wheels — no Zig or Xcode build)
qpk install -g github:quicksilver-ai/omlx//packages/omlx

# 3. Serve any supported model directory on Quicksilver (libquicksilver.dylib)
0mlx serve --model-dir ~/models
```

Requires Apple Silicon on **macOS 27.2+** and Python 3.11–3.13. 0MLX **fails closed** if stock Apple MLX is detected instead of Quicksilver (`+quicksilver`) unless you explicitly pass `--allow-stock-mlx` or set `ZEROMLX_ALLOW_STOCK_MLX=1`.

---

## Indexed Overview (Old = 100)

![Old vs New Indexed Comparison (Stock oMLX = 100)](charts/overview-indexed-delta.svg)

| Model | Quantization | Tuning Status | Text Parity | Prefill Index (Old=100) | Decode Index (Old=100) | Peak Mem Index (Old=100, lower better) | Long-Context Peak Mem Δ |
|---|---|---|---:|---:|---:|---:|---:|
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) | `oQ4e-mtp` | Tuned | 3/3 identical | **114.6** (+14.6%) | **107.0** (+7.0%) | **58.2** (-41.8% @ 256K) | **-71.0%** (-128.1 GiB @ 512K) / **-68.7%** (-150.8 GiB @ 1M) |
| [**Qwen4 35B A3B** *(untuned)*](models/qwen4-35b-a3b.md#untuned-baseline-vs-tuned-decode) | `oQ4e-mtp` | Untuned baseline | 3/3 identical | **104.6** (+4.6%) | 90.0 (-10.0%) | **98.5** (-1.5%) | — |
| [**Qwen 3.8 Flash**](models/qwen38-flash.md) | `oQ4e-mtp` | Tuned | 3/3 identical | **116.6** (+16.6%) | **102.2** (+2.2%) | **99.8** (-0.2%) | — |
| [**NemoChonk Nano 95B A7B**](models/nemochonk-nano-95b.md) | `oQ4e-mtp` | Tuned | 0-ULP bit-exact | **113.1** (+13.1%) | **103.6** (+3.6%) | **98.0** (-2.0%) | — |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) | `MLX-8bit` | Tuned @ 16K–256K / untuned tail | 11/11 identical | **113.0** (+13.0%) | 99.1 (-0.9% pre-tune; +1.3% tuned) | **88.7** (-11.3%) | **-43.9%** (-30.7 GiB @ 512K) / **-4.0%** (-2.2 GiB @ 1M) |
| [**GLM-5.3 Flash**](models/glm-53-flash.md) | `oQ2.5e-mtp` | Tuned | 3/3 identical (`spec off`) | **106.3** (+6.3%) | **100.2** (+0.2%) | 100.5 (+0.5%) | — |
| [**Muse Glimmer 1.5 30B**](models/muse-glimmer-15-30b.md) | `oQ4e` | Untuned | 3/3 identical | **100.5** (+0.5%) | 99.6 (-0.4%) | **97.5** (-2.5%) | **-18.0%** (-5.3 GiB @ 256K) |
| [**DeepSeek-V4.1-Flash**](models/deepseek-v41-flash.md) | `oQ2.5e-mtp` | Pre-PR #4 *(port merged; re-run pending)* | Pending re-run | 90.9 (-9.1% pre-port) | **102.5** (+2.5%) | 100.0 (0.0%) | — |

---

## 16K / 1024 Coding Workload (Old vs New)

All rows report the six standard benchmark columns on cold prefill (`--no-cache`, 0 cached tokens) and greedy decoding (`temperature=0`):

![16K Prefill Throughput: Old vs New](charts/prefill-16k-old-vs-new.svg)

![16K Decode Throughput: Old vs New](charts/decode-16k-old-vs-new.svg)

| Model | Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) | Old (Stock + native) | 9,031.0 | 225.10 | 1.97 | 6.51 | 78.3 | 37.44 | Baseline |
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) | New (0MLX, untuned) | 9,447.2 (+4.6%) | 202.66 (-10.0%) | 1.88 | 6.93 | 78.3 | 36.88 (-1.5%) | Pre-decode-order tuning (3/3 same text) |
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) | **New (0MLX, tuned)** | **10,346.0 (+14.6%)** | **240.75 (+7.0%)** | — | **5.97** | — | — | Tuned decode (see 256K–1M below) |
| [**Qwen 3.8 Flash**](models/qwen38-flash.md) | Old (Stock + native) | 4,617.0 | 128.31 | 3.85 | 11.84 | 69.8 | 107.86 | Baseline |
| [**Qwen 3.8 Flash**](models/qwen38-flash.md) | **New (0MLX)** | **5,385.7 (+16.6%)** | **131.09 (+2.2%)** | **3.30** | **11.12** | 69.7 | **107.67 (-0.2%)** | 3/3 identical text |
| [**NemoChonk Nano 95B A7B**](models/nemochonk-nano-95b.md) | Old (Stock + native) | 4,511 | 130.7 | n/r | n/r | n/r *(2.19 tok/rnd)* | 59.6 | Baseline |
| [**NemoChonk Nano 95B A7B**](models/nemochonk-nano-95b.md) | **New (0MLX)** | **5,101 (+13.1%)** | **135.4 (+3.6%)** | n/r | n/r | n/r *(2.00 tok/rnd)* | **58.4 (-2.0%)** | 0-ULP bit-exact vs stock MLX 0.33.0 |
| [**GLM-5.3 Flash**](models/glm-53-flash.md) *(spec off)* | Old (Stock + native) | 1,938.8 | 54.27 | 8.49 | 27.34 | - | 119.16 | Repeatable parity baseline |
| [**GLM-5.3 Flash**](models/glm-53-flash.md) *(spec off)* | **New (0MLX)** | **2,060.9 (+6.3%)** | **54.37 (+0.2%)** | **7.99** | **26.80** | - | 119.74 (+0.5%) | 3/3 identical text |
| [**GLM-5.3 Flash**](models/glm-53-flash.md) *(`dspark`)* | Old (Stock + native) | 1,905.8 | 79.30 | 8.64 | 21.55 | 74.2 | 123.22 | Non-repeatable text under `dspark` |
| [**GLM-5.3 Flash**](models/glm-53-flash.md) *(`dspark`)* | **New (0MLX)** | **2,048.1 (+7.5%)** | 83.88 *(n/c)* | **8.04** | **20.25** | 75.1 | 123.74 (+0.4%) | Decode delta not claimed *(see model page)* |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) *(sweep)* | Old (Stock + native) | 5,157.8 | 150.00 | 3.18 | 46.64 | 73.4 | 23.84 | Baseline |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) *(sweep)* | **New (0MLX)** | **5,828.2 (+13.0%)** | 148.65 (-0.9%) | **2.81** | 46.64 | 73.4 | **21.14 (-11.3%)** | Pre-decode-tuning sweep; tuned decode `+1.3%` |
| [**Muse Glimmer 1.5 30B**](models/muse-glimmer-15-30b.md) | Old (Stock + native) | 2,109.6 | 47.57 | 7.92 | 29.43 | - | 23.60 | Baseline |
| [**Muse Glimmer 1.5 30B**](models/muse-glimmer-15-30b.md) | **New (0MLX, untuned)** | **2,121.2 (+0.5%)** | 47.39 (-0.4%) | **7.88** | 29.47 | - | **23.00 (-2.5%)** | 3/3 identical text; untuned out-of-the-box |
| [**DeepSeek-V4.1-Flash**](models/deepseek-v41-flash.md) *(pre-PR #4)* | Old (Stock + native) | 2,291 | 81.4 | n/r | n/r | 83.8 | 331 | Baseline |
| [**DeepSeek-V4.1-Flash**](models/deepseek-v41-flash.md) *(pre-PR #4)* | New (0MLX, pre-PR #4) | 2,083 (-9.1%) | **83.4 (+2.5%)** | n/r | n/r | 82.6 | 331 (0.0%) | `packed_sparse_attention` port merged; re-run pending |

---

## Long-Context Scaling & Peak Memory Savings (64K – 1M)

At long contexts (64K–1M tokens), Quicksilver's unified memory management and ported zero-ext kernels deliver up to **71.0% lower peak memory** (saving **150.78 GiB** on Qwen4 35B at 1M context) while maintaining identical greedy output text:

![Long-Context Peak Memory Savings (64K to 1M)](charts/long-context-memory-savings.svg)

| Model & Context | Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Peak Mem Δ | Text |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) @ 256K | Old | 10,267.0 | 146.43 | 25.53 | 48.22 | 82.6 | 76.00 | baseline | baseline |
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) @ 256K | **New** | **10,433.5 (+1.6%)** | **161.14 (+10.0%)** | **25.13** | **45.74** | 81.9 | **44.24** | **-31.76 GiB (-41.8%)** | identical |
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) @ 512K | Old | 9,098.8 | 118.36 | 57.62 | 82.76 | 86.3 | 180.49 | baseline | baseline |
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) @ 512K | **New** | **9,235.2 (+1.5%)** | **129.80 (+9.7%)** | **56.77** | **79.69** | 83.1 | **52.43** | **-128.06 GiB (-71.0%)** | identical |
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) @ 1M | Old | 7,180.6 | 84.81 | 143.75 | 178.25 | 85.9 | 219.51 | baseline | baseline |
| [**Qwen4 35B A3B**](models/qwen4-35b-a3b.md) @ 1M | **New** | **7,347.3 (+2.3%)** | **90.42 (+6.6%)** | **140.49** | **172.85** | 86.0 | **68.73** | **-150.78 GiB (-68.7%)** | identical |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) @ 64K | Old | 4,882.2 | 145.00 | 13.42 | 83.32 | 76.1 | 26.82 | baseline | baseline |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) @ 64K | **New** | **5,478.4 (+12.2%)** | **148.53 (+2.4%)** | **11.96** | **80.20** | 75.1 | **22.72** | **-4.10 GiB (-15.3%)** | identical |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) @ 256K | Old | 3,335.5 | 97.78 | 78.59 | 135.35 | 73.2 | 52.43 | baseline | baseline |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) @ 256K | **New** | **3,489.1 (+4.6%)** | **98.50 (+0.7%)** | **75.13** | **131.47** | 73.2 | **29.62** | **-22.81 GiB (-43.5%)** | identical |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) @ 512K | Old | 2,289.4 | 106.11 | 229.01 | 383.41 | 71.7 | 69.94 | baseline | baseline |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) @ 512K | **New** | **2,323.6 (+1.5%)** | 105.49 (-0.6%) | **225.63** | **380.94** | 71.7 | **39.21** | **-30.73 GiB (-43.9%)** | identical |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) @ 1M | Old | 1,402.5 | 45.30 | 735.98 | 798.51 | 76.8 | 55.60 | baseline | baseline |
| [**Inkling 2 Mini**](models/inkling-2-mini.md) @ 1M | **New** | **1,407.2 (+0.3%)** | 44.98 (-0.7%) | **733.49** | **796.46** | 77.3 | **53.36** | **-2.24 GiB (-4.0%)** | identical |
| [**Muse Glimmer 1.5 30B**](models/muse-glimmer-15-30b.md) @ 256K | Old | 1,472.0 | 36.42 | 164.62 | 298.21 | - | 29.52 | baseline | baseline |
| [**Muse Glimmer 1.5 30B**](models/muse-glimmer-15-30b.md) @ 256K | **New** | 1,454.8 (-1.2%) | **36.62 (+0.5%)** | 166.56 | 299.44 | - | **24.21** | **-5.31 GiB (-18.0%)** | identical |

---

## Per-Model Reports

- [Qwen4 35B A3B (`oQ4e-mtp`)](models/qwen4-35b-a3b.md) — 16K untuned vs tuned, 256K, 512K, 1M scaling, up to **-71.0%** peak memory
- [Qwen 3.8 Flash (`oQ4e-mtp`)](models/qwen38-flash.md) — **+16.6%** prefill, **+2.2%** decode, 3/3 identical text
- [NemoChonk Nano 95B A7B (`oQ4e-mtp`)](models/nemochonk-nano-95b.md) — **+13.1%** prefill, **+3.6%** decode, **-1.2 GiB** memory, 0-ULP bit-exact
- [GLM-5.3 Flash (`oQ2.5e-mtp`)](models/glm-53-flash.md) — **+6.3% / +7.5%** prefill, 3/3 identical text (`spec off`), `dspark` repeatability analysis
- [Inkling 2 Mini (`MLX-8bit`)](models/inkling-2-mini.md) — full 16K → 1M sweep, **+13.0%** prefill, up to **-43.9%** peak memory
- [Muse Glimmer 1.5 30B (`oQ4e`)](models/muse-glimmer-15-30b.md) — untuned baseline reference: faster prefill & lower memory (`-18.0%` @ 256K), slightly slower 16K decode (`-0.4%`)
- [DeepSeek-V4.1-Flash (`oQ2.5e-mtp`)](models/deepseek-v41-flash.md) — pre-port baseline & merged zero-ext `packed_sparse_attention` Metal kernel

---

## Methodology

- **Hardware:** Apple M5 Ultra, 512 GB unified memory, macOS 27.2.
- **Workload:** Standard 16K-prompt / 1024-completion coding workload (3 prompts, interleaved `A B B A A B` order with fresh server restarts) plus single-stream context sweeps at 64K, 256K, 512K, and 1M tokens.
- **Cold prefill:** Prompt cache disabled (`0` cached tokens), greedy decoding (`temperature=0`), Trust Remote Code OFF.
- **Metric definitions:**
  - **Prefill tok/s:** Prompt tokens divided by TTFT.
  - **Decode tok/s:** Decode window only — `(completion_tokens - 1) / (last_token_time - first_token_time)`.
  - **TTFT (s) & Wall time (s):** Measured end-to-end by the client.
  - **Spec-decode hit rate (%):** Accepted draft tokens divided by drafted tokens (`-` when speculative decoding is off).
  - **Peak memory (GiB):** Peak unified GPU/process memory footprint (`n/r` marks fields omitted from a run summary line; `n/c` marks metrics not claimed due to non-repeatable baseline variance).
- **Regenerating charts:** Run `python3 docs/benchmarks/generate_charts.py` after updating any numbers so charts and tables stay strictly synchronized.
