# DeepSeek-V4.1-Flash (`DeepSeek-V4.1-Flash-1214-oQ2.5e-mtp`)

[← Back to All Models & Benchmark Index](../README.md)

- **Quantization:** `oQ2.5e-mtp` (2.5-bit with MTP speculative decoding)
- **Tuning Status:** Zero-ext `packed_sparse_attention` Metal kernel port (`quicksilver-ai/omlx#4`) is merged; `0mlx 0.8.10` gives the same text with it at `64K` and `256K`. Its speed is **not decided** (see below); the `16K` baseline from before PR #4 is kept
- **Highlight:** **Identical greedy text** on `0mlx 0.8.10` and Stock MLX `0.33.0` + native `_ext` at `64K` and `256K`. No speed gain is claimed

---

## Old vs New Benchmarks (Apple M5 Ultra, 512 GB, macOS 27.2)

### Post-PR #4 Long-Context Sweeps — `0mlx 0.8.10` (`packed_sparse_attention` Metal Port, Single Run per Point, Cold Prefill, Greedy, MTP)

| Context | Out (tok) | Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Peak Mem Δ | Text |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **64K** | 536 | Old (Stock + native) | 3,439.9 | 127.56 | 19.05 | 23.25 | 95.1 | 330.78 | baseline | baseline |
| **64K** | 536 | New (0MLX 0.8.10) | 3,540.2 *(not decided)* | 131.92 *(not decided)* | 18.51 | 22.57 | 95.1 | 328.36 | -2.42 GiB (-0.7%) | **identical** |
| **256K** | 613 | Old (Stock + native) | 3,510.0 | 116.69 | 74.68 | 79.93 | 94.2 | 331.32 | baseline | baseline |
| **256K** | 613 | New (0MLX 0.8.10) | 3,642.9 *(not decided)* | 120.05 *(not decided)* | 71.96 | 77.06 | 94.2 | 328.93 | -2.39 GiB (-0.7%) | **identical** |

**Why the speed is not decided:** a 16K / 1024 A/B after PR #4 was run on the same machine and is not used. The text was equal, but every second run was about half as fast, whichever arm it was: the least free memory was 2.6 GiB. The averages of that A/B (0MLX 14.4% slower prefill, 15.8% slower decode) therefore show the order of the runs, not the versions. The rows above are one run per arm under the same shortage of memory, so their differences (+2.9% to +3.8% for 0MLX) do not count as gains either.

*Provenance: `omlx@fb1a46d6` (`0.8.10`) / `mlx-0.33.0+quicksilver.1` `cp312` wheel (`quicksilver@a0f39988`, `sha256=52e72ccab08fa71de7c292f16224d94bd6d48a3a7d7c89951e09ec1c17d2b61f`, zero native `_ext`) vs `omlx@fb1a46d6` + native `_ext` + stock MLX `0.33.0`.*

### 16K / 1024 Coding Workload — Pre-PR #4 Baseline (Cold Prefill, Greedy, MTP, 6/6 Valid Runs, 1,024 Out)

| Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| Old (Stock oMLX + Apple MLX 0.33.0 + native `_ext`) | 2,291 | 81.4 | n/r | n/r | 83.8 | 331 |
| New (0MLX on Quicksilver — **pre-PR #4**, before `packed_sparse_attention` port) | 2,083 (-9.1%) | **83.4 (+2.5%)** | n/r | n/r | 82.6 | 331 (0.0%) |

*Provenance: `omlx@ec591097` (pre-PR #4) / `quicksilver@f5a732c0` vs `omlx@ec591097` + native + stock MLX `0.33.0`. Peak memory is macOS `/usr/bin/time -l` `peak memory footprint` (`phys_footprint`, bytes `/ 1024^3`) in both arms. `n/r` indicates TTFT and wall time were omitted from the summary line for this pre-port run.*

---

## Pre-PR #4 Prefill Gap & `packed_sparse_attention` Port

1. **Unported kernel in the pre-PR #4 run:** On M5 Ultra, `attention.packed_sparse_attention` was not yet ported to `mx.fast.metal_kernel` in `omlx@ec591097`, so zero-ext 0MLX fell back to generic `fused_mma_attention` on local-only layers (`compress_ratios == 0`) and short tail chunks. Its exact share of the `-9.1%` prefill gap has not yet been isolated in an end-to-end A/B.
2. **Port merged in `quicksilver-ai/omlx#4`:** `packed_sparse_attention` is now ported to `mx.fast.metal_kernel` using `metal::precise::exp` and `metal::precise::divide` (covered by `tests/test_packed_sparse_attention_port.py`).
3. **Next:** Repeat the 16K A/B with enough free memory. The overview charts show the numbers from before PR #4 until then.

---

## Run with `qpk`

```bash
qpk add -g github:quicksilver-ai/omlx//packages/omlx@^0.8.11
0mlx serve --model-dir ~/models
```

Place `DeepSeek-V4.1-Flash-1214-oQ2.5e-mtp` inside `~/models`. Tested on a 512 GB Apple M5 Ultra with a measured peak `phys_footprint` of `331 GiB`.

---

**Other tested models:** [Qwen4 35B A3B](qwen4-35b-a3b.md) · [Qwen 3.8 Flash](qwen38-flash.md) · [NemoChonk Nano 95B](nemochonk-nano-95b.md) · [GLM-5.3 Flash](glm-53-flash.md) · [Inkling 2 Mini](inkling-2-mini.md) · [Muse Glimmer 1.5 30B](muse-glimmer-15-30b.md)
