# DeepSeek-V4.1-Flash (`DeepSeek-V4.1-Flash-1214-oQ2.5e-mtp`)

[← Back to All Models & Benchmark Index](../README.md)

- **Quantization:** `oQ2.5e-mtp` (2.5-bit with MTP speculative decoding)
- **Tuning Status:** Pre-PR #4 baseline measured below; **zero-ext `packed_sparse_attention` Metal kernel port (`quicksilver-ai/omlx#4`) is now merged on `main`**, with post-port A/B re-run pending
- **Highlight:** Before the `packed_sparse_attention` port, 0MLX matched peak `phys_footprint` (`331 GiB`) and ran **+2.5%** faster on decode (`83.4` vs `81.4 tok/s`), while prefill was `-9.1%` (`2,083` vs `2,291 tok/s`)

---

## Old vs New Benchmarks (Apple M5 Ultra, 512 GB, macOS 27.2)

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
3. **Next:** Once the post-PR #4 A/B runs on M5 Ultra, this page and the overview charts will be updated with the measured post-port numbers.

---

## Run with `qpk`

```bash
qpk add -g github:quicksilver-ai/omlx//packages/omlx@^0.8.10
0mlx serve --model-dir ~/models
```

Place `DeepSeek-V4.1-Flash-1214-oQ2.5e-mtp` inside `~/models`. Tested on a 512 GB Apple M5 Ultra with a measured peak `phys_footprint` of `331 GiB`.

---

**Other tested models:** [Qwen4 35B A3B](qwen4-35b-a3b.md) · [Qwen 3.8 Flash](qwen38-flash.md) · [NemoChonk Nano 95B](nemochonk-nano-95b.md) · [GLM-5.3 Flash](glm-53-flash.md) · [Inkling 2 Mini](inkling-2-mini.md) · [Muse Glimmer 1.5 30B](muse-glimmer-15-30b.md)
