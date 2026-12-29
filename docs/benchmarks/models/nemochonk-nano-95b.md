# NemoChonk Nano 95B A7B (`NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`)

[← Back to All Models & Benchmark Index](../README.md)

- **Quantization:** `oQ4e-mtp` (4-bit with MTP speculative decoding head)
- **Tuning Status:** Tuned
- **Output Parity:** **0-ULP bit-exact** against stock Apple MLX `0.33.0` in isolated forward verification across `T=128`, `T=2,560`, `T=16,795`, decode steps `M=1` and `M=4`, layers 0–3 sub-steps, and all 34 single ops
- **Highlight:** **+13.1%** faster prefill (`5,101` vs `4,511 tok/s`, 3/3 prompts), **+3.6%** faster decode (`135.4` vs `130.7 tok/s`), and **-1.2 GiB (-2.0%)** lower peak `phys_footprint` (`58.4` vs `59.6 GiB`)

---

## Old vs New Benchmarks (Apple M5 Ultra, 512 GB, macOS 27.2)

### 16K / 1024 Coding Workload (Cold Prefill, Greedy, MTP, 6/6 Valid Runs, 1,024 Out)

| Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Old (Stock oMLX + Apple MLX 0.33.0 + native `_ext`) | 4,511 | 130.7 | n/r | n/r | n/r | 59.6 | `2.19 tok/rnd` under adaptive `dspark` |
| **New (0MLX on Quicksilver, zero native `_ext`)** | **5,101 (+13.1%)** | **135.4 (+3.6%)** | n/r | n/r | n/r | **58.4 (-2.0%)** | `2.00 tok/rnd` under adaptive `dspark` |

*Provenance: `omlx@ec591097` / `quicksilver@f5a732c0` vs `omlx@ec591097` + native + stock MLX `0.33.0`; isolated 0-ULP bit-exact verification confirmed on `quicksilver@d430a27c` and `f5a732c0`. Peak memory is macOS `/usr/bin/time -l` `peak memory footprint` (`phys_footprint`, bytes `/ 1024^3`) in both arms. `n/r` indicates fields omitted from the summary line; tokens per round (`2.00` vs `2.19 tok/rnd`) is reported in Notes rather than the hit-rate column.*

---

## Numerical Parity & Speculative Depth Note

Isolated layer-by-layer bit-parity verification confirmed that 0MLX on `libquicksilver.dylib` produces **0-ULP bit-identical** outputs to stock Apple MLX `0.33.0` across short (`T=128`), medium (`T=2,560`), and full (`T=16,795`) prefill lengths, `M=1` / `M=4` decode verification blocks, and every individual op.

When adaptive `dspark` speculative decoding is enabled (`depth_fixed=False`), oMLX's `_DepthController` adjusts draft depth dynamically based on wall-clock cycle latency (`time.monotonic()`). Because `M=1` and `M=4` verification blocks differ slightly from Layer 1 onward even on stock Apple MLX, wall-clock timing differences can pick a different draft depth sequence (`2.00` vs `2.19 tok/rnd`) and change greedy tie-breaks.

---

## Run with `qpk`

```bash
qpk install -g github:quicksilver-ai/omlx//packages/omlx
0mlx serve --model-dir ~/models
```

Place `NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` inside `~/models`.

---

**Other tested models:** [Qwen4 35B A3B](qwen4-35b-a3b.md) · [Qwen 3.8 Flash](qwen38-flash.md) · [GLM-5.3 Flash](glm-53-flash.md) · [Inkling 2 Mini](inkling-2-mini.md) · [Muse Glimmer 1.5 30B](muse-glimmer-15-30b.md) · [DeepSeek-V4.1-Flash](deepseek-v41-flash.md)
