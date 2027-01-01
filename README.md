<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/icon-rounded-dark.svg" width="140">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/icon-rounded-light.svg" width="140">
    <img alt="oMLX" src="docs/images/icon-rounded-light.svg" width="140">
  </picture>
</p>

<h1 align="center">0MLX (<code>quicksilver-ai/omlx</code>)</h1>
<p align="center"><b>Quicksilver's fork of oMLX — LLM inference on Apple Silicon with continuous batching and tiered KV caching</b><br>Runs on <a href="https://github.com/quicksilver-ai/quicksilver">Quicksilver</a> (<code>libquicksilver.dylib</code> via hash-pinned prebuilt <code>mlx-0.33.0+quicksilver.2</code> wheels) through <code>qpk</code> without Zig or full Xcode builds.</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License">
  <img src="https://img.shields.io/badge/python-3.11--3.13-green" alt="Python 3.11-3.13">
  <img src="https://img.shields.io/badge/platform-Apple%20Silicon%20macOS%2027.2%2B-black?logo=apple" alt="Apple Silicon">
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#benchmarks--tested-models">Benchmarks</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#features">Features</a> ·
  <a href="#models">Models</a> ·
  <a href="#cli-configuration">CLI Configuration</a>
</p>

> **About 0MLX (`quicksilver-ai/omlx`):** 0MLX is Quicksilver's fork of upstream [oMLX](https://github.com/jundot/omlx). Custom Metal kernels are ported to `mx.fast.metal_kernel` so 0MLX runs without full Xcode C++ extension builds, and 0MLX runs against Quicksilver's drop-in `mlx` runtime (`libquicksilver.dylib`, `0.33.0+quicksilver.2`) by default. 0MLX fails closed if stock Apple MLX or `mlx-metal` is detected unless you explicitly opt into stock MLX with `--allow-stock-mlx` or `ZEROMLX_ALLOW_STOCK_MLX=1`. The primary CLI command is **`0mlx`** (`omlx` remains installed as a compatibility alias in Python/pip installs).

<p align="center">
  <b>English</b> ·
  <a href="README.zh.md">中文</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.it.md">Italiano</a>
</p>

---

<p align="center">
  <img src="docs/images/omlx_dashboard.png" alt="0MLX Admin Dashboard" width="800">
</p>

## Install

### 1. Install 0MLX via `qpk` (Recommended)

Install `qpk` (Quicksilver's package manager) and then install `0mlx` directly from GitHub:

```bash
# 1. Install or upgrade qpk to 0.7.0 or newer (if not already installed)
brew install quicksilver-ai/tap/qpk
# Or via the signed installer script:
# curl -fsSL https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh | sh

# 2. Install 0MLX (provisions hash-pinned Python dependencies + prebuilt Quicksilver MLX wheel;
#    `^0.8.10` resolves the newest signed 0.8.x Quickpack release, `omlx-v0.8.11`)
qpk add -g github:quicksilver-ai/omlx//packages/omlx@^0.8.10

# 3. Serve any supported model directory on Quicksilver (libquicksilver.dylib)
0mlx serve --model-dir ~/models
```

Requires **qpk 0.7.0+**, Apple Silicon on **macOS 27.2+**, and Python 3.11–3.13 (`python@3.12` recommended). Dependencies are SHA-256 hash-pinned in `packages/omlx/qpk-requirements.txt` (and release wheel checksums are published with `SHA256SUMS.sig` on `quicksilver-ai/quicksilver`). No Zig toolchain or full Xcode install is required. The `qpk` package is **API-only** (`/v1/*`, `/health`, no `/admin` web UI); install via Homebrew (`quicksilver-ai/tap/zeromlx`) if you want the offline `/admin` and `/admin/chat` web UI. On macOS older than 27.2, `ZEROMLX_ALLOW_STOCK_MLX=1` (the env var only, not `--allow-stock-mlx`) only helps with a user-installed stock Apple MLX, not with the shipped Quicksilver wheel (which refuses `<27.2` unconditionally). The core hash-pinned closure covers LLM/VLM serving and does not bundle optional `[audio]` (`spacy`, `misaki`, `en_core_web_sm` for Kokoro English TTS) or `[cluster]` (`zeroconf`) extras.

### 2. Install 0MLX via Homebrew

Install `zeromlx` from Quicksilver's Homebrew tap (`quicksilver-ai/homebrew-tap`):

```bash
brew install quicksilver-ai/tap/zeromlx

# Upgrade to the latest version
brew update && brew upgrade zeromlx

# Run as a managed background service (auto-restarts on crash; serves ~/.omlx/models until `0mlx serve --model-dir ~/models` has run once)
0mlx start

# Or run in the foreground
0mlx serve --model-dir ~/models
```

With the full name, Homebrew trusts only this formula, and it can ask you to confirm. If Homebrew later refuses to load the formula because the tap is not trusted, run `brew trust --formula quicksilver-ai/tap/zeromlx` and try again.

> **Note:** The Homebrew formula installs the prebuilt Quicksilver MLX wheel and uses the same hash-pinned core lock as `qpk`, without the optional `[audio]` packages for Kokoro English TTS (`spacy`, `misaki`, `en_core_web_sm`) and `[cluster]` (`zeroconf`). Unlike the `qpk` package, it includes the offline `/admin` web UI. Optional Homebrew flags:
> - `--with-grammar`: install `xgrammar` for grammar-constrained structured output (resolves `xgrammar`, `apache-tvm-ffi`, and `torch` ~2 GB from PyPI outside the hash-pinned core lock).
> - Optional MCP support: `$(brew --prefix zeromlx)/libexec/bin/pip install mcp && 0mlx restart`.
>
> Homebrew formula names cannot start with a digit in Ruby, so the formula is named `zeromlx` (`Formula/zeromlx.rb`) and installs the `0mlx` command.

### 3. Build Quicksilver MLX from Source (Advanced)

If you want to build `libquicksilver.dylib` and the Python binding yourself instead of using the hash-pinned prebuilt wheels:

**Requirements:** Apple Silicon Mac (macOS 27.2+ for M5 Metal 4 NAX), Python 3.11–3.13, Zig 0.17.1, and Clang (`xcode-select --install`).

#### Step 1 — Clone and install 0MLX

```bash
git clone https://github.com/quicksilver-ai/omlx.git
cd omlx
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
# Remove stock mlx and mlx-metal before installing a Quicksilver MLX wheel
pip uninstall -y mlx mlx-metal
```

#### Step 2 — Build `libquicksilver.dylib` and the Quicksilver MLX Python binding

In a sibling workspace directory (with the `.venv` above still active):

```bash
# Build libquicksilver with the MLX-compatible C ABI
git clone https://github.com/quicksilver-ai/quicksilver.git
cd quicksilver
zig build lib -Doptimize=ReleaseFast -Dexport-mlx-abi=true

# Check out the exact mlx-c headers commit pinned by scripts/check-mlx-abi.sh
git clone https://github.com/ml-explore/mlx-c.git ../mlx-c
git -C ../mlx-c checkout 3a6834635226a4c3d72135ade8a5cbc8fd2cfd76

# Build the Python binding against libquicksilver.dylib (requires nanobind 3.1.0)
pip install nanobind==3.1.0
bindings/mlx/build.sh \
  --mlx-c "$PWD/../mlx-c" \
  --python "$(which python3)" \
  --qs "$PWD/zig-out/lib/libquicksilver.dylib" \
  --out "$PWD/bindings/mlx/build"
```

#### Step 3 — Verify and launch `0mlx` on Quicksilver

```bash
export PYTHONPATH="$PWD/bindings/mlx/build/qs"

# Verify Quicksilver is active (prints 0.33.0+quicksilver)
python3 -c "import mlx.core as mx; print(mx.__version__)"

# Start the server
0mlx serve --model-dir ~/models
```

Open another terminal and confirm the server responds:

```bash
curl http://localhost:8000/v1/models
```

The OpenAI-compatible API listens on `http://localhost:8000/v1`, and the built-in web UI is at `http://localhost:8000/admin`.

### 4. Opt-In Stock MLX (Foreground Only)

0MLX refuses to silently fall back to stock Apple MLX. If you want to compare against stock Apple MLX `0.33.0` from a source checkout, opt in explicitly:

```bash
git clone https://github.com/quicksilver-ai/omlx.git
cd omlx
pip install -e .
0mlx serve --allow-stock-mlx --model-dir ~/models
# Or: ZEROMLX_ALLOW_STOCK_MLX=1 0mlx serve --model-dir ~/models
```

---

## Benchmarks & Tested Models

Measured on **Apple M5 Ultra (512 GB unified memory, macOS 27.2)** comparing **Old** (stock oMLX + Apple MLX `0.33.0` + compiled native `_ext`) vs **New** (`0mlx` on Quicksilver `libquicksilver.dylib`, zero native `_ext`). Both arms measure peak memory with the same OS metric: macOS `/usr/bin/time -l` `peak memory footprint` (`phys_footprint`, bytes `/ 1024^3`).

> **Note on tuned vs untuned models & where 0MLX is slower:**
> On tuned models, measured with the `mlx-0.33.0+quicksilver.1` wheel (such as Qwen4 35B A3B as installed by `qpk`: **+12.4%** prefill, **+2.4%** decode, **-0.6%** peak memory, `3/3` identical text, faster on every prompt), 0MLX beats stock MLX `0.33.0` with oMLX's native kernels on both prefill and decode at 16K. At longer contexts some tuned models decode slower (listed below). Models running out of the box on 0MLX / Quicksilver **without** per-model custom tuning are typically **faster on prefill** and **use less memory** (especially at long context, where Quicksilver's `16 GiB` bounded `MemPool` keeps OS `phys_footprint` below stock MLX's large default Metal buffer cache), with **slightly slower decode** until model-specific decode tuning is applied. Plainly, 0MLX is slower than stock MLX `0.33.0` with oMLX's native kernels in these measured cases:
> - **Untuned decode:** Qwen4 35B untuned baseline (`-10.0%` decode, `202.66` vs `225.10 tok/s`, `+6.4%` wall time; flipped to `+2.4%` at 16K and `+8.1%` at 64K on the shipped `qpk` wheel), Inkling 2 Mini 16K pre-tuning sweep (`-0.9%`) and 512K/1M tail (`-0.6%` / `-0.7%`), Muse Glimmer 1.5 30B (`-0.4%` / `-0.5%` decode and `-3.5%` / `-0.6%` / `-1.2%` prefill across 16K/64K/256K while lowering peak memory `-3.3%` to `-18.0%`), and NemoChonk Nano 95B at 64K/256K (`-1.2%` / `-3.5%` decode while speeding up prefill `+7.2%` / `+4.3%` and cutting peak memory `-3.4%` / `-3.6%`).
> - **Qwen 3.8 Flash at 128K (tuned):** `-1.9%` decode and `+1.0%` wall time (single run), while prefill is `+2.8%` faster and peak memory `-5.2%` lower.
> - **GLM-5.3 Flash long-context & memory:** `+0.4%` to `+0.9%` peak memory across 16K–256K, and `-2.7%` / `-3.3%` prefill (`-2.3%` decode at 256K) on 64K/256K `spec off`.
> - **DeepSeek-V4.1-Flash (pre-PR #4 16K prefill):** `-9.1%` (`2,083` vs `2,291 tok/s`) prior to merging the zero-ext `packed_sparse_attention` Metal port; post-PR #4 on `0mlx 0.8.10` the text is identical at 64K and 256K, but the speed is **not decided** ([why](docs/benchmarks/models/deepseek-v41-flash.md)).

<p align="center">
  <img src="docs/benchmarks/charts/overview-indexed-delta.svg" alt="Old vs New 16K Indexed Comparison (Stock oMLX = 100)" width="880">
</p>

### 16K / 1024 Interleaved A/B Summary (New vs Old — Click Any Model for Full Report)

| Model | Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| [**Qwen4 35B A3B**](docs/benchmarks/models/qwen4-35b-a3b.md) *(qpk wheel)* | New / Old | **10,306.0** / 9,171.5 (+12.4%) | **239.15** / 233.56 (+2.4%) | **1.72** / 1.94 | **6.01** / 6.32 | **76.6** / 76.6 | **37.66** / 37.87 (-0.6%) | `0MLX as installed by qpk` vs `stock MLX 0.33.0 with oMLX's native kernels`; 3/3 identical text |
| [**Qwen4 35B A3B**](docs/benchmarks/models/qwen4-35b-a3b.md) *(untuned)* | New / Old | **9,447.2** / 9,031.0 (+4.6%) | 202.66 / 225.10 (-10.0%) | **1.88** / 1.97 | 6.93 / 6.51 | 78.3 / 78.3 | **36.88** / 37.44 (-1.5%) | Pre-tuning baseline (`oMLX 0.8.5`) |
| [**Qwen 3.8 Flash**](docs/benchmarks/models/qwen38-flash.md) | New / Old | **5,385.7** / 4,617.0 (+16.6%) | **131.09** / 128.31 (+2.2%) | **3.30** / 3.85 | **11.12** / 11.84 | 69.7 / 69.8 | **107.67** / 107.86 (-0.2%) | 3/3 identical text |
| [**NemoChonk Nano 95B**](docs/benchmarks/models/nemochonk-nano-95b.md) | New / Old | **5,101** / 4,511 (+13.1%) | **135.4** / 130.7 (+3.6%) | n/r | n/r | n/r | **58.4** / 59.6 (-2.0%) | `2.00` vs `2.19 tok/rnd` under adaptive `dspark` |
| [**GLM-5.3 Flash**](docs/benchmarks/models/glm-53-flash.md) *(spec off)* | New / Old | **2,060.9** / 1,938.8 (+6.3%) | **54.37** / 54.27 (+0.2%) | **7.99** / 8.49 | **26.80** / 27.34 | - / - | 119.74 / 119.16 (+0.5%) | 3/3 identical text |
| [**DeepSeek-V4.1-Flash**](docs/benchmarks/models/deepseek-v41-flash.md) *(pre-PR #4)* | New / Old | 2,083 / 2,291 (-9.1%) | **83.4** / 81.4 (+2.5%) | n/r | n/r | 82.6 / 83.8 | 331 / 331 (0.0%) | Pre-PR #4 16K; post-PR #4 speed not decided |
| [**Muse Glimmer 1.5 30B**](docs/benchmarks/models/muse-glimmer-15-30b.md) *(untuned)* | New / Old | 2,027.4 / 2,101.7 (-3.5%) | 47.42 / 47.62 (-0.4%) | 8.25 / 7.95 | 29.82 / 29.43 | - / - | **21.23** / 21.96 (-3.3%) | 3/3 identical text (`omlx 0.8.10`) |

*Source commits and full context sweeps (16K–1M across all 7 tested models): see the [**full benchmark index and charts →**](docs/benchmarks/README.md).*

### macOS App (Upstream oMLX)

If you prefer upstream oMLX's menu bar app on stock MLX, download the `.dmg` from [upstream Releases](https://github.com/jundot/omlx/releases) and drag it to Applications.

> **Note on native custom kernels:** GLM-5.2, MiniMax M3, and Qwen3.5 need them.
> Without them those families silently fall back to much slower generic paths --
> for GLM-5.2 the fused DSA prefill is roughly 30x faster with the kernels
> (measured 845 vs ~29 tok/s on an M3 Ultra), and the fallback also uses more
> memory (#2137). `make install` builds them and checks that each one loads. That
> needs full Xcode with the Metal toolchain (`xcodebuild -downloadComponent
> MetalToolchain`); Command Line Tools alone do not provide it (`xcrun: error:
> unable to find utility "metal"`). Without Xcode, use the official DMG, which
> ships the kernels precompiled, or `make install-no-kernels`. A plain
> `pip install -e .` also skips them. `make kernels` rebuilds only the kernels
> from scratch. Homebrew builds them with `--with-custom-kernel`, which also needs
> full Xcode. To verify any install:
>
> ```bash
> python -c "from omlx.custom_kernels import native_kernel_status; print(native_kernel_status())"
> ```

## Quickstart

### macOS App

Launch oMLX from your Applications folder. The Welcome screen guides you through three steps - model directory, server start, and first model download. That's it. To connect OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, or DeepSeek Harness, see [Integrations](#integrations).

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.36.32.png" alt="oMLX Welcome Screen" width="360">
  <img src="docs/images/Screenshot 2026-02-10 at 00.34.30.png" alt="oMLX Menubar" width="240">
</p>

### CLI

```bash
# Managed background server (Homebrew install)
0mlx start
0mlx stop
0mlx restart

# Foreground server attached to this terminal
0mlx serve --model-dir ~/models
```

The server discovers LLMs, VLMs, embedding models, and rerankers from subdirectories automatically. Any OpenAI-compatible client can connect to `http://localhost:8000/v1`. A built-in chat UI is also available at `http://localhost:8000/admin/chat`.

### Homebrew Service

If you installed via `brew install quicksilver-ai/tap/zeromlx`, you can run 0MLX as a managed background service:

```bash
0mlx start                       # Start via brew services
0mlx stop                        # Stop
0mlx restart                     # Restart

brew services start zeromlx      # Start (auto-restarts on crash)
brew services stop zeromlx       # Stop
brew services restart zeromlx    # Restart
brew services info zeromlx       # Check status
```

The service runs `0mlx serve` with zero-config defaults (`~/.omlx/models`, port 8000). `0mlx start`, `0mlx stop`, and `0mlx restart` are the portable lifecycle commands; Homebrew installs delegate them to `brew services`. To customize, run `0mlx serve --model-dir /your/path` once to persist settings to `~/.omlx/settings.json`.

Logs are written to two locations:
- **Service log**: `$(brew --prefix)/var/log/0mlx.log` (stdout/stderr)
- **Server log**: `~/.omlx/logs/server.log` (structured application log)

A log file above 50 MB keeps its newest 25 MB, and files in `~/.omlx/logs` that nobody wrote to for 7 days are deleted. Change this with `logging.max_file_mb` (0 for no limit) and `logging.retention_days` in `~/.omlx/settings.json`.

## Features

Supports text LLMs, vision-language models (VLM), OCR models, embeddings, and rerankers on Apple Silicon.

### Admin Dashboard

Web UI at `/admin` for real-time monitoring, model management, chat, benchmark, and per-model settings. Supports English, Korean, Japanese, Chinese, French, Russian, Spanish, and Brazilian Portuguese. All CDN dependencies are vendored for fully offline operation.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.45.34.png" alt="oMLX Admin Dashboard" width="720">
</p>

### Experimental Multi-Mac Inference

Source builds can split one downloaded language model across unequal-memory Macs
using MLX pipeline ranks over Ring or Thunderbolt RDMA/JACCL. The Cluster
dashboard handles read-only peer discovery, strict SSH/runtime verification,
byte-aware unequal shard planning, measured compute/link rebalancing,
headroom-aware execution tuning, activation, and a live shard/performance map
on both Macs. Interactive, balanced, and throughput profiles expose coalesced
batching, prompt-cache affinity, rotating-KV limits, Ring connection tuning,
and a capability-gated experimental token-only output path. See
[Distributed inference across Macs](docs/experimental/distributed-cluster.md) for setup,
security boundaries, current limitations, and the physical-hardware validation
checklist.

A paired Mac can also speed up prefill without splitting the model: the
[Prefill Accelerator](docs/experimental/prefill-accelerator.md) runs the first
layers of long prompts on the other Mac while the model, its cache and
decoding stay on this one (DeepSeek V4.1, GLM-5.3, Qwen3.8 Flash-Next,
Qwen3.8 27B, MiniMax M3, Inkling 2 and Muse Glimmer 1.5). The helper can also be a Linux machine with
NVIDIA GPUs running [omlx-cuda-helper](apps/omlx-cuda-helper/README.md).

### Vision-Language Models

Run VLMs with the same continuous batching and tiered KV cache stack as text LLMs. Supports multi-image chat, base64/URL/file image inputs, and tool calling with vision context. MiMo V2.6 checkpoints with bundled sidecars also accept sampled-frame video and 24 kHz audio. Qwen3.5, Qwen3.6 and Qwen3.8 checkpoints (dense and MoE) and Muse Glimmer 1.5 checkpoints with a video processor accept native video input as base64 `video_url` / `input_video` data URIs; video needs OpenCV (`opencv-python-headless`). Glimmer samples up to 64 frames per clip and pairs them with timestamps. Send video separately from images and audio. oQ conversion of official MiMo V2.6 checkpoints preserves image and audio support. OCR models (DeepSeek-OCR, DOTS-OCR, GLM-OCR) are auto-detected with optimized prompts.

### Tiered KV Cache (Hot + Cold)

Block-based KV cache management inspired by vLLM, with prefix sharing and Copy-on-Write. The cache operates across two tiers:

- **Hot tier (RAM)**: Frequently accessed blocks stay in memory for fast access.
- **Cold tier (SSD)**: When the hot cache fills up, blocks are offloaded to SSD in safetensors format. On the next request with a matching prefix, they're restored from disk instead of recomputed from scratch - even after a server restart.

While the cache is enabled, decision models (Clef, OpenJev) also reuse the system prompt, images and state that `/v1/systemone` requests repeat with other questions, kept in memory per model up to 1 GB.

Optional [Affine4](docs/affine4.md) and [Affine8](docs/affine8.md) KV compression add signed 4-bit and 8-bit cache formats with Metal TensorOps decode attention and a portable fallback. Select either under **Model settings → Memory Saving → KV cache compression**.

<p align="center">
  <img src="docs/images/omlx_hot_cold_cache.png" alt="oMLX Hot & Cold Cache" width="720">
</p>

### Continuous Batching

Handles concurrent requests through mlx-lm's BatchGenerator. Max concurrent requests is configurable via CLI or admin panel.

### Claude Code Optimization

Runs smaller context models with Claude Code by reporting the model's real context window to auto-compact instead of scaling token counts, and SSE keep-alive prevents read timeouts during long prefill.

### Multi-Model Serving

Load LLMs, VLMs, embedding models, and rerankers within the same server. Models are managed through a combination of automatic and manual controls:

- **LRU eviction**: Least-recently-used models are evicted automatically when memory runs low.
- **Manual load/unload**: Interactive status badges in the admin panel let you load or unload models on demand.
- **Model pinning**: Pin frequently used models to keep them always loaded.
- **Per-model TTL**: Set an idle timeout per model to auto-unload after a period of inactivity.
- **Process memory enforcement**: Total memory limit (default: system RAM - 8GB) prevents system-wide OOM.

### Per-Model Settings

Configure sampling parameters, chat template kwargs, TTL, model alias, model type override, and more per model directly from the admin panel. Changes apply immediately without server restart.

- **Model alias**: set a custom API-visible name. `/v1/models` returns the alias, and requests accept both the alias and directory name.
- **Model type override**: manually set a model as LLM or VLM regardless of auto-detection.
- **External engine**: serve the models [Splash](https://github.com/incoai/splash) supports, including GGUF files, from your model directories on Splash's Metal engine in its own process. See [docs/Splash.md](docs/Splash.md) for the supported models and Splash versions.
- **Profiles**: save named bundles of per-model settings and switch between them from the admin panel. A profile can optionally be exposed as its own model: `/v1/models` then also lists `<model>:<profile>` (e.g. `qwen3-8b:thinking`), which serves on the same engine as the base model with the profile's settings overlaid per request — no extra memory, no reload. When the base model has an alias, the exposed ID is advertised as `<alias>:<profile>`; the directory-name form keeps working, just like for the base model.

<p align="center">
  <img src="docs/images/omlx_ChatTemplateKwargs.png" alt="oMLX Chat Template Kwargs" width="480">
</p>

### Built-in Chat

Chat directly with any loaded model from the admin panel. Supports conversation history, model switching, dark mode, reasoning model output, and image upload for VLM/OCR models.

Document attachments support PDF, DOCX, PPTX, TXT, and MD. Attachments are accepted by filename extension. If the client reports a MIME type oMLX does not recognize, such as `application/octet-stream`, the converter MIME type is inferred from the extension.

<p align="center">
  <img src="docs/images/ScreenShot_2026-03-14_104350_610.png" alt="oMLX Chat" width="720">
</p>


### Model Downloader

Search and download models from HuggingFace directly in the admin dashboard, in MLX, GGUF or all formats. Browse model cards, then pick the files to download: an MLX checkpoint keeps the files it needs, and a GGUF brings its vision projector.

<p align="center">
  <img src="docs/images/downloader_omlx.png" alt="oMLX Model Downloader" width="720">
</p>

### Integrations

Set up OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, Pi, Oh My Pi, Mistral Vibe, and DeepSeek Harness directly from the admin dashboard with a single click. No manual config editing required.

<p align="center">
  <img src="docs/images/omlx_integrations.png" alt="oMLX Integrations" width="720">
</p>

`0mlx launch codex` and `0mlx launch codex_app` give Codex a catalog of every chat model on the server, so you switch models with `/model` or the app's model picker. `--model`, the saved Codex model, or the server default picks the starting model. This needs Codex 0.148 or newer; relaunch after you add or remove models.

`0mlx launch copilot` gives Copilot CLI a catalog of every chat model on the server, so you switch models with `/model`. `--model`, the saved Copilot model, or the server default picks the starting model. The catalog goes into Copilot's `providers.json` next to your other providers, and the file is kept at `0600` because it holds the server's API key. This needs Copilot CLI 1.0.83 or newer; relaunch after you add or remove models.

Install [Mistral Vibe](https://github.com/mistralai/mistral-vibe) 2.26.0 or newer with `uv tool install mistral-vibe`, then run `0mlx launch vibe` to select a local model, or `0mlx launch vibe --model <model-id>`. Vibe's provider, model, API-key reference and context window are configured for that process through its `VIBE_*` environment overrides. Existing `config.toml`, `VIBE_HOME`, tool permissions and cloud configuration are preserved. Pass Vibe arguments after `--`, for example `0mlx launch vibe --model <model-id> -- --resume`.

### Performance Benchmark

One-click benchmarking from the admin panel. Measures prefill (PP) and text generation (TG) tokens per second, with partial prefix cache hit testing for realistic performance numbers.

<p align="center">
  <img src="docs/images/benchmark_omlx.png" alt="oMLX Benchmark Tool" width="720">
</p>

### macOS Menubar App

Native Swift / SwiftUI menubar app (not Electron). Start, stop, and monitor the server without opening a terminal. Includes [local usage history](docs/usage-analytics.md) with per-model totals and an hourly heatmap, persistent serving stats (survives restarts), auto-restart on crash, and built-in auto-update.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.51.54.png" alt="oMLX Menubar Stats" width="400">
</p>

### API Compatibility

Drop-in replacement for OpenAI and Anthropic APIs. Supports streaming usage stats (`stream_options.include_usage`), llama.cpp-style prefill progress (`return_progress`), Anthropic adaptive thinking, and vision inputs (images as base64 or URL, video as base64).

| Endpoint | Description |
|----------|-------------|
| `POST /v1/chat/completions` | Chat completions (streaming) |
| `POST /v1/completions` | Text completions (streaming) |
| `POST /v1/messages` | Anthropic Messages API |
| `POST /v1/embeddings` | [Text and multimodal embeddings](#multimodal-embeddings) |
| `POST /v1/rerank` | Document reranking |
| `POST /v1/systemone` | Typed decisions with decision models or chat models (TypeSafe System One) |
| `GET /v1/models` | List available models |
| `GET /v1/models/{model_id}` | Retrieve one model |
| `POST /v1/audio/transcriptions` | Speech-to-text, including speaker labels when supported |
| `POST /tokenize`, `POST /detokenize` | vLLM-compatible tokenizer API (also under `/v1`); embedding models take `prompt` only |

The admin API for settings, models, downloads, quantization, and benchmarks takes the main API key as a Bearer token and also works in headless mode. See [Admin API](docs/admin-api.md).

#### Multimodal embeddings

For multimodal batches, `POST /v1/embeddings` aims to match the [OpenRouter embeddings contract](https://github.com/OpenRouterTeam/python-sdk/blob/46295ba3e889273023095bb8bf8cfc9c5ba58688/.speakeasy/in.openapi.yaml#L53802-L53899) for `input` objects with a `content` array. Each object produces one vector, in input order. A flat list of content parts still produces a single vector. Text inputs and the existing `items` field work as before.

This example produces two vectors, one for the caption and image together and one for the video. Replace the model ID and the base64 placeholders with your local model and media.

```json
{
  "model": "embeddinggemma-2",
  "input": [
    {"content": [
      {"type": "text", "text": "A cat at the window"},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
    ]},
    {"content": [
      {"type": "input_video", "input_video": {"data": "data:video/mp4;base64,...", "format": "mp4"}}
    ]}
  ]
}
```

Use inline base64 data URIs for images and videos. For audio, use `input_audio` with `data` and `format` on a model with audio enabled. Each item can include at most one image, one audio clip and one video, subject to model support. oMLX joins text parts with newlines and groups media by type. It does not preserve arbitrary interleaving or support OpenRouter's `input_file`, remote media URLs or local file paths.

#### Transcription with speaker labels

Select an installed speech model that supports timed speaker attribution, such as VibeVoice-ASR or Nemotron 3.5 Transcribe. Send a multipart request with the model ID from `GET /v1/models`:

```sh
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer $OMLX_API_KEY" \
  -F "file=@meeting.wav" \
  -F "model=$MODEL_ID" \
  -F "response_format=diarized_json" \
  -F "chunking_strategy=auto"
```

The response includes text, the audio duration, and one segment per speaker turn with `speaker`, `start`, `end`, and `text`. Speaker labels are local to the recording.

Streaming is not supported, and `chunking_strategy` must be `auto` or omitted; the whole file goes to the model. Models without timed speaker labels, including Nemotron checkpoints without the CTC alignment files, return HTTP 400.

### Tool Calling & Structured Output

Supports all function calling formats available in mlx-lm, JSON schema validation, and MCP tool integration. Tool calling requires the model's chat template to support the `tools` parameter. The following model families are auto-detected:

| Model Family | Format |
|---|---|
| Llama, Qwen, DeepSeek, etc. | JSON `<tool_call>` |
| Qwen3.5 Series, Raon-1 mini, Nemotron-Labs Dory2.0 | XML `<function=...>` |
| Gemma | `<start_function_call>` |
| GLM (4.7, 5) | `<arg_key>/<arg_value>` XML |
| MiniMax | Namespaced `<minimax:tool_call>` |
| Mistral | `[TOOL_CALLS]` |
| IFM K2 Horizon | XML or JSON inside `<ifm\|tool_calls>`. Requires `omlx[grammar]` |
| Kimi K2 | `<\|tool_calls_section_begin\|>` |
| Longcat | `<longcat_tool_call>` |

Models not listed above may still work if their chat template accepts `tools` and their output uses a recognized `<tool_call>` XML format. For tool-enabled streaming, assistant text is emitted incrementally while known tool-call control markup is suppressed from visible content; structured tool calls are emitted after parsing the completed turn.

When tools are combined with `response_format` or `structured_outputs`, models with declared tool-call markers can make tool calls before returning the final text answer in the requested format; `tool_choice="none"` disables them. Tool arguments retain the existing parser validation. JSON format instructions stay in the leading system message across tool turns, so clients do not need to repeat the schema in their prompt. Requests without tools, models without declared markers, and Inkling 2 and Harmony models, which write tool calls as separate messages, keep their existing prompt and grammar.

A bare JSON, EBNF, or regex grammar constrains the answer from the first generated token, so `thinking_budget` is ignored. Configure a compatible `reasoning_parser` to combine constrained output with a separate, budgeted reasoning phase. Several thinking model types need no setting: Qwen3, Qwen3.5, GLM-4.7 and 5, DeepSeek R1 and V3.1 to V4.1, MiniMax M2 and Kimi K2.5 take the matching structural tag when their chat template opens the reasoning block, as do Gemma 4 and MiniMax M3, and a prompt with a closed reasoning block is constrained directly. Templates that leave the model to open the block, such as the Qwen3 hybrid and GLM-4.5 and 4.6 ones, keep the bare grammar. Qwen4 (`qwen4_moe`) automatically uses its native `qwen4` structural tag when no parser is configured. It closes the reasoning block already opened by the chat encoder, including empty reasoning, and constrains the answer immediately after `</think>` without requiring padding newlines. `enable_thinking=false` or `reasoning_effort="off"` constrains the answer directly because the encoder prefills the closed block. Explicit parser selections take precedence.

## Models

Point `--model-dir` at a directory containing MLX-format model subdirectories. Two-level organization folders (e.g., `mlx-community/model-name/`) are also supported. GGUF files in these folders are listed one model per file and run on an [external engine](docs/Splash.md#gguf-models).

```
~/models/
├── Step-3.5-Flash-8bit/
├── Qwen3-Coder-Next-8bit/
├── gpt-oss-120b-MXFP4-Q8/
├── Qwen3.5-122B-A10B-4bit/
└── bge-m3/
```

Models are auto-detected by type. You can also download models directly from the admin dashboard.

| Type | Models |
|------|--------|
| LLM | Any model supported by [mlx-lm](https://github.com/ml-explore/mlx-lm) |
| VLM | Qwen3.5 Series, GLM-4V, Pixtral, and other [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) models |
| OCR | DeepSeek-OCR, DOTS-OCR, GLM-OCR |
| Embedding | BERT, BGE-M3, ModernBERT, EmbeddingGemma 2, Jina Embeddings v5 omni |
| Reranker | ModernBERT, XLM-RoBERTa |
| Decision | Clef, Clef-Flash, OpenJev, Decision 3.0 (d3, d3-flash, d3-mini, d3-nano, d3-lite, d3-edge), Perplexity Decider v1.3 |

## CLI Configuration

```bash
# Managed background server (Homebrew install)
0mlx start
0mlx stop
0mlx restart

# Start with default settings (memory guard tier = balanced, manage via admin UI)
0mlx serve --model-dir ~/models

# Choose a memory guard tier at startup
0mlx serve --model-dir ~/models --memory-guard safe

# Set a custom memory guard ceiling in GB
0mlx serve --model-dir ~/models --memory-guard-gb 48

# Enable SSD cache for KV blocks
0mlx serve --model-dir ~/models --paged-ssd-cache-dir ~/.omlx/cache

# Set in-memory hot cache size
0mlx serve --model-dir ~/models --hot-cache-max-size 20%

# Adjust max concurrent requests (default: 8)
0mlx serve --model-dir ~/models --max-concurrent-requests 16

# With MCP tools
0mlx serve --model-dir ~/models --mcp-config mcp.json

# HuggingFace mirror endpoint (for restricted regions)
0mlx serve --model-dir ~/models --hf-endpoint https://hf-mirror.com

# API key authentication
0mlx serve --model-dir ~/models --api-key your-secret-key
# Localhost-only: skip verification via admin panel global settings

# Network access requires authentication
0mlx serve --model-dir ~/models --host 0.0.0.0 --api-key your-secret-key

# Serve the API and dashboard over HTTPS on the configured host
0mlx serve --model-dir ~/models \
  --host 0.0.0.0 --api-key your-secret-key \
  --tls-port 8443 \
  --tls-cert ~/certs/chain.pem \
  --tls-key ~/certs/key.pem

# Inference and admin APIs only, without the web UI (not saved to settings)
0mlx serve --model-dir ~/models --headless
```

With TLS enabled, `--host` and `--tls-port` (default `8443`) serve HTTPS, and plain HTTP on `--port` moves to `127.0.0.1` for the macOS app and other local tools. `chain.pem` starts with the server certificate, then any intermediates. The certificate must list every DNS name or IP that remote clients use, and those clients need its CA in their trust store. TLS cannot be combined with distributed inference yet.

The default SSD cache limit, `auto`, uses 50% of the sum of free disk space and existing SSD cache files, including GDN sidecars. The budget is refreshed during use and does not shrink simply because the cache grows or the server restarts. Other disk usage can change the budget. Set `--paged-ssd-cache-max-size 20GB` for a fixed limit.

**Hot Cache Only** keeps cached vision features in memory and disables reads and writes in the `vision_features` SSD cache. Files saved before enabling this setting stay on disk.

Most settings can also be configured from the web admin panel at `/admin`. Settings are persisted to `~/.omlx/settings.json`, and CLI flags take precedence.
Set the main API key before changing the server host to a LAN address or `0.0.0.0`, or save both settings together. oMLX refuses to start on any non-loopback address without a main API key. "Disable all authentication" (`skip_api_key_verification`) turns off both inference and admin authentication, so it stays restricted to loopback-only binds.

For keyless inference on a network bind, turn on "Allow inference without API key" in the web admin settings or the Security screen of the macOS app. It sets `auth.allow_unauthenticated_inference`, defaults to `false`, and applies without a restart. This allows anyone who can reach the server to use inference (including stored Responses and audio), MCP tools, and web search. Web pages from other sites still need an API key for MCP tools, web search, and realtime audio. Management endpoints still require the main API key or an admin login.

<details>
<summary>Architecture</summary>

```
FastAPI Server (OpenAI / Anthropic API)
    │
    ├── EnginePool (multi-model, LRU eviction, TTL, manual load/unload)
    │   ├── BatchedEngine (LLMs, continuous batching)
    │   ├── VLMEngine (vision-language models)
    │   ├── EmbeddingEngine
    │   ├── RerankerEngine
    │   └── DecisionEngine
    │
    ├── ProcessMemoryEnforcer (total memory limit, TTL checks)
    │
    ├── Scheduler (FCFS, configurable concurrency)
    │   └── mlx-lm BatchGenerator
    │
    └── Cache Stack
        ├── PagedCacheManager (GPU, block-based, CoW, prefix sharing)
        ├── Hot Cache (in-memory tier, write-back)
        └── PagedSSDCacheManager (SSD cold tier, safetensors format)
```

</details>

## Development

### Build commands

| Command | What it does |
|---|---|
| `make install` | Editable install of the server and the web UI, then the native custom kernels |
| `make install-no-kernels` | The same without the kernels, for machines without full Xcode |
| `make mcp` | Add MCP (Model Context Protocol) support |
| `make dev` | Same as `make install`, with dev tools (`make dev-no-kernels` skips the kernels) |
| `make kernels` | Delete any built native custom kernels, compile them again in place, and check that each one loads |
| `make web` | Rebuild the web UI CSS and normalize the translation files |
| `make app` | Stage a runnable `oMLX.app` with freshly compiled native custom kernels |

The native custom kernels need full Xcode with the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`).

### CLI Server

```bash
git clone https://github.com/quicksilver-ai/omlx.git
cd omlx
make dev
pytest
```

### Full Apple Silicon Test Suite (Maintainers)

GitHub Actions CI runs Linux-only checks that need no Metal GPU (Quickpack packaging contracts and `qpk scan` on the closure archive, benchmark chart verification, web UI Node.js tests, and the API-only server smoke). Run the full Metal/Quicksilver unit suite on Apple Silicon macOS 27.2+ hardware before merging (warm the Harmony vocab cache once before parallel xdist workers start):

```bash
python -c "from openai_harmony import load_harmony_encoding; load_harmony_encoding('HarmonyGptOss')"
python -m pytest -m "not slow and not integration" -n 3 --dist loadgroup --no-loadscope-reorder
```

Known Quicksilver-specific expected failures (if any) are tracked in `tests/quicksilver_expected_failures.tsv`.

### Web UI

The web admin UI lives in `apps/omlx-web/` and ships in the same package, so `make dev` installs it too. After editing its templates, JavaScript, or translations, run `make web` to rebuild the CSS and normalize the translation files.

### macOS App

The native SwiftUI app lives at `apps/omlx-mac/`. Requires Xcode 26.5+ and Python 3.11+. venvstacks is declared as a dev dependency so `make dev` (or `uv sync --dev`) brings the pinned version in. The build script also falls back to `uvx venvstacks` or `pipx run venvstacks` if you prefer a host-global tool runner.

```bash
# Stage a runnable oMLX.app (xcodebuild + venvstacks Python layers + native kernels + ad-hoc sign)
make app

# Result lands at apps/omlx-mac/build/Stage/oMLX.app
open apps/omlx-mac/build/Stage/oMLX.app

# Force a fresh venvstacks rebuild (otherwise it's cached by fingerprint)
apps/omlx-mac/Scripts/build.sh release --rebuild-donor
```

First cold build takes 10–20 minutes (venvstacks Python layer assembly). Subsequent builds reuse the cached `packaging/_export/` and finish in about 4 minutes. See [packaging/README.md](packaging/README.md) for the layer configuration and [apps/omlx-mac/](apps/omlx-mac/) for the Swift sources.

## Contributing

Contributions are welcome! See [Contributing Guide](docs/CONTRIBUTING.md) for details.

- Bug fixes and improvements
- Performance optimizations
- Documentation improvements

## License

[Apache 2.0](LICENSE)

## Acknowledgments

- [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) by Apple
- [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) - Vision-language model inference on Apple Silicon
- [vllm-mlx](https://github.com/waybarrios/vllm-mlx) - oMLX started from vllm-mlx v0.1.0 and evolved significantly with multi-model serving, tiered KV caching, VLM with full paged cache support, an admin panel, and a macOS menu bar app
- [venvstacks](https://venvstacks.lmstudio.ai) - Portable Python environment layering for the macOS app bundle
- [mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings) - Embedding model support for Apple Silicon
- [dflash-mlx](https://github.com/bstnxbt/dflash-mlx) - Block diffusion speculative decoding on Apple Silicon
- [MTPLX](https://github.com/youssofal/mtplx) - Lightning MTP's verify-shape Metal kernels are powered by MTPLX by Youssof Altoukhi, which also inspired the depth-k pipeline
- [mlx-serve](https://github.com/ddalcu/mlx-serve) - Qwen GDN and QSA kernels (one via its mlxfast-challenge port) and the Linux helper's expert kernels and MLX CUDA patches are adapted from its MIT-licensed code
- [TensorFold](https://github.com/ashhart/TensorFold) - The Linux helper's sparse-attention and Gated DeltaNet CUDA kernels for MiniMax M3, GLM-5.3 and Qwen3.8 Flash-Next are adapted from its Apache-2.0 kernels
- [QTIP](https://arxiv.org/abs/2406.11235) - oQh builds on QTIP's trellis quantization for LLMs by Albert Tseng, Qingyao Sun, David Hou and Christopher De Sa
- [FITQ](https://github.com/Morrowmake/fitq) - oQh uses FITQ's trellis code types (spec by Morrowmake, CC BY 4.0), and its tile search rules and rounding are adapted from the FITQ converter (Apache-2.0) and rewritten for Metal
- [@robrrrrt](https://github.com/robrrrrt) - The shared oQh v2 expert offloader adapts the layout checks, slot cache and memory estimate from [Flint expert offload in #6404](https://github.com/jundot/omlx/pull/6404).
- [suntp/vllm-metal](https://github.com/suntp/vllm-metal) - Qwen4's packed QSA verify scoring and radix block selection kernels for batches beyond the Metal selector limit are adapted from suntp's Qwen4 work
- [Splash](https://github.com/incoai/splash) - The verify-shape linear and attention kernels and GGUF tokenizer loading are adapted from its Apache-2.0 code, and it can serve models as an external engine
- [SiliconScope](https://github.com/kennss/SiliconScope) - The menu bar statistics take their design and rendering approach from SiliconScope by Kennt Kim, which also inspired the energy-efficient re-render gating
- [m5gpu](https://github.com/beamivalice/m5gpu) - The GPU power limit writes the AGX GPU power target that m5gpu by beamivalice documented (`SetMaxGPUAbsolutePower` with `AbsoluteTarget`, and `-1000` to remove it)
- [vLLM](https://github.com/vllm-project/vllm) - The Nemotron-Labs Dory2.0 model code follows the Apache-2.0 implementation NVIDIA wrote for vLLM
- [ming-tts-serve](https://github.com/sbusso/ming-tts-serve) - Ming-3.0-tts's pipelined decode loop follows Stéphane Busso's ming-tts-serve, and its fused DiT kernels are adapted from ming-tts-serve's MIT-licensed `ming_fused.zig`
- [Wikipedia](https://www.wikipedia.org) - Parts of the built-in oQ and oQe calibration text are truncated excerpts of Wikipedia articles, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
