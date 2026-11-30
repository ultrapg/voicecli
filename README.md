# voicecli

> **Ultra-Fast, Native Dual-Engine Single-Binary TTS CLI (VoxCPM2 2B & Qwen3-TTS, Rust + C/C++ GGML)**  
> High-performance 48 kHz studio speech synthesis, natural-language Voice Design (`style`), Zero-Shot / Controllable / Ultimate Continuation Voice Cloning (`clone`), Built-In CustomVoice & 30-Language Direct TTS (`speak`), and Cached Voice Profiles (`profile`) with **zero Python runtime dependencies**, smart model auto-selection, in-process 7-tier SIMD acceleration, and an interactive real-time terminal progress UI.

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Linux%20x86__64-orange.svg)](#building-from-source)
[![Engine](https://img.shields.io/badge/Engine-GGML%20Native%20C%2B%2B17-green.svg)](#architecture-overview)
[![Python Free](https://img.shields.io/badge/Python-0%25%20(Completely%20Removed)-brightgreen.svg)](#the-re-engineering-python--pytorch-vs-native-ggml)

---

## What's New in v0.5.0

- **Native C++17 VoxCPM2 2B Engine (`engine/voxcpm2/`)**:
  - Adds complete first-class support for OpenBMB's **VoxCPM2 2B** architecture natively inside the single `voicecli` binary with **48 kHz studio output** and **zero Python or external `.so` dependencies**.
  - Implements all four MiniCPM-4 transformer stacks (28-layer Text-Semantic LM, 8-layer Residual Acoustic LM, 12-layer Local Encoder, and 12-layer Local DiT Flow-Matching Diffusion Transformer) plus the FSQ bottleneck (`scale=9`) and full AudioVAE V2 encoder/decoder.
  - **All VoxCPM2 Synthesis & Cloning Modes**:
    - **Direct Multilingual TTS (`speak` without `-S`)**: Supports 30 languages (`ar`, `cs`, `da`, `de`, `el`, `en`, `es`, `fi`, `fr`, `he`, `hi`, `it`, `ja`, `ko`, `km`, `lo`, `ms`, `my`, `nl`, `no`, `pl`, `pt`, `ru`, `sv`, `sw`, `th`, `tl`, `tr`, `vi`, `zh`) plus Chinese dialects natively.
    - **Voice Design (`style`)**: Natural-language vocal/style descriptions via `(description)text` prompting (`-p` is optional on VoxCPM2).
    - **Isolated Zero-Shot Cloning (`clone -a`)**: Clones speaker identity cleanly from 3–10 s reference audio without leaking reference prosody.
    - **Controllable Cloning (`clone -a ... -p "..."`)**: Combines reference voice identity with natural-language style/emotion direction.
    - **Ultimate / Continuation Cloning (`clone -a ... --ref-text "..." [--prompt-audio ...]`)**: Full semantic-acoustic continuation conditioning using the reference/prompt transcript and optional distinct continuation audio clip.
    - **Reusable Voice Profiles (`profile` / `--voice-profile` / `--save-profile`)**: Pre-extract and cache VoxCPM2 reference/continuation latent patches into compact binary `.vcp2` (`VCP2PROF`) or portable `.json` (`voxcpm2_profile_v1`) files.
    - **VoxCPM2 Controls**: `--steps` (CFM Euler steps, default `10`), `--cfg-scale` (CFG-Zero* guidance scale, default `2.0`, set `1.0` for unconditional fast path), `--seed` (deterministic reproducible RNG), and automatic badcase retry (opt-out via `--no-retry`).
  - **All 7 VoxCPM2 Quantizations**: `voxcpm2-q4` (`Q4_K`, recommended CPU default), `voxcpm2-q3` (`Q3_K`), `voxcpm2-q5` (`Q5_K`), `voxcpm2-q6` (`Q6_K`), `voxcpm2-q8` (`Q8_0`), `voxcpm2-f16` (`F16`), and `voxcpm2-bf16` (`BF16`), with automatic Hugging Face download & fallback mirror (`NANI-Nithin/VoxCPM2-GGUF` & `audio-cpp/audio.cpp-gguf`).
- **VoxCPM2 CPU Performance Optimizations**:
  - **Padded 12-Token Unrolled CFM Supergraph**: Unrolls all active Sway-sampled Euler steps into a single cached GGML compute graph and pads the 11-token DiT prefix (`[mu_lm, mu_res, t_emb, cond(4), x(4)]`) with a 12th masked token (`attn_mask` `-inf`), eliminating GGML `nr % 4` GEMV tail passes (`M=24` / `M=12`).
  - **Fused QKV & SwiGLU Projections + Multi-Threaded `q4_K_8x8` Repacking**: Fuses projections across all 60 transformer layers, repacks weights across CPU worker threads directly from zero-copy `mmap`, and immediately evicts source mmap pages via `MADV_DONTNEED`.
  - **Double-Precision WeightNorm-Folded AudioVAE V2**: Folds WeightNorm in `f64`, runs `F16` GEMM transposed-conv kernels by default (~68 dB SNR vs F32, 1.6x faster; `VOICECLI_VAE_F32=1` override), dispatches AVX-512/AVX2/scalar `Snake1d` fused with `sr_cond`, and runs stateful 16-frame offline / 4-frame streaming tiled decoding.
  - **Embedded SentencePiece BPE & 512-Phase Resampler**: Parses GGUF `audiocpp.embedded_files` (`config.json` + `tokenizer.json`) with `_audiocpp.<idx>` tensor-name restoration, 4-block CJK character splitting, and high-precision 16 kHz reference resampling.
- **Unified Dual-Engine Model Discovery & Non-Interactive Safety (`src/models.rs`)**:
  - Pure-Rust GGUF header metadata inspection distinguishes VoxCPM2 (`audiocpp.model_spec.family = voxcpm2`) and Qwen3-TTS (`VoiceDesign`, `Base`, `CustomVoice`, excluding tokenizers) in milliseconds.
  - **Smart Auto-Selection** when `-m/--model` is omitted:
    - Persistent default (`settings.json` `default_model`, `VOICECLI_DEFAULT_MODEL`, `VOICECLI_MODEL`, or `voicecli models --set-default <MODEL>`) is used first if compatible.
    - Otherwise scans installed compatible models: **`1` installed → auto-selected automatically**; **`>1` installed → interactive numbered menu**; **`0` installed → interactive downloadable presets menu with auto-download**.
  - **Never Hangs in Non-Interactive Environments**: Automatically detects `!stdin.is_terminal() || !stderr.is_terminal() || --non-interactive || VOICECLI_NON_INTERACTIVE=1 || CI` and fails fast with exit code `2` and actionable instructions instead of blocking on `stdin`.

---

## Previous Releases

<details>
<summary><strong>v0.4.0 — 7-Tier Multi-ISA Dispatch, 3.0x–4.8x Qwen3-TTS Speedup & Up to 98% Lower Peak RAM</strong></summary>

- **7-Tier Multi-ISA Runtime x86_64 Dispatch + ARM64 NEON (`build.rs`, `src/cpu_dispatch.c`)**:
  - Embeds seven symbol-isolated GGML CPU backends inside a single portable executable (`AVX-512 BF16+VNNI+VBMI`, `AVX-512 VNNI+VBMI`, `AVX-512`, `AVX2+AVX-VNNI`, `AVX2+FMA+F16C`, `SSE4.2`, and universal `Baseline x86-64 SSE2`), plus ARM64 `NEON` / `dotprod` / `fp16` support.
  - Enables `llamafile` `tinyBLAS` SGEMM, `GGML_CPU_REPACK` (`q4_K_8x8` / `q8_0_x8`), native low-latency `ggml_threadpool` (zero `libgomp.so`), and hardware SIMD `BF16` kernels.
- **Qwen3-TTS Pipeline Acceleration**: Zero-copy `mmap` + `MADV_DONTNEED`, fused QKV & SwiGLU + 15-step Code Predictor supergraph, stateful 16-frame causal tiled 12Hz vocoder + AVX-512/AVX2/SSE2/NEON `SnakeBeta`, `<50 ms` header-only `speak --list-speakers`, and 3-phase terminal progress bar.

</details>

<details>
<summary><strong>v0.3.1 & v0.3.0 — Portable SSE2 Baseline Safety, Full-ICL Cloning, Piping & Streaming</strong></summary>

- Eliminated host-specific `-march=native` leaks from `.init_array` global constructors so binaries compiled on AVX-512 build hosts run reliably on older x86_64 CPUs.
- Added Full-ICL cloning (`--ref-text` / `--ref-file`), cached voice profiles, built-in CustomVoice speakers (`speak`), Unix `stdin`/`stdout` (`-o -`) piping, `--stream`, O(1) prefix-sum SOLA time-stretching with Hann crossfading, peak normalization (`--normalize`), `--clean-markdown`, and atomic `.part` -> `.gguf` downloads.

</details>

---

## Table of Contents

- [Overview](#overview)
- [The Re-Engineering: Python / PyTorch vs. Native GGML](#the-re-engineering-python--pytorch-vs-native-ggml)
- [Architecture Overview](#architecture-overview)
- [Measured CPU Benchmarks](#measured-cpu-benchmarks)
- [Quick Start](#quick-start)
- [CLI Usage & Command Reference](#cli-usage--command-reference)
  - [1. Voice Design (`voicecli style`)](#1-voice-design-voicecli-style)
  - [2. Zero-Shot, Controllable & Ultimate Voice Cloning (`voicecli clone`)](#2-zero-shot-controllable--ultimate-voice-cloning-voicecli-clone)
  - [3. Direct Multilingual TTS & CustomVoice Speakers (`voicecli speak`)](#3-direct-multilingual-tts--customvoice-speakers-voicecli-speak)
  - [4. Reusable Voice Profiles (`voicecli profile`)](#4-reusable-voice-profiles-voicecli-profile)
  - [5. Model Management, Auto-Selection & Defaults (`voicecli models`)](#5-model-management-auto-selection--defaults-voicecli-models)
- [Configuration & Environment Variables](#configuration--environment-variables)
- [Supported Models & Quantization Presets](#supported-models--quantization-presets)
  - [VoxCPM2 2B Presets (Single GGUF, 48 kHz, 30 Languages)](#voxcpm2-2b-presets-single-gguf-48-khz-30-languages)
  - [Qwen3-TTS Presets (24 kHz)](#qwen3-tts-presets-24-khz)
- [Building from Source](#building-from-source)
- [License & Acknowledgments](#license--acknowledgments)

---

## Overview

`voicecli` is a high-performance standalone command-line interface combining **two native GGML inference engines** inside a single portable executable:

| Engine | Parameters | Sample Rate | Key Capabilities | Ideal Use Case |
| :--- | :---: | :---: | :--- | :--- |
| **VoxCPM2** | **2B** (`Q3_K`–`BF16`) | **48 kHz** | Direct 30-language TTS (+ Chinese dialects), natural-language Voice Design, Isolated / Controllable / Ultimate Continuation Cloning, `.vcp2` / `.json` profiles | Highest acoustic fidelity (48 kHz), studio cloning, multilingual synthesis, direct prompt-driven generation |
| **Qwen3-TTS** | **0.6B / 1.7B** (`Q4_K_M`–`BF16`) | **24 kHz** | Named CustomVoice speakers (`Vivian`, `Ryan`, ...), Voice Design, Zero-Shot & Full-ICL Cloning, `.q3vp` / `.bin` / `.json` profiles | Fast CPU synthesis (up to 0.63x RT on 2 cores), compact RAM footprint (`<800 MiB` on `tiny`), named preset speakers |

---

## The Re-Engineering: Python / PyTorch vs. Native GGML

| Metric / Feature | Typical Python / PyTorch Stack | Native `voicecli` (`v0.5.0`) |
| :--- | :--- | :--- |
| **Runtime Dependencies** | Python 3.11, PyTorch, Torchaudio, Transformers, CUDA/OpenMP | **None** (Zero Python, zero `libgomp`, standard `libc`/`libstdc++`/`libm`/`libgcc_s` only) |
| **Model Support** | Single precision or complex Python wrappers | **Dual-Engine (`VoxCPM2 2B` 48 kHz + `Qwen3-TTS` 24 kHz)** across `Q3_K`..`BF16` |
| **Cold-Start Time** | 10 – 20+ seconds (Python + Torch import) | **Zero-copy `mmap` + multi-threaded weight repack** |
| **Hardware Acceleration** | Host-bound PyTorch CPU or GPU required | **7-Tier Runtime x86_64 CPU Dispatch + ARM64 NEON + `tinyBLAS` + `CPU_REPACK`** |
| **CLI Automation** | Blocking scripts / fragile paths | **Smart 0/1/N model discovery, `--non-interactive` exit code 2, `stdin`/`stdout` WAV piping** |

---

## Architecture Overview

```
+-----------------------------------------------------------------------------+
|                             voicecli Single Binary                          |
|                                                                             |
|  +-----------------------------------------------------------------------+  |
|  |                    Rust Frontend & Model Manager                      |  |
|  |  - clap CLI (`style`, `clone`, `speak`, `profile`, `models`)          |  |
|  |  - Pure-Rust GGUF header metadata classifier & smart 0/1/N resolver   |  |
|  |  - Interactive prompt / TTY-safe non-interactive CI fail-fast (rc=2)  |  |
|  |  - Sentence/clause auto-chunker, Markdown cleaner, stdin piping       |  |
|  +-----------------------------------+-----------------------------------+  |
|                                      |                                      |
|                                      v (Unified C Bridge: src/model.c)      |
|  +-----------------------------------+-----------------------------------+  |
|  |               Dual-Engine C Dispatch & Audio Pipeline                 |  |
|  |  - Unified atomic mirror-aware HF GGUF downloader (.part -> .gguf)    |  |
|  |  - O(1) prefix-sum SOLA time-stretching + Hann crossfade              |  |
|  |  - -1.0 dBFS normalizer, 64 KB buffered 24/48 kHz WAV & stdout writer |  |
|  +-------------------+-----------------------------------+---------------+  |
|                      |                                   |                  |
|                      v                                   v                  |
|  +-------------------------------+   +-----------------------------------+  |
|  |   VoxCPM2 2B Native C++17     |   |      Qwen3-TTS Native C++         |  |
|  |  (engine/voxcpm2/)            |   |  (engine/ + external/qwen3-tts)   |  |
|  |  - SentencePiece BPE + 4-blk  |   |  - 151,676-token BPE Tokenizer    |  |
|  |    CJK splitting              |   |  - 1.7B / 0.6B Talker + 15-step   |  |
|  |  - 28L TSLM + 8L RALM + FSQ   |   |    Code Predictor supergraph      |  |
|  |  - 12L LocEnc + padded 12L    |   |  - 12Hz Tiled Vocoder (24 kHz)    |  |
|  |    unrolled CFM LocDiT        |   |  - ECAPA-TDNN + Full-ICL Encoder  |  |
|  |  - 48 kHz AudioVAE V2         |   |                                   |  |
|  +---------------+---------------+   +-----------------+-----------------+  |
|                  +-------------------+-----------------+                    |
|                                      v                                      |
|  +-----------------------------------------------------------------------+  |
|  |     7-Tier Symbol-Isolated GGML CPU Backends (src/cpu_dispatch.c)     |  |
|  |  AVX-512-BF16 | AVX-512-VNNI | AVX-512 | AVX2-VNNI | AVX2 | SSE4.2 | x64 |
|  +-----------------------------------------------------------------------+  |
+-----------------------------------------------------------------------------+
```

---

## Measured CPU Benchmarks

Measured on a **2-core AMD EPYC-Genoa Linux host** (`AVX-512 BF16 + VNNI + VBMI`, 2 CPU threads) using the identical prompt:  
`"The quick brown fox jumps over the lazy dog near the quiet river bank."` (`--seed 42` for VoxCPM2).

| Model Preset | Configuration | Output Rate | Audio Dur | Synth Time | Wall Time | Speed (RTF) | Peak RSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`voxcpm2-q4`** | VoxCPM2 2B `Q4_K`, default (`--steps 10 --cfg-scale 2.0`) | 48 kHz | 5.44 s | 24.16 s | 27.50 s | **0.23x RT** | 1,826 MiB |
| **`voxcpm2-q4`** | VoxCPM2 2B `Q4_K`, fast (`--steps 6 --cfg-scale 2.0`) | 48 kHz | 5.60 s | 17.34 s | 21.07 s | **0.32x RT** | 1,834 MiB |
| **`voxcpm2-q4`** | VoxCPM2 2B `Q4_K`, CFG-off (`--steps 10 --cfg-scale 1.0`) | 48 kHz | 10.40 s | 32.23 s | 35.53 s | **0.32x RT** | 1,827 MiB |
| **`voxcpm2-q8`** | VoxCPM2 2B `Q8_0`, default (`--steps 10 --cfg-scale 2.0`) | 48 kHz | 5.76 s | 44.88 s | 57.36 s | **0.13x RT** | 2,354 MiB |
| **`q4`** | Qwen3-TTS 1.7B `Q4_K_M`, CustomVoice (`-S Vivian`) | 24 kHz | 5.60 s | 10.22 s | 16.78 s | **0.55x RT** | 1,346 MiB |
| **`tiny`** | Qwen3-TTS 0.6B `Q4_K_M`, CustomVoice (`-S Vivian`) | 24 kHz | 5.20 s | 8.32 s | 11.09 s | **0.63x RT** | 797 MiB |

*Note on `voxcpm2-q4` (`Q4_K`) vs `voxcpm2-q8` (`Q8_0`)*: On x86_64 CPUs, GGML `CPU_REPACK` (`q4_K_8x8` SIMD interleaved layout) accelerates `Q4_K` heavily (`prefill=0.30s`, `ar_lm=2.10s`, `vocode=1.29s` on `voxcpm2-q4`), making `voxcpm2-q4` the recommended CPU default with near-reference audio quality. Native `CPU_REPACK` for `Q8_0` in GGML targets ARM NEON / RISC-V, so `voxcpm2-q8` falls back to standard `Q8_0` GEMV kernels on x86_64.

---

## Quick Start

### 1. Download a Model (e.g. VoxCPM2 2B Q4_K)
```bash
# Interactive setup or explicit preset download:
./voicecli models --download voxcpm2-q4

# Or download both VoxCPM2 and Qwen3-TTS:
./voicecli models --download tiny
```

### 2. Direct Speech Synthesis (`speak`)
If only one compatible model is installed in `models/`, you don't even need `-m`:
```bash
# VoxCPM2 direct 48 kHz multilingual TTS (auto-infers language):
./voicecli speak -m voxcpm2-q4 -t "Hello world! Hallo Welt! 你好世界！" -o hello.wav

# Fast 6-step mode on CPU:
./voicecli speak -m voxcpm2-q4 --steps 6 --seed 42 -t "Fast studio synthesis on CPU." -o fast.wav

# Qwen3-TTS named speaker:
./voicecli speak -m tiny -S Vivian -t "Hello from Qwen3-TTS!" -o vivian.wav
```

### 3. Voice Design (`style`)
```bash
# VoxCPM2 natural-language Voice Design:
./voicecli style -m voxcpm2-q4 \
  -p "Warm baritone male voice, calm and articulate" \
  -t "Welcome to native VoxCPM2 voice design in VoiceCLI." \
  -o designed.wav

# Qwen3-TTS VoiceDesign:
./voicecli style -m q4 \
  -p "gender: Male. pitch: Low." \
  -t "Hello from Qwen3-TTS." \
  -o qwen_designed.wav
```

### 4. Voice Cloning (`clone`) & Reusable Profiles (`profile`)
```bash
# Isolated Zero-Shot Cloning (VoxCPM2):
./voicecli clone -m voxcpm2-q4 -a reference.wav -t "Speaking in the cloned voice." -o cloned.wav

# Controllable Cloning (Reference Voice + Style Prompt, VoxCPM2):
./voicecli clone -m voxcpm2-q4 -a reference.wav \
  -p "Excited, energetic delivery" \
  -t "Controllable cloning combines voice identity with style direction!" -o ctrl.wav

# Ultimate / Continuation Cloning (Reference + Transcript [+ optional --prompt-audio], VoxCPM2):
./voicecli clone -m voxcpm2-q4 -a reference.wav \
  --ref-text "Exact transcript spoken in the reference clip." \
  -t "Continuing seamlessly with matching cadence and tone." \
  --save-profile my_voice.vcp2 \
  -o ultimate.wav

# Reuse cached profile (.vcp2, .json, or .q3vp/.bin) without re-encoding reference audio:
./voicecli clone -m voxcpm2-q4 --voice-profile my_voice.vcp2 -t "Instant cached clone." -o instant.wav
```

### 5. Unix Stdin/Stdout Piping & CI-Safe Usage
```bash
# Read text from stdin and stream WAV bytes to stdout:
echo "Unix pipes work end to end." | ./voicecli speak -m voxcpm2-q4 -o - | ffplay -autoexit -nodisp -

# Fail fast with exit code 2 instead of hanging when multiple/no models match:
./voicecli speak --non-interactive -t "Automated pipeline check" -o check.wav
```

---

## CLI Usage & Command Reference

```
Usage: voicecli <COMMAND>

Commands:
  style    Generate speech using natural-language Voice Design descriptions (optional -p on VoxCPM2)
  clone    Clone a voice from a 3-10s reference audio file or cached voice profile
  speak    Generate speech directly (VoxCPM2) or with named Qwen3-TTS CustomVoice speakers
  profile  Pre-extract and save a reusable voice profile (.vcp2 / .json / .bin) from reference audio
  models   Show system info, installed models, default model config, or download GGUF models
  help     Print this message or the help of the given subcommand(s)
```

### Shared Synthesis Options (`style`, `clone`, `speak`)

| Flag | Short | Default | Description |
| :--- | :---: | :---: | :--- |
| `--text <TEXT>` | `-t` | *None* | Input text to synthesize (use `-` for stdin). |
| `--file <PATH>` | `-f` | *None* | Path to a `.txt` or `.md` file (use `-` for stdin). |
| `--stdin` | | `false` | Explicitly read input text from `stdin`. |
| `--output <PATH>` | `-o` | `*.wav` | Output `.wav` path, or `-` to stream WAV bytes to `stdout`. |
| `--model <PRESET>` | `-m` | *Auto / Default* | Preset (`voxcpm2-q4`, `q4`, `tiny`, ...), GGUF filename, or path. |
| `--speed <FLOAT>` | `-s` | `1.0` | Pitch-preserving SOLA speech speed multiplier (`0.25` to `3.0`). |
| `--lang <CODE>` | `-l` | `auto` | Language (`auto`, `en`, `de`, `fr`, `es`, `it`, `pt`, `zh`, `ja`, `ko`, `ru`; auto-inferred by VoxCPM2). |
| `--chunk` | | *Auto >800c* | Split text into natural sentence chunks and stitch seamlessly. |
| `--no-chunk` | | `false` | Disable automatic chunking even for long texts (>800 chars). |
| `--chunk-size <N>` | | `600` | Target maximum characters per chunk when chunking is active. |
| `--threads <N>` | `-j` | `0` (Auto) | CPU threads for GGML inference. |
| `--temperature <F>` | | `0.9` / `1.0` | Sampling temperature (`0.9` Qwen3-TTS, `1.0` VoxCPM2 CFM). |
| `--cfg-scale <F>` | | `2.0` | Classifier-Free Guidance scale (VoxCPM2; `1.0` disables CFG). |
| `--steps <N>` | | `10` | CFM Euler diffusion steps (VoxCPM2; e.g. `6` for ~35% faster CPU). |
| `--seed <N>` | | `-1` | Fixed RNG seed for reproducible VoxCPM2 synthesis (`-1` = random). |
| `--no-retry` | | `false` | Disable automatic badcase retry on anomalously long VoxCPM2 outputs. |
| `--non-interactive`| | `false` | Never prompt interactively for model selection/download (exit code `2`). |
| `--top-p <F>` | | `1.0` | Nucleus sampling threshold (Qwen3-TTS). |
| `--top-k <N>` | | `50` | Top-k candidate count (Qwen3-TTS). |
| `--repetition-penalty <F>` | | `1.05` | Repetition penalty (Qwen3-TTS). |
| `--max-tokens <N>` | | `4096` / `0` | Maximum audio tokens/patches per pass. |
| `--stream` | | `false` | Low-latency streaming vocoder synthesis (AudioVAE V2 4-frame / 12Hz streaming). |
| `--stream-chunk-sec <F>` | | `1.0` | Streaming chunk window in seconds. |
| `--normalize` | | `false` | Peak-normalize output audio to `-1.0 dBFS`. |
| `--play` | | `false` | Auto-play output via `pw-play`, `paplay`, `aplay`, or `ffplay`. |
| `--clean-markdown` | | `false` | Strip Markdown headers, emphasis, and code fences before speaking. |

### 1. Voice Design (`voicecli style`)
- Requires `-p <PROMPT>` on Qwen3-TTS (`VoiceDesign` model); `-p` is optional on VoxCPM2 (omit for direct neutral TTS).

### 2. Zero-Shot, Controllable & Ultimate Voice Cloning (`voicecli clone`)
- `--audio-in <PATH>` (`-a`): Reference audio (`.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`; resampled automatically to 16 kHz for VoxCPM2 / 24 kHz for Qwen3-TTS).
- `--prompt <TEXT>` (`-p`): Style/emotion guidance for **VoxCPM2 Controllable Cloning**.
- `--ref-text <TEXT>` / `--ref-file <PATH>`: Reference/continuation transcript enabling **VoxCPM2 Ultimate Cloning** or **Qwen3-TTS Full-ICL**.
- `--prompt-audio <PATH>`: Distinct continuation audio clip for combined ref + continuation cloning in VoxCPM2.
- `--save-profile <PATH>` / `--voice-profile <PATH>`: Save or reuse pre-encoded profiles (`.vcp2`, `.json`, `.q3vp`, `.bin`).

### 3. Direct Multilingual TTS & CustomVoice Speakers (`voicecli speak`)
- On **VoxCPM2**: Omit `-S` to synthesize speech directly from text in any of 30 supported languages; optionally combine with `-p` for style steering.
- On **Qwen3-TTS**: Pass `-S <SPEAKER>` (`Vivian`, `Ryan`, `Serena`, `Dylan`, `Aiden`, `Eric`, `Ono_Anna`, `Sohee`, `Uncle_Fu`) and/or `--list-speakers`.

### 4. Reusable Voice Profiles (`voicecli profile`)
- Extracts a voice profile once without synthesizing audio (`format` inferred from output extension: `.vcp2` / `.q3vp` / `.bin` for compact binary, `.json` for portable JSON):
```bash
voicecli profile -m voxcpm2-q4 -a reference.wav -o my_voice.vcp2
voicecli profile -m voxcpm2-q4 -a reference.wav -o my_voice.json
voicecli profile -m voxcpm2-q4 -a reference.wav --prompt-audio cont.wav --ref-text "Continuation transcript" -o ultimate.vcp2
```

### 5. Model Management, Auto-Selection & Defaults (`voicecli models`)
```bash
# Inspect hardware SIMD tier, default model, installed GGUFs, and downloadable presets:
voicecli models

# Pre-download any preset:
voicecli models --download voxcpm2-q4
voicecli models --download q4

# Set or clear persistent default model in settings.json:
voicecli models --set-default voxcpm2-q4
voicecli models --clear-default
```

**Model Resolution Precedence:**
1. Explicit CLI flag `-m <PRESET | FILENAME | PATH.gguf>`
2. Configurable default (`VOICECLI_DEFAULT_MODEL`, `VOICECLI_MODEL`, or `default_model` in `settings.json`)
3. Legacy per-command Qwen3-TTS overrides (`VOICECLI_MODEL_NAME_STYLE`, `_CLONE`, `_SPEAK`)
4. Smart directory discovery in `VOICECLI_MODEL_DIR` (`models/`):
   - **1 compatible model installed** → auto-selected silently.
   - **>1 compatible models installed** → interactive selection prompt (or exit code `2` if non-interactive).
   - **0 compatible models installed** → interactive download menu (or exit code `2` if non-interactive).

---

## Configuration & Environment Variables

| Variable | Purpose |
| :--- | :--- |
| `VOICECLI_MODEL_DIR` | Override model directory path (default: `models/`) |
| `VOICECLI_DEFAULT_MODEL` / `VOICECLI_MODEL` | Override persistent `default_model` (`voxcpm2-q4`, `tiny`, filename, or GGUF path) |
| `VOICECLI_NON_INTERACTIVE=1` | Force non-interactive fail-fast behavior (exit code `2` on ambiguous/missing model) |
| `VOICECLI_SIMD` | Force x86_64 GGML ISA tier (`x64`, `sse42`, `avx2`, `avx2_vnni`, `avx512`, `avx512_vnni`, `avx512_bf16`) |
| `VOICECLI_DEBUG=1` | Print detailed per-stage VoxCPM2 / Qwen3-TTS timing and GGML repack diagnostics |
| `VOICECLI_VAE_F32=1` | Run AudioVAE V2 transposed convs in F32 instead of default F16 GEMM |
| `VOICECLI_MODEL_NAME_{STYLE,CLONE,SPEAK}` | Legacy per-command Qwen3-TTS model filename overrides |

Default `settings.json` ships with `"default_model": ""` so smart auto-discovery works immediately out of the box.

---

## Supported Models & Quantization Presets

### VoxCPM2 2B Presets (Single GGUF, 48 kHz, 30 Languages)

Downloaded automatically from [`NANI-Nithin/VoxCPM2-GGUF`](https://huggingface.co/NANI-Nithin/VoxCPM2-GGUF) (with fallback mirror on [`audio-cpp/audio.cpp-gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf)):

| Preset (`-m`) | GGUF Filename | Size | Notes |
| :--- | :--- | :---: | :--- |
| **`voxcpm2-q4`** *(recommended)* | `voxcpm2-Q4_K.gguf` | 1.89 GB | Best CPU speed/quality balance (`q4_K_8x8` repacked) |
| **`voxcpm2-q3`** | `voxcpm2-Q3_K.gguf` | 1.60 GB | Ultra-compact footprint |
| **`voxcpm2-q5`** | `voxcpm2-Q5_K.gguf` | 2.15 GB | Higher 5-bit weight precision |
| **`voxcpm2-q6`** | `voxcpm2-Q6_K.gguf` | 2.44 GB | Near-lossless 6-bit weights |
| **`voxcpm2-q8`** | `voxcpm2-Q8_0.gguf` | 2.96 GB | 8-bit reference precision |
| **`voxcpm2-f16`** | `voxcpm2-F16.gguf` | 4.77 GB | Unquantized FP16 weights |
| **`voxcpm2-bf16`** | `voxcpm2-BF16.gguf` | 4.77 GB | Unquantized BF16 weights |

### Qwen3-TTS Presets (24 kHz)

Downloaded automatically from [`Serveurperso/Qwen3-TTS-GGUF`](https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF) alongside `qwen-tokenizer-12hz-BF16.gguf`:

| Preset (`-m`) | Voice Design (`style`) | Voice Clone (`clone`) | CustomVoice (`speak`) | Approx. Size |
| :--- | :--- | :--- | :--- | :---: |
| **`bf16`** | `qwen-talker-1.7b-voicedesign-BF16.gguf` | `qwen-talker-1.7b-base-BF16.gguf` | `qwen-talker-1.7b-customvoice-BF16.gguf` | ~3.8 GB |
| **`q8`** | `qwen-talker-1.7b-voicedesign-Q8_0.gguf` | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | ~2.1 GB |
| **`q4`** | `qwen-talker-1.7b-voicedesign-Q4_K_M.gguf` | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | ~1.3 GB |
| **`0.6b-bf16`** | `qwen-talker-1.7b-voicedesign-BF16.gguf` | `qwen-talker-0.6b-base-BF16.gguf` | `qwen-talker-0.6b-customvoice-BF16.gguf` | ~1.7 GB |
| **`0.6b` / `fast`** | `qwen-talker-1.7b-voicedesign-Q8_0.gguf` | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | ~0.9 GB |
| **`0.6b-q4` / `tiny`**| `qwen-talker-1.7b-voicedesign-Q4_K_M.gguf` | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | ~0.6 GB |

---

## Building from Source

```bash
# Clone repository
git clone https://github.com/ultrapg/voicecli.git
cd voicecli

# Build portable bundle (clones external/qwen3-tts automatically if absent)
./create_portable.sh
```

Or build and test directly with Cargo:
```bash
git clone --recursive https://github.com/Danmoreng/qwen3-tts.cpp.git external/qwen3-tts
RUSTFLAGS="-C target-cpu=x86-64" cargo build --release
cargo test
bash tests/run_cpp_tests.sh

# Optional: build strictly for your local host CPU (-march=native) instead of portable multi-ISA
VOICECLI_NATIVE=1 cargo build --release
```

---

## License & Acknowledgments

- **License**: Licensed under the [GNU General Public License v3.0](LICENSE).
- **VoxCPM2**: Developed by OpenBMB ([OpenBMB/VoxCPM](https://github.com/OpenBMB/VoxCPM), Hugging Face [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2)); native GGUF inference architecture informed by OpenBMB & `audio.cpp` conventions.
- **Qwen3-TTS**: Developed and trained by Alibaba Cloud / Qwen Team (`qwen3-tts.cpp` by Danmoreng).
- **GGML**: Tensor library developed by Georgi Gerganov and the GGML community.
