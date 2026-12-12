---
title: How much RAM does a local coding model need on a Mac?
description: Weights, KV cache, prompt cache and measured peaks for five models on a 128 GB Mac, plus per-tier estimates and a memory calculator.
nav:
order:
---
# How Much RAM Does a Local Coding Model Need on a Mac?

The question looks like a lookup table — model size, quantization, done. It isn't, because the honest answer changes with the context length you actually use and with what else the Mac is doing. What follows is the arithmetic that predicts the bill before you download 20 GB, plus measurements from the machine I develop [MLX Stack](https://github.com/mukhanov/mlx-stack) on: where the memory goes, what peaked, and what that implies for 16–128 GB Macs.

## "It loaded" is not "it is usable"

A model that finishes loading has only proven the weights fit. Three things break later:

- **Swap.** On unified memory the GPU driver wires what it needs; if weights plus caches plus your IDE exceed RAM, macOS starts swapping and decode speed falls off a cliff — quietly, with no error anywhere.
- **KV cache growth.** Attention keeps a key/value entry per token. A coding agent refilling a 32K-token prompt every turn allocates that cache again and again. A model that loaded fine at 8K can be the thing that tips a 16 GB Mac into swap at 64K.
- **The prompt cache.** mlx-lm's server can keep recent prompt KV resident so repeated agent turns skip prefill. It is the difference between a 2-second and a 2-minute first token on long prompts — and it is memory you must budget, not a free win.

## Where the memory goes

Four terms, in the order they bite:

**Weights.** Roughly the file size on disk. The quantization table MLX Stack's catalog uses (ported from `llmfit`, in `Backend/local_llm/llmfit.py`): 4-bit ≈ 0.55 bytes per weight, 6-bit ≈ 0.80, 8-bit ≈ 1.05, 16-bit 2.0. So a 27B at 4-bit is about 27 × 0.55 ≈ 14.9 GB before anything else.

**KV cache.** When the architecture is known, the exact per-token cost is `2 (K and V) × KV heads × head dim × layers × 2 bytes (fp16)` per token — hybrid architectures count only their full-attention layers. Without geometry, the fallback heuristic is 8 KB per token per billion parameters. KV quantization scales the term linearly (8-bit halves it, 4-bit quarters it). Context is clamped to 4,096–262,144 tokens.

**Prompt cache.** Capped at the smaller of 75% of RAM and 95% of the 16 GiB default limit — 15.2 GiB at the top.

**Reserve.** `max(2 GiB, 10% of the RAM available to the launch)` stays untouched so the Mac keeps running. The catalog's own RAM estimate adds a fixed 0.5 GB process overhead.

Fit, then, is `weights + KV(bits, ctx) + prompt cache + 0.5 ≤ RAM − max(2 GiB, 10% RAM)`. The forecast MLX Stack shows before every load is this arithmetic without the catalog's 0.5 GB term, measured against the memory available to the launch (`Sources/MemoryBudget.swift`); the form above, with the whole machine taken as available, is what the web calculator at [mukhanov.github.io/mlx-stack/memory.html](https://mukhanov.github.io/mlx-stack/memory.html) once the site is up — the page is [the memory calculator](https://github.com/mukhanov/mlx-stack/blob/main//memory.html) in the repo.

## What I measured

Everything below is from [benchmarks/](https://github.com/mukhanov/mlx-stack/blob/main/benchmarks/README.md) (method, raw records in `benchmarks/results/`): one Apple M5 Max, 128 GB, 18 cores, macOS 27.2.1, AC power, mlx-lm 0.32.0, llama-server build 13032, temperature 0, one request at a time, no prompt-cache reuse between measured requests. A fixed workload per cell: a ~20-token short prompt and a long prompt sized to `ctx − 512` tokens, 256 output tokens.

| Model (quantization) | Backend | Size on disk | Ctx | Peak RSS | Swap Δ |
|---|---|---:|---:|---:|---:|
| Qwen3-0.6B (4-bit) | MLX | 0.33 GiB | 8K | 0.62 GiB | 0.0 |
| Qwen3-0.6B (4-bit) | MLX | 0.33 GiB | 32K | 0.63 GiB | 0.0 |
| gemma-4-12b-coder (8-bit) | MLX | 11.81 GiB | 8K | 12.83 GiB | 0.0 |
| gemma-4-12b-coder (8-bit) | MLX | 11.81 GiB | 32K | 12.82 GiB | 0.0 |
| gemma-4-12b-coder (8-bit) | MLX | 11.81 GiB | 64K | 12.79 GiB | 0.0 |
| Qwen3.6-27B (~3.7 bpw OptiQ) | MLX | 12.44 GiB | 8K | 13.01 GiB | 0.0 |
| Qwen3.6-27B (~3.7 bpw OptiQ) | MLX | 12.44 GiB | 32K | 12.97 GiB | 0.0 |
| Qwen3.6-27B (~3.7 bpw OptiQ) | MLX | 12.44 GiB | 64K | 12.95 GiB | 0.0 |
| Qwen3.8-27B (4-bit OptiQ) | MLX | 18.4 GiB | 8K | 18.64 GiB | 0.0 |
| Qwen3.8-27B (4-bit OptiQ) | MLX | 18.4 GiB | 32K | 18.68 GiB | 0.0 |
| Qwen3.8-27B (4-bit OptiQ) | MLX | 18.4 GiB | 64K | 18.64 GiB | 0.0 |
| Qwen3.8-27B (4-bit OptiQ) | MLX | 18.4 GiB | 128K | 18.64 GiB | 0.0 |
| Qwen4-35B-A3B MoE (Q4_K_M) | llama.cpp | 33.6 GiB | 8K | 21.65 GiB | 0.0 |
| Qwen4-35B-A3B MoE (Q4_K_M) | llama.cpp | 33.6 GiB | 32K | 24.98 GiB | 0.0 |
| Qwen4-35B-A3B MoE (Q4_K_M) | llama.cpp | 33.6 GiB | 64K | 24.54 GiB | 0.0 |
| Qwen4-35B-A3B MoE (Q4_K_M) | llama.cpp | 33.6 GiB | 128K | 27.49 GiB | 0.0 |

Read it straight:

- **MLX: resident ≈ size on disk, flat across contexts.** Weights plus 0.2–1.0 GiB of runtime, and the same number at 8K and 128K — mlx-lm allocates KV lazily as tokens arrive, so the cost of context shows up in use, not at load.
- **llama.cpp: the KV bill is prepaid.** `llama-server -c` preallocates, so RSS climbs with the context you ask for: 21.65 → 24.98 → 27.49 GiB from 8K to 128K. Caveat: Metal-wired GPU memory is not fully reflected in llama-server's process RSS, so treat its column as a lower bound; MLX's includes its GPU buffers.
- **Swap never moved** — flat at ~1.7 GiB across all 16 runs, because this machine has 128 GB. That is the point of the rest of this article: these runs never probed a memory ceiling. On a 16 GB Mac the same loads would not fail at load time; they would start swapping.

The config-derived KV cost for the two Qwen 27B hybrids was 65,536 B/token (full-attention layers only) — 2.0 GiB at 32K, 8.0 GiB at 128K, on top of the weights, invisible in the RSS column until the tokens arrive.

## Rules of thumb by RAM tier

Estimates from the formula above, not measurements — no machine below 128 GB was measured. Assumptions: 4-bit ≈ 0.55 B/weight; KV/token from the geometry formula where stated; prompt cache off unless noted.

- **16 GB** (usable ≈ 14 after reserve): an 8B at 4-bit is ~4.4 GB of weights; at 128 KiB/token (32 layers, 8 KV heads, head dim 128) a 16K context adds ~2.0 GB, total ~6.9 GB. Fits with room for the OS and an IDE.
- **24 GB** (usable ≈ 21.6): an 8B at 32K (~8.9 GB total), or a 14B at 4-bit (~7.7 GB weights) at 16K.
- **32 GB** (usable ≈ 28.8): the 27B class at 4-bit. Formula says ~14.9 GB of weights; the measured OptiQ checkpoint is 18.4 GiB on disk. Either way, 32K context lands around 17–21 GB total — comfortable, but the prompt cache is a luxury here.
- **48 GB** (usable ≈ 43.2): a 27B at 64K with a 4 GB prompt cache (~23 GB total), or the 33.6 GiB 35B MoE at up to 32K (~40 GB total, tight against the reserve).
- **64 GB** (usable ≈ 57.6): the 35B MoE at 64K (~46 GB total), or a 27B at 128K with the full 15.2 GiB prompt cache (~38.6 GB total).
- **96 GB** (usable ≈ 86.4): two models resident — a main 27–35B plus a fast helper — or a 70B-class at 4-bit (~38.5 GB weights) with long context.
- **128 GB**: everything measured above fits simultaneously with room to spare; the largest peak observed was 27.49 GiB.

## What MLX Stack does with this

I wrote MLX Stack because I kept doing this arithmetic by hand. The app uses the same formula end to end: the model catalog shows a hardware-fit score and the RAM each model needs for this Mac (a heuristic, not a benchmark); **Load…** opens the launch parameters with context, prompt cache and KV quantization sized against one shared RAM budget, and a live forecast of memory use once the cache is full, updated as you move the sliders; settings are saved per model. Since v0.2.1 the catalog lists only what this Mac can actually serve, so the dead ends never appear. The Monitor shows the loaded model's memory against its forecast, plus system memory and swap, so "is it swapping yet" is a glance, not a guess.

## Limits

The forecast is a heuristic; the measurements above are from one machine, one day, a fixed single-request workload, and an RSS sampler at 4 Hz. Long multi-turn coding sessions, growing contexts and concurrent models were not measured. The MLX models here are dense 27B/12B while the GGUF is a 35B-A3B mixture-of-experts, so the table is not a like-for-like backend comparison (no dense 27B GGUF was available offline). KV quantization trades cache size against attention quality — the arithmetic is linear, the quality loss is not, and it is model-dependent. Image models share the same unified memory: MLX Stack compares their estimate (weights at the chosen level, the first-materialization peak, and an activation allowance that grows with resolution) against what is free, minus the safety margin and any KV cache a loaded text model still claims — with *Concurrent*, *Exclusive* and *Manual* policies deciding whether the text model stays.

## Disclosure

MLX Stack is my project (MIT). Releases are ad-hoc signed, not notarized, so first launch needs a right-click → Open (or the `xattr` dance) — details in the repo's troubleshooting notes:

```console
brew tap mukhanov/mlx-stack
brew trust mukhanov/mlx-stack
brew install --cask mlx-stack
```

Source and full method: [github.com/mukhanov/mlx-stack](https://github.com/mukhanov/mlx-stack) — the benchmark tables above are [benchmarks/README.md](https://github.com/mukhanov/mlx-stack/blob/main/benchmarks/README.md), every number traceable to a JSON in `benchmarks/results/`.
