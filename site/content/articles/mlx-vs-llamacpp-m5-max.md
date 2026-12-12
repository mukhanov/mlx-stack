---
title: MLX vs llama.cpp on an M5 Max: measured for coding agents
description: Time to first token, prefill, decode and memory for MLX and llama.cpp on a 128 GB M5 Max — with the raw results and how to reproduce them.
nav:
order:
---
# MLX and llama.cpp on a 128 GB M5 Max: what a coding agent actually gets

Most local-LLM benchmarks answer the question a chat user asks — how fast does text stream? A coding agent asks a different one. An agent turn is almost always: re-read a long prompt (system prompt, tool definitions, the transcript so far, the tool result that just came back), emit a short generation (a tool call or a few lines of edits), hand control away, and do it again. Decode speed governs only the short generation at the end. The number that decides how an agent *feels* is time to first token after a long prompt — and that is dominated by prefill, which most comparisons never report.

On the machine I measured, the gap between the two is not subtle. At 64K context, the first token after a 64K-token prompt took 61.7 s on llama.cpp and 194.6 s on MLX with a 27B dense model. A model that decodes at 60–90 tok/s is irrelevant to an agent if every round trip starts with a minute of silence. This article is an attempt to measure the whole round trip, not just the streaming tail.

## The setup

Everything below comes from a reproducible harness that lives in the repo (`benchmarks/bench.py`), run on 2026-12-08:

- **Machine**: Apple M5 Max, 128 GB unified memory, 18 cores (6P + 12E), macOS 27.2.1, AC power.
- **Software**: mlx 0.32.3, mlx-lm 0.32.0 (Python 3.12.16), llama-server 1.1.1-dev build 13032 (commit 845648f8a).
- **Offline**: `HF_HUB_OFFLINE=1` on every server; only checkpoints already complete in the local cache were used.

The harness starts its own servers on private ports (127.0.0.1:19799 for MLX, :19800 for llama.cpp) with flags mirroring the app's launcher, sends one tiny completion first to force weight residency, then measures:

- **TTFT, short and long** — first streamed token for a ~20-token prompt, and for a synthetic prompt of exactly `ctx − 512` tokens (repeated Python record-processing blocks plus a fixed summary question, tokenized with each backend's own tokenizer).
- **Prefill tok/s** — llama-server's server-side `prompt_n/prompt_ms`; mlx-lm 0.32.0 reports no server timings, so it is `prompt_tokens / client-side TTFT`, a slight *under*estimate (HTTP overhead included).
- **Decode tok/s** — server-side timings for llama.cpp, `(n−1)/(total − TTFT)` from the client stream for MLX. 256 output tokens, temperature 0, one request at a time.
- **Peak RSS** of the server process tree (psutil, 4 Hz) and system swap before/after; a >4 GiB swap increase would abort a run (it never fired — swap was flat at ~1.7 GiB throughout).

One flag differs from the app's own launcher: the benchmark passes `--jinja` to llama-server, required for OpenAI-style `tools` rendering. The measured servers were launched directly — the app's wrapper and proxy are bypassed, so this is backend latency, not app-end-to-end.

Contention, exactly as recorded: my MLX Stack instance was up but idle — its proxy answered on :4000, but its main model server (the same Qwen4 GGUF below) and the helper were not running — that stack had been stopped earlier the same day by a second local-API instance (the adoption bug fixed under the repo's *Unreleased* changelog). Every result file stores the app snapshot, `vm_stat`, and swap at its start. Under real load, expect lower absolute numbers.

## Results

The caveat before any conclusion: **this is not a like-for-like backend comparison.** The only complete GGUF in the cache is a 35B-A3B mixture-of-experts (~3.3B active parameters); the MLX side is dense 27B and 12B models. Dense-vs-MoE, different families, different quants. What the tables say is what these two cached checkpoints *do* on this machine — not "backend X is faster."

**Table 1 — Qwen4-35B-A3B (Q4_K_M, 33.6 GiB on disk), llama.cpp.** TTFT is for the long prompt at that context.

| Ctx | TTFT long | Prefill tok/s | Decode tok/s | Peak RSS GiB |
|---|---:|---:|---:|---:|
| 8K | 4.2 s | 1862 | 91.1 | 21.7 |
| 32K | 24.0 s | 1345 | 85.2 | 25.0 |
| 64K | 61.7 s | 1055 | 45.9 | 24.5 |
| 128K | 120.9 s | 1080 | 62.1 | 27.5 |

**Table 2 — MLX models.**

| Model (quant) | Ctx | TTFT long | Prefill tok/s | Decode tok/s | Peak RSS GiB |
|---|---|---:|---:|---:|---:|
| Qwen3.8-27B dense (OptiQ 4-bit) | 8K | 48.9 s | 159 | 7.9 | 18.6 |
| Qwen3.8-27B dense (OptiQ 4-bit) | 32K | 128.4 s | 252 | 12.2 | 18.7 |
| Qwen3.8-27B dense (OptiQ 4-bit) | 64K | 194.6 s | 335 | 12.6 | 18.6 |
| Qwen3.8-27B dense (OptiQ 4-bit) | 128K | 469.0 s | 279 | 10.4 | 18.6 |
| Qwen3.6-27B dense (OptiQ ~3.7 bpw) | 8K | 19.3 s | 400 | 17.9 | 13.0 |
| Qwen3.6-27B dense (OptiQ ~3.7 bpw) | 32K | 82.2 s | 393 | 15.8 | 13.0 |
| Qwen3.6-27B dense (OptiQ ~3.7 bpw) | 64K | 206.8 s | 315 | 11.0 | 13.0 |
| gemma-4-12b-coder 8-bit | 8K | 10.3 s | 752 | 23.0 | 12.8 |
| gemma-4-12b-coder 8-bit | 32K | 49.8 s | 650 | 21.7 | 12.8 |
| gemma-4-12b-coder 8-bit | 64K | 89.9 s | 724 | 23.0 | 12.8 |
| Qwen3-0.6B (4-bit) | 8K | 0.6 s | 12650 | 213.4 | 0.6 |
| Qwen3-0.6B (4-bit) | 32K | 9.3 s | 3475 | 64.8 | 0.6 |

Read plainly: the MoE GGUF is faster than the dense 27Bs at every context — 3.6–11.5× on decode (45.9–91.1 vs 7.9–17.9 tok/s), 3.2–11.7× on prefill (1055–1862 vs 159–400 tok/s) — because ~3.3B of its parameters are active per token against ~27B. The 12B dense MLX model sits in between (21.7–23.0 decode, 650–752 prefill). The 0.6B row is what a helper/classifier model costs: nearly nothing. Two honest irregularities: llama.cpp's decode at 64K (45.9) is *lower* than at 128K (62.1), and MLX prefill is not monotonic either — one measurement per cell, variance unquantified. And these OptiQ numbers are not a harness artifact: the app's own field log from real sessions shows the same models at 1.6–18 tok/s, typically 8–9 (Qwen3.6), and 16–19 tok/s (gemma 12B).

## What a tool-call round trip actually costs

A round trip is long-prompt re-read plus a short generation. The table below is arithmetic on the measured numbers, not a new measurement: TTFT long + a 200-token tool call at that row's decode speed, cold cache (the harness used fresh filler per request; the server reported `cached_tokens: 0` on the long runs).

| Model / backend | Ctx | TTFT long | 200 tok at decode | ≈ round trip |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B, llama.cpp | 8K | 4.2 s | 2.2 s | ~6.4 s |
| Qwen4-35B-A3B, llama.cpp | 32K | 24.0 s | 2.3 s | ~26 s |
| Qwen4-35B-A3B, llama.cpp | 64K | 61.7 s | 4.4 s | ~66 s |
| Qwen4-35B-A3B, llama.cpp | 128K | 120.9 s | 3.2 s | ~124 s |
| Qwen3.8-27B, MLX | 32K | 128.4 s | 16.4 s | ~145 s |
| Qwen3.8-27B, MLX | 64K | 194.6 s | 15.9 s | ~210 s |
| gemma-4-12b-coder, MLX | 32K | 49.8 s | 9.2 s | ~59 s |
| gemma-4-12b-coder, MLX | 64K | 89.9 s | 8.7 s | ~99 s |

The generation tail is noise; the re-read is the session. Ten tool round trips at 64K on the GGUF take ~11 minutes; on the 27B MLX model at 32K they take ~24 minutes. Two things follow. First, context length is a latency budget, not just a memory budget — halving the context roughly halves every round trip. Second, a warm prefix cache changes this completely, and that is exactly what these numbers do *not* cover: real multi-turn sessions with cache hits were not measured, so treat the table as the cold-start worst case.

One more measured observation: with the 128K configuration, even the *short* prompt's first token took 13.7 s on the 27B MLX model (against 1.0 s at 8K). The configuration itself carries cost before any long prompt arrives.

## Tool calling and structured output

At 32K context, temperature 0, OpenAI `tools` shape (`get_weather`, `read_file`, `search`; ten fixed prompts; success = correct tool name *and* parseable JSON arguments containing the expected value):

| Model | Backend | Tool calls | JSON parsed | JSON schema-valid |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B (Q4_K_M) | llama.cpp (`--jinja`) | 10 / 10 | 10 / 10 | 10 / 10 |
| Qwen3.8-27B (OptiQ 4-bit) | MLX | 10 / 10 | 10 / 10 | 10 / 10 |

What this proves: the plumbing works — each server's OpenAI endpoint turns a tool request into a well-formed call, and `response_format json_object` (accepted natively by both, no prompt-only fallback) yields parseable, schema-valid JSON for these checkpoints. What it does not: ten prompts × two models is a smoke test, not a reliability rate. Nothing here says anything about other models, and tool calling in MLX Stack is pass-through — whether a model can call tools at all depends on the model you load, not on the stack.

## Memory

Peak RSS at 64K / 128K: the GGUF server reached 24.5 GiB at 64K and 27.5 GiB at 128K (with a caveat: llama-server's Metal-wired GPU memory is not fully reflected in process RSS, so treat these as lower bounds). MLX RSS was flat across contexts — 18.6–18.7 GiB for the 27B OptiQ at 8K through 128K — because mlx-lm allocates KV lazily and the prompt cache is capped (`--prompt-cache-bytes`, sized to the context). The harness's own preflight math shows the two designs: it estimated the 27B's KV from the model config at 65,536 B/token (full-attention layers only) — 4 GiB at 64K, 8 GiB at 128K — while for the GGUF it fell back on a deliberately conservative 192 KiB/token (24 GiB at 128K) because the GGUF metadata exposes no per-layer config. llama.cpp preallocates the KV at startup (`-c`), visible as the 21.7 → 25.0 GiB step from 8K to 32K; the harness also refused to load anything without weights + KV estimate + 20 GiB of headroom free (the 32K GGUF run needed 59.6 GiB against 70.7 free).

This is where MLX Stack's launch dialog earns its place: context and prompt cache are sized against a shared RAM budget with a live forecast of memory use once the cache is full, plus KV-cache quantization, saved per model. The forecast is a heuristic — the same class of estimate the harness does before every load — not a measurement.

A 128 GB machine is not the norm, and these numbers are only from this machine. Qualitatively: the measured 12.8 GiB peak of a 12B 8-bit model is the natural class for 32 GB machines; a 27B OptiQ (~13–19 GiB) fits 48 GB; the 35B MoE GGUF (33.6 GiB of weights before any KV) really wants 64 GB or more once you add context and the rest of the system. I have no measurements on those machines — treat this as a reading of the table, not a claim.

## Limits, and what to run next

Single machine, single day, one measurement per cell. The models are not identical (dense MLX 27B/12B vs a 35B-A3B MoE GGUF — no dense ~27B GGUF was available offline), so no backend-vs-backend conclusion is licensed. Long multi-turn sessions with prompt-cache hits — the actual day-to-day workload — and concurrent main + helper models were not measured; requests were sequential, servers launched directly, and only speed was measured, not output quality.

Reproduction (full method, raw JSON per run, and the aggregated index are in the repo):

```bash
~/.mlx-stack/mlx-stack-venv/bin/python benchmarks/bench.py list
~/.mlx-stack/mlx-stack-venv/bin/python benchmarks/bench.py run
~/.mlx-stack/mlx-stack-venv/bin/python benchmarks/bench.py run \
    --only qwen4-35b-a3b-q4km --ctx 8192,32768 --force
```

Next on my list: a dense ~27B GGUF for a real like-for-like run, a growing-context multi-turn session with cache hits, and repeat runs to put variance on these numbers.

## Disclosure

I build MLX Stack, the menu-bar app these servers normally run under; the benchmark harness is part of the repo. The measurements above were taken with servers the harness launched itself, not through the app. Code and raw results: [github.com/mukhanov/mlx-stack](https://github.com/mukhanov/mlx-stack) — method and caveats in [`benchmarks/README.md`](https://github.com/mukhanov/mlx-stack/blob/main/benchmarks/README.md).
