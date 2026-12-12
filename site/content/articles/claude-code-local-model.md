---
title: Claude Code with a local model on Apple Silicon
description: A working setup for Claude Code against a local model on an Apple Silicon Mac: the endpoint translation, install, configs, limits and troubleshooting.
nav:
order:
---
# Claude Code on a Local Model: an Apple Silicon Setup, Limits Included

Claude Code is a terminal agent that talks to an Anthropic-format API endpoint — which does not have to be Anthropic's. On an Apple Silicon Mac you can point it at a local model server and keep the whole loop on the machine. What follows is one working setup.

The worked example is [MLX Stack](https://github.com/mukhanov/mlx-stack), my own project (MIT); disclosure and limits at the end.

## Why local, and what is unrealistic

Reasons that survive contact with reality: code that cannot leave the machine (NDAs, air-gapped networks), iteration without per-token cost, offline work, no rate limits. Agents burn context fast — the real cost of a hosted API.

What is unrealistic:

- **Tool calling is model quality, not plumbing.** Claude Code's loop is tool calls with JSON schemas; a model that guesses fields or emits broken JSON produces failed turns; one malformed call can end a run.
- **Long loops punish drift.** A model that follows schemas in a short demo can still lose the plot twenty turns in.
- **Laptops are not desktop-class chips.** Token generation is memory-bandwidth-bound; base M-series chips have less than Pro/Max/Ultra parts, and thin laptops sustain it for shorter. The same checkpoint behaves differently across machines — measure on yours.
- **Context competes with weights for RAM.** The context window, the weights, the OS and your IDE all draw from unified memory.

I will not quote speed or cost numbers: they are machine- and workload-specific.

## How Claude Code talks to a backend

Three environment variables do the routing, all documented in [Claude Code's environment-variables reference](https://code.claude.com/docs/en/env-vars):

- `ANTHROPIC_BASE_URL` — overrides the API endpoint, for a proxy or gateway.
- `ANTHROPIC_AUTH_TOKEN` — a custom value for the `Authorization` header (sent as `Bearer …`).
- Model selection — `ANTHROPIC_MODEL`, plus `ANTHROPIC_DEFAULT_OPUS_MODEL` / `ANTHROPIC_DEFAULT_SONNET_MODEL` / `ANTHROPIC_DEFAULT_HAIKU_MODEL` resolving the `opus`, `sonnet` and `haiku` aliases; the Haiku-class slot also serves background functionality (`ANTHROPIC_SMALL_FAST_MODEL` is the older, deprecated spelling).

Export them in your shell or a settings file's `env` key; `claude --settings <file>` applies one file for one session — the [CLI reference](https://code.claude.com/docs/en/cli-reference) documents the flag (a regular file of at most 2 MiB overriding your `settings.json` keys).

The hard constraint is the protocol. Claude Code's [gateway compatibility guide](https://code.claude.com/docs/en/llm-gateway-protocol#api-formats) is explicit: an endpoint selected by `ANTHROPIC_BASE_URL` must speak the Anthropic Messages format, `POST /v1/messages` (plus an optional `count_tokens`) — not OpenAI chat completions. So an OpenAI-only local server (llama.cpp's `llama-server`, vLLM's OpenAI surface) needs a translation layer.

### What MLX Stack's proxy translates

MLX Stack runs one client proxy on `127.0.0.1:4000` speaking both dialects: OpenAI `/v1/chat/completions` and `/v1/models` for OpenAI-native agents, `/v1/messages` for Claude Code. The Anthropic side is a real translation layer ([`Backend/local_llm/proxy.py`](https://github.com/mukhanov/mlx-stack/blob/main/Backend/local_llm/proxy.py)), not a URL rewrite. Per request: `system` becomes a system message; assistant turns with `tool_use` blocks become messages with `tool_calls`; user `tool_result` blocks (text, images, error flag) become `tool` messages after the turn that made the calls; user text and images become a user message; `document` blocks become a placeholder — the model cannot read files. `max_tokens`, `temperature`, `top_p`, `top_k` pass through, `stop_sequences` becomes `stop`, `stream` adds `include_usage`. Client-defined tools (name, description, `input_schema`) become OpenAI function tools with `tool_choice` mapped; server-side tools like `web_search`, which carry no schema, are dropped — nothing local could run them.

Back the other way: `reasoning` becomes a `thinking` block, `tool_calls` become `tool_use` blocks with parsed JSON input, `finish_reason` maps to `stop_reason` (`end_turn`, `max_tokens`, `tool_use`, `refusal`), and usage translates (Anthropic's `input_tokens` count only uncached tokens). Streaming is rebuilt as Anthropic SSE from chat-completion chunks — `message_start` through `message_stop`, with `ping` on keepalives. Text and thinking stream as they arrive; tool calls are buffered into complete `tool_use` blocks at the end, because the backends differ (`mlx_lm.server` sends each call whole, `llama-server` fragments arguments). The optional `count_tokens` endpoint is not implemented; only the operations listed in the [README](https://github.com/mukhanov/mlx-stack#use-with-coding-agents) are.

## Step by step

### 1. Install

Requirements: macOS 14 or later on Apple Silicon, and a Homebrew recent enough to have `brew trust`.

```console
brew tap mukhanov/mlx-stack
brew trust mukhanov/mlx-stack
brew install --cask mlx-stack
open -a "MLX Stack"
```

One Gatekeeper fact: releases are ad-hoc signed — not Developer ID signed, not notarized — so macOS can warn about or block the app and its bundled `uv`. The cask prints the same warning and performs the quarantine-removal step after Homebrew verifies the archive SHA-256. Installing the [zip](https://github.com/mukhanov/mlx-stack/releases) instead means verifying the checksum with `shasum -a 256 -c`, then `xattr -dr com.apple.quarantine "/Applications/MLX Stack.app"` — the `-r` matters: the backend and `uv` inside the bundle are quarantined too. First launch builds a private Python environment under `~/.mlx-stack/`; the backend ships inside the app.

### 2. Load a model

Open **Models**, download an MLX or GGUF checkpoint, choose **Load…**. The catalog lists only models whose estimated RAM fits this Mac. The launch sheet holds the real decisions: context and prompt cache clamped against a shared memory budget with a live forecast, KV-cache quantization as a toggle.

### 3. Approve the configuration write

Before any write, the app lists every agent-configuration path that may change and requires explicit approval. Every write is transactional: timestamped backup under `~/.mlx-stack/config-backups`, atomic file and symlink changes, automatic restore on failure. If a harness file and its canonical copy have diverged, the load stops instead of picking a winner. For Claude Code nothing of yours is touched — the generated file lives in the stack's canonical directory.

### 4. Start Claude Code

```console
claude --settings ~/.mlx-stack/configs/claude.json
```

The generated file ([`Backend/local_llm/clients.py`](https://github.com/mukhanov/mlx-stack/blob/main/Backend/local_llm/clients.py) writes it on every load) holds one `env` block: `ANTHROPIC_BASE_URL` = `http://127.0.0.1:4000` (no `/v1`; the Messages path is appended), `ANTHROPIC_AUTH_TOKEN` = the stack's public default key `sk-local-llm` (documented in the README), `ANTHROPIC_MODEL` = the alias `local`, `opus`/`sonnet` mapped to `local` and `haiku` to `small` (deprecated `ANTHROPIC_SMALL_FAST_MODEL` is set alongside, harmlessly), `API_TIMEOUT_MS` from the launch-time client timeout (default 1800 s), and `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` to turn off nonessential traffic while working locally.

`local` is an alias for whatever model is loaded, `small` for the helper; full repository names are accepted and anything else gets a `404` — a typo cannot make the server download an arbitrary repository.

## What works, and what does not

What works, per the proxy:

- **Streaming conversations**, with system prompts and images in tool results.
- **Tool use, pass-through.** The translation covers the shape — schemas in, `tool_use` blocks out — but success depends entirely on the loaded model. The honest ceiling of any local setup.
- **The helper model.** Background calls route to the Haiku-class slot, mapped to `small`: a second, small model on its own loopback port, so they never queue behind the main model. Default `mlx-community/Qwen3-0.6B-4bit`; override with `OLLMLX_SMALL_MODEL`.
- **Context that matches RAM.** The advertised context is the KV-safe budget, not the checkpoint's theoretical maximum — past the prompt-cache ceiling the model dies on the next cache extension (Metal OOM), so compaction happens earlier, on purpose.
- **Images from the agent.** A stdio MCP server exposes the image pipeline: `claude mcp add mlx-stack-images -- ~/.mlx-stack/mlx-stack-venv/bin/python -m local_llm.mcp`.

What does not:

- **Only the listed operations exist**: `/v1/chat/completions`, `/v1/models`, `/v1/messages` and the images endpoints; anything else is not implemented.
- **The model servers take no key** — `mlx_lm.server` has no `--api-key`. The proxy checks its local key, but any local process that can reach the model ports can call them. Loopback separates your Mac from the network, not users of the same Mac from each other; the [README](https://github.com/mukhanov/mlx-stack#privacy-and-limits) says so plainly.
- **Server-side Anthropic tools are dropped**; only client-defined tools survive.

## Choosing a model

The catalog's **fit score** and **RAM** columns are heuristics — checkpoint facts plus this Mac's memory — not measured benchmarks. After a model completes a real generation here, its fastest sustained decode is recorded as *measured max*.

Launch parameters matter as much as the checkpoint. Rule of thumb for the RAM column: at 4-bit, weights alone run about half a gigabyte per billion parameters, before any KV cache — and KV grows with context. The same arithmetic by machine class:

| Unified RAM | Comfortable 4-bit model class | What to expect |
|---|---|---|
| 8 GB | ~1–4B dense | Helper-class models; keep context modest |
| 16 GB | 7–8B dense | Focused edits, small repos, short loops |
| 32 GB | ~14B dense; ~30B MoE with few active parameters | e.g. the Qwen4-35B-A3B class, which the changelog verifies loading |
| 64 GB+ | 32B+ dense; 70B class | Real context headroom |

Class sizes are arithmetic; examples are named without benchmark claims. Leave headroom — the forecast subtracts a safety margin from free memory before approving a load.

## Watching it work

During a session the app's **Monitor** shows decode tokens per second over the last four minutes over an activity band — *generating*, *reading the prompt*, *waiting for the client* — a tick per request arrival, summarized as `generating X% · reading prompt Y% · waiting for client Z% · N requests in 4 min`. Below: context against its cap, time to first token, uncached tokens, active requests, then CPU, RAM and swap. Once a second; watchdog and warm-up probes excluded — the numbers count only harness traffic.

For agent work, diagnostic: loops alternate long prompt re-reads with generation — time-to-first-token and uncached tokens show whether prompt caching helps; the waiting-for-client share, whether the model or your tools are the bottleneck.

## Troubleshooting

Five common failures (the repo's [troubleshooting doc](https://github.com/mukhanov/mlx-stack/blob/main/docs/troubleshooting.md) has more):

1. **Claude Code does not connect, or answers from an Anthropic account.** Launch with the generated file, then check a model is loaded: `curl -s http://127.0.0.1:4000/v1/models -H "Authorization: Bearer sk-local-llm"` must list it. An empty list means no text stack is running; `401` means an old manual config is overriding.
2. **A model does not fit.** The catalog will not list oversized models; if a load is refused for memory, pick a smaller checkpoint or quantization, lower context or the prompt cache, enable KV quantization, or unload the helper.
3. **Gatekeeper blocks the app or its bundled `uv`.** Verify the checksum, then `xattr -dr com.apple.quarantine "/Applications/MLX Stack.app"`, or allow the app once in System Settings → Privacy & Security. Building from source sidesteps quarantine; do not disable Gatekeeper globally.
4. **Undoing configuration changes.** **Tools → Restore latest backup**, or `~/.mlx-stack/mlx-stack-venv/bin/python -m local_llm.cli rollback`. Backups can contain the same credentials as the originals — keep `~/.mlx-stack/config-backups` private.
5. **Where the logs are.** `~/.mlx-stack/logs/`: `proxy.log`, `mlx-server.log` and `mlx-small.log` (main and helper), `llama-server.log` for GGUF, `app.log` for the app's lifecycle; the previous run is kept as `.log.1`.

## The same proxy serves the other agents

Claude Code is the only Anthropic-native agent here; the OpenAI side serves the rest, written the same transactional way:

| Agent | Start | Configuration |
|---|---|---|
| pi | `pi --model ollmlx/local` | `~/.pi/agent/models.json` |
| omp | `omp --model ollmlx/local` | `~/.omp/agent/models.json`, `~/.omp/agent/config.yml` |
| opencode | `opencode --model ollmlx/local` | `~/.config/opencode/opencode.json` |
| dsh | `dsh web --patch ~/.mlx-stack/configs/dsh-ollmlx.yml` | `~/.mlx-stack/configs/dsh-ollmlx.yml` |

One loaded model, one proxy, five agents; the Tools screen lists each launch command and config path.

## Limitations and disclosure

I wrote MLX Stack; every claim above is checkable against the [source](https://github.com/mukhanov/mlx-stack) — the right way to judge software you point at your code. The limits, collected: releases are ad-hoc signed, not notarized; the API surface is only the endpoints listed, not full OpenAI or Anthropic parity; fit scores and RAM forecasts are heuristics until your machine measures them; and "no telemetry" covers MLX Stack itself — loopback-only, no hosted inference — not the agents, which are separate programs with their own network behavior. Installs contact Python package indexes; model downloads contact Hugging Face — that is the extent.

If you want the agent loop local on Apple Silicon, this is a working path today — model quality permitting, which no translation layer fixes.

```console
brew tap mukhanov/mlx-stack
brew trust mukhanov/mlx-stack
brew install --cask mlx-stack
```

Repo, README, and full changelog: [github.com/mukhanov/mlx-stack](https://github.com/mukhanov/mlx-stack)
