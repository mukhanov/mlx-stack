# MLX Stack backend benchmarks

Single-machine, reproducible latency/throughput measurements for the two
serving backends MLX Stack drives — `mlx_lm.server` (MLX) and `llama-server`
(llama.cpp, GGUF) — on the machine this repo is developed on.

- **Machine**: Apple M5 Max, 128 GB unified memory, 18 cores (6P + 12E),
  macOS 27.2.1, AC power, ~883 GB free disk.
- **Software**: mlx 0.32.3, mlx-lm 0.32.0 (venv Python 3.12.16),
  llama-server 1.1.1-dev build 13032 (commit 845648f8a), psutil 7.2.2.
- **Date of runs**: 2026-12-08 (every result file carries its own timestamp,
  hardware block, launch command and contention sample).
- **Offline**: `HF_HUB_OFFLINE=1` on every launched server; only models
  already complete in the local HF cache were used; nothing was downloaded.

## How to reproduce

```bash
# inventory: models the harness will run, sizes, KV/token
~/.mlx-stack/mlx-stack-venv/bin/python benchmarks/bench.py list

# full run (starts its own servers on 127.0.0.1:19799 / :19800)
~/.mlx-stack/mlx-stack-venv/bin/python benchmarks/bench.py run

# subsets
~/.mlx-stack/mlx-stack-venv/bin/python benchmarks/bench.py run \
    --only qwen4-35b-a3b-q4km --ctx 8192,32768 --force

# rebuild benchmarks/results/index.json from the result files
~/.mlx-stack/mlx-stack-venv/bin/python benchmarks/bench.py index
```

Results land in `benchmarks/results/<date>__<model-slug>__<backend>__<ctx>.json`
(one file per model × context, including raw server responses) plus an
aggregated `benchmarks/results/index.json`. Raw server logs are not published.

Per run the harness:

1. Samples the MLX Stack app (`GET :19798/snapshot`), `vm_stat`, and
   `vm.swapusage`; if the owner's main model is actively generating it waits
   up to 120 s. The contention state is stored in every result file.
2. Requires `free + inactive` memory > weights + KV estimate + 20 GiB before
   loading (KV estimate mirrors `Backend/local_llm/hf.py:model_kv_per_token`:
   full-attention layers only for hybrid models).
3. Starts its **own** server on a private port — never the running stack's:
   - MLX: `python -m mlx_lm.server --model <repo> --host 127.0.0.1 --port 19799
     --max-tokens 32768 --temp 0.0 --top-p 1.0 --top-k 0 --min-p 0.0
     --prefill-step-size 512 --prompt-cache-bytes <sized to ctx>` (flags mirror
     `Backend/local_llm/servers.py:start_mlx`)
   - GGUF: `llama-server -m <file> --host 127.0.0.1 --port 19800 -c <ctx>
     -ngl 999 -a <repo> --temp 0.0 --top-p 1.0 --top-k 0 --min-p 0.0
     --n-predict 32768 --jinja` (mirrors `servers.py:start_llama`, plus
     `--jinja` — required for OpenAI-style `tools` rendering; the app itself
     does not pass `--jinja`)
4. Sends one tiny completion to force weight residency (both servers answer
   `/v1/models` before weights are resident), then measures:
   - **TTFT (short)** — first streamed token for a ~20-token prompt,
     `max_tokens=256`.
   - **TTFT (long)** — first streamed token for a synthetic prompt of exactly
     `ctx − 512` tokens (deterministic repeated Python record-processing
     blocks + a fixed summary question; token count set via each backend's
     own tokenizer: `mlx_lm` in-process, llama `/tokenize`).
   - **Prefill tok/s** — llama-server: server-side `timings.prompt_n/prompt_ms`.
     mlx_lm 0.32.0 reports no server timings: `prompt_tokens / client TTFT`
     (includes HTTP overhead, so it is a slight *under*estimate). The method
     used is recorded per row.
   - **Decode tok/s** — llama-server: `timings.predicted_n/predicted_ms`;
     mlx_lm: `(completion_tokens−1)/(total_s − ttft_s)` from the client
     stream. 256 output tokens, temperature 0.
   - **Peak RSS** of the server process tree (psutil, 4 Hz sampler) and
     system swap before/after (a > 4 GiB swap increase aborts the run; it
     never happened — swap was flat at ~1.7 GiB throughout).
5. Kills only the PIDs it started (SIGTERM → SIGKILL, whole process group).

Total server-alive budget: 45 min (2700 s, `BUDGET_S` in `bench.py`) per harness
invocation, enforced by the harness; the 2026-12-08 session ran its 16 runs across
three invocations.

## Throughput and latency

All numbers from `benchmarks/results/*.json`, 2026-12-08, temperature 0,
single request at a time, no prompt-cache reuse between measured requests.

| Model (quant) | Backend | Ctx | TTFT short s | TTFT long s | Prefill tok/s | Decode tok/s | Peak RSS GiB | Swap Δ GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B (Q4_K_M) | llama.cpp | 8K | 0.14 | 4.2 | 1862 | 91.1 | 21.7 | 0.0 |
| Qwen4-35B-A3B (Q4_K_M) | llama.cpp | 32K | 0.19 | 24.0 | 1345 | 85.2 | 25.0 | 0.0 |
| Qwen4-35B-A3B (Q4_K_M) | llama.cpp | 64K | 0.37 | 61.7 | 1055 | 45.9 | 24.5 | 0.0 |
| Qwen4-35B-A3B (Q4_K_M) | llama.cpp | 128K | 0.35 | 120.9 | 1080 | 62.1 | 27.5 | 0.0 |
| Qwen3.8-27B dense (OptiQ 4-bit) | MLX | 8K | 1.03 | 48.9 | 159 | 7.9 | 18.6 | 0.0 |
| Qwen3.8-27B dense (OptiQ 4-bit) | MLX | 32K | 1.88 | 128.4 | 252 | 12.2 | 18.7 | 0.0 |
| Qwen3.8-27B dense (OptiQ 4-bit) | MLX | 64K | 4.22 | 194.6 | 335 | 12.6 | 18.6 | 0.0 |
| Qwen3.8-27B dense (OptiQ 4-bit) | MLX | 128K | 13.69 | 469.0 | 279 | 10.4 | 18.6 | 0.0 |
| Qwen3.6-27B dense (OptiQ ~3.7 bpw) | MLX | 8K | 0.45 | 19.3 | 400 | 17.9 | 13.0 | 0.0 |
| Qwen3.6-27B dense (OptiQ ~3.7 bpw) | MLX | 32K | 1.07 | 82.2 | 393 | 15.8 | 13.0 | 0.0 |
| Qwen3.6-27B dense (OptiQ ~3.7 bpw) | MLX | 64K | 4.05 | 206.8 | 315 | 11.0 | 13.0 | 0.0 |
| gemma-4-12b-coder 8-bit | MLX | 8K | 0.37 | 10.3 | 752 | 23.0 | 12.8 | 0.0 |
| gemma-4-12b-coder 8-bit | MLX | 32K | 1.58 | 49.8 | 650 | 21.7 | 12.8 | 0.0 |
| gemma-4-12b-coder 8-bit | MLX | 64K | 4.87 | 89.9 | 724 | 23.0 | 12.8 | 0.0 |
| Qwen3-0.6B (4-bit) | MLX | 8K | 0.09 | 0.6 | 12650 | 213.4 | 0.6 | 0.0 |
| Qwen3-0.6B (4-bit) | MLX | 32K | 1.07 | 9.3 | 3475 | 64.8 | 0.6 | 0.0 |

Reading it straight:

- On this machine the **GGUF MoE (35B-A3B, ~3.3B active) is faster than the
  MLX-served OptiQ dense 27Bs at every context** — 3.6–11.5× on decode
  (45.9–91.1 vs 7.9–17.9 tok/s), 3.2–11.7× on prefill (1055–1862 vs 159–400
  tok/s).
- The slow OptiQ numbers are **not a harness artifact**: the app's own field
  log (`~/.mlx-stack/speeds.jsonl`, recorded by `local_llm.mlxwrap` during
  real sessions) shows the same models at 1.6–18 tok/s decode, typically 8–9 (Qwen3.6-27B
  OptiQ), and 16–19 tok/s (gemma-4-12b-coder 8-bit).
- Long-prompt TTFT is dominated by prefill: at 64K, first token takes 62 s
  (GGUF) and 195 s (MLX OptiQ 27B).
- Peak RSS tracks weights + working set, flat across contexts for MLX (lazy
  KV allocation); the GGUF server preallocates its KV (`-c`), visible as the
  8K→32K step. Note: for `llama-server`, Metal-wired GPU memory is not fully
  reflected in process RSS, so treat GGUF RSS as a lower bound; MLX RSS
  includes its GPU buffers.

## Tool calling and structured output (32K runs)

Fixed prompt sets, temperature 0, OpenAI `tools` shape (`get_weather`,
`read_file`, `search`); success = correct tool name **and** parseable JSON
arguments containing the expected value. JSON test: `response_format
json_object` (both servers accepted it — no prompt-only fallback needed);
"schema-valid" additionally checks a fixed 4-field schema. Raw responses are
in the result files.

| Model | Backend | Tool calls | JSON parsed | JSON schema-valid |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B (Q4_K_M) | llama.cpp (`--jinja`) | **10 / 10** | 10 / 10 | 10 / 10 |
| Qwen3.8-27B (OptiQ 4-bit) | MLX | **10 / 10** | 10 / 10 | 10 / 10 |

## The contention caveat

No other model was loaded while these numbers were taken. The owner's MLX Stack
instance was up — its proxy answered on :4000 — but its main model server (the
same Qwen4-35B GGUF) and the helper on :8081 were not running during the runs
(the app had recorded `launch_error: "the model process ended without
reporting"`). Every result file
records the exact `/snapshot` state, `vm_stat`, and swap at its start. Under real
load — a model resident and generating — expect lower absolute numbers; the
harness waits (≤ 2 min) and re-samples if it detects active generation, but that
case never fired in this run.

## What these numbers are not

- **Not cross-machine comparators.** One M5 Max, one OS build, one day.
- **Not multi-user.** One request at a time, no batching, no prompt-cache
  hits between measured requests (fresh filler per run). Concurrent clients
  change everything.
- **Not quality measurements.** Speed only — nothing here says any model is
  more useful, safer, or more accurate than another. "Uncensored" /
  "abliterated" are the upstream model names, not endorsements.
- **Not app-end-to-end.** Servers were launched directly (the app's own
  `local_llm.mlxwrap` wrapper and proxy are bypassed; flags mirror them —
  see the GGUF `--jinja` note). One flag difference is documented above.
- **Not a dense-27B backend shootout.** The only complete GGUFs in the
  cache are 35B-A3B MoEs; no dense ~27B GGUF was available offline
  (SC117/AtomicChat repos hold partial `.ranged` blobs; `harness-hub/
  Qwen3.8-27B-pi-adapted-GGUF` is a LoRA adapter, not a model). So the
  27B MLX ↔ GGUF comparison is dense-vs-MoE and family-mismatched — treat
  it as "what these two cached checkpoints do", not "backend X is faster".
- **Not memory ceilings.** RSS is a sampler at 4 Hz; swap was flat, so no
  pressure limits were probed. 128K runs: see `index.json` for which
  models/contexts actually ran.

## Follow-ups (not covered here)

- Long coding-session workload: multi-turn, growing context, prompt-cache
  hits — the workload MLX Stack actually serves day-to-day.
- Concurrent small + main model (the live-stack shape).
- A dense ~27B GGUF for a like-for-like backend comparison (needs a
  download; none was complete in the cache).
- Repeat runs / variance: one measurement per cell; day-to-day and
  thermal variance are unquantified.
