# MLX Stack

[![Release](https://img.shields.io/github/v/release/mukhanov/mlx-stack)](https://github.com/mukhanov/mlx-stack/releases) [![Homebrew cask](https://img.shields.io/badge/homebrew-cask-blue)](https://github.com/mukhanov/homebrew-mlx-stack) [![Platform](https://img.shields.io/badge/macOS%2014%2B-Apple%20Silicon-blue)](#install) [![Tests](https://img.shields.io/badge/tests-321%20passing-brightgreen)](#tests) [![License](https://img.shields.io/badge/license-MIT-blue)](#license)

Turn an Apple Silicon Mac into a local AI server for text and images. MLX Stack is a native macOS menu-bar app that runs language models through [MLX](https://github.com/ml-explore/mlx-lm), [llama.cpp](https://github.com/ggml-org/llama.cpp) or — for GGUF weights — [Phollama](https://github.com/yuuichieguchi/Phollama), and image models through [MFLUX](https://github.com/mflux-community/mflux), connects them to coding agents over localhost and shows their speed, context and memory use. The Python backend and `uv` ship inside the app; separate Python and `uv` installations are not required. Models and coding-agent CLIs are not bundled.

*MLX Stack here is the native macOS app — not the unrelated `mlx-stack` package on PyPI.*

Why this instead of a plain server: per-model launches sized against your free RAM with a live memory forecast shared by text and image models, OpenAI and Anthropic endpoints with model aliases, generated configs for the agents you actually use, a real loading progress bar, a native Studio for generating and editing images, and no telemetry from MLX Stack.

```mermaid
flowchart LR
    A[pi · omp · opencode<br>OpenAI API] --> P
    C[Claude Code<br>Anthropic API] --> P
    P[Client proxy<br>:4000] -->|local| M[Main model<br>:19797]
    P -->|small| S[Helper model<br>:8081]
    I[Images API<br>OpenAI /v1/images] --> P
    U[MLX Stack.app] -->|load · unload · snapshot| W[Local API<br>:19798]
    W -.-> M
    W -.-> S
    U <-->|jobs · progress · history| W
    W -->|supervises| X[MFLUX worker<br>image model]
```

All services bind to `127.0.0.1` only; the MFLUX worker is a child of the local API and has no port of its own. The local API rejects requests with a browser `Origin` or a non-local `Host`, so a web page cannot use it to load, stop or delete models. The client proxy checks `Host` and requires its local key except on health endpoints. The model servers take no key — any local process that can reach their ports can call them — except Phollama, which requires the local key. Loopback binding is not a security boundary between users of the same Mac.

## What it looks like

One glance at what the model is doing and what it costs the machine.

![Monitor: decode rate, context and system load](docs/monitor.png)

**Monitor** — decode rate over the last four minutes with an activity band (generating, reading the prompt, waiting for the client), context against its cap, time to first token and uncached tokens, plus CPU, RAM and swap. Refreshes once a second; the Main/Small switch picks which model you are watching.

![Models: the model manager, image checkpoints](docs/models.png)

**Models** — the catalog with a type filter (All, LLM, Image): language models with a hardware-fit score for this Mac, the RAM each needs and its estimated speed; image checkpoints with a rating of their own — an image-fit score with quality, speed and fit sub-scores, the estimated time per 1024×1024 image and the RAM loading needs — plus what they can do and their license. Everything downloaded is listed with size and context. Downloads run in the background with pause/resume, and a load in progress shows its stage and the weights coming into memory instead of leaving you guessing.

![Studio: generating an image with FLUX.2 klein 4B, real progress and history](docs/studio.png)

**Studio** — text to image, image to image, editing with up to ten reference images and masks, on MFLUX checkpoints (FLUX.2, FLUX 3, Z-Image, Qwen-Image, Krea 2, SeedVR2). The canvas shows the real step count and the elapsed time, with optional step previews; the queue and the history sit on the right. The memory line under the settings is the same forecast the text models use.

![Tools: harness settings and the MCP server](docs/tools.png)

**Tools** — every harness in one place: its launch command, endpoint and model alias, the canonical config file with *Copy command*, *Show in Finder* and *Copy path*, the MCP server for image tools, and below them the stack's own settings and logs. Loading a model writes all of it for you.

## Install

Requirements: macOS 14 or later on Apple Silicon.

```console
curl -fsSL https://github.com/mukhanov/mlx-stack/releases/latest/download/install.sh | sh
```

One command. It puts `MLX Stack.app` in `/Applications` — through Homebrew when that is installed, otherwise from the release zip with its SHA-256 checked — and opens it. The backend and `uv` travel inside the bundle; no Python installation or terminal setup is needed. On its first launch the app sets the Mac up by itself (see [Quickstart](#quickstart)): the model recommended for this Mac's memory, loaded, and the coding agents pointed at it. `sh -s -- <org/model>` names the model instead, `--no-setup` installs without setting anything up, `--no-open` leaves the app closed and `--dest <dir>` chooses the folder.

By hand, with a Homebrew version that has the `brew trust` command:

```console
brew tap mukhanov/mlx-stack
brew trust mukhanov/mlx-stack
brew install --cask mlx-stack
open -a "MLX Stack"
```

Prefer a file? Download [`releases/MLXStack-v0.3.0.zip`](https://github.com/mukhanov/mlx-stack/releases/download/v0.3.0/MLXStack-v0.3.0.zip) and [its SHA-256 manifest](https://github.com/mukhanov/mlx-stack/releases/download/v0.3.0/MLXStack-v0.3.0.zip.sha256), verify the archive with `shasum -a 256 -c MLXStack-v0.3.0.zip.sha256`, and unzip it into `/Applications`.

Current releases are ad-hoc signed, not Developer ID signed or notarized, so macOS Gatekeeper can warn about or block the app and its bundled `uv`. After verifying the checksum, explicitly allow the verified bundle to run:

```console
xattr -dr com.apple.quarantine "/Applications/MLX Stack.app"
open -a "MLX Stack"
```

This removes quarantine from the entire app and is required for the bundled backend. Skip it only if you understand and accept that tradeoff. The Homebrew cask prints the same warning and performs this step after Homebrew verifies the archive SHA-256.

On first launch the app creates `~/.mlx-stack/mlx-stack-venv`, obtains Python 3.12 if needed and installs the backend's dependencies. A fresh setup needs internet access; catalog refreshes, model downloads and managed backend downloads need it later too. An existing `~/.ollmlx` is migrated to `~/.mlx-stack` and kept as a compatibility symlink.

**The first launch also sets the Mac up.** When no model has been downloaded yet and nothing else uses the model port, the app downloads the checkpoint recommended for this Mac's memory — the first one that also fits the free disk — loads it and writes the harness configurations described below. That decision is written to `~/.mlx-stack/setup.json` once, whatever its outcome, and is never made again. A record written beforehand steers it: `{"outcome": "requested", "model": "org/model"}` names the model, `{"outcome": "skipped"}` opts out; `install.sh` does the same with `<org/model>` or `--no-setup`.

The backend declares four direct Python dependencies — `mlx-lm`, `huggingface-hub`, `psutil` and `pillow` — and their transitive dependencies are installed into the private environment.

Image generation needs a second, separate environment with the MFLUX runtime. It is **not** part of the first launch: the app installs it with its bundled `uv` (about 210 MB, `mflux==0.24.0` with every dependency pinned in `Backend/runtimes/mflux/uv.lock`) the first time you download or select an image model, into `~/.mlx-stack/runtimes/mflux/venv`. Users who only serve language models never download it.

## Quickstart

1. Open **MLX Stack**. On its first launch the app sets the Mac up by itself: it downloads the model recommended for this Mac's memory, loads it, and backs up and updates the coding agents' configurations. The Models screen shows the download — pause or cancel it there — and then says what the first run did. A Mac that already has models, or a stack started from a terminal, is left alone.
2. Start an installed coding agent. For example, with omp installed:

   ```console
   omp --model ollmlx/local
   ```

   Commands and configuration paths for pi, opencode, Claude Code and dsh are in [Use with coding agents](#use-with-coding-agents) and in the app's **Tools** screen.
3. For another model, open **Models**, download an MLX or GGUF model that fits your available memory and choose **Load…**. Review the launch parameters and the affected agent-configuration paths, then approve the backup and configuration changes. MLX Stack starts the main and helper model servers and the client proxy, then writes the supported harness configurations described below.

## Models

- Browse what is downloaded or search Hugging Face, by format (MLX or GGUF) and by author (mlx-community or everyone), sorted by fit score or by downloads. Each row shows size, downloads, likes and the hardware fit for this Mac: score, quality, speed, context and estimated tokens per second. These values are heuristics, not measured benchmarks.
- The **Speed** column also shows your own numbers: once a model has completed a real generation here, its fastest sustained decode appears as *measured max* (the tooltip keeps the external estimate). Rates are recorded per request of at least 32 tokens into `~/.mlx-stack/speeds.jsonl`.
- The **heart** mirrors your Hugging Face likes and opens the repository page to like or unlike there — HF accepts likes only in the browser, never from scripts. A few seconds after the click the app refreshes its liked set, so the heart fills by itself once you liked the model on the page. The **star** marks a downloaded model as a favorite and pins it to the top of Downloaded; favorites live in `~/.mlx-stack/favorites.json`.
- Both tables sort by any column: click **Score**, **Model**, **Speed**, **Size** or **RAM** in the header, click again to reverse the direction. The choice is remembered; values a model does not have sort last, and favorites stay pinned. The old Sort picker's *By score* / *By downloads* modes are part of the same state.
- The metadata line under a model's name ends with its **release date** (llmfit's catalog, or Hugging Face `createdAt` for fresh repositories, cached in `repo-dates.json`). The details panel below adds **Released** and **Downloaded** — the day the checkpoint first landed on this Mac.
- Only models that fit this Mac's RAM are offered in the catalog (text and image checkpoints alike); oversized models never appear, so there is no dead-end download. Downloaded models always stay listed.
- MLX repositories are served by `mlx_lm.server`. GGUF repositories are served by llama.cpp's `llama-server`; a macOS arm64 build is selected from GitHub releases on first use and cached by build tag under `~/.mlx-stack/llama.cpp`.
- A GGUF model can also be served by [Phollama](https://github.com/yuuichieguchi/Phollama): pick it under **Engine** in the launch parameters. The engine is offered on macOS 27 or later, the minimum of Phollama's release binary; a Phollama built for an older macOS can be named with `OLLMLX_PHOLLAMA`. Its release is pinned and SHA-256 verified like llama.cpp's and cached under `~/.mlx-stack/phollama`. MLX Stack starts it with its web UI and its web, file, shell and MCP tools switched off, and sends a request the model's sampling settings whenever the request names none. It reports no loading progress, so the bar animates until the model is ready. LoRA aliases always run on llama.cpp.
- Downloads run in the background while the loaded models keep serving. They show percentage, bytes and speed, can be paused, resumed and cancelled, and resume after a restart.
- Deleted models are remembered and marked in the catalog; they come back only through an explicit download.
- **Load…** opens the launch parameters: for GGUF models the engine (llama.cpp or Phollama), context and prompt cache sized against a shared RAM budget, KV-cache quantization, sampling (temperature, top-p, top-k, min-p), max tokens and the load and client timeouts, with a live forecast of memory use once the cache is full. They are saved per model in `~/.mlx-stack/model-settings.json`; **Defaults** returns to the stack-wide values.
- Loading shows what is happening right away: the model's row and Monitor show a progress bar with the stage and the elapsed seconds. It fills as the weights come into memory (resident memory against their size on disk), then goes through *Starting helper model* and *Warming up*. A failed start is reported with its reason.
- Models can be loaded from the window or from the status-bar menu. A stack started from a terminal is shown in Monitor and Tools but never taken over; while it occupies the model port, Load/Unload are disabled with the reason and a **Stop stack…** button (confirmed, terminates only that stack's servers on the app's ports). A model the app itself launched survives an app relaunch and is adopted back (via `controller.json` and an `--app-run` process marker), so Unload keeps working.

## Image generation

Models → **Image** lists the MFLUX checkpoints. Each row shows what the checkpoint can do, the license, the size and the RAM it needs; a licensed (gated) model needs the license accepted on Hugging Face and the token saved in **Tools** first.

| Checkpoint | Modes | Steps | License | Needs about |
|---|---|---|---|---|
| FLUX.2 klein 4B | text → image, image → image, edit with up to 10 references | 4 | Apache-2.0 | 13 GB at 4-bit (measured 10 GB) |
| FLUX.2 klein 9B / base 4B / base 9B | the same; base models take guidance | 4 / 50 | Apache-2.0 (4B) / FLUX Non-Commercial | 32 GB and up |
| FLUX 3 Image Klein (+ Base) | text → image, edit with up to 10 references | 16 / 50 | FLUX Kommunity License | 32 GB and up |
| Z-Image Turbo, Z-Image | text → image, image → image | 9 / 50 | Apache-2.0 | 48 GB (the checkpoint is stored in fp32) |
| Qwen-Image 2.1 (+ Turbo) | text → image, image → image, edit with up to 10 references and masks | 40 / 8 | Qwen Research License | 48 GB and up |
| Qwen-Image 2512, Qwen-Image Edit 2509/2511 | text → image; edits with up to 3 references | 20 | Apache-2.0 | 64 GB (58 GB checkpoints) |
| Krea 2 Turbo | text → image, image → image | 8 | Krea 2 Community License | 48 GB |
| FLUX.1 schnell / dev / Krea dev | text → image, image → image | 4 / 25 | Apache-2.0 / FLUX.1-dev Non-Commercial | 48 GB |
| FLUX.1 Kontext dev | instruction edits of one image | 25 | FLUX.1-dev Non-Commercial | 48 GB |
| FLUX.1 Fill dev | inpainting and outpainting with a mask | 25 | FLUX.1-dev Non-Commercial | 48 GB |
| SeedVR2 3B / 7B | upscaling 2×–4× | — | Apache-2.0 | 24 GB |

Sizes and RAM figures are estimates; the row in the app has the exact download size. Each checkpoint carries an image-fit rating in the shape of the text models' llmfit rating (quality, speed, fit, use case). It is a heuristic from the checkpoint's own facts: quality from its parameters with a bonus for undistilled base checkpoints, speed from steps × parameters scaled by this chip's memory bandwidth (calibrated on an M5 Max: FLUX.2 klein 4B at 4-bit, 1.8 s per step), fit from the memory it needs against the Mac's RAM. After the first generation the measured seconds per step replace the estimate — the fastest calm run counts, a run on a busy machine is ignored. The RAM is what loading needs: MFLUX quantizes on first use while the unquantized component is still in memory, so a 16 GB Mac cannot load an official checkpoint on the fly — those machines import an already-quantized `mflux-save` checkpoint instead (**Models → Image → Import model…**; Hugging Face repository or local folder, with its base model).

**Studio** has three panels: settings, canvas, and references with the queue and history.

- Modes: Text to Image, Image to Image (strength), Image Editing, Multi-reference Editing, Inpainting (a mask painter with brush size, erase, undo, clear, import and export), Upscaling — whichever the selected checkpoint supports.
- Settings: prompt, negative prompt (where the model has a negative branch), size presets from 512 to 2048 and custom sizes, steps, guidance, seed or random seed, 4/8-bit or BF16 (3, 5 and 6-bit and float16 compute under Advanced). Settings are saved per model.
- References: drag and drop, paste, or file picker; thumbnails with ordering and removal; the model's reference limit is enforced. Results can be reused as references for iterative edits without reloading the model.
- Progress: the stage, `step n/m`, elapsed and estimated remaining time from the measured seconds per step; optional step previews. Cancel stops at the next step and keeps the model loaded.
- Regenerate (same seed), Variations, Edit result, Save As, Copy, Show in Finder, Compare with the original.
- The queue runs one job at a time; queued jobs can be reordered and cancelled. Jobs that were running when the app quit come back as *interrupted*, never restarted on their own.

**Memory.** Image models share the unified memory with the text models. Before a load the app compares the estimate (weights at the chosen level, the first-materialization peak, and an activation allowance that grows with the resolution) with what is free, minus a safety margin and the KV cache a loaded text model may still claim. Three policies, switched in Studio: *Concurrent* keeps the text model loaded and refuses an image load that does not fit; *Exclusive* unloads the text model first when you approve it (never while a request is in flight); *Manual* leaves it to you and asks for an explicit *Load anyway*. After the first generation the measured peak replaces the estimate. The Monitor's **Image** scope shows the worker and runtime, the running job with a cancel action, queue counts and per-generation duration and peak memory, separate from the token metrics.

**Storage.** Generated images, thumbnails, reference copies and per-job metadata live under `~/.mlx-stack/images/` (see [Files](#files)). Prompts and reference images are never written to the logs. Individual generations can be deleted and the history cleared in Studio; `image-settings.json` holds a size limit (2 GB by default) and a retention window (30 days) that prune the oldest completed jobs, and `history: false` keeps only the newest result.

## Monitor

The Monitor follows the loaded model: a loaded or launching text model shows the LLM view, while a loaded image model or a busy image worker shows the image view — no Small-model row or API service chips there, only what actually runs for that model. The **LLM / Image** switch is manual only while both or neither are active, and that choice is remembered. The LLM scope is updated once a second for the main or the helper model, selected with the Main/Small switch.

- **Summary**: decode speed, requests since load and per minute, context used against its cap, memory and swap.
- **Generation**: decode tokens per second over the last four minutes as a line, above an activity band showing whether the model was generating, reading a prompt or waiting for the client, with a tick for every request arrival. A caption gives the same breakdown in words, for example `generating 41% · reading prompt 2% · waiting for client 57% · 32 requests in 4 min`.
- **Context usage**: context size on the same time axis, time to first token, uncached tokens and active requests.
- **System resources**: CPU history and per-core load, memory, swap, the stack's processes and the heaviest other processes.
- **Logs**: collapsed by default. Backend errors and launch failures appear at the top with a **Review logs** action.
- **Image scope**: worker state and memory, the MFLUX runtime, the active generation with its step progress and **Cancel**, queue counts, the last generation's duration and peak memory, and a **Recent generations** table (size, steps, duration, peak) whose rows open in Studio. **Unload worker** frees the image model's memory without leaving the Monitor; system resources stay shared between scopes.

Only harness traffic is counted; the watchdog and warm-up probes are excluded. On a GGUF stack the context shown is the running request's prompt plus the tokens it has generated so far. A watchdog restarts a model server that exits or stops completing requests.

## Tools

- Connection settings for pi, omp, opencode, Claude Code and dsh: launch command, endpoint, model alias and the canonical config path, with *Show in Finder* and *Copy path*.
- The latest timestamped agent-configuration backup, with *Show in Finder* and *Restore latest backup*. Restoration asks for confirmation before replacing current configs.
- The stack's own files: model defaults, global context limits, omp roles, the logs folder and the Hugging Face account. **Sign in…** validates the token with Hugging Face before saving it (mode 0600, `~/.mlx-stack/hf-token`); the row then shows *Signed in as…*, with *Change…* and *Sign out*.

⌘1 to ⌘4 switch between Models, Monitor, Studio and Tools; ⌘W closes the window and keeps the app in the status bar, where **Quit MLX Stack** stops the models and quits. The app follows the system appearance, Dark or Light.

## Use with coding agents

Loading a model writes the supported harness configuration and points the agents at the client proxy on `127.0.0.1:4000`:

| Harness | Start | Configuration |
|---|---|---|
| pi | `pi --model ollmlx/local` | `~/.pi/agent/models.json` |
| omp | `omp --model ollmlx/local` | `~/.omp/agent/models.json` and `~/.omp/agent/config.yml` |
| opencode | `opencode --model ollmlx/local` | `~/.config/opencode/opencode.json` |
| Claude Code | `claude --settings ~/.mlx-stack/configs/claude.json` | `~/.mlx-stack/configs/claude.json` |
| dsh (DeepSeek Harness) | `dsh web --patch ~/.mlx-stack/configs/dsh-ollmlx.yml` | `~/.mlx-stack/configs/dsh-ollmlx.yml` |

For pi, omp and opencode, the harness path becomes a symlink to its canonical copy in `~/.mlx-stack/configs`; an existing regular file is copied there on first setup. Other settings in plain JSON are preserved, while MLX Stack updates its own provider entries. opencode JSONC is left unchanged, and a non-standard omp `modelRoles` layout needs manual editing. Claude Code uses a generated file in the canonical directory.

Before every model load, the app lists every configuration path that may change and requires explicit approval. Each write is transactional: MLX Stack creates a timestamped backup under `~/.mlx-stack/config-backups`, applies file and symlink changes atomically, and restores the backup automatically if any write fails. If a regular harness file and its canonical copy have diverged, the load stops instead of replacing either version.

Use **Tools → Restore latest backup** to undo the most recent configuration write, or `local-llm rollback` from the backend CLI. Backups can contain the same credentials as the original agent configs; keep the backup directory private.

dsh is different: the overlay only adds a provider, so nothing in `$DSH_HOME` is rewritten. It declares the custom provider `ollmlx` with the OpenAI Chat Completions protocol, the base URL and the local key as an `Authorization` header — no environment variable needed. The same values can be entered in dsh's Web UI via **Settings → Models → Add model provider → Custom model API**.

![dsh's model picker with MLX Stack as a provider](docs/dsh-provider.png)

The proxy speaks both APIs:

| API | Endpoints | Used by |
|---|---|---|
| OpenAI | `POST /v1/chat/completions`, `GET /v1/models` | pi, omp, opencode |
| Anthropic | `POST /v1/messages` | Claude Code |

- Model names: `local` is an alias for the loaded main model and `small` for the helper. The full repository names of the loaded models are also accepted. Any other name is refused with `404`, because the model server would otherwise load whatever repository a request names.
- Anthropic requests are translated to chat completions, streaming and tool use included. Actual tool-use support depends on the loaded model and the harness.
- Send the key from the harness configs as `Authorization: Bearer …` or `x-api-key`.
- The helper model (`mlx-community/Qwen3-0.6B-4bit` by default, override with `OLLMLX_SMALL_MODEL`) answers short background calls so they do not queue behind the main model.

### Images API

The same proxy serves an OpenAI-compatible Images API on the same endpoint, `http://127.0.0.1:4000/v1`, with the same key. It works whether or not a language model is loaded: the app keeps the proxy on port 4000 whenever no text stack is running. Image models are listed by `GET /v1/images/models`; `/v1/models` keeps listing only the text models.

```console
export KEY=sk-local-llm
curl -s http://127.0.0.1:4000/v1/images/generations \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model": "flux2-klein-4b", "prompt": "A puffin standing on a cliff", "size": "1024x1024", "n": 1}' \
  | jq -r '.data[0].b64_json' | base64 -d > puffin.png

curl -s http://127.0.0.1:4000/v1/images/edits \
  -H "Authorization: Bearer $KEY" \
  -F model=flux2-klein-4b -F prompt="Put the sailboat in front of the lighthouse" \
  -F image=@lighthouse.png -F image=@sailboat.png \
  | jq -r '.data[0].b64_json' | base64 -d > edit.png
```

- `POST /v1/images/generations` (JSON) and `POST /v1/images/edits` (multipart: `image` once or several times, optional `mask`). Supported fields: `model`, `prompt`, `n` (1–4), `size` (`WxH` in multiples of 16, or `auto`), `response_format` (`b64_json` only), `output_format` (`png` | `jpeg`), `output_compression`. OpenAI's `quality`, `style`, `background`, `moderation`, `user`, `partial_images` and `stream` are rejected with `400` rather than ignored.
- MLX Stack extensions: `negative_prompt`, `steps`, `guidance`, `seed`, `quantize` (3–8, `null` for BF16), `image_strength`, and `unload_llm: true` to approve unloading the text model under the exclusive policy.
- Masks follow OpenAI's convention: the area to regenerate is transparent. Models without mask support refuse the field.
- A request never downloads a model: an undownloaded checkpoint answers `409 model_not_downloaded`; the memory budget answers `409 memory_budget` with the reason. Errors use OpenAI's `{"error": {"message", "type", "code"}}` shape.

Long generations are asynchronous through a MLX Stack-specific API on the same endpoint:

| Endpoint | |
|---|---|
| `POST /v1/images/jobs` | Create a job from the same fields (`model`, `prompt`, optional `images` from earlier results as `job:<id>`, `mask`, …); answers `202` with the job |
| `GET /v1/images/jobs` | Queue and history |
| `GET /v1/images/jobs/{id}` | State, progress, timings, measured peak memory, error |
| `GET /v1/images/jobs/{id}/events` | Server-sent events: `state`, `progress` (`step`, `steps`, `elapsed`, `seconds_per_step`, `eta`), `preview`, then `done` |
| `POST /v1/images/jobs/{id}/cancel` | Cancel a queued or running job |
| `GET /v1/images/jobs/{id}/image` | The PNG or JPEG |

Job states: `queued`, `loading_model`, `encoding_prompt`, `processing_references`, `generating`, `decoding`, `saving`, `completed`, `cancelled`, `failed`, `interrupted`.

### MCP for coding agents

`python -m local_llm.mcp` is an stdio MCP server that calls the same queue through the app's local API — no second inference path. Tools: `list_image_models`, `get_image_model_capabilities`, `generate_image`, `edit_image` (local image files), `get_image_job_status`, `cancel_image_job`, `get_generated_image`. The app must be running.

```console
claude mcp add mlx-stack-images -- ~/.mlx-stack/mlx-stack-venv/bin/python -m local_llm.mcp
```

For Codex, OMP, Cursor and Claude Desktop the **Tools** screen shows the exact snippets (`[mcp_servers.mlx-stack-images]` for `~/.codex/config.toml`, a `mcpServers` JSON entry elsewhere). MLX Stack never edits those files.

## Privacy and limits

- MLX Stack's proxy and model traffic stays on loopback; it does not use a hosted inference API. Coding agents are separate programs and can have their own telemetry, update checks or other network traffic.
- Dependency installation (the backend's, and the MFLUX runtime when an image model is first selected) contacts Python package indexes. Model search and downloads contact Hugging Face; its DNS fallback can contact Cloudflare's `1.1.1.1` DNS-over-HTTPS service. The hardware catalog comes from the llmfit repository on GitHub. Managed llama.cpp, Phollama and optional model-runtime downloads also contact GitHub. An optional Hugging Face token is used for Hugging Face requests.
- Only the chat/model and image API operations listed above are documented; this is not a complete implementation of every OpenAI or Anthropic API endpoint.
- Generated images, their prompts and reference copies are stored under `~/.mlx-stack/images` until deleted; nothing is uploaded. Prompts and reference images are not written to logs. Image models keep their own licenses (table above); several are gated on Hugging Face.
- Image RAM figures are estimates until the first generation measures the peak. LoRA adapters are local `.safetensors` files only. ControlNet, MFLUX's PiD decode, Redux, Depth and in-context variants are not exposed. MFLUX's text encoders stay resident in the worker, so peak memory is higher than MFLUX's command line, which frees them during denoising.
- Fit scores, RAM forecasts and estimated tokens per second are guidance, not reproducible performance measurements. Model size, available memory, context length and cache settings can prevent a model from loading or serving a session.
- The managed llama.cpp and Phollama builds and their SHA-256 are pinned by the MLX Stack release and verified before installation. For a custom, already installed server, set `OLLMLX_LLAMA_SERVER` or `OLLMLX_PHOLLAMA`.
- The app is local-only and is not designed to expose models to other machines or to isolate multiple local users.

## Backend without the app

The same backend runs headless from `Backend/local-llm`:

| Argument | |
|---|---|
| `serve <org/model> [quant] [--approve-configs]` | Start a model in the foreground; preview and back up agent configs before updating them. Interactive runs ask for approval; non-interactive runs require `--approve-configs`. Ctrl-C or SIGTERM stops it |
| `list` | Downloaded models with size and RAM estimate |
| `stop` | Stop the model servers an interrupted run left on the stack's ports; model servers on other ports are left alone |
| `rollback [--yes]` | Restore the latest agent config backup; asks unless `--yes` is supplied |
| `rm [org/repo…]` | Delete downloaded models; prompts when called without arguments |
| `token [hf_… \| --clear]` | Show, save or clear the Hugging Face token |
| `widget` | Open MLX Stack.app |

Ports and limits are set with environment variables. In the app, the launch parameters chosen in Models take precedence.

| Variable | Default | |
|---|---|---|
| `MLX_PORT` | `19797` | Main model server |
| `MLX_SMALL_PORT` | `8081` | Helper model server |
| `PROXY_PORT` | `4000` | Client proxy |
| `WIDGET_PORT` | `19798` | Local API of the app |
| `MLX_MAX_CTX` | `110000` | Hard context ceiling in tokens |
| `MLX_PROMPT_CACHE_BYTES` | `17179869184` | Prompt cache limit, `0` disables it |
| `MLX_KV_BITS`, `MLX_KV_GROUP_SIZE` | `0`, `64` | KV-cache quantization, `0` disables it |
| `LOAD_TIMEOUT`, `CLIENT_TIMEOUT` | `900`, `1800` | Seconds to wait for the weights; budget per request |
| `OLLMLX_TEMP`, `OLLMLX_TOP_P`, `OLLMLX_TOP_K`, `OLLMLX_MIN_P` | `0.0`, `1.0`, `0`, `0.0` | Sampling defaults of the model server |
| `OLLMLX_MAX_TOKENS` | `32768` | Longest answer, in tokens |
| `OLLMLX_SMALL_MODEL`, `OLLMLX_LLAMA_SERVER` | | Helper model; path to a `llama-server` binary |
| `OLLMLX_GGUF_ENGINE` | `llama.cpp` | Engine for GGUF models: `llama.cpp` or `phollama` |
| `OLLMLX_PHOLLAMA` | | Path to a Phollama binary; default: a managed download |
| `MLX_STACK_HOME` | `~/.mlx-stack` | Settings, configuration and logs |

## Files

```
~/.mlx-stack/
├── mlx-stack-venv/         Python environment of the bundled backend
├── configs/                harness configuration, canonical copies
├── config-backups/         timestamped agent config snapshots and manifests
├── logs/                   app.log, mlx-stack.log, mlx-server.log, mlx-small.log,
│                           proxy.log, mlx-watchdog.log, llama-server.log,
│                           phollama.log, mflux.log (worker), mflux-install.log
├── runtimes/mflux/         the MFLUX runtime: venv/ and state.json (installed on demand)
├── images/                 outputs/, thumbnails/, references/, metadata/, jobs.json
├── llama.cpp/              cached llama-server builds for GGUF models
├── phollama/               cached Phollama releases, the other GGUF engine
├── model-settings.json     launch parameters per model
├── image-settings.json     generation settings per image model, resource policy, measured peaks
├── context-settings.json   stack-wide context and prompt-cache limits
├── launch.json             stage of the model being loaded, removed when it serves
├── controller.json         ownership record that re-adopts the app's stack after a relaunch
├── setup.json              the first run's one decision: the model it set up, or why it did not
├── downloads.json          unfinished downloads
├── deleted-models.json     models deleted locally
├── favorites.json          starred models, pinned to the top of Downloaded
├── repo-dates.json         release dates remembered from HF listings
├── speeds.jsonl            real decode rates per request, the source of "measured max"
└── hf-token                Hugging Face token
```

Server and proxy logs keep the previous run as `.log.1`.

## Build from source

Requirements: macOS 14+, Apple Silicon, Swift Command Line Tools and [uv](https://docs.astral.sh/uv/). The build bundles `uv` into the app.

```console
./build.sh 0.2.1
open "build/MLX Stack.app"
```

The script compiles the Swift sources in `Sources/` with `MACOSX_DEPLOYMENT_TARGET=14.0` and verifies the resulting Mach-O minimum before packaging. It copies the backend from `Backend/`, ad-hoc signs the bundle and writes `releases/MLXStack-v<version>.zip` plus the corresponding `.zip.sha256`. It does not notarize the app; the cask separately pins the release archive's SHA-256. Verify a downloaded pair from the `releases` directory with `shasum -a 256 -c MLXStack-v<version>.zip.sha256`.

## Tests

```console
swiftc Sources/MemoryBudget.swift Tests/MemoryBudgetTests.swift -o /tmp/mlx-memory-budget-tests
/tmp/mlx-memory-budget-tests
swiftc Sources/LoadActions.swift Tests/LoadActionsTests.swift -o /tmp/mlx-load-actions-tests
/tmp/mlx-load-actions-tests
PYTHONPATH=Backend ~/.mlx-stack/mlx-stack-venv/bin/python -m unittest discover -s Backend/tests -v
```

The image tests use a stand-in worker (`Backend/tests/mock_mflux_worker.py`): no model is downloaded and no GPU work runs. Two suites are opt-in because they need the MFLUX runtime and a downloaded checkpoint:

```console
# the catalog against the installed MFLUX (repositories, pinned revisions, signatures)
PYTHONPATH=Backend ~/.mlx-stack/mlx-stack-venv/bin/python -m unittest discover -s Backend/tests -p "test_image_models_upstream.py"
# real inference: text to image, edits, cancel, unload, the Images API through the proxy
MLX_STACK_MFLUX_INTEGRATION=1 MLX_STACK_INTEGRATION_MODEL=flux2-klein-4b \
  PYTHONPATH=Backend ~/.mlx-stack/mlx-stack-venv/bin/python -m unittest discover -s Backend/tests -p "test_mflux_real.py"
```

## How it runs

At launch the app uses its bundled `uv` to prepare `~/.mlx-stack/mlx-stack-venv`, installs the backend from `Contents/Resources/backend` as a regular package and starts `python -m local_llm.widget`, the local API on port 19798. The backend is reinstalled whenever its files in the bundle change.

Loading a model starts `python -m local_llm serve <model> --approve-configs` after the app's preview and approval, runs the client proxy in its own thread and the model servers as foreground children. Quitting the app, or choosing **Exit** in the status-bar menu, stops them all.

Image generation runs in one supervised worker process per loaded image model: the local API starts `~/.mlx-stack/runtimes/mflux/venv/bin/python mflux_worker.py`, talks to it over stdin/stdout, and the worker keeps the model loaded between jobs. A different checkpoint, quantization or adapter set restarts the worker, so the previous model's memory is released by the operating system. The worker never downloads anything: weights arrive through the app's own resumable downloader at the revision MFLUX pins, and the worker runs with `HF_HUB_OFFLINE=1`. The design is documented in [docs/design/mflux-integration.md](docs/design/mflux-integration.md).

## Help

- [Documentation site](https://mukhanov.github.io/mlx-stack/) — install, a guide per coding agent, the memory calculator and benchmarks
- [Troubleshooting](docs/troubleshooting.md) — Gatekeeper and the bundled `uv`, first launch, downloads, memory, loading failures, agent connections, logs
- [Compatibility](docs/compatibility.md) — systems, backends, harnesses, model formats and known limits
- [Roadmap](ROADMAP.md), [contributing](.github/CONTRIBUTING.md), the [code of conduct](.github/CODE_OF_CONDUCT.md), the [security policy](.github/SECURITY.md) and the [changelog](CHANGELOG.md)

## License

MIT
