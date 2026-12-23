# Product

<!-- impeccable:product-schema 1 -->

## Platform

macos

Native macOS menu-bar app (SwiftUI on AppKit, min macOS 14, Apple Silicon) with a bundled
Python backend. None of the schema's mobile values apply; `macos` is recorded as the bare value.

## Stack

Already answered by the codebase: a single SwiftPM-free `swiftc` build (`build.sh`) plus
`Backend/local_llm` (Python 3.12, `mlx-lm`, `huggingface-hub`, `psutil`). Plain `swiftc` cannot
load the SwiftUI macro plugin, so view state uses `ObservableObject` classes, not `@State`.

## Users

Two audiences of equal weight (confirmed):

1. Developers who run coding agents (Claude Code, omp, opencode, Cursor, Cline, Codex, dsh)
   on an Apple Silicon Mac and want those agents served by local models instead of a cloud.
   Their job: pick a model that fits the Mac, load it, point the agents at it, see what the
   Mac is doing.
2. People who generate images locally (FLUX, Z-Image, Qwen-Image class checkpoints) and want
   a queue, references, masks and history without a notebook.

## Product Purpose

Serve local MLX and llama.cpp models to coding agents over OpenAI- and Anthropic-compatible
APIs on localhost, with a model manager and a live monitor. Success: an agent completes a
request against a model the user chose and loaded through the app, with no manual server
management, and the user can tell from the menu bar what the Mac is doing.

On a fresh install the first run makes the choice itself: the checkpoint recommended for the
Mac's memory is downloaded, loaded and wired into the agents, so the one-command install needs
no second step. Its one decision lives in `~/.mlx-stack/setup.json`; an install that already
has models, or a stack started from a terminal, is left alone.

## Positioning

- RAM-budgeted launches with a live memory forecast (weights, prompt cache, context) before
  and during a load; an image job gets the same budget decision.
- One proxy serves both API shapes; the stack's own readiness probes are excluded from the
  traffic statistics.
- Agent configurations are generated as canonical copies under `~/.mlx-stack/configs` with
  symlinks where each tool expects them; dsh is configured through an overlay, never by
  rewriting its own file. The app never edits a tool's config in place.
- Real loading progress (stage, percent from RSS, elapsed), never a timer. Phollama reports
  none: its load shows an animated bar and the elapsed seconds.
- No telemetry from MLX Stack. Its only network use is model downloads, the llmfit catalog,
  llama.cpp and Phollama releases and DNS-over-HTTPS resolution for those.
- Loopback-only ports with `Host`/`Origin` guards on the local API and the proxy.

## Operating Context

- Menu-bar item with one window: Models, Monitor, Studio, Tools (⌘1–⌘4 in that order), ⌘W closes
  the window, ⌘Q quits; the status menu shows the current state without opening the window.
- Ports: main model `19797`, helper `8081`, client proxy `4000`, app API `19798`.
- Files live under `~/.mlx-stack` (logs, configs, images, runtimes); llama.cpp under
  `~/.mlx-stack/llama.cpp`, Phollama under `~/.mlx-stack/phollama`.
- Distribution: `install.sh` (`curl … | sh`) is the one-command entry — the Homebrew cask via
  `brew tap mukhanov/mlx-stack` and `brew trust` when Homebrew is installed, else the release
  zip with its SHA-256 checked — and it opens the app and leaves the rest to the first launch.
  The app is ad-hoc signed; the README says what Gatekeeper does with that.
- Package and launcher names `local_llm` / `local-llm` are load-bearing for spawning and
  install; prose names the backend as this repository's own code and keeps the tap as the
  distribution channel only.

## Capabilities and Constraints

- Text models: MLX (`mlx-lm`) and GGUF serving — llama.cpp by default, Phollama as a
  per-model alternative on macOS 27+ (no LoRA adapters) — with per-model context, cache and
  sampling settings, download management from Hugging Face including gated models (token
  file `~/.mlx-stack/hf-token`, read on every request; editable in Tools).
- Image generation (Studio): MFLUX runtime, FLUX/Z-Image-class checkpoints, text-to-image,
  image-to-image, editing, multi-reference, inpainting, upscaling, queue, history, MCP server
  for agents. Status: an experiment, developed on demand (confirmed); not a second pillar.
- Monitor: real generation speed, request counts, TTFT and prompt-cache hits, context usage,
  memory and swap, CPU and cores, per-process memory, log tail.
- Known limits to keep stating honestly: model servers on `19797`/`8081` are callable by any
  local process without a key (`mlx-lm` has no `--api-key`; Phollama takes the local key);
  loopback separates this Mac from the network, not one user of the Mac from another.
- The app follows the system appearance (Dark and Light); the README screenshots are dark.

## Brand Commitments

- Name: MLX Stack. Repo, app bundle, Homebrew cask and README use it consistently.
- Voice: short, factual, technical; Russian only in conversation, English in product copy,
  README and source comments.
- Visual world as built: a restrained, terminal-like instrument panel (monospaced data, a
  green/yellow/red heat scale, status chips). Audited, not to be redesigned casually.

## Evidence on Hand

- `docs/monitor.png`, `docs/models.png`, `docs/studio.png`, `docs/tools.png`,
  `docs/dsh-provider.png`: offscreen renders of the app's real SwiftUI views; the dsh screenshot
  is from dsh's real model picker.
- Release zips under `releases/`, a Homebrew cask, an entry in antranapp/awesome-mlx.
- No testimonials, customers, benchmarks or pricing exist; future work must not invent them.
  Speed figures in the UI are estimates until a measured generation replaces them.

## Product Principles

1. Honest state. Every screen says what the Mac is doing from real measurements; progress
   never moves on a timer and warnings name their numbers.
2. No dead ends. An offline or error state offers the next step on every screen, with the
   same card and the same words.
3. Leave the user's tools alone. Configs are generated copies and symlinks; the live stack is
   never restarted or replaced from under the user.
4. One Mac, one user. Loopback is the boundary; the product never claims more.
5. Boring design. Native macOS conventions (menus, shortcuts, alerts, appearance) over novelty.

## Accessibility & Inclusion

Basic level (confirmed): every control has a label and a tooltip, text meets WCAG AA contrast,
rows and cells have reading order and names, and keyboard access exists where it is cheap
(⌘1–4, ⌘W, Return/Space on rows, Esc cancels). Complete VoiceOver traversal of every flow is
not a requirement now.
