# Compatibility

What MLX Stack runs on and talks to. Everything here is stated by the repository
(README, `build.sh`, `Backend/`); anything not listed is untested.

## System requirements

- macOS 14 (Sonoma) or later, Apple Silicon (arm64). The build targets
  `arm64-apple-macosx14.0` (`build.sh`) and the Homebrew cask requires
  `arch: :arm64` and `macos: :sonoma` (`Casks/mlx-stack.rb` in the tap).
- A Homebrew version with the `brew trust` command for the cask install
  (README, *Install*), or the release zip built and verified with `shasum`.
- Internet access for first launch (backend dependencies), the on-demand MFLUX
  runtime, catalog refreshes and model downloads (README, *Install*).
- Releases are ad-hoc signed and not notarized; see
  [troubleshooting](troubleshooting.md) for the Gatekeeper consequences.

## Backends

| Backend | Serves | Version pin | Where |
|---|---|---|---|
| mlx-lm | MLX language models | `mlx-lm>=0.25` (`Backend/pyproject.toml`) | installed into `~/.mlx-stack/mlx-stack-venv` |
| llama.cpp | GGUF models | pinned build `b13032` (`Backend/local_llm/llamacpp.py`), SHA-256 verified, cached per build under `~/.mlx-stack/llama.cpp/` | managed download |
| Phollama | GGUF models, chosen per model (`OLLMLX_GGUF_ENGINE=phollama`) | pinned release `v0.13.0` (`Backend/local_llm/phollama.py`), SHA-256 verified, cached per version under `~/.mlx-stack/phollama/`; offered on macOS 27 or later, the binary's minimum | managed download |
| MFLUX | image models | `mflux==0.24.0` with every dependency pinned (`Backend/runtimes/mflux/pyproject.toml`, `uv.lock`) | own venv at `~/.mlx-stack/runtimes/mflux/`, installed on demand (~210 MB) |

- A custom, already installed `llama-server` can be used via `OLLMLX_LLAMA_SERVER`;
  a self-built Phollama via `OLLMLX_PHOLLAMA`, the only way to run it below macOS 27.
- Phollama starts with its web UI and its web, file, shell and MCP tools switched
  off, requires the local key, and cannot serve LoRA aliases (they stay on llama.cpp).
- The helper model default is `mlx-community/Qwen3-0.6B-4bit`
  (`Backend/local_llm/config.py`), overridable with `OLLMLX_SMALL_MODEL`.

## Coding agents

All harnesses talk to the client proxy on `127.0.0.1:4000`
(OpenAI `POST /v1/chat/completions`, `GET /v1/models`; Anthropic
`POST /v1/messages`). Loading a model writes the configuration
(`Backend/local_llm/clients.py`):

| Harness | Configuration | API |
|---|---|---|
| pi | `~/.pi/agent/models.json` → canonical copy in `~/.mlx-stack/configs/` | OpenAI |
| omp | `~/.omp/agent/models.json`, `~/.omp/agent/config.yml` (the `smol` role) | OpenAI |
| opencode | `~/.config/opencode/opencode.json` | OpenAI |
| Claude Code | `~/.mlx-stack/configs/claude.json`, used with `claude --settings …` | Anthropic |
| dsh (DeepSeek Harness) | overlay `~/.mlx-stack/configs/dsh-ollmlx.yml`, applied with `dsh web --patch …`; nothing in `$DSH_HOME` is rewritten | OpenAI |

For pi, omp and opencode the harness path becomes a symlink to its canonical
copy; an existing regular file is copied there on first setup. The MCP server
(`python -m local_llm.mcp`, stdio) exposes the image tools to any MCP client;
MLX Stack never edits MCP client files itself.

## Model formats

- **MLX** — Hugging Face repositories with `.safetensors` weights (e.g.
  mlx-community), served through `mlx_lm.server`.
- **GGUF** — served through the managed llama.cpp build, or through Phollama when
  the model's launch settings say so; tokenizer support is bounded by that build
  (qwen4-family tokenizers need b13032, v0.2.1).
- **Image checkpoints** — MFLUX layouts: FLUX.2, FLUX 3, Z-Image, Qwen-Image,
  Krea 2, FLUX.1 and SeedVR2 families, plus community checkpoints and
  `mflux-save` outputs registered in the app. Registration requires an MFLUX
  layout (`model_index.json`).
- LoRA adapters: local `.safetensors` files only.

## Known limits

From README, *Privacy and limits*:

- Loopback only: all services bind to `127.0.0.1`; the app is not designed to
  expose models to other machines or to isolate multiple local users of the same
  Mac.
- Not a complete OpenAI or Anthropic API implementation — only the documented
  chat/model and image operations exist.
- Image RAM figures are estimates until the first generation measures the peak;
  MFLUX's text encoders stay resident, so peak memory is higher than MFLUX's own
  command line.
- MFLUX ControlNet, PiD decode, Redux, Depth and in-context variants are not
  exposed.
- Fit scores, RAM forecasts and estimated tokens per second are guidance, not
  reproducible measurements.
- Model size, available memory, context length and cache settings can prevent a
  model from loading or serving a session; the hard context ceiling defaults to
  110 000 tokens (`MLX_MAX_CTX`).
