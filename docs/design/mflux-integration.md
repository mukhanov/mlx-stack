# MFLUX integration — design and progress

Status: in progress. This document records the architectural decisions behind native
image generation in MLX Stack, the alternatives that were rejected and why, the known
limitations, and a checklist that tracks the implementation.

Everything stated about MFLUX below was verified against the source of release
**mflux 0.24.0** (tag `v.0.24.0`, commit `8a7fd0a`), the latest stable release at the
time of writing. The Python API, model registry (`AVAILABLE_MODELS`), pinned revisions
(`ModelRevisions.PINNED`), download patterns (weight/tokenizer definitions), default
step counts (`MODEL_INFERENCE_STEPS`) and reference-image limits were read from that
code, not from memory. `tests/test_image_models_upstream.py` re-checks the registry in
this repository against the installed runtime whenever the MFLUX runtime is installed.

## 1. Goal and non-goals

MLX Stack becomes a local multimodal inference platform: text models (mlx-lm, llama.cpp)
and image models (MFLUX) share one process supervisor, one memory budget, one download
manager, one local API and one monitor.

Non-goals: no standalone application, no web UI, no shell-script orchestration, no
second API gateway, no cloud inference, no bundled weights, no telemetry.

## 2. What existed, and what is reused

| Concern | Existing component | Reused for images |
| --- | --- | --- |
| Process supervision | `servers.py` children + watchdog; `widget.StackController` spawns `local_llm serve` | New `imaging.ImageService` follows the same pattern: children of the app API, parent-death watchdog, restart on demand |
| Downloads | `hf.py` (DoH pinning, resumable ranged fetch, lock per repo), `widget.DownloadManager` | Extended with `revision` and `allow_patterns`; image checkpoints download at the revision MFLUX pins |
| Catalog | `model_catalog.py` + llmfit | Gains a modality (`llm` / `image`) and a runtime filter; image rows come from `image_models.py` |
| Memory | `hf.memory_*`, `MemoryBudget.swift` | New pure `image_memory.py` for diffusion estimates and the load decision; the LLM figures feed into it |
| API | `widget.py` local API (:19798, Host/Origin guarded), `proxy.py` (:4000, API key) | Image endpoints live on the local API; the proxy forwards `/v1/images/*` so the public endpoint stays `http://127.0.0.1:4000/v1` |
| Config storage | `~/.mlx-stack/*.json`, atomic writes | `image-settings.json`, `images/jobs.json`, `images/metadata/*.json` |
| Monitoring | `monitor.py` log tails, `snapshot()` | New `images` section in the snapshot; `mflux` log tag |

Limitations of the existing code that shaped the design:

- The proxy is a thread of the LLM stack controller, so it only exists while a text
  model is loaded. Image generation must work on a machine that never loads an LLM
  (a 16 GB Mac). See decision D8.
- `hf.download` only fetches `main`. MFLUX only accepts a cached snapshot of the exact
  commit it pins (`PathResolution._find_complete_cached_snapshot`), so downloads had to
  become revision-aware.
- `scan_installed` treats any repository with top-level safetensors as an LLM. Krea 2
  keeps `turbo.safetensors` at the repository root, so image repositories must be
  classified before that test.

## 3. Decisions

### D1 — A thin native worker adapter, not mfluxible

mfluxible is a FastAPI/uvicorn application with its own authentication, configuration
file, A1111 and chat routes, VLM sidecars and custom schedulers. Reusing it would add a
second HTTP server and a second gateway, which the requirements rule out, and it binds
one model per process to one HTTP port.

MLX Stack instead ships `local_llm/mflux_worker.py`: a small, self-contained script that
runs inside the MFLUX environment, calls the MFLUX Python API directly, and speaks
newline-delimited JSON over stdin/stdout with the supervisor in the app's process. No
CLI process is spawned per request; the model stays loaded between requests.

mfluxible's engine was used as a cross-check for the OpenAI Images request mapping and
for capability flags that differ per MFLUX variant (which classes take LoRA, which can
decode step previews).

### D2 — A separate, lazily installed Python environment

MFLUX 0.24.0 pulls `torch` (139 MB wheel), `opencv-python`, `matplotlib`,
`transformers`, `tokenizers` and `mlx>=0.32,<0.33`. The app's own environment is
installed on first launch and must stay small for users who only serve text models.

`Backend/runtimes/mflux/pyproject.toml` + `uv.lock` pin the runtime (`mflux==0.24.0`,
83 locked packages). The lock is universal; on macOS arm64 with Python 3.12 it installs
17 wheels, about 210 MB compressed and 1.2 GB on disk. The app installs it with its
bundled `uv` (`uv sync --locked --no-dev`) into `~/.mlx-stack/runtimes/mflux/venv`
when the first image model is selected. Nothing in the base application changes for
LLM-only users.

A separate environment also removes any mlx version coupling between mlx-lm and MFLUX
(the app currently locks mlx 0.32.3 with mlx-lm 0.32.0; MFLUX resolves mlx 0.32.5).

### D3 — Worker protocol and lifecycle

- One JSON object per line on stdin and stdout: `{id, op, args}` requests, `{id, ok, ...}`
  replies, `{event, ...}` notifications (progress, preview, stage). Everything MFLUX or
  its dependencies print goes to stderr and is captured in `logs/mflux.log`.
- One model per worker process. Loading a different checkpoint, quantization, LoRA set
  or compute precision restarts the process. MFLUX asks for exactly this ("a new model,
  `-q`, `compute_precision` or LoRA needs a new `load()`; drop the old model first"), and
  a fresh process guarantees that Metal memory from the previous model is gone.
- Unloading terminates the worker. Memory release is then an operating-system fact, not
  a hope about garbage collection. An optional idle timeout unloads automatically.
- The supervisor respawns the worker on demand after a crash or an out-of-memory kill;
  queued jobs continue with a `loading_model` stage. The active job fails with the
  worker's exit reason.
- The worker never downloads anything: it runs with `HF_HUB_OFFLINE=1`. Weights are
  fetched by the app's downloader before a load is allowed (D5).

### D4 — Progress, previews and cancellation

- Progress comes from MFLUX's own callbacks: `before_loop`, `in_loop(t, …)`,
  `after_loop`. The step counter shown in the UI is the `t` MFLUX reports; elapsed time
  is measured in the worker; the ETA is derived from measured steps per second and is
  only shown after enough steps exist. Nothing is simulated.
- Intermediate previews decode the current latents through the VAE from `in_loop`. A
  decode costs time (about a second at 1024×1024), so previews are throttled to at most
  one per 1.5 s, scaled down, and can be switched off. Models without a VAE (Iris) or a
  latent creator (Boogu) report no previews.
- MFLUX has no cancel API. Its loops catch `KeyboardInterrupt`, call the interrupt
  callbacks and raise `StopImageGenerationException`. The worker's in-loop and
  before-loop callbacks raise `KeyboardInterrupt` when a cancel is pending, which takes
  MFLUX's own interrupt path between two steps, leaving the model loaded and usable.
  If a job does not reach its next step within the grace period (10 s), or a hard
  generation timeout expires, the supervisor terminates the worker; the model is then
  reported as unloaded and the next job reloads it.

### D5 — Weights: the app downloads, MFLUX only reads

- Registry checkpoints download at the commit MFLUX pins (`ModelRevisions.PINNED`),
  restricted to the files MFLUX reads for that family (weight and tokenizer download
  patterns). For FLUX 3 that is 20.3 GB instead of the 43 GB repository.
- Third-party checkpoints (not pinned) download `main`; MFLUX accepts any complete
  cached snapshot of them.
- Loading runs offline. A request can never trigger a download or pick an arbitrary
  repository: a model must be in the catalog, or imported explicitly by the user.
- MFLUX never passes `trust_remote_code`; repositories are read as safetensors and
  tokenizer JSON. The import mechanism only accepts Hugging Face repository ids or local
  directories and names the MFLUX base model explicitly (`base_model`), exactly like
  `--model <repo> --base-model <alias>`.

### D6 — Runtime and model capabilities are separate

`runtimes.py` declares what each runtime can do in principle. `image_models.py`
declares what each checkpoint can do, based on the MFLUX variant classes its weights
load into and the signature of their `generate_image`:

| Capability | Derived from |
| --- | --- |
| `text_generation`, `vision_understanding` | text catalog (pipeline tag / llmfit) |
| `image_generation` | a txt2img variant (`ZImageTurbo`, `Flux2Klein`, `Flux3Klein`, `QwenImage`, `QwenImage21`, `Krea2`, `Flux1`) |
| `image_editing` | an edit variant with one reference (`Flux1Kontext`, `QwenImageEdit`, `Flux2KleinEdit`, `Flux3KleinEdit`, `QwenImage21Edit`) |
| `multi_image_editing` | an edit variant taking a list of references (FLUX.2, FLUX 3 up to 10, Qwen-Image-Edit, Qwen-Image-2.1 up to 10) |
| `inpainting` | `Flux1Fill` (`masked_image_path`), `QwenImage21Controlnet`/`QwenImage21Edit` (`mask_image`) |
| `controlnet` | a registry entry with `controlnet_model` |
| `upscaling` | `SeedVR2` |
| `lora` | constructors that take `lora_paths` |

Future modalities (audio, speech, embeddings) add a runtime entry and a catalog;
nothing in the queue, storage or API assumes raster images.

### D7 — Memory budget

Apple Silicon unified memory is shared by the OS, LLM weights, KV cache, the diffusion
transformer, text encoders, VAE and intermediate tensors. `image_memory.py` is pure and
unit-tested on 16, 24, 32, 48, 64, 96 and 128 GB profiles.

Three numbers per (model, quantization, resolution):

1. **Load peak** — MFLUX quantizes on the fly: `WeightApplier.apply_and_quantize`
   calls `model.update(weights)` with the full unquantized weights and only then
   `nn.quantize`. So loading needs about the checkpoint's size on disk plus a small
   overhead, whatever quantization is requested. Checkpoints that are already quantized
   (an `mflux-save` output) load at their stored size.
2. **Resident** — on-disk size × bytes-per-element ratio of the requested level
   (mlx groups of 64 with fp32 scale and zero: 4-bit ≈ 0.3125×, 6-bit ≈ 0.4375×,
   8-bit ≈ 0.5625× of bf16) for quantizable components, 1.0× for components MFLUX
   excludes from quantization (VAE; the text encoders of Qwen-Image, Qwen-Image-2.1 and
   Krea 2).
3. **Generation peak** — resident weights plus an activation allowance that scales
   linearly with pixel count. The allowance per family is calibrated from the peaks
   published in the MFLUX READMEs (FLUX 3: 4.3 GB above weights at 1024×1024 for
   q4–q8; Qwen-Image-2.1: 27 GB peak at q8) with a conservative default for families
   without published figures. No token-per-second heuristic is involved.

Decision rule (Concurrent policy): `generation peak ≤ available memory − safety margin
− LLM growth reserve`. The LLM growth reserve is the KV/prompt-cache memory a loaded
text model can still allocate (`weights + prompt cache − current RSS`), so an image
job cannot starve a running session.

- **Concurrent**: keep the LLM and the image model loaded; refuse the load when the
  rule fails.
- **Exclusive**: when the rule fails and the user approves, unload the text models first
  (adding their RSS to available memory), then load. Never while a text request is in
  flight (`main.active`, prefill or decode in progress): the job waits or is refused.
- **Manual**: nothing is unloaded automatically; an unsafe load needs an explicit
  "load anyway" confirmation.

The safety margin defaults to `max(4 GB, 10 % of RAM)` and is configurable. Estimates
are labelled as estimates in the UI; after each generation the measured peak
(`mx.get_peak_memory()` and the worker's peak RSS) is stored per model and shown next to
the estimate.

Minimum RAM per checkpoint follows from the load peak: checkpoint size + 6 GB. On a
16 GB Mac no official checkpoint can be quantized on the fly; those machines need an
already-quantized checkpoint (an `mflux-save` output, official or community), which the
import mechanism accepts. This is stated in the model list, not hidden.

### D8 — HTTP surface

- **Internal image API** on the app's local API port (`:19798`, `/images/…`): trusted
  by Host/Origin checks only, never exposed. It owns the queue, history, uploads, SSE
  progress and file retrieval. MCP uses it.
- **Public endpoint**: the client proxy on `:4000` forwards `/v1/images/*` to the internal
  API after its existing API-key and Host checks. Chat completions, `/v1/models` and the
  Anthropic bridge are untouched.
- **Standalone proxy**: when no text stack is running, the app API itself binds `:4000`
  with the same `ProxyServer` class and no model routes, so the Images API exists
  whenever the app runs. Before a stack starts (from the app or from a terminal with
  `local-llm serve`), `servers.start_proxy` asks the app API to release the port; the
  app API re-binds it once the stack is gone and the port is free.
- Uploads: JSON bodies up to 4 MB, multipart up to 32 MB, at most 16 MB and 10 images
  per request. Images are decoded (Pillow) and re-encoded to PNG before they touch the
  worker; masks follow the OpenAI convention (transparent = regenerate) and are
  converted to the white-means-regenerate form MFLUX expects.
- Job ids are server-generated (`uuid4`); file names are derived from them and resolved
  inside `~/.mlx-stack/images/`, never from client input.

### D9 — Storage

```
~/.mlx-stack/
  runtimes/mflux/          venv/, state.json (installed version, stamp)
  images/
    outputs/<job>.png      generated images (PNG, or JPEG when requested)
    thumbnails/<job>.jpg   512 px previews for the history
    references/<ref>.png   copies of uploaded reference images
    metadata/<job>.json    one record per job
    jobs.json              queue and history index (atomic writes)
  image-settings.json      per-model generation settings, resource policy, limits
  logs/mflux.log           worker stderr and lifecycle events
```

Each record stores job id, timestamp, checkpoint and revision, runtime version, prompt,
parameters, seed, references, output path, duration and measured peak memory. Prompts
and reference images are not logged. History can be disabled; individual generations can
be deleted; a size limit and a retention window prune the oldest completed jobs.

### D10 — Queue

Jobs are persisted on creation. One job runs at a time (GPU work is serialized by
default). States: `queued`, `loading_model`, `encoding_prompt`,
`processing_references`, `generating`, `decoding`, `saving`, `completed`, `cancelled`,
`failed`, and `interrupted` for jobs that were not terminal when the application last
stopped. Queued jobs can be reordered and cancelled. Every job has a queue timeout
(how long it may wait) and a generation timeout.

### D11 — MCP

`python -m local_llm.mcp` is a stdio MCP server (JSON-RPC 2.0) that calls the internal
image API; it has no inference code of its own. Tools: `list_image_models`,
`get_image_model_capabilities`, `generate_image`, `edit_image`, `get_image_job_status`,
`cancel_image_job`, `get_generated_image`. The Tools screen shows the configuration for
OMP, Claude Code and Codex; agent configuration files are never modified automatically.

## 4. Alternatives rejected

- **Reusing mfluxible** (D1): second gateway, second auth, HTTP instead of a library call.
- **Installing MFLUX into the app's environment**: +1.2 GB for every user, mlx version
  coupling, torch in a process that serves text models.
- **Spawning `mflux-generate-*` per request**: seconds of import time plus a full weight
  load for every image; no way to cancel or report progress.
- **Letting MFLUX download weights itself**: plain DNS without the DoH pin, xet transfers
  that stall behind the TUN proxies this app supports, no resume, no progress, and a
  request could trigger a download of an arbitrary repository.
- **A second public port for images**: breaks the "one localhost endpoint" contract and
  duplicates authentication.
- **Killing the worker for every cancel**: correct but loses the loaded model; used only
  as the fallback.

## 5. Known limitations

- On-the-fly quantization needs the unquantized checkpoint in memory while loading (D7).
  Small machines must import an already-quantized checkpoint.
- MFLUX keeps text encoders resident in a persistent worker; the CLI frees them during
  the denoising loop. Peak memory in MLX Stack is therefore higher than the CLI's for
  the same model. Evicting and reloading encoders between requests is not offered by
  MFLUX and is not implemented.
- LoRA adapters are local files. Hugging Face LoRA repositories are not downloaded by a
  job (a request must never trigger a download); download them with the Models screen
  and point the LoRA picker at the file.
- ControlNet is exposed only for the union ControlNets that MFLUX builds into the
  registry entries (`z-image-turbo-controlnet-union-2.1`,
  `qwen-image-2.1-controlnet-union`, `krea-2-controlnet-depth`, FLUX.1 canny).
- The OpenAI Images API is a strict subset: `b64_json` only, `n` up to 4, sizes as
  `WxH` multiples of 16, PNG/JPEG. Unsupported OpenAI parameters are rejected with 400,
  never silently ignored.
- `/v1/models` keeps listing only text models; image models are listed by
  `GET /v1/images/models`.
- Step previews add a VAE decode per preview and are off by default.
- FLUX.1 `--low-ram`, PiD decode, Redux, Depth and in-context variants of MFLUX are not
  exposed.

## 6. Implementation plan and progress

Status: implemented and verified as noted. "Real" means the check ran against
mflux 0.24.0 with real weights (FLUX.2 klein 4B on an M5 Max, 128 GB); "mock"
means the stand-in worker in `tests/mock_mflux_worker.py`.

### Phase 1 — Core runtime
- [x] Runtime/capability model (`runtimes.py`; model capabilities in `image_models.py`, cross-checked against the library by `test_image_models_upstream.py` — real, 5 tests)
- [x] Revision- and pattern-aware downloads (`hf.download(revision=…, allow_patterns=…)`; a glob bug in the resumable ranged path was found and fixed on the way — mock); image repositories classified by layout in `scan_installed`
- [x] Image model registry (`image_models.py`): 21 checkpoints; repositories, pinned revisions, aliases, download patterns and variant signatures verified against the installed library — real
- [x] Lazy MFLUX runtime installation (`mflux_runtime.py`): install, upgrade, repair, remove, progress from uv's output, hardware check — mock; a real install into `~/.mlx-stack/runtimes/mflux` was performed once by hand with the bundled uv
- [x] Memory budget (`image_memory.py`) with tests on 16/24/32/48/64/96/128 GB profiles — mock; load-peak model calibrated against six real measurements (klein 4B at q4/q8/BF16, 1024² and 1536²)
- [x] Worker (`mflux_worker.py`) and supervisor (`imaging.py`): load, generate, progress, cancel, crash recovery — mock and real
- [x] Job queue with persistence, reorder, cancellation, timeouts, restart recovery, storage limits — mock
- [x] Internal image API (`images_api.py`): jobs, SSE, uploads, files, settings — mock
- [x] OpenAI-compatible `POST /v1/images/generations` and `POST /v1/images/edits` on the proxy — mock and real (both returned images through a real `ProxyServer`)
- [x] Standalone proxy when no text stack runs (`widget.StandaloneProxy`, release handshake in `servers.start_proxy`) — mock (`test_chat_routes_still_work`)

### Phase 2 — Studio
- [x] SwiftUI Studio: three panels, Basic/Advanced settings, per-model settings (offscreen renders of the real views against the live API: `docs/studio.png`)
- [x] Reference images: drag and drop, paste, file picker, ordering, thumbnails, reuse of results
- [x] Progress, ETA, previews, cancel, retry, regenerate, variations
- [x] History, export (PNG), clipboard, Finder, compare
- [x] Models screen: type filter (All / LLM / Image), runtime banner, and a rating for image
  checkpoints in the shape of llmfit's (`image_models.rate`: quality, speed, fit, use case; the
  measured seconds per step of the fastest calm run replace the chip estimate) — mock
- [x] Monitor: runtime, loaded model, worker, queue, step rate, peak memory (`docs/monitor.png`)
- [x] History retention and storage limits (`prune_history`), history switch

### Phase 3 — Advanced
- [x] Inpainting mask editor (brush, erase, undo, clear, import/export) — renders; the `fill` and `mask_image` calls are verified against the library signatures but **not** with real weights (FLUX.1 Fill and Qwen-Image-2.1 are not downloaded)
- [x] LoRA selection and scale — the constructor path is verified by signature; **not** run with a real adapter
- [ ] ControlNet — **not exposed**. Each ControlNet variant in MFLUX has its own loader, control-image semantics (canny, depth, pose, union) and a second repository; shipping it untested would be a placeholder. The capability is declared in the runtime model and left out of the catalog.
- [x] Upscaling (SeedVR2) — request validation and the worker call follow the signature; **not** run with real weights
- [x] Queue reordering in the UI
- [x] MCP server (`mcp.py`) and Tools screen instructions — real: seven tools over stdio, a generation and an image block against the live API

### Verification
- [x] Mocked automated tests: 213 backend tests pass (7 opt-in ones skipped by default)
- [x] Opt-in real MFLUX suite: 7 tests, all nine smoke scenarios of the brief
- [x] Swift tests, app build (minimum macOS 14.0 verified)
- [x] README, changelog, screenshots

### What the real runs measured

FLUX.2 klein 4B through the worker, M5 Max, 128 GB, model already loaded
unless noted; MLX peak is `mx.get_peak_memory()` for the whole job:

| level | size | load | generation | MLX peak | estimate before measurement |
|---|---|---|---|---|---|
| 4-bit | 1024×1024 | 0.8 s | 6.9–11.2 s (4 steps) | 10.2–10.3 GiB | 6.7–7.2 GiB |
| 4-bit | 1536×1536 | — | 17.4 s | 11.1 GiB | 9.0 GiB |
| 8-bit | 1024×1024 | 0.8 s | 4.7 s | 11.7 GiB | 10.9 GiB |
| 8-bit | 1536×1536 | — | 14.9 s | 12.6 GiB | 12.8 GiB |
| BF16 | 1024×1024 | 1.2 s | 6.2 s | 14.4 GiB | 17.4 GiB |
| BF16 | 1536×1536 | — | 14.3 s | 15.3 GiB | 19.3 GiB |

Two things the first run taught, both now in the code:

- MLX streams are thread-local. The first worker generated on a second
  thread and died with `There is no Stream(cpu, 0) in current thread`; the
  model now loads and generates on the main thread and a reader thread
  answers `cancel` and `ping` while it blocks.
- Loading is lazy (under a second): MFLUX maps the weights and quantizes on
  first use, so the "load peak" happens inside the first generation. The
  4-bit generation overhead was underestimated (estimated 6.7 GiB, measured
  10.3); the family's allowance was raised and every later estimate uses the
  measured peak.
