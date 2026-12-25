# Changelog

## Unreleased

### Added

- Models that run from disk: a GGUF checkpoint larger than any Mac's memory, served
  by Phollama streaming the experts from the SSD. It is listed under **Runs from disk**
  whatever the search would rank it, a download fetches its one quantization and
  nothing else from the repository (refused up front when the disk cannot hold it),
  and a load starts Phollama in its streaming mode with an expert cache of an eighth
  of the RAM. The launch forecast counts what stays in memory — everything but the
  experts, read from the GGUF header, plus that cache — instead of the file. The
  first checkpoint is `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` at `UD-IQ2_XXS`
  (280 GiB); `OLLMLX_DISK_MODELS=org/repo:QUANT,…` names more. Phollama's
  `--moe-cache-aware` is not used: it biases routing towards cached experts.
- Downloads: a model being downloaded is the first row of **Downloaded**, and
  an idle Mac stays awake until its download ends — a closed lid still sleeps
  it, and the download continues when it wakes. The files of 1 GiB and up are
  fetched four at a time, the largest first: one connection left about a third
  of a 25 MB/s line unused (15.7 MB/s alone, 23.6 over four, 2026-12-25), and
  the app's own downloader reached 26 MB/s with the four.

**Not exercised:** a checkpoint larger than memory on the development Mac. The
streaming mode was run there on a 36 GB model that fits — the stack came up and
answered at 63 tok/s where it answers at 110–117 without the mode — and the
larger model's speed and memory use are unmeasured.

## v0.3.0 — 2026-12-23

### Added

- Phollama as an optional engine for GGUF models, chosen per model under **Engine** in
  the launch parameters (`OLLMLX_GGUF_ENGINE=phollama` from a terminal). Its release
  (`v0.13.0`) is pinned and SHA-256 verified like llama.cpp's and cached under
  `~/.mlx-stack/phollama`; it is offered on macOS 27 or later, the binary's minimum, or
  through a self-built binary named with `OLLMLX_PHOLLAMA`. The server starts with its
  web UI and its web, file, shell and MCP tools switched off, requires the local key, and
  — it takes no sampling or length defaults — gets the model's launch settings for every
  request that leaves them out. The Monitor reads its telemetry (request in flight, time
  to first token, uncached tokens, request count); a Phollama load shows an animated bar
  because the server reports no progress. LoRA aliases stay on llama.cpp.

## v0.2.2 — 2026-12-08

### Fixed

- A second instance of the local API — another app instance, or the backend
  test suite with its own `MLX_STACK_HOME` — could adopt the stack the app was
  serving and stop it: any serve marked `--app-run`, and any serve named in a
  shared `controller.json`, was taken over. A serve is now adopted only when it
  is an orphan (its parent is gone), and the test suites no longer look at this
  machine's processes.

- The Monitor of a GGUF stack showed the watchdog's probe instead of the request
  in flight: while a long answer was being generated, the context read
  "5 of 102.3K", the rate 0.0 tok/s and the band "waiting for client", because
  only a finished request has a summary line and a probe finishes every 45
  seconds. The context now follows the running request (its prompt plus the
  tokens generated so far, from llama-server's `/slots`), prefill and decode
  rates come from its progress lines, and the watchdog and warm-up probes are
  no longer counted as requests on a GGUF stack.

## v0.2.1 — 2026-12-07

### Added

- Model dates: the metadata line under a model's name shows its release date
  (llmfit's `release_date` offline, HF `createdAt` for fresh repositories,
  cached in `~/.mlx-stack/repo-dates.json`), and the details panel adds
  *Released* and *Downloaded* (the day the checkpoint first landed on disk,
  from the snapshot's APFS birth time).
- Hugging Face sign-in in Tools: the token is validated with `whoami` before
  it is saved (a rejected token never lands on disk), stored with mode 0600
  in `~/.mlx-stack/hf-token`, and the row shows the account (*Signed in as…*),
  *Change…* and *Sign out*. GET `/account`, POST `/account/login` and
  `/account/logout` back it; the whoami answer is cached per token.
- The Models catalog offers only what this Mac can serve: models whose
  recommended RAM exceeds the machine are never listed (text and image
  checkpoints alike, in every filter mode). Downloaded models always stay
  listed. No toggle, no dead-end downloads.

### Fixed

- GGUF models with the Qwen4 tokenizer failed to load (`unknown pre-tokenizer
  type: 'qwen4'`): the bundled llama.cpp was too old. The pinned build moves
  from b12776 to b13032 (qwen4 support landed in b12969); the new build is
  verified to load `Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf` and answers
  `/v1/models`. It downloads automatically on the next GGUF load, the old
  cached builds stay untouched.
- Stop stack bounced back: the orphaned serve's watchdog resurrected the
  model servers after each stop. Two root causes fixed: a serve parked in an
  uninterruptible `Event.wait()` never runs its SIGTERM handler on macOS
  (the serve now wakes every second, and both stop paths escalate to SIGKILL
  after a grace period), and the watchdog parent is now also matched by the
  served model, so it is stopped even after its workers already died.
- Unload became a no-op: a route-table edit had dropped the `/stop` branch,
  so the request fell through to the download handler (answering
  `{"downloaded": …}`) and the model kept running. The branch is restored and
  an API test pins the `{"stopped": true}` contract.
- After an app relaunch the model it had launched was orphaned (PPID 1) and
  the new API treated it as a foreign stack: **Unload** and **Load…** stayed
  disabled. Ownership handling is now robust across all cases: the app records
  `controller.json` on every start, marks each app-spawned serve with an
  `--app-run <id>` argument and adopts it back by record or by that marker
  (a terminal stack never has one and is never taken over). The record is
  deleted only once the stack really stopped or its port is free — a clean
  shutdown of an unadopted API no longer strands a running model. Disabled
  buttons explain themselves (a start/stop or deletion in flight, or an
  external stack with a **Stop stack…** button that terminates the foreign
  model servers after a confirmation (serve parents first, so the watchdog
  cannot resurrect them; only this stack's ports are touched). No Terminal
  commands are needed and none are suggested.
- Covered by backend adoption/retention tests and a Swift
  LoadActions state-machine suite.
- Liking a model failed with `HTTP 404`: Hugging Face deliberately refuses
  likes from scripts (no PUT route; API tokens get 401 on POST — the stored
  token itself was valid). The heart no longer calls a doomed endpoint: it
  shows the account's likes (via `list_liked_repos`) and opens the repo page,
  the only supported way to like. After the click the app invalidates the
  liked cache and reloads the catalog a few seconds later, so the heart fills
  itself once you like the model on the page — no manual Refresh.

## v0.2.0 — 2026-12-05

### Added

- Image generation through MFLUX as a third runtime next to mlx-lm and llama.cpp:
  - a native **Studio** (⌘3): text to image, image to image, editing with up to ten
    reference images, inpainting with a mask painter, upscaling; real step progress,
    optional step previews, cancel, regenerate, variations, history and export;
  - 21 MFLUX checkpoints in Models under a new type filter (All / LLM / Image),
    with capabilities, license, download size and the RAM each needs; community
    checkpoints, `mflux-save` outputs and local folders can be registered;
  - the MFLUX runtime is installed on demand with the bundled `uv` into its own
    environment (`~/.mlx-stack/runtimes/mflux`), pinned by `Backend/runtimes/mflux/uv.lock`;
    the base application does not grow for text-only users;
  - a shared memory budget for text and image models with *Concurrent*, *Exclusive* and
    *Manual* policies; measured peaks replace estimates after the first generation;
  - an OpenAI-compatible Images API on the existing proxy: `POST /v1/images/generations`
    and `POST /v1/images/edits`, plus asynchronous jobs with SSE progress under
    `/v1/images/jobs`; the proxy stays up on port 4000 when no language model is loaded;
  - an stdio MCP server (`python -m local_llm.mcp`) exposing the image queue to coding
    agents, with registration snippets in Tools;
  - Monitor adapts to what is loaded: a loaded or launching text model shows the
    LLM view (requests, tokens, context, API chips); a loaded image model or a
    busy image worker shows a dedicated image view instead — worker and MFLUX
    runtime, the active generation with real step progress and Cancel, queue
    counts, last-generation duration and peak memory, and a Recent generations
    table that opens rows in Studio. No Small-model row or API chips appear for
    image work. **Unload worker** and **Open Studio** sit in the header; the
    **LLM / Image** switch is manual (and remembered) only while both or
    neither kind of model is active; system resources stay shared.

### Changed

- `local-llm` downloads can pin a revision and file patterns (`hf.download(revision=…)`);
  MFLUX checkpoints are fetched at the commit the library pins.
- Both Models tables sort by every column: the Score, Model, Speed, Size and
  RAM headers are buttons (click again to reverse; the choice persists).
  Missing values sink to the end, favorites stay pinned in Downloaded, and
  the Sort picker's By score / By downloads modes share the same state.
- Hugging Face likes from the model rows: the heart toggles a like through the
  HF token stored in Tools (without a token the button leads to the token
  field); the liked set is cached for five minutes.
- Local favorites: the star on a downloaded model pins it to the top of the
  Downloaded list, stored in `~/.mlx-stack/favorites.json`.
- The Speed column now shows the fastest decode this machine actually
  measured ("measured max", the tooltip keeps the external estimate): every
  completed request of at least 32 tokens appends its sustained decode rate
  to `~/.mlx-stack/speeds.jsonl`.
- Model catalog rows carry `modality`, `runtime` and `capabilities`.
- The backend's direct dependencies are now `mlx-lm`, `huggingface-hub`, `psutil` and
  `pillow` (uploads are decoded and re-encoded before the worker sees them).
- The bottom model-details panel on Models is collapsible (*Model details*
  disclosure) and remembers its state between launches, leaving the room to the
  lists; it shares the Monitor's disclosure component.
- After a UX/UI audit of all four screens: one shared offline card on every screen
  (title, explanation, *Open Monitor*, *Show Log in Finder*) instead of four different
  states; the Studio offers *Download* for a model that is not on disk, opens a failed
  job with its reason and *Retry*, reorders reference images by dragging one thumbnail
  onto another, hides its queue/history panel until there is something to show and asks
  before deleting images; the Hugging Face token can be entered in Tools (*Set…*) with a
  link to create one, and the gated-model hint appears once per list with a direct link;
  image models are listed under their catalog names (*FLUX.1 dev*, not `dev`); sizes,
  speeds and ports share one format (`14.9 GB`, `25.1 tok/s`); the Downloaded list sizes
  itself to its rows; rankings update in place instead of under a blocking overlay.
- Keyboard and menus: the standard Edit menu (Undo, Redo, Cut, Copy, Paste, Select All)
  reaches the focused field; ⌘V pastes an image into the Studio when no field is focused;
  ⌘W closes the window; ⌘3 is Studio and ⌘4 Tools, matching the tab order; rows and
  history cells take Return or Space; the status menu shows the current model, speed
  and memory, names models by repo, and says *Quit MLX Stack*.
- The app follows the system appearance (Dark and Light) instead of forcing Dark Mode;
  every color comes from one adaptive palette. Result actions are labeled (*Copy*,
  *Save*) and the Studio toolbar appears only once there is a result.
- Slider changes in the Studio send one estimate and one settings save per pause instead
  of two requests per tick; the Studio's catalog request retries while the backend starts.

### Fixed

- Resumable ranged downloads skipped files named by glob patterns (only exact names
  were matched); diffusion checkpoints are affected, text models were not.
- Reference thumbnails could be dragged but never reordered (and a drop re-added the
  file); a failed job in the Studio's history did nothing when selected; the Studio
  stayed empty for the rest of the session if its first catalog request lost the race
  with the backend.
- The app launcher synced the backend with `uv sync`, which keeps the installed
  package when the same version sits at the same path, so a new build's backend
  (image ratings, catalog names) never reached `~/.mlx-stack/mlx-stack-venv`.
  The launcher now reinstalls `local-llm` whenever the bundled sources, lockfile
  or launcher change, and the section picker no longer moves between screens.
- The Models error banner could not be dismissed and outlived the failure
  (e.g. a stale `TypeError` from a download that has long been fixed). It now
  has a close button; a successful catalog load also clears the message.
- The Monitor's image view printed `q0` for unquantized checkpoints and raw
  numeric worker exit codes; both now read as meaningful text.
- Loading a model from the app clamped its context against RAM with the
  previous model still resident, then stopped that model: the server enforced
  the tiny budget for its whole lifetime (medgemma loaded over another model
  refused 23K-token prompts with `23470 tokens > 4228`). The clamp now uses
  the memory the previous model frees, matching the launch form's forecast.
- The launch sheet's "Remaining after full cache" ignored the 10% safety
  reserve, so the prompt cache slider could sit at 0 while the sheet claimed
  10 GB free. The number now includes the reserve, and a caption explains
  that lowering Context (or KV cache bits) frees room for a prompt cache.
- A Metal out-of-memory crash (the generation thread dies while the HTTP
  server stays up) surfaced only as a raw traceback and a generic error
  count. The Monitor now names the crash, notes that the watchdog restarts
  the model in place, and suggests the working preventions: lower Max
  context, KV cache bits 4/8, or unloading the Small model.
- The Downloaded list could slice its last visible row in half at some window
  sizes. Row height is now fixed outside transient states and the list height
  snaps to whole rows, including after dragging the divider.
- Studio showed two contradictory memory messages at once ("50.1 GB free" next
  to "35.3 GB available"). A blocked load now shows only the decision's reason;
  the "Needs ~X · Y free" summary remains for loads that fit.
- The Studio canvas metadata (size, time, steps, peak, model) wrapped into a
  ragged two-line strip in narrow windows; the numeric fields no longer wrap
  and only the model name truncates.
- Monitor meters showed an orphaned `]` after the track with no matching `[`
  (a leftover of the old terminal style). Suffixes are plain values now.
- Launch settings let a model that cannot reach a 4K context be loaded anyway
  and then failed with `max tokens must be between 256 and 262144`, labelled
  "Couldn't load saved settings" even when the save failed. The sheet now
  explains the memory shortfall next to the effective context, disables *Load
  model* until the settings can work, and names the failing stage; saving no
  longer posts `max_tokens = 0`. A prompt cache of 0 (cache off) no longer
  forces the effective context to 0, which used to block valid launches.
- Downloading an image checkpoint failed with `TypeError: 'NoneType' object is
  not callable`: the service guarded its own `on_change` callback with a no-op
  default but handed the raw, possibly absent one to the downloads manager.
  The guarded callback is passed now; a regression test starts a download with
  no UI callback wired, as the widget does.
- Delete on a downloaded model did nothing: the Models screen had two
  `.alert(item:)` modifiers on one view and the download-cancellation alert
  shadowed the deletion one, so no confirmation ever appeared. Both cases now
  share a single presentation; deletion itself was verified against an isolated
  backend (HTTP 200, files removed).
- Registering a custom image checkpoint was unreachable from the UI (the import
  sheet had no entry point) and accepted repositories that are not diffusion
  checkpoints. *Import model…* now sits in the image catalog header, the sheet
  opens from either screen, and registration requires an MFLUX layout
  (`model_index.json`), refusing LLM/VLM conversions — for example prompt-rewriting
  models such as `prithivMLmods/Qwen-Image-2.1-PE-I2I-MLX`, which cannot generate
  images — with that reason instead of a worker failure after the download.
- On startup the Models screen pinned its offline card to the leading edge
  instead of centering it, and once the API answered it showed empty tables with
  "No models match these filters" before the first catalog load. The card is
  centered and a loading state is shown until the catalog has loaded once; the
  chip "0 GB RAM" is hidden until the hardware facts arrive.

### Not exposed

- MFLUX ControlNet, PiD decode, Redux, Depth and in-context variants. LoRA adapters and
  upscaling follow the library's signatures but have not been exercised with real weights.
