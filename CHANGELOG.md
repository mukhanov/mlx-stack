# Changelog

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
