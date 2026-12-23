# Troubleshooting

Symptom → cause → fix, grounded in the code and the changelog. Logs live under
`~/.mlx-stack/logs/` (see [Where the logs are](#where-the-logs-are)); the app shows
backend errors and launch failures in Monitor with a **Review logs** action.
General system support is in [compatibility](compatibility.md).

## Install and first launch

### The app downloaded a model by itself

That is the first run. When no model had been downloaded yet and nothing else used the model port, the app chose the checkpoint recommended for this Mac's memory — the first one that also fits the free disk — downloaded it, loaded it and wrote the harness configurations. The Models screen says so while it happens. The decision is recorded in `~/.mlx-stack/setup.json` and is made once per Mac. To undo the configuration changes, see [Undoing agent-configuration changes](#undoing-agent-configuration-changes). To not have the first run at all: `install.sh --no-setup`, or write `{"outcome": "skipped"}` into `~/.mlx-stack/setup.json` before the first launch.

### macOS blocks the app or its bundled `uv`

**Symptom.** On first `open -a "MLX Stack"` (or when the backend starts), macOS
reports that the app — or `uv` inside `MLX Stack.app/Contents/Resources/bin/` —
cannot be verified, is from an unidentified developer, or is "damaged".

**Cause.** Releases are ad-hoc signed, not Developer ID signed or notarized
(README, *Install*). Since macOS Sequoia (15) the Control-click → Open bypass no
longer works; a quarantined, non-notarized app can only be allowed per app in
System Settings → Privacy & Security, or launched after its quarantine attribute
is removed. A zip downloaded from GitHub carries the quarantine attribute on the
app and on everything inside it, including the bundled `uv` the backend needs.

**Fix.** After verifying the archive SHA-256 as described in README *Install*:

```console
xattr -dr com.apple.quarantine "/Applications/MLX Stack.app"
```

The `-r` matters: it clears quarantine from the whole bundle, not only the main
executable. The Homebrew cask performs this step automatically after verifying
the archive hash (`postflight_steps` in the
[`Casks/mlx-stack.rb`](https://github.com/mukhanov/homebrew-mlx-stack/blob/HEAD/Casks/mlx-stack.rb) tap), so
`brew install --cask mlx-stack` should never need it. Alternatively, build from
source (`./build.sh <version>`): a locally built app is ad-hoc signed by your own
machine and is not quarantined. Do not disable Gatekeeper globally for this.

### First launch fails while installing the backend

**Symptom.** The app opens but the backend never becomes ready; Monitor shows a
setup error; `~/.mlx-stack/mlx-stack.log` ends in `uv` failing to reach a package
index (`Network is unreachable`, DNS or TLS errors).

**Cause.** On first launch the app creates `~/.mlx-stack/mlx-stack-venv` and
installs the backend's dependencies (`mlx-lm`, `huggingface-hub`, `psutil`,
`pillow`; `Backend/pyproject.toml`) from Python package indexes. A fresh setup
needs internet access (README, *Install*).

**Fix.** Retry with a working connection and relaunch the app — the install
resumes from where it stopped. The same applies to the MFLUX image runtime
(`~/.mlx-stack/runtimes/mflux/`, about 210 MB), which is installed on demand the
first time an image model is downloaded or selected; `mflux-install.log` holds
its installer output.

## Models and downloads

### The first run did not finish

**Symptom.** The Models banner says the first run failed or was cancelled, and no model is loaded.

**Cause.** Not enough free disk for a recommended model, Hugging Face not answering when the size was asked, the download stopping, or a stack started from a terminal holding the model port when the download ended — that model is then under Downloaded, ready for **Load…**.

**Fix.** Free disk or restore the network, then download a model by hand: the first run is not repeated.

### A Hugging Face download fails, stalls, or resumes at 0

**Symptom.** A model download errors out mid-way, or the row shows a stalled
percentage.

**Cause.** Model downloads contact Hugging Face (README, *Privacy and limits*);
transient network errors and interrupted ranges happen. Unfinished downloads are
tracked in `~/.mlx-stack/downloads.json` and resumed with HTTP range requests.

**Fix.** Use the pause/resume/cancel controls on the row — downloads resume after
an app restart too (README, *Models*). If a gated model fails with an
authorization error, accept its license on huggingface.co and save the token in
**Tools → Sign in…** first (the token is validated before it is stored).

### A model does not fit in RAM

**Symptom.** The catalog does not list a large model, or a load is refused with a
memory reason before it starts.

**Cause.** The catalog only offers models that fit this Mac's RAM (v0.2.1
changelog, *Added*); the launch form refuses a load whose forecast exceeds free
memory. Image models follow the same shared budget (README, *Image generation*).

**Fix.** Pick a smaller model or quantization, lower Context or the prompt-cache
size, enable KV-cache quantization (4/8-bit), or unload the helper/small model
first — these are the same preventions the Monitor suggests after a Metal
out-of-memory crash (v0.2.0 changelog, *Fixed*).

### Loading fails or times out

**Symptom.** The progress bar reports a failed start with a reason, or the load
exceeds the timeout (`LOAD_TIMEOUT`, 900 s by default).

**Cause.** Backend-specific: a GGUF file the bundled llama.cpp build cannot
parse, a missing file in the repository, or weights larger than the budget.

**Fix.** Read the reason on the model's row and in `~/.mlx-stack/logs/`:

- `unknown pre-tokenizer type: 'qwen4'` — fixed in v0.2.1, which moved the
  pinned llama.cpp build to b13032 (v0.2.1 changelog, *Fixed*). Update to v0.2.1
  or later; the new build downloads automatically on the next GGUF load. Old
  cached builds in `~/.mlx-stack/llama.cpp/` are left untouched.
- For a custom llama-server binary, set `OLLMLX_LLAMA_SERVER` (README, *Backend
  without the app*).
- The managed build and its SHA-256 are pinned per release and verified before
  installation; a mismatch is reported, never ignored.

## Running the stack

### A stack started from a terminal blocks Load/Unload

**Symptom.** Load/Unload are disabled in the app with the reason that an
external stack occupies the model port; a **Stop stack…** button appears.

**Cause.** A `python -m local_llm serve` started in a terminal owns the ports;
the app shows it in Monitor and Tools but never takes it over (README,
*Models*).

**Fix.** Use **Stop stack…** (confirmed; it terminates only that stack's servers
on the app's ports — v0.2.1 changelog, *Fixed*, hardened the stop path against
the watchdog resurrecting servers), or Ctrl-C the terminal run. `local-llm stop` only clears servers an interrupted run left behind; it does not stop a serve that is still running. If the buttons stay disabled without an external
stack, relaunch the app: it re-adopts its own stack via `controller.json` and the
`--app-run` marker (v0.2.1 changelog, *Fixed*).

## Coding agents

### Claude Code does not connect

**Symptom.** `claude` starts but every request fails, or it answers from an
Anthropic account instead of the local model.

**Cause.** Claude Code is not using the generated settings, or the proxy is not
reachable.

**Fix.** In order:

1. Launch with the generated file: `claude --settings
   ~/.mlx-stack/configs/claude.json` (README, *Use with coding agents*). It sets
   `ANTHROPIC_BASE_URL` to `http://127.0.0.1:4000`, the token, model aliases and
   `API_TIMEOUT_MS`.
2. Check a model is actually loaded: `curl -s
   http://127.0.0.1:4000/v1/models -H "Authorization: Bearer sk-local-llm"`
   must list the loaded model. An empty list or `404 model_not_found` means no
   text stack is running — load a model in the app first (the proxy stays up on
   port 4000 for images when no text stack runs).
3. `401 Invalid API key` means the key Claude Code sends differs from the
   proxy's static local key (`sk-local-llm`, `Backend/local_llm/config.py`) —
   an old manual config is overriding the generated one.

### omp, pi or opencode do not see the `ollmlx` provider

**Symptom.** `omp --model ollmlx/local` fails with an unknown model, or opencode
lists no local models.

**Cause.** The harness config was not written or has been replaced: loading a
model writes `providers.ollmlx` into `~/.pi/agent/models.json`,
`~/.omp/agent/models.json` and `~/.config/opencode/opencode.json`
(`Backend/local_llm/clients.py`). omp additionally caches `models.yml`, which
the writer removes. opencode configs that are not plain JSON (JSONC) are left
untouched on purpose.

**Fix.** Reload a model from the app (it previews and backs up every path before
writing), or run the backend's `serve` once. For JSONC opencode configs add the
provider by hand; a non-standard omp `modelRoles` layout needs manual editing
(README, *Use with coding agents*).

## Configuration changes

### Undoing agent-configuration changes

**Symptom.** A load rewrote a harness config and you want the previous state
back.

**Fix.** **Tools → Restore latest backup**, or from the backend CLI:

```console
~/.mlx-stack/mlx-stack-venv/bin/python -m local_llm.cli rollback
```

(`local-llm rollback [--yes]` when installed). Every write is transactional:
a timestamped backup lands under `~/.mlx-stack/config-backups` and is restored
automatically if any write fails (`Backend/local_llm/clients.py`,
`write_client_configs`). Backups can contain the same credentials as the
original agent configs — keep the directory private.

## Where the logs are

All logs live under `~/.mlx-stack/logs/` (README, *Files*):

| Log | What it holds |
|---|---|
| `app.log` | the app's local API and backend lifecycle: stack start/stop, spawns, adoption |
| `mlx-stack.log` | backend startup: venv install, model load stages, config writes |
| `mlx-server.log`, `mlx-small.log` | the main and helper MLX model servers |
| `llama-server.log` | the llama.cpp server for GGUF models |
| `phollama.log` | the Phollama server, for GGUF models whose engine is Phollama |
| `proxy.log` | the client proxy on :4000 — request errors, key and host rejections |
| `mlx-watchdog.log` | model-server restarts |
| `mflux.log`, `mflux-install.log` | the image worker and its runtime installer |

Server and proxy logs keep the previous run as `.log.1`.

## For contributors: running the backend test suite

Run the suite exactly as README *Tests* documents. If dozens of image tests fail
in setUp with `FileNotFoundError: …/site-packages/runtimes/mflux/pyproject.toml`,
the `local_llm` package resolved from the app's venv
(`~/.mlx-stack/mlx-stack-venv/…/site-packages`) instead of the checkout — the
`PYTHONPATH=Backend` prefix was not applied to the `python` invocation. Confirm
with:

```console
PYTHONPATH=Backend ~/.mlx-stack/mlx-stack-venv/bin/python -c "import local_llm; print(local_llm.__file__)"
```

It must print a path inside the checkout's `Backend/`. The tests never adopt the
processes of a stack that is already running, so they can run while the app serves a
model.
