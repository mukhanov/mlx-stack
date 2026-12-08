# Contributing to MLX Stack

Thanks for considering a contribution. This page covers what helps most and how changes get
verified. Everything here is read alongside [README.md](../README.md), [PRODUCT.md](../PRODUCT.md)
and [SECURITY.md](SECURITY.md).

## What helps most

- **Bug reports with evidence.** The app keeps logs under `~/.mlx-stack/logs/` (see
  [Troubleshooting](../docs/troubleshooting.md)). A report that names the model, backend, context
  size and the matching log lines is fixed fastest. Remove tokens and private paths before posting.
- **Corrections to the agent instructions.** The configuration format of a coding agent changes
  more often than the app does. A tested correction for `pi`, `omp`, `opencode`, Claude Code or `dsh`
  is welcome.
- **Documentation and compatibility notes.** Tested combinations of macOS, chip and RAM that are
  missing from [docs/compatibility.md](../docs/compatibility.md).
- **Tests that pin a behaviour you fixed.** The backend suite runs without a GPU or a downloaded
  model; the image tests use a stand-in worker.

Please open an issue first for a new feature, a new harness integration or a new runtime: the
project is small on purpose and a short conversation saves you work.

## Prerequisites

macOS 14 or later on Apple Silicon, the Swift Command Line Tools, and [uv](https://docs.astral.sh/uv/).

## Build and run from source

```console
./build.sh 0.2.1
open "build/MLX Stack.app"
```

`build.sh` compiles `Sources/` with `swiftc`, copies `Backend/` and `uv` into the bundle, ad-hoc
signs it and writes `releases/MLXStack-v<version>.zip` with its `.sha256`. The app prepares its own
Python environment (`~/.mlx-stack/mlx-stack-venv`) on first launch.

Do not run `uv sync` inside `Backend/`: the build copies the whole directory into the app bundle, and
a local `.venv` there would ship with it. Use the environment the app created, or point
`UV_PROJECT_ENVIRONMENT` at a directory outside the checkout.

## Tests

Both suites run without a GPU. Run them before every pull request:

```console
swiftc Sources/MemoryBudget.swift Tests/MemoryBudgetTests.swift -o /tmp/mlx-memory-budget-tests
/tmp/mlx-memory-budget-tests
swiftc Sources/LoadActions.swift Tests/LoadActionsTests.swift -o /tmp/mlx-load-actions-tests
/tmp/mlx-load-actions-tests
PYTHONPATH=Backend ~/.mlx-stack/mlx-stack-venv/bin/python -m unittest discover -s Backend/tests -v
```

Two backend suites are opt-in because they need the MFLUX runtime and a downloaded checkpoint; the
[Tests section of the README](../README.md#tests) lists the commands.

## Conventions

- Branches: `feat/…`, `fix/…`, `docs/…`. Commits start with `feat:`, `fix:` or `docs:` and a short
  sentence that says what changed, as in `git log`.
- Pull requests describe what changed, why, and exactly how it was verified (the commands and
  their result). Screenshots for anything visible in the window.
- English in code, comments, README and commit messages. Keep the README's voice: short, factual,
  technical.
- Swift: the app is built with plain `swiftc`, which cannot load the SwiftUI macro plugin, so view
  state uses `ObservableObject` classes rather than `@State`/`@Observable`.
- Python 3.12 with the four direct dependencies in `Backend/pyproject.toml`; prefer the standard
  library. Module names in `Backend/local_llm` are load-bearing: servers are spawned and matched by
  module path (`python -m local_llm.mlxwrap`), so renames break process matching.
- User-visible changes get a line under the next version in [CHANGELOG.md](../CHANGELOG.md), in the
  existing *Added / Changed / Fixed* format.
- Product principles from [PRODUCT.md](../PRODUCT.md) hold for every change: honest state measured
  from the machine, no dead ends, leave the user's tools alone (agent configurations are generated
  copies with backups, never edited in place), loopback is the boundary, native macOS conventions.

## Adding a coding-agent integration

`Backend/local_llm/clients.py` writes each harness configuration. A new integration must follow the
same rules as the existing ones:

1. Generate a canonical copy under `~/.mlx-stack/configs` and place a symlink where the tool
   expects the file; an existing regular file is copied to the canonical location first.
2. Back up the current files under `~/.mlx-stack/config-backups` before writing, apply changes
   atomically and restore the backup when a write fails.
3. Never rewrite a tool's own file in place and never restart a stack the user started elsewhere.
4. Show the generated command, endpoint, model alias and config path in **Tools**.
5. Cover the writer with tests in `Backend/tests/` (see `test_local_api.py` and
   `test_config_home.py` for the pattern) and document the harness in the README's table.

If you used an AI assistant for the change, say so in the pull request and make sure you can explain
every line of it.

## Releases

Releases are cut by the maintainer: `./build.sh <version>` builds the zip and its SHA-256, the tag
`v<version>` carries the GitHub release with the same assets, `CHANGELOG.md` lists the changes, and
the cask in the `mukhanov/mlx-stack` tap moves to the new version and archive hash.

## Questions

Open an issue with the *question* label. For a security problem, do not open a public issue — see
[SECURITY.md](SECURITY.md).

## Code of conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md), version 2.1.
