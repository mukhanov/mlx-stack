# Security policy

## Supported versions

MLX Stack is a desktop application; fixes ship in the next release and in `main`.

| Version | Supported |
|---|---|
| latest release (currently 0.2.x) | yes |
| older releases | no — update with `brew upgrade --cask mlx-stack` |

## Reporting a vulnerability

Please use GitHub's private vulnerability reporting on this repository
(**Security → Report a vulnerability**). If it is unavailable, write to the maintainer at
mukhanov@gmail.com with the subject `MLX Stack security`. You can expect an acknowledgement within
a few days; if a fix is warranted it lands in the next patch release and the reporter is credited in
`CHANGELOG.md` unless they prefer otherwise.

Please do not open a public issue for an exploitable problem.

## What the app promises, and what it does not

These boundaries are deliberate and documented in the README's *Privacy and limits*. They are not
vulnerabilities on their own; a report that shows one of them being crossed is.

- **Loopback only.** Every service binds `127.0.0.1`: the main model server (`19797`), the helper
  model server (`8081`), the client proxy (`4000`) and the app's local API (`19798`). The app is
  not designed to expose models to other machines.
- **The two model servers take no key.** `mlx-lm` has no API-key option, so any local process that
  can reach those ports can call the loaded models. Loopback separates this Mac from the network,
  not one user of the Mac from another. The client proxy requires the local key except on its
  health endpoints.
- **The local API refuses web pages.** Requests carrying a browser `Origin` header or a non-local
  `Host` are rejected, so a web page cannot load, stop or delete models. Report any way around this
  guard, for example through DNS rebinding.
- **The app makes no telemetry requests.** Its network use is limited to Hugging Face (catalog,
  downloads, an optional token), the llmfit hardware catalog on GitHub, the llama.cpp and
  optional model-runtime downloads, package indexes during dependency installation, and a
  DNS-over-HTTPS fallback to `1.1.1.1` for those hostnames. Report any other destination.
- **Secrets on disk.** The Hugging Face token is stored with mode `0600` in `~/.mlx-stack/hf-token`;
  configuration backups under `~/.mlx-stack/config-backups` can contain the same credentials as the
  agent configurations they copy. Report any place where a secret reaches a log, a generated image
  path or a file with wider permissions.
- **Managed downloads.** The llama.cpp build is pinned per release and verified by SHA-256 before
  installation; MFLUX checkpoints are fetched at the revision the library pins. Report any download
  that is accepted without its verification.

Out of scope: the coding agents themselves (separate programs with their own network traffic), the
model files and their behaviour, vulnerabilities in upstream dependencies (report them upstream as
well), and an attacker who already runs code as your user.

## Building trust in the binary

Releases are ad-hoc signed and not notarized, which macOS Gatekeeper reports. The release archive's
SHA-256 is published next to it and pinned by the Homebrew cask; verify it before removing
quarantine, as the README describes. If you can build a binary that passes the published checksum
but differs from the sources, that is a reportable problem.
