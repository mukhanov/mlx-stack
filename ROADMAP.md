# Roadmap

MLX Stack has one maintainer. This page says what is being worked on, what is a candidate, and
what is deliberately not planned. It comes with no dates; [CHANGELOG.md](CHANGELOG.md) records what
shipped.

## In progress

- **A first run without a terminal.** Install through the Homebrew tap, load the first model,
  connect a coding agent on the first try. The documentation site, the
  [troubleshooting](docs/troubleshooting.md) and [compatibility](docs/compatibility.md) pages and
  the issue templates serve that path.
- **Evidence instead of estimates.** Reproducible [benchmarks](benchmarks/README.md) for time to
  first token, prompt processing, generation speed and memory on Apple Silicon, with the raw
  measurements published next to the tables. The fit scores and RAM forecasts in the app stay
  labelled as heuristics.
- **A signed download.** Releases are ad-hoc signed, so macOS Gatekeeper warns about them and the
  install needs the explicit quarantine step the README describes. Developer ID signing and
  notarization need a paid Apple Developer Program membership. Until then: checksum-verified
  archives, the documented Gatekeeper step, and building from source.

## Candidates

Roughly in the order a new user meets them. None is scheduled.

- Coding-agent configurations for Cursor, Cline and Codex, written the same transactional way as
  the existing five (generated copies, backups, never an edit in place).
- More of the OpenAI and Anthropic API surface: today only the chat, model and image operations
  listed in the README are implemented.
- Model servers that refuse requests without the local key. The two model servers take none today
  because `mlx-lm` has no API-key option; any local process that reaches their ports can call them.
- Benchmarks for long coding sessions, several loaded models and more checkpoints.
- Image generation stays an experiment developed on demand. ControlNet, Redux, Depth and the
  in-context variants of MFLUX are not exposed.

## Not planned

- Serving other machines, or isolating several users of one Mac: every service binds loopback, and
  that is the product's boundary.
- Telemetry, accounts or hosted services inside the app.
- Bundling models or coding-agent CLIs.
