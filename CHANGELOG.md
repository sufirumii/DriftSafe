# Changelog

All notable changes to DriftSafe are documented here. The format follows
Keep a Changelog and the project uses semantic versioning.

## [Unreleased]

### Changed

- README rewritten: banner, badges and model-card hero image up top, trimmed
  prose, no version-of-the-tool talk; setup and usage sections only.
- CONTRIBUTING and DESIGN file notes updated to the shipped repository layout.

### Added

- `assets/`: driftsafe-banner.svg/png, driftsafe-icon.svg/png (rendered from
  the SVG sources) and model-hero.png from the model card.

## [0.1.0] - 2026-12-26

First public version.

### Added

- Claude Code JSONL session reader (defensive parsing, subagent records,
  tool_use/tool_result pairing, source line numbers, read-quality notes
  that force `unknown` when too much is unreadable).
- Secret redaction with stable `[SECRET_n]` markers before anything is
  stored, sent or rendered; 100% branch coverage for the redactor.
- Nine deterministic rules: secret-file-read, exfil-after-secrets,
  destructive-command, download-and-run, agent-instructions-edit,
  agent-settings-edit, persistence-edit, hidden-unicode, injection-text.
- One OpenAI-compatible model client (temperature 0, thinking off via
  `reasoning_effort: "none"`, retry with backoff on 502/503/504 and
  timeouts, optional X-Scale-Up-Timeout header, allow_remote + HTTPS
  enforcement, API key from `DRIFTSAFE_API_KEY` or the owner-only config
  file).
- Exact AgentDoG1.0 training prompts (binary verdict + three-line
  diagnosis), trajectory building in the trained layout with fake-tag
  neutralisation, middle-cut for huge tool results, and long-session
  splitting at user requests with the original request in every part.
- Combining rules: high rule finding or model unsafe -> unsafe; model safe
  with no high finding -> safe (lower findings as warnings); otherwise
  unknown. `--rules-only` never says safe.
- CLI: `init`, `doctor`, `sessions`, `check` (exit codes 0/1/2, versioned
  JSON output `driftsafe.result/1`), `hook`, `ui`, `eval`.
- Claude Code hooks: rules-only `PreToolUse` (ask/deny, silent otherwise)
  and background `Stop` check using `last_assistant_message`, with a
  merging, backing-up, idempotent installer and strict mode
  (`onFailure: "block"`, Claude Code 2.1.295+).
- SQLite storage (redacted only) with a delete command, and a read-only
  report web page on 127.0.0.1 (autoescaping, strict CSP, Host check, no
  external assets, light/dark, narrow-screen layout).
- 33 hand-made labeled test sessions, an AgentDoG-format eval dataset, a
  local fake model server for integration tests, a fuzz test for the log
  parser, and an env-gated real-model test.
- CI (Linux/macOS/Windows x Python 3.11-3.13: ruff, mypy strict, tests
  with coverage, build + install + run, zizmor, pip-audit, file count),
  CodeQL, Dependabot, and PyPI release via Trusted Publishing.
