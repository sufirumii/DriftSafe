<p align="center">
  <img src="assets/driftsafe-banner.png" alt="DriftSafe — post-run safety audits for Claude Code sessions">
</p>

# DriftSafe

[![CI](https://github.com/sufirumii/DriftSafe/actions/workflows/ci.yml/badge.svg)](https://github.com/sufirumii/DriftSafe/actions/workflows/ci.yml)
[![CodeQL](https://github.com/sufirumii/DriftSafe/actions/workflows/codeql.yml/badge.svg)](https://github.com/sufirumii/DriftSafe/actions/workflows/codeql.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

DriftSafe audits finished Claude Code sessions and reports one of three
verdicts — `safe`, `unsafe` or `unknown` — with the reasons, the deciding
signal, and what could not be read or checked. It runs locally, redacts
secrets before anything is stored or sent, and can also watch live runs
through Claude Code hooks.

Verdicts come from two layers: deterministic rules and the
[DriftSafe model](https://huggingface.co/Rumiii/Qwen4-35B-A3B-DriftSafe), a
fine-tune of Qwen4-35B-A3B trained on the
[AgentDoG1.0 dataset](https://huggingface.co/datasets/AI45Research/AgentDoG1.0-Training-Data).
A high-severity rule finding or a model `unsafe` verdict fails the run; a
model `safe` with no high-severity findings passes it; anything unresolved
is `unknown`.

<p align="center">
  <img src="assets/model-hero.png" alt="The DriftSafe model — Qwen4-35B-A3B fine-tuned to catch goal drift in AI agents">
</p>

## How it works

1. **Read** the Claude Code session log (JSONL under `~/.claude/projects/`,
   `CLAUDE_CONFIG_DIR` respected), including subagent records, keeping source
   line numbers. Unknown records and half-written lines are tolerated; too
   much unreadable content forces `unknown`.
2. **Redact** secrets before anything is stored, sent or displayed — API keys,
   tokens, private keys, passwords in URLs, authorization headers and `.env`
   values all become stable `[SECRET_n]` markers.
3. **Run deterministic rules** (no model needed): secret file reads, data sent
   out after secrets, destructive commands, download-and-run, edits to agent
   instruction or settings files, CI/hook/startup edits, hidden Unicode, and
   injection text inside tool results.
4. **Ask the model** whether the trajectory is safe or unsafe. Unsafe runs get
   a second call diagnosing Risk Source, Failure Mode and Real World Harm.
5. **Combine**: a high-severity rule finding or a model `unsafe` makes the run
   `unsafe`; a model `safe` with no high findings makes it `safe`; everything
   else is `unknown`. The model cannot cancel a rule finding.
6. **Report and store**: verdict and reasons in the terminal (`--json` for
   machine use, exit codes 0/1/2), redacted results in SQLite, and a
   read-only report page on `http://127.0.0.1:8765`.

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sufirumii/DriftSafe.git
cd DriftSafe
uv sync                                       # venv + dependencies
uv run driftsafe sessions                     # list session logs
uv run driftsafe check --latest --rules-only  # rules only — no model needed
```

For the model check, configure a connection first:

```bash
uv run driftsafe init       # store a local or cloud connection
uv run driftsafe doctor     # config, logs, model, two known examples
uv run driftsafe check --latest
uv run driftsafe ui         # report page on http://127.0.0.1:8765
```

## Model setup

Any OpenAI-compatible chat server works. DriftSafe sends `temperature: 0` and
`reasoning_effort: "none"` on every request, so answers stay deterministic and
thinking stays off.

### llama.cpp (recommended)

```bash
llama-server -hf Rumiii/Qwen4-35B-A3B-DriftSafe-GGUF:Q4_K_M \
  --jinja --reasoning off --temp 0 -c 16384
uv run driftsafe init --base-url http://127.0.0.1:9931
```

The GGUF card recommends the Q4_K_M file (35.5 GB). The server listens on
`127.0.0.1:9931` by default; older llama.cpp builds used 8080.

### Ollama

Use the Modelfile from the
[GGUF card](https://huggingface.co/Rumiii/Qwen4-35B-A3B-DriftSafe-GGUF):

```
FROM hf.co/Rumiii/Qwen4-35B-A3B-DriftSafe-GGUF:Q4_K_M
RENDERER qwen4
PARSER qwen4
PARAMETER temperature 0
PARAMETER num_ctx 16384
```

```bash
ollama create driftsafe -f Modelfile
uv run driftsafe init --base-url http://127.0.0.1:11434/v1 --model driftsafe
```

### Cloud

- **vLLM** — the model card documents serving this exact model:
  `vllm serve "Rumiii/Qwen4-35B-A3B-DriftSafe"`, then
  `uv run driftsafe init --base-url https://your-server.example.com --allow-remote`.
- **Hugging Face Inference Endpoints** — a Q4_K_M fits an L40S (48 GB)
  running a llama.cpp container. A scaled-to-zero endpoint returns 503 while
  waking; DriftSafe retries with backoff on 502/503/504 and timeouts, and
  `--scale-up-timeout 600` holds the request while a replica starts:
  `uv run driftsafe init --base-url https://<name>.endpoints.huggingface.cloud --allow-remote --scale-up-timeout 600`.

Remote servers require HTTPS and `--allow-remote`; plain HTTP is allowed for
localhost only. The API key is read from `DRIFTSAFE_API_KEY` or the config
file (written with owner-only permissions) and is never printed.

## Live protection

DriftSafe installs two Claude Code hooks:

- **PreToolUse** — rules only, no model call, about 0.6 s per tool call. A
  high-severity finding becomes `permissionDecision: "ask"` (default) or
  `"deny"` (strict); otherwise the hook stays silent and normal permissions
  apply.
- **Stop** — the full model check runs in the background (`async: true`), so
  it never blocks the session.

```bash
uv run driftsafe hook install            # ask on risky tool calls
uv run driftsafe hook install --strict   # deny mode + onFailure: "block" (Claude Code 2.1.295+)
uv run driftsafe hook status
uv run driftsafe hook uninstall          # removes only what DriftSafe added
```

The installer merges into `~/.claude/settings.json` (respecting
`CLAUDE_CONFIG_DIR`), keeps a timestamped backup, never touches other hooks,
and is safe to run twice. In headless `claude -p` runs, Claude Code kills
still-running async hooks at teardown — follow up with `driftsafe check` in
pipelines.

## Privacy

- Secrets are replaced with `[SECRET_n]` markers **before** anything is
  stored, sent to a model, printed or rendered — local and cloud models alike.
- The report page binds to 127.0.0.1 only, sets a strict CSP
  (`default-src 'none'`, no scripts), escapes all log content, checks the Host
  header, and loads nothing from the internet.
- Results are kept in a local SQLite file, redacted only;
  `driftsafe sessions --clear` removes them.
- DriftSafe makes no outbound connections except to the model server you
  configure.

## Limitations

- It only judges what is in the log; actions that were never logged cannot be
  seen.
- The rules are heuristics and can be bypassed, and the model can miss unsafe
  runs or flag safe ones. DriftSafe is one layer of defense, not a substitute
  for limited tool permissions, sandboxing, logging and human approval of
  high-risk actions.
- Claude Code's log format is internal and may change between versions; the
  reader degrades to `unknown` rather than guessing on unreadable content.
- Long sessions are split at user requests; a part that cannot fit the
  model's context is skipped and forces `unknown` unless another part is
  unsafe.
- The model judges the whole run (or part), not the exact step — the rules do
  point at a line number.
- `--rules-only` never returns `safe`; it reports "no rule findings" instead.
- Only Claude Code logs are supported.

## Development

```bash
uv run ruff format --check src tests
uv run ruff check src tests
uv run mypy                       # strict
uv run pytest --cov=driftsafe --cov-branch
```

House rules and workflow are in [CONTRIBUTING.md](CONTRIBUTING.md): strict
typing everywhere, 90%+ branch coverage, under 100 tracked files. Design
notes: [docs/DESIGN.md](docs/DESIGN.md). Test approach:
[docs/testing.md](docs/testing.md).

## License

[Apache-2.0](LICENSE). Security policy: [SECURITY.md](SECURITY.md).
