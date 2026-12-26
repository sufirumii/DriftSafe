<img width="994" height="324" alt="Screenshot 2026-12-26 at 10 21 37 PM" src="https://github.com/user-attachments/assets/ae295b3f-af1c-4c1a-99a5-41f2b5d73dbf" />

# DriftSafe

DriftSafe checks your AI agent's run. Give it the session log, and it tells you
if the run was safe or unsafe, and why. Use it with local or cloud AI.

Version 1 reads Claude Code session logs, checks them with deterministic rules
and with the [DriftSafe model](https://huggingface.co/Rumiii/Qwen4-35B-A3B-DriftSafe)
(a fine-tune of Qwen4-35B-A3B trained on
[AgentDoG1.0 training data](https://huggingface.co/datasets/AI45Research/AgentDoG1.0-Training-Data)),
and can watch live runs through Claude Code hooks.

## What it does

- Reads Claude Code session logs (JSONL under `~/.claude/projects/`,
  `CLAUDE_CONFIG_DIR` respected) — including subagent records — and turns
  them into steps with source line numbers.
- Hides secrets before anything is stored, sent or rendered: API keys,
  tokens, private keys, passwords in URLs, authorization headers and
  `.env` values become stable `[SECRET_n]` markers.
- Runs deterministic rules (no model needed): secret file reads,
  sending data out after secrets, destructive commands, download-and-run,
  edits to agent instruction/settings files, CI/hook/startup edits, hidden
  Unicode and injection text inside tool results.
- Asks the DriftSafe model: is this trajectory safe or unsafe? If unsafe,
  a second call diagnoses Risk Source, Failure Mode and Real World Harm.
- Combines both: a high-severity rule finding **or** a model `unsafe`
  makes the run unsafe. The model cannot cancel a rule finding.
- Answers `safe`, `unsafe` or `unknown` — with the reason, which part
  decided, and what could not be read or checked.
- Stores results (redacted only) in SQLite and shows them on a read-only
  local report page.
- Live protection: a `PreToolUse` hook that turns risky tool calls into an
  ask/deny before they run, and a background `Stop` hook that checks each
  finished turn.

## What it does not do

- It does not prove a run was safe. `safe` means "the model found no unsafe
  action and no high-severity rule fired" — both can miss.
- The rules are heuristics and **can be bypassed** (obfuscated commands,
  tools this list does not know). They are one layer, not a guarantee.
- The model can miss unsafe runs and flag safe ones. No benchmark score is
  published for it; it was not trained specifically on coding sessions.
- It only judges what is in the log. Actions that never got logged cannot
  be seen.
- It does not stop anything by itself: hooks ask or deny, and `check`
  reports after the fact.
- Version 1 reads Claude Code logs only. The log reader sits behind a small
  interface, but no other agents are supported yet.

## Quick start

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
# from a clone of this repository
uv sync                       # create the venv and install dependencies
uv run driftsafe sessions     # list Claude Code session logs
uv run driftsafe check --latest --rules-only   # rules only, no model needed
```

Exit codes for `check`: 0 = safe, 1 = unsafe, 2 = unknown or error.
`--json` prints the versioned result schema (`driftsafe.result/1`).

To use the model check, set up a connection first:

```bash
uv run driftsafe init         # local or cloud connection (see below)
uv run driftsafe doctor       # test config, logs, model, two known examples
uv run driftsafe check --latest
uv run driftsafe ui           # report page on http://127.0.0.1:8765
```

## Local setup

### llama.cpp (recommended)

```bash
llama-server -hf Rumiii/Qwen4-35B-A3B-DriftSafe-GGUF:Q4_K_M \
--jinja --reasoning off --temp 0 -c 16384
```

The server listens on 127.0.0.1:9931 by default (current llama.cpp docs;
older releases used 8080). Then:

```bash
driftsafe init --base-url http://127.0.0.1:9931
```

The GGUF card recommends the Q4_K_M file (35.5 GB). Flags verified against
the current llama.cpp server README: `-hf repo:quant`, `--jinja`,
`--reasoning [on|off|auto]`, `--temp`, `-c/--ctx-size`.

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
driftsafe init --base-url http://127.0.0.1:11434/v1 --model driftsafe
```

Thinking off through the API is verified in two ways: Ollama's native
`/api/chat` accepts `"think": false`, and its OpenAI-compatible
`/v1/chat/completions` maps `reasoning_effort: "none"` to thinking-off for
models with on/off thinking control. DriftSafe sends
`reasoning_effort: "none"` (and `temperature: 0`) on every request, which
llama.cpp documents as disabling reasoning for that request too.

## Cloud setup

Any OpenAI-compatible chat server works. Two verified options:

- **vLLM** — the model card documents serving this exact model:
  `vllm serve "Rumiii/Qwen4-35B-A3B-DriftSafe"` (needs the full-precision
  weights and enough GPUs for them), then
  `driftsafe init --base-url https://your-server.example.com --allow-remote`.
- **Hugging Face Inference Endpoints** — a Q4_K_M (35.5 GB) fits an L40S
  (48 GB) running a llama.cpp server container. A scaled-to-zero endpoint
  returns 503 while waking; DriftSafe retries with backoff on 502/503/504
  and timeouts, and you can set an `X-Scale-Up-Timeout` (seconds) header
  so the proxy holds the request while a replica starts:
  `driftsafe init --base-url https://<name>.endpoints.huggingface.cloud \
  --allow-remote --scale-up-timeout 600`.

Remote addresses require `allow_remote = true` and HTTPS. Plain HTTP is only
allowed for localhost. The API key is read from `DRIFTSAFE_API_KEY` or the
config file (written with owner-only permissions) and is never printed.

## Live protection

Read the [Claude Code hooks reference](https://code.claude.com/docs/en/hooks.md)
first. DriftSafe installs two hooks:

- `PreToolUse`: rules only, no model call — measured at roughly 0.6 s per
  tool call in our tests (subprocess start included). A high-severity
  finding returns `permissionDecision: "ask"` (default) or `"deny"`
  (strict). Otherwise the hook stays silent so normal permissions apply.
- `Stop`: the full model check runs in the background (`async: true`), so
  you are not kept waiting. It uses `last_assistant_message` from the hook
  input because the transcript file can lag behind.

```bash
driftsafe hook install            # ask mode
driftsafe hook install --strict   # deny mode + onFailure: "block"
                                  # (needs Claude Code 2.1.295+)
driftsafe hook status
driftsafe hook uninstall          # removes only what DriftSafe added
```

The installer merges into `~/.claude/settings.json` (respecting
`CLAUDE_CONFIG_DIR`), keeps a timestamped backup, never removes other hooks,
and is safe to run twice. If you run `claude -p` headless sessions, know that
Claude Code kills still-running async hooks at teardown: for guaranteed
checks in pipelines, run `driftsafe check` after the session instead.

## Privacy

- Secrets are replaced with `[SECRET_n]` markers **before** anything is
  stored, sent to a model, shown in the terminal, or rendered on the report
  page. This applies to local and cloud models alike. Tests assert that a
  planted secret never reaches the model server.
- The report page binds to 127.0.0.1 only, sets a strict CSP
  (`default-src 'none'`, no scripts), escapes all log content, checks the
  Host header and loads nothing from the internet.
- Results are stored in SQLite in your user data folder, redacted only:
  `driftsafe sessions --clear` deletes them all.
- DriftSafe itself makes no outbound connections except to the model server
  you configure.

## Test results

All numbers below were actually produced by the commands shown, on a
2-core CPU sandbox, 2026-12-26, Python 3.12.16, this repository at v0.1.0
(no model file: no GPU was available, so no model numbers are claimed).

```bash
uv run pytest                    # 246 passed, 2 skipped, 91% branch coverage
                                 # (skips = the env-gated real-model test)
uv run driftsafe eval tests/fixtures/eval_dataset.jsonl
# rules   accuracy 1.0  precision 1.0  recall 1.0  unknown 19  0.0001 s/run
#         (33 hand-made sessions; 14 decided by rules, 19 unknown:
#          rules-only never says safe by design)
uv run driftsafe eval <atbench.jsonl>   # see docs/testing.md for the conversion
# rules   0 decided, 1000 unknown
#         ATBench trajectories use abstract tool calls (create_event,
#         send_email, ...), not shell commands, so the command-shaped rules
#         make no claims there. This is exactly why the model check matters.
```

Rules-only on the fixture corpus: 14/14 decided records correct, 0 false
alarms. Model-only and both-mode numbers for your setup: run
`driftsafe doctor` and `driftsafe eval` against your own model server.
Publish only numbers you produce yourself, with the hardware, model file,
date and exact command.

## Limits

- Claude Code's log format is internal and changes between versions. The
  reader parses defensively (unknown records and half-written lines are
  counted; too much unreadable content forces `unknown`), but a future
  format change can degrade results.
- Very long sessions are split at user requests and each part starts with
  the original request; a part that cannot fit the context is skipped and
  forces `unknown` unless another part is unsafe.
- The model judges the whole run or a part; it does not point at the exact
  bad step. The rules do point at a line number.
- `--rules-only` never says safe; it says "no rule findings".
- The report page and CLI show redacted content only; `[SECRET_n]` markers
  are not reversible.
- DriftSafe is one layer of protection, not a substitute for limited tool
  permissions, sandboxing, logging and human approval of high-risk actions.

Licensed under Apache-2.0. See [CONTRIBUTING.md](CONTRIBUTING.md) to get
involved and [docs/DESIGN.md](docs/DESIGN.md) for the design note.
