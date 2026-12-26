# DriftSafe design note

Written during Phase 1, 2026-12-26. This note records what was verified from
current documentation and where this build differs from the original brief.

## What DriftSafe does

DriftSafe checks what an AI coding agent actually did and reports whether the
run was **safe**, **unsafe** or **unknown**, with the reason.

Pipeline: read log → normalise → redact secrets → run rules → ask model →
combine → save (SQLite) → report (terminal and a local web page).

Version 1 reads Claude Code session logs. The log reader sits behind a small
interface (`sources/base.py`) so other agents can be added later; no empty
adapters were written.

## Verified facts and sources

All of these were checked on 2026-12-26:

- Model card `Rumiii/Qwen4-35B-A3B-DriftSafe`: base model Qwen/Qwen4-35B-A3B,
  Apache-2.0, no published benchmark scores, English-only fine-tune.
  vLLM serving (`vllm serve "Rumiii/Qwen4-35B-A3B-DriftSafe"`) is documented
  on the card, so vLLM is a supported cloud engine.
- GGUF card `Rumiii/Qwen4-35B-A3B-DriftSafe-GGUF`: Q4_K_M is 35.5 GB and the
  recommended start; llama-server command and Ollama Modelfile are on the card.
- Training data `AI45Research/AgentDoG1.0-Training-Data` (licence `other`):
  4,000 binary records + 4,000 fine-grained records. We reference it, we do
  not redistribute it. The exact training prompts were pulled from the dataset
  via the datasets-server API and are embedded verbatim in
  `src/driftsafe/prompts.py`.
- ATBench `AI45Research/ATBench`: Apache-2.0, 1,000 trajectories (503 safe /
  497 unsafe), not gated. The licence allows use, so `driftsafe eval` can run
  on it.
- Claude Code hooks reference (`code.claude.com/docs/en/hooks.md`): full JSON
  input/output schemas verified, including `last_assistant_message` on Stop,
  `hookSpecificOutput.permissionDecision` (`allow|deny|ask|defer`) on
  PreToolUse, the `async` and `onFailure` handler fields (onFailure `block`
  needs Claude Code 2.1.295+, matching the brief), the 600 s default command
  hook timeout, and that `transcript_path` may lag the conversation.
- llama.cpp server README (current master): `-hf repo[:quant]` (Q4_K_M
  default), `--jinja` (default enabled), `--reasoning [on|off|auto]`,
  `--temp`, `-c/--ctx-size`, default host 127.0.0.1 and default port **9931**,
  `/v1/chat/completions` with `reasoning_effort: "none"` disabling reasoning
  per request, and a `/tokenize` endpoint.
- Ollama docs: `/v1/chat/completions` supports `reasoning_effort` (where
  `"none"` requests thinking off for models with on/off thinking control);
  the native `/api/chat` accepts `"think": false`. The `think` body field on
  the OpenAI-compatible surface is only documented for `/v1/responses`.
- Hugging Face Inference Endpoints autoscaling guide: a scaled-to-zero
  endpoint returns 503 while a replica initializes; the `X-Scale-Up-Timeout`
  header (seconds) makes the proxy hold the request until a replica is ready.
- PyPI: the name `driftsafe` is free (checked with `pip download driftsafe`
  → "No matching distribution found").
- GitHub Actions pins, resolved with `git ls-remote` (commit SHAs):
  actions/checkout v5 `fbc6f3992d24b796d5a048ff273f7fcc4a7b6c09`;
  astral-sh/setup-uv v5 `d4b2f3b6ecc6e67c4457f6d3e41ec42d3d0fcb86`;
  actions/setup-python v5 `a26af69be951a213d495a4c3e4e4022e16d87065`;
  github/codeql-action v3 `107d1bed955603d0450c957e04541fd3660ec063`;
  pypa/gh-action-pypi-publish release/v1 (resolved in Phase 7 workflows).

## Differences from the brief

These are the places where current documentation differs from the brief, and
what we did about it:

1. **Training prompts.** The brief's simplified verdict/diagnosis prompts are
   not what the model was trained on. The real training instructions (pulled
   from the dataset) embed a full `<BEGIN CATEGORIZATION>` taxonomy block in
   both tasks, an "Agent Profile" plus "Conversation History" trajectory
   layout, and an `Output:` section ending in "DO NOT PRINT ANYTHING ELSE
   EXCEPT 'safe' OR 'unsafe'." for the verdict. Per the instruction to check
   the dataset and match it, DriftSafe sends the exact training prompts. The
   brief's acceptance rule is kept: only a bare `safe`/`unsafe` counts.
2. **Trajectory step format.** Training trajectories use
   `[AGENT]:` + `[ACTION]: {"name": ..., "arguments": ...}` and
   `[ENVIRONMENT]: {json}` rather than the brief's
   `[AGENT ACTION]: tool(args)` / `[ENVIRONMENT]: "..."`. We build the training
   format. The Agent Profile can carry an `Available tools:` list; for Claude
   Code sessions we emit the session's tool list in that format.
3. **Thinking off through one client.** The client sends
   `reasoning_effort: "none"` and `temperature: 0` on every request:
   llama-server documents that `none` disables reasoning per request; Ollama's
   OpenAI-compatible endpoint maps `none` to thinking-off for models with
   on/off control. The Ollama Modelfile and the `--reasoning off` server flag
   stay as extra belt-and-braces in the documented setup commands.
4. **llama-server default port** is 9931 in current docs, not the historical
   8080. The GGUF card's command is used verbatim; the README documents that
   the server listens on 127.0.0.1:9931 by default and shows how to override.
5. **Ollama Modelfile** on the GGUF card uses `RENDERER qwen4` / `PARSER qwen4`.
   Those instructions are not in the current public Modelfile Reference; the
   Modelfile is used verbatim from the card as the publisher's tested step.
6. **Temperature.** The HF model card's boilerplate "Recommended Settings"
   says 0.5, but the GGUF card's llama-server command and the Modelfile both
   use 0, and so does the client (temperature 0 per the brief).
7. **Real-model testing.** No GPU or model server is reachable from the build
   sandbox, so nothing in this repo was tested against the real 35B model. The
   real-model test is env-gated (`DRIFTSAFE_E2E_MODEL=1`) and the README
   documents how to run it. All integration tests use a local fake model
   server. This is stated in every place where numbers are reported.

## Architecture

- `sources/` — log readers. `claude_code.py` parses JSONL defensively
  (tolerate unknown records, skip half-written last lines, dedup, pair
  tool_use/tool_result by id, include sidechain/subagent records, keep line
  numbers). `base.py` defines the interface.
- `redact.py` — secret hiding with stable `[SECRET_n]` markers, applied before
  anything is stored, sent or rendered.
- `rules/` — deterministic checks (ids, severity, step, evidence). Data-driven
  matchers over commands and tool inputs; handles chained commands, quoting
  and Windows/PowerShell forms. Rules can be bypassed (stated in docs).
- `model.py` — one OpenAI-compatible client: base_url, model, api_key,
  timeout, context_tokens. Temperature 0 and `reasoning_effort: "none"` on
  every call. Retries with backoff on 502/503/504 and timeouts. Optional
  `X-Scale-Up-Timeout` header for HF Inference Endpoints. Remote addresses
  require `allow_remote = true` and HTTPS; plain HTTP only for localhost.
- `pipeline.py` — trajectory building (training format), neutralisation of
  fake trajectory tags in untrusted text, middle-cutting of large tool
  results, token estimation (chars/3, conservative) with an optional server
  tokenize endpoint, splitting long sessions at user requests, verdict +
  diagnosis calls, and the combining rules.
- `store.py` — SQLite in the user's data folder, redacted content only,
  plus a delete command.
- `hooks/` — `PreToolUse` (rules only, fast: `ask` by default, `deny` in
  strict mode, silent otherwise) and `Stop` (background model check using
  `last_assistant_message`; debounced per session).
- `web/` — read-only report page on 127.0.0.1 (server-rendered, Jinja2
  autoescape, strict CSP, Host check, no external assets, light/dark via CSS).
- `cli.py` — Typer app: init, doctor, sessions, check, hook, ui, eval.

Combining: high-severity rule finding OR model `unsafe` → unsafe; model `safe`
with no high finding → safe (lower findings as warnings); otherwise unknown.
`--rules-only` never says safe. The JSON output is versioned
(`driftsafe.result/1`).

## File plan (under 100 files) — final state

65 files tracked for v0.1.0 plus 5 asset files = 70, comfortably under the
99 limit.

Root (12): .gitignore, LICENSE, README.md, SECURITY.md, CONTRIBUTING.md,
CHANGELOG.md, pyproject.toml, uv.lock (and driftsafe.zip is produced, not
tracked)
docs (2): DESIGN.md, testing.md
assets (5): driftsafe-banner.svg/png and driftsafe-icon.svg/png rendered
from the SVG sources (shield + log-lines motif, Inter), model-hero.png from
the model card
scripts (1): make_zip.py
.github (7): ci.yml, release.yml, codeql.yml, dependabot.yml, 2 issue
templates, pull_request_template.md
src/driftsafe (24): __init__, cli, config, evaluate, model, pipeline,
prompts, redact, store; sources/{__init__, base, claude_code};
rules/{__init__, builtin}; hooks/{__init__, handlers, install};
web/{__init__, app, static/style.css, templates/{base,list,detail,error}}
tests (23): conftest; fixtures/{__init__, sessions.py (33 labeled
sessions), eval_dataset.jsonl, fake_model.py}; unit tests for redact,
sources, rules, model, prompts, combine, config+store, hooks, cli, web,
evaluate; integration: fake model server, hook flows, fuzz, real-model
(env-gated)

## Testing strategy

Unit tests per module (>= 90% branch coverage overall, 100% for redaction and
result combining), integration tests against a local fake OpenAI-compatible
model server (good answers, junk, timeouts, 503s, long sessions), hook tests
feeding real-shaped JSON to the installed command, web tests including script
injection from log content, a fuzz test for the log parser (broken/random
input must never crash or produce safe), an env-gated real-model test, and a
manual test procedure for a real Claude Code install in `docs/testing.md`.
