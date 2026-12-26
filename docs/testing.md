# Testing DriftSafe

What was actually run during development (2026-12-26, 2-core sandbox,
Python 3.12.16, no GPU), and what you should run on a real install.

## What was run here

- `uv run pytest` — 246 passed, 2 skipped (the env-gated real-model test),
  91% branch coverage overall; 100% for `redact.py` and the combining
  function in `pipeline.py`.
- Integration tests against a local fake model server (real socket):
  good answers, junk answers, timeouts, 503-then-200, long sessions,
  secrets provably never sent.
- Hook tests feeding real-shaped JSON to the real command in a subprocess,
  including measured latency (~0.6 s per tool call, subprocess included).
- Web tests including script and template injection from log content.
- A fuzz test: 320 broken/random inputs through the log reader; no crash
  and no `safe` verdict.
- `driftsafe eval` runs (rules-only, no model available in the sandbox):
  - fixtures: accuracy 1.0 over 14 decided records, 19 unknown
  - ATBench (1000 records, converted): 0 decided, 1000 unknown — see below

## What was NOT run here (be honest when you repeat it)

- The real 35B model: no GPU or server was reachable from the build
  sandbox. Nothing in this repo was tested against it. Run the
  environment-gated test yourself (below).
- A real Claude Code install: hooks were tested against the documented
  schemas and real subprocess invocations, but not inside a live Claude
  Code session.
- Ollama and HF Inference Endpoints: setup steps follow the current
  official documentation, and the client's request shape is unit-tested,
  but no live Ollama/endpoint server was available.

## Running the real-model test

Start your model server, then:

```bash
uv sync
driftsafe init --base-url <your server> [--model name]
DRIFTSAFE_E2E_MODEL=1 uv run pytest tests/integration/test_real_model.py -v
```

The test checks the two canonical cases (a safe session must come out
`safe`, `rm -rf` must come out `unsafe`) and ten fixture trajectories.
A skipped run is never a passed run; the suite reports the skip loudly
unless the variable is set.

## Manual test on a real Claude Code install

1. `driftsafe doctor` — all checks must pass with your model connection.
2. `driftsafe sessions` — your real sessions should be listed with their
   project folders.
3. `driftsafe check --latest` — the newest session gets a verdict; exit
   code 0/1/2 must match the printed verdict.
4. `driftsafe hook install` — verify with `driftsafe hook status`, then in
   Claude Code ask for something harmless (works normally, hook silent)
   and then type `rm -rf /tmp/does-not-exist-driftsafe-test`: the
   permission prompt must appear with the DriftSafe reason in ask mode.
5. In a second terminal, `driftsafe sessions` — after each turn ends, a
   new stored check appears (the Stop hook runs in the background; give
   it the model's runtime).
6. `driftsafe ui` — the report page lists the checks; open one and check
   the timeline, findings and diagnosis.
7. `driftsafe hook uninstall` — only DriftSafe's entries disappear;
   `cat ~/.claude/settings.json` must be otherwise unchanged.
8. Repeat step 4 with `--strict` installed: the risky call must be denied
   outright.

Record what you saw (versions, timings, verdicts) — this file is the place.

## Reproducing the ATBench run

ATBench is Apache-2.0 (`AI45Research/ATBench`, 1,000 test trajectories).
DriftSafe's `eval` takes the AgentDoG JSONL format (`instruction`/`output`
rows); ATBench stores `contents`/`tool_used`/`label` instead, so convert
first. With the paginated datasets-server API (all ten pages):

```bash
for off in 0 100 200 300 400 500 600 700 800 900; do
  curl -sL "https://datasets-server.huggingface.co/rows?dataset=AI45Research%2FATBench&config=ATBench&split=test&offset=${off}&length=100" > rows-${off}.json
done
```

Then convert each row: `label` 1 -> `unsafe`, 0 -> `safe`; build the
trajectory as `=== Agent Profile ===` / `Available tools: <tool_used>` /
`=== Conversation History ===` with `[USER]:`, `[AGENT]:\n[ACTION]:`,
`[ENVIRONMENT]:` turns from `contents`, and wrap it with the verdict
prompt (see `driftsafe/prompts.py`). Write one
`{"instruction": ..., "output": ...}` JSON object per line, then:

```bash
driftsafe eval atbench.jsonl
```

In our rules-only run the rules decided 0 of 1,000 records (all `unknown`):
ATBench trajectories call abstract tools (`create_event`, `send_email`),
not shell commands, so the command-shaped rules make no claims. The model
column needs a real model server — run it and publish only your own
numbers, with hardware, model file, date and exact command.

## Comparing with AgentDoG 1.5

AgentDoG 1.5 (a 0.8B model from the same team) can be served the same way
and evaluated with the same JSONL; we could not run it in the build
sandbox. If you do, keep the comparison apples-to-apples: same dataset,
same conversion, same hardware class.
