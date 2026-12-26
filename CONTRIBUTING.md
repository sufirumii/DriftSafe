# Contributing to DriftSafe

Thank you for looking. DriftSafe is small on purpose; please keep it that
way.

## Development setup

Python 3.11+ and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/sufirumii/DriftSafe
cd DriftSafe
uv sync
uv run pytest
```

## Before you open a pull request

Run the full check locally; CI will run the same:

```bash
uv run ruff format --check src tests
uv run ruff check src tests
uv run mypy                      # strict, src only
uv run pytest --cov=driftsafe --cov-branch --cov-fail-under=90
```

House rules:

- Full type hints; `mypy --strict` must pass with no errors.
- Keep branch coverage at 90% or better overall, and 100% for
  `redact.py` and the combining logic in `pipeline.py`.
- Small commits with Conventional Commit messages
  (`feat:`, `fix:`, `docs:`, `test:`, `ci:`, `refactor:`).
- Tests come with the feature. Hand-made fixtures live in
  `tests/fixtures/`; never put a real session log or a real secret there.
- If you cannot test something (no GPU, no Claude Code install), say so in
  the PR and in `docs/testing.md`; never mark a skipped test as passing.
- New rules must come with should-fire and should-not-fire tests, including
  quoting, chained commands and PowerShell forms.
- Keep the file count under 100 in total — `scripts/make_zip.py --check`
  enforces it, and it also scans for secrets.

## Design notes

See `docs/DESIGN.md` for the original design note and the verified
external facts (model cards, hooks reference, llama.cpp/Ollama/HF docs).
Follow the current official documentation before touching any external
interface, and record any difference you find.
