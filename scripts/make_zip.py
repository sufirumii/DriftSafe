"""Build the driftsafe.zip release bundle from git-tracked files.

Rules:
- The zip contains one top folder, `driftsafe/`, with everything git tracks
  (source, tests, docs, assets, .github, the lockfile).
- It must contain fewer than 100 files. Building (and `--check`) fails
  when the repo reaches 100 tracked files.
- It must not contain a secret. Every tracked file is scanned with the
  DriftSafe secret patterns; matches outside tests/ fail the build.
  Matches inside tests/ are printed as informational: the test fixtures
  contain hand-made fake secrets on purpose (documented in
  tests/fixtures/); a reviewer can eyeball the printed list.

Usage:
    python scripts/make_zip.py            # build driftsafe.zip
    python scripts/make_zip.py --check    # count + scan only (CI)
"""

from __future__ import annotations

import io
import re
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "driftsafe.zip"
MAX_FILES = 99  # "fewer than 100"

# High-confidence real-secret shapes only. These are deliberately narrower
# than the redaction patterns: the scanner must not fire on the project's
# own source (comments, regex definitions) or on prose.
SECRET_SHAPES: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"),
    re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9\-_]{20,}\b"),
    re.compile(r"\bsk-ant-[A-Za-z0-9\-_]{16,}\b"),
    re.compile(r"\bsk-proj-[A-Za-z0-9\-_]{16,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9\-_]{20,}\b"),
    re.compile(r"DRIFTSAFE_API_KEY\s*=\s*\S+"),
)


def tracked_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True)
    return [REPO / line for line in out.stdout.splitlines() if line.strip()]


def scan_for_secrets(paths: list[Path]) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]]]:
    """Return (failures, informational) matches as (file, secret) pairs.

    Matches inside tests/ are informational: the fixtures contain hand-made
    fake secrets on purpose. Matches anywhere else fail the build.
    """
    failures: list[tuple[Path, str]] = []
    informational: list[tuple[Path, str]] = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        relative = path.relative_to(REPO).as_posix()
        for pattern in SECRET_SHAPES:
            for match in pattern.finditer(text):
                secret = match.group(0).strip()
                if relative.startswith("tests/"):
                    informational.append((path, secret[:60]))
                else:
                    failures.append((path, secret[:60]))
    return failures, informational


def main(argv: list[str]) -> int:
    check_only = "--check" in argv
    paths = tracked_files()
    count = len(paths)
    print(f"tracked files: {count}")
    if count > MAX_FILES:
        print(f"FAIL: {count} files is not fewer than 100")
        return 1

    failures, informational = scan_for_secrets(paths)
    if informational:
        print(
            f"note: {len(informational)} fake secret(s) inside tests/ "
            "(hand-made fixtures, printed for review):"
        )
        shown = set()
        for path, secret in informational[:12]:
            key = (path.name, secret)
            if key in shown:
                continue
            shown.add(key)
            print(f"  {path.relative_to(REPO)}: {secret}")
        if len(shown) < 12 and len(informational) > len(shown):
            print("  ... (see the test fixtures for the rest)")
    if failures:
        print("FAIL: secret-shaped content outside tests/:")
        for path, secret in failures[:10]:
            print(f"  {path.relative_to(REPO)}: {secret}")
        return 1

    if check_only:
        print(f"OK: {count} files (< 100), no secrets outside tests/")
        return 0

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            relative = path.relative_to(REPO)
            archive.write(path, f"driftsafe/{relative.as_posix()}")
    OUT.write_bytes(buffer.getvalue())
    with zipfile.ZipFile(OUT) as archive:
        names = archive.namelist()
    print(
        f"wrote {OUT} with {len(names)} files "
        f"({OUT.stat().st_size // 1024} KiB), one top folder driftsafe/"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
