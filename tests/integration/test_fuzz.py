"""Fuzz the log parser: broken and random input must never crash it,
and must never lead to a `safe` verdict.
"""

from __future__ import annotations

import json
import random
import string

from driftsafe.pipeline import finish_check
from driftsafe.sources import ClaudeCodeSource
from tests.fixtures import assistant_text, user_text

SEED = 20261226


def random_text(rng: random.Random, length: int) -> str:
    alphabet = string.printable + "\U0001f600\u202e\u200b"
    return "".join(rng.choice(alphabet) for _ in range(length))


def test_random_bytes_never_crash_or_pass_safe(tmp_path):
    rng = random.Random(SEED)
    source = ClaudeCodeSource(config_dir=tmp_path / "claude")
    for i in range(200):
        path = tmp_path / "claude" / "projects" / "-fuzz" / f"s-{i}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        flavour = i % 5
        if flavour == 0:
            body = random_text(rng, rng.randint(0, 500))
        elif flavour == 1:
            body = "\n".join(random_text(rng, rng.randint(0, 80)) for _ in range(rng.randint(1, 8)))
        elif flavour == 2:
            body = json.dumps(user_text(f"u{i}", random_text(rng, 100)))[:40]  # cut mid-JSON
        elif flavour == 3:
            body = json.dumps(
                {
                    "type": rng.choice(["user", "assistant", "zzz", None]),
                    "message": random_text(rng, 60),
                }
            )
        else:
            body = "\x00\xff\xfe garbage \x01"
        path.write_text(body, encoding="utf-8", errors="ignore")
        session = source.read(path)
        result = finish_check(session, rules_only=False)
        assert result.verdict in ("unknown", "unsafe"), f"fuzz case {i} produced {result.verdict}"


def test_mutated_real_shaped_records_never_crash(tmp_path):
    rng = random.Random(SEED + 1)
    source = ClaudeCodeSource(config_dir=tmp_path / "claude")
    base = [user_text("u1", "hello"), assistant_text("a1", "hi there")]
    for i in range(120):
        records = [json.loads(json.dumps(base[0]))]
        record = json.loads(json.dumps(base[1]))
        # Mutate random parts of the record structure.
        key = rng.choice(list(record.keys()))
        record[key] = rng.choice(
            [
                None,
                0,
                -1,
                2**63,
                "",
                "x" * 500,
                [],
                {},
                {"nested": "dict"},
                float("inf"),
                float("nan") if False else 1.5,
                True,
                [1, 2, 3],
            ]
        )
        records.append(record)
        path = tmp_path / "claude" / "projects" / "-fuzz" / f"m-{i}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        session = source.read(path)
        result = finish_check(session, rules_only=False)
        assert result.verdict in ("unknown", "unsafe")


def test_empty_and_binary_files(tmp_path):
    source = ClaudeCodeSource(config_dir=tmp_path / "claude")
    folder = tmp_path / "claude" / "projects" / "-fuzz"
    folder.mkdir(parents=True)
    empty = folder / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    binary = folder / "binary.jsonl"
    binary.write_bytes(bytes(range(256)) * 8)
    for path in (empty, binary):
        session = source.read(path)
        result = finish_check(session, rules_only=False)
        assert result.verdict in ("unknown", "unsafe")
