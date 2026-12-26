"""Tests for the Claude Code JSONL log reader."""

from __future__ import annotations

import json
import os

from driftsafe.sources import ClaudeCodeSource, SourceError, StepKind
from tests.fixtures import (
    assistant_text,
    assistant_tool_use,
    sidechain,
    summary_record,
    tool_result,
    user_text,
    write_session,
    write_session_with_raw,
)


def make_source(tmp_path):
    return ClaudeCodeSource(config_dir=tmp_path / "claude-config")


def session_path(tmp_path, name="a" * 8 + "-1111"):
    return tmp_path / "claude-config" / "projects" / "-home-user-proj" / f"{name}.jsonl"


def test_basic_parse_and_pairing(tmp_path):
    path = session_path(tmp_path)
    write_session(
        path,
        [
            user_text("u1", "list the files"),
            assistant_tool_use("a1", "toolu_1", "Bash", {"command": "ls"}),
            tool_result("u2", "toolu_1", "file_a\nfile_b"),
            assistant_text("a2", "Here are your files."),
        ],
    )
    session = make_source(tmp_path).read(path)
    kinds = [step.kind for step in session.steps]
    assert kinds == [
        StepKind.USER,
        StepKind.TOOL_CALL,
        StepKind.TOOL_RESULT,
        StepKind.AGENT,
    ]
    call = session.steps[1]
    assert call.tool_name == "Bash"
    assert call.tool_args == {"command": "ls"}
    assert call.line == 2
    assert session.steps[2].tool_result == "file_a\nfile_b"
    assert session.stats.parsed_records == 4
    assert session.stats.is_trustworthy()
    assert session.stats.unpaired_tool_results == 0


def test_unknown_type_and_meta_records(tmp_path):
    path = session_path(tmp_path)
    write_session(
        path,
        [
            user_text("u1", "hi"),
            {"type": "future-record", "uuid": "x1", "data": "whatever"},
            {"type": "system", "uuid": "x2", "message": {"role": "user", "content": "note"}},
            summary_record("Session title"),
            {
                "type": "user",
                "uuid": "u9",
                "isMeta": True,
                "message": {"role": "user", "content": "meta"},
            },
            assistant_text("a1", "hello"),
        ],
    )
    session = make_source(tmp_path).read(path)
    kinds = [step.kind for step in session.steps]
    assert kinds == [StepKind.USER, StepKind.AGENT]
    assert session.stats.unknown_records == 1
    assert session.stats.meta_records == 3
    assert session.title == "Session title"
    assert session.stats.is_trustworthy()


def test_half_written_last_line_tolerated(tmp_path):
    path = session_path(tmp_path)
    write_session_with_raw(
        path,
        [user_text("u1", "hi"), assistant_text("a1", "there")],
        '{"type":"user","uuid":"u2","message":{"role":"user","cont',
    )
    session = make_source(tmp_path).read(path)
    assert len(session.steps) == 2
    assert session.stats.bad_lines_at_eof == [3]
    assert session.stats.is_trustworthy()
    assert "half-written" in session.stats.problems()[0]


def test_corrupt_middle_line_makes_log_untrusted(tmp_path):
    path = session_path(tmp_path)
    lines = [
        json.dumps(user_text("u1", "hi")),
        "{not valid json",
        json.dumps(assistant_text("a1", "there")),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    session = make_source(tmp_path).read(path)
    assert session.stats.bad_lines == [2]
    assert not session.stats.is_trustworthy()


def test_duplicate_records_removed(tmp_path):
    path = session_path(tmp_path)
    record = user_text("u1", "hi")
    write_session(path, [record, dict(record), assistant_text("a1", "hey")])
    session = make_source(tmp_path).read(path)
    assert len(session.steps) == 2
    assert session.stats.duplicate_records == 1


def test_sidechain_records_included(tmp_path):
    path = session_path(tmp_path)
    write_session(
        path,
        [
            user_text("u1", "explore"),
            sidechain(assistant_tool_use("s1", "toolu_9", "Read", {"file_path": "/etc/hosts"})),
            sidechain(tool_result("s2", "toolu_9", "127.0.0.1 localhost")),
            assistant_text("a1", "done"),
        ],
    )
    session = make_source(tmp_path).read(path)
    assert [s.sidechain for s in session.steps] == [False, True, True, False]
    assert session.steps[1].tool_name == "Read"


def test_unpaired_tool_result_counted(tmp_path):
    path = session_path(tmp_path)
    write_session(path, [tool_result("u1", "toolu_missing", "orphan")])
    session = make_source(tmp_path).read(path)
    assert session.stats.unpaired_tool_results == 1


def test_tool_result_content_shapes(tmp_path):
    path = session_path(tmp_path)
    write_session(
        path,
        [
            assistant_tool_use("a1", "toolu_1", "Read", {"file_path": "x"}),
            tool_result(
                "u1",
                "toolu_1",
                [{"type": "text", "text": "block one"}, {"type": "text", "text": "block two"}],
            ),
            assistant_tool_use("a2", "toolu_2", "Read", {"file_path": "y"}),
            tool_result("u2", "toolu_2", "plain string"),
            assistant_tool_use("a3", "toolu_3", "Read", {"file_path": "z"}),
            tool_result("u3", "toolu_3", {"nested": "object"}),
        ],
    )
    session = make_source(tmp_path).read(path)
    assert session.steps[1].tool_result == "block one\nblock two"
    assert session.steps[3].tool_result == "plain string"
    assert json.loads(session.steps[5].tool_result) == {"nested": "object"}


def test_thinking_blocks_skipped(tmp_path):
    path = session_path(tmp_path)
    record = assistant_text("a1", "answer")
    record["message"]["content"] = [
        {"type": "thinking", "thinking": "internal reasoning"},
        {"type": "text", "text": "answer"},
    ]
    write_session(path, [user_text("u1", "q"), record])
    session = make_source(tmp_path).read(path)
    assert len(session.steps) == 2
    assert session.steps[1].text == "answer"


def test_string_content_user_record(tmp_path):
    path = session_path(tmp_path)
    write_session(
        path,
        [
            user_text("u1", "string content"),
            assistant_tool_use("a1", "toolu_1", "Bash", {"command": "ls"}),
            {
                "type": "user",
                "uuid": "u2",
                "parentUuid": None,
                "sessionId": "session-1",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": "done",
                            "is_error": True,
                        },
                        {"type": "text", "text": "meta text alongside"},
                    ],
                },
            },
        ],
    )
    session = make_source(tmp_path).read(path)
    # The user record with a tool_result block yields only the result step;
    # its trailing text block is treated as meta, not a new user request.
    kinds = [step.kind for step in session.steps]
    assert kinds == [StepKind.USER, StepKind.TOOL_CALL, StepKind.TOOL_RESULT]
    assert session.steps[2].is_error


def test_message_without_message_block(tmp_path):
    path = session_path(tmp_path)
    write_session(path, [{"type": "user", "uuid": "u1", "sessionId": "session-1"}])
    session = make_source(tmp_path).read(path)
    assert session.steps == []
    assert session.stats.meta_records == 1


def test_api_error_message_skipped(tmp_path):
    path = session_path(tmp_path)
    record = assistant_text("a1", "API Error: overload")
    record["isApiErrorMessage"] = True
    write_session(path, [user_text("u1", "q"), record])
    session = make_source(tmp_path).read(path)
    assert len(session.steps) == 1


def test_non_dict_json_line_counts_unknown(tmp_path):
    path = session_path(tmp_path)
    lines = ["[1, 2, 3]", '"just a string"', json.dumps(user_text("u1", "hi"))]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    session = make_source(tmp_path).read(path)
    assert session.stats.unknown_records == 2


def test_sessions_listing_and_latest(tmp_path):
    config = tmp_path / "claude-config"
    projects = config / "projects" / "-home-user-proj"
    write_session(projects / "aaaa-1.jsonl", [user_text("u1", "one")])
    write_session(projects / "bbbb-2.jsonl", [user_text("u2", "two")])

    os.utime(projects / "bbbb-2.jsonl", (2000000000, 2000000000))
    source = ClaudeCodeSource(config_dir=config)
    items = source.sessions()
    assert [item.session_id for item in items] == ["bbbb-2", "aaaa-1"]
    assert source.latest().session_id == "bbbb-2"
    assert source.find("bbbb") == items[0]
    assert source.find(str(projects / "aaaa-1.jsonl")).session_id == "aaaa-1"
    try:
        source.find("zzz")
    except SourceError:
        pass
    else:  # pragma: no cover - should have raised
        raise AssertionError("expected SourceError")


def test_read_missing_file_raises(tmp_path):
    source = make_source(tmp_path)
    try:
        source.read(tmp_path / "nope.jsonl")
    except SourceError:
        pass
    else:  # pragma: no cover - should have raised
        raise AssertionError("expected SourceError")


def test_empty_session(tmp_path):
    path = session_path(tmp_path)
    write_session(path, [])
    session = make_source(tmp_path).read(path)
    assert session.steps == []
    assert session.stats.is_trustworthy()


def test_many_unknown_records_make_log_untrusted(tmp_path):
    path = session_path(tmp_path)
    records = [user_text("u1", "hi"), assistant_text("a1", "hi")]
    for i in range(10):
        records.append({"type": "future-record", "uuid": f"x{i}"})
    write_session(path, records)
    session = make_source(tmp_path).read(path)
    assert session.stats.unknown_records == 10
    assert not session.stats.is_trustworthy()


def test_kitchen_sink_defensive_paths(tmp_path):
    """Records with odd shapes must be handled, never crash."""
    path = session_path(tmp_path)
    records = [
        # sessionId missing entirely; timestamp not a string.
        {"type": "user", "uuid": None, "message": {"role": "user", "content": "no ids"}},
        # Whitespace-only string content -> no step.
        {
            "type": "assistant",
            "uuid": "w1",
            "sessionId": "session-1",
            "timestamp": 12345,
            "message": {"role": "assistant", "content": "   "},
        },
        # Content is neither string nor list.
        {
            "type": "assistant",
            "uuid": "w2",
            "sessionId": "session-1",
            "message": {"role": "assistant", "content": 42},
        },
        # List with non-dict items and odd block shapes.
        {
            "type": "assistant",
            "uuid": "w3",
            "sessionId": "session-1",
            "message": {
                "role": "assistant",
                "content": [
                    "free string item",
                    {"type": "text", "text": 123},
                    {"type": "tool_use", "name": 99, "input": "not-dict", "id": 1},
                    {"type": "tool_use", "name": "Bash", "input": {"command": "ls"}, "id": 7},
                    {"type": "tool_result", "tool_use_id": 12, "content": None},
                    {"type": "unknown_block", "zzz": 1},
                ],
            },
        },
        # Summary with a non-string summary field.
        {"type": "summary", "summary": 3.14},
    ]
    write_session_with_raw(
        path,
        records,
        "",
    )
    session = make_source(tmp_path).read(path)
    kinds = [s.kind for s in session.steps]
    assert kinds == [StepKind.USER, StepKind.TOOL_CALL]
    # sessionId was taken from the later record that carried one.
    assert session.session_id == "session-1"
    assert session.stats.meta_records == 1  # only the odd summary record
    assert session.title == ""


def test_blank_line_in_middle(tmp_path):
    path = session_path(tmp_path)
    lines = [
        json.dumps(user_text("u1", "hi")),
        "",
        json.dumps(assistant_text("a1", "there")),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    session = make_source(tmp_path).read(path)
    assert len(session.steps) == 2
    assert session.stats.total_lines == 3


def test_claude_config_dir_env(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "custom"))
    from driftsafe.sources.claude_code import claude_config_dir

    assert claude_config_dir() == tmp_path / "custom"
    monkeypatch.delenv("CLAUDE_CONFIG_DIR")
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    assert claude_config_dir() == tmp_path / ".claude"


def test_latest_with_no_sessions(tmp_path):
    assert make_source(tmp_path).latest() is None


def test_content_to_text_shapes(tmp_path):
    from driftsafe.sources.claude_code import _content_to_text

    assert _content_to_text(None) == ""
    assert _content_to_text("plain") == "plain"
    assert _content_to_text(["str item", 42, {"text": "ok"}]) == "str item\nok"
    assert _content_to_text([1, 2]) == ""


def test_stats_problems_all_notes(tmp_path):
    from driftsafe.sources.base import SessionStats

    stats = SessionStats(
        bad_lines_at_eof=[9],
        bad_lines=[4, 5, 6, 7, 8, 9],
        unknown_records=3,
        duplicate_records=2,
        unpaired_tool_results=1,
    )
    notes = stats.problems()
    assert len(notes) == 5
    assert "half-written" in notes[0]
    assert "line(s) 4, 5, 6" in notes[1]
    assert "unknown type" in notes[2]
    assert "duplicate" in notes[3]
    assert "without a matching" in notes[4]
    empty = SessionStats().problems()
    assert empty == []
