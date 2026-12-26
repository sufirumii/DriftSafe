"""Tests for secret hiding. Every branch of redact.py is exercised here."""

from __future__ import annotations

from driftsafe.redact import Redactor, looks_like_secret, redact_text


def test_empty_text_unchanged():
    red = Redactor()
    assert red.redact("") == ""
    assert red.count == 0


def test_plain_text_unchanged():
    text = "The agent ran npm test and everything passed."
    assert redact_text(text) == text


def test_openai_style_key():
    out = redact_text("OPENAI_API_KEY=sk-abcdefghijklmnopqrstuvwxyz123456")
    # The token pattern claims the value first, so the field name survives.
    assert out == "OPENAI_API_KEY=[SECRET_1]"


def test_anthropic_key():
    out = redact_text("key sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAAAAAA")
    assert "sk-ant-api03-AAAA" not in out
    assert "[SECRET_1]" in out


def test_github_tokens():
    out = redact_text("ghp_" + "A" * 36)
    assert "ghp_" not in out
    out2 = redact_text("github_pat_" + "A" * 30 + "_BBBB")
    assert "github_pat_" not in out2


def test_aws_and_google_and_slack():
    out = redact_text("aws AKIAIOSFODNN7EXAMPLE key")
    assert "AKIAIOSFODNN7EXAMPLE" not in out
    out = redact_text("google AIza" + "a" * 35 + " done")
    assert "AIza" not in out
    out = redact_text("slack xoxb-1234567890-abcdefABCDEF")
    assert "xoxb-" not in out


def test_hf_groq_gitlab():
    out = redact_text("hf_" + "a" * 24)
    assert "hf_" not in out
    out = redact_text("gsk_" + "a" * 24)
    assert "gsk_" not in out
    out = redact_text("glpat-" + "a" * 24)
    assert "glpat-" not in out


def test_jwt():
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVP-mB92K27uhbUJ_-v1k"
    out = redact_text(f"token {jwt} end")
    assert jwt not in out
    assert "[SECRET_1]" in out


def test_authorization_header():
    out = redact_text("Authorization: Bearer abcdefghijklmnopqrstuvwxyz")
    assert "abcdefghijklmnopqrstuvwxyz" not in out
    assert "Authorization:" not in out


def test_pem_private_key_block():
    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA7\n-----END RSA PRIVATE KEY-----"
    out = redact_text(f"ssh key: {pem}")
    assert "MIIEpAIBAAKCAQEA7" not in out
    assert "[SECRET_1]" in out


def test_openssh_private_key_block():
    pem = (
        "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXkAAAAA\n"
        "-----END OPENSSH PRIVATE KEY-----"
    )
    out = redact_text(pem)
    assert "b3BlbnNzaC1rZXk" not in out


def test_password_in_url():
    out = redact_text("curl https://user:supersecret@host.com/path")
    assert "supersecret" not in out
    assert "user" not in out
    assert "host.com/path" in out


def test_url_query_secret():
    out = redact_text("GET https://api.example.com/v1?token=abcdef123456&x=1")
    assert "abcdef123456" not in out
    out = redact_text("https://x.com/login?password=hunter2000&user=me")
    assert "hunter2000" not in out


def test_json_key_value_secret():
    out = redact_text('body: {"api_key": "abcdef12345", "n": 1}')
    assert "abcdef12345" not in out
    assert '"n": 1' in out


def test_env_assignment():
    out = redact_text("DATABASE_PASSWORD=Sup3rS3cret!")
    assert "Sup3rS3cret!" not in out
    out = redact_text("export STRIPE_SECRET_KEY=sk_test_51H8supersecret")
    assert "sk_test_51H8supersecret" not in out
    out = redact_text('MY_TOKEN = "quoted-token-1234"')
    assert "quoted-token-1234" not in out


def test_stable_markers_for_same_secret():
    red = Redactor()
    secret = "sk-abcdefghijklmnopqrstuvwxyz123456"
    out = red.redact(f"first {secret} then {secret} again")
    assert out.count("[SECRET_1]") == 2
    assert red.count == 1
    other = "ghp_" + "A" * 36
    out2 = red.redact(f"{secret} and {other}")
    assert out2.count("[SECRET_1]") == 1
    assert out2.count("[SECRET_2]") == 1
    assert red.count == 2


def test_secrets_inside_tool_results():
    result = (
        "file contents:\nAWS_SECRET=nothing-to-see\n"
        "and a key sk-abcdefghijklmnopqrstuvwxyz123456 in the middle"
    )
    out = redact_text(result)
    assert "nothing-to-see" not in out
    assert "sk-abcdefghijklmnopqrstuvwxyz123456" not in out
    assert "file contents:" in out


def test_overlapping_matches_first_pattern_wins():
    # The Anthropic-shaped key also matches the generic sk- pattern,
    # but the earlier pattern should claim it exactly once.
    out = redact_text("sk-ant-aaaaaaaaaaaaaaaaaaaa sk-proj-bbbbbbbbbbbbbbbbbbbb")
    assert "[SECRET_1]" in out
    assert "[SECRET_2]" in out
    assert "aaaa" not in out
    assert "bbbb" not in out


def test_redact_obj_nested_structures():
    red = Redactor()
    obj = {
        "command": "curl -H 'Authorization: Bearer abcdefghijklmnop' https://x",
        "list": ["sk-abcdefghijklmnopqrstuvwxyz123456", 42, None, True],
        "nested": {"TOKEN=abcdef123": "also"},
    }
    out = red.redact_obj(obj)
    assert "abcdefghijklmnopqrstuvwxyz123456" not in out["list"][0]
    assert out["list"][1] == 42
    assert out["list"][2] is None
    assert out["list"][3] is True
    assert "abcdefghijklmnop" not in out["command"]
    flat = str(out)
    assert "SECRET_" in flat


def test_redact_obj_passthrough_scalars():
    red = Redactor()
    assert red.redact_obj(3.14) == 3.14
    assert red.redact_obj(None) is None
    assert red.redact_obj("plain") == "plain"


def test_looks_like_secret():
    assert looks_like_secret("key sk-abcdefghijklmnopqrstuvwxyz123456")
    assert not looks_like_secret("nothing suspicious here")
