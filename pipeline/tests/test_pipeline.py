"""Unit tests for dataset sanitization and pair generation."""

from __future__ import annotations

from pipeline.build_pairs import generate_prefix_pairs, generate_session_pairs, split_pairs
from pipeline.sample_corpus import generate_corpus
from pipeline.sanitize import sanitize_command, sanitize_lines


def test_sanitize_drops_timestamps_and_comments() -> None:
    lines = [
        "#1700000123",
        "# a shell comment",
        "   ",
        "git   status   -sb",
        "-----BEGIN RSA PRIVATE KEY-----",
    ]
    cleaned = sanitize_lines(lines)
    assert cleaned == ["git status -sb"]


def test_sanitize_scrubs_secrets_and_pii() -> None:
    cases = [
        ("export OPENAI_API_KEY=sk-abcdefghijklmnop1234", "export OPENAI_API_KEY=<TOKEN>"),
        ("curl -H 'Authorization: Bearer mysecrettoken12345' https://api.example.com", "curl -H 'Authorization: Bearer <TOKEN>' https://api.example.com"),
        ("mysql -u root -psupersecret123 mydb", "mysql -u root -p<SECRET> mydb"),
        ("mkdir -p /home/alice/projects/app", "mkdir -p /home/user/projects/app"),
        ("ssh deploy@192.168.1.42", "ssh <USER>@<PRIVATE_IP>"),
        ("psql postgresql://admin:hunter2@db.prod.internal:5432/app", "psql postgresql://<USER>:<SECRET>@<INTERNAL_HOST>:5432/app"),
        ("gh repo clone org/repo -- --token ghp_1234567890abcdefghijklmno", "gh repo clone org/repo -- --token <TOKEN>"),
    ]
    for raw, expected in cases:
        assert sanitize_command(raw) == expected


def test_sanitize_preserves_normal_flags() -> None:
    cmd = "mkdir -p build && git commit -m 'init' && docker ps -a"
    assert sanitize_command(cmd) == cmd


def test_build_pairs_and_leak_free_split() -> None:
    sessions, intents = generate_corpus(seed=7, repeat_sessions=2)
    pairs = generate_session_pairs(sessions, intents=intents)
    assert len(pairs) > 100

    train, val, test = split_pairs(pairs, seed=7)
    train_pos = {p.positive for p in train}
    val_pos = {p.positive for p in val}
    test_pos = {p.positive for p in test}

    assert train_pos.isdisjoint(val_pos)
    assert train_pos.isdisjoint(test_pos)
    assert val_pos.isdisjoint(test_pos)


def test_prefix_pairs_generation() -> None:
    prefixes = generate_prefix_pairs("docker compose logs -f web")
    anchors = [p.anchor for p in prefixes]
    assert "docker" in anchors
    assert "docker compose" in anchors
