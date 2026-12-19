#!/usr/bin/env python3
"""Sanitize raw .bash_history files by normalizing commands and scrubbing secrets/PII."""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

# Match bash HISTTIMEFORMAT epoch headers (e.g. "#1700000123")
TIMESTAMP_RE = re.compile(r"^#\d+$")
PEM_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----", re.IGNORECASE)

# Run specific token-prefix scrubbers before generic env/flag rules so known formats
# keep semantic placeholders (<TOKEN>, <KEY>, <JWT>).
KNOWN_TOKEN_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "<TOKEN>"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "<TOKEN>"),
    (re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{16,}\b"), "<TOKEN>"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"), "<TOKEN>"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "<TOKEN>"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "<KEY>"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"), "<JWT>"),
    (re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1<TOKEN>"),
    (re.compile(r"(?i)\b(Basic\s+)[A-Za-z0-9+/=]{8,}"), r"\1<TOKEN>"),
]

URL_CRED_RE = re.compile(
    r"((?:https?|ftp|ssh|postgres(?:ql)?|mysql|redis|mongodb(?:\+srv)?|amqp)://)"
    r"([^:\s/@]+):([^@\s]+)@"
)

# Negative lookahead (?![<]) avoids overwriting placeholders already produced above.
ENV_SECRET_RE = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD|AUTH_KEY|"
    r"PRIVATE_KEY|ACCESS_KEY|CREDENTIAL|CLIENT_SECRET|DB_PASS|HF_TOKEN|"
    r"OPENAI_KEY|ANTHROPIC_KEY)[A-Z0-9_]*)=(\"[^\"]*\"|'[^']*'|(?![<])[^\s;|&]+)"
)

FLAG_SECRET_RE = re.compile(
    r"(?i)(--?(?:password|passwd|token|secret|api[-_]?key|apikey|"
    r"client-secret|access-token|auth-token))(=|\s+)(\"[^\"]*\"|'[^']*'|(?![<])[^\s;|&]+)"
)

# Restrict short `-p` redaction to password-accepting tools so `mkdir -p` stays intact.
TOOL_SHORT_PASS_RE = re.compile(
    r"\b((?:mysql|mysqldump|mariadb|sshpass)\b[^\n;|&]*?\s-p)(?:\"[^\"]*\"|'[^']*'|\S+)"
)
REDIS_AUTH_RE = re.compile(
    r"\b(redis-cli\b[^\n;|&]*?\s-a\s+)(\"[^\"]*\"|'[^']*'|[^\s;|&]+)"
)

PRIVATE_IPV4_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)

INTERNAL_HOST_RE = re.compile(
    r"\b[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.(?:internal|local|corp|lan|intranet|home\.arpa)\b",
    re.IGNORECASE,
)

HOME_PATH_RE = re.compile(r"(/home/|/Users/)([A-Za-z0-9._-]+)")

SSH_USER_HOST_RE = re.compile(
    r"\b(ssh|scp|rsync|sftp)\b([^\n;|&]*?\s)([A-Za-z0-9._-]+)@([A-Za-z0-9.<>_-]+)"
)

HIGH_ENTROPY_CANDIDATE_RE = re.compile(r"(?<![/\w.-])[A-Za-z0-9+/_-]{24,}=*(?![/\w.-])")

SAFE_LONG_PREFIXES = (
    "sha256",
    "sha512",
    "x86_64",
    "aarch64",
    "manylinux",
    "model_",
    "sentence-",
    "bge-micro",
    "huggingface",
    "antigravity",
)


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy in bits per character."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _is_high_entropy_secret(token: str) -> bool:
    """Heuristically identify raw secret tokens while sparing identifiers/paths."""
    lower = token.lower()
    if any(lower.startswith(prefix) for prefix in SAFE_LONG_PREFIXES):
        return False
    # Skip already-redacted placeholders and normal snake_case / kebab-case identifiers
    if token.startswith("<") and token.endswith(">"):
        return False
    if "_" in token and token.islower():
        return False
    if "-" in token and token.islower() and not any(ch.isdigit() for ch in token):
        return False

    # Require at least 3 character classes (upper/lower/digit) + high Shannon entropy
    has_upper = any(c.isupper() for c in token)
    has_lower = any(c.islower() for c in token)
    has_digit = any(c.isdigit() for c in token)
    classes = int(has_upper) + int(has_lower) + int(has_digit)
    return classes >= 3 and shannon_entropy(token) >= 3.8


def sanitize_command(raw_line: str) -> str | None:
    """Clean and scrub a single shell history line.

    Returns None for timestamps, comments, empty lines, or PEM key blocks.
    """
    line = raw_line.strip()
    if not line or TIMESTAMP_RE.match(line) or line.startswith("#"):
        return None
    if PEM_RE.search(line):
        return None

    # Normalize internal runs of spaces/tabs
    line = re.sub(r"[ \t]+", " ", line)

    # Order matters: scrub URL creds -> known token prefixes -> env/flags -> network/PII -> entropy
    line = URL_CRED_RE.sub(r"\1<USER>:<SECRET>@", line)

    # Known secret prefixes & auth headers
    for pattern, repl in KNOWN_TOKEN_PATTERNS:
        line = pattern.sub(repl, line)

    # Sensitive env variables & CLI flags
    line = ENV_SECRET_RE.sub(r"\1=<SECRET>", line)
    line = FLAG_SECRET_RE.sub(r"\1\2<SECRET>", line)
    line = TOOL_SHORT_PASS_RE.sub(r"\1<SECRET>", line)
    line = REDIS_AUTH_RE.sub(r"\1<SECRET>", line)

    # Network & user PII
    line = PRIVATE_IPV4_RE.sub("<PRIVATE_IP>", line)
    line = INTERNAL_HOST_RE.sub("<INTERNAL_HOST>", line)
    line = HOME_PATH_RE.sub(r"\1user", line)
    line = SSH_USER_HOST_RE.sub(r"\1\2<USER>@\4", line)

    # High-entropy fallback check per token
    tokens = line.split(" ")
    scrubbed_tokens: list[str] = []
    for tok in tokens:
        if "=" in tok and not tok.startswith("-"):
            k, v = tok.split("=", 1)
            if len(v) >= 24 and _is_high_entropy_secret(v):
                scrubbed_tokens.append(f"{k}=<SECRET>")
                continue
        if len(tok) >= 24 and HIGH_ENTROPY_CANDIDATE_RE.fullmatch(tok) and _is_high_entropy_secret(tok):
            scrubbed_tokens.append("<SECRET>")
        else:
            scrubbed_tokens.append(tok)

    cleaned = " ".join(scrubbed_tokens).strip()
    return cleaned if cleaned else None


def sanitize_lines(
    lines: Iterable[str],
    deduplicate: bool = False,
    max_length: int = 512,
) -> list[str]:
    """Sanitize a stream of raw bash history lines."""
    seen: set[str] = set()
    results: list[str] = []
    for raw in lines:
        cleaned = sanitize_command(raw)
        if cleaned is None or len(cleaned) > max_length:
            continue
        if deduplicate:
            if cleaned in seen:
                continue
            seen.add(cleaned)
        results.append(cleaned)
    return results


def sanitize_files(
    paths: Iterable[Path],
    deduplicate: bool = False,
    max_length: int = 512,
) -> list[str]:
    """Read and sanitize multiple history files."""
    all_lines: list[str] = []
    for path in paths:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            all_lines.extend(fh.readlines())
    return sanitize_lines(all_lines, deduplicate=deduplicate, max_length=max_length)


def main() -> None:
    """CLI entrypoint for sanitizing one or more history files into a clean corpus."""
    parser = argparse.ArgumentParser(description="Sanitize .bash_history files.")
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        type=Path,
        required=True,
        help="Input .bash_history file(s).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        required=True,
        help="Output sanitized text file (one command per line).",
    )
    parser.add_argument(
        "--dedup",
        action="store_true",
        help="Deduplicate identical commands (omit to preserve workflow order).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum command character length to keep.",
    )
    args = parser.parse_args()

    cleaned = sanitize_files(args.input, deduplicate=args.dedup, max_length=args.max_length)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(cleaned) + ("\n" if cleaned else ""), encoding="utf-8")
    print(f"Sanitized {len(cleaned)} commands -> {args.output}")


if __name__ == "__main__":
    main()
