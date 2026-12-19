#!/usr/bin/env python3
"""Build sanitized (anchor, positive) training & evaluation pairs for embedding fine-tuning."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

from pipeline.sample_corpus import IntentCommand, generate_corpus
from pipeline.sanitize import sanitize_files


@dataclass(frozen=True)
class PairRecord:
    """Training/evaluation contrastive pair linking a query anchor to a target command."""

    anchor: str
    positive: str
    pair_type: str  # "prefix", "next_cmd", "intent"


def generate_prefix_pairs(command: str, max_prefixes_per_cmd: int = 3) -> list[PairRecord]:
    """Create realistic partial-command -> full-command prefix pairs."""
    tokens = command.split(" ")
    pairs: list[PairRecord] = []
    if len(tokens) >= 2:
        # Token-level prefixes (e.g. "git commit" -> full command)
        step_indices = list(range(1, len(tokens)))
        if len(step_indices) > max_prefixes_per_cmd:
            step_indices = step_indices[:max_prefixes_per_cmd]
        for idx in step_indices:
            prefix = " ".join(tokens[:idx])
            if len(prefix) >= 3 and prefix != command:
                pairs.append(PairRecord(anchor=prefix, positive=command, pair_type="prefix"))
    elif len(command) >= 6:
        # Single-token commands (e.g. "systemctl") fall back to a mid-word prefix
        mid = max(3, len(command) // 2)
        pairs.append(PairRecord(anchor=command[:mid], positive=command, pair_type="prefix"))
    return pairs


def generate_session_pairs(
    sessions: list[list[str]],
    intents: list[IntentCommand] | None = None,
) -> list[PairRecord]:
    """Generate prefix, workflow transition, and intent pairs."""
    records: list[PairRecord] = []
    seen_commands: set[str] = set()

    for session in sessions:
        for i, cmd in enumerate(session):
            # 1) Prefix pairs teach partial typing completion ("git add" -> "git add -p")
            if cmd not in seen_commands:
                seen_commands.add(cmd)
                records.extend(generate_prefix_pairs(cmd))
            # 2) Workflow transition pairs teach sequential shell habits ("git add" -> "git commit")
            if i + 1 < len(session):
                nxt = session[i + 1]
                if cmd != nxt:
                    records.append(PairRecord(anchor=cmd, positive=nxt, pair_type="next_cmd"))

    if intents:
        # 3) Natural-language intent pairs bridge English descriptions to Linux flags/tools
        for item in intents:
            for intent in item.intents:
                records.append(PairRecord(anchor=intent, positive=item.command, pair_type="intent"))
            if item.command not in seen_commands:
                seen_commands.add(item.command)
                records.extend(generate_prefix_pairs(item.command))

    # Deduplicate exact (anchor, positive) pairs while keeping order
    deduped: list[PairRecord] = []
    seen_pairs: set[tuple[str, str]] = set()
    for rec in records:
        key = (rec.anchor, rec.positive)
        if key not in seen_pairs:
            seen_pairs.add(key)
            deduped.append(rec)
    return deduped


def split_pairs(
    pairs: list[PairRecord],
    val_ratio: float = 0.1,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[PairRecord], list[PairRecord], list[PairRecord]]:
    """Split pairs with group-by-positive stratification so held-out targets don't leak.

    All pairs sharing the same `positive` target command stay in the same split so
    validation and test Recall@K measure generalization to unseen commands.
    """
    # Group all pairs by their `positive` target command before splitting so test queries
    # evaluate retrieval against truly held-out commands never seen during training.
    rng = random.Random(seed)
    by_positive: dict[str, list[PairRecord]] = {}
    for p in pairs:
        by_positive.setdefault(p.positive, []).append(p)

    positives = list(by_positive.keys())
    rng.shuffle(positives)

    n_total = len(positives)
    n_test = max(1, int(n_total * test_ratio))
    n_val = max(1, int(n_total * val_ratio))

    test_pos = set(positives[:n_test])
    val_pos = set(positives[n_test : n_test + n_val])

    train, val, test = [], [], []
    for pos, group in by_positive.items():
        if pos in test_pos:
            test.extend(group)
        elif pos in val_pos:
            val.extend(group)
        else:
            train.extend(group)

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def write_jsonl(path: Path, records: list[PairRecord]) -> None:
    """Write pair records as UTF-8 JSON Lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(
                json.dumps(
                    {
                        "anchor": rec.anchor,
                        "positive": rec.positive,
                        "pair_type": rec.pair_type,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def main() -> None:
    """CLI entrypoint to sanitize history inputs and emit train/val/test JSONL splits."""
    parser = argparse.ArgumentParser(description="Build train/val/test pairs from bash history or synthetic corpus.")
    parser.add_argument(
        "--history",
        nargs="*",
        type=Path,
        default=None,
        help="Optional .bash_history files to sanitize and include.",
    )
    parser.add_argument(
        "--include-synthetic",
        action="store_true",
        default=True,
        help="Include synthetic shell workflows and intent pairs (default: True).",
    )
    parser.add_argument(
        "--no-synthetic",
        dest="include_synthetic",
        action="store_false",
        help="Disable synthetic corpus.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/pairs"), help="Output directory.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sessions: list[list[str]] = []
    intents: list[IntentCommand] = []

    if args.history:
        cleaned = sanitize_files(args.history, deduplicate=False)
        if cleaned:
            sessions.append(cleaned)

    if args.include_synthetic:
        syn_sessions, syn_intents = generate_corpus(seed=args.seed)
        sessions.extend(syn_sessions)
        intents.extend(syn_intents)

    if not sessions and not intents:
        raise SystemExit("No input data found. Pass --history or keep --include-synthetic.")

    pairs = generate_session_pairs(sessions, intents=intents)
    train, val, test = split_pairs(pairs, seed=args.seed)

    write_jsonl(args.out_dir / "train.jsonl", train)
    write_jsonl(args.out_dir / "val.jsonl", val)
    write_jsonl(args.out_dir / "test.jsonl", test)

    # Also write all unique sanitized commands as a corpus file for evaluation/indexing
    unique_cmds = sorted({p.positive for p in pairs})
    (args.out_dir / "commands.txt").write_text("\n".join(unique_cmds) + "\n", encoding="utf-8")

    print(
        f"Built {len(pairs)} pairs across {len(unique_cmds)} unique commands -> "
        f"train={len(train)}, val={len(val)}, test={len(test)}"
    )


if __name__ == "__main__":
    main()
