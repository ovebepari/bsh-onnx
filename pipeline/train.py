#!/usr/bin/env python3
"""Fine-tune TaylorAI/bge-micro-v2 on sanitized bash command pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers.losses import MultipleNegativesRankingLoss


DEFAULT_MODEL = "TaylorAI/bge-micro-v2"


def load_jsonl_pairs(path: Path) -> list[dict[str, str]]:
    """Load `(anchor, positive)` dicts expected by MultipleNegativesRankingLoss.

    Reads JSONL files written by `build_pairs.py` (`train.jsonl` / `val.jsonl`),
    covering three pair types:
      - prefix   : {"anchor": "docker compose logs", "positive": "docker compose logs -f web", "pair_type": "prefix"}
      - next_cmd : {"anchor": "cargo check --all-targets", "positive": "cargo clippy -- -D warnings", "pair_type": "next_cmd"}
      - intent   : {"anchor": "run pytest verbosely", "positive": "pytest -v --tb=short", "pair_type": "intent"}
      - intent   : {"anchor": "check dns records for domain", "positive": "dig +short example.com A", "pair_type": "intent"}

    Only `"anchor"` and `"positive"` are kept (`"pair_type"` is metadata and is dropped
    because `SentenceTransformerTrainer` + MNRL expect a 2-column `(anchor, positive)` dataset).
    """
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rows.append({"anchor": item["anchor"], "positive": item["positive"]})
    return rows


def build_ir_evaluator(
    pairs: list[dict[str, str]],
    corpus_commands: list[str],
    name: str = "val-ir",
) -> InformationRetrievalEvaluator:
    """Build an IR evaluator ranking each query against the full deduplicated command corpus.

    At the end of every epoch, this evaluator:
    1. Encodes all validation queries (`anchor`) and all corpus commands (`corpus`) independently.
    2. Computes the full (num_queries x num_corpus) cosine similarity matrix.
    3. Ranks the corpus for each query and measures Recall@K, Precision@K, Accuracy@K, and MRR@10.
    """
    queries: dict[str, str] = {}       # qid -> anchor text (query / prefix / previous command)
    corpus: dict[str, str] = {}        # doc_id -> full candidate bash command
    relevant_docs: dict[str, set[str]] = {}  # qid -> set of ground-truth doc_ids

    cmd_to_id: dict[str, str] = {}
    for idx, cmd in enumerate(corpus_commands):
        doc_id = f"d{idx}"
        corpus[doc_id] = cmd
        cmd_to_id[cmd] = doc_id

    for q_idx, row in enumerate(pairs):
        pos = row["positive"]
        # Guard in case a validation target was absent from commands.txt
        if pos not in cmd_to_id:
            doc_id = f"d{len(corpus)}"
            corpus[doc_id] = pos
            cmd_to_id[pos] = doc_id
        qid = f"q{q_idx}"
        queries[qid] = row["anchor"]
        relevant_docs[qid] = {cmd_to_id[pos]}

    return InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant_docs,
        name=name,
        mrr_at_k=[10],
        accuracy_at_k=[1, 5, 10],
        precision_recall_at_k=[1, 5, 10],
        show_progress_bar=False,
    )


def main() -> None:
    """Fine-tune the bi-encoder with in-batch contrastive loss and keep the best val Recall@5."""
    parser = argparse.ArgumentParser(description="Fine-tune bge-micro-v2 for bash retrieval.")
    parser.add_argument("--base-model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--data-dir", type=Path, default=Path("data/pairs"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/bge-micro-v2-bash"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-seq-length", type=int, default=128)
    args = parser.parse_args()

    # Load train/val `(anchor, positive)` pairs plus the full deduplicated command list
    # (`commands.txt`, one sanitized command per line, e.g. `cargo test --release`, `df -hT`)
    # used as the retrieval candidate pool during end-of-epoch validation.
    train_rows = load_jsonl_pairs(args.data_dir / "train.jsonl")
    val_rows = load_jsonl_pairs(args.data_dir / "val.jsonl")
    commands_path = args.data_dir / "commands.txt"
    corpus_cmds = (
        [l.strip() for l in commands_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if commands_path.exists()
        else sorted({r["positive"] for r in train_rows + val_rows})
    )

    # SentenceTransformer wraps two PyTorch modules here (see 1_Pooling/config.json):
    #   [0] Transformer (BertModel: 3 layers, 12 heads, hidden_size=384, ~17.4M params)
    #   [1] Pooling (mean pooling over non-padding tokens)
    train_dataset = Dataset.from_list(train_rows)
    model = SentenceTransformer(args.base_model)
    # Commands are short; capping at 128 subword tokens cuts O(L^2) attention cost
    model.max_seq_length = args.max_seq_length

    # How MultipleNegativesRankingLoss (MNRL) works on a batch of B=32 pairs:
    # - Encodes all B anchors -> U in R^(B x 384) and B positives -> V in R^(B x 384).
    # - Computes scaled similarity matrix S = 20 * (U @ V^T) of shape (B x B).
    # - Entry S[i, i] is the true pair; the other B-1 entries S[i, j!=i] in the same
    #   batch act as automatic "in-batch negatives" (31 negatives per query!).
    # - Cross-entropy pushes S[i, i] up (cosine -> +1) and S[i, j!=i] down.
    loss = MultipleNegativesRankingLoss(model)
    evaluator = build_ir_evaluator(val_rows, corpus_cmds, name="val-ir")

    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        # Linearly ramp LR from 0 -> lr for the first 10% of steps so initial random-batch
        # gradients don't destabilize the pre-trained English representations.
        warmup_ratio=0.1,
        # Run InformationRetrievalEvaluator + save checkpoint at the end of every epoch
        eval_strategy="epoch",
        save_strategy="epoch",
        # Keep whichever epoch scored highest on held-out Recall@5 (prevents overfitting)
        load_best_model_at_end=True,
        metric_for_best_model="eval_val-ir_cosine_recall@5",
        greater_is_better=True,
        logging_steps=10,
        save_total_limit=1,
        use_cpu=False,  # auto-uses GPU if available, CPU otherwise
        report_to="none",
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        loss=loss,
        evaluator=evaluator,
    )

    trainer.train()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    print(f"Saved fine-tuned model -> {args.output_dir}")


if __name__ == "__main__":
    main()
