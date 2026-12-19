#!/usr/bin/env python3
"""Prepare and optionally upload the quantized model + Model Card to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi


MODEL_CARD_TEMPLATE = """---
language:
- en
license: mit
tags:
- bash
- cli
- sentence-transformers
- onnx
- int8
- feature-extraction
base_model: TaylorAI/bge-micro-v2
---

# {repo_id}

Fine-tuned `TaylorAI/bge-micro-v2` for fast CPU-only semantic bash command retrieval, exported to FP32 and INT8 (and optional INT4) ONNX for use with the `bsh` Rust CLI.

## Model & Sanitization

- **Base Model:** `TaylorAI/bge-micro-v2`
- **Training Objective:** `MultipleNegativesRankingLoss` over sanitized `(command_prefix, full_command)`, `(previous_command, next_command)`, and `(intent, command)` pairs.
- **Sanitization:** Timestamps, comments, PEM private keys, API keys/JWTs/tokens, credentials in URLs/flags/env vars, private IPv4 ranges, internal hostnames, and local usernames were scrubbed prior to training.

## Benchmarks (CPU)

{bench_table}

## Usage with `bsh` CLI

```bash
bsh index --model-dir ./models/bge-micro-v2-onnx
bsh suggest "find large files" --model-dir ./models/bge-micro-v2-onnx
eval "$(bsh init bash)"
```
"""


def format_bench_table(eval_json: Path) -> str:
    """Format `eval_results.json` into a Markdown benchmark table for the Model Card."""
    if not eval_json.exists():
        return "_Run `python -m pipeline.evaluate` to populate metrics._"
    data = json.loads(eval_json.read_text(encoding="utf-8"))
    lines = [
        "| Variant | Size (MB) | Recall@1 | Recall@5 | Recall@10 | MRR@10 | p50 Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, m in data.items():
        lines.append(
            f"| {label} | {m['size_mb']:.2f} | {m['recall@1']:.3f} | {m['recall@5']:.3f} | "
            f"{m['recall@10']:.3f} | {m['mrr@10']:.3f} | {m['latency_p50_ms']:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    """Generate the HF Model Card and optionally push ONNX + PyTorch weights to the Hub."""
    parser = argparse.ArgumentParser(description="Generate HF Model Card and optionally push to Hub.")
    parser.add_argument("--repo-id", type=str, required=True, help="e.g. username/bge-micro-v2-bash")
    parser.add_argument("--onnx-dir", type=Path, default=Path("models/bge-micro-v2-onnx"))
    parser.add_argument("--pt-dir", type=Path, default=Path("models/bge-micro-v2-bash"))
    parser.add_argument("--push", action="store_true", help="Actually create/upload to Hugging Face Hub.")
    args = parser.parse_args()

    bench_table = format_bench_table(args.onnx_dir / "eval_results.json")
    readme_text = MODEL_CARD_TEMPLATE.format(repo_id=args.repo_id, bench_table=bench_table)
    readme_path = args.onnx_dir / "README.md"
    readme_path.write_text(readme_text, encoding="utf-8")
    print(f"Wrote Model Card -> {readme_path}")

    if not args.push:
        print("Dry run complete. Re-run with --push after `huggingface-cli login` to upload.")
        return

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(args.onnx_dir),
        path_in_repo="onnx",
    )
    if args.pt_dir.exists():
        # Exclude intermediate trainer checkpoints so only final weights are uploaded
        api.upload_folder(
            repo_id=args.repo_id,
            repo_type="model",
            folder_path=str(args.pt_dir),
            ignore_patterns=["checkpoints/*"],
        )
    api.upload_file(
        path_or_fileobj=str(readme_path),
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="model",
    )
    print(f"Uploaded model artifacts to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
