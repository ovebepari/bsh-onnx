#!/usr/bin/env python3
"""Assemble a self-contained Hugging Face release folder and optionally upload it."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import HfApi


HF_GITATTRIBUTES = """*.7z filter=lfs diff=lfs merge=lfs -text
*.bin filter=lfs diff=lfs merge=lfs -text
*.onnx filter=lfs diff=lfs merge=lfs -text
*.ot filter=lfs diff=lfs merge=lfs -text
*.pt filter=lfs diff=lfs merge=lfs -text
*.pth filter=lfs diff=lfs merge=lfs -text
*.safetensors filter=lfs diff=lfs merge=lfs -text
"""

MODEL_CARD_TEMPLATE = """---
language:
- en
license: mit
library_name: sentence-transformers
pipeline_tag: feature-extraction
tags:
- bash
- shell
- cli
- sentence-transformers
- onnx
- int8
- int4
- retrieval
base_model: TaylorAI/bge-micro-v2
---

# {repo_id}

Fine-tuned [`TaylorAI/bge-micro-v2`](https://huggingface.co/TaylorAI/bge-micro-v2) (384-dim, mean pooling) for fast CPU-only semantic bash history retrieval, exported to FP32, INT8, and INT4 ONNX for the [`bsh`](https://github.com/ovebepari/bsh-onnx) Rust CLI.

## Model & Sanitization

- **Base Model:** `TaylorAI/bge-micro-v2` (3-layer BERT, 12 heads, 384-dim, 17.39M params)
- **Training Objective:** `MultipleNegativesRankingLoss` over sanitized `(command_prefix, full_command)`, `(previous_command, next_command)`, and `(intent, command)` pairs.
- **Sanitization:** Bash `#epoch` timestamps, comments, PEM private keys, API keys/JWTs/tokens, URL/flag/env credentials, private IPv4 ranges, internal hostnames, local usernames, and high-entropy tokens were scrubbed prior to training.

## Included Artifacts

- Root: PyTorch / SafeTensors checkpoint (`model.safetensors`, `tokenizer.json`, `config.json`, `1_Pooling/config.json`)
- `onnx/`:
  - `bsh-bge-micro-v2-int8.onnx` (default in `bsh`, ~16.6 MB)
  - `bsh-bge-micro-v2-int4.onnx` (4-bit `MatMul` + `Gather` weight-only, ~10.4 MB)
  - `bsh-bge-micro-v2-fp32.onnx` (~65.8 MB)
  - `bsh_model_meta.json`, `eval_results.json`, `tokenizer.json`, `config.json`
- `data/`: Sanitized `train.jsonl`, `val.jsonl`, `test.jsonl`, and `commands.txt`

## Benchmarks (CPU)

{bench_table}

## Install & Usage with `bsh` CLI

### 1. Build `bsh` and Download the Quantized Model

```bash
git clone https://github.com/ovebepari/bsh-onnx.git
cd bsh-onnx/cli && cargo build --release

# Install binary onto PATH (optional)
mkdir -p ~/.local/bin
cp target/release/bsh ~/.local/bin/bsh

# Download the quantized ONNX folder into bsh's default XDG model directory
hf download {repo_id} --include "onnx/*" --local-dir ~/.local/share/bsh/tmp
mkdir -p ~/.local/share/bsh/model
mv ~/.local/share/bsh/tmp/onnx/* ~/.local/share/bsh/model/
rm -rf ~/.local/share/bsh/tmp

# Build your local vector index (~/.local/share/bsh/index.bin) from ~/.bash_history
bsh index
```

### 2. Install in `~/.bashrc`

Add one of the following lines to `~/.bashrc` (and run `source ~/.bashrc` to apply immediately):

```bash
# If ~/.local/bin is in your PATH:
eval "$(bsh init bash)"

# Or using the full absolute path to the binary (no PATH edit required):
# eval "$(/path/to/bsh-onnx/cli/target/release/bsh init bash)"
```

`bsh init bash` sets up two things:
- **`PROMPT_COMMAND` (`__bsh_record_last`)**: automatically embeds newly executed commands in the background (detached so bash never prints `[1]+ Done` job messages).
- **`Ctrl+R` (`__bsh_history_widget`)**: binds `Ctrl+R` to `bsh suggest --interactive`.

### 3. Use with `Ctrl+R`

- **Search from scratch:** Press `Ctrl+R` on an empty prompt and type either an English intent (e.g., `find large files`, `open tcp sockets`, `soft reset commit`) or a command prefix (`docker compose`).
- **Pre-fill from prompt:** Type a partial query on your bash prompt without pressing Enter, then press `Ctrl+R`—`$READLINE_LINE` pre-populates the `bsh>` search bar.
- **Navigate & select:** Use `Up`/`Down` (or `Ctrl+P`/`Ctrl+N`) to highlight a suggestion, press `Enter` to place it onto your bash prompt, or `Esc`/`Ctrl+C` to cancel.
- **CLI mode:** You can also query directly without the TUI:
  ```bash
  bsh suggest "find large files" -k 5
  bsh suggest "find large files" -k 5 --onnx-file bsh-bge-micro-v2-int4.onnx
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


def stage_release_dir(
    release_dir: Path,
    pt_dir: Path,
    onnx_dir: Path,
    data_dir: Path | None,
    readme_text: str,
) -> None:
    """Populate a clean, self-contained release folder ready for `hf upload` or `git push`."""
    if release_dir.exists():
        shutil.rmtree(release_dir)
    release_dir.mkdir(parents=True, exist_ok=True)

    # 1) Copy PyTorch/SafeTensors files while skipping intermediate checkpoints and auto README
    if pt_dir.exists():
        for item in pt_dir.iterdir():
            if item.name in {"checkpoints", "README.md"}:
                continue
            dst = release_dir / item.name
            if item.is_dir():
                shutil.copytree(item, dst)
            else:
                shutil.copy2(item, dst)

    # 2) Copy exported FP32/INT8/INT4 ONNX artifacts under `onnx/`
    if onnx_dir.exists():
        shutil.copytree(
            onnx_dir,
            release_dir / "onnx",
            ignore=shutil.ignore_patterns("README.md"),
        )

    # 3) Copy sanitized dataset splits under `data/` if requested
    if data_dir and data_dir.exists():
        shutil.copytree(data_dir, release_dir / "data")

    # 4) Write HF Model Card and LFS .gitattributes
    (release_dir / "README.md").write_text(readme_text, encoding="utf-8")
    (release_dir / ".gitattributes").write_text(HF_GITATTRIBUTES, encoding="utf-8")


def main() -> None:
    """Stage all release artifacts into `release_dir` and optionally push to Hugging Face Hub."""
    parser = argparse.ArgumentParser(description="Stage HF release folder and optionally push to Hub.")
    parser.add_argument("--repo-id", type=str, required=True, help="e.g. username/bge-micro-v2-bash")
    parser.add_argument("--onnx-dir", type=Path, default=Path("models/bge-micro-v2-onnx"))
    parser.add_argument("--pt-dir", type=Path, default=Path("models/bge-micro-v2-bash"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/pairs"))
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=Path("models/bge-micro-v2-bash-release"),
        help="Self-contained folder containing PyTorch weights, onnx/, data/, and README.md.",
    )
    parser.add_argument("--skip-data", action="store_true", help="Exclude sanitized dataset files.")
    parser.add_argument("--private", action="store_true", help="Create the Hugging Face repo as private.")
    parser.add_argument("--push", action="store_true", help="Actually create/upload to Hugging Face Hub.")
    args = parser.parse_args()

    bench_table = format_bench_table(args.onnx_dir / "eval_results.json")
    readme_text = MODEL_CARD_TEMPLATE.format(repo_id=args.repo_id, bench_table=bench_table)

    stage_release_dir(
        release_dir=args.release_dir,
        pt_dir=args.pt_dir,
        onnx_dir=args.onnx_dir,
        data_dir=None if args.skip_data else args.data_dir,
        readme_text=readme_text,
    )
    print(f"Staged complete HF release folder -> {args.release_dir}")

    if not args.push:
        print(
            "Dry run complete. Upload with:\n"
            f"  cd {args.release_dir} && ../../.venv/bin/hf upload {args.repo_id} . ."
        )
        return

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(args.release_dir),
    )
    print(f"Uploaded model artifacts to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
