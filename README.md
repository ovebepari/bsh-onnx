# `bsh` — CPU-Only Semantic Bash History CLI & `bge-micro-v2` ONNX Pipeline

Fast, CPU-only, single-binary Rust CLI (`bsh`) paired with a Python fine-tuning & ONNX quantization pipeline built on `TaylorAI/bge-micro-v2` (384-dim, mean pooling).

## Architecture

- **`pipeline/`** — Python data sanitization, pair builder, `MultipleNegativesRankingLoss` fine-tuning, ONNX export (`FP32`, `INT8`, `INT4`), evaluation, and Hugging Face upload helper.
- **`cli/`** — Rust binary (`bsh`) using statically linked ONNX Runtime (`ort`), `tokenizers`, `nucleo-matcher`, `memmap2`, and runtime-detected `AVX2+FMA` SIMD dot products over a binary `BSHIDX01` vector index.

## Measured CPU Benchmarks

Evaluated on `Intel Core i5-1135G7` (`data/pairs/test.jsonl`, 94 held-out queries over 198 commands):

| Variant | File | Size | Recall@1 | Recall@5 | Recall@10 | MRR@10 | p50 Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 ONNX | `bsh-bge-micro-v2-fp32.onnx` | 65.83 MB | 0.426 | 0.745 | 0.851 | 0.550 | 1.22 ms |
| INT8 ONNX | `bsh-bge-micro-v2-int8.onnx` | 16.58 MB | 0.436 | 0.723 | 0.872 | 0.562 | 0.62 ms |
| INT4 ONNX | `bsh-bge-micro-v2-int4.onnx` | 10.38 MB | 0.415 | 0.745 | 0.862 | 0.553 | 0.81 ms |

Rust CLI (`bsh bench`) with `bsh-bge-micro-v2-int8.onnx`:
- **10,000 vectors (384-dim):** ONNX embed `p50 = 0.53 ms`, flat AVX2+FMA scan `= 0.756 ms`
- **50,000 vectors (384-dim):** ONNX embed `p50 = 0.53 ms`, flat AVX2+FMA scan `= 4.001 ms`

## 1. Python Pipeline

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install --upgrade-strategy only-if-needed --extra-index-url https://download.pytorch.org/whl/cpu -r pipeline/requirements.txt

# 1) Build sanitized (prefix, next_cmd, intent) pairs
.venv/bin/python -m pipeline.build_pairs --out-dir data/pairs
# Or include a local history file (scrubbed via pipeline/sanitize.py):
# .venv/bin/python -m pipeline.build_pairs --history ~/.bash_history --out-dir data/pairs

# 2) Fine-tune TaylorAI/bge-micro-v2
.venv/bin/python -m pipeline.train --base-model TaylorAI/bge-micro-v2 --data-dir data/pairs --output-dir models/bge-micro-v2-bash --epochs 4

# 3) Export FP32, INT8, and INT4 ONNX
.venv/bin/python -m pipeline.export_onnx --model-dir models/bge-micro-v2-bash --onnx-dir models/bge-micro-v2-onnx

# 4) Evaluate
.venv/bin/python -m pipeline.evaluate --onnx-dir models/bge-micro-v2-onnx --data-dir data/pairs

# 5) Run tests
.venv/bin/pytest -v
```

## 2. Rust CLI (`bsh`)

```bash
cd cli
cargo test
cargo build --release
```

### Usage

```bash
# Copy exported ONNX artifacts to default model path (or pass --model-dir)
mkdir -p ~/.local/share/bsh/model
cp models/bge-micro-v2-onnx/{bsh-bge-micro-v2-int8.onnx,tokenizer.json,bsh_model_meta.json} ~/.local/share/bsh/model/

# Index ~/.bash_history into ~/.local/share/bsh/index.bin
./cli/target/release/bsh index

# Query suggestions (or pass --onnx-file bsh-bge-micro-v2-int4.onnx)
./cli/target/release/bsh suggest "find large files" -k 5

# Enable Ctrl+R + PROMPT_COMMAND integration in ~/.bashrc
eval "$(./cli/target/release/bsh init bash)"
```

### Optional Embedded-Model Single Binary

To embed the quantized weights directly via `include_bytes!()`:

```bash
mkdir -p cli/embedded_model
cp models/bge-micro-v2-onnx/bsh-bge-micro-v2-int8.onnx cli/embedded_model/bsh-bge-micro-v2-int8.onnx
cp models/bge-micro-v2-onnx/tokenizer.json cli/embedded_model/
cp models/bge-micro-v2-onnx/bsh_model_meta.json cli/embedded_model/
cd cli && cargo build --release --features embed-model
```

## 3. Hugging Face Release

```bash
huggingface-cli login
.venv/bin/python -m pipeline.publish_hf --repo-id <your-user>/bge-micro-v2-bash --push
```
