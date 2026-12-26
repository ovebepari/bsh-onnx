# `bsh` — CPU-Only Semantic Bash History CLI & `bge-micro-v2` ONNX Pipeline

Fast, CPU-only, single-binary Rust CLI (`bsh`) paired with a Python fine-tuning & ONNX quantization pipeline built on `TaylorAI/bge-micro-v2` (384-dim, mean pooling).

See [detailed_paper.md](file:///home/ovebepari/Codes-AI/bash-model/detailed_paper.md) for a deep dive into the bi-encoder architecture, `MultipleNegativesRankingLoss` fine-tuning, INT8/INT4 quantization, and AVX2+FMA vector search.

## Architecture

- **`pipeline/`** — Python data sanitization, `(prefix, next_cmd, intent)` pair builder, `MultipleNegativesRankingLoss` fine-tuning, ONNX export & quantization (`FP32`, `INT8`, `INT4`), evaluation, and Hugging Face upload helper.
- **`cli/`** — Rust binary (`bsh`) using statically linked ONNX Runtime (`ort`), `tokenizers`, `nucleo-matcher`, `memmap2`, and runtime-detected `AVX2+FMA` SIMD dot products over a binary `BSHIDX01` vector index.

## Quantized Model Artifacts (`models/bge-micro-v2-onnx/`)

The exported and quantized ONNX models are already generated in `models/bge-micro-v2-onnx/`:

| Variant | File | Size | Quantization Method | Default in `bsh` |
| --- | --- | ---: | --- | --- |
| FP32 ONNX | `bsh-bge-micro-v2-fp32.onnx` | 65.83 MB | Full 32-bit float baseline | — |
| INT8 ONNX | `bsh-bge-micro-v2-int8.onnx` | 16.58 MB | Dynamic `QUInt8` (`quantize_dynamic`) | **Yes** (`default_onnx`) |
| INT4 ONNX | `bsh-bge-micro-v2-int4.onnx` | 10.38 MB | 4-bit weight-only (`MatMul` + `Gather`, `block_size=32`) | `--onnx-file bsh-bge-micro-v2-int4.onnx` |

`bsh_model_meta.json` records `pooling_mode: "mean"`, `default_onnx: "bsh-bge-micro-v2-int8.onnx"`, and all available variants so `bsh` picks the quantized INT8 model automatically.

## Measured CPU Benchmarks

Evaluated on an `Intel Core i5 (2.4 GHz x86_64 CPU)` (`data/pairs/test.jsonl`, 94 held-out queries over 198 commands; persisted in `models/bge-micro-v2-onnx/eval_results.json`):

| Variant | File | Size | Recall@1 | Recall@5 | Recall@10 | MRR@10 | p50 Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 ONNX | `bsh-bge-micro-v2-fp32.onnx` | 65.83 MB | 0.426 | 0.745 | 0.851 | 0.550 | 1.07 ms |
| INT8 ONNX | `bsh-bge-micro-v2-int8.onnx` | 16.58 MB | 0.436 | 0.723 | 0.872 | 0.562 | 0.61 ms |
| INT4 ONNX | `bsh-bge-micro-v2-int4.onnx` | 10.38 MB | 0.415 | 0.745 | 0.862 | 0.553 | 0.71 ms |

Rust CLI (`bsh bench`) on CPU (`384`-dim vectors):
- **`bsh-bge-micro-v2-int8.onnx` (10,000 vectors):** ONNX embed `p50 = 0.53 ms`, flat AVX2+FMA scan `= 0.756 ms`
- **`bsh-bge-micro-v2-int8.onnx` (50,000 vectors):** ONNX embed `p50 = 0.53 ms`, flat AVX2+FMA scan `= 4.001 ms`
- **`bsh-bge-micro-v2-int4.onnx` (10,000 vectors):** ONNX embed `p50 = 0.68 ms`, flat AVX2+FMA scan `= 0.725 ms`

## 1. Quickstart with the Quantized Models (`bsh` CLI)

If you haven't built the Rust CLI yet:

```bash
cd cli
cargo test
cargo build --release
```

Install the quantized model files into the default XDG model directory (or pass `--model-dir ./models/bge-micro-v2-onnx`):

```bash
mkdir -p ~/.local/share/bsh/model
cp models/bge-micro-v2-onnx/{bsh-bge-micro-v2-int8.onnx,bsh-bge-micro-v2-int4.onnx,tokenizer.json,bsh_model_meta.json} ~/.local/share/bsh/model/

# Index ~/.bash_history into ~/.local/share/bsh/index.bin (uses INT8 by default)
./cli/target/release/bsh index

# Query suggestions (or switch to INT4 with --onnx-file)
./cli/target/release/bsh suggest "find large files" -k 5
./cli/target/release/bsh suggest "find large files" -k 5 --onnx-file bsh-bge-micro-v2-int4.onnx

# Benchmark locally
./cli/target/release/bsh bench --count 10000

# Enable Ctrl+R + PROMPT_COMMAND integration in ~/.bashrc
eval "$(./cli/target/release/bsh init bash)"
```

### Optional Embedded-Model Single Binary

To bundle the quantized INT8 weights directly inside the `bsh` binary via `include_bytes!()`:

```bash
mkdir -p cli/embedded_model
cp models/bge-micro-v2-onnx/bsh-bge-micro-v2-int8.onnx cli/embedded_model/bsh-bge-micro-v2-int8.onnx
cp models/bge-micro-v2-onnx/tokenizer.json cli/embedded_model/
cp models/bge-micro-v2-onnx/bsh_model_meta.json cli/embedded_model/
cd cli && cargo build --release --features embed-model
```

## 2. Re-Training & Re-Quantizing from Scratch (`pipeline/`)

Run the Python pipeline if you want to fine-tune on your own scrubbed `.bash_history` and regenerate the quantized ONNX files:

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install --upgrade-strategy only-if-needed --extra-index-url https://download.pytorch.org/whl/cpu -r pipeline/requirements.txt

# 1) Build sanitized (prefix, next_cmd, intent) pairs
.venv/bin/python -m pipeline.build_pairs --out-dir data/pairs
# Or include your local history (scrubbed via pipeline/sanitize.py):
# .venv/bin/python -m pipeline.build_pairs --history ~/.bash_history --out-dir data/pairs

# 2) Fine-tune TaylorAI/bge-micro-v2
.venv/bin/python -m pipeline.train --base-model TaylorAI/bge-micro-v2 --data-dir data/pairs --output-dir models/bge-micro-v2-bash --epochs 4

# 3) Export & quantize to FP32, INT8, and INT4 ONNX
.venv/bin/python -m pipeline.export_onnx --model-dir models/bge-micro-v2-bash --onnx-dir models/bge-micro-v2-onnx --model-name bge-micro-v2

# 4) Evaluate FP32 / INT8 / INT4 on test.jsonl
.venv/bin/python -m pipeline.evaluate --onnx-dir models/bge-micro-v2-onnx --data-dir data/pairs

# 5) Run tests
.venv/bin/pytest -v
```

## 3. Hugging Face Release

```bash
# Dry run (stages models/bge-micro-v2-bash-release/ without uploading)
./scripts/hf_upload.sh ovebepari/bge-micro-v2-bash --dry-run

# Authenticate (if needed), create repo, and upload
./scripts/hf_upload.sh ovebepari/bge-micro-v2-bash
```
