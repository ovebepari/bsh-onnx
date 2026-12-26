#!/usr/bin/env bash
# Stage and upload the fine-tuned + quantized bge-micro-v2 artifacts to Hugging Face Hub
# using only the `hf` CLI (preserves any existing remote README.md Model Card by default).
#
# Usage:
#   ./scripts/hf_upload.sh ovebepari/bge-micro-v2-bash
#   ./scripts/hf_upload.sh ovebepari/bge-micro-v2-bash --private
#   ./scripts/hf_upload.sh ovebepari/bge-micro-v2-bash --with-card
#   ./scripts/hf_upload.sh ovebepari/bge-micro-v2-bash --dry-run

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HF_BIN="${HF_BIN:-${REPO_ROOT}/.venv/bin/hf}"

if [[ ! -x "${HF_BIN}" ]]; then
    if command -v hf >/dev/null 2>&1; then
        HF_BIN="$(command -v hf)"
    else
        echo "Error: 'hf' CLI not found at ${REPO_ROOT}/.venv/bin/hf or in PATH." >&2
        exit 1
    fi
fi

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <hf-username/repo-name> [--private] [--with-card] [--dry-run]" >&2
    exit 1
fi

REPO_ID="$1"
shift

PRIVATE_FLAG=""
WITH_CARD=0
DRY_RUN=0
for arg in "$@"; do
    case "$arg" in
        --private) PRIVATE_FLAG="--private" ;;
        --with-card) WITH_CARD=1 ;;
        --dry-run) DRY_RUN=1 ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

PT_DIR="${REPO_ROOT}/models/bge-micro-v2-bash"
ONNX_DIR="${REPO_ROOT}/models/bge-micro-v2-onnx"
DATA_DIR="${REPO_ROOT}/data/pairs"
RELEASE_DIR="${REPO_ROOT}/models/bge-micro-v2-bash-release"

if [[ ! -d "${ONNX_DIR}" ]]; then
    echo "Error: ONNX directory not found at ${ONNX_DIR}" >&2
    exit 1
fi

# 1. Assemble a clean, self-contained release folder (excluding trainer checkpoints)
rm -rf "${RELEASE_DIR}"
mkdir -p "${RELEASE_DIR}/onnx"

if [[ -d "${PT_DIR}" ]]; then
    for entry in "${PT_DIR}"/*; do
        name="$(basename "${entry}")"
        if [[ "${name}" == "checkpoints" || "${name}" == "README.md" ]]; then
            continue
        fi
        cp -a "${entry}" "${RELEASE_DIR}/"
    done
fi

cp -a "${ONNX_DIR}"/. "${RELEASE_DIR}/onnx/"
rm -f "${RELEASE_DIR}/onnx/README.md"

if [[ -d "${DATA_DIR}" ]]; then
    mkdir -p "${RELEASE_DIR}/data"
    cp -a "${DATA_DIR}"/. "${RELEASE_DIR}/data/"
fi

cat > "${RELEASE_DIR}/.gitattributes" <<'EOF'
*.7z filter=lfs diff=lfs merge=lfs -text
*.bin filter=lfs diff=lfs merge=lfs -text
*.onnx filter=lfs diff=lfs merge=lfs -text
*.ot filter=lfs diff=lfs merge=lfs -text
*.pt filter=lfs diff=lfs merge=lfs -text
*.pth filter=lfs diff=lfs merge=lfs -text
*.safetensors filter=lfs diff=lfs merge=lfs -text
EOF

EXCLUDE_ARGS=(--exclude "README.md")
if [[ "${WITH_CARD}" -eq 1 ]]; then
    EXCLUDE_ARGS=()
    cat > "${RELEASE_DIR}/README.md" <<EOF
---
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

# ${REPO_ID}

Fine-tuned [\`TaylorAI/bge-micro-v2\`](https://huggingface.co/TaylorAI/bge-micro-v2) (384-dim, mean pooling) for fast CPU-only semantic bash history retrieval, exported to FP32, INT8, and INT4 ONNX for the [\`bsh\`](https://github.com/ovebepari/bsh-onnx) Rust CLI.

## Included Artifacts

- Root: PyTorch / SafeTensors checkpoint (\`model.safetensors\`, \`tokenizer.json\`, \`config.json\`, \`1_Pooling/config.json\`)
- \`onnx/\`:
  - \`bsh-bge-micro-v2-int8.onnx\` (default in \`bsh\`, 16.58 MB)
  - \`bsh-bge-micro-v2-int4.onnx\` (4-bit \`MatMul\` + \`Gather\` weight-only, 10.38 MB)
  - \`bsh-bge-micro-v2-fp32.onnx\` (65.83 MB)
  - \`bsh_model_meta.json\`, \`eval_results.json\`, \`tokenizer.json\`, \`config.json\`
- \`data/\`: Sanitized \`train.jsonl\`, \`val.jsonl\`, \`test.jsonl\`, and \`commands.txt\`

## Benchmarks (CPU, Intel Core i5 2.4 GHz x86_64)

| Variant | Size (MB) | Recall@1 | Recall@5 | Recall@10 | MRR@10 | p50 Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 65.83 | 0.426 | 0.745 | 0.851 | 0.550 | 1.07 |
| INT8 | 16.58 | 0.436 | 0.723 | 0.872 | 0.562 | 0.61 |
| INT4 | 10.38 | 0.415 | 0.745 | 0.862 | 0.553 | 0.71 |

## Install & Usage with \`bsh\` CLI

### 1. Build \`bsh\` and Download the Quantized Model

\`\`\`bash
git clone https://github.com/ovebepari/bsh-onnx.git
cd bsh-onnx/cli && cargo build --release

# Install binary onto PATH (optional)
mkdir -p ~/.local/bin
cp target/release/bsh ~/.local/bin/bsh

# Download the quantized ONNX folder into bsh's default XDG model directory
hf download ${REPO_ID} --include "onnx/*" --local-dir ~/.local/share/bsh/tmp
mkdir -p ~/.local/share/bsh/model
mv ~/.local/share/bsh/tmp/onnx/* ~/.local/share/bsh/model/
rm -rf ~/.local/share/bsh/tmp

# Build your local vector index (~/.local/share/bsh/index.bin) from ~/.bash_history
bsh index
\`\`\`

### 2. Install in \`~/.bashrc\`

Add one of the following lines to \`~/.bashrc\` (and run \`source ~/.bashrc\` to apply immediately):

\`\`\`bash
# If ~/.local/bin is in your PATH:
eval "\$(bsh init bash)"

# Or using the full absolute path to the binary (no PATH edit required):
# eval "\$(/path/to/bsh-onnx/cli/target/release/bsh init bash)"
\`\`\`

\`bsh init bash\` sets up two things:
- **\`PROMPT_COMMAND\` (\`__bsh_record_last\`)**: automatically embeds newly executed commands in the background (detached so bash never prints \`[1]+ Done\` job messages).
- **\`Ctrl+R\` (\`__bsh_history_widget\`)**: binds \`Ctrl+R\` to \`bsh suggest --interactive\`.

### 3. Use with \`Ctrl+R\`

- **Search from scratch:** Press \`Ctrl+R\` on an empty prompt and type either an English intent (e.g., \`find large files\`, \`open tcp sockets\`, \`soft reset commit\`) or a command prefix (\`docker compose\`).
- **Pre-fill from prompt:** Type a partial query on your bash prompt without pressing Enter, then press \`Ctrl+R\`—\`\$READLINE_LINE\` pre-populates the \`bsh>\` search bar.
- **Navigate & select:** Use \`Up\`/\`Down\` (or \`Ctrl+P\`/\`Ctrl+N\`) to highlight a suggestion, press \`Enter\` to place it onto your bash prompt, or \`Esc\`/\`Ctrl+C\` to cancel.
- **CLI mode:** You can also query directly without the TUI:
  \`\`\`bash
  bsh suggest "find large files" -k 5
  bsh suggest "find large files" -k 5 --onnx-file bsh-bge-micro-v2-int4.onnx
  \`\`\`
EOF
fi

echo "Staged release directory: ${RELEASE_DIR}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "Dry run complete. Would run:"
    echo "  ${HF_BIN} repo create ${REPO_ID} --repo-type model --exist-ok ${PRIVATE_FLAG}"
    echo "  ${HF_BIN} upload ${REPO_ID} ${RELEASE_DIR} . --repo-type model ${EXCLUDE_ARGS[*]:-} --commit-message \"Release fine-tuned bge-micro-v2 (FP32, INT8, INT4 ONNX)\""
    exit 0
fi

# 2. Ensure user is authenticated before creating/uploading
if ! "${HF_BIN}" auth whoami >/dev/null 2>&1; then
    echo "Not logged in to Hugging Face. Starting interactive login..."
    "${HF_BIN}" auth login
fi

# 3. Create repo if needed and upload weights/onnx/data (leaving remote README.md untouched unless --with-card)
"${HF_BIN}" repo create "${REPO_ID}" --repo-type model --exist-ok ${PRIVATE_FLAG}
"${HF_BIN}" upload "${REPO_ID}" "${RELEASE_DIR}" . \
    --repo-type model \
    "${EXCLUDE_ARGS[@]}" \
    --commit-message "Release fine-tuned bge-micro-v2 (FP32, INT8, INT4 ONNX)"

echo "Uploaded successfully -> https://huggingface.co/${REPO_ID}"
