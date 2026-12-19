# Inside `bsh`: From a General English Embedding Model to a Sub-Millisecond Shell Command Retriever

> A self-contained technical guide for anyone getting started with Linear Algebra, Deep Learning, and Transformers—tracing every step from raw `.bash_history` text to `MultipleNegativesRankingLoss` fine-tuning, INT8/INT4 ONNX quantization, and AVX2 SIMD search in Rust.

---

## 1. The Core Idea: Retrieval vs. Generation

When you press `Ctrl+R` or type a partial command in your terminal, there are two fundamentally different ways an AI model can help you:

1. **Generative Autocomplete (Decoder LLM):** Predict the next token one word/subword at a time (e.g., `SmolLM2-135M`). It can invent flag combinations you have never typed, but generating 10 tokens takes ~300–1,500 ms on a laptop CPU.
2. **Semantic Retrieval (Embedding Bi-Encoder — what this repo builds):** Pre-index every command you have run as a mathematical vector, convert your current query into a vector in **<1 ms**, and find the closest matching commands in **<1 ms** using vector math.

Wait—does that mean we are *not* turning an English model into a "next-token generator"?

**Correct.** We are **not** teaching the model to write bash scripts character-by-character. Instead, we are teaching it to **map both English intents and partial/previous shell commands into the same geometric neighborhood as the full target bash commands**.

---

## 2. The Minimal Linear Algebra You Need

Everything in this repository boils down to three linear algebra operations:

### 2.1 Vectors as "Points of Meaning"
A vector in $\mathbb{R}^{384}$ is simply an array of 384 floating-point numbers:

$$v = [v_1, v_2, \dots, v_{384}]$$

Think of those 384 coordinates as 384 learned, abstract features (some roughly capture "git workflow", some capture "file size / disk inspection", some capture "networking / ports", etc.).

### 2.2 Dot Product, Norms, and Cosine Similarity
Given a query vector $q \in \mathbb{R}^{384}$ and a command vector $c \in \mathbb{R}^{384}$:

- **Dot product:**
  $$q \cdot c = \sum_{i=1}^{384} q_i c_i$$

- **Euclidean ($L_2$) norm (length):**
  $$\|v\|_2 = \sqrt{\sum_{i=1}^{384} v_i^2}$$

- **Cosine similarity** measures the angle $\theta$ between two vectors (ignoring their lengths):
  $$\cos(\theta) = \frac{q \cdot c}{\|q\|_2 \|c\|_2} \in [-1, 1]$$

- **$L_2$ Normalization Trick:** If we divide every vector by its own length once ($\hat{v} = v / \|v\|_2$), then $\|\hat{q}\|_2 = \|\hat{c}\|_2 = 1$, and cosine similarity simplifies to a plain dot product:
  $$\cos(\theta) = \hat{q} \cdot \hat{c}$$

That single algebraic simplification is why [cli/src/index.rs](file:///home/ovebepari/Codes-AI/bash-model/cli/src/index.rs) can score **10,000 commands in `0.756 ms`** using `dot_f32`: no square roots, no divisions—just multiply-and-add (`AVX2+FMA`).

### 2.3 Matrices Inside Neural Networks
Inside the Transformer, every layer is mostly matrix multiplications $Y = XW + b$:
- $X \in \mathbb{R}^{L \times 384}$: $L$ tokens, each represented by a 384-dim vector.
- $W \in \mathbb{R}^{384 \times D}$: learned weight matrix transforming every token vector simultaneously.

---

## 3. Transformers vs. Sentence Transformers

Beginners often ask: *"Why can't I just use standard BERT directly, or GPT?"*

| Architecture | Attention Direction | Output Shape | Typical Job | Why / Why Not Here |
| --- | --- | --- | --- | --- |
| **Decoder-only LLM** (GPT, Llama) | Causal (left-to-right only) | Next-token probabilities | Text generation | Too slow per token on CPU; overkill when your target commands are mostly in history |
| **Encoder-only** (BERT) | Bidirectional (sees full input) | One vector **per token**: `(B, L, 384)` | Token classification / Masked LM | Raw BERT outputs $L$ token vectors, not one fixed vector for the whole command; its raw `[CLS]` or average vectors are not trained to align by cosine similarity |
| **Cross-Encoder** | Bidirectional across `[query; command]` pair | Single scalar score | Reranking top 20–50 items | Must run the neural network **once per candidate** ($50{,}000$ runs for $50{,}000$ commands = minutes!) |
| **Sentence Transformer (Bi-Encoder)** | Bidirectional, run **independently** on query and command | **One normalized vector** per text: `(B, 384)` | Fast semantic retrieval | Commands are embedded **once** at index time; search is just dot products |

### How `TaylorAI/bge-micro-v2` Turns Token Vectors into One Sentence Vector
Our base model (`TaylorAI/bge-micro-v2`, inspected in [models/bge-micro-v2-onnx/config.json](file:///home/ovebepari/Codes-AI/bash-model/models/bge-micro-v2-onnx/config.json) and `1_Pooling/config.json`) is a **Sentence Transformer** built from two modules:

1. **Transformer (`BertModel`)**: takes $L$ token IDs and outputs `last_hidden_state` of shape `(batch_size, L, 384)`.
2. **Mean Pooling + $L_2$ Normalization**: averages the 384-dim vectors across all *non-padding* tokens (using `attention_mask`), then divides by the $L_2$ norm:

$$\text{pooled} = \frac{\sum_{t=1}^{L} m_t \cdot h_t}{\sum_{t=1}^{L} m_t}, \qquad \hat{e} = \frac{\text{pooled}}{\|\text{pooled}\|_2}$$

*(Note: some BGE models use `[CLS]` token pooling instead of mean pooling; reading `1_Pooling/config.json` confirmed `TaylorAI/bge-micro-v2` uses `pooling_mode_mean_tokens: true`. Both [export_onnx.py](file:///home/ovebepari/Codes-AI/bash-model/pipeline/export_onnx.py) and [embedder.rs](file:///home/ovebepari/Codes-AI/bash-model/cli/src/embedder.rs) record and read `bsh_model_meta.json` so Python and Rust always match.)*

---

## 4. In What Condition Does the Base Model Exist Before Fine-Tuning?

Before we touch a single weight, `TaylorAI/bge-micro-v2` already has **17,389,824 parameters** (`~17.4M`):

- **Embedding Layer:** **11,918,592 parameters (68.5% of the entire model!)**
  - WordPiece token table: `30,522` subword tokens $\times$ `384` dims = `11,720,448` params
  - Position embeddings (`512 × 384`) + token-type embeddings (`2 × 384`) + LayerNorm
- **3 Transformer Encoder Layers:** **5,471,232 parameters (31.5%)**
  - `num_hidden_layers = 3`
  - `num_attention_heads = 12` (each head operates in $384 / 12 = 32$ dimensions)
  - Feed-forward intermediate size = `1536` (`4 × 384`) with `GELU` activation

### What the Base Model Already Knows vs. What It Lacks
`TaylorAI/bge-micro-v2` was pre-trained on general English text and distilled into an English sentence-embedding space. On our held-out bash test set (`94` queries over `198` commands), the **un-tuned base model** already scores:
- `Recall@1 = 0.415`, `Recall@5 = 0.734`, `Recall@10 = 0.862`, `MRR@10 = 0.544`

Why is it already decent?
1. **Shared subwords:** `"docker compose"` and `"docker compose up -d"` share the WordPiece tokens `docker` and `compose`.
2. **General English overlap:** `"find large files"` shares `"find"` with `"find / -type f -size +100M 2>/dev/null"`.

And **where does a pure English model fail** on shell history?
1. **Zero-lexical-overlap Linux jargon:** An English model does not inherently know that `"open tcp sockets"` $\leftrightarrow$ `"ss -tulpn"` or `"check listening ports"` $\leftrightarrow$ `"lsof -i :8080"`.
2. **Workflow causality (next-command transitions):** In general English, `"git add -p"` and `"git commit -m ..."` describe *different* actions, so an English similarity model may keep them apart or cluster `"git add -p"` with other `add` commands instead of the *next step* (`git commit`).
3. **CLI flag & symbol sensitivity:** WordPiece splits `-tulpn` or `x86_64-unknown-linux-musl` into awkward fragments (`-`, `tu`, `##lp`, `##n`) whose English meanings are noisy until fine-tuned on shell pairs.

**Goal of fine-tuning:** Gently reshape the embedding space so that:
- `(command_prefix, full_command)` pairs pull closer together,
- `(previous_command, next_command)` workflow pairs pull closer together, and
- `(English_intent, bash_command)` pairs pull closer together,
while pushing unrelated commands apart.

---

## 5. How This Repository Works End-to-End

```mermaid
flowchart LR
    A["Raw .bash_history / sample_corpus.py"] --> B["pipeline/sanitize.py (scrub secrets & PII)"]
    B --> C["pipeline/build_pairs.py (prefix, next_cmd, intent splits)"]
    C --> D["pipeline/train.py (MNRL fine-tuning of bge-micro-v2)"]
    D --> E["pipeline/export_onnx.py (FP32, INT8, INT4 ONNX)"]
    E --> F["pipeline/evaluate.py (Recall@K, MRR@10, p50 ms)"]
    E --> G["cli/ (Rust bsh binary: ort + AVX2 index + hybrid ranker)"]
```

1. **Sanitization ([sanitize.py](file:///home/ovebepari/Codes-AI/bash-model/pipeline/sanitize.py)):** Strips `#epoch` timestamps and comments, normalizes whitespace, drops PEM private keys, and redacts API keys, JWTs, bearer tokens, URL passwords, private IPv4 ranges (`10.x`, `192.168.x`, `172.16-31.x`), internal hostnames, local `/home/<user>` paths, and high-entropy secrets *before* any training data is created.
2. **Pair Construction ([build_pairs.py](file:///home/ovebepari/Codes-AI/bash-model/pipeline/build_pairs.py)):** Builds three pair types from [sample_corpus.py](file:///home/ovebepari/Codes-AI/bash-model/pipeline/sample_corpus.py) (and optionally your `--history`):
   - `prefix`: `"docker compose"` $\rightarrow$ `"docker compose logs -f web"`
   - `next_cmd`: `"git add -p"` $\rightarrow$ `"git commit -m ..."`
   - `intent`: `"find large files"` $\rightarrow$ `"du -ah . | sort -rh | head -n 20"`
   Then splits them using **group-by-positive stratification** (`split_pairs`): if `"du -ah . | sort -rh | head -n 20"` is in `test.jsonl`, *none* of its pairs appear in `train.jsonl` or `val.jsonl`. This prevents data leakage so evaluation tests real generalization.
3. **Training ([train.py](file:///home/ovebepari/Codes-AI/bash-model/pipeline/train.py)):** Fine-tunes `TaylorAI/bge-micro-v2` and saves `models/bge-micro-v2-bash/`.
4. **ONNX Export & Quantization ([export_onnx.py](file:///home/ovebepari/Codes-AI/bash-model/pipeline/export_onnx.py)):** Exports FP32 (`bsh-bge-micro-v2-fp32.onnx`), INT8 (`bsh-bge-micro-v2-int8.onnx`), and INT4 (`bsh-bge-micro-v2-int4.onnx`).
5. **Rust Single-Binary CLI (`cli/`):** Embeds commands into a memory-mapped `BSHIDX01` index (`index.bin`) and serves `bsh suggest` / `Ctrl+R` completions with hybrid semantic + fuzzy + frecency scoring.

---

## 6. How Training & Fine-Tuning Actually Happen

### 6.1 The Loss Function: `MultipleNegativesRankingLoss` (MNRL)
Notice `train.jsonl` has only `(anchor, positive)` pairs—we did **not** manually annotate negative examples. How does the model learn what *not* to match?

Suppose a mini-batch has $B = 32$ pairs: $(a_1, p_1), (a_2, p_2), \dots, (a_{32}, p_{32})$.
1. Pass all 32 anchors through the model $\rightarrow$ normalized vectors $u_1, \dots, u_{32} \in \mathbb{R}^{384}$.
2. Pass all 32 positives through the **same** model $\rightarrow$ normalized vectors $v_1, \dots, v_{32} \in \mathbb{R}^{384}$.
3. Compute the $32 \times 32$ matrix of pairwise cosine similarities, multiplied by a temperature scale $\tau = 20$:

$$S = \tau \cdot U V^\top \in \mathbb{R}^{32 \times 32}, \qquad S_{ij} = 20 \cdot (u_i \cdot v_j)$$

4. For row $i$, the **true class is column $i$** (diagonal entry $S_{ii}$), and all 31 other positives $p_j$ ($j \neq i$) act as **in-batch negatives**!
5. Apply standard Cross-Entropy Loss over each row:

$$\mathcal{L}_i = -\log \frac{\exp(S_{ii})}{\sum_{j=1}^{32} \exp(S_{ij})}, \qquad \mathcal{L} = \frac{1}{B}\sum_{i=1}^{B} \mathcal{L}_i$$

**Intuition:** Decreasing $\mathcal{L}_i$ forces $u_i \cdot v_i$ (e.g., `"find large files"` and `"du -ah . | sort -rh | head -n 20"`) toward $+1$, while pushing $u_i \cdot v_j$ (31 unrelated commands in the batch) down!

### 6.2 Inside a Single Training Step
In each step of [train.py](file:///home/ovebepari/Codes-AI/bash-model/pipeline/train.py):
1. **Batch & Tokenize:** Take 32 `(anchor, positive)` pairs, WordPiece-tokenize up to `max_seq_length=128`, pad to the longest item in the batch.
2. **Forward Pass:** Run `BertModel` + mean pooling + $L_2$ norm on anchors and positives, compute $32 \times 32$ similarity matrix and MNRL loss $\mathcal{L}$.
3. **Backward Pass (Backpropagation):** PyTorch computes gradients $\nabla_\theta \mathcal{L} = \frac{\partial \mathcal{L}}{\partial \theta}$ via the chain rule across all 17.4M parameters (both the 3 attention/FFN layers *and* the WordPiece embedding table, so shell tokens like `kubectl` or `tulpn` actually move!).
4. **Optimizer Update (`AdamW`):** Updates weights $\theta \leftarrow \theta - \eta \cdot \text{AdamW}(\nabla_\theta \mathcal{L})$ using `lr = 3e-5` with `warmup_ratio = 0.1` (linearly ramps LR up for the first ~10% of steps so large initial gradients don't wreck pre-trained English knowledge, then linearly decays LR toward 0).

### 6.3 What Happens Across Every Epoch
With `489` training pairs and `batch_size = 32`, one epoch = $\lceil 489 / 32 \rceil = 16$ optimizer steps (`4 epochs = 64 total steps`).

Inside **each epoch**:
1. **Reshuffle:** `SentenceTransformerTrainer` shuffles `train.jsonl` with a new random permutation. Reshuffling matters for MNRL because every anchor gets paired against a **fresh set of 31 in-batch negatives** each epoch!
2. **16 Gradient Steps:** Loss drops steadily as the model aligns bash prefixes, workflow transitions, and intents (`loss: 1.376` at epoch 0.62 $\rightarrow$ `1.031` at epoch 3.75 in our observed CPU run).
3. **End-of-Epoch Validation (`eval_strategy="epoch"`):**
   - `InformationRetrievalEvaluator` embeds all `62` validation queries and the `198`-command corpus, ranks all `198` candidates per query by cosine similarity, and computes `Recall@1`, `Recall@5`, `Recall@10`, and `MRR@10`.
   - Observed validation progression across the 4 epochs:
     - **Epoch 1:** `Recall@5 = 0.661`, `MRR@10 = 0.568`
     - **Epoch 3:** `Recall@5 = 0.710`, `MRR@10 = 0.571`
     - **Epoch 4:** `Recall@5 = 0.726`, `MRR@10 = 0.573`
4. **Best-Checkpoint Selection (`load_best_model_at_end=True`):** Saves the checkpoint with the highest `eval_val-ir_cosine_recall@5` and writes the final weights to `models/bge-micro-v2-bash/`.

---

## 7. Quantization: Shrinking from 65.83 MB to 16.58 MB (INT8) and 10.38 MB (INT4)

Once trained in PyTorch (`float32`), [export_onnx.py](file:///home/ovebepari/Codes-AI/bash-model/pipeline/export_onnx.py) traces the model into a static ONNX graph (removing PyTorch/Python overhead) and produces three variants:

| Variant | Artifact | Size | Recall@1 | Recall@5 | Recall@10 | MRR@10 | CPU p50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base (un-tuned) FP32** | HF cache `model.onnx` | 65.83 MB | 0.415 | 0.734 | 0.862 | 0.544 | 0.99 ms |
| **Fine-tuned FP32** | `bsh-bge-micro-v2-fp32.onnx` | 65.83 MB | 0.426 | 0.745 | 0.851 | 0.550 | 1.07 ms |
| **Fine-tuned INT8** | `bsh-bge-micro-v2-int8.onnx` | **16.58 MB** | **0.436** | 0.723 | **0.872** | **0.562** | **0.61 ms** |
| **Fine-tuned INT4** | `bsh-bge-micro-v2-int4.onnx` | **10.38 MB** | 0.415 | **0.745** | 0.862 | 0.553 | 0.71 ms |

### How INT8 and INT4 Work
- **INT8 (`quantize_dynamic` with `QuantType.QUInt8`):** Each 32-bit float (`4 bytes`) is mapped linearly to an 8-bit integer (`1 byte`) plus a per-tensor/channel scale factor: $W \approx s \cdot (W_{\text{int8}} - z)$. At runtime, activations are quantized on the fly and CPUs execute fast integer `VNNI`/`AVX2` multiply-adds—shrinking the model **~4×** (`65.83 MB` $\rightarrow$ `16.58 MB`) and speeding inference from `1.07 ms` down to **`0.61 ms`**.
- **INT4 (`MatMulNBitsQuantizer`, `block_size=32`, symmetric):** Groups every 32 consecutive weights into a block with one shared scale factor and packs two 4-bit weights per byte.
  - **Key Insight from Our Repo:** Quantizing *only* `MatMul` layers only shrank `bge-micro-v2` to `48.74 MB`—why? Because **68.5% of parameters** (`11.92M / 17.39M`) sit in the `Gather` WordPiece embedding lookup table (`30,522 × 384`), not `MatMul`! Enabling `op_types_to_quantize=("MatMul", "Gather")` quantized the embedding table to 4-bit as well, dropping the file to **`10.38 MB`** (>6× compression) with zero loss in `Recall@5` (`0.745`).

---

## 8. Inside the Rust CLI (`cli/`): How Search Runs in Under 2 ms

When you run `bsh suggest "<query>"` ([cli/src/main.rs](file:///home/ovebepari/Codes-AI/bash-model/cli/src/main.rs)):

1. **Zero-Copy Index Load ([index.rs](file:///home/ovebepari/Codes-AI/bash-model/cli/src/index.rs)):** Memory-maps `index.bin` (`BSHIDX01` format: 64-byte aligned contiguous `f32` vector slab followed by command strings, frequency, and last-seen Unix timestamps).
2. **Query Embedding ([embedder.rs](file:///home/ovebepari/Codes-AI/bash-model/cli/src/embedder.rs)):** Tokenizes the query with `tokenizers` and runs `bsh-bge-micro-v2-int8.onnx` via statically linked ONNX Runtime (`ort`), taking **`0.53 ms` p50** on CPU.
3. **AVX2+FMA Vector Scan ([index.rs](file:///home/ovebepari/Codes-AI/bash-model/cli/src/index.rs)):** Computes the cosine dot product against every indexed command using runtime-detected `AVX2+FMA` intrinsics (`_mm256_fmadd_ps`, processing 8 floats per instruction): **`0.756 ms` for 10,000 commands** (`4.001 ms` for 50,000).
4. **Hybrid Reranking ([ranker.rs](file:///home/ovebepari/Codes-AI/bash-model/cli/src/ranker.rs)):** Why not use cosine similarity alone? Because embeddings can blur exact flags (`-n 20` vs `-n 100`) or ignore what you ran 5 minutes ago. So `rank_candidates` combines three signals:

$$\text{score} = 0.55 \cdot \text{semantic} + 0.35 \cdot \text{lexical} + 0.10 \cdot \text{frecency}$$

- `semantic`: clamped cosine similarity $\max(0, \hat{q} \cdot \hat{c})$.
- `lexical`: `1.0` for exact match, `0.92` for exact prefix, `0.72` for substring, or normalized `nucleo-matcher` fuzzy score up to `0.65`.
- `frecency`: $0.65 \cdot e^{-\text{age\_days}/30} + 0.35 \cdot \min(1, \ln(1 + \text{freq}) / 5)$.

---

## 9. Questions That Commonly Arise

### Q1: Why wasn't the base-to-tuned jump huge (+1–2% on test) in our first run?
Two reasons visible directly in our setup:
1. Our synthetic corpus had only **489 training pairs** and **64 total gradient steps** (`4 epochs`). That is enough to nudge the space without overfitting, while real history datasets in `task.md` are **50k–100k pairs**.
2. `build_pairs.py` enforces a **strict zero-overlap split** (`train_pos`, `val_pos`, and `test_pos` are disjoint): the model never saw *any* of the `94` test target commands during training! With larger real `.bash_history` + LLM-synthesized `(intent, command)` pairs, gains on unseen workflow/jargon queries grow much larger.

### Q2: Why did INT8 (`0.562` MRR@10) score slightly *higher* than FP32 (`0.550`)?
On a 94-query test set, 1 or 2 rank swaps shift MRR@10 by `~0.01`. Small quantization noise can break ties differently or act as mild regularization—it does not mean INT8 is universally "smarter" than FP32, just that precision loss from FP32 $\rightarrow$ INT8 on this model is essentially negligible.

### Q3: Why was INT4 (`0.71 ms`) slightly slower than INT8 (`0.61 ms`) even though INT4 is smaller?
CPUs have native hardware instructions (`AVX2` / `AVX-512 VNNI`) for fast 8-bit integer matrix multiplication (`INT8`), whereas 4-bit weight-only (`INT4`) must unpack 4-bit nibbles and dequantize per 32-element block on the fly before multiplying.
- **Pick INT8 (`16.58 MB`)** for fastest CPU latency (`0.61 ms`).
- **Pick INT4 (`10.38 MB`)** when binary/download size or RAM footprint matters most.

### Q4: Why fine-tune all 17.4M parameters instead of freezing the model or using LoRA?
LoRA and freezing exist to save GPU VRAM when fine-tuning 7B+ parameter models. At `17.4M` parameters (`66 MB`), full fine-tuning takes **21 seconds on a laptop CPU** and lets the WordPiece embedding table directly adapt subwords that rarely appear together in English (`tulpn`, `lsof`, `kubectl`, `musl`).

### Q5: Can `bsh` suggest a command I have *never* typed before?
Only if that command is in `index.bin` (for example, if you pre-seed `index.bin` with a curated cheat-sheet or `data/pairs/commands.txt`). Because `bsh` is a **retriever**, it never hallucinates invalid flags—it returns real, executable commands from your index.

### Q6: What if `10.38 MB` or `0.6 ms` is still too large/slow?
As noted in [task.md](file:///home/ovebepari/Codes-AI/bash-model/task.md), the next step down in size/latency is distilling the fine-tuned `bge-micro-v2` into a **Model2Vec** static embedding table (removing the 3 transformer layers at inference time so inference is just token lookup + averaging in `<1 ms` with no ONNX Runtime dependency).
