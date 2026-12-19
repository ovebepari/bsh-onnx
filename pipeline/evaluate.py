#!/usr/bin/env python3
"""Evaluate retrieval quality (Recall@K, MRR) and CPU latency across FP32/INT8/INT4 ONNX."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer


def discover_variants(onnx_dir: Path) -> list[tuple[str, Path]]:
    """Resolve exported ONNX model variants from `bsh_model_meta.json` or filename patterns."""
    meta = onnx_dir / "bsh_model_meta.json"
    if meta.exists():
        data = json.loads(meta.read_text(encoding="utf-8"))
        variants = data.get("variants")
        if isinstance(variants, dict) and variants:
            return [(label, onnx_dir / fname) for label, fname in variants.items()]

    # Fallback discovery for custom/legacy directories
    found: list[tuple[str, Path]] = []
    for label, pattern in [("FP32", "bsh-*-fp32.onnx"), ("INT8", "bsh-*-int8.onnx"), ("INT4", "bsh-*-int4.onnx")]:
        matches = sorted(onnx_dir.glob(pattern))
        if matches:
            found.append((label, matches[0]))
    if found:
        return found

    return [
        ("FP32", onnx_dir / "model.onnx"),
        ("INT8", onnx_dir / "model_quantized.onnx"),
        ("INT4", onnx_dir / "model_int4.onnx"),
    ]


def load_pooling_mode(onnx_dir: Path) -> str:
    """Read pooling strategy ('mean' or 'cls') matching the SentenceTransformer config."""
    meta = onnx_dir / "bsh_model_meta.json"
    if meta.exists():
        return json.loads(meta.read_text(encoding="utf-8")).get("pooling_mode", "mean")
    pooling_cfg = onnx_dir / "1_Pooling" / "config.json"
    if pooling_cfg.exists():
        cfg = json.loads(pooling_cfg.read_text(encoding="utf-8"))
        if cfg.get("pooling_mode_cls_token"):
            return "cls"
    return "mean"


class OnnxEmbedder:
    """ONNX Runtime CPU embedder mirroring SentenceTransformer pooling and L2 normalization."""

    def __init__(self, model_path: Path, tokenizer_dir: Path, pooling_mode: str = "mean", max_length: int = 128):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self.input_names = {inp.name for inp in self.session.get_inputs()}
        self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        self.pooling_mode = pooling_mode
        self.max_length = max_length

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Tokenize, run ONNX inference, pool non-padding tokens, and L2-normalize."""
        embs: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )
            feed = {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            }
            if "token_type_ids" in self.input_names:
                tti = enc.get("token_type_ids")
                if tti is None:
                    tti = np.zeros_like(feed["input_ids"], dtype=np.int64)
                feed["token_type_ids"] = tti.astype(np.int64)

            # Run Transformer forward pass -> `hidden` has shape (Batch, SeqLen, HiddenDim=384)
            hidden = self.session.run(None, feed)[0]  # (B, L, D)
            if self.pooling_mode == "cls":
                # CLS pooling: take the first special [CLS] token representation at index 0
                pooled = hidden[:, 0, :]
            else:
                # Mean pooling: average only real (non-padding) tokens where attention_mask == 1.
                # Broadcasting mask (B, L, 1) zeroes out [PAD] positions before dividing by token count.
                mask = feed["attention_mask"][..., None].astype(np.float32)
                pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)

            # L2-normalize each vector to unit length (||v||_2 = 1) so cosine similarity
            # between any two embeddings reduces to a fast dot product (q . c).
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            pooled = pooled / np.clip(norms, 1e-12, None)
            embs.append(pooled.astype(np.float32))
        return np.vstack(embs) if embs else np.zeros((0, 384), dtype=np.float32)


def eval_model(
    embedder: OnnxEmbedder,
    queries: list[str],
    positives: list[str],
    corpus: list[str],
    corpus_index: dict[str, int],
) -> dict[str, float]:
    """Compute Recall@{1,5,10}, MRR@10, and single-query CPU latency percentiles."""
    corpus_embs = embedder.encode(corpus, batch_size=64)

    # Encode queries one-by-one (batch_size=1) to measure realistic interactive CLI latency
    latencies_ms: list[float] = []
    query_embs_list: list[np.ndarray] = []
    for q in queries:
        t0 = time.perf_counter()
        qe = embedder.encode([q], batch_size=1)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        query_embs_list.append(qe[0])
    query_embs = np.vstack(query_embs_list)

    # Because both matrices are L2-normalized, matrix multiply gives all Q x C cosine similarities
    sims = query_embs @ corpus_embs.T  # (Q, C)

    r1 = r5 = r10 = 0
    mrr10 = 0.0  # Mean Reciprocal Rank: average of 1/rank when ground-truth is in top 10
    for i, pos in enumerate(positives):
        target_idx = corpus_index[pos]
        # Sort corpus indices from highest cosine similarity to lowest
        ranked = np.argsort(-sims[i])
        rank_pos = int(np.where(ranked == target_idx)[0][0]) + 1  # 1-indexed rank
        if rank_pos <= 1:
            r1 += 1
        if rank_pos <= 5:
            r5 += 1
        if rank_pos <= 10:
            r10 += 1
            mrr10 += 1.0 / rank_pos

    n = len(queries)
    return {
        "recall@1": r1 / n,
        "recall@5": r5 / n,
        "recall@10": r10 / n,
        "mrr@10": mrr10 / n,
        "latency_mean_ms": float(np.mean(latencies_ms)),
        "latency_p50_ms": float(np.percentile(latencies_ms, 50)),
        "latency_p95_ms": float(np.percentile(latencies_ms, 95)),
    }


def main() -> None:
    """Evaluate all discovered ONNX precisions and persist metrics to `eval_results.json`."""
    parser = argparse.ArgumentParser(description="Benchmark ONNX models on test.jsonl.")
    parser.add_argument("--onnx-dir", type=Path, default=Path("models/bge-micro-v2-onnx"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/pairs"))
    parser.add_argument("--split", type=str, default="test.jsonl")
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in (args.data_dir / args.split).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    commands_file = args.data_dir / "commands.txt"
    if commands_file.exists():
        corpus = [l.strip() for l in commands_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        corpus = sorted({r["positive"] for r in rows})
    corpus_index = {c: idx for idx, c in enumerate(corpus)}
    for r in rows:
        if r["positive"] not in corpus_index:
            corpus_index[r["positive"]] = len(corpus)
            corpus.append(r["positive"])

    queries = [r["anchor"] for r in rows]
    positives = [r["positive"] for r in rows]
    pooling_mode = load_pooling_mode(args.onnx_dir)

    candidates = discover_variants(args.onnx_dir)

    results = {}
    for label, path in candidates:
        if not path.exists():
            continue
        emb = OnnxEmbedder(path, args.onnx_dir, pooling_mode=pooling_mode)
        metrics = eval_model(emb, queries, positives, corpus, corpus_index)
        metrics["size_mb"] = round(path.stat().st_size / (1024 * 1024), 2)
        results[label] = metrics
        print(
            f"[{label}] size={metrics['size_mb']:.2f}MB | "
            f"R@1={metrics['recall@1']:.3f} R@5={metrics['recall@5']:.3f} "
            f"R@10={metrics['recall@10']:.3f} MRR@10={metrics['mrr@10']:.3f} | "
            f"p50={metrics['latency_p50_ms']:.2f}ms p95={metrics['latency_p95_ms']:.2f}ms"
        )

    (args.onnx_dir / "eval_results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
