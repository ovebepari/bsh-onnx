"""Verify ONNX FP32/INT8/INT4 inference parity and vector normalization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pipeline.evaluate import OnnxEmbedder, discover_variants, load_pooling_mode

ONNX_DIR = Path("models/bge-micro-v2-onnx")


def test_fp32_int8_int4_cosine_parity() -> None:
    variants = dict(discover_variants(ONNX_DIR))
    fp32_path = variants.get("FP32")
    if not fp32_path or not fp32_path.exists():
        pytest.skip("ONNX models not exported yet")

    pooling = load_pooling_mode(ONNX_DIR)
    sample_texts = [
        "git status",
        "du -ah . | sort -rh | head -n 20",
        "find large files",
        "docker compose up -d",
    ]
    fp32 = OnnxEmbedder(fp32_path, ONNX_DIR, pooling_mode=pooling)
    e_fp32 = fp32.encode(sample_texts)
    assert e_fp32.shape[0] == len(sample_texts)
    norms = np.linalg.norm(e_fp32, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    int8_path = variants.get("INT8")
    if int8_path and int8_path.exists():
        e_int8 = OnnxEmbedder(int8_path, ONNX_DIR, pooling_mode=pooling).encode(sample_texts)
        cos = np.sum(e_fp32 * e_int8, axis=1)
        assert np.all(cos > 0.90), f"INT8 cosine drift too large: {cos}"

    int4_path = variants.get("INT4")
    if int4_path and int4_path.exists():
        e_int4 = OnnxEmbedder(int4_path, ONNX_DIR, pooling_mode=pooling).encode(sample_texts)
        cos = np.sum(e_fp32 * e_int4, axis=1)
        assert np.all(cos > 0.85), f"INT4 cosine drift too large: {cos}"
