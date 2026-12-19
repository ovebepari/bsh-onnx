#!/usr/bin/env python3
"""Export fine-tuned bge-micro-v2 to ONNX and quantize (INT8 and optional INT4)."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic
from optimum.onnxruntime import ORTModelForFeatureExtraction
from transformers import AutoTokenizer


def detect_pooling_mode(model_dir: Path) -> str:
    """Read SentenceTransformer pooling config (cls vs mean)."""
    pooling_cfg = model_dir / "1_Pooling" / "config.json"
    if pooling_cfg.exists():
        cfg = json.loads(pooling_cfg.read_text(encoding="utf-8"))
        if cfg.get("pooling_mode_cls_token"):
            return "cls"
        if cfg.get("pooling_mode_mean_tokens"):
            return "mean"
    return "mean"


def sanitize_slug(name: str) -> str:
    """Normalize a model name/HF repo ID into a clean filename slug."""
    slug = name.strip().split("/")[-1].lower()
    slug = re.sub(r"[^a-z0-9._-]+", "-", slug).strip("-")
    if slug.endswith("-bash"):
        slug = slug[: -len("-bash")]
    return slug or "model"


def export_fp32_onnx(model_dir: str, onnx_dir: Path, fp32_filename: str) -> Path:
    """Trace the transformer to FP32 ONNX via Optimum and rename to `fp32_filename`.

    Optimum exports the core Transformer (`input_ids`, `attention_mask`, `token_type_ids`
    -> `last_hidden_state` of shape (B, L, 384)). Mean/CLS pooling and L2 normalization
    are performed consistently in both `evaluate.py` and Rust's `embedder.rs`.
    """
    onnx_dir.mkdir(parents=True, exist_ok=True)
    # export=True runs torch.onnx tracing on the saved SentenceTransformer weights
    ort_model = ORTModelForFeatureExtraction.from_pretrained(model_dir, export=True)
    ort_model.save_pretrained(onnx_dir)
    # Save WordPiece vocab + tokenizer.json so Rust `tokenizers` crate matches Python exactly
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    tokenizer.save_pretrained(onnx_dir)

    raw_fp32 = onnx_dir / "model.onnx"
    target_fp32 = onnx_dir / fp32_filename
    if raw_fp32.exists():
        if raw_fp32 != target_fp32:
            raw_fp32.replace(target_fp32)
    elif not target_fp32.exists():
        raise FileNotFoundError(f"Expected exported ONNX model at {raw_fp32}")
    return target_fp32


def quantize_int8(fp32_path: Path, int8_path: Path) -> Path:
    """Apply dynamic INT8 weight quantization (QUInt8) for fast x86/ARM CPU inference.

    Weights are converted statically from float32 (4 bytes) to uint8 (1 byte) + scale/zero-point,
    while activations are quantized dynamically at runtime for integer MatMul/VNNI instructions.
    """
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        # Force FLOAT tensor type fallback when shape inference lacks explicit types
        extra_options={"DefaultTensorType": 1},  # onnx.TensorProto.FLOAT
    )
    return int8_path


def try_quantize_int4(fp32_path: Path, int4_path: Path) -> Path | None:
    """Attempt 4-bit weight-only quantization if supported by installed onnxruntime."""
    import onnx

    quantizer_cls = None
    config_cls = None
    try:
        from onnxruntime.quantization.matmul_nbits_quantizer import (
            DefaultWeightOnlyQuantConfig,
            MatMulNBitsQuantizer,
        )

        quantizer_cls = MatMulNBitsQuantizer
        config_cls = DefaultWeightOnlyQuantConfig
    except Exception:
        try:
            from onnxruntime.quantization.matmul_4bits_quantizer import (
                DefaultWeightOnlyQuantConfig,
                MatMul4BitsQuantizer,
            )

            quantizer_cls = MatMul4BitsQuantizer
            config_cls = DefaultWeightOnlyQuantConfig
        except Exception as exc:
            print(f"INT4 quantizer unavailable ({exc}); skipping INT4 export.")
            return None

    try:
        model = onnx.load(str(fp32_path))
        # Pack weights into 4-bit blocks (block_size=32 shares one scale factor per 32 weights).
        # Include Gather alongside MatMul because ~68.5% of bge-micro-v2 params (11.9M / 17.4M)
        # reside in the WordPiece token embedding table rather than MatMul weights.
        config = config_cls(
            block_size=32,
            is_symmetric=True,
            accuracy_level=4,
            op_types_to_quantize=("MatMul", "Gather"),
        )
        quant = quantizer_cls(model, algo_config=config)
        quant.process()
        quant.model.save_model_to_file(str(int4_path), use_external_data_format=False)
        return int4_path
    except Exception as exc:
        print(f"INT4 quantization failed ({exc}); skipping INT4 export.")
        return None


def main() -> None:
    """Export FP32, INT8, and optional INT4 ONNX artifacts and write `bsh_model_meta.json`."""
    parser = argparse.ArgumentParser(description="Export & quantize bge-micro-v2 to ONNX.")
    parser.add_argument(
        "--model-dir",
        type=str,
        default="models/bge-micro-v2-bash",
        help="Path or HF model ID of fine-tuned or base bge-micro-v2.",
    )
    parser.add_argument("--onnx-dir", type=Path, default=Path("models/bge-micro-v2-onnx"))
    parser.add_argument(
        "--model-name",
        type=str,
        default="bge-micro-v2",
        help="Model slug used in output ONNX filenames (bsh-<model-name>-<precision>.onnx).",
    )
    parser.add_argument("--skip-int4", action="store_true")
    args = parser.parse_args()

    slug = sanitize_slug(args.model_name)
    fp32_name = f"bsh-{slug}-fp32.onnx"
    int8_name = f"bsh-{slug}-int8.onnx"
    int4_name = f"bsh-{slug}-int4.onnx"

    # Remove stale legacy filenames if re-exporting into an existing directory
    for stale in ("model.onnx", "model_quantized.onnx", "model_int4.onnx"):
        stale_path = args.onnx_dir / stale
        if stale_path.exists():
            stale_path.unlink()

    fp32_path = export_fp32_onnx(args.model_dir, args.onnx_dir, fp32_name)
    int8_path = quantize_int8(fp32_path, args.onnx_dir / int8_name)

    int4_path = None
    if not args.skip_int4:
        int4_path = try_quantize_int4(fp32_path, args.onnx_dir / int4_name)

    # Persist pooling & variant metadata so Rust CLI and evaluator resolve names automatically
    model_path_obj = Path(args.model_dir)
    pooling_mode = detect_pooling_mode(model_path_obj) if model_path_obj.exists() else "mean"
    variants: dict[str, str] = {"FP32": fp32_name, "INT8": int8_name}
    if int4_path and int4_path.exists():
        variants["INT4"] = int4_name

    bsh_meta = {
        "pooling_mode": pooling_mode,
        "normalize_embeddings": True,
        "base_model": str(args.model_dir),
        "default_onnx": int8_name,
        "variants": variants,
    }
    (args.onnx_dir / "bsh_model_meta.json").write_text(
        json.dumps(bsh_meta, indent=2) + "\n",
        encoding="utf-8",
    )

    if model_path_obj.exists() and (model_path_obj / "1_Pooling" / "config.json").exists():
        dst_pool = args.onnx_dir / "1_Pooling"
        dst_pool.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model_path_obj / "1_Pooling" / "config.json", dst_pool / "config.json")

    def mb(p: Path) -> str:
        return f"{p.stat().st_size / (1024 * 1024):.2f} MB"

    print(f"Exported FP32 ONNX : {fp32_path} ({mb(fp32_path)})")
    print(f"Exported INT8 ONNX : {int8_path} ({mb(int8_path)})")
    if int4_path and int4_path.exists():
        print(f"Exported INT4 ONNX : {int4_path} ({mb(int4_path)})")
    print(f"Detected pooling   : {pooling_mode}")


if __name__ == "__main__":
    main()
