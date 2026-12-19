//! ONNX Runtime embedder wrapping `ort` + `tokenizers` with SentenceTransformer pooling.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use serde::Deserialize;
use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer, TruncationParams, TruncationStrategy};

/// Sequence pooling strategy matching the exported SentenceTransformer config.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolingMode {
    Cls,
    Mean,
}

#[derive(Debug, Deserialize)]
struct BshModelMeta {
    pooling_mode: Option<String>,
    default_onnx: Option<String>,
}

#[derive(Debug, Deserialize)]
struct StPoolingConfig {
    pooling_mode_cls_token: Option<bool>,
    pooling_mode_mean_tokens: Option<bool>,
}

#[cfg(feature = "embed-model")]
static EMBEDDED_ONNX: &[u8] = include_bytes!("../embedded_model/bsh-bge-micro-v2-int8.onnx");
#[cfg(feature = "embed-model")]
static EMBEDDED_TOKENIZER: &[u8] = include_bytes!("../embedded_model/tokenizer.json");
#[cfg(feature = "embed-model")]
static EMBEDDED_META: &[u8] = include_bytes!("../embedded_model/bsh_model_meta.json");

pub struct OnnxEmbedder {
    _env: Environment,
    session: Session,
    tokenizer: Tokenizer,
    pooling: PoolingMode,
    has_token_type_ids: bool,
    dim: usize,
}

/// Detect pooling mode from `bsh_model_meta.json` or SentenceTransformer `1_Pooling/config.json`.
fn detect_pooling(model_dir: &Path) -> PoolingMode {
    let meta_path = model_dir.join("bsh_model_meta.json");
    if let Ok(raw) = fs::read_to_string(&meta_path) {
        if let Ok(meta) = serde_json::from_str::<BshModelMeta>(&raw) {
            if let Some(mode) = meta.pooling_mode {
                return if mode.eq_ignore_ascii_case("cls") {
                    PoolingMode::Cls
                } else {
                    PoolingMode::Mean
                };
            }
        }
    }

    let pool_cfg = model_dir.join("1_Pooling").join("config.json");
    if let Ok(raw) = fs::read_to_string(&pool_cfg) {
        if let Ok(cfg) = serde_json::from_str::<StPoolingConfig>(&raw) {
            if cfg.pooling_mode_cls_token.unwrap_or(false) {
                return PoolingMode::Cls;
            }
            if cfg.pooling_mode_mean_tokens.unwrap_or(false) {
                return PoolingMode::Mean;
            }
        }
    }

    PoolingMode::Mean
}

/// Resolve model directory from explicit flag, `BSH_MODEL_DIR`, XDG data dir, or repo path.
pub fn resolve_model_dir(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(dir) = explicit {
        return Ok(dir.to_path_buf());
    }
    if let Ok(env_dir) = std::env::var("BSH_MODEL_DIR") {
        let p = PathBuf::from(env_dir);
        if p.exists() {
            return Ok(p);
        }
    }
    if let Some(data_dir) = dirs::data_local_dir() {
        let candidate = data_dir.join("bsh").join("model");
        if candidate.exists() {
            return Ok(candidate);
        }
    }
    let local_rel = PathBuf::from("models/bge-micro-v2-onnx");
    if local_rel.exists() {
        return Ok(local_rel);
    }
    let parent_rel = PathBuf::from("../models/bge-micro-v2-onnx");
    if parent_rel.exists() {
        return Ok(parent_rel);
    }
    bail!(
        "Could not locate ONNX model directory. Pass --model-dir or set BSH_MODEL_DIR \
         (or place files in ~/.local/share/bsh/model)."
    );
}

fn configure_tokenizer(mut tokenizer: Tokenizer, max_length: usize) -> Result<Tokenizer> {
    tokenizer
        .with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            ..Default::default()
        }))
        .with_truncation(Some(TruncationParams {
            max_length,
            strategy: TruncationStrategy::LongestFirst,
            ..Default::default()
        }))
        .map_err(|e| anyhow::anyhow!("Failed to configure tokenizer truncation/padding: {e}"))?;
    Ok(tokenizer)
}

/// Choose ONNX artifact: `--onnx-file` > `bsh_model_meta.json` `default_onnx` > `bsh-*-{int8,int4,fp32}.onnx`.
fn resolve_onnx_path(dir: &Path, explicit: Option<&str>) -> PathBuf {
    if let Some(name) = explicit {
        return dir.join(name);
    }

    let meta_path = dir.join("bsh_model_meta.json");
    if let Ok(raw) = fs::read_to_string(&meta_path) {
        if let Ok(meta) = serde_json::from_str::<BshModelMeta>(&raw) {
            if let Some(default_name) = meta.default_onnx {
                let candidate = dir.join(default_name);
                if candidate.exists() {
                    return candidate;
                }
            }
        }
    }

    if let Ok(entries) = fs::read_dir(dir) {
        let mut names: Vec<String> = entries
            .filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| n.ends_with(".onnx"))
            .collect();
        names.sort();

        for suffix in ["-int8.onnx", "-int4.onnx", "-fp32.onnx"] {
            if let Some(found) = names.iter().find(|n| n.starts_with("bsh-") && n.ends_with(suffix)) {
                return dir.join(found);
            }
        }
    }

    if dir.join("model_quantized.onnx").exists() {
        return dir.join("model_quantized.onnx");
    }
    dir.join("model.onnx")
}

impl OnnxEmbedder {
    pub fn load(model_dir: Option<&Path>, onnx_filename: Option<&str>) -> Result<Self> {
        #[cfg(feature = "embed-model")]
        if model_dir.is_none() && onnx_filename.is_none() {
            return Self::load_embedded();
        }

        let dir = resolve_model_dir(model_dir)?;
        let model_path = resolve_onnx_path(&dir, onnx_filename);

        if !model_path.exists() {
            bail!("ONNX model file not found at {}", model_path.display());
        }
        let tokenizer_path = dir.join("tokenizer.json");
        if !tokenizer_path.exists() {
            bail!("tokenizer.json not found at {}", tokenizer_path.display());
        }

        let env = ort::init()
            .with_telemetry(false)
            .build()
            .map_err(|e| anyhow::anyhow!("Failed to initialize ONNX Runtime environment: {e}"))?;

        let session = Session::builder(&env)
            .map_err(|e| anyhow::anyhow!("Failed to create ONNX SessionBuilder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("Failed to set optimization level: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("Failed to set intra threads: {e}"))?
            .commit_from_file(&model_path)
            .with_context(|| format!("Failed to load ONNX session from {}", model_path.display()))?;

        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer {}: {e}", tokenizer_path.display()))?;
        let tokenizer = configure_tokenizer(tokenizer, 128)?;
        let pooling = detect_pooling(&dir);

        Self::from_parts(env, session, tokenizer, pooling)
    }

    #[cfg(feature = "embed-model")]
    pub fn load_embedded() -> Result<Self> {
        let env = ort::init()
            .with_telemetry(false)
            .build()
            .map_err(|e| anyhow::anyhow!("Failed to initialize ONNX Runtime environment: {e}"))?;

        let session = Session::builder(&env)
            .map_err(|e| anyhow::anyhow!("Failed to create ONNX SessionBuilder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("Failed to set optimization level: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("Failed to set intra threads: {e}"))?
            .commit_from_memory(EMBEDDED_ONNX)
            .map_err(|e| anyhow::anyhow!("Failed to load embedded ONNX model: {e}"))?;
        let tokenizer = Tokenizer::from_bytes(EMBEDDED_TOKENIZER)
            .map_err(|e| anyhow::anyhow!("Failed to load embedded tokenizer: {e}"))?;
        let tokenizer = configure_tokenizer(tokenizer, 128)?;
        let pooling = serde_json::from_slice::<BshModelMeta>(EMBEDDED_META)
            .ok()
            .and_then(|m| m.pooling_mode)
            .map(|m| {
                if m.eq_ignore_ascii_case("cls") {
                    PoolingMode::Cls
                } else {
                    PoolingMode::Mean
                }
            })
            .unwrap_or(PoolingMode::Mean);
        Self::from_parts(env, session, tokenizer, pooling)
    }

    fn from_parts(
        env: Environment,
        session: Session,
        tokenizer: Tokenizer,
        pooling: PoolingMode,
    ) -> Result<Self> {
        let has_token_type_ids = session
            .inputs()
            .iter()
            .any(|inp| inp.name() == "token_type_ids");

        // Run one probe forward pass so callers know embedding `dim` before creating an empty index
        let mut embedder = Self {
            _env: env,
            session,
            tokenizer,
            pooling,
            has_token_type_ids,
            dim: 0,
        };
        let probe = embedder.encode_batch(&["git status"])?;
        embedder.dim = probe[0].len();
        Ok(embedder)
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn encode_one(&mut self, text: &str) -> Result<Vec<f32>> {
        let mut out = self.encode_batch(&[text])?;
        Ok(out.pop().unwrap())
    }

    /// Encode a batch of strings into L2-normalized embedding vectors.
    pub fn encode_batch(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(|e| anyhow::anyhow!("Tokenization failed: {e}"))?;

        let batch_size = encodings.len();
        let seq_len = encodings[0].get_ids().len();

        // Pack variable-length token IDs into flat row-major [batch_size, seq_len] buffers
        // (padded to the longest sequence in this batch by `configure_tokenizer`).
        let mut input_ids = Vec::with_capacity(batch_size * seq_len);
        let mut attention_mask = Vec::with_capacity(batch_size * seq_len);
        let mut token_type_ids = if self.has_token_type_ids {
            Vec::with_capacity(batch_size * seq_len)
        } else {
            Vec::new()
        };

        for enc in &encodings {
            for &id in enc.get_ids() {
                input_ids.push(id as i64);
            }
            for &mask in enc.get_attention_mask() {
                attention_mask.push(mask as i64);
            }
            if self.has_token_type_ids {
                for &tid in enc.get_type_ids() {
                    token_type_ids.push(tid as i64);
                }
            }
        }

        let input_ids_tensor = Tensor::from_array(([batch_size, seq_len], input_ids))?;
        let mask_tensor = Tensor::from_array(([batch_size, seq_len], attention_mask.clone()))?;

        // BERT-family ONNX graphs may require `token_type_ids` (segment A=0 / B=1);
        // DistilBERT-style graphs omit it, so we branch on `has_token_type_ids`.
        let outputs = if self.has_token_type_ids {
            let tti_tensor = Tensor::from_array(([batch_size, seq_len], token_type_ids))?;
            self.session.run(ort::inputs![
                "input_ids" => input_ids_tensor,
                "attention_mask" => mask_tensor,
                "token_type_ids" => tti_tensor
            ])?
        } else {
            self.session.run(ort::inputs![
                "input_ids" => input_ids_tensor,
                "attention_mask" => mask_tensor
            ])?
        };

        // Output tensor `last_hidden_state` has shape [batch_size, seq_len, hidden_dim=384]
        let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
        if shape.len() != 3 {
            bail!("Unexpected ONNX output tensor rank: {:?}", shape);
        }
        let out_seq = shape[1] as usize;
        let hidden_dim = shape[2] as usize;

        let mut results = Vec::with_capacity(batch_size);
        for b in 0..batch_size {
            // Mean-pool only non-padding tokens using `attention_mask`, then L2-normalize
            let mut pooled = vec![0.0f32; hidden_dim];
            match self.pooling {
                PoolingMode::Cls => {
                    // Token 0 is always `[CLS]`
                    let offset = b * out_seq * hidden_dim;
                    pooled.copy_from_slice(&data[offset..offset + hidden_dim]);
                }
                PoolingMode::Mean => {
                    let mut mask_sum = 0.0f32;
                    for s in 0..out_seq {
                        let m = attention_mask[b * seq_len + s] as f32;
                        if m == 0.0 {
                            continue; // skip [PAD] tokens
                        }
                        mask_sum += m;
                        // Row-major index into (B, L, D)
                        let offset = (b * out_seq + s) * hidden_dim;
                        for d in 0..hidden_dim {
                            pooled[d] += data[offset + d] * m;
                        }
                    }
                    let denom = mask_sum.max(1e-9);
                    for val in &mut pooled {
                        *val /= denom;
                    }
                }
            }

            // Divide by L2 norm so vector magnitude is 1.0 (turns cosine similarity into dot product)
            let norm = pooled.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            for val in &mut pooled {
                *val /= norm;
            }
            results.push(pooled);
        }

        Ok(results)
    }
}
