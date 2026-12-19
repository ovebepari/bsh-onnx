//! Binary flat-vector index (`BSHIDX01`) with `memmap2` loading and AVX2+FMA dot products.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use anyhow::{bail, Context, Result};
use memmap2::Mmap;

/// On-disk magic header identifying the `BSHIDX01` binary index format.
const MAGIC: &[u8; 8] = b"BSHIDX01";
/// Fixed 64-byte header keeps the float vector slab 64-byte aligned for SIMD loads.
const HEADER_SIZE: usize = 64;

/// Per-command metadata stored after the contiguous embedding slab.
#[derive(Debug, Clone)]
pub struct IndexMeta {
    pub command: String,
    pub freq: u32,
    pub last_seen: u64,
}

/// In-memory flat row-major embedding index (`entries.len() * dim` normalized `f32`s).
pub struct VectorIndex {
    pub dim: usize,
    pub vectors: Vec<f32>, // flat row-major: entries.len() * dim
    pub entries: Vec<IndexMeta>,
}

/// Fast dot product for normalized `f32` vectors, using runtime-detected AVX2+FMA on x86_64.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: CPU feature presence verified above and slice bounds match.
            return unsafe { dot_f32_avx2_fma(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
/// Compute `dot(a, b)` using 256-bit AVX2+FMA registers (8 `f32` multiply-adds per cycle).
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n = a.len().min(b.len());
    let mut i = 0usize;
    // 8 independent accumulator lanes: [s0, s1, s2, s3, s4, s5, s6, s7]
    let mut acc = _mm256_setzero_ps();

    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        // Fused multiply-add: acc = va * vb + acc (single rounding, 8 floats wide)
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }

    // Horizontal reduction of 8 lanes -> 1 scalar float:
    // 1) Fold upper 128 bits [s4..s7] into lower 128 bits [s0..s3]
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum128 = _mm_add_ps(lo, hi);
    // 2) Pairwise fold [a, b, c, d] + [b, b, d, d] -> [a+b, ..., c+d, ...]
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    // 3) Fold lane 2 (c+d) into lane 0 (a+b) and extract final scalar
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));

    // Handle any tail elements when `dim` is not a multiple of 8
    while i < n {
        total += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    total
}

/// 4-way unrolled scalar fallback for non-AVX2/FMA targets.
#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;

    let chunks_a = a.chunks_exact(4);
    let chunks_b = b.chunks_exact(4);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();

    for (ca, cb) in chunks_a.zip(chunks_b) {
        sum0 += ca[0] * cb[0];
        sum1 += ca[1] * cb[1];
        sum2 += ca[2] * cb[2];
        sum3 += ca[3] * cb[3];
    }
    let mut sum = (sum0 + sum1) + (sum2 + sum3);
    for (xa, xb) in rem_a.iter().zip(rem_b.iter()) {
        sum += xa * xb;
    }
    sum
}

impl VectorIndex {
    pub fn empty(dim: usize) -> Self {
        Self {
            dim,
            vectors: Vec::new(),
            entries: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Return the normalized `dim`-length embedding slice for command `idx`.
    pub fn vector_of(&self, idx: usize) -> &[f32] {
        let start = idx * self.dim;
        &self.vectors[start..start + self.dim]
    }

    /// Append a command and its normalized embedding vector.
    pub fn push(&mut self, meta: IndexMeta, embedding: &[f32]) -> Result<()> {
        if embedding.len() != self.dim {
            bail!(
                "Embedding dimension mismatch: expected {}, got {}",
                self.dim,
                embedding.len()
            );
        }
        self.entries.push(meta);
        self.vectors.extend_from_slice(embedding);
        Ok(())
    }

    /// Build a command -> row-index map for fast incremental deduplication.
    pub fn command_lookup(&self) -> HashMap<String, usize> {
        self.entries
            .iter()
            .enumerate()
            .map(|(i, e)| (e.command.clone(), i))
            .collect()
    }

    /// Save index atomically to disk using the `BSHIDX01` binary layout.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp_path = path.with_extension("bin.tmp");
        {
            let file = File::create(&tmp_path)
                .with_context(|| format!("Failed to create index {}", tmp_path.display()))?;
            let mut w = BufWriter::new(file);

            // Layout: [64B header][count * dim * f32 vectors][metadata records]
            let count = self.entries.len() as u32;
            let dim = self.dim as u32;
            let vectors_offset = HEADER_SIZE as u64;
            let vectors_bytes = (self.entries.len() * self.dim * std::mem::size_of::<f32>()) as u64;
            let meta_offset = vectors_offset + vectors_bytes;

            w.write_all(MAGIC)?;
            w.write_all(&dim.to_le_bytes())?;
            w.write_all(&count.to_le_bytes())?;
            w.write_all(&vectors_offset.to_le_bytes())?;
            w.write_all(&meta_offset.to_le_bytes())?;
            w.write_all(&[0u8; HEADER_SIZE - 32])?;

            for &val in &self.vectors {
                w.write_all(&val.to_le_bytes())?;
            }

            for entry in &self.entries {
                let bytes = entry.command.as_bytes();
                let cmd_len = bytes.len() as u32;
                w.write_all(&entry.freq.to_le_bytes())?;
                w.write_all(&entry.last_seen.to_le_bytes())?;
                w.write_all(&cmd_len.to_le_bytes())?;
                w.write_all(bytes)?;
            }
            w.flush()?;
        }
        // Write to a sibling temp file then rename so readers never observe a half-written index
        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /// Load index via memory-mapping for fast startup.
    pub fn load(path: &Path) -> Result<Self> {
        let file =
            File::open(path).with_context(|| format!("Failed to open index {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < HEADER_SIZE {
            bail!("Corrupt index file (too small)");
        }
        if &mmap[0..8] != MAGIC {
            bail!("Invalid index file magic");
        }

        let dim = u32::from_le_bytes(mmap[8..12].try_into()?) as usize;
        let count = u32::from_le_bytes(mmap[12..16].try_into()?) as usize;
        let vectors_offset = u64::from_le_bytes(mmap[16..24].try_into()?) as usize;
        let meta_offset = u64::from_le_bytes(mmap[24..32].try_into()?) as usize;

        let expected_vec_bytes = count * dim * 4;
        if vectors_offset + expected_vec_bytes != meta_offset || meta_offset > mmap.len() {
            bail!("Corrupt index offsets");
        }

        let vec_slice = &mmap[vectors_offset..meta_offset];
        let mut vectors = Vec::with_capacity(count * dim);
        for chunk in vec_slice.chunks_exact(4) {
            vectors.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        let mut cursor = &mmap[meta_offset..];
        let mut entries = Vec::with_capacity(count);
        for _ in 0..count {
            let mut buf4 = [0u8; 4];
            let mut buf8 = [0u8; 8];
            cursor.read_exact(&mut buf4)?;
            let freq = u32::from_le_bytes(buf4);
            cursor.read_exact(&mut buf8)?;
            let last_seen = u64::from_le_bytes(buf8);
            cursor.read_exact(&mut buf4)?;
            let cmd_len = u32::from_le_bytes(buf4) as usize;
            let mut cmd_bytes = vec![0u8; cmd_len];
            cursor.read_exact(&mut cmd_bytes)?;
            let command = String::from_utf8(cmd_bytes)?;
            entries.push(IndexMeta {
                command,
                freq,
                last_seen,
            });
        }

        Ok(Self {
            dim,
            vectors,
            entries,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_index_roundtrip_and_dot() {
        let mut idx = VectorIndex::empty(4);
        idx.push(
            IndexMeta {
                command: "git status".to_string(),
                freq: 5,
                last_seen: 1700000000,
            },
            &[0.5, 0.5, 0.5, 0.5],
        )
        .unwrap();
        idx.push(
            IndexMeta {
                command: "cargo test".to_string(),
                freq: 2,
                last_seen: 1700000100,
            },
            &[1.0, 0.0, 0.0, 0.0],
        )
        .unwrap();

        let tmp = std::env::temp_dir().join("bsh_test_index.bin");
        idx.save(&tmp).unwrap();
        let loaded = VectorIndex::load(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(loaded.dim, 4);
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded.entries[0].command, "git status");
        assert_eq!(loaded.entries[1].freq, 2);
        let sim = dot_f32(loaded.vector_of(0), loaded.vector_of(1));
        assert!((sim - 0.5).abs() < 1e-6);

        let a: Vec<f32> = (0..384).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
        let b: Vec<f32> = (0..384).map(|i| ((i % 13) as f32 - 6.0) * 0.07).collect();
        let simd = dot_f32(&a, &b);
        let scalar = dot_f32_scalar(&a, &b);
        assert!((simd - scalar).abs() < 1e-4, "simd={simd} scalar={scalar}");
    }
}
