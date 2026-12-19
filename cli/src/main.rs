//! `bsh` CLI entrypoint: history indexing, semantic command suggestion, shell init, and benchmarks.

mod embedder;
mod history;
mod index;
mod ranker;
mod shell;

use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use clap::{Parser, Subcommand};

use crate::embedder::OnnxEmbedder;
use crate::history::{normalize_command, parse_history_file};
use crate::index::{dot_f32, IndexMeta, VectorIndex};
use crate::ranker::rank_candidates;
use crate::shell::{bash_init_script, interactive_pick, print_plain_or_json};

#[derive(Parser)]
#[command(name = "bsh", version, about = "Fast CPU-only semantic bash history search")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Index commands from a bash history file into index.bin
    Index {
        #[arg(long, help = "Path to .bash_history (defaults to ~/.bash_history)")]
        history: Option<PathBuf>,
        #[arg(long, help = "Path to index.bin")]
        index: Option<PathBuf>,
        #[arg(long, help = "Directory containing ONNX model + tokenizer.json")]
        model_dir: Option<PathBuf>,
        #[arg(long, help = "Specific ONNX filename (e.g. bsh-bge-micro-v2-int8.onnx or bsh-bge-micro-v2-int4.onnx)")]
        onnx_file: Option<String>,
        #[arg(long, help = "Rebuild the index from scratch")]
        rebuild: bool,
    },
    /// Suggest commands matching a query or partial line
    Suggest {
        #[arg(default_value = "")]
        query: String,
        #[arg(short = 'k', long, default_value_t = 10)]
        top: usize,
        #[arg(long)]
        index: Option<PathBuf>,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long)]
        onnx_file: Option<String>,
        #[arg(long, help = "Output JSON results")]
        json: bool,
        #[arg(long, help = "Launch interactive TTY picker")]
        interactive: bool,
    },
    /// Record a single command into the index (for PROMPT_COMMAND hook)
    Record {
        cmd: String,
        #[arg(long)]
        index: Option<PathBuf>,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long)]
        onnx_file: Option<String>,
    },
    /// Print bash integration script for ~/.bashrc
    Init {
        #[arg(default_value = "bash")]
        shell: String,
    },
    /// Benchmark embedding inference + SIMD vector scan latency
    Bench {
        #[arg(long, default_value_t = 20000)]
        count: usize,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long)]
        onnx_file: Option<String>,
    },
}

fn default_history_path() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".bash_history")
}

fn default_index_path() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from(".local/share"))
        .join("bsh")
        .join("index.bin")
}

fn now_epoch() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Incrementally index `.bash_history`, embedding only commands absent from `index.bin`.
fn cmd_index(
    history_path: Option<&Path>,
    index_path: Option<&Path>,
    model_dir: Option<&Path>,
    onnx_file: Option<&str>,
    rebuild: bool,
) -> Result<()> {
    let hist = history_path
        .map(PathBuf::from)
        .unwrap_or_else(default_history_path);
    let idx_path = index_path
        .map(PathBuf::from)
        .unwrap_or_else(default_index_path);

    let t0 = Instant::now();
    let entries = parse_history_file(&hist)?;
    let mut embedder = OnnxEmbedder::load(model_dir, onnx_file)?;

    let mut vector_index = if !rebuild && idx_path.exists() {
        VectorIndex::load(&idx_path)?
    } else {
        VectorIndex::empty(embedder.dim())
    };

    if vector_index.dim != embedder.dim() {
        vector_index = VectorIndex::empty(embedder.dim());
    }

    let mut lookup = vector_index.command_lookup();
    let mut new_entries = Vec::new();
    for entry in entries {
        if let Some(&pos) = lookup.get(&entry.command) {
            if entry.freq > vector_index.entries[pos].freq {
                vector_index.entries[pos].freq = entry.freq;
            }
            if entry.last_seen > vector_index.entries[pos].last_seen {
                vector_index.entries[pos].last_seen = entry.last_seen;
            }
        } else {
            new_entries.push(entry);
        }
    }

    // Only encode commands not already present in the existing index
    let new_count = new_entries.len();
    for chunk in new_entries.chunks(64) {
        let texts: Vec<&str> = chunk.iter().map(|e| e.command.as_str()).collect();
        let embs = embedder.encode_batch(&texts)?;
        for (entry, emb) in chunk.iter().zip(embs.iter()) {
            let idx = vector_index.len();
            lookup.insert(entry.command.clone(), idx);
            vector_index.push(
                IndexMeta {
                    command: entry.command.clone(),
                    freq: entry.freq,
                    last_seen: entry.last_seen,
                },
                emb,
            )?;
        }
    }

    vector_index.save(&idx_path)?;
    eprintln!(
        "Indexed {} commands ({} newly embedded) -> {} in {:.2}s",
        vector_index.len(),
        new_count,
        idx_path.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Update frequency/timestamp or embed a single newly executed command (`PROMPT_COMMAND` hook).
fn cmd_record(
    raw_cmd: &str,
    index_path: Option<&Path>,
    model_dir: Option<&Path>,
    onnx_file: Option<&str>,
) -> Result<()> {
    let Some(cmd) = normalize_command(raw_cmd) else {
        return Ok(());
    };
    let idx_path = index_path
        .map(PathBuf::from)
        .unwrap_or_else(default_index_path);
    let ts = now_epoch();

    let mut embedder = OnnxEmbedder::load(model_dir, onnx_file)?;
    let mut vector_index = if idx_path.exists() {
        VectorIndex::load(&idx_path)?
    } else {
        VectorIndex::empty(embedder.dim())
    };

    if let Some(pos) = vector_index
        .entries
        .iter()
        .position(|e| e.command == cmd)
    {
        vector_index.entries[pos].freq = vector_index.entries[pos].freq.saturating_add(1);
        vector_index.entries[pos].last_seen = ts;
    } else {
        let emb = embedder.encode_one(&cmd)?;
        vector_index.push(
            IndexMeta {
                command: cmd,
                freq: 1,
                last_seen: ts,
            },
            &emb,
        )?;
    }
    vector_index.save(&idx_path)?;
    Ok(())
}

/// Measure single-query ONNX embedding p50 latency and flat SIMD vector scan speed.
fn cmd_bench(count: usize, model_dir: Option<&Path>, onnx_file: Option<&str>) -> Result<()> {
    let mut embedder = OnnxEmbedder::load(model_dir, onnx_file)?;
    let dim = embedder.dim();

    // Warmup + measure single-query inference latency
    let _ = embedder.encode_one("git status")?;
    let queries = [
        "find large files",
        "docker compose up",
        "kubectl logs pod",
        "cargo build musl",
        "check listening ports",
    ];
    let mut inf_times = Vec::with_capacity(20);
    for i in 0..20 {
        let q = queries[i % queries.len()];
        let t0 = Instant::now();
        let _ = embedder.encode_one(q)?;
        inf_times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    inf_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let inf_p50 = inf_times[inf_times.len() / 2];

    // Synthetic normalized vectors to measure flat vector scan latency
    let mut index = VectorIndex::empty(dim);
    let mut base_vec = vec![0.0f32; dim];
    base_vec[0] = 1.0;
    for i in 0..count {
        index.push(
            IndexMeta {
                command: format!("cmd_{i}"),
                freq: 1,
                last_seen: 1700000000,
            },
            &base_vec,
        )?;
    }

    let q_vec = embedder.encode_one("find large files")?;
    let t_scan = Instant::now();
    let mut best_score = f32::NEG_INFINITY;
    for i in 0..index.len() {
        let s = dot_f32(&q_vec, index.vector_of(i));
        if s > best_score {
            best_score = s;
        }
    }
    let scan_ms = t_scan.elapsed().as_secs_f64() * 1000.0;

    println!(
        "Bench (dim={}, vectors={}): ONNX embed p50 = {:.2} ms | flat SIMD scan = {:.3} ms (best={:.3})",
        dim, count, inf_p50, scan_ms, best_score
    );
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Index {
            history,
            index,
            model_dir,
            onnx_file,
            rebuild,
        } => cmd_index(
            history.as_deref(),
            index.as_deref(),
            model_dir.as_deref(),
            onnx_file.as_deref(),
            rebuild,
        ),
        Commands::Suggest {
            query,
            top,
            index,
            model_dir,
            onnx_file,
            json,
            interactive,
        } => {
            let idx_path = index.unwrap_or_else(default_index_path);
            let vector_index = VectorIndex::load(&idx_path)?;
            let mut embedder = OnnxEmbedder::load(model_dir.as_deref(), onnx_file.as_deref())?;

            if interactive {
                if let Some(chosen) = interactive_pick(&vector_index, &mut embedder, &query, top)? {
                    println!("{chosen}");
                }
            } else {
                let q_vec = if query.trim().is_empty() {
                    None
                } else {
                    Some(embedder.encode_one(&query)?)
                };
                let candidates = rank_candidates(&vector_index, &query, q_vec.as_deref(), top);
                print_plain_or_json(&candidates, json)?;
            }
            Ok(())
        }
        Commands::Record {
            cmd,
            index,
            model_dir,
            onnx_file,
        } => cmd_record(
            &cmd,
            index.as_deref(),
            model_dir.as_deref(),
            onnx_file.as_deref(),
        ),
        Commands::Init { shell } => {
            if shell != "bash" {
                anyhow::bail!("Currently only 'bash' shell integration is supported.");
            }
            let exe = std::env::current_exe()
                .ok()
                .and_then(|p| p.to_str().map(str::to_string))
                .unwrap_or_else(|| "bsh".to_string());
            print!("{}", bash_init_script(&exe));
            Ok(())
        }
        Commands::Bench {
            count,
            model_dir,
            onnx_file,
        } => cmd_bench(count, model_dir.as_deref(), onnx_file.as_deref()),
    }
}
