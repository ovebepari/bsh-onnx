//! Parser and normalizer for `~/.bash_history` files.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};

/// Aggregated metadata for a unique shell command parsed from history.
#[derive(Debug, Clone)]
pub struct HistoryEntry {
    pub command: String,
    pub freq: u32,
    pub last_seen: u64,
}

fn current_unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Return true for bash `HISTTIMEFORMAT` epoch lines such as `#1700000123`.
fn is_timestamp_line(line: &str) -> bool {
    let bytes = line.as_bytes();
    bytes.len() > 1 && bytes[0] == b'#' && bytes[1..].iter().all(|b| b.is_ascii_digit())
}

/// Collapse runs of whitespace and filter empty, comment, or oversized lines.
pub fn normalize_command(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || is_timestamp_line(trimmed) || trimmed.starts_with('#') {
        return None;
    }
    let normalized = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() || normalized.len() > 512 {
        return None;
    }
    Some(normalized)
}

/// Parse a `.bash_history` file (with optional `#epoch` timestamp lines) into
/// deduplicated `HistoryEntry` records preserving frequency and latest timestamp.
pub fn parse_history_file(path: &Path) -> Result<Vec<HistoryEntry>> {
    let file =
        File::open(path).with_context(|| format!("Failed to open history file {}", path.display()))?;
    let reader = BufReader::new(file);

    let fallback_ts = current_unix_ts();
    let mut pending_ts: Option<u64> = None;
    let mut map: HashMap<String, (u32, u64)> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    let mut synthetic_seq: u64 = 0;

    for line_res in reader.lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => continue,
        };
        let trimmed = line.trim();
        if is_timestamp_line(trimmed) {
            if let Ok(ts) = trimmed[1..].parse::<u64>() {
                pending_ts = Some(ts);
            }
            continue;
        }
        let Some(cmd) = normalize_command(trimmed) else {
            pending_ts = None;
            continue;
        };

        synthetic_seq += 1;
        // When `.bash_history` lacks `#epoch` lines, synthesize monotonic timestamps
        // preserving file order so recent commands rank above older ones.
        let ts = pending_ts.take().unwrap_or_else(|| {
            fallback_ts.saturating_sub(1_000_000).saturating_add(synthetic_seq)
        });

        match map.get_mut(&cmd) {
            Some((freq, last_seen)) => {
                *freq = freq.saturating_add(1);
                if ts > *last_seen {
                    *last_seen = ts;
                }
            }
            None => {
                map.insert(cmd.clone(), (1, ts));
                order.push(cmd);
            }
        }
    }

    Ok(order
        .into_iter()
        .filter_map(|cmd| {
            map.remove(&cmd).map(|(freq, last_seen)| HistoryEntry {
                command: cmd,
                freq,
                last_seen,
            })
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_parse_history_with_timestamps_and_dups() {
        let tmp = std::env::temp_dir().join("bsh_test_history.txt");
        let mut f = File::create(&tmp).unwrap();
        writeln!(f, "#1700000001").unwrap();
        writeln!(f, "git   status").unwrap();
        writeln!(f, "#1700000005").unwrap();
        writeln!(f, "cargo test").unwrap();
        writeln!(f, "#1700000010").unwrap();
        writeln!(f, "git status").unwrap();
        writeln!(f, "# comment ignored").unwrap();

        let entries = parse_history_file(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].command, "git status");
        assert_eq!(entries[0].freq, 2);
        assert_eq!(entries[0].last_seen, 1700000010);
        assert_eq!(entries[1].command, "cargo test");
        assert_eq!(entries[1].freq, 1);
        assert_eq!(entries[1].last_seen, 1700000005);
    }
}
