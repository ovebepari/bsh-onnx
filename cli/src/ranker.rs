use std::time::{SystemTime, UNIX_EPOCH};

use nucleo_matcher::pattern::{CaseMatching, Normalization, Pattern};
use nucleo_matcher::{Config, Matcher, Utf32Str};

use crate::index::{dot_f32, VectorIndex};

#[derive(Debug, Clone)]
pub struct ScoredCandidate {
    pub command: String,
    pub score: f64,
    pub semantic: f64,
    pub lexical: f64,
    pub frecency: f64,
    pub freq: u32,
}

fn current_unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn compute_frecency(freq: u32, last_seen: u64, now_ts: u64) -> f64 {
    let age_days = (now_ts.saturating_sub(last_seen) as f64 / 86_400.0).max(0.0);
    let recency = (-age_days / 30.0).exp();
    let freq_factor = ((1.0 + freq as f64).ln() / 5.0).min(1.0);
    (0.65 * recency + 0.35 * freq_factor).clamp(0.0, 1.0)
}

fn compute_lexical(
    query: &str,
    query_lower: &str,
    cmd: &str,
    pattern: &Pattern,
    matcher: &mut Matcher,
    buf: &mut Vec<char>,
) -> f64 {
    if query.is_empty() {
        return 0.0;
    }
    let cmd_lower = cmd.to_lowercase();
    if cmd_lower == query_lower {
        return 1.0;
    }
    if cmd_lower.starts_with(query_lower) {
        return 0.92;
    }
    if cmd_lower.contains(query_lower) {
        return 0.72;
    }
    buf.clear();
    let haystack = Utf32Str::new(cmd, buf);
    if let Some(raw_score) = pattern.score(haystack, matcher) {
        let max_expected = (query.len() as f64 * 26.0).max(40.0);
        return ((raw_score as f64) / max_expected).clamp(0.0, 0.65);
    }
    0.0
}

pub fn rank_candidates(
    index: &VectorIndex,
    query: &str,
    query_vec: Option<&[f32]>,
    top_k: usize,
) -> Vec<ScoredCandidate> {
    if index.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let now_ts = current_unix_ts();
    let query_trimmed = query.trim();
    let query_lower = query_trimmed.to_lowercase();

    let mut matcher = Matcher::new(Config::DEFAULT);
    let pattern = Pattern::parse(query_trimmed, CaseMatching::Ignore, Normalization::Smart);
    let mut utf32_buf = Vec::with_capacity(128);

    let mut scored: Vec<ScoredCandidate> = Vec::with_capacity(index.len());
    for (idx, meta) in index.entries.iter().enumerate() {
        let frecency = compute_frecency(meta.freq, meta.last_seen, now_ts);

        if query_trimmed.is_empty() {
            scored.push(ScoredCandidate {
                command: meta.command.clone(),
                score: frecency,
                semantic: 0.0,
                lexical: 0.0,
                frecency,
                freq: meta.freq,
            });
            continue;
        }

        let semantic = match query_vec {
            Some(qv) => (dot_f32(qv, index.vector_of(idx)) as f64).clamp(0.0, 1.0),
            None => 0.0,
        };
        let lexical = compute_lexical(
            query_trimmed,
            &query_lower,
            &meta.command,
            &pattern,
            &mut matcher,
            &mut utf32_buf,
        );

        let score = if query_vec.is_some() {
            0.55 * semantic + 0.35 * lexical + 0.10 * frecency
        } else {
            0.80 * lexical + 0.20 * frecency
        };

        scored.push(ScoredCandidate {
            command: meta.command.clone(),
            score,
            semantic,
            lexical,
            frecency,
            freq: meta.freq,
        });
    }

    scored.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    scored.truncate(top_k);
    scored
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::IndexMeta;

    #[test]
    fn test_hybrid_ranking_prefers_semantic_and_exact_matches() {
        let mut index = VectorIndex::empty(3);
        index
            .push(
                IndexMeta {
                    command: "du -ah . | sort -rh | head -n 20".to_string(),
                    freq: 3,
                    last_seen: current_unix_ts(),
                },
                &[0.95, 0.30, 0.0],
            )
            .unwrap();
        index
            .push(
                IndexMeta {
                    command: "git status".to_string(),
                    freq: 20,
                    last_seen: current_unix_ts(),
                },
                &[0.05, 0.99, 0.0],
            )
            .unwrap();

        let ranked = rank_candidates(&index, "find large files", Some(&[0.98, 0.15, 0.0]), 2);
        assert_eq!(ranked[0].command, "du -ah . | sort -rh | head -n 20");
    }
}
