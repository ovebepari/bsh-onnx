//! Bash readline/PROMPT_COMMAND integration and interactive `/dev/tty` picker.

use std::fs::OpenOptions;
use std::io::{self, BufWriter, Write};

use anyhow::Result;
use crossterm::{
    cursor,
    event::{self, Event, KeyCode, KeyEvent, KeyModifiers},
    execute,
    style::{Attribute, Color, ResetColor, SetAttribute, SetForegroundColor},
    terminal::{self, ClearType},
};

use crate::embedder::OnnxEmbedder;
use crate::index::VectorIndex;
use crate::ranker::rank_candidates;

/// Emit bash snippet binding `PROMPT_COMMAND` recording and `Ctrl+R` interactive search.
pub fn bash_init_script(bin_path: &str) -> String {
    format!(
        r#"# Add to ~/.bashrc via: eval "$({bin} init bash)"
__bsh_record_last() {{
    local last_cmd
    last_cmd="$(HISTTIMEFORMAT="" history 1 | sed -E 's/^[[:space:]]*[0-9]+[[:space:]]+//')"
    if [[ -n "$last_cmd" && "$last_cmd" != "$__BSH_LAST_RECORDED" ]]; then
        __BSH_LAST_RECORDED="$last_cmd"
        # Subshell-background (`( ... & )`) detaches from bash's job table so
        # interactive shells don't print `[1] <pid>` / `[1]+ Done` notifications.
        ( "{bin}" record "$last_cmd" >/dev/null 2>&1 & )
    fi
}}

if [[ -z "$PROMPT_COMMAND" ]]; then
    PROMPT_COMMAND="__bsh_record_last"
elif [[ "$PROMPT_COMMAND" != *"__bsh_record_last"* ]]; then
    PROMPT_COMMAND="__bsh_record_last; $PROMPT_COMMAND"
fi

__bsh_history_widget() {{
    local selected
    selected="$("{bin}" suggest --interactive -- "$READLINE_LINE")"
    if [[ -n "$selected" ]]; then
        READLINE_LINE="$selected"
        READLINE_POINT=${{#READLINE_LINE}}
    fi
}}

bind -x '"\C-r": "__bsh_history_widget"'
"#,
        bin = bin_path
    )
}

/// RAII guard restoring terminal raw mode and alternate screen even on early error/exit.
struct TtyGuard {
    tty: BufWriter<std::fs::File>,
}

impl TtyGuard {
    fn open() -> Result<Self> {
        terminal::enable_raw_mode()?;
        let file = OpenOptions::new().read(true).write(true).open("/dev/tty")?;
        let mut tty = BufWriter::new(file);
        execute!(tty, terminal::EnterAlternateScreen, cursor::Hide)?;
        Ok(Self { tty })
    }
}

impl Drop for TtyGuard {
    fn drop(&mut self) {
        let _ = execute!(self.tty, terminal::LeaveAlternateScreen, cursor::Show);
        let _ = terminal::disable_raw_mode();
    }
}

/// Interactive terminal picker reading/writing `/dev/tty` so stdout stays clean
/// for `selected="$({bin} suggest --interactive ...)"`.
pub fn interactive_pick(
    index: &VectorIndex,
    embedder: &mut OnnxEmbedder,
    initial_query: &str,
    top_k: usize,
) -> Result<Option<String>> {
    // Open `/dev/tty` directly so interactive UI drawing never pollutes stdout
    // (bash captures stdout via `selected="$(bsh suggest --interactive ...)"`).
    let mut guard = TtyGuard::open()?;
    let mut query = initial_query.to_string();
    let mut cursor_idx: usize = 0;

    loop {
        // Empty query skips ONNX inference and ranks purely by frecency
        let q_vec = if query.trim().is_empty() {
            None
        } else {
            Some(embedder.encode_one(&query)?)
        };
        let candidates = rank_candidates(index, &query, q_vec.as_deref(), top_k);
        if cursor_idx >= candidates.len() && !candidates.is_empty() {
            cursor_idx = candidates.len() - 1;
        }

        let (cols, rows) = terminal::size().unwrap_or((80, 24));
        let max_display = (rows as usize).saturating_sub(4).min(candidates.len());

        execute!(
            guard.tty,
            cursor::MoveTo(0, 0),
            terminal::Clear(ClearType::All)
        )?;
        execute!(
            guard.tty,
            SetForegroundColor(Color::Cyan),
            SetAttribute(Attribute::Bold)
        )?;
        write!(guard.tty, "bsh> ")?;
        execute!(guard.tty, ResetColor, SetAttribute(Attribute::Reset))?;
        write!(guard.tty, "{}\r\n", query)?;
        write!(
            guard.tty,
            "──────────────────────────────────────── ({} indexed, Enter=select, Esc=cancel)\r\n",
            index.len()
        )?;

        for (i, item) in candidates.iter().take(max_display).enumerate() {
            let max_cmd_w = (cols as usize).saturating_sub(24).max(20);
            let mut cmd_display = item.command.clone();
            if cmd_display.len() > max_cmd_w {
                cmd_display.truncate(max_cmd_w.saturating_sub(1));
                cmd_display.push('…');
            }
            if i == cursor_idx {
                execute!(
                    guard.tty,
                    SetForegroundColor(Color::Green),
                    SetAttribute(Attribute::Bold)
                )?;
                write!(
                    guard.tty,
                    "> {:<width$}  [{:.2}]\r\n",
                    cmd_display,
                    item.score,
                    width = max_cmd_w
                )?;
                execute!(guard.tty, ResetColor, SetAttribute(Attribute::Reset))?;
            } else {
                write!(
                    guard.tty,
                    "  {:<width$}  [{:.2}]\r\n",
                    cmd_display,
                    item.score,
                    width = max_cmd_w
                )?;
            }
        }
        guard.tty.flush()?;

        if let Event::Key(KeyEvent {
            code, modifiers, ..
        }) = event::read()?
        {
            match (code, modifiers) {
                (KeyCode::Esc, _) | (KeyCode::Char('c'), KeyModifiers::CONTROL) => {
                    return Ok(None);
                }
                (KeyCode::Enter, _) => {
                    return Ok(candidates.get(cursor_idx).map(|c| c.command.clone()));
                }
                (KeyCode::Up, _) | (KeyCode::Char('p'), KeyModifiers::CONTROL) => {
                    cursor_idx = cursor_idx.saturating_sub(1);
                }
                (KeyCode::Down, _) | (KeyCode::Char('n'), KeyModifiers::CONTROL) => {
                    if cursor_idx + 1 < max_display {
                        cursor_idx += 1;
                    }
                }
                (KeyCode::Backspace, _) => {
                    query.pop();
                    cursor_idx = 0;
                }
                (KeyCode::Char('u'), KeyModifiers::CONTROL) => {
                    query.clear();
                    cursor_idx = 0;
                }
                (KeyCode::Char(ch), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
                    query.push(ch);
                    cursor_idx = 0;
                }
                _ => {}
            }
        }
    }
}

/// Format ranked candidates to stdout as plain tab-separated lines or JSON.
pub fn print_plain_or_json(
    candidates: &[crate::ranker::ScoredCandidate],
    as_json: bool,
) -> Result<()> {
    let mut stdout = io::stdout().lock();
    if as_json {
        let rows: Vec<serde_json::Value> = candidates
            .iter()
            .map(|c| {
                serde_json::json!({
                    "command": c.command,
                    "score": c.score,
                    "semantic": c.semantic,
                    "lexical": c.lexical,
                    "frecency": c.frecency,
                    "freq": c.freq,
                })
            })
            .collect();
        writeln!(stdout, "{}", serde_json::to_string_pretty(&rows)?)?;
    } else {
        for c in candidates {
            writeln!(stdout, "{:.3}\t{}", c.score, c.command)?;
        }
    }
    Ok(())
}
