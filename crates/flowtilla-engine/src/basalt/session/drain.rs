//! The control-stream drain: a port of `_drain_control` (P1166-1187) — read up to a line
//! starting with a word or an `ERR`, parsing every `DONE` on the way into the tally
//! (design `logs/briefs/DESIGN-session-core.md`, "ctl.rs"; the runner half is [`ctl`](super::ctl)).

use super::super::wire::{EngineErr, EngineLine as L};
use super::tally::Tally;
use super::{last_of_done, Input as I, Now};

/// Python's f-string of `_drain_control`'s `until` (P1166, P1179): a `str` prints bare
/// (`DONE`), a tuple prints its `repr` (`('BADM', 'BWAIT')`) - a multi-word slice is that
/// tuple, a one-word slice Python's `str`.
fn until_text(until: &[&str]) -> String {
    match until {
        [one] => (*one).to_string(),
        many => {
            let inner = many
                .iter()
                .map(|w| format!("'{w}'"))
                .collect::<Vec<String>>()
                .join(", ");
            format!("({inner})")
        }
    }
}

/// The silent drain: `_drain_control`'s `_batch_timeout` (P1180-1182) with the
/// `; the server ended the engine` suffix (P1068); `until` prints as Python's f-string
/// prints it (P1179).
#[must_use]
pub fn drain_silent(until: &[&str]) -> String {
    format!(
        "the engine stopped answering while waiting for {}; the server ended the engine",
        until_text(until)
    )
}

/// How a [`DrainCtl`] ended.
#[derive(Clone, Debug, PartialEq)]
pub enum DrainEnd {
    /// A line starting with one of the `until` words: parsed into the tally when it was a DONE.
    Line(L),
    /// An `ERR` line (P1186): it ends the drain too; the caller raises or swallows it.
    Err(EngineErr),
    /// `silence` passed since the last line (P1180-1182): the engine is doomed.
    Silent,
    /// The engine's stdout ended (P1184, `line is None` → Python's `None`).
    Eof,
}

/// `_drain_control` (P1166-1187): read up to a line starting with any `until` word or an `ERR`, parsing
/// every `DONE` on the way into the tally (P1183-1185).  The window is the per-line `silence`
/// (not the allowance): timing out is silence, and the engine is doomed.  Python's `born` guard
/// (P1169-1171) watches the engine generation across a restart — the restart is LA4's glue,
/// which ends or restarts the core instead, so this port has no generation to compare and EOF is
/// the `None` the guard also answers.
#[derive(Clone, Debug)]
pub struct DrainCtl {
    until: &'static [&'static str],
    silence: f64,
    /// `heard`: when the last line (or the start) was seen (P1173, 1186).
    heard: Now,
}

impl DrainCtl {
    /// The drain starts at `now`; `silence_s == 0.0` waits forever (P1172, 1179-1182).
    #[must_use]
    pub fn new(until: &'static [&'static str], silence_s: f64, now: Now) -> Self {
        Self {
            until,
            silence: silence_s,
            heard: now,
        }
    }

    /// The `until` words, for the caller's timeout message.
    #[must_use]
    pub fn until(&self) -> &'static [&'static str] {
        self.until
    }

    /// Feed one input; `Some(end)` ends the drain.  Only the control stream matters here, as in
    /// Python's `lines.get`.
    pub fn step(&mut self, now: Now, input: I, tally: &mut Tally) -> Option<DrainEnd> {
        match input {
            I::Tick => {
                if self.silence > 0.0 && now.0 >= self.heard.0 + std::time::Duration::from_secs_f64(self.silence) {
                    return Some(DrainEnd::Silent); // P1180-1182
                }
                None
            }
            I::Eof => Some(DrainEnd::Eof), // `line is None` (P1184)
            I::Ctl(line) => {
                self.heard = now; // P1186
                if let L::Done(done) = &line {
                    tally.note_done(last_of_done(done)); // a DONE on the way is the request's last (P1183-1185)
                }
                if line_starts_with(&line, self.until) {
                    return Some(DrainEnd::Line(line)); // P1187
                }
                if let L::Err(err) = line {
                    return Some(DrainEnd::Err(err)); // P1187
                }
                None
            }
            I::Slot(_) | I::Prompt(_) | I::Cancel | I::StopSoon | I::BoardChanged | I::ConsumerLeft => None,
        }
    }

    /// The instant the per-line window expires; `None` when silence waits forever.
    #[must_use]
    pub fn deadline(&self) -> Option<Now> {
        if self.silence > 0.0 {
            Some(Now(self.heard.0 + std::time::Duration::from_secs_f64(self.silence)))
        } else {
            None
        }
    }
}

/// Python's `line.startswith(until)` over a parsed line - with a tuple `until`, any of its
/// words (P1186): the wire parsed the prefix into its kind, and a line whose kind is known
/// but fields are not kept the raw text in `Other`.
fn line_starts_with(line: &L, until: &[&str]) -> bool {
    let text = match line {
        L::Done(_) => "DONE",
        L::Pmatch { .. } => "PMATCH",
        L::Badm { .. } => "BADM",
        L::Bwait(_) => "BWAIT",
        L::Other(s) => s.as_str(),
        L::Logprobs(_)
        | L::Token(_)
        | L::Pp { .. }
        | L::Pl { .. }
        | L::Resume(_)
        | L::Yielded { .. }
        | L::Err(_)
        | L::Pt { .. }
        | L::Ready { .. }
        | L::Info(_)
        | L::Video { .. }
        | L::AutoFlags(_)
        | L::Bt { .. }
        | L::Bp { .. }
        | L::Bdone(_)
        | L::PromptHandle { .. }
        | L::PromptErr(_)
        | L::Vram(_)
        | L::TraceOk(_)
        | L::TraceErr(_)
        | L::EncOk(_)
        | L::EncErr(_)
        | L::Conv(_)
        | L::Xslot(_)
        | L::Xmap(_)
        | L::Xgap(_)
        | L::Reused(_)
        | L::Cache(_) => return false,
    };
    until.iter().any(|word| text.starts_with(word))
}
