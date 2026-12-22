//! The solo session core: `ProcessEngine.generate`'s non-batch path, P2017-2163 (design
//! `logs/briefs/DESIGN-session-core.md`, "solo.rs").
//!
//! [`SoloCore::start`] sends the GEN/GENI/GENT head; [`Core::step`] then walks the Python loop exactly:
//! the soft stop (P2058-2066), the silence expiry (P2068-2071), the 10 s heartbeat (P2077-2079), the
//! cancel checks (P2073, 2081-2082, 2096, 2108), the line kinds P/T/PT/PP/PL/RESUME/DONE/ERR
//! (P2078-2132) and the STOP-and-drain `finally` (P2133-2163).  The clock is [`Now`]; pipes, kill and
//! timers are LA4's glue.  A [`Prompt::Text`] the engine cannot take as a GENT (no INFO
//! `text_prompt`, or embeddings — where Python runs `text.resolve` to get ids, P2025-2027) is the
//! glue's job: the core answers `End(Error(Request))` saying "resolve to ids first" and sends nothing.
//!
//! Where Python's races leave the pure core to decide: the expiry check runs at every step, so a line
//! arriving at `now >= heard + allow` loses to the silent end exactly as the loop head raises before
//! its next `get` (P2064-2068; invariant 5); the `finally` STOP goes whenever `can_stop`, even after
//! a soft stop already sent one (P2134-2139); a coded `ERR`'s raw text is rebuilt in the canonical
//! `errors.py:6` form, the parser having dropped the original spacing.

use super::super::wire::{Command, EngineErr, EngineLine as L, Ids, Last, Logprobs};
use super::allow::Allowance;
use super::tally::Tally;
use super::text_prompt;
use super::{
    last_of_done, raw_err_text, Core, End, EngineFacts, Input as I, Now, Output, Prompt, ReadNote, SessionError,
    SessionSpec, SlotBoard,
};

/// Why the engine goes when its silence ran out — Python's `silent_note` (process.py:2170-2173).
const LOST_STEP: &str = "the engine and the server lost step (engine_silence_s, 0 = wait forever)";

/// The solo path of `generate`: one request on the control channel (P2017-2163).
#[derive(Clone, Debug)]
pub struct SoloCore {
    state: SoloState,
    /// Whether the head was a GENT: `PT` lines count the prompt only with a text prompt (P2084).
    kind: Kind,
    can_stop: bool,
    allow: Allowance,
    /// The `P` line ahead of the next `T` line (P2078-2080, `lp`).
    lp: Option<Logprobs>,
    /// The soft stop: once its `STOP` went out the core keeps reading to the DONE (P2061).
    soft: Soft,
    /// The cancel event, checked where Python checks it (P2073, 2081-2082, 2096, 2108): no `Token`
    /// after it, but a `DONE`/`ERR` that still comes ends the request.
    cancel_seen: bool,
    tally: Tally,
}

/// Which head the request went out as (P2034-2047).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Ids,
    /// A GENT is in flight (P2026-2027).
    Text,
}

/// Whether the soft stop's `STOP` has gone out (P2058-2061).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Soft {
    NotSent,
    Sent,
}

/// Running → Draining (the `finally`) → Ended (design "Solo states").
#[derive(Clone, Copy, Debug, PartialEq)]
enum SoloState {
    Running,
    /// The drain's window: one fixed window from its start with `can_stop`, restarted per line
    /// without (P2141-2146, 2162-2163).
    Draining {
        per_line: bool,
    },
    Ended,
}

/// The line kinds the solo loop branches on; everything else is consumed quietly (P2117).
#[derive(Clone, Debug)]
enum SoloLine {
    Lp(Option<Logprobs>),
    Token(i64),
    Pt(i64),
    Pp(i64, i64, Option<f64>, Option<f64>),
    Pl(i64, i64, Option<f64>),
    Resume(i64),
    Done(Last),
    Err(EngineErr),
    Silence,
}

impl SoloCore {
    /// The request goes out: the one `Send` of the head (P2034-2047) with `spec.keys` already the
    /// sampling words (P2034), and the allowance stamped at `now` — the instant of the send.
    /// `prompt_len` is the id count, or `max(1, chars / 4)` for a GENT, the estimate
    /// `len(PromptText)` gives before a `PT` counts it (prompt.py:55-58, P2051).
    #[must_use]
    pub fn start(spec: &SessionSpec, facts: &EngineFacts, now: Now) -> (Self, Vec<Output>) {
        let cmd = match (&spec.prompt, spec.embeddings.as_ref()) {
            (Prompt::Ids(ids), None) => Command::Gen {
                max_new: spec.max_new,
                keys: spec.keys.clone(),
                ids: Ids::Plain(ids.clone()),
            },
            (Prompt::Ids(ids), Some(embeddings)) => Command::GenI {
                max_new: spec.max_new,
                keys: spec.keys.clone(),
                embeddings: embeddings.clone(),
                ids: Ids::Plain(ids.clone()),
            },
            (Prompt::Text(text), None) if facts.info.text_prompt => Command::GenT {
                max_new: spec.max_new,
                keys: spec.keys.clone(),
                clip: text.clip,
                plain: text.plain.clone(),
                cuts: text.cuts.clone(),
                body: text.body.clone(),
            },
            (Prompt::Text(_), _) => return ended_request(facts, now),
        };
        let (prompt_len, kind) = match &spec.prompt {
            Prompt::Ids(ids) => (i64::try_from(ids.len()).unwrap_or(i64::MAX), Kind::Ids),
            Prompt::Text(text) => (text_prompt_len(&text.body), Kind::Text),
        };
        let core = Self::new(facts, Allowance::solo(facts.silence_s, prompt_len, now), kind);
        (core, vec![Output::Send(cmd)])
    }

    fn new(facts: &EngineFacts, allow: Allowance, kind: Kind) -> Self {
        Self {
            state: SoloState::Running,
            kind,
            can_stop: facts.can_stop,
            allow,
            lp: None,
            soft: Soft::NotSent,
            cancel_seen: false,
            tally: Tally::default(),
        }
    }
}

/// The glue must resolve the text to ids first (P2024-2026): the core ends the request at once.
fn ended_request(facts: &EngineFacts, now: Now) -> (SoloCore, Vec<Output>) {
    let message = "the text prompt must be resolved to ids first: this engine cannot take it as a GENT".to_string();
    let mut core = SoloCore::new(facts, Allowance::solo(facts.silence_s, 0, now), Kind::Text);
    core.state = SoloState::Ended;
    (
        core,
        vec![Output::End(End::Error(SessionError::Request {
            raw: message.clone(),
            message,
        }))],
    )
}

impl Core for SoloCore {
    fn step(&mut self, now: Now, input: I, _board: &mut SlotBoard, out: &mut Vec<Output>) {
        match self.state {
            SoloState::Ended => {}
            SoloState::Running => self.step_running(now, input, out),
            SoloState::Draining { per_line } => self.step_draining(now, per_line, input, out),
        }
    }

    /// The earliest of the silence expiry, the next heartbeat and the drain window (invariant 5).
    fn deadline(&self) -> Option<Now> {
        match self.state {
            SoloState::Ended => None,
            SoloState::Running => earliest(self.allow.deadline(None), Some(self.allow.beat_deadline())),
            SoloState::Draining { .. } => self.allow.deadline(None),
        }
    }

    /// True only after the drain is over and the one `End` went out (invariant 1).
    fn finished(&self) -> bool {
        matches!(self.state, SoloState::Ended)
    }
}

impl SoloCore {
    fn step_running(&mut self, now: Now, input: I, out: &mut Vec<Output>) {
        // the loop head's deadline raise runs before anything the new input could do (P2064-2068):
        // nothing is listening any more — no STOP, no drain (P2067-2071).
        if self.allow.expired(now, None) {
            let why = format!(
                "the engine said nothing for {:.0} s during the request",
                self.allow.quiet(now)
            );
            self.end_silent(&why, out);
            return;
        }
        match input {
            I::Cancel => {
                // the poll sees the cancel event within 0.5 s (P2073): act at once, the next poll would —
                // no `Token` after it, the STOP-and-drain `finally` runs now (the T/PP/PL checks stay for
                // a cancel that arrives while a line is in flight).
                self.cancel_seen = true;
                self.enter_drain(now, out);
            }
            I::StopSoon => {
                if self.soft == Soft::NotSent {
                    if self.can_stop {
                        // STOP once, and keep reading: the windows under way still come (P2058-2066).
                        out.push(Output::Send(Command::Stop));
                        self.soft = Soft::Sent;
                    } else {
                        // an engine that cannot stop early ends like a cancel — but sends no STOP (P2060-2061).
                        self.enter_drain(now, out);
                    }
                }
            }
            I::ConsumerLeft => self.enter_drain(now, out), // the generator closes into the finally (P2133)
            I::Tick => {
                if self.cancel_seen {
                    self.enter_drain(now, out); // the poll timeout sees the cancel (P2073)
                } else if self.allow.beat_due(now) {
                    self.allow.beat(now);
                    out.push(Output::Heartbeat); // the 10 s heartbeat (P2077-2079)
                }
            }
            I::Eof => {
                self.state = SoloState::Ended;
                out.push(Output::End(End::Error(SessionError::Died))); // `line is None` (P2136-2138)
            }
            I::Ctl(line) => self.on_line(now, line, out),
            I::Slot(_) | I::Prompt(_) | I::BoardChanged => {} // the solo path reads none of these
        }
    }

    /// A line off the control channel (P2077-2132).  Every line counts as output: it moves `heard`
    /// and the heartbeat (P2077) — `P` and `RESUME` included.
    fn on_line(&mut self, now: Now, line: L, out: &mut Vec<Output>) {
        self.allow.heard(now);
        match solo_line(line) {
            SoloLine::Lp(lp) => self.lp = lp, // keep it for the next T (P2078-2080)
            SoloLine::Token(id) => {
                self.allow.on_token(); // the answer began (P2081)
                if self.cancel_seen {
                    self.enter_drain(now, out); // this T is not yielded (P2082)
                    return;
                }
                out.push(Output::Token {
                    id,
                    logprobs: self.lp.take(),
                });
            }
            SoloLine::Pt(n) if self.kind == Kind::Text => {
                self.allow.on_pt(n); // the engine counted the text (P2084-2089)
                                     // The count goes out BEFORE the heartbeat of P2090: a `Delta` already sent closes
                                     // the producer's count for good (`GenState::count_can_send`), and the heartbeat
                                     // sends one (TG1b-2). The PT's own `max_new` does not ride it.
                out.push(Output::Counted { n });
                out.push(Output::Heartbeat); // P2090: the heartbeat here skips the cancel check
            }
            SoloLine::Pp(read, total, ms, tok_s) => {
                self.allow.on_pp(read, tok_s.unwrap_or(0.0)); // P2093-2099
                out.push(Output::Progress(ReadNote::Read { read, total, ms }));
                if self.cancel_seen {
                    self.enter_drain(now, out); // P2096
                    return;
                }
                out.push(Output::Heartbeat); // a PP resets the 10 s wait, so heartbeat here (P2099)
            }
            SoloLine::Pl(position, total, ms) => {
                out.push(Output::Progress(ReadNote::Read {
                    read: position,
                    total,
                    ms,
                }));
                if self.cancel_seen {
                    self.enter_drain(now, out); // P2108
                    return;
                }
                out.push(Output::Heartbeat); // P2110
            }
            SoloLine::Resume(n) => {
                self.allow.on_resume(n); // the first chunk starts after the reused tokens (P2123-2128)
                out.push(Output::Progress(ReadNote::Cached { n }));
            }
            SoloLine::Done(last) => self.finish_done(last, out), // P2129-2131
            SoloLine::Err(err) => self.finish_err(&err, out),    // P2132
            // a PT without a text prompt, and every line the loop has no branch for (P2117).
            SoloLine::Pt(..) | SoloLine::Silence => {}
        }
    }

    /// The drain (P2140-2163): `heard` came from [`SoloCore::enter_drain`]; the DONE becomes `last`,
    /// an ERR or EOF ends quietly, and any other line is dropped — with STOP the whole drain has the
    /// one window of the current allow, without it each line restarts the window (P2141-2146, 2162).
    fn step_draining(&mut self, now: Now, per_line: bool, input: I, out: &mut Vec<Output>) {
        if self.allow.expired(now, None) {
            let why = format!(
                "the engine did not finish the request after it was stopped (STOP) within {:.0} s",
                self.allow.allow()
            );
            self.end_silent(&why, out);
            return;
        }
        match input {
            I::Ctl(line) => match solo_line(line) {
                SoloLine::Done(last) => self.finish_done(last, out), // P2157-2159
                // an ERR or EOF breaks without raising (P2161): the last seen stands.
                SoloLine::Err(_) => self.finish_done(self.tally.last.clone(), out),
                SoloLine::Lp(_)
                | SoloLine::Token(_)
                | SoloLine::Pt(..)
                | SoloLine::Pp(..)
                | SoloLine::Pl(..)
                | SoloLine::Resume(_)
                | SoloLine::Silence => {
                    if per_line {
                        self.allow.heard(now); // P2162-2163
                    }
                }
            },
            I::Eof => self.finish_done(self.tally.last.clone(), out), // `line is None` (P2161)
            I::Cancel | I::StopSoon | I::ConsumerLeft | I::Tick | I::Slot(_) | I::Prompt(_) | I::BoardChanged => {}
        }
    }

    /// The `finally` (P2133-2146): STOP when the engine can stop early, then the drain from now.
    fn enter_drain(&mut self, now: Now, out: &mut Vec<Output>) {
        if self.can_stop {
            out.push(Output::Send(Command::Stop)); // P2134-2139
        }
        self.allow.heard(now); // P2144
        self.state = SoloState::Draining {
            per_line: !self.can_stop,
        };
    }

    fn finish_done(&mut self, last: Last, out: &mut Vec<Output>) {
        self.tally.note_done(last); // `_parse_done` (P2130)
        self.state = SoloState::Ended;
        out.push(Output::End(End::Done {
            last: self.tally.last.clone(),
        }));
    }

    fn finish_err(&mut self, err: &EngineErr, out: &mut Vec<Output>) {
        // `request_err` (process_lines.py 155-167): a coded context ERR is the
        // request's - `context_kv_room` worded as a prompt over the context,
        // `context_overflow` / `context_no_room` with their fields as a
        // `ContextOverflow` - and a REQUEST_ERRS message is the request's
        // fault, anything else the engine's.  A GENT's coded context ERR is
        // shown in the server's words instead (`PromptText.explain`,
        // prompt.py 151-164, raised at P2136 with `text.explain(err)`);
        // every other error - and every error of an ids prompt - keeps the
        // engine's message.
        let raw = raw_err_text(err);
        let explained = if self.kind == Kind::Text {
            Some(text_prompt::explain(&raw).0)
        } else {
            None
        };
        let end = super::err_kind::classify_err(err, &raw, explained.as_deref());
        self.state = SoloState::Ended;
        out.push(Output::End(End::Error(end)));
    }

    /// The silence ran out: the engine is doomed — End(Silent) and the kill note, no STOP, no drain
    /// (P2064-2071, 2148-2156; invariant 5).
    fn end_silent(&mut self, why: &str, out: &mut Vec<Output>) {
        self.state = SoloState::Ended;
        out.push(Output::End(End::Error(SessionError::Silent(why.to_string()))));
        out.push(Output::KillEngine {
            reason: LOST_STEP.to_string(),
        });
    }
}

/// The solo branches of the wire kinds (P2078-2132); every other kind the loop has no branch for
/// (P2117: the reader logs it, the request ignores it).
fn solo_line(line: L) -> SoloLine {
    match line {
        L::Logprobs(lp) => SoloLine::Lp(lp),
        L::Token(id) => SoloLine::Token(id),
        L::Pt { n, .. } => SoloLine::Pt(n),
        L::Pp { read, total, ms, tok_s } => SoloLine::Pp(read, total, ms, tok_s),
        L::Pl {
            position, total, ms, ..
        } => SoloLine::Pl(position, total, ms),
        L::Resume(Some(n)) => SoloLine::Resume(n), // a malformed one moves nothing (P2124-2128)
        L::Done(done) => SoloLine::Done(last_of_done(&done)),
        L::Err(err) => SoloLine::Err(err),
        L::Ready { .. }
        | L::Info(_)
        | L::Video { .. }
        | L::AutoFlags(_)
        | L::Badm { .. }
        | L::Bwait(_)
        | L::Bt { .. }
        | L::Bp { .. }
        | L::Bdone(_)
        | L::Yielded { .. }
        | L::PromptHandle { .. }
        | L::PromptErr(_)
        | L::Pmatch { .. }
        | L::Vram(_)
        | L::Cache(_)
        | L::TraceOk(_)
        | L::TraceErr(_)
        | L::EncOk(_)
        | L::EncErr(_)
        | L::Conv(_)
        | L::Xslot(_)
        | L::Xmap(_)
        | L::Xgap(_)
        | L::Reused(_)
        | L::Resume(None)
        | L::Other(_) => SoloLine::Silence,
    }
}

/// `len(PromptText)` before the engine counted it: `max(1, len(text) // 4)` over the characters
/// (prompt.py:55-58, P2051).
fn text_prompt_len(body: &[u8]) -> i64 {
    let chars = i64::try_from(String::from_utf8_lossy(body).chars().count()).unwrap_or(i64::MAX);
    (chars / 4).max(1)
}

fn earliest(a: Option<Now>, b: Option<Now>) -> Option<Now> {
    a.into_iter().chain(b).min()
}
