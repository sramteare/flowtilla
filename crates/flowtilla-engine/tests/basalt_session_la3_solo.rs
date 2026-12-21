#![allow(clippy::unwrap_used, clippy::expect_used)]

//! LA3 run 2: the solo `SessionCore` (`solo.rs`, P2017-2163).
//!
//! - `solo_transcripts` replays the four `solo_*` transcripts: the `<` lines (after READY) feed the
//!   core as `Input::Ctl(EngineLine::parse(..))`, and the `Sends` must equal the `>` lines between
//!   `STATS` and `QUIT` byte for byte (the format: the README in tests/data/basalt/).
//! - `solo_invariants` is the seeded property test: a xorshift, 2000 seeds, the seed printed on
//!   failure, a scripted solo fake engine and an oracle that follows Python's own loop — invariants
//!   1, 2, 3 and 5 of the design, checked after every step.
//! - the Python cases: the silence and drain messages and the `REQUEST_ERRS` classification — the
//!   expected strings are `BASALT`'s own, quoted at the asserts (the run's report carries the
//!   harness output).

use std::collections::VecDeque;
use std::fs;
use std::time::Duration;

use flowtilla_engine::basalt::sampling::{sampling_words, Num, WireSampling};
use flowtilla_engine::basalt::session::allow::{HEARTBEAT_S, PP_CHUNK_MAX, PP_FLOOR_TOK_S, PP_SLACK};
use flowtilla_engine::basalt::session::solo::SoloCore;
use flowtilla_engine::basalt::session::{
    BatchFacts, Core, End, EngineFacts, InfoFacts, Input, Now, Output, Prompt, ReadNote, SessionError, SessionSpec,
    SlotBoard, TextPrompt,
};
use flowtilla_engine::basalt::wire::{Command, EngineLine, Last, Logprobs, REQUEST_ERRS};

#[path = "data/basalt_session_la3/xorshift.rs"]
mod xorshift;
use xorshift::XorShift;

fn t(secs: f64) -> Now {
    Now(Duration::from_secs_f64(secs))
}

fn secs(now: Now) -> f64 {
    now.0.as_secs_f64()
}

fn facts(can_stop: bool, silence_s: f64) -> EngineFacts {
    EngineFacts {
        can_stop,
        silence_s,
        info: InfoFacts::default(),
        eos_ids: Vec::new(),
        max_context: 4096,
        // P399/P436/P447: one READY names both figures - the same context.
        known_ctx: 4096,
        batch: BatchFacts::default(),
        slot_context: None,
        generation: 0,
    }
}

fn ids_spec(len: usize) -> SessionSpec {
    SessionSpec {
        prompt: Prompt::Ids(vec![3; len]),
        max_new: 10,
        keys: String::new(),
        embeddings: None,
        session: None,
        pin_session: false,
        last_slot: None,
    }
}

// ---------------------------------------------------------------------------------------------
// 1. Transcript replay (tests/data/basalt/transcripts/solo_*.txt)
// ---------------------------------------------------------------------------------------------

/// The `SessionSpec` the transcript's `# drives:` line describes: the ids are the bytes of the
/// `b'...'` literal, and the sampling `{temperature, top_p, top_k, seed, repetition_penalty}` goes
/// through `sampling_words` (the port of `ProcessEngine.sampling_keys`) exactly as the `basalt_wire`
/// test pins the golden.
fn spec_from_drives(drives: &str) -> SessionSpec {
    let open = drives.find("b'").unwrap() + 2;
    let close = open + drives[open..].find('\'').unwrap();
    let ids: Vec<i64> = drives.as_bytes()[open..close].iter().map(|&b| i64::from(b)).collect();
    let after = &drives[drives.find("'), ").unwrap() + 4..];
    let max_new: i64 = after[..after.find(',').unwrap()].trim().parse().unwrap();
    let keys = if drives.contains("temperature") {
        let s = WireSampling {
            temperature: Some(Num::Float(0.7)),
            top_p: Some(Num::Float(0.9)),
            top_k: Some(Num::Int(40)),
            seed: Some(Num::Int(7)),
            repetition_penalty: Some(Num::Float(1.1)),
            ..Default::default()
        };
        sampling_words(&s)
    } else {
        String::new()
    };
    SessionSpec {
        prompt: Prompt::Ids(ids),
        max_new,
        keys,
        embeddings: None,
        session: None,
        pin_session: false,
        last_slot: None,
    }
}

#[test]
fn solo_transcripts() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/basalt/transcripts");
    let mut bad: Vec<String> = Vec::new();
    let mut report: Vec<String> = Vec::new();
    for name in ["solo_greedy", "solo_sampling", "solo_cancel", "solo_windows_drafts"] {
        let text = fs::read_to_string(format!("{dir}/{name}.txt")).unwrap();
        let (mut drives, mut ready) = ("", "");
        let mut engine_lines: Vec<String> = Vec::new();
        let mut want_sends: Vec<String> = Vec::new();
        let mut between = false;
        for raw in text.lines() {
            if let Some(d) = raw.strip_prefix("# drives: ") {
                drives = d;
            } else if let Some(l) = raw.strip_prefix("< ") {
                if l.starts_with("READY ") {
                    ready = l;
                } else if !l.starts_with("INFO ") {
                    engine_lines.push(l.to_string());
                }
            } else if let Some(l) = raw.strip_prefix("> ") {
                if l == "STATS" {
                    between = true;
                    continue;
                }
                if l == "QUIT" {
                    between = false;
                    continue;
                }
                if between {
                    want_sends.push(l.to_string());
                }
            }
        }
        let parsed = EngineLine::parse(ready);
        let EngineLine::Ready { max_context, can_stop } = parsed else {
            panic!("{name}: READY parsed as {parsed:?}");
        };
        assert!(can_stop && max_context == 4096, "{name}: READY facts");
        let spec = spec_from_drives(drives);
        let mut board = SlotBoard::default();
        let mut now = t(1.0);
        let (mut core, start) = SoloCore::start(&spec, &facts(can_stop, 300.0), now); // P73's default
        let mut got_sends: Vec<String> = Vec::new();
        let mut tokens: Vec<i64> = Vec::new();
        let mut ends = 0;
        let mut end_last: Option<Last> = None;
        let mut out = start;
        let mut cancel_sent = false;
        loop {
            for o in out.drain(..) {
                match o {
                    Output::Send(cmd) => got_sends.push(cmd.to_line().trim_end_matches('\n').to_string()),
                    Output::Token { id, .. } => tokens.push(id),
                    Output::End(End::Done { last }) => {
                        ends += 1;
                        end_last = Some(last);
                    }
                    Output::End(End::Error(_)) => ends += 1,
                    Output::Note(_) => unreachable!("a solo core never notes a slot choice"),
                    Output::Heartbeat | Output::Progress(_) | Output::Counted { .. } | Output::KillEngine { .. } => {}
                }
            }
            let input = if name == "solo_cancel" && tokens.len() == 3 && !cancel_sent {
                cancel_sent = true;
                Input::Cancel // the scenario: cancel set after the 3rd token
            } else if core.finished() || engine_lines.is_empty() {
                break;
            } else {
                now = t(secs(now) + 0.001);
                Input::Ctl(EngineLine::parse(&engine_lines.remove(0)))
            };
            core.step(now, input, &mut board, &mut out);
        }
        if got_sends != want_sends {
            bad.push(format!("{name}: sends\n  got  {got_sends:?}\n  want {want_sends:?}"));
        }
        if ends != 1 || !core.finished() {
            bad.push(format!("{name}: ends {ends}, finished {}", core.finished()));
        }
        let want_tokens: Vec<i64> = transcript_t_ids(&text, name == "solo_cancel");
        if tokens != want_tokens {
            bad.push(format!("{name}: tokens {tokens:?}, want {want_tokens:?}"));
        }
        if name == "solo_cancel" {
            let last = end_last.clone().unwrap();
            if last.generated != Some(4) || last.prompt_tokens != Some(9) || last.finish.as_deref() != Some("cancel") {
                bad.push(format!("{name}: end last {last:?}"));
            }
        }
        report.push(format!(
            "{name}: {} Sends == the '>' lines, {} Tokens, exactly one End, finished",
            got_sends.len(),
            tokens.len()
        ));
    }
    for line in &report {
        println!("transcript replay: {line}");
    }
    assert!(bad.is_empty(), "transcript replay:\n{}", bad.join("\n"));
}

/// The `< T` ids of the transcript: all of them, or up to the cancel — the `T` the STOP answers was
/// never yielded.
fn transcript_t_ids(text: &str, up_to_cancel: bool) -> Vec<i64> {
    let mut ids = Vec::new();
    for raw in text.lines() {
        if up_to_cancel && raw == "> STOP" {
            break;
        }
        if let Some(l) = raw.strip_prefix("< T ") {
            ids.push(l.trim().parse::<i64>().unwrap());
        }
    }
    if up_to_cancel {
        ids.truncate(3);
    }
    ids
}

// ---------------------------------------------------------------------------------------------
// 2. The property test: solo_invariants
// ---------------------------------------------------------------------------------------------

/// What one step must emit, by kind (the `Last` payload of a Done is checked on the real output).
#[derive(Clone, Debug, PartialEq)]
enum Exp {
    SendHead,
    Stop,
    Token(i64, Option<Logprobs>),
    Heartbeat,
    Note(String),
    Progress(ReadNote),
    /// The engine counted the prompt (TG1b-2): a solo core answers it only for a `PT` line,
    /// which no script of this file writes - so the oracle never wants one, and a core that
    /// emits one here fails the comparison instead of dropping it.
    Counted(i64),
    Silent(String),
    Kill,
    Died,
    ReqErr,
    EngErr,
    DoneEnd,
}

fn explain(out: &[Output]) -> Vec<Exp> {
    out.iter()
        .map(|o| match o {
            Output::Send(Command::Stop) => Exp::Stop,
            Output::Send(_) => Exp::SendHead,
            Output::Token { id, logprobs } => Exp::Token(*id, logprobs.clone()),
            Output::Heartbeat => Exp::Heartbeat,
            Output::Note(s) => Exp::Note(s.clone()),
            Output::Progress(n) => Exp::Progress(n.clone()),
            Output::Counted { n } => Exp::Counted(*n),
            Output::KillEngine { .. } => Exp::Kill,
            Output::End(End::Error(SessionError::Silent(m))) => Exp::Silent(m.clone()),
            Output::End(End::Error(SessionError::Died)) => Exp::Died,
            // A coded context ERR (v0.10.0 request_err) is the request's fault.
            Output::End(End::Error(SessionError::Request { .. } | SessionError::ContextOverflow { .. })) => Exp::ReqErr,
            Output::End(End::Error(SessionError::Engine { .. })) => Exp::EngErr,
            Output::End(End::Done { .. }) => Exp::DoneEnd,
        })
        .collect()
}

/// The scripted solo fake engine: answers the GEN with N tokens — some with a `P` line ahead, and a
/// `RESUME`/`PP`/`PL` before the first when scripted — and then a DONE, a request `ERR` or an
/// engine `ERR`.  It honours one STOP with a short DONE.  `t_written` counts the `T` lines the
/// engine wrote: the DONE's generated count.
struct Fake {
    pending: VecDeque<String>,
    t_written: usize,
    stop_taken: bool,
}

impl Fake {
    fn script(rng: &mut XorShift, prompt_len: usize) -> Self {
        let n = usize::try_from(rng.below(9)).unwrap_or(0); // 0..8 tokens
        let with_p = rng.flip();
        let with_read = rng.flip();
        let ending = rng.below(6);
        let mut fake = Self {
            pending: VecDeque::new(),
            t_written: 0,
            stop_taken: false,
        };
        if with_read {
            if rng.flip() {
                fake.pending.push_back("RESUME 3".to_string());
            }
            fake.pending.push_back("PP 10 20 100.0 100.0".to_string());
            if rng.flip() {
                fake.pending.push_back("PL 5 20 50.0 100.0".to_string());
            }
        }
        for i in 0..n {
            if with_p && (i == 0 || rng.flip()) {
                fake.pending.push_back(format!("P {} -0.5 7 -1.25", 1000 + i));
            }
            fake.pending.push_back(format!("T {}", 1000 + i));
            fake.t_written += 1;
        }
        fake.pending.push_back(match ending {
            0 => "ERR the sampler exploded".to_string(),
            1 => "ERR sampling rate is out of range".to_string(),
            2 => "ERR context_no_room prompt=5200 context=4096: the prompt cannot fit".to_string(),
            _ => format!("DONE {} {prompt_len} 1.0 2.0 length 0 0 0", fake.t_written),
        });
        fake
    }

    /// The engine saw the STOP: the windows under way end and a short DONE follows — after the
    /// lines it had already written, which the drain still reads.
    fn on_stop(&mut self) {
        if self.stop_taken {
            return;
        }
        self.stop_taken = true;
        self.pending
            .push_back(format!("DONE {} 9 1.0 1.0 cancel 0 0 0", self.t_written));
    }
}

#[derive(Clone, Copy, PartialEq)]
enum OPhase {
    Running,
    Draining,
    Ended,
}

/// The soft stop: with the word STOP goes out once (P2058); without it the oracle drains like a
/// cancel and no Token may follow (P2060-2061).
#[derive(Clone, Copy, PartialEq)]
enum OSoft {
    NotSent,
    StopSent,
    StoppedEarly,
}

/// The oracle: Python's loop followed by hand from the same P-lines solo.rs cites — not by the
/// core's code.
struct Oracle {
    phase: OPhase,
    can_stop: bool,
    silence: f64,
    allow: f64,
    heard: f64,
    beat: f64,
    read_to: i64,
    soft: OSoft,
    cancel_seen: bool,
    lp: Option<Logprobs>,
    ends: usize,
    tokens_after_end: usize,
    tokens_after_cancel: usize,
    stop_without_can_stop: usize,
    t_dropped_running: usize, // the T carrying the cancel (P2081-2082)
    t_after_drain: usize,     // T lines the drain dropped
    done_generated: Option<i64>,
}

impl Oracle {
    fn new(can_stop: bool, silence: f64, start: f64, prompt_len: i64) -> Self {
        let capped = i32::try_from(prompt_len.min(PP_CHUNK_MAX)).unwrap_or(0);
        let allow = if silence > 0.0 {
            silence + f64::from(capped) / PP_FLOOR_TOK_S
        } else {
            0.0
        };
        Self {
            phase: OPhase::Running,
            can_stop,
            silence,
            allow,
            heard: start,
            beat: start,
            read_to: 0,
            soft: OSoft::NotSent,
            cancel_seen: false,
            lp: None,
            ends: 0,
            tokens_after_end: 0,
            tokens_after_cancel: 0,
            stop_without_can_stop: 0,
            t_dropped_running: 0,
            t_after_drain: 0,
            done_generated: None,
        }
    }

    fn expired(&self, now: f64) -> bool {
        self.allow > 0.0 && now >= self.heard + self.allow
    }

    fn deadline(&self) -> Option<f64> {
        match self.phase {
            OPhase::Ended => None,
            OPhase::Draining => (self.allow > 0.0).then_some(self.heard + self.allow),
            OPhase::Running => {
                let sil = (self.allow > 0.0).then_some(self.heard + self.allow);
                Some(match sil {
                    Some(s) => s.min(self.beat + HEARTBEAT_S),
                    None => self.beat + HEARTBEAT_S,
                })
            }
        }
    }

    /// Fold this step's real outputs into the invariant tallies.
    fn count_got(&mut self, got: &[Exp]) {
        for e in got {
            match e {
                Exp::Stop if !self.can_stop => self.stop_without_can_stop += 1,
                Exp::Token(..) => {
                    if self.ends > 0 {
                        self.tokens_after_end += 1;
                    }
                    if self.cancel_seen || self.soft == OSoft::StoppedEarly {
                        self.tokens_after_cancel += 1;
                    }
                }
                Exp::DoneEnd | Exp::Silent(_) | Exp::Died | Exp::ReqErr | Exp::EngErr => self.ends += 1,
                Exp::SendHead
                | Exp::Stop
                | Exp::Heartbeat
                | Exp::Note(_)
                | Exp::Progress(_)
                | Exp::Counted(..)
                | Exp::Kill => {}
            }
        }
    }

    /// Fold this step's real outputs into the invariant tallies, then say what the step had to
    /// emit, moving the Python replica along.
    fn expect(&mut self, now: f64, input: &Input, got: &[Exp]) -> Vec<Exp> {
        self.count_got(got);
        let mut want = Vec::new();
        match self.phase {
            OPhase::Ended => return want, // no output at all after the one End
            OPhase::Running if self.expired(now) => {
                want.push(Exp::Silent(format!(
                    "the engine said nothing for {:.0} s during the request",
                    now - self.heard
                )));
                want.push(Exp::Kill);
                self.phase = OPhase::Ended;
                return want;
            }
            OPhase::Draining if self.expired(now) => {
                want.push(Exp::Silent(format!(
                    "the engine did not finish the request after it was stopped (STOP) within {:.0} s",
                    self.allow
                )));
                want.push(Exp::Kill);
                self.phase = OPhase::Ended;
                return want;
            }
            OPhase::Running | OPhase::Draining => {}
        }
        match input {
            Input::Cancel => {
                if self.phase == OPhase::Running {
                    self.cancel_seen = true;
                    self.drain(now, &mut want); // the next poll sees the event (P2073, P2134-2146)
                }
            }
            Input::StopSoon => {
                if self.phase == OPhase::Running && self.soft == OSoft::NotSent {
                    if self.can_stop {
                        self.soft = OSoft::StopSent;
                        want.push(Exp::Stop);
                    } else {
                        self.soft = OSoft::StoppedEarly;
                        self.drain(now, &mut want); // ends like a cancel, sends no STOP (P2060-2061)
                    }
                }
            }
            Input::ConsumerLeft => {
                if self.phase == OPhase::Running {
                    self.drain(now, &mut want);
                }
            }
            Input::Tick => {
                if self.phase == OPhase::Running {
                    if self.cancel_seen {
                        self.drain(now, &mut want); // the poll timeout sees the cancel (P2073)
                    } else if now - self.beat >= HEARTBEAT_S {
                        self.beat = now;
                        want.push(Exp::Heartbeat);
                    }
                }
            }
            Input::Eof => match self.phase {
                OPhase::Running => {
                    want.push(Exp::Died);
                    self.phase = OPhase::Ended;
                }
                OPhase::Draining => {
                    want.push(Exp::DoneEnd); // `line is None` breaks quietly (P2161)
                    self.phase = OPhase::Ended;
                }
                OPhase::Ended => {}
            },
            Input::Ctl(line) => self.line(now, line, &mut want),
            Input::Slot(_) | Input::Prompt(_) | Input::BoardChanged => {}
        }
        want
    }

    fn drain(&mut self, now: f64, want: &mut Vec<Exp>) {
        if self.can_stop {
            want.push(Exp::Stop);
        }
        self.heard = now; // the drain's `heard = time.monotonic()` (P2144)
        self.phase = OPhase::Draining;
    }

    fn line(&mut self, now: f64, line: &EngineLine, want: &mut Vec<Exp>) {
        match self.phase {
            OPhase::Ended => {}
            OPhase::Draining => self.drain_line(now, line, want),
            OPhase::Running => {
                self.heard = now; // every line counts as output (P2077)
                self.beat = now;
                self.running_line(now, line, want);
            }
        }
    }

    /// The drain loop (P2152-2163): DONE ends with its parse, ERR or EOF finish quietly, any
    /// other line only moves `heard` when there was no STOP.
    fn drain_line(&mut self, now: f64, line: &EngineLine, want: &mut Vec<Exp>) {
        match line {
            EngineLine::Done(d) => {
                self.done_generated = Some(d.generated);
                want.push(Exp::DoneEnd);
                self.phase = OPhase::Ended;
            }
            EngineLine::Err(_) => {
                want.push(Exp::DoneEnd);
                self.phase = OPhase::Ended;
            }
            EngineLine::Token(_) => {
                self.t_after_drain += 1; // the drain reads it and drops it (P2152-2163)
                if !self.can_stop {
                    self.heard = now; // without STOP each line restarts the window (P2162-2163)
                }
            }
            EngineLine::Logprobs(_)
            | EngineLine::Pt { .. }
            | EngineLine::Pp { .. }
            | EngineLine::Pl { .. }
            | EngineLine::Resume(_)
            | EngineLine::Ready { .. }
            | EngineLine::Info(_)
            | EngineLine::Video { .. }
            | EngineLine::AutoFlags(_)
            | EngineLine::Badm { .. }
            | EngineLine::Bwait(_)
            | EngineLine::Bt { .. }
            | EngineLine::Bp { .. }
            | EngineLine::Bdone(_)
            | EngineLine::Yielded { .. }
            | EngineLine::PromptHandle { .. }
            | EngineLine::PromptErr(_)
            | EngineLine::Pmatch { .. }
            | EngineLine::Vram(_)
            | EngineLine::Cache(_)
            | EngineLine::TraceOk(_)
            | EngineLine::TraceErr(_)
            | EngineLine::EncOk(_)
            | EngineLine::EncErr(_)
            | EngineLine::Conv(_)
            | EngineLine::Xslot(_)
            | EngineLine::Xmap(_)
            | EngineLine::Xgap(_)
            | EngineLine::Reused(_)
            | EngineLine::Other(_) => {
                if !self.can_stop {
                    self.heard = now; // without STOP each line restarts the window (P2162-2163)
                }
            }
        }
    }

    /// The answer arm: what the running loop makes of a line (P2077-2110).
    fn running_line(&mut self, now: f64, line: &EngineLine, want: &mut Vec<Exp>) {
        match line {
            EngineLine::Logprobs(lp) => lp.clone_into(&mut self.lp), // P2078-2080
            EngineLine::Token(id) => {
                self.allow = self.silence; // P2081
                if self.cancel_seen {
                    self.t_dropped_running += 1;
                    self.drain(now, want); // this T is not yielded (P2082)
                } else {
                    want.push(Exp::Token(*id, self.lp.take()));
                }
            }
            EngineLine::Pp { read, total, ms, tok_s } => {
                let (read, total) = (*read, *total);
                let ms = *ms;
                let rate = tok_s.unwrap_or(0.0);
                let chunk = read - self.read_to;
                self.read_to = read;
                if self.silence > 0.0 && rate > 0.0 && chunk > 0 {
                    self.allow = self
                        .silence
                        .max(PP_SLACK * f64::from(i32::try_from(chunk).unwrap_or(0)) / rate);
                }
                want.push(Exp::Progress(ReadNote::Read { read, total, ms }));
                if self.cancel_seen {
                    self.drain(now, want); // P2096
                } else {
                    want.push(Exp::Heartbeat); // P2099
                }
            }
            EngineLine::Pl {
                position, total, ms, ..
            } => {
                let (position, total, ms) = (*position, *total, *ms);
                want.push(Exp::Progress(ReadNote::Read {
                    read: position,
                    total,
                    ms,
                }));
                if self.cancel_seen {
                    self.drain(now, want); // P2108
                } else {
                    want.push(Exp::Heartbeat); // P2110
                }
            }
            EngineLine::Resume(Some(n)) => {
                self.read_to = *n;
                want.push(Exp::Progress(ReadNote::Cached { n: *n }));
            }
            EngineLine::Done(d) => {
                self.done_generated = Some(d.generated);
                self.phase = OPhase::Ended;
                want.push(Exp::DoneEnd);
            }
            EngineLine::Err(e) => {
                self.phase = OPhase::Ended;
                want.push(if e.request { Exp::ReqErr } else { Exp::EngErr });
            }
            EngineLine::Pt { .. } // the id-prompt requests of this test never see the tokenizer
            | EngineLine::Ready { .. }
            | EngineLine::Info(_)
            | EngineLine::Video { .. }
            | EngineLine::AutoFlags(_)
            | EngineLine::Badm { .. }
            | EngineLine::Bwait(_)
            | EngineLine::Bt { .. }
            | EngineLine::Bp { .. }
            | EngineLine::Bdone(_)
            | EngineLine::Yielded { .. }
            | EngineLine::PromptHandle { .. }
            | EngineLine::PromptErr(_)
            | EngineLine::Pmatch { .. }
            | EngineLine::Vram(_)
            | EngineLine::Cache(_)
            | EngineLine::TraceOk(_)
            | EngineLine::TraceErr(_)
            | EngineLine::EncOk(_)
            | EngineLine::EncErr(_)
            | EngineLine::Conv(_)
            | EngineLine::Xslot(_)
            | EngineLine::Xmap(_)
            | EngineLine::Xgap(_)
            | EngineLine::Reused(_)
            | EngineLine::Resume(None)
            | EngineLine::Other(_) => {}
        }
    }
}

#[test]
fn solo_invariants() {
    let seeds = 2000u64;
    let started = std::time::Instant::now();
    for seed in 0..seeds {
        if let Err(why) = one_seed(seed) {
            panic!("seed {seed}: {why}");
        }
    }
    println!(
        "solo_invariants: {seeds} seeds in {:.3} s",
        started.elapsed().as_secs_f64()
    );
}

fn deliver(line: &str, delivered_t: &mut Vec<i64>) -> Input {
    let parsed = EngineLine::parse(line);
    if let EngineLine::Token(id) = &parsed {
        delivered_t.push(*id);
    }
    Input::Ctl(parsed)
}

/// Everything one seeded run mutates, so a step is one call.
struct Sweep {
    core: SoloCore,
    oracle: Oracle,
    board: SlotBoard,
    out: Vec<Output>,
    yielded: Vec<i64>,
    now: f64,
}

impl Sweep {
    /// Deliver `input` at the run's `now`, demand that the core answers exactly what the oracle
    /// says, and record the yielded Tokens.
    fn step_both(&mut self, input: &Input) -> Result<Vec<Exp>, String> {
        let now = self.now;
        self.core.step(t(now), input.clone(), &mut self.board, &mut self.out);
        let gotv = explain(&self.out);
        let want = self.oracle.expect(now, input, &gotv);
        if gotv != want {
            return Err(format!("at now {now}: input {input:?}: got {gotv:?}, oracle {want:?}"));
        }
        for o in self.out.drain(..) {
            if let Output::Token { id, .. } = o {
                self.yielded.push(id);
            }
        }
        Ok(gotv)
    }
}

/// The scheduler's next input: half the time a scripted engine line, else a clock or control
/// event; time steps of 0-15 s, biased to the core's own deadline.
fn next_input(
    rng: &mut XorShift,
    fake: &mut Fake,
    core: &SoloCore,
    delivered_t: &mut Vec<i64>,
    now: &mut f64,
) -> Input {
    if !fake.pending.is_empty() && rng.below(100) < 50 {
        let line = fake.pending.pop_front().unwrap_or_default();
        return deliver(&line, delivered_t);
    }
    match rng.below(10) {
        0..=3 => Input::Tick,
        4..=6 => {
            let dl = core.deadline().map_or(*now, secs).max(*now);
            *now += match rng.below(3) {
                0 => dl - *now + 0.005,
                1 => (dl - *now).max(0.0) - 0.001,
                _ => f64::from(u32::try_from(rng.below(15000)).unwrap_or(0)) / 1000.0,
            };
            Input::Tick
        }
        7 => Input::Cancel,
        8 => Input::StopSoon,
        _ => {
            if rng.flip() {
                Input::ConsumerLeft
            } else {
                Input::Eof
            }
        }
    }
}

fn one_seed(seed: u64) -> Result<(), String> {
    let mut rng = XorShift(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let can_stop = rng.flip();
    let silence = [0.0, 1.0, 300.0][usize::try_from(rng.below(3)).unwrap_or(0)];
    let prompt_len = 3 + i64::try_from(rng.below(6)).unwrap_or(0);
    let prompt_len_us = usize::try_from(prompt_len).unwrap_or(0);
    let spec = SessionSpec {
        max_new: 20,
        ..ids_spec(prompt_len_us)
    };
    let now = 100.0f64;
    let (core, start) = SoloCore::start(&spec, &facts(can_stop, silence), t(now));
    if explain(&start) != vec![Exp::SendHead] {
        return Err("the start must send the head once".to_string());
    }
    let mut fake = Fake::script(&mut rng, prompt_len_us);
    let mut sw = Sweep {
        core,
        oracle: Oracle::new(can_stop, silence, now, prompt_len),
        board: SlotBoard::default(),
        out: Vec::new(),
        yielded: Vec::new(),
        now,
    };
    let mut delivered_t: Vec<i64> = Vec::new();
    let mut steps = 0;
    while !sw.core.finished() && steps < 400 {
        steps += 1;
        // invariant 5: deadline() is exactly the expiry, never later (checked before the step).
        let (got_dl, want_dl) = (sw.core.deadline().map(secs), sw.oracle.deadline());
        let close = match (got_dl, want_dl) {
            (Some(x), Some(y)) => (x - y).abs() < 1e-6,
            (None, None) => true,
            _ => false,
        };
        if !close {
            return Err(format!(
                "{steps}: deadline {got_dl:?}, oracle {want_dl:?} at now {}",
                sw.now
            ));
        }
        let input = next_input(&mut rng, &mut fake, &sw.core, &mut delivered_t, &mut sw.now);
        let gotv = sw.step_both(&input)?;
        if gotv.contains(&Exp::Stop) {
            fake.on_stop(); // the engine honours it once: a short DONE
        }
    }
    // drive it to its end: the script always ends with DONE or ERR, and EOF closes any open drain.
    let mut eof_sent = false;
    for _ in 0..200 {
        if sw.core.finished() {
            break;
        }
        let input = if let Some(line) = fake.pending.pop_front() {
            deliver(&line, &mut delivered_t)
        } else if !eof_sent {
            eof_sent = true;
            Input::Eof
        } else {
            sw.now += 20.0;
            Input::Tick
        };
        sw.step_both(&input)?;
    }
    if !sw.core.finished() {
        return Err("never finished".to_string());
    }
    if sw.core.deadline().is_some() {
        return Err("a finished core still wants a wake-up".to_string());
    }
    // invariant 1: exactly one End, and nothing after it.
    if sw.oracle.ends != 1 || sw.oracle.tokens_after_end != 0 {
        return Err(format!(
            "{} ends, {} after it",
            sw.oracle.ends, sw.oracle.tokens_after_end
        ));
    }
    // invariant 2: the Tokens are a prefix of the delivered T ids; none after a cancel or after a
    // StopSoon on a !can_stop engine; and the STOP never goes to an engine without the word.
    if sw.yielded.len() > delivered_t.len() || sw.yielded != delivered_t[..sw.yielded.len()] {
        return Err(format!("tokens {:?} not a prefix of {delivered_t:?}", sw.yielded));
    }
    if sw.oracle.tokens_after_cancel != 0 {
        return Err("token after a cancel".to_string());
    }
    if sw.oracle.stop_without_can_stop != 0 {
        return Err("STOP sent to a !can_stop engine".to_string());
    }
    // invariant 3: DONE's generated count vs the Tokens — the engine holds prompt + yielded - 1:
    // it counted exactly the T lines it wrote, and the core dropped only what Python drops (the T
    // that carried the cancel, and the lines the drain discarded).
    if let Some(g) = sw.oracle.done_generated {
        let dropped = sw.oracle.t_dropped_running + sw.oracle.t_after_drain;
        let g_us = usize::try_from(g).unwrap_or(0);
        if g_us != delivered_t.len() || sw.yielded.len() + dropped != delivered_t.len() {
            return Err(format!(
                "held: generated {g}, yielded {}, dropped {dropped}, delivered {}",
                sw.yielded.len(),
                delivered_t.len()
            ));
        }
    }
    // a finished core is mute (invariant 1 again, from the other side).
    let mute_now = sw.now;
    sw.core.step(t(mute_now + 5.0), Input::Tick, &mut sw.board, &mut sw.out);
    if !sw.out.is_empty() || !sw.core.finished() {
        return Err("a finished core spoke".to_string());
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// 3. The Python cases
// ---------------------------------------------------------------------------------------------

// The silence message. Python's own answers (the report quotes the harness):
//   'the engine said nothing for 10 s during the request'   (elapsed 10.4)
//   'the engine said nothing for 31 s during the request'   (elapsed 30.6)
#[test]
fn silence_message_matches_python() {
    for (allow, t0, tick, want) in [
        (
            10.0f64,
            100.0f64,
            110.4f64,
            "the engine said nothing for 10 s during the request",
        ),
        (30.0, 30.0, 60.6, "the engine said nothing for 31 s during the request"),
    ] {
        let mut board = SlotBoard::default();
        let (mut core, _) = SoloCore::start(&ids_spec(0), &facts(true, allow), t(t0));
        let mut out = Vec::new();
        core.step(t(tick), Input::Tick, &mut board, &mut out);
        let msgs: Vec<String> = out
            .iter()
            .filter_map(|o| {
                let Output::End(End::Error(SessionError::Silent(m))) = o else {
                    return None;
                };
                Some(m.clone())
            })
            .collect();
        assert_eq!(msgs, vec![want.to_string()], "allow {allow}");
        assert!(
            out.iter().any(|o| matches!(o, Output::KillEngine { .. })),
            "the silent end also asks for the kill (design: the error plus KillEngine)"
        );
        assert!(
            !out.iter().any(|o| matches!(o, Output::Send(_))),
            "the silent end sends no STOP (P2068-2071)"
        );
    }
}

// The drain message: Python's
//   'the engine did not finish the request after it was stopped (STOP) within 30 s'
#[test]
fn drain_message_matches_python() {
    let mut board = SlotBoard::default();
    let (mut core, _) = SoloCore::start(&ids_spec(0), &facts(true, 30.0), t(0.0));
    let mut out = Vec::new();
    core.step(t(1.0), Input::Ctl(EngineLine::parse("T 5")), &mut board, &mut out);
    core.step(t(2.0), Input::Cancel, &mut board, &mut out);
    core.step(t(2.0), Input::Tick, &mut board, &mut out); // the poll timeout sees it: STOP, drain window 30 from 2.0
    assert!(out.contains(&Output::Send(Command::Stop)));
    out.clear();
    core.step(t(20.0), Input::Ctl(EngineLine::parse("T 6")), &mut board, &mut out);
    assert!(out.is_empty(), "with STOP the drain window is the one fixed window");
    core.step(t(32.001), Input::Tick, &mut board, &mut out);
    let msgs: Vec<String> = out
        .iter()
        .filter_map(|o| {
            let Output::End(End::Error(SessionError::Silent(m))) = o else {
                return None;
            };
            Some(m.clone())
        })
        .collect();
    assert_eq!(
        msgs,
        vec!["the engine did not finish the request after it was stopped (STOP) within 30 s".to_string()]
    );
    assert!(core.finished());
}

#[test]
fn allow_zero_drain_waits_forever() {
    // `allow == 0` means wait forever (P2141, 2145): even the STOP's drain never times out.
    let mut board = SlotBoard::default();
    let (mut core, _) = SoloCore::start(&ids_spec(0), &facts(true, 0.0), t(0.0));
    let mut out = Vec::new();
    core.step(t(1.0), Input::Cancel, &mut board, &mut out);
    core.step(t(1.0), Input::Tick, &mut board, &mut out); // the poll timeout sees the cancel
    assert!(out.contains(&Output::Send(Command::Stop)));
    out.clear();
    core.step(t(1.0e9), Input::Tick, &mut board, &mut out);
    assert!(out.is_empty() && !core.finished());
    assert_eq!(core.deadline(), None);
}

// The `REQUEST_ERRS` classification (process_lines.py 155-167). The harness ran `request_err(err)`
// in BASALT for every prefix plus an engine error: each prefix raises ValueError (the request's
// fault, a 400); "the sampler exploded" raises EngineError (a 500). A coded `context_no_room`
// with its fields is a `ContextOverflow` (process_lines.py 165-166) - a 400, not an engine
// error (the v0.10.0 answer, pinned by tools/err_kind_fixtures.py).
#[test]
fn request_errs_classification() {
    let mut bad: Vec<String> = Vec::new();
    for prefix in REQUEST_ERRS {
        let line = format!("ERR {prefix}explains why");
        let (end, raw) = one_err_end(&line);
        if !matches!(end, SessionError::Request { .. }) {
            bad.push(format!("{prefix:?}: {end:?}"));
        }
        if raw != format!("{prefix}explains why") {
            bad.push(format!("{prefix:?}: raw {raw:?}"));
        }
    }
    let (end, raw) = one_err_end("ERR the sampler exploded");
    if !matches!(end, SessionError::Engine { .. }) || raw != "the sampler exploded" {
        bad.push(format!("engine error: {end:?} raw {raw:?}"));
    }
    let (end, raw) = one_err_end("ERR context_no_room prompt=5200 context=4096: the prompt cannot fit");
    if !matches!(&end, SessionError::ContextOverflow { prompt: 5200, context: 4096, max_new: None, message, .. } if message == "the prompt cannot fit")
    {
        bad.push(format!("coded: {end:?}"));
    }
    if raw != "context_no_room prompt=5200 context=4096: the prompt cannot fit" {
        bad.push(format!("coded raw: {raw:?}"));
    }
    assert!(bad.is_empty(), "ERR classification:\n{}", bad.join("\n"));
}

fn one_err_end(line: &str) -> (SessionError, String) {
    let mut board = SlotBoard::default();
    let (mut core, _) = SoloCore::start(&ids_spec(0), &facts(true, 0.0), t(0.0));
    let mut out = Vec::new();
    core.step(t(0.1), Input::Ctl(EngineLine::parse(line)), &mut board, &mut out);
    for o in out {
        if let Output::End(End::Error(e)) = o {
            let (SessionError::Request { raw, .. }
            | SessionError::Engine { raw, .. }
            | SessionError::ContextOverflow { raw, .. }) = &e
            else {
                panic!("not an ERR end: {e:?}");
            };
            let raw = raw.clone();
            return (e, raw);
        }
    }
    panic!("no End for {line:?}");
}

// ---------------------------------------------------------------------------------------------
// 4. The deterministic cases the plants aim at
// ---------------------------------------------------------------------------------------------

/// Plant 4: a `P` line counts as output — it moves the silence window (P2077).
#[test]
fn p_line_moves_the_window() {
    let mut board = SlotBoard::default();
    let (mut core, _) = SoloCore::start(&ids_spec(0), &facts(true, 5.0), t(0.0));
    let mut out = Vec::new();
    core.step(t(4.9), Input::Ctl(EngineLine::parse("P 9 -0.25")), &mut board, &mut out);
    out.clear();
    core.step(t(9.5), Input::Tick, &mut board, &mut out); // 4.9 + 5.0 > 9.5: not silent yet
    assert!(out.is_empty(), "a P line must reset the window");
    core.step(t(9.9), Input::Tick, &mut board, &mut out); // the window from the P line ends
    assert!(matches!(
        out.first(),
        Some(Output::End(End::Error(SessionError::Silent(_))))
    ));
}

/// Plant 4b: with `can_stop` the whole drain gets ONE window from its start (P2141-2146); without
/// it every line restarts the window (P2162-2163).
#[test]
fn the_drain_window_is_one_window_when_can_stop() {
    let mut board = SlotBoard::default();
    let (mut core, _) = SoloCore::start(&ids_spec(0), &facts(true, 30.0), t(0.0));
    let mut out = Vec::new();
    core.step(t(2.0), Input::ConsumerLeft, &mut board, &mut out); // STOP at 2.0, window ends 32.0
    out.clear();
    core.step(t(20.0), Input::Ctl(EngineLine::parse("T 8")), &mut board, &mut out);
    assert!(out.is_empty(), "a T inside the STOP's window yields nothing");
    core.step(t(32.001), Input::Tick, &mut board, &mut out);
    assert!(matches!(
        out.first(),
        Some(Output::End(End::Error(SessionError::Silent(_))))
    ));

    let (mut core, _) = SoloCore::start(&ids_spec(0), &facts(false, 30.0), t(0.0));
    let mut out = Vec::new();
    core.step(t(2.0), Input::ConsumerLeft, &mut board, &mut out); // no STOP; per-line windows
    assert!(out.is_empty(), "no STOP word, no STOP");
    out.clear();
    core.step(t(20.0), Input::Ctl(EngineLine::parse("T 8")), &mut board, &mut out);
    core.step(t(32.001), Input::Tick, &mut board, &mut out); // the window now ends at 50.0
    assert!(out.is_empty(), "the line moved the window: 32 s of quiet is not 30");
    core.step(t(50.001), Input::Tick, &mut board, &mut out);
    assert!(matches!(
        out.first(),
        Some(Output::End(End::Error(SessionError::Silent(_))))
    ));
}

/// Plant 6: `StopSoon` on a `!can_stop` engine ends like a cancel but sends NO STOP (P2060-2061);
/// with the word it sends STOP once and keeps reading.
#[test]
fn stopsoon_to_an_engine_without_the_stop_word_sends_nothing() {
    let mut board = SlotBoard::default();
    let (mut core, _) = SoloCore::start(&ids_spec(0), &facts(false, 300.0), t(0.0));
    let mut out = Vec::new();
    core.step(t(1.0), Input::StopSoon, &mut board, &mut out);
    assert!(out.is_empty(), "no STOP, and no End yet: the drain runs");
    core.step(t(2.0), Input::Ctl(EngineLine::parse("T 4")), &mut board, &mut out);
    assert!(out.is_empty(), "no Token after a StopSoon on a !can_stop engine");
    core.step(
        t(3.0),
        Input::Ctl(EngineLine::parse("DONE 1 0 1.0 1.0 length 0 0 0")),
        &mut board,
        &mut out,
    );
    assert!(matches!(out.first(), Some(Output::End(End::Done { .. }))));

    let (mut core, _) = SoloCore::start(&ids_spec(0), &facts(true, 300.0), t(0.0));
    let mut out = Vec::new();
    core.step(t(1.0), Input::StopSoon, &mut board, &mut out);
    assert_eq!(out, vec![Output::Send(Command::Stop)]);
    out.clear();
    core.step(t(1.1), Input::StopSoon, &mut board, &mut out);
    assert!(out.is_empty(), "the soft stop sends STOP once (P2058)");
    core.step(t(1.2), Input::Ctl(EngineLine::parse("T 4")), &mut board, &mut out);
    assert_eq!(
        out,
        vec![Output::Token { id: 4, logprobs: None }],
        "the windows already under way still come (P2020-2022)"
    );
}

/// Plant 1: the `T` on which the cancel was seen is not yielded (P2081-2082); the DONE that still
/// comes ends the drain, and the request ends Done (the generator just ends, P2140-2163).
#[test]
fn cancel_on_a_t_line_yields_nothing_and_drains() {
    let mut board = SlotBoard::default();
    let (mut core, _) = SoloCore::start(&ids_spec(0), &facts(true, 300.0), t(0.0));
    let mut out = Vec::new();
    core.step(t(1.0), Input::Ctl(EngineLine::parse("T 1")), &mut board, &mut out);
    assert_eq!(out, vec![Output::Token { id: 1, logprobs: None }]);
    out.clear();
    // Fix 0 (run 3): the Cancel itself drains — the STOP goes with it (P2073, P2134), no Tick
    // and no line has to come, and the T that follows the drain goes no further (P2152-2156).
    core.step(t(1.1), Input::Cancel, &mut board, &mut out);
    assert_eq!(out, vec![Output::Send(Command::Stop)], "the STOP comes with the Cancel");
    out.clear();
    core.step(t(1.2), Input::Ctl(EngineLine::parse("T 2")), &mut board, &mut out);
    assert!(out.is_empty(), "the drain reads T 2 and drops it, no Token");
    out.clear();
    core.step(
        t(1.3),
        Input::Ctl(EngineLine::parse("DONE 2 0 1.0 1.0 cancel 0 0 0")),
        &mut board,
        &mut out,
    );
    assert!(matches!(out.first(), Some(Output::End(End::Done { .. }))));
    assert!(core.finished());
}

#[test]
fn a_text_prompt_that_cannot_go_as_gent_ends_at_start() {
    let spec = SessionSpec {
        prompt: Prompt::Text(TextPrompt {
            body: b"hi there friend".to_vec(),
            plain: Vec::new(),
            cuts: Vec::new(),
            clip: false,
        }),
        max_new: 4,
        keys: String::new(),
        embeddings: None,
        session: None,
        pin_session: false,
        last_slot: None,
    };
    let (core, out) = SoloCore::start(&spec, &facts(true, 0.0), t(0.0));
    assert!(core.finished(), "no GENT: the request ends at once");
    assert_eq!(out.len(), 1);
    let Output::End(End::Error(SessionError::Request { message, raw })) = &out[0] else {
        panic!("{:?}", out[0]);
    };
    assert!(message.contains("resolved to ids first"), "{message}");
    assert_eq!(message, raw);
    // embeddings with a text prompt: the same answer even when the engine can tokenize (P2025).
    let mut f = facts(true, 0.0);
    f.info.text_prompt = true;
    let with_embeddings = SessionSpec {
        embeddings: Some("/m/e.bin".to_string()),
        ..spec.clone()
    };
    let (core, _) = SoloCore::start(&with_embeddings, &f, t(0.0));
    assert!(core.finished());
}

/// The GENT estimate `max(1, len(text) // 4)` (prompt.py:55-58) sizes the first allowance.
#[test]
fn gent_allowance_uses_the_char_estimate() {
    let spec = SessionSpec {
        prompt: Prompt::Text(TextPrompt {
            body: "hi there friend".as_bytes().to_vec(),
            plain: Vec::new(),
            cuts: Vec::new(),
            clip: false,
        }),
        max_new: 4,
        keys: String::new(),
        embeddings: None,
        session: None,
        pin_session: false,
        last_slot: None,
    };
    let mut f = facts(true, 8.0);
    f.info.text_prompt = true;
    let mut board = SlotBoard::default();
    let (mut core, out) = SoloCore::start(&spec, &f, t(10.0));
    assert!(matches!(out.first(), Some(Output::Send(Command::GenT { .. }))));
    // 15 chars // 4 = 3 ids of floor time: the expiry is 10 + 8 + 3/50 = 18.06 (P2051).
    let got = core.deadline().unwrap();
    assert!((secs(got) - 18.06).abs() < 1e-6, "{:?}", core.deadline());
    let mut o = Vec::new();
    core.step(t(18.1), Input::Tick, &mut board, &mut o);
    assert!(matches!(
        o.first(),
        Some(Output::End(End::Error(SessionError::Silent(_))))
    ));
    // and with no text at all: max(1, 0) = one id of floor time.
    let empty = SessionSpec {
        prompt: Prompt::Text(TextPrompt {
            body: Vec::new(),
            plain: Vec::new(),
            cuts: Vec::new(),
            clip: false,
        }),
        ..spec.clone()
    };
    let (core, _) = SoloCore::start(&empty, &f, t(10.0));
    let got = core.deadline().unwrap();
    assert!((secs(got) - 18.02).abs() < 1e-6);
}

/// Invariant 5 directly: `now >= deadline()` means the NEXT step is the End(Silent), `now <` never,
/// and `deadline()` names the exact expiry (P2064-2068, P2051).
#[test]
fn deadline_is_the_exact_silence_expiry() {
    let mut board = SlotBoard::default();
    let (mut core, _) = SoloCore::start(&ids_spec(400), &facts(true, 300.0), t(5.0));
    assert_eq!(core.deadline(), Some(t(15.0))); // the heartbeat comes before 5 + 300 + 400/50
    let mut out = Vec::new();
    core.step(t(14.999), Input::Tick, &mut board, &mut out);
    assert!(out.is_empty(), "the heartbeat never comes early");
    core.step(t(15.0), Input::Tick, &mut board, &mut out);
    assert_eq!(out, vec![Output::Heartbeat]);
    // the heartbeat keeps coming every 10 s (P2069-2071) until the silence expiry becomes the earlier
    // deadline: beats at 15, 25, ... , 305, then the window itself at 5 + 300 + min(400, 32768)/50.
    for k in 2..=30 {
        assert_eq!(core.deadline(), Some(t(5.0 + 10.0 * f64::from(k))));
        out.clear();
        core.step(t(5.0 + 10.0 * f64::from(k)), Input::Tick, &mut board, &mut out);
        assert_eq!(out, vec![Output::Heartbeat]);
    }
    assert_eq!(core.deadline(), Some(t(313.0))); // silence + min(400, PP_CHUNK_MAX) / 50 (P2051)
    out.clear();
    core.step(t(312.999), Input::Tick, &mut board, &mut out);
    assert!(out.is_empty(), "the silent end never comes early");
    core.step(t(313.0), Input::Tick, &mut board, &mut out);
    assert!(matches!(
        out.first(),
        Some(Output::End(End::Error(SessionError::Silent(_))))
    ));
    assert_eq!(core.deadline(), None);
    assert!(core.finished());
}

/// Fix 0 (run 3): on a silent engine the `Cancel` itself sends the STOP in the same step — Python's
/// loop polls the cancel event every 0.5 s (P2073), so the STOP must not wait for a `Tick`.
#[test]
fn cancel_on_a_silent_engine_sends_stop_in_the_same_step() {
    let mut board = SlotBoard::default();
    let (mut core, _) = SoloCore::start(&ids_spec(4), &facts(true, 300.0), t(0.0));
    let mut out = Vec::new();
    core.step(t(1.0), Input::Cancel, &mut board, &mut out);
    assert_eq!(out, vec![Output::Send(Command::Stop)], "the STOP goes with the Cancel");
    assert!(!core.finished(), "the drain is open, not ended");
    // the drain window runs from the Cancel, not from a later Tick (P2144): its expiry ends Silent.
    let drain_end = core.deadline().unwrap(); // 1.0 + 300 + 4/50 (P2051, P2141)
    assert!((secs(drain_end) - 301.08).abs() < 1e-6, "{drain_end:?}");
    out.clear();
    core.step(t(301.09), Input::Tick, &mut board, &mut out);
    assert!(matches!(
        out.first(),
        Some(Output::End(End::Error(SessionError::Silent(_))))
    ));
    // without the stop word the Cancel still drains at once, and sends nothing (P2060-2061).
    let (mut core, _) = SoloCore::start(&ids_spec(4), &facts(false, 300.0), t(0.0));
    let mut out = Vec::new();
    core.step(t(1.0), Input::Cancel, &mut board, &mut out);
    assert!(out.is_empty(), "an engine without the word gets no STOP");
    assert!(!core.finished(), "and it drains per line from the Cancel");
}
