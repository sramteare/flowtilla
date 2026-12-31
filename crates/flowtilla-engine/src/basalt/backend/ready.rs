//! The READY handshake and the two stdout reader threads.
//!
//! Python: `ProcessEngine.__init__`'s READY loop (`serve/engine/process.py`
//! P379-399) fed by `_ready_pump` (P496-511), and `_pump` (P513-588) once
//! READY came. Like the Python, the lines come from a thread up to READY so
//! the read can time out, and the READY pump hands the still-open pipe to
//! the pump thread that speaks `reader::route` from there on.
//!
//! The EOF reason is the Python's failure half (P406-431): the trailing
//! `ERR` line's text (`ReaderState::on_eof`), else the words "the engine
//! exited before it was ready"; the READY bound answers its own reason.

use std::collections::BTreeMap;
use std::io::BufRead;
use std::io::BufReader;
use std::process::ChildStdout;
use std::sync::mpsc::Sender;
use std::time::Duration;

use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};
use tokio::sync::watch;

use crate::basalt::metrics_agg::{InfoWords, InfoWordsCell};
use crate::basalt::wire;
use crate::basalt::wire_profile::{self, WireProfile};

use super::facts;
use super::lines::{deliver, RoutedLine, Sinks};
use super::owner::Command;
use super::owner_send;
use super::reader::{self, Dest, ReaderState};

/// How long the handshake waits for the READY pump to hand the pipe back
/// after it sent the READY line: the pump sends it right after the line and
/// does nothing in between, so this only covers a wedged scheduler.
const PIPE_BACK: Duration = Duration::from_secs(2);

/// What the READY line said.
pub(crate) struct ReadyOk {
    /// `READY <ctx>`: `self.max_context` (process.py:383).
    pub max_context: u32,
    /// `READY <ctx> [.. stop]`: `self.can_stop` (process.py:384).
    pub can_stop: bool,
    /// The `INFO ` facts merged before READY: `self.info` (process.py:381).
    pub info: BTreeMap<String, String>,
    /// The wire profile picked at READY from the engine's version: the
    /// pump and the session task run under it for the engine's life.
    pub wire_profile: WireProfile,
    /// The stdout pipe, positioned right after the READY line - the pump
    /// thread's start, where Python starts `self.pump` (process.py:479).
    pub pipe: BufReader<ChildStdout>,
    /// The control channel with the handshake's head read off; everything
    /// after READY is what R3 reads.
    pub control: UnboundedReceiver<RoutedLine>,
    /// Every line read before READY that `log_unparsed` would log (the
    /// `_ready_pump` half of P502-503, tested on every line, the routed
    /// ones included). The handshake thread holds no log path, so the
    /// start appends them - before anything else, on EVERY outcome.
    pub unparsed: Vec<String>,
}

/// Why the handshake did not see READY. `unparsed` is every line it read
/// that `log_unparsed` would log (P502-503): the handshake thread holds no
/// log path, so the lines ride out here and the start appends them - on
/// every outcome, READY included (see [`ReadyOk::unparsed`]).
pub(crate) enum HandshakeFail {
    /// `READY` never came within `ready_s` (process.py:406-407: the kill
    /// branch; here the caller runs the stop ladder).
    TimedOut { unparsed: Vec<String> },
    /// Output closed before READY: `reason` is the trailing `ERR` line's
    /// text, `None` when the last line was no `ERR` (process.py:425-429).
    Died {
        reason: Option<String>,
        unparsed: Vec<String>,
    },
    /// `READY` without a parsable context: Python's `int(f[1])`
    /// (process.py:383) raises; Rust refuses the start instead.
    NoContext { unparsed: Vec<String> },
    /// The READY pump died between its READY line and the pipe hand-back.
    NoPipe { unparsed: Vec<String> },
    /// READY came, but the engine's version is newer than every verified
    /// range (at or past the newest range's end) and the model did not set
    /// `allow-unverified-engine`: the start is refused with `message` - the
    /// gate's exact words, naming the reported version and the newest
    /// verified range - and the child ends as every other failed start's
    /// child does ([`super::start_fail`]).
    VersionGate {
        /// The refusal's exact text.
        message: String,
        unparsed: Vec<String>,
    },
}

/// `_ready_pump` (process.py:496-511): feed the lines up to READY to the
/// handshake, then hand the pipe back; the EOF reason goes out before the
/// control channel closes (`out.put(None)` after the last line, P502-511).
fn ready_pump(
    mut pipe: BufReader<ChildStdout>,
    control: UnboundedSender<RoutedLine>,
    pipe_back: &UnboundedSender<BufReader<ChildStdout>>,
    eof: &UnboundedSender<Option<String>>,
    wire_tap: Option<&std::sync::Arc<super::wire_tap::WireTap>>,
) {
    let mut state = ReaderState::default();
    let mut raw: Vec<u8> = Vec::new();
    loop {
        raw.clear();
        // The Python reads stdout as text with `encoding="utf-8",
        // errors="replace"` (process.py:355): lines split at the byte level
        // (no UTF-8 sequence holds a 0x0A) and decode lossily - an invalid
        // byte is U+FFFD, never the end of a live engine. EOF is 0 bytes
        // read; a read error ends the reader as Python's `except (OSError,
        // ValueError)` does (P507).
        let read: &[u8] = match pipe.read_until(b'\n', &mut raw) {
            Ok(_) => &raw,
            Err(_) => &[],
        };
        if read.is_empty() {
            // The pipe closed under us: the EOF reason first, then close
            // the queue (the `out.put(None)` of P510-511, as the channel's
            // EOF).
            let reason = state.on_eof();
            drop(control);
            let _ = eof.send(reason);
            return;
        }
        let line = String::from_utf8_lossy(&raw);
        state.note_line(&line);
        let text = wire::unframe(&line).to_string();
        if let Some(tap) = wire_tap {
            tap.stdout(&text);
        }
        let is_ready = text.starts_with("READY");
        // Routed with 0 slots before READY, as the brief asks: nothing can
        // reach a slot queue that does not exist yet.
        let routed = reader::route(&line, 0);
        if control
            .send(RoutedLine {
                text,
                dest: routed.dest,
            })
            .is_err()
        {
            // The start future is gone; its StopOnDrop ends the child.
            return;
        }
        if is_ready {
            // Done reading here (P505-506): the pipe's rest belongs to the
            // pump thread, started by the handshake's caller.
            let _ = pipe_back.send(pipe);
            return;
        }
    }
}

/// What the wire-profile pick needs off the start at the READY point: the
/// model the engine runs - the refusal's words name it - and the model's
/// `allow-unverified-engine` option, the override the pick honours.
pub(crate) struct VersionGateInput<'a> {
    /// The model's name ([`crate::backend::LaunchSpec::model`]).
    pub model: &'a str,
    /// The model's `allow-unverified-engine` option (the server reads it off
    /// the model's settings).
    pub allow_unverified_engine: bool,
}

/// The handshake: pump thread out, READY facts back. Reads the control
/// channel until `READY` within `ready_s` (the whole loop shares one
/// deadline, like `ready_deadline` at process.py:378). At READY the wire
/// profile pick weighs the engine's version against the verified ranges:
/// a version in a range is accepted under that range's protocol, and a
/// version newer than every range fails the start unless the model set
/// `allow-unverified-engine`.
#[allow(clippy::too_many_arguments)] // tools/lint-allows.toml: the handshake's eight distinct inputs
pub(crate) async fn handshake(
    stdout: ChildStdout,
    control_tx: &UnboundedSender<RoutedLine>,
    mut control_rx: UnboundedReceiver<RoutedLine>,
    ready_s: Duration,
    video_state: &watch::Sender<Option<String>>,
    words: &InfoWordsCell,
    gate: &VersionGateInput<'_>,
    not_understood: &super::not_understood::Cell,
    wire_tap: Option<std::sync::Arc<super::wire_tap::WireTap>>,
) -> Result<ReadyOk, HandshakeFail> {
    let (pipe_back_tx, mut pipe_back_rx) = unbounded_channel();
    let (eof_tx, mut eof_rx) = unbounded_channel();
    let pump_control = control_tx.clone();
    // The handle is dropped on purpose: the pump ends when the output ends
    // or the start future is gone (its StopOnDrop ends the child), exactly
    // like the Python daemon thread (`_ready_pump`, process.py:495).
    std::thread::spawn(move || {
        ready_pump(
            BufReader::new(stdout),
            pump_control,
            &pipe_back_tx,
            &eof_tx,
            wire_tap.as_ref(),
        );
    });
    let mut info = BTreeMap::new();
    // The lines `log_unparsed` would write to the engine log (the
    // `_ready_pump` half of P502-503: every line before READY is tested, the
    // routed ones included). The handshake holds no log path, so it keeps
    // them and the failed start appends them (see `HandshakeFail::unparsed`).
    let mut unparsed: Vec<String> = Vec::new();
    // The pre-READY `INFO` lines, raw: `wire_profile::profile_for` folds
    // them exactly as the replay folds a transcript's.
    let mut info_lines: Vec<String> = Vec::new();
    let deadline = tokio::time::Instant::now() + ready_s;
    let (context, can_stop) = loop {
        let left = deadline.saturating_duration_since(tokio::time::Instant::now());
        // The pump's EOF goes out on `eof` BEFORE its control sender drops,
        // and the caller's own sender keeps the control channel open, so the
        // EOF is read from `eof`, not from a closed control channel. `biased`
        // keeps lines already in flight ahead of the pump's closing.
        tokio::select! {
            biased;
            line = control_rx.recv() => match line {
                None => return Err(HandshakeFail::Died { reason: None, unparsed }),
                Some(line) => {
                    // EU2 fix 2: the one pre-READY counting place - every
                    // line read before READY is classified, not only the
                    // logged ones. Lines the handshake understands (INFO,
                    // READY, auto flags) classify as `None`.
                    note_not_understood(not_understood, gate.model, &line.text);
                    if reader::logged_unparsed(&line.text) {
                        unparsed.push(line.text.clone());
                    }
                    match line.dest {
                        // `auto flags:` is skipped here (process.py:377 relay).
                        Dest::Drop => {}
                        Dest::Info(facts) => {
                            for (key, value) in facts {
                                info.insert(key, value);
                            }
                            // TM9: the raw line into the adapter's words (process.py
                            // P394) - the BTreeMap above keeps lane A's strings, the
                            // words keep the order and the types.
                            words.send_modify(|held| held.update_line(&line.text));
                            info_lines.push(line.text.clone());
                        }
                        // Everything else is read from the line text, as the
                        // Python's READY loop does (process.py:379-386): a
                        // READY ends the wait, a VIDEO is kept, the rest is
                        // passed over.
                        Dest::Console | Dest::Conv | Dest::Trace | Dest::Cache | Dest::Wait | Dest::Fatal | Dest::Prompt | Dest::Slot(_) | Dest::Enc | Dest::Ctl => {
                            if line.text.starts_with("READY") {
                                // `f = line.split()` (process.py:382): the
                                // context is the second word, `stop` may
                                // follow it.
                                let words = wire::fields(&line.text);
                                break (
                                    words.get(1).and_then(|word| word.parse::<u32>().ok()),
                                    words.iter().skip(2).any(|word| *word == "stop"),
                                );
                            }
                            if line.text.starts_with("VIDEO ") {
                                // `self.video = line[6:].strip()` (process.py:380).
                                let kept = line.text["VIDEO ".len()..].trim().to_string();
                                video_state.send(Some(kept)).ok();
                            }
                        }
                    }
                }
            },
            reason = eof_rx.recv() => return Err(HandshakeFail::Died { reason: reason.flatten(), unparsed }),
            () = tokio::time::sleep(left) => return Err(HandshakeFail::TimedOut { unparsed }),
        }
    };
    let Some(max_context) = context else {
        return Err(HandshakeFail::NoContext { unparsed });
    };
    // The BUILD.json seed, before the READY overwrite moves `version`
    // (process.py P437-439): `profile_for` re-folds the INFO lines
    // over this seed, exactly as the replay folds a transcript's.
    let build_version = words.borrow().map().get("version").cloned();
    // The engine's own version (INFO engine=) beats the BUILD.json fallback
    // (process.py P437-439), at READY - after every pre-READY word is merged.
    words.send_modify(InfoWords::engine_override);
    // The wire profile (EU2 step A, PR2) at the same READY point: the
    // one `profile_for` pick the replay calls too. Newer without the
    // model's override: the start is refused and the child ends as
    // every other failed start's does; newer with it, or no usable
    // version: one warning each, the start goes on.
    let raw_version = words.borrow().ready_version();
    let info_refs: Vec<&str> = info_lines.iter().map(String::as_str).collect();
    let wire_profile = match pick_profile(
        gate.model,
        gate.allow_unverified_engine,
        &info_refs,
        build_version,
        raw_version.as_deref(),
    ) {
        Ok(profile) => profile,
        Err(message) => return Err(HandshakeFail::VersionGate { message, unparsed }),
    };
    let Ok(Some(pipe)) = tokio::time::timeout(PIPE_BACK, pipe_back_rx.recv()).await else {
        return Err(HandshakeFail::NoPipe { unparsed });
    };
    Ok(ReadyOk {
        max_context,
        can_stop,
        info,
        wire_profile,
        pipe,
        control: control_rx,
        unparsed,
    })
}

/// The READY wire-profile pick through the one
/// [`wire_profile::profile_for`](crate::basalt::wire_profile::profile_for)
/// the replay calls too, warning for a fallback (no usable version)
/// or an unverified start, and refusing a newer engine without the
/// model's override. `raw` is the version string as the words hold
/// it, for the fallback warning's words.
fn pick_profile(
    model: &str,
    allow_unverified: bool,
    info_lines: &[&str],
    build_version: Option<serde_json::Value>,
    raw: Option<&str>,
) -> Result<WireProfile, String> {
    let profile = match wire_profile::profile_for(info_lines, build_version, allow_unverified) {
        Ok(profile) => profile,
        Err(refusal) => return Err(refusal.message(model)),
    };
    if profile.fallback {
        tracing::warn!(
            model = %model,
            "engine version unknown ({}); fell back to the newest wire profile {}",
            raw.unwrap_or("none"),
            profile.protocol
        );
    } else if profile.unverified {
        let refusal = wire_profile::Refusal {
            version: profile.version.unwrap_or_default(),
        };
        tracing::warn!(
            model = %model,
            "{}; allow-unverified-engine is set on model {model}, so the start goes on",
            refusal.newer_text()
        );
    }
    Ok(profile)
}

/// EU2 fix 2: classify one line and count + warn it once, in the one
/// place for its phase (the handshake pre-READY, the pump post-READY).
fn note_not_understood(not_understood: &super::not_understood::Cell, model: &str, line: &str) {
    note_not_understood_profile(not_understood, model, line, true);
}

fn note_not_understood_profile(
    not_understood: &super::not_understood::Cell,
    model: &str,
    line: &str,
    pmatch_turn: bool,
) {
    match reader::not_understood_with(line, pmatch_turn) {
        Some(reader::NotUnderstood::Malformed) => {
            not_understood.note_malformed();
            tracing::warn!(model = %model, line = %line, "engine reply not understood");
        }
        Some(reader::NotUnderstood::UnknownWord) => {
            not_understood.note_unknown_word();
            tracing::warn!(model = %model, line = %line, "engine reply word not understood");
        }
        None => {}
    }
}

/// `_pump` (process.py:513-583) as a thread: route every line with the
/// engine's real slot count, stamp the two counters, put the line in its
/// queue, terminate and publish EOF on a fatal line, and close every queue
/// when the output ends (the `finally` at P574-583 - here: the senders'
/// drop).
#[allow(clippy::too_many_arguments)] // tools/lint-allows.toml: the pump's eight distinct inputs, as the handshake's
pub(crate) fn pump(
    mut pipe: BufReader<ChildStdout>,
    sinks: Sinks,
    batch_slots: usize,
    owner_ctl: &Sender<Command>,
    not_understood: &super::not_understood::Cell,
    model: &str,
    wire_profile: &WireProfile,
    wire_tap: Option<&std::sync::Arc<super::wire_tap::WireTap>>,
) {
    // What Python's `line` variable and its finally carry (P518, P575-578):
    // the last line read, kept as the trailing `ERR`'s text.
    let mut state = ReaderState::default();
    let mut raw: Vec<u8> = Vec::new();
    loop {
        raw.clear();
        // The byte-level line split and lossy decode of process.py:355
        // (`errors="replace"`): an invalid byte is U+FFFD and the reader
        // goes on; EOF is 0 bytes, a read error ends the reader as before.
        let read: &[u8] = match pipe.read_until(b'\n', &mut raw) {
            Ok(_) => &raw,
            Err(_) => &[],
        };
        if read.is_empty() {
            // Pipe closed (killed or exited): every queue sees EOF, the
            // owner thread's reap tick publishes the `Exited` state.
            break;
        }
        let line = String::from_utf8_lossy(&raw);
        state.note_line(&line);
        // `log_unparsed` (P520-521, the write half of P141-151): a line the
        // router parses as nothing of the protocol is the engine talking to
        // its log, and it goes there as it came. The pump thread holds no
        // log path, so the owner thread - the log's other writer - appends
        // it; the line keeps its own routing after this, exactly like the
        // Python's `continue`-less fall-through.
        if reader::logged_unparsed(&line) {
            let _ = owner_ctl.send(Command::LogUnparsed {
                line: wire::unframe(&line).to_string(),
            });
        }
        let text = wire::unframe(&line).to_string();
        if let Some(tap) = wire_tap {
            tap.stdout(&text);
        }
        // EU2 fix 2: the one post-READY counting place - every line is
        // classified once here, whether or not a request is alive, and the
        // line still routes below exactly as before.
        note_not_understood_profile(not_understood, model, &text, wire_profile.pmatch_turn);
        let routed = reader::route(&line, batch_slots);
        let fatal = matches!(routed.dest, Dest::Fatal);
        // The FATAL branch's `silent_note` (P546, P549), taken before the
        // text goes into the queue.
        let note = fatal.then(|| facts::fatal_note(&text));
        deliver(text, routed, &sinks);
        if let Some(note) = note {
            // `_pump`'s terminate branch (process.py:549-554): store the
            // note, end the engine and publish EOF - never a trailing line
            // after it.
            owner_send::stop_fatal(owner_ctl, note);
            break;
        }
    }
    // The `finally` half (P575-583): a trailing `ERR` is why the engine
    // exited, the way Python keeps it in `self.last_err` (P577-578), and it
    // goes to the owner thread so the death note can say "after it
    // reported: ..." (P657-658). Then dropping every sender is Python's
    // `q.put(None)` for the control, prompt, trace and every slot queue
    // (P579-583) - the EOF every receiver reads as `recv()` answering `None`.
    if let Some(err) = state.on_eof() {
        let _ = owner_ctl.send(Command::LastErr { text: err });
    }
    drop(sinks);
}
