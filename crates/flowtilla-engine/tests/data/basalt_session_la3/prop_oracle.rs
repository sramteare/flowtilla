//! The oracle of the LA3 run 6d batch property test (`basalt_session_la3_batch_prop.rs`):
//! a shadow of each `BatchCore`'s OBSERVABLE state - which read is open, which slot it
//! claims, which silence window runs - plus the design's invariants 1-5, each check
//! citing its P-lines (`logs/briefs/DESIGN-session-core.md`).  It follows the P-lines the
//! core cites, not its code: the phase is derived from what the core sends and which line
//! was fed to it, the windows from `allow.rs` and the P1083/P1757 `max(heard,
//! batch_progress)` rule, and the holds from the accounting of P1797-P1801, P1563-P1570
//! and P1249.  The per-input checks are in [`super::prop_invar`] and [`super::prop_slot`],
//! the shadow's moves in [`super::prop_move`].

use std::time::Duration;

use flowtilla_engine::basalt::session::allow::Allowance;
use flowtilla_engine::basalt::session::{End, Input, Now, Output, SessionError, SlotBoard};
use flowtilla_engine::basalt::wire::Command;

use super::prop_invar::{check_ctl_line, Ctx, RunSend};
use super::prop_move::{check_close_entry, check_events, move_shadow, note_flags};
use super::prop_slot::{check_board, check_sends, check_silence, check_slot_line};

/// `Now` plus seconds (`batch.rs`'s helper, restated for the oracle).
pub(crate) fn plus(now: Now, secs: f64) -> Now {
    Now(now.0 + Duration::from_secs_f64(secs))
}

/// The shadow of what the engine is doing with the request - the phases of P1487 plus the
/// ends' drains and releases, as seen from the outside.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ph {
    /// `PROMPT` held, its reply awaited (P1883-1907).
    Hold,
    /// no engine read open: the control wait, the slot wait, the room wait (P1345+).
    Ctl,
    /// the `PMATCH` reply drain (P1916-1938).
    Match,
    /// a `GEN`/`SGEN` control read (P1510-1550).
    Solo,
    /// the `BGEN` admission control read (P1677-1694).
    Admit,
    /// the `phase == "slot"` stream (P1745-1818).
    Stream,
    /// the consumer-left drain to the `DONE` (P1827-1829).
    DrainSolo,
    /// the consumer-left drain to the `BADM`/`BWAIT` (P1830-1832).
    DrainAdmit,
    /// the release drain after the `BSTOP` (P1189-1265).
    Release,
    /// the background drain after the request already ended (P1261-1265).
    Bg,
    /// the one `End` went and everything is free.
    Ended,
}

/// The request's standing event flags (the `events.cancel`/`events.stop_soon` of P1080).
#[derive(Clone, Copy, Default)]
pub(crate) struct Ev {
    pub(crate) cancel: bool,
    pub(crate) stop_soon: bool,
}

/// The flags of the open CONTROL read: its one STOP (P1078) and whether it holds a slot.
#[derive(Clone, Copy, Default)]
pub(crate) struct Rst {
    pub(crate) stop_sent: bool,
    pub(crate) solo_slot: bool,
}

/// The flags of the stream episode: its `stop_sent` (P1766) and the go-solo switch (P1793).
#[derive(Clone, Copy, Default)]
pub(crate) struct Str {
    pub(crate) stream_stop: bool,
    pub(crate) going: bool,
}

pub struct Sess {
    pub(crate) name: String,
    pub(crate) ph: Ph,
    /// the hold's `since` (P1902).
    pub(crate) since: Now,
    /// the drain/stream/release window's `heard` (P1173, P1750, P1206).
    pub(crate) heard: Now,
    /// the release's `until` of the cancel's 2 s wait (P1257).
    pub(crate) until: Option<Now>,
    /// the `CtlRun` allowance of the open control read (P1076-1079).
    pub(crate) allow: Option<Allowance>,
    pub(crate) ev: Ev,
    pub(crate) rst: Rst,
    pub(crate) str: Str,
    /// the slot this request claims (P1607) or parks its solo read in (P1505).
    pub(crate) slot: Option<usize>,
    /// the `YIELDED <slot>` noted on the open read (P1524).
    pub(crate) yield_slot: Option<usize>,
    pub(crate) gen0: i64,
    pub(crate) stream_n: i64,
    pub(crate) tail: i64,
    pub(crate) ends: usize,
    pub(crate) yielded: usize,
    /// tokens the core's `out` grew with but did not yield: the cancelled stream's windows
    /// (P1783-P1788).
    pub(crate) dropped: usize,
    /// the ids this session yielded, in order: invariant 2 compares them with `Fake::sent`
    /// (design lines 60-62).
    pub(crate) yielded_ids: Vec<i64>,
    /// the tokens the open control read yielded with the cancel flag already set: at most
    /// the one T that carried the STOP (design 62; P1113-P1116).
    pub(crate) ctl_tok_after_cancel: usize,
    /// the `n` of the engine's `PROMPT <handle> <n>` reply (fb.py:53): the `n` of P1471.
    pub(crate) prompt_n: i64,
    /// the `len(extra)` of P1471: the tokens an earlier run of this request generated, set
    /// as P1582 and P1815 set `extra`.
    pub(crate) extra_len: i64,
    /// a `ConsumerLeft` remembered in a no-yield phase (`_hold_prompt` P1883-P1914, `_meet`
    /// P1921-P1938): it lands on entering the next yield state (the r6e rule).
    pub(crate) pending_close: bool,
    /// the read figure of the `YIELDED <slot> <read>` noted on the open read (P1524).
    pub(crate) yield_read: Option<i64>,
    pub(crate) handle: i64,
    pub(crate) run_size: i64,
    pub(crate) run0: usize,
}

impl Sess {
    fn new(name: String, now: Now) -> Self {
        Self {
            name,
            ph: Ph::Hold,
            since: now,
            heard: now,
            until: None,
            allow: None,
            ev: Ev::default(),
            rst: Rst::default(),
            str: Str::default(),
            slot: None,
            yield_slot: None,
            gen0: 0,
            stream_n: 0,
            tail: 0,
            ends: 0,
            yielded: 0,
            dropped: 0,
            yielded_ids: Vec::new(),
            ctl_tok_after_cancel: 0,
            prompt_n: 0,
            extra_len: 0,
            pending_close: false,
            yield_read: None,
            handle: 0,
            run_size: 0,
            run0: 0,
        }
    }

    /// `out`'s length: what the core generated, yielded or not (P1445).
    pub(crate) fn out_len(&self) -> i64 {
        let n = self.yielded + self.dropped;
        i64::try_from(n).unwrap_or(i64::MAX)
    }

    /// The oracle's own `size()` (P1471: `n + len(extra)`): the fake's `PROMPT <h> <n>`
    /// count (fb.py:53) plus the tokens the oracle counted into the request's conversation
    /// (P1582, P1815) - never the core's `size()`.
    pub(crate) fn osz(&self) -> i64 {
        self.prompt_n + self.extra_len
    }

    /// The instant the current state's silence window expires; `None` waits forever
    /// (invariant 5: `deadline()` is never later than this).
    pub(crate) fn exp(&self, silence: f64, progress: Option<Now>) -> Option<Now> {
        match self.ph {
            Ph::Hold => (silence > 0.0).then(|| plus(self.since, silence)),
            Ph::Match | Ph::DrainSolo | Ph::DrainAdmit => (silence > 0.0).then(|| plus(self.heard, silence)),
            Ph::Solo | Ph::Admit => self.allow.as_ref().and_then(|a| a.deadline(progress)),
            Ph::Stream => (silence > 0.0).then(|| plus(progress.map_or(self.heard, |p| p.max(self.heard)), silence)),
            // the release WAKES at its `until`: the drain loops `while monotonic() < end`
            // (P1211) and caps its wait at `end - monotonic()` (P1217); the silence window
            // is the second cap (P1218-P1219). With no `until` the wait is open-ended and
            // no timed wake exists (P1212-P1216).
            Ph::Release => {
                let sil = (silence > 0.0).then(|| plus(self.heard, silence));
                match self.until {
                    Some(u) => Some(sil.map_or(u, |w| w.min(u))),
                    None => sil,
                }
            }
            Ph::Bg => (silence > 0.0).then(|| plus(self.heard, silence)),
            Ph::Ctl | Ph::Ended => None,
        }
    }
}

/// One stepped core as the oracle sees it: the step's input, the core's AFTER state and
/// the ids the fake has sent this session so far (invariant 2's expected list, design
/// lines 60-62).
pub(crate) struct Obs<'a> {
    pub i: usize,
    pub now: Now,
    pub input: &'a Input,
    pub outs: &'a [Output],
    pub board: &'a SlotBoard,
    pub sent: &'a [i64],
    pub finished: bool,
}

pub struct Oracle {
    silence: f64,
    sess: Vec<Sess>,
}

impl Oracle {
    pub fn new(names: &[String], silence: f64, now: Now) -> Self {
        Self {
            silence,
            sess: names.iter().cloned().map(|n| Sess::new(n, now)).collect(),
        }
    }

    /// `BatchCore::start` sent the hold and nothing else (P1430).
    pub fn started(outs: &[Output]) -> Result<(), String> {
        if outs.len() != 1 {
            return Err(format!(
                "start emitted {} outputs, one hold expected (P1883)",
                outs.len()
            ));
        }
        if matches!(&outs[0], Output::Send(Command::PromptI { .. } | Command::Prompt { .. })) {
            Ok(())
        } else {
            Err(format!("start emitted {:?}, not the held prompt", outs[0]))
        }
    }

    pub fn ends(&self, i: usize) -> usize {
        self.sess[i].ends
    }

    pub fn exp_of(&self, i: usize, board: &SlotBoard) -> Option<Now> {
        self.sess[i].exp(self.silence, board.progress_at)
    }

    /// Fold one step into the oracle: every invariant that step can decide, then move the
    /// shadow along.
    pub fn step(&mut self, o: &Obs<'_>) -> Result<(), String> {
        let (i, now, input, board) = (o.i, o.now, o.input, o.board);
        let prev = self.sess[i].ph;
        let sends: Vec<&Command> = o
            .outs
            .iter()
            .filter_map(|out| if let Output::Send(c) = out { Some(c) } else { None })
            .collect();
        let stop_out = sends.iter().any(|c| matches!(c, Command::Stop));
        let n_bstop = sends.iter().filter(|c| matches!(c, Command::BStop { .. })).count();
        let kill = o.outs.iter().any(|x| matches!(x, Output::KillEngine { .. }));
        let n_end = o.outs.iter().filter(|x| matches!(x, Output::End(_))).count();
        let n_tok = o.outs.iter().filter(|x| matches!(x, Output::Token { .. })).count();
        let silent_end = o
            .outs
            .iter()
            .any(|x| matches!(x, Output::End(End::Error(SessionError::Silent(_)))));
        let run = if sends
            .iter()
            .any(|c| matches!(c, Command::SGen { .. } | Command::SGenI { .. }))
        {
            RunSend::Solo
        } else if sends.iter().any(|c| {
            matches!(
                c,
                Command::Gen { .. } | Command::GenI { .. } | Command::BGen { .. } | Command::BGenI { .. }
            )
        }) {
            RunSend::Batch
        } else {
            RunSend::None
        };

        note_flags(&mut self.sess[i], input);
        check_invariant_1(&mut self.sess[i], i, prev, now, o.outs, n_end, n_tok)?;
        check_invariant_2(&mut self.sess[i], i, prev, now, o.sent, o.outs, n_tok)?;
        self.sess[i].yielded += n_tok;
        let ctx = Ctx {
            i,
            prev,
            now,
            board,
            n_end,
            n_bstop,
            stop_out,
            run,
            silent_out: kill || silent_end,
        };
        check_events(&mut self.sess[i], &ctx, input)?;
        check_ctl_line(&mut self.sess[i], &ctx, input)?;
        check_close_entry(&mut self.sess[i], &ctx, input, &sends)?;
        check_slot_line(&mut self.sess[i], &ctx, input)?;
        check_silence(&self.sess[i], self.silence, &ctx, input)?;
        check_sends(&self.sess[i], &ctx, &sends)?;
        move_shadow(&mut self.sess[i], self.silence, &ctx, input, &sends, o.finished)?;
        check_board(&self.sess, board)
    }
}

/// Invariants 1 and 2: the ended session is mute, ends once, yields nothing after its
/// `End`, and what one step may yield at all (P2048, P2156-P2163, P1101-P1106, P1783-P1789).
fn check_invariant_1(
    s: &mut Sess,
    i: usize,
    prev: Ph,
    now: Now,
    outs: &[Output],
    n_end: usize,
    n_tok: usize,
) -> Result<(), String> {
    if prev == Ph::Ended && !outs.is_empty() {
        return Err(tag(i, prev, now, "the ended session spoke"));
    }
    if prev == Ph::Bg && outs.iter().any(|x| !matches!(x, Output::KillEngine { .. })) {
        return Err(tag(
            i,
            prev,
            now,
            "the background drain sent more than the silence kill (P1261-1265)",
        ));
    }
    s.ends += n_end;
    if s.ends > 1 {
        return Err(tag(i, prev, now, "two Ends for one session (invariant 1)"));
    }
    if s.ends > 0 && n_tok > 0 {
        return Err(tag(i, prev, now, "a Token after the End (invariant 1)"));
    }
    Ok(())
}

/// Invariant 2 (design lines 60-62): what a session yields is a PREFIX, IN ORDER, of the
/// T/BT ids the fake sent it (fb.py writes them to one stdout in order: the `T` of
/// fb.py:238, the `BT` window of fb.py:118), and the phases that drop a window yield
/// nothing: the cancelled stream `continue`s before its `yield t` (P1784-P1789), the
/// release and background drains only count the tail (P1234-P1240), and a control read
/// yields at most the one T that carried the cancel - the STOP rides that token (P1113-P1116).
fn check_invariant_2(
    s: &mut Sess,
    i: usize,
    prev: Ph,
    now: Now,
    sent: &[i64],
    outs: &[Output],
    n_tok: usize,
) -> Result<(), String> {
    s.yielded_ids.extend(outs.iter().filter_map(|o| match o {
        Output::Token { id, .. } => Some(*id),
        Output::Send(_)
        | Output::Heartbeat
        | Output::Note(_)
        | Output::Progress(_)
        | Output::Counted { .. }
        | Output::KillEngine { .. }
        | Output::End(_) => None,
    }));
    let k = s.yielded_ids.len();
    if k > sent.len() || s.yielded_ids.as_slice() != &sent[..k] {
        return Err(tag(
            i,
            prev,
            now,
            &format!(
                "the yielded tokens are not the first {k} T/BT ids the fake sent this session (invariant 2, design 60-62; fb.py:118, 238)"
            ),
        ));
    }
    if n_tok > 0 {
        if prev == Ph::Stream && s.ev.cancel {
            return Err(tag(
                i,
                prev,
                now,
                "a token came from the slot phase after the Cancel (design 62: P1784-P1788 `continue`s before the `yield t`)",
            ));
        }
        if matches!(prev, Ph::Release | Ph::Bg) {
            return Err(tag(
                i,
                prev,
                now,
                "the release/background drain yielded a token (P1234-P1240 only counts the tail)",
            ));
        }
        if matches!(prev, Ph::Solo | Ph::Admit) && s.ev.cancel {
            s.ctl_tok_after_cancel += n_tok;
            if s.ctl_tok_after_cancel > 1 {
                return Err(tag(
                    i,
                    prev,
                    now,
                    "the control phase yielded more than the one T that carried the Cancel (design 62; P1113-P1116 sends the STOP with that token)",
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn tag(i: usize, ph: Ph, now: Now, m: &str) -> String {
    format!("session {i} in phase {ph:?} at {} s: {m}", now.0.as_secs_f64())
}
