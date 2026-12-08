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
use super::prop_move::{check_events, move_shadow, note_flags};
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

    /// The instant the current state's silence window expires; `None` waits forever
    /// (invariant 5: `deadline()` is never later than this).
    pub(crate) fn exp(&self, silence: f64, progress: Option<Now>) -> Option<Now> {
        match self.ph {
            Ph::Hold => (silence > 0.0).then(|| plus(self.since, silence)),
            Ph::Match | Ph::DrainSolo | Ph::DrainAdmit => (silence > 0.0).then(|| plus(self.heard, silence)),
            Ph::Solo | Ph::Admit => self.allow.as_ref().and_then(|a| a.deadline(progress)),
            Ph::Stream => (silence > 0.0).then(|| plus(progress.map_or(self.heard, |p| p.max(self.heard)), silence)),
            // the release's 2 s wait fires on any poll (P1212-P1216), it is no wake time;
            // only the silence window is a deadline.
            Ph::Release => (silence > 0.0).then(|| plus(self.heard, silence)),
            Ph::Bg => (silence > 0.0).then(|| plus(self.heard, silence)),
            Ph::Ctl | Ph::Ended => None,
        }
    }
}

/// One stepped core as the oracle sees it: the step's input and the core's AFTER state.
pub(crate) struct Obs<'a> {
    pub i: usize,
    pub now: Now,
    pub input: &'a Input,
    pub outs: &'a [Output],
    pub board: &'a SlotBoard,
    pub size: i64,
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

        note_flags(&mut self.sess[i], prev, input);
        check_invariant_1(&mut self.sess[i], i, prev, now, o.outs, n_end, n_tok)?;
        self.sess[i].yielded += n_tok;
        let ctx = Ctx {
            i,
            prev,
            now,
            board,
            size: o.size,
            n_end,
            n_bstop,
            stop_out,
            run,
            silent_out: kill || silent_end,
        };
        check_events(&mut self.sess[i], &ctx, input)?;
        check_ctl_line(&mut self.sess[i], &ctx, input)?;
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

pub(crate) fn tag(i: usize, ph: Ph, now: Now, m: &str) -> String {
    format!("session {i} in phase {ph:?} at {} s: {m}", now.0.as_secs_f64())
}
