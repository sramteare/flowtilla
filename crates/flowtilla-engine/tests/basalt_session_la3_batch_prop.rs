//! LA3 run 6d — multi-session batch property test (logs/briefs/la3-r6d-batch-property.md).
//!
//! Design: `logs/briefs/DESIGN-session-core.md`, section "Property test", invariants 1-5.
//! A Rust port of `conformance/fake-engine/fake_batch.py` (`data/basalt_session_la3/fake_*.rs`)
//! answers the `Sends` of 2-4 `BatchCore` sessions on ONE engine process and one [`SlotBoard`];
//! a randomized scheduler delivers the fake's next line to the right session, injects
//! `ERR`/`EOF`/stray traffic, advances time biased to `deadline()` and sends
//! `Cancel`/`StopSoon`/`ConsumerLeft`; after every step the oracle (`prop_oracle.rs`) checks
//! the invariants, each message citing its P-lines.  1000 seeds (`LA3_SEED=<n>` re-runs one),
//! at most 400 core steps per seed; failing seeds print with step and session.
//! Test-only run: no change under `src/`.

use flowtilla_engine::basalt::session::batch::BatchCore;
use flowtilla_engine::basalt::session::{Core, EngineFacts, Input, Now, Output, Prompt, SessionSpec, SlotBoard};
use flowtilla_engine::basalt::wire::{EngineErr, EngineLine};

#[path = "data/basalt_session_la3/la3d.rs"]
mod la3d;

use la3d::fake_batch::{Chan, Fake, EOS};
use la3d::prop_oracle::{Obs, Oracle};
use la3d::support;
use la3d::xorshift::XorShift;

const T0: f64 = 100.0;

fn t(secs: f64) -> Now {
    support::t(secs)
}

/// A plain engine `ERR` the fake never writes: the scheduler's injected failure.
fn boom() -> EngineLine {
    EngineLine::Err(EngineErr {
        code: None,
        fields: Vec::new(),
        message: "the sampler exploded".to_string(),
        request: false,
        fatal: false,
    })
}

fn secs_of(now: Now) -> f64 {
    now.0.as_secs_f64()
}

/// One seeded run: the scheduler state, the seeds' facts and the failing seed's message.
struct Run {
    r: XorShift,
    now: f64,
    board: SlotBoard,
    fake: Fake,
    cores: Vec<BatchCore>,
    orc: Oracle,
}

impl Run {
    fn live(&self) -> Vec<usize> {
        (0..self.cores.len()).filter(|j| !self.cores[*j].finished()).collect()
    }

    /// One `core.step`, its oracle check and its `Sends` to the fake; `KillEngine` is the
    /// engine's death: its reads and lines are gone and every other request sees the EOF.
    fn event(&mut self, step: usize, idx: usize, input: &Input) -> Result<(), String> {
        let mut out: Vec<Output> = Vec::new();
        self.cores[idx].step(t(self.now), input.clone(), &mut self.board, &mut out);
        if std::env::var_os("LA3_TRACE").is_some() {
            eprintln!("trace {step} s{idx} t={:.3} {input:?} -> {out:?}", self.now);
        }
        let obs = Obs {
            i: idx,
            now: t(self.now),
            input,
            outs: &out,
            board: &self.board,
            sent: self.fake.sent.get(idx).map_or(&[], |v| v.as_slice()),
            finished: self.cores[idx].finished(),
        };
        self.orc.step(&obs).map_err(|e| format!("step {step}: {e}"))?;
        for o in &out {
            if let Output::Send(c) = o {
                self.fake.observe(idx, c);
            }
        }
        if out.iter().any(|o| matches!(o, Output::KillEngine { .. })) {
            // the glue kills the engine: no run survives it (design "the core emits the
            // silent error plus KillEngine", invariant 1: the dead engine answers with EOF).
            self.fake.active.clear();
            for q in &mut self.fake.q {
                q.prompt.clear();
                q.ctl.clear();
                q.slot.clear();
            }
            self.fake.reads.iter_mut().for_each(|r| *r = None);
            let others: Vec<usize> = self.live().into_iter().filter(|j| *j != idx).collect();
            for j in others {
                self.event(step, j, &Input::Eof)?;
            }
        }
        Ok(())
    }

    /// Deliver one fake line: the engine-task glue the [`SlotBoard`] doc names - a token
    /// window moves `batch_progress` (P460), a `BDONE` counts the slot's `ends` (P459).
    fn deliver(&mut self, step: usize, idx: usize, chan: Chan, line: &str) -> Result<(), String> {
        let el = EngineLine::parse(line);
        if matches!(&el, EngineLine::Token(_) | EngineLine::Bt { .. }) {
            self.board.progress_at = Some(t(self.now));
        }
        if matches!(&el, EngineLine::Bdone(_)) {
            self.board.slot_ends += 1;
        }
        let input = match chan {
            Chan::Prompt => Input::Prompt(el),
            Chan::Ctl => Input::Ctl(el),
            Chan::Slot => Input::Slot(el),
        };
        self.event(step, idx, &input)
    }

    /// Invariant 5, the other side: `deadline()` is never LATER than the oracle's window,
    /// and a core must not sleep through one that expires.
    fn check_deadlines(&self, step: usize) -> Result<(), String> {
        for j in self.live() {
            let dl = self.cores[j].deadline();
            let exp = self.orc.exp_of(j, &self.board);
            if let Some(e) = exp {
                match dl {
                    Some(d) if d > e => {
                        return Err(format!(
                            "step {step}: session {j} sleeps to {} s, its window expired at {} s (invariant 5)",
                            secs_of(d),
                            secs_of(e)
                        ));
                    }
                    None => {
                        return Err(format!(
                            "step {step}: session {j} sleeps forever, its window expires at {} s (invariant 5)",
                            secs_of(e)
                        ));
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// The poll that is due: a session whose oracle window expired must be stepped NOW.
    fn tick_due(&mut self, step: usize) -> Result<bool, String> {
        let due: Vec<usize> = self
            .live()
            .into_iter()
            .filter(|j| self.orc.exp_of(*j, &self.board).is_some_and(|e| e <= t(self.now)))
            .collect();
        match due.first() {
            Some(j) => {
                let j = *j;
                self.event(step, j, &Input::Tick)?;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Move the clock: usually to just past a core's `deadline()`, sometimes 0.1 ms before
    /// it, sometimes a leap of up to 15 s; then one batch window and the board wake.
    fn advance_time(&mut self, step: usize) -> Result<(), String> {
        let dl = self.live().iter().filter_map(|j| self.cores[*j].deadline()).min();
        let roll = self.r.below(10);
        self.now = match dl {
            Some(d) if roll < 4 => secs_of(d) + 0.005_f64.max(self.now + 0.001),
            Some(d) if roll < 7 => (secs_of(d) - 0.001).max(self.now + 0.001),
            _ => self.now + f64::from(u32::try_from(self.r.below(15_000)).unwrap_or(0)) / 1000.0,
        };
        if self.now < T0 {
            self.now = T0;
        }
        self.fake.windows();
        for j in self.live() {
            self.event(step, j, &Input::BoardChanged)?;
        }
        Ok(())
    }

    /// One action: a fake line, an event, injected noise or the clock.
    fn act(&mut self, step: usize) -> Result<(), String> {
        let pend = self.fake.pending_len();
        let roll = self.r.below(100);
        if pend > 0 && roll < 60 {
            let k = usize::try_from(self.r.below(u64::try_from(pend).unwrap_or(1))).unwrap_or(0);
            if let Some((s, chan, line)) = self.fake.take_nth(k) {
                if self.cores[s].finished() {
                    return Ok(()); // the glue drops the lines of a finished request
                }
                self.deliver(step, s, chan, &line)?;
            }
            return Ok(());
        }
        let live = self.live();
        if live.is_empty() {
            return Ok(());
        }
        // nothing can ever come and nothing runs: close the engine (the glue's restart).
        if pend == 0 && self.fake.active.is_empty() && self.r.below(100) < 60 {
            let j = live[usize::try_from(self.r.below(u64::try_from(live.len()).unwrap_or(1))).unwrap_or(0)];
            return self.event(step, j, &Input::Eof);
        }
        let target = live[usize::try_from(self.r.below(u64::try_from(live.len()).unwrap_or(1))).unwrap_or(0)];
        match roll {
            60..=69 => self.event(step, target, &Input::Cancel),
            70..=74 => self.event(step, target, &Input::StopSoon),
            75..=81 => self.event(step, target, &Input::ConsumerLeft),
            82..=85 => self.event(step, target, &Input::Ctl(boom())),
            86..=89 => self.event(step, target, &Input::Ctl(EngineLine::Other("NOISE 7".to_string()))),
            90..=92 => self.event(step, target, &Input::Slot(EngineLine::Other("NOISE".to_string()))),
            _ => self.advance_time(step),
        }
    }

    fn run(&mut self) -> Result<(), String> {
        for step in 1..=400 {
            if self.live().is_empty() {
                break;
            }
            self.check_deadlines(step)?;
            if self.tick_due(step)? {
                continue;
            }
            self.act(step)?;
        }
        let stuck: Vec<usize> = self.live();
        if !stuck.is_empty() {
            let states: Vec<String> = stuck
                .iter()
                .map(|j| {
                    format!(
                        "{} exp {:?}",
                        self.cores[*j]
                            .deadline()
                            .map_or("None".to_string(), |d| format!("{}", secs_of(d))),
                        self.orc.exp_of(*j, &self.board).map(secs_of)
                    )
                })
                .collect();
            return Err(format!("400 steps and still running: {}", states.join(", ")));
        }
        for i in 0..self.cores.len() {
            if self.orc.ends(i) != 1 {
                return Err(format!("session {i} ended {} times (invariant 1)", self.orc.ends(i)));
            }
            // invariant 1: the ended session is mute, whatever comes.
            self.now += 1000.0;
            self.event(401, i, &Input::Tick)?;
            self.event(402, i, &Input::Eof)?;
        }
        if !self.board.ctl_free {
            return Err("the control lines stay held after the last End (invariant 4)".to_string());
        }
        let leaked = self.board.admission.len() + usize::try_from(self.board.waiting).unwrap_or(0);
        if leaked != 0 {
            return Err(format!(
                "the queue leaked: admission {}, waiting {} (invariant 4)",
                self.board.admission.len(),
                self.board.waiting
            ));
        }
        if !self.board.admission.room_empty() {
            return Err(
                "the KV-room line leaked: places stay after the last End (invariant 4; `room_refused` P1699-P1703 must end in `room_leave` P1738)".to_string(),
            );
        }
        Ok(())
    }
}

fn facts_of(r: &mut XorShift) -> (EngineFacts, u32) {
    let silence = [0.0_f64, 6.0, 20.0][usize::try_from(r.below(3)).unwrap_or(0)];
    let mut facts = support::facts(silence);
    facts.eos_ids = vec![EOS];
    facts.batch.continuous = r.flip();
    facts.batch.slot_cache = r.flip();
    facts.batch.prefill_yield_media = r.flip();
    facts.info.solo_any_slot = r.flip();
    facts.info.slot0_solo = r.flip();
    facts.slot_context = Some(4096);
    let bwait = u32::try_from(r.below(3)).unwrap_or(0);
    (facts, bwait)
}

fn spec_of(r: &mut XorShift, k: usize) -> SessionSpec {
    let long = r.below(2) == 0;
    let plen = if long {
        40 + usize::try_from(r.below(25)).unwrap_or(0)
    } else {
        5 + usize::try_from(r.below(20)).unwrap_or(0)
    };
    let ids: Vec<i64> = (0..plen)
        .map(|_| 32 + i64::try_from(r.below(90)).unwrap_or(0))
        .collect();
    let mut sp = support::spec("", 2 + i64::try_from(r.below(11)).unwrap_or(2), "");
    sp.prompt = Prompt::Ids(ids);
    sp.embeddings = if r.below(4) == 0 { Some("img".to_string()) } else { None };
    sp.session = Some(format!("s{k}"));
    sp
}

fn one_seed(seed: u64) -> Result<(), String> {
    let mut r = XorShift(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let nsess = 2 + usize::try_from(r.below(3)).unwrap_or(0);
    let nslots = 1 + usize::try_from(r.below(3)).unwrap_or(0);
    let (facts, bwait) = facts_of(&mut r);
    let specs: Vec<SessionSpec> = (0..nsess).map(|k| spec_of(&mut r, k)).collect();
    let names: Vec<String> = specs.iter().filter_map(|s| s.session.clone()).collect();
    let mut fake = Fake::new(nslots, bwait, nsess);
    let mut cores = Vec::new();
    for sp in &specs {
        let (core, outs) = BatchCore::start(sp, &facts, t(T0));
        let started = Oracle::started(&outs);
        for o in &outs {
            if let Output::Send(c) = o {
                fake.observe(cores.len(), c);
            }
        }
        started.map_err(|e| format!("start: {e}"))?;
        cores.push(core);
    }
    let orc = Oracle::new(&names, facts.silence_s, t(T0));
    let mut run = Run {
        r,
        now: T0,
        board: SlotBoard::new(nslots),
        fake,
        cores,
        orc,
    };
    run.run()
}

#[test]
fn batch_session_invariants() {
    let seeds: Vec<u64> = match std::env::var("LA3_SEED").ok().and_then(|s| s.parse().ok()) {
        Some(one) => vec![one],
        None => (1..=1000).collect(),
    };
    let mut fails: Vec<String> = Vec::new();
    for seed in seeds {
        if let Err(e) = one_seed(seed) {
            fails.push(format!("seed {seed}: {e}"));
        }
    }
    assert!(fails.is_empty(), "{} fails:\n{}", fails.len(), fails.join("\n"));
}
