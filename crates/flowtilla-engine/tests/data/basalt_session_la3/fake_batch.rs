//! The fake batch engine of the LA3 run 6d property test: a Rust model of
//! `conformance/fake-engine/fake_batch.py` answering the `Sends` of several `BatchCore`
//! sessions on ONE engine process.  Each rule cites the Python line it ports
//! (`fb.py` = `fake_batch.py`); deliberate port deviations are named in place.
//!
//! The Python fake reads stdin with a reader thread and writes lines itself; this model is
//! PULL-based: a run's lines materialize one at a time ([`Fake::materialize`]), which keeps
//! the Python race honest - a `STOP` that arrives before a `T`/`DONE`/`BADM` was written
//! still truncates the reply the way the `time.sleep(STEP)` loop of fb.py:229-236 does.
//! Deviations: the `--fail-window`, `--slot0solo`, `--keep`, `--pms`, `--nopp`, logprobs and
//! the `ERR unknown` branch are not modelled (the test never uses them); `BADM` answers code
//! 2 as well as 1 (fb.py:255 only writes `1 if cont else 0`; the brief asks for `1|2`); a
//! `BYIELD` is honoured on the next line of its open read with the fixed read figure
//! [`YIELD_READ`] (fb.py:196-220 honours it at a chunk boundary of a prompt over `CH`
//! tokens, which the short prompts used here rarely reach).

use std::collections::VecDeque;

use flowtilla_engine::basalt::wire::{Command, Ids};

use super::xorshift::XorShift;

/// `MULTI` (fb.py:14): the tokens one `BT` window carries at most.
pub const MULTI: usize = 3;
/// The end-of-stream id: the fake's `<|im_end|>` (fb.py:41-52), what a finished reply ends
/// with (fb.py:114) and what an exhausted slot window answers with (fb.py:121).
pub const EOS: i64 = 257;
/// The read figure of a ported `YIELDED` (see the module doc; fb.py:214-217).
pub const YIELD_READ: usize = 1;
/// The prompt chunk `CH` the fake reads in (fb.py:27; `--slot0solo` off, so 32).
const CHUNK: usize = 32;

/// Which channel of the engine's output a pending line belongs to: the `PROMPT <handle> <n>`
/// reply of a held prompt (fb.py:51-55), the control stream of the request's read
/// (fb.py:108-256), or one slot's queue (fb.py:128-132).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Chan {
    Prompt,
    Ctl,
    Slot,
}

/// One `generate_batched` run in flight: `solo` is `slot is None or bslot is None`
/// (fb.py:163-165): GEN/SGEN emit `max_new` tokens then `DONE` (fb.py:228-251), BGEN emits
/// the first token as `T`, the `DONE`, then `BADM` (fb.py:228, 239, 250-255).  Its half of
/// the work lives in `fake_lines.rs`, hence the `pub(crate)` surface.
#[derive(Debug)]
pub(crate) struct Read {
    pub(crate) solo: bool,
    pub(crate) slot: Option<usize>,
    pub(crate) ids: Vec<i64>,
    pub(crate) reply: Vec<i64>,
    pub(crate) pp_left: VecDeque<String>,
    pub(crate) emitted: usize,
    pub(crate) step: u32,
    pub(crate) max_new: usize,
    /// The slot of the `BYIELD` this read must answer (fb.py:206-211: `given = (ys, q)`).
    pub(crate) yield_for: Option<usize>,
    /// The `fin` of the `DONE` this read wrote, read back by its `BADM` (fb.py:239, 251).
    pub(crate) last_fin: String,
    /// The `generated` count of that `DONE` (fb.py:239, 254).
    pub(crate) last_out: usize,
}

/// One slot in `active` (fb.py:100): `[left, max_new, produced]` plus the prompt ids and
/// every token it will answer, and the `BSTOP` mark of fb.py:140-143.
pub(crate) struct Active {
    pub(crate) slot: usize,
    pub(crate) owner: usize,
    pub(crate) left: VecDeque<i64>,
    pub(crate) max_new: i64,
    pub(crate) produced: i64,
    pub(crate) ids: Vec<i64>,
    pub(crate) toks: Vec<i64>,
    pub(crate) stopped: bool,
}

#[derive(Default)]
pub(crate) struct Queues {
    pub(crate) prompt: VecDeque<String>,
    pub(crate) ctl: VecDeque<String>,
    pub(crate) slot: VecDeque<String>,
}

pub struct Fake {
    pub(crate) rng: XorShift,
    fit: usize,
    /// `prompts`: the ids each handle holds (fb.py:48, 51-55); `PROMPT ERR` / the ERR
    /// unknown prompt are not modelled (the test never refuses a hold).
    prompts: Vec<(i64, Vec<i64>)>,
    hseq: i64,
    /// `active`: the running slots (fb.py:100).
    pub(crate) active: Vec<Active>,
    /// `held_slot`: the ids each idle slot's conversation holds (fb.py:100).
    pub(crate) held_slot: Vec<Vec<i64>>,
    /// The engine-wide `stop` event (fb.py:62-64, cleared per run by fb.py:194).
    pub(crate) stop: bool,
    /// `bwait`: admissions beside a running slot answered `BWAIT` (fb.py:35, 181-186).
    bwait: u32,
    pub(crate) reads: Vec<Option<Read>>,
    pub(crate) q: Vec<Queues>,
}

/// The reply of a run: `ok, done.<eos>`, minus the start a continued prompt already ends
/// with (`reply`, fb.py:108-116).
fn reply_ids(ids: &[i64]) -> Vec<i64> {
    let r: Vec<i64> = b"ok, done."
        .iter()
        .map(|&b| i64::from(b))
        .chain(std::iter::once(EOS))
        .collect();
    let mut k = 0;
    for cand in 0..r.len() {
        let k2 = cand.min(ids.len());
        if ids[ids.len() - k2..] == r[..k2] {
            k = k2;
        }
    }
    r[k..].to_vec()
}

/// The ids a `ref` names: `#handle+extra` of a held prompt (fb.py:168-172).
fn resolve(prompts: &[(i64, Vec<i64>)], ids: &Ids) -> Vec<i64> {
    match ids {
        Ids::Plain(v) => v.clone(),
        Ids::Held { handle, extra } => prompts
            .iter()
            .find(|(h, _)| h == handle)
            .map(|(_, v)| {
                let mut v = v.clone();
                v.extend(extra.iter().copied());
                v
            })
            .unwrap_or_default(),
    }
}

/// What a slot's idle conversation continues of a prompt: its whole stream when that
/// starts the prompt, else 0 (`match`, fb.py:103-111 without `--share-head`).
fn slot_match(held: &[i64], ids: &[i64]) -> i64 {
    let m = i64::try_from(held.len()).unwrap_or(i64::MAX);
    if !held.is_empty() && m < i64::try_from(ids.len()).unwrap_or(0) && ids[..held.len()] == *held {
        m
    } else {
        0
    }
}

/// `fin` of a `DONE`: `stop` on EOS, `cancel` on the STOP, `length` otherwise (fb.py:239).
pub(crate) fn reply_fin(reply: &[i64], out: usize, stop: bool) -> String {
    if out > 0 && reply[out - 1] == EOS {
        "stop".to_string()
    } else if stop {
        "cancel".to_string()
    } else {
        "length".to_string()
    }
}

/// The conversation a finished run leaves in its slot: the prompt plus every token the
/// engine fed but the last (`ids + toks[:n][:-1]`, fb.py:242, 246, 133).
pub(crate) fn conv_after(prompt: &[i64], toks: &[i64], n: usize) -> Vec<i64> {
    let mut conv = prompt.to_vec();
    if n > 1 {
        conv.extend(toks[..n - 1].iter().copied());
    }
    conv
}

/// The seconds figure of a `DONE`'s decode time: `out * 20.0` ms (fb.py:241 with STEP).
pub(crate) fn ms(out: usize) -> String {
    let v = i64::try_from(out).unwrap_or(0);
    format!("{:.1}", f64::from(i32::try_from(v).unwrap_or(0)) * 20.0)
}

impl Fake {
    pub fn new(seed: u64, fit: usize, bwait: u32, sessions: usize) -> Self {
        Self {
            rng: XorShift(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x55A5_A5A5 | 1),
            fit,
            prompts: Vec::new(),
            hseq: 0,
            active: Vec::new(),
            held_slot: vec![Vec::new(); fit],
            stop: false,
            bwait,
            reads: (0..sessions).map(|_| None).collect(),
            q: (0..sessions).map(|_| Queues::default()).collect(),
        }
    }

    /// One `Send` reached the engine's stdin.
    pub fn observe(&mut self, sess: usize, cmd: &Command) {
        match cmd {
            // `PROMPTI <ids>` and `PROMPT <bytes>`: held at once, answered `PROMPT <h> <n>`
            // (fb.py:65-71, 51-55).
            Command::PromptI { ids, .. } => self.hold(sess, ids.clone()),
            Command::Prompt { body, .. } => {
                self.hold(sess, body.iter().map(|&b| i64::from(b)).collect());
            }
            // `PFREE <handle>` drops the held prompt (fb.py:143-147).
            Command::PFree { handle } => self.prompts.retain(|(h, _)| h != handle),
            // `PMATCH <handle>`: `match:held` per slot (fb.py:149-152).
            Command::PMatch { handle } => self.pmatch(sess, *handle),
            Command::Gen { max_new, ids, .. } | Command::GenI { max_new, ids, .. } => {
                self.start_run(sess, None, *max_new, ids);
            }
            Command::SGen { slot, max_new, ids, .. } | Command::SGenI { slot, max_new, ids, .. } => {
                self.start_run(sess, usize::try_from(*slot).ok(), *max_new, ids);
            }
            Command::BGen { slot, max_new, ids, .. } | Command::BGenI { slot, max_new, ids, .. } => {
                self.start_batch(sess, *slot, *max_new, ids);
            }
            // `BSTOP <slot>`: max_new 0, the slot ends "cancel" (fb.py:139-144).
            Command::BStop { slot } => {
                if let Some(a) = self.active.iter_mut().find(|a| i64::try_from(a.slot) == Ok(*slot)) {
                    a.max_new = 0;
                    a.stopped = true;
                }
            }
            // `BYIELD <slot>` during an open read gives way (fb.py:196-220); a late one the
            // main loop skips (fb.py:135-136).
            Command::BYield { slot } => {
                if let Some(r) = self.reads[sess].as_mut() {
                    r.yield_for = usize::try_from(*slot).ok();
                }
            }
            Command::Stop => self.stop = true, // fb.py:62-64
            // the text-prompt, Vram, sleep and diagnostics commands never come here.
            Command::GenT { .. }
            | Command::Vram(_)
            | Command::Sleep
            | Command::Wake
            | Command::Trace
            | Command::Enc(_)
            | Command::EncV { .. }
            | Command::Stats
            | Command::Quit => {}
        }
    }

    fn pmatch(&mut self, sess: usize, handle: i64) {
        let ids = resolve(
            &self.prompts,
            &Ids::Held {
                handle,
                extra: Vec::new(),
            },
        );
        let mut pairs = Vec::new();
        for b in 0..self.fit {
            let held = &self.held_slot[b];
            pairs.push(format!(
                "{}:{}",
                slot_match(held, &ids),
                i64::try_from(held.len()).unwrap_or(i64::MAX)
            ));
        }
        self.q[sess]
            .ctl
            .push_back(format!("PMATCH {handle} {}", pairs.join(" ")));
    }

    fn start_batch(&mut self, sess: usize, slot: i64, max_new: i64, ids: &Ids) {
        let slot = usize::try_from(slot).unwrap_or(usize::MAX);
        // the run overwrites what the slot held (fb.py:176), refused admission included.
        if let Some(h) = self.held_slot.get_mut(slot) {
            h.clear();
        }
        // no KV room beside the running slots: nothing ran (fb.py:181-186); the STOP
        // event is left standing, fb.py:194 clears it only for a run that goes.
        if self.bwait > 0 && !self.active.is_empty() {
            self.bwait -= 1;
            self.q[sess].ctl.push_back(format!("BWAIT {slot}"));
            return;
        }
        self.stop = false; // fb.py:194
        let ids = resolve(&self.prompts, ids);
        self.reads[sess] = Some(Self::new_read(false, Some(slot), max_new, ids));
    }

    fn start_run(&mut self, sess: usize, slot: Option<usize>, max_new: i64, ids: &Ids) {
        self.stop = false; // fb.py:194
        if let Some(s) = slot {
            if let Some(h) = self.held_slot.get_mut(s) {
                h.clear();
            }
        }
        let ids = resolve(&self.prompts, ids);
        self.reads[sess] = Some(Self::new_read(true, slot, max_new, ids));
    }

    fn new_read(solo: bool, slot: Option<usize>, max_new: i64, ids: Vec<i64>) -> Read {
        let reply = reply_ids(&ids);
        let total = i64::try_from(ids.len()).unwrap_or(i64::MAX);
        let mut pp_left = VecDeque::new();
        let mut q = i64::try_from(CHUNK).unwrap_or(0);
        while total - 1 > q {
            // the prompt read reports a chunk (fb.py:196-202: `PP q total 1 1`).
            pp_left.push_back(format!("PP {q} {total} 1 1"));
            q += i64::try_from(CHUNK).unwrap_or(0);
        }
        Read {
            solo,
            slot,
            ids,
            reply,
            pp_left,
            emitted: 0,
            step: 0,
            max_new: usize::try_from(max_new).unwrap_or(0),
            yield_for: None,
            last_fin: String::new(),
            last_out: 0,
        }
    }

    fn hold(&mut self, sess: usize, ids: Vec<i64>) {
        self.hseq += 1; // fb.py:51-55
        let n = i64::try_from(ids.len()).unwrap_or(i64::MAX);
        self.prompts.push((self.hseq, ids));
        self.q[sess].prompt.push_back(format!("PROMPT {h} {n}", h = self.hseq));
    }
}
