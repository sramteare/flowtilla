//! The answer loop of the fake batch engine: `impl Fake` continued from `fake_batch.rs`
//! (the file splits under the 400-line rule) - the `generate_batched` lines and the batch
//! `window` of `conformance/fake-engine/fake_batch.py` (`fb.py`).  Every rule cites the
//! Python line it ports; the pull model is the module doc of `fake_batch.rs`.

use super::fake_batch::{conv_after, reply_fin, Active, Chan, Fake, EOS, MULTI, YIELD_READ};

impl Fake {
    /// The next line of the session's open read, once its control queue drained.
    pub fn materialize(&mut self, sess: usize) {
        if self.q[sess].ctl.is_empty() && self.reads[sess].is_some() {
            if let Some(line) = self.next_line(sess) {
                self.q[sess].ctl.push_back(line);
            }
        }
    }

    fn next_line(&mut self, sess: usize) -> Option<String> {
        {
            let r = self.reads[sess].as_mut()?;
            if let Some(pp) = r.pp_left.pop_front() {
                return Some(pp); // fb.py:202
            }
        }
        if self.reads[sess].as_ref()?.yield_for.is_some() {
            return self.yield_line(sess);
        }
        if self.reads[sess].as_ref()?.solo {
            self.solo_line(sess)
        } else {
            self.batch_line(sess)
        }
    }

    /// `YIELDED <slot> <read>`, the read's `cancel` `DONE` and (for a batch read) the
    /// `BADM 0` (fb.py:212-219): the lines after the first wait wait in the ctl queue.
    fn yield_line(&mut self, sess: usize) -> Option<String> {
        let (ys, slot, solo, ids) = {
            let r = self.reads[sess].as_ref()?;
            (r.yield_for?, r.slot, r.solo, r.ids.clone())
        };
        // the part read so far stays in the slot (fb.py:213: `ids[:given[1]]`); a `GEN`
        // read holds no slot and leaves no conversation.
        if let Some(s) = slot {
            let keep = YIELD_READ.min(ids.len());
            self.held_slot[s] = ids[..keep].to_vec();
        }
        let n = i64::try_from(ids.len()).unwrap_or(i64::MAX);
        self.q[sess].ctl.push_back(format!("DONE 0 {n} 5.0 0.0 cancel 0 0 0"));
        if !solo {
            if let Some(s) = slot {
                self.q[sess].ctl.push_back(format!("BADM {s} 0"));
            }
        }
        self.reads[sess] = None;
        Some(format!("YIELDED {ys} {YIELD_READ}"))
    }

    /// A GEN/SGEN read: `max_new` `T` lines then the `DONE`; the run keeps the slot's
    /// conversation only through the `DONE` (fb.py:229-248).
    fn solo_line(&mut self, sess: usize) -> Option<String> {
        let stop = self.stop;
        let want = {
            let r = self.reads[sess].as_ref()?;
            r.reply.len().min(r.max_new)
        };
        if !stop {
            let r = self.reads[sess].as_mut()?;
            if r.emitted < want {
                let t = r.reply[r.emitted];
                r.emitted += 1;
                return Some(format!("T {t}")); // fb.py:230-236
            }
        }
        let (out, slot, ids, reply) = {
            let r = self.reads[sess].as_ref()?;
            (r.emitted, r.slot, r.ids.clone(), r.reply.clone())
        };
        let fin = reply_fin(&reply, out, stop);
        if let Some(s) = slot {
            // a solo run in a slot keeps its conversation there (fb.py:246-248).
            self.held_slot[s] = conv_after(&ids, &reply, out);
        }
        self.reads[sess] = None;
        Some(format!(
            "DONE {out} {} 5.0 {} {fin} 0 0 0",
            i64::try_from(ids.len()).unwrap_or(i64::MAX),
            super::fake_batch::ms(out)
        ))
    }

    /// A BGEN read: one `T`, the `DONE`, then the `BADM` (fb.py:228, 239, 250-255).
    fn batch_line(&mut self, sess: usize) -> Option<String> {
        let stop = self.stop;
        let stage = self.reads[sess].as_ref()?.step;
        if stage == 0 {
            let r = self.reads[sess].as_mut()?;
            r.step = 1;
            if !stop && !r.reply.is_empty() && r.max_new > 0 {
                // the admission reads exactly one token on the control lines (fb.py:228).
                let t = r.reply[0];
                r.emitted = 1;
                return Some(format!("T {t}"));
            }
        }
        if stage <= 1 {
            let (out, ids, reply) = {
                let r = self.reads[sess].as_ref()?;
                (r.emitted, r.ids.clone(), r.reply.clone())
            };
            let fin = reply_fin(&reply, out, stop);
            let line = format!(
                "DONE {out} {} 5.0 {} {fin} 0 0 0",
                i64::try_from(ids.len()).unwrap_or(i64::MAX),
                super::fake_batch::ms(out)
            );
            let r = self.reads[sess].as_mut()?;
            r.last_fin = fin;
            r.last_out = out;
            r.step = 2;
            return Some(line);
        }
        // `BADM`: 1 continues with the token sent, 0 is done (fb.py:250-255); the port
        // also answers 2 (module doc): the engine keeps the token it already sent out.
        let (slot, ids, reply, max_new, out, fin) = {
            let r = self.reads[sess].as_ref()?;
            (
                r.slot,
                r.ids.clone(),
                r.reply.clone(),
                r.max_new,
                r.last_out,
                r.last_fin.clone(),
            )
        };
        let slot = slot?;
        self.reads[sess] = None;
        // `cont = fin == "length" and max_new > 1` (fb.py:251).
        if fin != "length" || max_new <= 1 {
            self.held_slot[slot] = conv_after(&ids, &reply, out); // fb.py:254
            return Some(format!("BADM {slot} 0"));
        }
        self.active.push(Active {
            slot,
            owner: sess,
            left: reply.iter().skip(1).copied().collect(),
            max_new: i64::try_from(max_new).unwrap_or(i64::MAX),
            produced: 1, // fb.py:252: the one admission token counts as produced
            ids,
            toks: reply,
            stopped: false,
        });
        let code = if self.rng.below(100) < 30 { "2" } else { "1" }; // fb.py:255 + brief
        Some(format!("BADM {slot} {code}"))
    }

    /// One batch window: every active slot one `BT` line, its `BDONE` when it ends
    /// (`window`, fb.py:117-136).
    pub fn windows(&mut self) {
        let order: Vec<usize> = {
            let mut v: Vec<usize> = self.active.iter().map(|a| a.slot).collect();
            v.sort_unstable(); // `for b in sorted(active)` (fb.py:122)
            v
        };
        for slot in order {
            let Some(i) = self.active.iter().position(|a| a.slot == slot) else {
                continue;
            };
            let mut got: Vec<i64> = Vec::new();
            let mut t;
            loop {
                t = self.active[i].left.pop_front().unwrap_or(EOS);
                self.active[i].produced += 1;
                got.push(t);
                let full = got.len() >= MULTI;
                if t == EOS || self.active[i].produced >= self.active[i].max_new || full {
                    break;
                }
            }
            let owner = self.active[i].owner;
            let ids = got.iter().map(i64::to_string).collect::<Vec<String>>().join(" ");
            self.q[owner].slot.push_back(format!("BT {slot} {ids}")); // fb.py:128
            if t == EOS || self.active[i].produced >= self.active[i].max_new {
                let stopped = self.active[i].stopped;
                let fin = if t == EOS {
                    "stop"
                } else if stopped {
                    "cancel"
                } else {
                    "length"
                }; // fb.py:124
                let produced = self.active[i].produced;
                self.q[owner]
                    .slot
                    .push_back(format!("BDONE {slot} {produced} {fin} 1.0")); // fb.py:132
                let a = self.active.remove(i); // fb.py:135
                let n = usize::try_from(produced).unwrap_or(0);
                self.held_slot[slot] = conv_after(&a.ids, &a.toks, n); // fb.py:133
            }
        }
    }

    /// The `k`-th pending line across all sessions (open reads count as one line each).
    pub fn take_nth(&mut self, k: usize) -> Option<(usize, Chan, String)> {
        let mut seen = 0;
        for s in 0..self.q.len() {
            for chan in [Chan::Prompt, Chan::Ctl, Chan::Slot] {
                let len = self.qlen(s, chan);
                if k < seen + len {
                    let idx = k - seen;
                    let q = match chan {
                        Chan::Prompt => &mut self.q[s].prompt,
                        Chan::Ctl => &mut self.q[s].ctl,
                        Chan::Slot => &mut self.q[s].slot,
                    };
                    let line = q.remove(idx)?;
                    return Some((s, chan, line));
                }
                seen += len;
            }
            if self.reads[s].is_some() && self.q[s].ctl.is_empty() {
                if k == seen {
                    self.materialize(s);
                    let line = self.q[s].ctl.pop_front()?;
                    return Some((s, Chan::Ctl, line));
                }
                seen += 1;
            }
        }
        None
    }

    pub fn pending_len(&self) -> usize {
        self.q
            .iter()
            .map(|x| x.prompt.len() + x.ctl.len() + x.slot.len())
            .sum::<usize>()
            + self
                .reads
                .iter()
                .zip(self.q.iter())
                .filter(|(r, x)| r.is_some() && x.ctl.is_empty())
                .count()
    }

    fn qlen(&self, s: usize, chan: Chan) -> usize {
        match chan {
            Chan::Prompt => self.q[s].prompt.len(),
            Chan::Ctl => self.q[s].ctl.len(),
            Chan::Slot => self.q[s].slot.len(),
        }
    }
}
