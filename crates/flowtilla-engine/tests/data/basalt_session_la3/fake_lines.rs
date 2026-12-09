//! The answer loop of the fake batch engine: `impl Fake` continued from `fake_batch.rs`
//! (the file splits under the 400-line rule) - the `generate_batched` lines and the batch
//! `window` of `conformance/fake-engine/fake_batch.py` (`fb.py`).  Every rule cites the
//! Python line it ports; the pull model is the module doc of `fake_batch.rs`.

use super::fake_batch::{conv_after, reply_fin, Active, Chan, Fake, EOS, MULTI};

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
            if let Some(q) = r.pp_left.pop_front() {
                // fb.py:204-216: at THIS boundary the BYIELD waiting in the queue is
                // honoured when the unread prompt still spans one more chunk and the slot
                // matches: `len(ids) - 1 - q > CH and (slot is None or ys == slot)`.
                if r.given.is_none() {
                    if let Some(ys) = r.yield_for {
                        let n = i64::try_from(r.ids.len()).unwrap_or(i64::MAX);
                        let ch = i64::try_from(super::fake_batch::CHUNK).unwrap_or(0);
                        if (r.slot.is_none() || r.slot == Some(ys)) && n - 1 - q > ch {
                            r.given = Some((ys, q)); // fb.py:212: `given = (ys, q)`
                        }
                    }
                }
                let n = i64::try_from(r.ids.len()).unwrap_or(i64::MAX);
                return Some(format!("PP {q} {n} 1 1")); // fb.py:202
            }
        }
        if let Some((ys, q)) = self.reads[sess].as_ref()?.given {
            return self.yield_line(sess, ys, q);
        }
        if self.reads[sess].as_ref()?.solo {
            self.solo_line(sess)
        } else {
            self.batch_line(sess)
        }
    }

    /// `YIELDED <ys> <q>`, the read's `cancel` `DONE` and (for a batch read) the `BADM 0`
    /// (fb.py:221-230): the lines after the first wait in the next take wait in the ctl
    /// queue, in the Python write order.
    fn yield_line(&mut self, sess: usize, ys: usize, q: i64) -> Option<String> {
        let (slot, solo, ids) = {
            let r = self.reads[sess].as_ref()?;
            (r.slot, r.solo, r.ids.clone())
        };
        // the part read so far stays in the slot (fb.py:225: `ids[:given[1]]`); a `GEN`
        // read holds no slot and leaves no conversation.
        if let Some(s) = slot {
            let keep = usize::try_from(q).unwrap_or(ids.len()).min(ids.len());
            self.held_slot[s] = ids[..keep].to_vec();
        }
        let n = i64::try_from(ids.len()).unwrap_or(i64::MAX);
        self.q[sess].ctl.push_back(format!("DONE 0 {n} 5.0 0.0 cancel 0 0 0")); // fb.py:227
        if !solo {
            if let Some(s) = slot {
                self.q[sess].ctl.push_back(format!("BADM {s} 0")); // fb.py:228-229
            }
        }
        self.reads[sess] = None;
        Some(format!("YIELDED {ys} {q}")) // fb.py:226
    }

    /// A GEN/SGEN read: `max_new` `T` lines then the `DONE`; the run keeps the slot's
    /// conversation only through the `DONE` (fb.py:232-249).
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
                self.sent[sess].push(t); // fb.py:238 writes this `T` to the one stdout
                return Some(format!("T {t}")); // fb.py:233-238
            }
        }
        let (out, slot, ids, reply) = {
            let r = self.reads[sess].as_ref()?;
            (r.emitted, r.slot, r.ids.clone(), r.reply.clone())
        };
        let fin = reply_fin(&reply, out, stop);
        if let Some(s) = slot {
            // a solo run in a slot keeps its conversation there (fb.py:248-249).
            self.held_slot[s] = conv_after(&ids, &reply, out);
        }
        self.reads[sess] = None;
        Some(format!(
            "DONE {out} {} 5.0 {} {fin} 0 0 0",
            i64::try_from(ids.len()).unwrap_or(i64::MAX),
            super::fake_batch::ms(out)
        ))
    }

    /// A BGEN read: one `T`, the `DONE`, then the `BADM` (fb.py:231-238, 247, 255-261).
    fn batch_line(&mut self, sess: usize) -> Option<String> {
        let stop = self.stop;
        let stage = self.reads[sess].as_ref()?.step;
        if stage == 0 {
            let r = self.reads[sess].as_mut()?;
            r.step = 1;
            if !stop && !r.reply.is_empty() && r.max_new > 0 {
                // the admission reads exactly one token on the control lines (fb.py:231).
                let t = r.reply[0];
                r.emitted = 1;
                self.sent[sess].push(t); // fb.py:238 writes this `T` to the one stdout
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
        // `BADM`: 0 is done, 1|2 continue (fb.py:255-261); the code says what it means
        // (P1151-P1152): `1` the admission's token already went, `2` no token yet - so 2
        // only while this read wrote no `T` (fb.py:233-238 wrote it when `out` counts one).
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
        // `cont = fin == "length" and max_new > 1` (fb.py:256).
        if fin != "length" || max_new <= 1 {
            self.held_slot[slot] = conv_after(&ids, &reply, out); // fb.py:260
            return Some(format!("BADM {slot} 0"));
        }
        self.active.push(Active {
            slot,
            owner: sess,
            left: reply.iter().skip(1).copied().collect(),
            max_new: i64::try_from(max_new).unwrap_or(i64::MAX),
            produced: 1, // fb.py:258: the one admission token counts as produced
            ids,
            toks: reply,
            stopped: false,
        });
        let code = if out == 0 { "2" } else { "1" }; // P1151-P1152, fb.py:261 + brief
        Some(format!("BADM {slot} {code}"))
    }

    /// One batch window: every active slot one `BT` line, its `BDONE` when it ends
    /// (`window`, fb.py:101-133).
    pub fn windows(&mut self) {
        let order: Vec<usize> = {
            let mut v: Vec<usize> = self.active.iter().map(|a| a.slot).collect();
            v.sort_unstable(); // `for b in sorted(active)` (fb.py:106)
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
            // invariant 2's expected list (design 60-62): fb.py:118 writes these ids, in
            // the window's `got` order, to the one stdout.
            self.sent[owner].extend(got.iter().copied());
            let ids = got.iter().map(i64::to_string).collect::<Vec<String>>().join(" ");
            self.q[owner].slot.push_back(format!("BT {slot} {ids}")); // fb.py:118
            if t == EOS || self.active[i].produced >= self.active[i].max_new {
                let stopped = self.active[i].stopped;
                let fin = if t == EOS {
                    "stop"
                } else if stopped {
                    "cancel"
                } else {
                    "length"
                }; // fb.py:121
                let produced = self.active[i].produced;
                self.q[owner]
                    .slot
                    .push_back(format!("BDONE {slot} {produced} {fin} 1.0")); // fb.py:129
                let a = self.active.remove(i); // fb.py:131
                let n = usize::try_from(produced).unwrap_or(0);
                self.held_slot[slot] = conv_after(&a.ids, &a.toks, n); // fb.py:130
            }
        }
    }

    /// The `k`-th pending line across all sessions (open reads count as one line each).
    /// fb.py writes ONE stdout in order (the locked `print` of fb.py:5-11), so within a
    /// session's channel only the HEAD may go - only the choice of channel across the
    /// sessions may be random (fb.py:135-139: one input line, else one window).
    pub fn take_nth(&mut self, k: usize) -> Option<(usize, Chan, String)> {
        let mut seen = 0;
        for s in 0..self.q.len() {
            for chan in [Chan::Prompt, Chan::Ctl, Chan::Slot] {
                let len = self.qlen(s, chan);
                if k < seen + len {
                    let q = match chan {
                        Chan::Prompt => &mut self.q[s].prompt,
                        Chan::Ctl => &mut self.q[s].ctl,
                        Chan::Slot => &mut self.q[s].slot,
                    };
                    let line = q.pop_front()?; // fb.py:5-11: the one stdout keeps FIFO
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
