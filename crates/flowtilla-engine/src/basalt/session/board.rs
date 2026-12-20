//! The [`SlotBoard`] steps: the ports over the engine's shared slot data (design
//! `logs/briefs/DESIGN-session-core.md`, "board.rs") — `BASALT/serve/engine/process.py`'s
//! `_hold`/`_solo_kept` (P1867-1881), the `_meet` reply (P1921-1938), `pick_slot`/`claim_slot`
//! (P1946-2007), the control-line fairness of `_take_control`/`_release_control` (P1345-1395)
//! with `_may_go_solo`/`_shorter_waiting` (P1396-1415), and the `AdmissionQueue` impl, the port
//! of `serve/engine/slots.py`.  The data itself is the [`SlotBoard`] type in `mod.rs`.
//!
//! Every method here is a pure step: no clock, no lock, no IO.  Where Python's races are
//! observable, they are ported as written: `max(..., key=...)` picks the FIRST maximal slot and
//! `min(..., key=...)` the first minimal one, so ties run in `slot_order`; a malformed `PMATCH`
//! reply is an `Err`, as `_meet` raises (P1936-1938).

use super::super::wire::PmatchEntry;
use super::{
    first_max, AdmissionQueue, EngineFacts, RoomWaiter, SlotBoard, SlotMatch, TakeResult, WaitEntry, WaitTicket,
    NOT_UNDERSTOOD, SHARED_HEAD_MIN, SOLO_AGAIN_MAX, SOLO_AGAIN_MIN_LEFT,
};

impl AdmissionQueue {
    /// `join`: a place at the end of the free-slot line (slots.py:30-33).
    pub fn join(&mut self) -> u64 {
        let ticket = self.next_ticket;
        self.next_ticket += 1;
        self.waiters.push(ticket);
        ticket
    }

    /// `leave`: the place is gone, whoever held it gave up (slots.py:35-37).
    pub fn leave(&mut self, ticket: u64) {
        if let Some(pos) = self.waiters.iter().position(|&w| w == ticket) {
            self.waiters.remove(pos);
        }
    }

    /// `may_go`: `ticket` may take a free slot now — it is the oldest waiter (slots.py:39-41).
    #[must_use]
    pub fn may_go(&self, ticket: u64) -> bool {
        self.waiters.first().is_none_or(|&first| first == ticket)
    }

    /// `arrive`: this request's place in the KV-room line, fixed for its life (slots.py:43-46).
    pub fn arrive(&mut self) -> u64 {
        let arrival = self.next_arrival;
        self.next_arrival += 1;
        arrival
    }

    /// `_room_enter`: into the room line at its arrival place (slots.py:48-51).
    fn room_enter(&mut self, arrival: u64) {
        if !self.room.iter().any(|w| w.arrival == arrival) {
            self.room.push(RoomWaiter { arrival, ends: None });
            self.room.sort_by_key(|w| w.arrival);
        }
    }

    /// `room_may_ask` (slots.py:52-59): with nobody waiting for room any request may; once one
    /// waits, only the oldest asks, and only after a slot ended since its last ask (or when no
    /// slot runs). Asking joins the line.
    pub fn room_may_ask(&mut self, arrival: u64, ends: u64, idle: bool) -> bool {
        if self.room.is_empty() {
            return true;
        }
        self.room_enter(arrival);
        let Some(pos) = self.room.iter().position(|w| w.arrival == arrival) else {
            return false; // room_enter just added it
        };
        self.room.first().is_some_and(|head| head.arrival == arrival)
            && (self.room[pos].ends.is_none_or(|asked| asked != ends) || idle)
    }

    /// `room_refused`: the engine had no room; keep the place and ask again after the next slot
    /// end (slots.py:61-64).
    pub fn room_refused(&mut self, arrival: u64, ends: u64) {
        self.room_enter(arrival);
        if let Some(w) = self.room.iter_mut().find(|w| w.arrival == arrival) {
            w.ends = Some(ends);
        }
    }

    /// `room_leave`: admitted, or gave up; the next oldest asks at once (slots.py:66-72).
    pub fn room_leave(&mut self, arrival: u64) {
        let Some(pos) = self.room.iter().position(|w| w.arrival == arrival) else {
            return;
        };
        let head = pos == 0;
        self.room.remove(pos);
        if head && !self.room.is_empty() {
            self.room[0].ends = None;
        }
    }

    /// `__len__`: the free-slot line, the `len(self.admission)` of P1407 and P1943 (slots.py:74).
    #[must_use]
    pub fn len(&self) -> usize {
        self.waiters.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.waiters.is_empty()
    }

    /// Whether nobody waits for KV room: the `not getattr(self.admission, "room", None)` of
    /// `_may_go_solo` (P1408).
    #[must_use]
    pub fn room_empty(&self) -> bool {
        self.room.is_empty()
    }
}

impl SlotBoard {
    // ------------------------------------------------- held-token counts ----

    /// `_hold` (P1867-1873): `slot` now holds `count` tokens — the epoch moves, so what a
    /// prompt's held prefix said of it is stale — and its cancelled mark follows.
    pub fn hold(&mut self, slot: usize, count: i64, cancelled: bool) {
        let Some(i) = self.checked(slot) else {
            return;
        };
        self.held[i] = count.max(0);
        self.epoch[i] += 1;
        self.cancelled[i] = cancelled;
    }

    /// `_solo_kept` (P1875-1881): a solo run in `slot` ended; the engine keeps its prompt
    /// (`run_size`) and every token it fed (`gen_len`, all but the last) there, and the slot was
    /// just used — at the wall time `now_wall` the glue read.
    pub fn solo_kept(&mut self, slot: Option<usize>, run_size: i64, gen_len: i64, cancelled: bool, now_wall: f64) {
        let Some(s) = slot else { return };
        let count = if gen_len > 0 { run_size + gen_len - 1 } else { 0 };
        self.hold(s, count, cancelled);
        if let Some(i) = self.checked(s) {
            self.used[i] = now_wall;
        }
    }

    /// The reply half of `_meet` (process_slots.py:316-338): `entries` are the wire's
    /// per-word parses of the `PMATCH <handle> <match>:<held>[:turn] ...` line, one per
    /// slot. Only the first `batch` entries are read. Per entry, the match (with its
    /// `:turn` flag folded in) and the engine's count corrects `held` where the slot is
    /// idle - the correction happens per entry as it is read, so a later malformed entry
    /// leaves the earlier corrections in place, as Python's loop leaves them.
    ///
    /// # Errors
    /// At the first `Err` entry within the batch: the same `EngineError` text as Python,
    /// whose `{line}` is `raw`, the line as received.
    pub fn apply_pmatch(
        &mut self,
        entries: &[Result<PmatchEntry, String>],
        batch: usize,
        raw: &str,
    ) -> Result<Vec<SlotMatch>, String> {
        let mut meet = vec![SlotMatch::default(); batch];
        for (b, entry) in entries.iter().take(batch).enumerate() {
            let entry = entry.as_ref().map_err(|_| format!("{NOT_UNDERSTOOD}: {raw}"))?;
            meet[b] = SlotMatch {
                matched: entry.matched,
                turn: entry.turn,
            };
            if !self.busy.get(b).copied().unwrap_or(true) {
                if let Some(slot_held) = self.held.get_mut(b) {
                    *slot_held = entry.held;
                }
            }
        }
        Ok(meet)
    }

    // ------------------------------------------------------ slot choice ----

    /// `pick_slot` (process_slots.py:345-404), read-only: a free slot for a prompt of `size` tokens —
    /// one of the session's own slots this prompt continues (the longest held prefix, or the slot's
    /// latest turn when its folded [`SlotMatch`] carries `:turn` and the session owns the slot),
    /// else an unowned slot (longest held prefix, else a shared head, else empty, then least
    /// recently used), then the session's other own slot, and only then another session's.
    /// `None` when none is free. With `pin_session` the session waits on its own slot instead
    /// of taking an unowned one. Python's `max`/`min` keep the FIRST maximal/minimal slot, so
    /// equal slots tie by `slot_order`. `prefer` (see [`SlotBoard::slot_hint`]) is the slot
    /// this request's last pass ended in: in `best` it stands in for the least recently used
    /// slot — after the held prefix and shared head, when it is in the pool, covers some of
    /// the prompt, and is this session's or unowned — and in the `mine` branch only when no
    /// unowned slot holds a start of the prompt (`hinted`).
    #[must_use]
    pub fn pick_slot(
        &self,
        meet: &[SlotMatch],
        size: i64,
        session: Option<&str>,
        pin_session: bool,
        prefer: Option<usize>,
    ) -> Option<usize> {
        if pin_session
            && session.is_some()
            && (0..self.batch).any(|b| self.busy[b] && self.owner[b].as_deref() == session)
        {
            return None;
        }
        let free: Vec<usize> = (0..self.batch).filter(|&b| !self.busy[b]).collect();
        if free.is_empty() {
            return None;
        }
        let mine: Vec<usize> = free
            .iter()
            .copied()
            .filter(|&b| session.is_some() && self.owner[b].as_deref() == session)
            .collect();
        let unowned: Vec<usize> = free.iter().copied().filter(|&b| self.owner[b].is_none()).collect();
        if !mine.is_empty() {
            let top = self.best(&mine, meet, size, session, prefer);
            // the hint only stands in for the least recently used slot: an unowned slot holding
            // a start of the prompt ranks above it, as it ranks above that slot (P389-393)
            let hinted = prefer == Some(top)
                && meet.get(top).is_some_and(|m| m.matched > 0)
                && !unowned
                    .iter()
                    .any(|&b| self.held_prefix(meet, size, session, b) > 0 || self.shared_head(meet, size, b) > 0);
            if pin_session
                || self.held_prefix(meet, size, session, top) > 0
                || (self.slot_cancelled(top) && self.shared_head(meet, size, top) > 0)
                || self.held[top] == 0
                || hinted
            {
                return Some(top);
            }
        }
        if !unowned.is_empty() {
            return Some(self.best(&unowned, meet, size, session, prefer));
        }
        Some(self.best(if mine.is_empty() { &free } else { &mine }, meet, size, session, prefer))
    }

    /// `stamp_slot` (process_slots.py:408-412): the stamp for a pass that just ended in
    /// `slot`, after the pass's `_hold` moved the slot's epoch. `None` past the tables —
    /// Python would raise `IndexError` on `slot_epoch[slot]`; the callers only stamp a
    /// slot the board holds.
    #[must_use]
    pub fn stamp_slot(&self, slot: usize, gen: i64) -> Option<super::SlotStamp> {
        self.epoch.get(slot).map(|&epoch| super::SlotStamp { slot, gen, epoch })
    }

    /// `slot_hint` (process_slots.py:414-423): the stamped slot, only while the engine
    /// generation is unchanged, the slot's epoch is the one the pass left, and the slot
    /// is not busy; else `None`.
    #[must_use]
    pub fn slot_hint(&self, last: Option<super::SlotStamp>, gen: i64) -> Option<usize> {
        let h = last?;
        if h.gen != gen {
            return None;
        }
        if h.slot >= self.epoch.len() || h.slot >= self.busy.len() {
            return None;
        }
        if self.epoch[h.slot] != h.epoch || self.busy[h.slot] {
            return None;
        }
        Some(h.slot)
    }

    /// `slot_choice_note` (process_slots.py:425-447): why a prompt of `size` tokens went to
    /// `slot` while another eligible slot (unowned, or this session's) holds a longer start
    /// of it — at least [`SHARED_HEAD_MIN`] tokens and more than `slot` holds — else `None`.
    /// The `turns` list of Python is each slot's folded [`SlotMatch::turn`] flag. The text
    /// carries no `[server] ` prefix: the glue logs it.
    #[must_use]
    pub fn slot_choice_note(
        &self,
        slot: usize,
        meet: &[SlotMatch],
        size: i64,
        session: Option<&str>,
    ) -> Option<String> {
        if meet.is_empty() {
            return None;
        }
        let eligible = |b: usize| match self.owner.get(b) {
            None | Some(None) => true,
            Some(Some(o)) => session.is_some_and(|s| o == s),
        };
        let mut best: Option<usize> = None;
        for b in 0..meet.len() {
            if eligible(b) && best.is_none_or(|top| meet[b].matched > meet[top].matched) {
                best = Some(b);
            }
        }
        let best = best?;
        let m = meet[best].matched;
        let slot_match = meet.get(slot)?;
        if best == slot || m < SHARED_HEAD_MIN || m <= slot_match.matched {
            return None;
        }
        let held = self.held.get(best).copied().unwrap_or(0);
        let why = if self.busy.get(best).copied().unwrap_or(false) {
            "it is busy".to_string()
        } else if m < held && !meet[best].turn {
            format!("the prompt parts from it at token {m} of {held} and no turn checkpoint of it ends there")
        } else {
            "a slot that holds less of it ranks first".to_string()
        };
        Some(format!(
            "slot {slot} takes a prompt of {size} tokens (holds {} of it); slot {best} holds {m} of them ({held} held) but is not continued: {why}",
            slot_match.matched
        ))
    }

    /// `claim_slot` (P2000-2007): bind `slot` to `session`, dropping whoever held it — one slot,
    /// one owner; a session keeps every slot it took. `thread` is the owning session's id, where
    /// Python stores `threading.get_ident()`.
    pub fn claim_slot(&mut self, slot: usize, session: Option<String>, thread: Option<u64>) {
        let Some(i) = self.checked(slot) else {
            return;
        };
        self.thread[i] = thread;
        if let Some(s) = session {
            self.owner[i] = Some(s);
        }
    }

    /// `held_prefix` (process_slots.py:345-404, inside `pick_slot`): all of what the slot holds, or
    /// nothing — a prompt sharing a head with a longer idle conversation would cost that
    /// conversation its K/V.  The session's own slot whose folded `meet` carries `:turn` keeps its
    /// match even when the engine's count outgrows it (`own_turn`): a session may continue its own
    /// latest turn checkpoint when the client omits the reply's thinking.
    fn held_prefix(&self, meet: &[SlotMatch], size: i64, session: Option<&str>, b: usize) -> i64 {
        let m = meet.get(b).map_or(0, |s| s.matched);
        let own_turn = meet.get(b).is_some_and(|s| s.turn) && session.is_some() && self.owner[b].as_deref() == session;
        if m > 0 && m < size && (m >= self.held[b] || own_turn) {
            m
        } else {
            0
        }
    }

    /// `shared_head` (P1962-1966): a start the prompt shares without continuing all of it —
    /// from [`SHARED_HEAD_MIN`] tokens, or any head at all after a cancelled turn.
    fn shared_head(&self, meet: &[SlotMatch], size: i64, b: usize) -> i64 {
        let m = meet.get(b).map_or(0, |s| s.matched);
        if m > 0 && m < size && (m >= SHARED_HEAD_MIN || self.slot_cancelled(b)) {
            m
        } else {
            0
        }
    }

    fn slot_cancelled(&self, b: usize) -> bool {
        self.cancelled.get(b).copied().unwrap_or(false)
    }

    /// `best` (process_slots.py:345-404, inside `pick_slot`): the longest held prefix; failing that
    /// the best shared head (`shared_head`, cancelled, least recently used); failing that
    /// `prefer` when it is in the pool, covers some of the prompt, and is this session's or
    /// unowned; failing that the first slot holding nothing, oldest use first. Ties keep
    /// the FIRST winner, as Python's `max`/`min` do.
    fn best(
        &self,
        pool: &[usize],
        meet: &[SlotMatch],
        size: i64,
        session: Option<&str>,
        prefer: Option<usize>,
    ) -> usize {
        let top = first_max(pool, |a, b| {
            self.held_prefix(meet, size, session, a) > self.held_prefix(meet, size, session, b)
        });
        if self.held_prefix(meet, size, session, top) > 0 {
            return top;
        }
        let head = first_max(pool, |a, b| {
            self.shared_head(meet, size, a)
                .cmp(&self.shared_head(meet, size, b))
                .then(self.slot_cancelled(a).cmp(&self.slot_cancelled(b)))
                .then(self.used[b].total_cmp(&self.used[a])) // the key's `-slot_used`
                .is_gt()
        });
        if self.shared_head(meet, size, head) > 0 {
            return head;
        }
        if let Some(p) = prefer {
            let owned = self
                .owner
                .get(p)
                .is_none_or(|o| o.as_deref().is_none_or(|owner| session.is_some_and(|s| owner == s)));
            if pool.contains(&p) && meet.get(p).is_some_and(|m| m.matched > 0) && owned {
                return p;
            }
        }
        first_max(pool, |a, b| {
            (self.held[a] > 0)
                .cmp(&(self.held[b] > 0))
                .then_with(|| self.used[a].total_cmp(&self.used[b]))
                .is_lt()
        })
    }

    // ------------------------------------------------- control-line fairness ----

    /// The head of `_take_control` (P1349-1351): a place in the line for the control lines,
    /// carrying the prompt length `plen` for the fairness rules.
    pub fn enter_waiting(&mut self, id: Option<String>, plen: i64) -> WaitTicket {
        let ticket = WaitTicket(self.next_wait);
        self.next_wait += 1;
        self.waiting += 1;
        self.wait_lens.push(WaitEntry {
            id: ticket.0,
            plen,
            session: id,
        });
        ticket
    }

    /// One turn of `_take_control`'s loop (P1353-1368): is it this request's turn (`after_epoch`:
    /// let requests already waiting go first), are the lines free and the engine alive, and is no
    /// much shorter request waiting (a re-asking decoder is not held behind long reads)?
    /// [`TakeResult::Taken`] spends the ticket and moves `admitting`/`ctl_epoch`, as Python's
    /// `finally` of an acquired pass does (P1379-1387); [`TakeResult::NotYet`] changes nothing.
    pub fn try_take(&mut self, ticket: WaitTicket, after_epoch: Option<i64>, alive: bool) -> TakeResult {
        let Some(pos) = self.wait_lens.iter().position(|e| e.id == ticket.0) else {
            return TakeResult::NotYet;
        };
        let turn = after_epoch.is_none_or(|epoch| self.ctl_epoch > epoch) || self.waiting <= 1;
        if !turn || !alive || !self.ctl_free {
            return TakeResult::NotYet;
        }
        let plen = self.wait_lens[pos].plen;
        let shorter = self.wait_lens.iter().any(|e| e.id != ticket.0 && e.plen * 2 <= plen);
        if shorter {
            return TakeResult::NotYet; // Python releases the line it just took and keeps waiting
        }
        self.ctl_holder = self.wait_lens[pos].session.clone();
        self.wait_lens.remove(pos);
        self.waiting = (self.waiting - 1).max(0);
        self.admitting += 1;
        self.ctl_epoch += 1;
        self.ctl_free = false;
        TakeResult::Taken
    }

    /// The cancelled pass through `_take_control`'s `finally` (P1379-1382): leave the line.
    /// The `finally` runs ONCE per call and decrements `waiting` only as it removes the entry
    /// (P1380-1382): the entry of a `Taken` ticket is gone because that call's `finally` already
    /// ran, so a leave of a spent ticket changes nothing (finding L3a-1).
    pub fn leave_waiting(&mut self, ticket: WaitTicket) {
        if let Some(pos) = self.wait_lens.iter().position(|e| e.id == ticket.0) {
            self.wait_lens.remove(pos);
            self.waiting = (self.waiting - 1).max(0);
        }
    }

    /// `_release_control` (P1389-1393): unconditional, as Python is - `admitting` drops (floored
    /// at 0) and `self.ctl.release()` (P1393) runs whoever holds the lines: they go free and the
    /// holder clears with every release (finding L3a-2).
    pub fn release_control(&mut self) {
        self.admitting = (self.admitting - 1).max(0);
        self.ctl_free = true;
        self.ctl_holder = None;
    }

    /// `_may_go_solo` (P1398-1408): a request alone in a slot back to the solo path — at most
    /// `SOLO_AGAIN_MAX` times, with at least `SOLO_AGAIN_MIN_LEFT` tokens left, on a cached
    /// non-continuous engine that is not slot-0-locked, and only while it really is alone: one
    /// busy slot, nobody waiting, admitting or in any queue.
    #[must_use]
    pub fn may_go_solo(&self, left: i64, times: i64, embeddings: bool, facts: &EngineFacts) -> bool {
        if embeddings
            || times >= SOLO_AGAIN_MAX
            || left < SOLO_AGAIN_MIN_LEFT
            || !facts.batch.slot_cache
            || facts.batch.continuous
            || (facts.info.slot0_solo && !facts.info.solo_any_slot)
        {
            return false;
        }
        self.busy.iter().filter(|b| **b).count() == 1
            && self.waiting == 0
            && self.admitting == 0
            && self.admission.is_empty()
            && self.admission.room_empty()
    }

    /// `_shorter_waiting` (P1410-1415): a waiting prompt under half this length is worth giving
    /// way to, when `free` slots are free (the one it will run in, and the one the read waits in
    /// if it holds none yet).
    #[must_use]
    pub fn shorter_waiting(&self, plen: i64, free: i64) -> bool {
        let free_slots = self.busy.iter().filter(|b| !**b).count();
        i64::try_from(free_slots).unwrap_or(i64::MAX) >= free && self.wait_lens.iter().any(|e| e.plen * 2 <= plen)
    }

    /// `queue_depth`: requests waiting for the engine or a free slot (P1941-1944).
    #[must_use]
    pub fn queue_depth(&self) -> i64 {
        self.waiting + i64::try_from(self.admission.len()).unwrap_or(i64::MAX)
    }

    /// The slot index when the engine runs it; Python would raise `IndexError` here, the pure
    /// port changes nothing instead.
    fn checked(&self, slot: usize) -> Option<usize> {
        if slot < self.batch {
            Some(slot)
        } else {
            None
        }
    }
}
