//! TM9 (lane F, telemetry): the Basalt adapter's `INFO` words and the `Metrics`
//! figures - the two states the engine block and the counters read.
//!
//! Python: `ProcessEngine.info`, the `INFO k=v ...` facts of the engine's start-up and
//! of its run (`serve/engine/process.py` 109-115 `info_facts`, 322 `self.info = {}`,
//! 331-333 the BUILD.json `version` before any INFO line, 394 the merge before READY,
//! 438-439 the `engine=` overwrite at READY, 523-526 the merge after READY, 719/748
//! the restart's save-and-merge), and the
//! server's figures for a finished request (`serve/service.py` 1280
//! `read = (prompt_tokens or 0) - (reused or 0)`, 2304-2309 the totals it adds).
//!
//! The state lives where Python keeps it: [`InfoWords`] is the dict, updated in place as
//! the lines arrive (before READY through the handshake's `INFO` merge, after READY
//! through the `info` queue - [`feed_words`]), and [`MetricsAgg`] the counters a finished
//! request adds. The counters are atomics because `metrics()` reads them from another
//! task than the session task's, and the workspace bans locks (plan §7 - the same reason
//! [`ConvFiguresCell`](crate::basalt::backend::conv::ConvFiguresCell) is a `watch`
//! sender in an `Arc`).
//!
//! Of the words llm-stats reads from the engine block (`serve/service.py` 1232-1238
//! assembles it; TM10): `version` is ported (P331-333, P438-439); `quant`, `kv`,
//! `slot_cards` and `spill_total` are INFO words, carried verbatim. `model_label` has no
//! Basalt source - llm-stats reads it only for the `maya` engine (llm-stats 1290-1293),
//! so nothing here answers it; `expert_total` is derived server-side by TM10 from
//! `spill_total`, not an INFO word.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use tokio::sync::{mpsc, watch};

use flowtilla_config::pydigits;

use crate::backend::Metrics;
use crate::basalt::backend::lines::RoutedLine;

/// The word map: `serde_json`'s `preserve_order` feature (the workspace enables it) makes
/// its `Map` insertion-ordered, so a repeated key keeps its first place and takes the
/// last value, as a Python dict does.
type WordMap = serde_json::Map<String, serde_json::Value>;

/// What `ProcessEngine.info` holds: the engine's `INFO` words, in arrival order,
/// integers as integers and everything else as the engine sent it.
#[derive(Clone, Debug, Default)]
pub struct InfoWords {
    words: WordMap,
    /// An INFO word arrived at least once: `engine_info()` answers `Unsupported` before
    /// that - the BUILD.json `version` seed is not an INFO word.
    saw_info: bool,
    /// The `engine` word THIS spawn's own INFO lines carried: the READY overwrite
    /// (P438-439) runs on the new process's map, before the restart's merge (P748),
    /// so a surviving `engine` word from the previous process must never overwrite
    /// the new version. Cleared by [`Self::reset`], set by [`Self::update_line`].
    spawn_engine: Option<serde_json::Value>,
    /// The map the restart SAVED apart (`info = dict(self.info)`,
    /// `basalt @ 0db0a4faa serve/engine/process.py` P719) with its `saw_info`: the new
    /// process's `__init__` rebuilds a fresh map (P322), and the merge
    /// ({**saved, **words}, P748) runs at READY ([`Self::merge_saved`]) - a failed start
    /// never reaches it, so [`Self::drop_saved`] loses the old words with the failed
    /// process (P719's save is a local of the failed `restart`).
    saved: Option<(WordMap, bool)>,
    /// The generation of the process these words belong to: a write names its own
    /// process's generation and lands only when it matches (Python's `if self.proc is
    /// proc`, `basalt @ 0db0a4faa serve/engine/process.py` 525). Stamped by
    /// [`Tm9::reset_for_spawn`] before its first await.
    generation: u64,
}

impl InfoWords {
    /// `self.info = {}` (process.py P322): no words, and no INFO word seen yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The per-spawn reset (`basalt @ 0db0a4faa serve/engine/process.py` P719, P322,
    /// P331-333): the restart SAVES the old map apart (`info = dict(self.info)`, P719)
    /// and the new `__init__` rebuilds a fresh one (`self.info = {}`, P322) - until the
    /// READY merge ([`Self::merge_saved`], P748) the words are the NEW process's alone,
    /// and a failed start drops the save ([`Self::drop_saved`]) so the old words are
    /// lost with it. The fresh map carries the new process's BUILD.json version seed
    /// (P331-333), and `saw_info` is false: the new process has sent no INFO word yet,
    /// so `engine_info()` answers `Unsupported` until its first one. The `generation`
    /// stamp is NOT touched here: [`Tm9::reset_for_spawn`] stamps it up front, before
    /// this reset (and before its first await).
    pub fn reset(&mut self, version: serde_json::Value) {
        self.saved = Some((std::mem::take(&mut self.words), self.saw_info));
        self.saw_info = false;
        self.spawn_engine = None;
        self.set_version(version);
    }

    /// The READY merge (`basalt @ 0db0a4faa serve/engine/process.py` P748:
    /// `self.info = {**info, **self.info}`) - the end of a SUCCESSFUL start, after the
    /// post-READY set-up: shared keys take the new value at the saved key's place,
    /// saved-only keys keep their order, new keys append. `saw_info` stands when either
    /// process saw an INFO word: the merged map carries those words. A start that
    /// failed never reaches here - [`Self::drop_saved`] runs instead.
    pub fn merge_saved(&mut self) {
        let Some((saved, saved_saw)) = self.saved.take() else {
            return;
        };
        let mut merged = WordMap::new();
        for (key, value) in saved {
            merged.insert(key, value);
        }
        for (key, value) in std::mem::take(&mut self.words) {
            merged.insert(key, value);
        }
        self.words = merged;
        self.saw_info = self.saw_info || saved_saw;
    }

    /// The failed start's drop: P748 is past the raise, so the save is lost and the
    /// old words go with it - the words stand as the FAILED process left them
    /// (its version seed and the INFO lines that arrived before it died).
    pub fn drop_saved(&mut self) {
        self.saved = None;
    }

    /// `self.info["version"] = ...` (P331-333): the BUILD.json version before any INFO
    /// line, `Null` where the release has no BUILD.json (P333).
    pub fn set_version(&mut self, version: serde_json::Value) {
        self.words.insert("version".to_string(), version);
    }

    /// `self.info.update(info_facts(line))` (P394 before READY, P526 after): every word
    /// of the line merged - a repeated key keeps its first place and takes the value, as
    /// a dict does. An `INFO` line with no word merges nothing, and is not a word seen.
    /// An `engine` word is also noted for this spawn's READY overwrite ([`Self::engine_override`]).
    pub fn update_line(&mut self, line: &str) {
        let facts = info_facts(line);
        if facts.is_empty() {
            return;
        }
        self.saw_info = true;
        for (key, value) in facts {
            if key == "engine" {
                self.spawn_engine = Some(value.clone());
            }
            self.words.insert(key, value);
        }
    }

    /// The generation these words belong to.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Stamp the process these words now belong to.
    pub fn set_generation(&mut self, generation: u64) {
        self.generation = generation;
    }

    /// [`Self::update_line`] for the process `generation` names: `false`, and nothing
    /// changes, when the words belong to another process - the check and the write run
    /// as one step, so a respawn cannot slip between them.
    pub fn update_line_for(&mut self, generation: u64, line: &str) -> bool {
        if self.generation != generation {
            return false;
        }
        self.update_line(line);
        true
    }

    /// One `VRAM`/`SLEEP`/`WAKE` answer folded into the words
    /// (`basalt @ 0db0a4faa serve/engine/process.py` 855-861): the answer's pairs
    /// parsed by the same int rule as an `INFO` line's (P857-859 = P114, so the
    /// divergences of [`int_or_string`] are these too), `expert_slots`/`vram_free_mib`
    /// merged when the answer carries them, and the WHOLE answer under `vram` - the
    /// reference's nested dict, not a flat text. Not an `INFO` word: the [`Self::snapshot`]
    /// gate does not move on it.
    pub fn note_vram(&mut self, figures: &[(String, String)]) {
        let mut out = WordMap::new();
        for (key, value) in figures {
            out.insert(key.clone(), int_or_string(value));
        }
        for key in ["expert_slots", "vram_free_mib"] {
            if let Some(value) = out.get(key).cloned() {
                self.words.insert(key.to_string(), value);
            }
        }
        self.words.insert("vram".to_string(), serde_json::Value::Object(out));
    }

    /// The READY overwrite (P438-439): an engine's own version (`engine=`) beats the
    /// BUILD.json fallback - `str(self.info["engine"])`, the word's string form (the
    /// decimal text of an integer it arrived as). A word that is falsy in Python (the
    /// empty string, `0`) leaves the version alone. The word read is the ONE this
    /// spawn's INFO lines carried ([`Self::spawn_engine`]): P438-439 runs on the new
    /// process's own map, before the restart's merge (P748), so a surviving `engine`
    /// word from the previous process never overwrites the new version.
    pub fn engine_override(&mut self) {
        let Some(engine) = self.spawn_engine.as_ref().filter(|value| py_truthy(value)) else {
            return;
        };
        let engine = engine.clone();
        // `str(self.info["engine"])` (P439): a string is itself; an integer is its
        // decimal text (`info_facts` produces strings and integers only).
        let text = match engine.as_str() {
            Some(text) => text.to_string(),
            None => engine.to_string(),
        };
        self.words
            .insert("version".to_string(), serde_json::Value::String(text));
    }

    /// The version this spawn holds at READY - [`Self::engine_override`]'s answer: the
    /// `engine=` word's string when this spawn carried a truthy one, else the BUILD.json
    /// `version` seed, `None` where neither holds a usable string (no word, `Null`, or an
    /// empty string). The version gate (the verified ranges in
    /// [`crate::basalt::wire_profile::RANGES`]) reads it once, at the end of
    /// the handshake - where Python reads the version back (P437-439) - so the gate sees
    /// the INFO word's string as the engine gave it, and BUILD.json only where the word
    /// is absent.
    #[must_use]
    pub fn ready_version(&self) -> Option<String> {
        match self.words.get("version") {
            Some(serde_json::Value::String(text)) if !text.is_empty() => Some(text.clone()),
            Some(serde_json::Value::String(_) | serde_json::Value::Null) | None => None,
            Some(other) => Some(other.to_string()),
        }
    }

    /// An INFO word arrived at least once: `engine_info()` answers `Unsupported` before
    /// that.
    #[must_use]
    pub fn has_words(&self) -> bool {
        self.saw_info
    }

    /// The words as they stand.
    #[must_use]
    pub fn map(&self) -> &WordMap {
        &self.words
    }

    /// The words when an INFO word arrived, `None` before: the answer of
    /// [`Backend::engine_info`](crate::backend::Backend::engine_info).
    #[must_use]
    pub fn snapshot(&self) -> Option<WordMap> {
        self.has_words().then(|| self.words.clone())
    }
}

/// The cell the backend shares its [`InfoWords`] through: a `watch` sender in an `Arc`,
/// the pattern `conv.rs`'s [`ConvFiguresCell`](crate::basalt::backend::conv::ConvFiguresCell)
/// uses - `send_modify` updates in place and answers synchronously, `borrow` reads.
pub type InfoWordsCell = Arc<watch::Sender<InfoWords>>;

/// The counters a finished request adds, and the live request count: atomics, because
/// `metrics()` reads them from another task than the session task's, and the workspace
/// bans locks (plan §7). Shared through an `Arc` (never cloned).
#[derive(Debug, Default)]
pub struct MetricsAgg {
    /// The prompt tokens read since the engine came up, cache hits excluded.
    prompt: AtomicU64,
    /// The prompt tokens served from the engine's prefix cache since the engine came
    /// up: Python's `reused` total (`basalt @ 0db0a4faa serve/service.py` 2304-2305),
    /// exposed as `basalt_prefix_cache_hit_tokens_total` (`serve/prometheus.py`
    /// 189-195). Python's exposed `basalt_prompt_tokens_total` is this plus
    /// [`Self::prompt`].
    hits: AtomicU64,
    /// The reply tokens generated since the engine came up.
    generated: AtomicU64,
    /// The requests running now - the session task's live count, mirrored here.
    processing: AtomicU32,
    /// `queue_depth`: the requests waiting for the engine or a free slot
    /// (`basalt @ 0db0a4faa serve/engine/process.py` 1941-1944), mirrored from the
    /// session task's board - the `waiting` the read-time active count subtracts.
    queued: AtomicU32,
    /// `batch`: the slots the engine actually runs (process.py 447), mirrored from the
    /// board - the `total` the read-time active count is capped at.
    slots: AtomicU32,
}

impl MetricsAgg {
    /// Zeroed counters: a fresh engine process has served nothing yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// A request's core is placed: it runs. This is Python's `running` - `len(self.live_reqs)`
    /// (`basalt @ 0db0a4faa serve/service.py` 1082): the requests the engine took. The
    /// read-time figure subtracts the WAITING ones ([`Self::note_queue`]): a request still
    /// waiting for a slot or KV room is not `active` (service.py 1078-1087).
    pub fn request_started(&self) {
        self.processing.fetch_add(1, Ordering::SeqCst);
    }

    /// A request's ending: it no longer runs. The count follows REQUESTS (Python's
    /// `slots.active`, `serve/service.py` 1082), not cores: a request that moves to a
    /// new core between passes is still one request, and a drained core with no request
    /// is not running. Within a generation it is called once per request that started -
    /// the request side's `ending` guard - so an end without a start is impossible by
    /// construction. A STALE-process end is the caller's generation check to skip
    /// (Python's `if self.proc is proc`, `basalt @ 0db0a4faa serve/engine/process.py`
    /// 525); this saturating decrement is the backstop under that check for the one
    /// window the check cannot close - the check passing and the respawn's
    /// `reset_for_spawn` landing before this decrement - so a late end clamps at 0
    /// instead of wrapping the fresh count to ~4.29e9. The clamp hides nothing within
    /// a generation: there the decrement is plain once-per-started-request by
    /// construction.
    pub fn request_ended(&self) {
        self.processing
            .update(Ordering::SeqCst, Ordering::SeqCst, |current: u32| {
                current.saturating_sub(1)
            });
    }

    /// The figures ONE finished request adds at its ending - the prompt read, its cache
    /// hits, and the tokens written. Python's `finally` adds them for EVERY ending of a
    /// request the engine took - cancel, disconnect, engine error, engine death, even
    /// with no DONE (`serve/service.py` 2282-2309): `prompt += prompt_tokens_seen(len(ids), last)`
    /// with `last` the request's last DONE or `{}`, `reused += last.reused or 0`,
    /// `written += n`. The prompt figure added HERE is the read -
    /// `prompt_tokens_seen(len(ids), last) - last.reused`, the server's own
    /// `read = prompt - reused` (`serve/service.py` 1280, the prefill-rate record's
    /// quantity); `hits` is that DONE's `reused` - Python's `totals["reused"]`, the
    /// counter `/metrics` exposes as `basalt_prefix_cache_hit_tokens_total`. Python's
    /// exposed `basalt_prompt_tokens_total` (`serve/service.py` 2304-2305,
    /// `serve/prometheus.py` 189-195) is the two summed:
    /// [`Metrics::prompt_tokens_total`](crate::backend::Metrics::prompt_tokens_total) +
    /// [`Metrics::prefix_cache_hit_tokens_total`](crate::backend::Metrics::prefix_cache_hit_tokens_total).
    /// The caller computes the figures from the request's own state
    /// ([`prompt_tokens_seen`] and the deltas the producer took), so every ending
    /// answers the same rule.
    pub fn note_figures(&self, prompt_read: u64, hits: u64, generated: u64) {
        self.prompt.fetch_add(prompt_read, Ordering::SeqCst);
        self.hits.fetch_add(hits, Ordering::SeqCst);
        self.generated.fetch_add(generated, Ordering::SeqCst);
    }

    /// The board's waiting figures, mirrored by the session task that owns the board (the
    /// same reason the counters are atomics): `depth` is [`queue_depth`]
    /// (`basalt @ 0db0a4faa serve/engine/process.py` 1941-1944 - `self.waiting +
    /// len(self.admission)`, mirrored at `board.rs`'s `queue_depth`) and `slots` is the
    /// engine's `batch` (process.py 447). [`Self::snapshot`] computes the active count
    /// from them at read time.
    pub fn note_queue(&self, depth: u32, slots: u32) {
        self.queued.store(depth, Ordering::SeqCst);
        self.slots.store(slots, Ordering::SeqCst);
    }

    /// A new engine process starts its counters fresh (`Metrics`: the figures are "since
    /// the engine came up").
    pub fn reset(&self) {
        self.prompt.store(0, Ordering::SeqCst);
        self.hits.store(0, Ordering::SeqCst);
        self.generated.store(0, Ordering::SeqCst);
        self.processing.store(0, Ordering::SeqCst);
        self.queued.store(0, Ordering::SeqCst);
        self.slots.store(0, Ordering::SeqCst);
    }

    /// The `Metrics` figures. `kv_used_frac` is `None`: Basalt reports no KV share
    /// (`INFO` carries no KV-usage word, and the engine block reads none).
    ///
    /// `requests_processing` is Python's `slots.active` (`basalt @ 0db0a4faa
    /// serve/service.py` 1078-1087), computed HERE at read time: `max(0, min(max(1,
    /// total), running - waiting))` - the started requests ([`Self::request_started`])
    /// minus the ones waiting for the engine or a free slot ([`Self::note_queue`],
    /// `queue_depth`), capped at the slot count. The waiting count is subtracted ONLY for
    /// a batched engine with a nonzero depth: Python S 1084 is `waiting = depth() if
    /// total and depth else 0`, so a SOLO engine (total == 0) subtracts nothing - its board
    /// depth is ignored. Counting at placement alone would count a request still waiting for
    /// admission (before `board.admission.arrive()`, `batch_end.rs`) as processing, and
    /// nothing would cap the count at the slots.
    #[must_use]
    pub fn snapshot(&self) -> Metrics {
        let started = self.processing.load(Ordering::SeqCst);
        let depth = self.queued.load(Ordering::SeqCst);
        let total = self.slots.load(Ordering::SeqCst);
        // Python S 1084: `waiting = depth() if total and depth else 0` - a solo engine
        // (total == 0) subtracts nothing; a batched engine with a nonzero depth subtracts it.
        let waiting = if total > 0 && depth > 0 { depth } else { 0 };
        Metrics {
            prompt_tokens_total: self.prompt.load(Ordering::SeqCst),
            // Basalt reports its cache hits: the counter is its own, 0 until a DONE
            // carries a `reused`.
            prefix_cache_hit_tokens_total: Some(self.hits.load(Ordering::SeqCst)),
            generated_tokens_total: self.generated.load(Ordering::SeqCst),
            // Python S 1078-1087: `active = max(0, min(max(1, total), running - waiting))`.
            requests_processing: started.saturating_sub(waiting).min(total.max(1)),
            kv_used_frac: None,
        }
    }
}

/// One process's counters. The cell is SWAPPED WHOLE through [`Tm9::metrics`] at every
/// spawn, so a writer that looked the old generation's aggregator up keeps writing to that
/// (now orphaned) one and its figures never reach the new process's counters.
pub type MetricsAggCell = Arc<MetricsAgg>;

/// The adapter's per-process telemetry state: the [`InfoWords`] cell, ONE [`MetricsAgg`]
/// per process, and the generation of the process they belong to. The `metrics` cell holds
/// the live process's aggregator together WITH its generation and is SWAPPED WHOLE at every
/// spawn ([`Tm9::reset_for_spawn`]) - never zeroed in place - so a writer that looks a
/// generation's aggregator up through [`Tm9::metrics_for`] gets, within one `borrow`, either
/// that generation's still-live aggregator or nothing; a later respawn swaps in a fresh one
/// and orphans the old, so the old task's late write lands on the orphaned aggregator, never
/// the new process's. This whole-tuple swap is the atomic form of Python's
/// `if self.proc is proc` (`basalt @ 0db0a4faa serve/engine/process.py` 525): the
/// check-then-add window the old shared aggregator had (the check passing, the respawn's
/// reset zeroing, then the old add landing on the new counters) cannot happen.
pub struct Tm9 {
    /// The engine's `INFO` words (process.py P322, P331-333, P394, P438-439, P523-526).
    pub info: InfoWordsCell,
    /// One aggregator per process, paired with the generation it belongs to, in a `watch`
    /// swapped whole at every spawn. The finished requests' figures and the live count
    /// (service.py 1280, 2304-2309). Reach it through [`Tm9::metrics_for`] (a live
    /// generation's aggregator) or [`Tm9::metrics_snapshot`] (the live process's figures);
    /// never hold the `Arc` across a spawn expecting it to be the live one.
    pub metrics: watch::Sender<(u64, MetricsAggCell)>,
    /// The generation of the process this cell belongs to - Python's `self.proc`,
    /// whose identity the old `_pump`'s every write guards with
    /// `if self.proc is proc` (`basalt @ 0db0a4faa serve/engine/process.py` 525):
    /// a respawn stores the new generation here (and swaps the `metrics` aggregator to
    /// match), and the late writes of the old task and side task are stale from that
    /// moment. Generations are never reused, so the number IS the process identity.
    pub generation: AtomicU64,
}

/// A fresh cell for one fresh backend: empty words in their `watch` channel, its receiver
/// dropped (`send_modify` and `borrow` work from the sender - the `conv.rs` pattern), a
/// zeroed aggregator paired with generation 0, and the generation counter at 0 - no process
/// has taken the cell yet, so every spawned task's generation (never 0) finds it stale
/// until the first [`Tm9::reset_for_spawn`] swaps the aggregator to match.
#[must_use]
pub fn new_cell() -> Tm9Cell {
    Arc::new(Tm9 {
        info: Arc::new(watch::channel(InfoWords::new()).0),
        metrics: watch::channel((0, Arc::new(MetricsAgg::new()))).0,
        generation: AtomicU64::new(0),
    })
}

/// The [`Tm9`] cell.
pub type Tm9Cell = Arc<Tm9>;

impl Tm9 {
    /// A new engine process starts its counters fresh, and the restart SAVES the old map
    /// apart (`basalt @ 0db0a4faa serve/engine/process.py` P719 `info = dict(self.info)`,
    /// P322 `self.info = {}`): [`InfoWords::reset`] holds the old words aside and seeds
    /// the new BUILD.json version (read here, where Python reads it, once per start);
    /// the merge (P748) runs at a successful READY ([`InfoWords::merge_saved`], called
    /// from `start.rs`'s success path) and a failed start drops the save
    /// ([`InfoWords::drop_saved`]) - the old words are lost with the failed process.
    /// The generation is stored and the aggregator swapped in ONE synchronous step at the top -
    /// no await between them: Python's `restart` replaces `self.proc` and the old `_pump`'s every
    /// write guards with `if self.proc is proc` (P525) - from this store on, the old task's and
    /// the old side task's late writes are stale and skipped. The counters are NOT zeroed in
    /// place: `send_replace` swaps in a fresh aggregator paired with the new generation,
    /// orphaning the old one, so a late write that raced this swap and still named the old
    /// generation lands on the old aggregator (see [`Tm9::metrics_for`]), never the new process's
    /// - unlike a shared `reset`, which the old writer could land on after it zeroed.
    ///
    /// The swap sits BEFORE the BUILD.json read for cancel-safety (TM9 round 6, L7): a start
    /// future can be dropped at that await (the router abandons the start, the replica shuts
    /// down), and a future dropped at an await leaves behind only what ran before it. Swapping
    /// after the read would leave such a cell naming the new generation while its aggregator is
    /// still the OLD process's - and `metrics_for(old generation)` keeps answering that aggregator,
    /// so the dead process's late writes land on exactly what `metrics()` reports. With the pair
    /// swapped up front, the abandoned start still leaves a cell whose figures, and whose
    /// staleness rule, belong to the new process. The words' OWNER is stamped up front too
    /// ([`InfoWords::set_generation`], same synchronous step): even an abandoned start leaves
    /// the words naming the new process, so the old process's late INFO lines are refused from
    /// here on - the words' form of the same `if self.proc is proc` guard (P525). Only the
    /// words' CONTENTS - which NEED the version the await reads - are still set after it.
    pub async fn reset_for_spawn(&self, engine_bin: &str, generation: u64) {
        self.generation.store(generation, Ordering::SeqCst);
        self.metrics.send_replace((generation, Arc::new(MetricsAgg::new())));
        self.info.send_modify(|words| words.set_generation(generation));
        let version = build_version(engine_bin).await;
        self.info.send_modify(|words| words.reset(version));
    }

    /// The aggregator of the process `generation` names, if that process is still the live
    /// one. A write through it after a later respawn lands on the old, orphaned aggregator,
    /// never the new process's.
    #[must_use]
    pub fn metrics_for(&self, generation: u64) -> Option<MetricsAggCell> {
        let held = self.metrics.borrow();
        (held.0 == generation).then(|| Arc::clone(&held.1))
    }

    /// The live process's figures.
    #[must_use]
    pub fn metrics_snapshot(&self) -> Metrics {
        self.metrics.borrow().1.snapshot()
    }
}

/// The `INFO ` queue after READY (P523-526): every line's facts merged into the words,
/// as `_pump`'s `self.info.update(info_facts(line))` does - the one merge the side task
/// owes the backend (the `CONV`, `TRACE` and `FATAL` queues beside it stay drains).
/// The generation is the side task's own process's, and the check runs INSIDE the words'
/// own [`InfoWords::update_line_for`] under the watch's write lock (`send_if_modified`),
/// never before it: a respawn cannot slip between the check and the write, so a line of
/// another generation - Python's `if self.proc is proc` (P525) drops it - never lands on
/// the new process's map (TM9 round 7: the pre-fix check-then-`send_modify` pair had that
/// window).
pub async fn feed_words(mut rx: mpsc::UnboundedReceiver<RoutedLine>, tm9: Tm9Cell, generation: u64) {
    while let Some(line) = rx.recv().await {
        tm9.info
            .send_if_modified(|held| held.update_line_for(generation, &line.text));
    }
}

/// `info_facts` (P109-115): the words after the first, split on whitespace; a key and a
/// value split at the first `=` (a word with no `=` is a key with the empty value, as
/// `partition` gives it); a value that is an integer stays one, everything else stays
/// the string the engine sent.
fn info_facts(line: &str) -> Vec<(String, serde_json::Value)> {
    let mut facts = Vec::new();
    for word in line.split_whitespace().skip(1) {
        let (key, value) = word.split_once('=').unwrap_or((word, ""));
        facts.push((key.to_string(), int_or_string(value)));
    }
    facts
}

/// Python's `int(v) if v.lstrip("-").isdigit() else v` (process.py:114
/// `info_facts`, and :859 the VRAM answer's parse - the same rule, P857-859 =
/// P114), through [`pydigits`](flowtilla_config::pydigits): the leading dashes
/// stripped as Python's `lstrip` does, the rest `isdigit` - every Unicode digit,
/// not just ASCII - and the magnitude `decimal_value`, Python's `int()` on it
/// (mixed scripts included: `int("１２3") == 123`), the sign applied and the
/// result fitted to `i64`. Documented divergences, as `conv.rs`'s `ConvValue`:
/// at most one dash - `int()` takes one sign, so `--5` raises `ValueError` there
/// and stays a string here (a `rust_differs` case, `gen.py`); likewise a
/// Digit-not-Decimal word (`"²"`: `isdigit` passes, `int()` raises) stays a
/// string - the helper's `None` in place of the raise; and a word beyond `i64`
/// stays a string (Python's int is unbounded).
fn int_or_string(value: &str) -> serde_json::Value {
    let stripped = value.trim_start_matches('-');
    if !pydigits::isdigit(stripped) || value.len() - stripped.len() > 1 {
        return serde_json::Value::String(value.to_string());
    }
    let magnitude = pydigits::decimal_value(stripped).and_then(|value| i128::try_from(value).ok());
    let signed = match magnitude {
        Some(magnitude) if value.starts_with('-') => magnitude.checked_neg(),
        Some(magnitude) => Some(magnitude),
        None => None,
    };
    match signed.and_then(|magnitude| i64::try_from(magnitude).ok()) {
        Some(number) => serde_json::Value::Number(number.into()),
        None => serde_json::Value::String(value.to_string()),
    }
}

/// Python's truth of a word's value (P438 `if self.info.get("engine"):`): `info_facts`
/// produces strings and integers only - `""` and `0` are falsy, everything else truthy.
/// (The other arms answer as Python would, for a word no `INFO` line produces.)
fn py_truthy(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(flag) => *flag,
        serde_json::Value::Number(number) => number.as_i64().unwrap_or(1) != 0,
        serde_json::Value::String(text) => !text.is_empty(),
        serde_json::Value::Array(items) => !items.is_empty(),
        serde_json::Value::Object(entries) => !entries.is_empty(),
    }
}

/// The BUILD.json version beside the engine binary (P330-333): the release's `version`
/// value, `Null` where the file is missing or broken (Python's `except (OSError,
/// ValueError)` answers `None`, P333). A BUILD.json that parses to a non-object answers
/// `Null` here, where Python's `.get` would raise `AttributeError` - a malformed release
/// file, never a real one. The read runs on [`tokio::task::spawn_blocking`]:
/// `reset_for_spawn` runs inside the async start, and a synchronous read there
/// would block the runtime on a disk hit (tokio's `fs` module is a feature this
/// crate does not enable; `spawn_blocking` is the workspace's pattern -
/// `process/stop.rs`).
async fn build_version(engine_bin: &str) -> serde_json::Value {
    let Some(dir) = std::path::Path::new(engine_bin)
        .parent()
        .map(std::path::Path::to_path_buf)
    else {
        return serde_json::Value::Null;
    };
    let path = dir.join("BUILD.json");
    let read = tokio::task::spawn_blocking(move || std::fs::read_to_string(path)).await;
    let Ok(Ok(text)) = read else {
        // A read error is Python's `except (OSError, ...)`: no version, `Null`.
        return serde_json::Value::Null;
    };
    match serde_json::from_str::<serde_json::Value>(&text) {
        Ok(parsed) => parsed.get("version").cloned().unwrap_or(serde_json::Value::Null),
        Err(_) => serde_json::Value::Null,
    }
}

/// `prompt_tokens_seen` (basalt @ 0db0a4faa `serve/service.py` 2650-2655): the prompt
/// tokens a request got through - all of them, unless the last DONE shows a cancel
/// mid-read (`finish == "cancel"` with a `prompt_read`), then `reused + read`, capped at
/// the prompt. `last` is the request's last DONE, or `None` when no DONE arrived - the
/// reference settles with `last = {}` then (`serve/service.py` 2286-2288), and the seen
/// count is the whole prompt.
pub(super) fn prompt_tokens_seen(prompt_tokens: u32, last: Option<&crate::basalt::wire::Last>) -> u32 {
    let Some(last) = last else {
        return prompt_tokens;
    };
    let Some(read) = last.prompt_read else {
        return prompt_tokens;
    };
    if last.finish.as_deref() != Some("cancel") {
        return prompt_tokens;
    }
    let reused = u32::try_from(last.reused.unwrap_or(0).max(0)).unwrap_or(u32::MAX);
    let read = u32::try_from(read.max(0)).unwrap_or(u32::MAX);
    prompt_tokens.min(reused.saturating_add(read))
}

#[cfg(test)]
mod tests {
    use crate::backend::Metrics;

    use super::{new_cell, MetricsAgg};

    /// A directory whose BUILD.json is a FIFO with no writer: `build_version`'s blocking
    /// read parks in its open until [`ParkedBuild::release`] opens the write end (the
    /// reader then reads EOF), so a start polled once is CERTAIN to be pending. Dropping
    /// this releases it, so a failing test never leaves a blocked thread.
    #[cfg(unix)]
    struct ParkedBuild {
        dir: std::path::PathBuf,
        released: bool,
    }

    #[cfg(unix)]
    impl ParkedBuild {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("tm9-parked-{tag}-{}", std::process::id()));
            if dir.exists() {
                std::fs::remove_dir_all(&dir)
                    .unwrap_or_else(|err| panic!("clearing {} must succeed: {err}", dir.display()));
            }
            std::fs::create_dir_all(&dir)
                .unwrap_or_else(|err| panic!("creating {} must succeed: {err}", dir.display()));
            let fifo = dir.join("BUILD.json");
            let made = std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap_or_else(|err| panic!("mkfifo {} must run: {err}", fifo.display()));
            assert!(made.success(), "mkfifo {} exited {made}", fifo.display());
            Self { dir, released: false }
        }

        fn engine_bin(&self) -> String {
            self.dir
                .join("engine")
                .to_str()
                .unwrap_or_else(|| panic!("{} is not valid UTF-8", self.dir.display()))
                .to_string()
        }

        fn release(&mut self) {
            if self.released {
                return;
            }
            let fifo = self.dir.join("BUILD.json");
            let writer = std::fs::OpenOptions::new()
                .write(true)
                .open(&fifo)
                .unwrap_or_else(|err| panic!("opening {} for writing must unblock the reader: {err}", fifo.display()));
            drop(writer);
            self.released = true;
        }
    }

    #[cfg(unix)]
    impl Drop for ParkedBuild {
        fn drop(&mut self) {
            self.release();
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// Item C (TM9 round 3b): a SOLO engine - `batch` 0, so Python's `total == 0` -
    /// ignores the board's queue depth. `basalt @ 0db0a4faa serve/service.py` 1084 is
    /// `waiting = depth() if total and depth else 0`: with `total == 0` the waiting count
    /// is 0 and the depth is never subtracted, so a solo engine's `active` is its running
    /// request capped at `max(1, total)` = 1. A read-time formula that subtracted the
    /// depth unconditionally read a solo engine with one waiting request (started 1,
    /// depth 1) as 0 instead of 1.
    #[test]
    fn a_solo_engine_ignores_the_queue_depth() {
        let m = MetricsAgg::new();
        m.request_started(); // one request running
        m.note_queue(1, 0); // board depth 1, but a SOLO engine: slots (total) == 0
        assert_eq!(
            m.snapshot().requests_processing, 1,
            "a solo engine subtracts nothing (service.py 1084 `waiting = depth() if total and depth else 0`): the depth is ignored, the running request is the count"
        );
    }

    /// The live count's decrement clamps at zero. Since TM9 round 4 this is only a guard on
    /// a plain decrement (an end without a start would underflow), NOT the race's backstop:
    /// the respawn no longer zeroes a shared counter a late end could land on - each process
    /// has its own aggregator and a late end looks its own generation's up
    /// ([`Tm9::metrics_for`], returning nothing once the process is gone) - so the clamp is
    /// the saturating-subtract this counter uses on its own, a `0` instead of an underflow.
    #[test]
    fn the_late_end_clamps_the_fresh_count_at_zero() {
        let m = MetricsAgg::new();
        m.request_ended();
        assert_eq!(
            m.snapshot().requests_processing,
            0,
            "the late end clamped at zero instead of wrapping the fresh count"
        );
    }

    /// TM9 round 4: ONE aggregator per process. A respawn swaps in a fresh aggregator and
    /// orphans the old; a late write from an OLD task that looked its generation's aggregator
    /// up BEFORE the respawn lands on the OLD, orphaned aggregator (the `Arc` it still holds),
    /// never the new process's - so the new process's `metrics_snapshot()` stays at the fresh
    /// aggregator's figures (every counter 0, the hits the fresh process reports as `Some(0)`)
    /// and the old generation is no longer live while the new one is.
    /// This is the guard Python gets from `if self.proc is proc`
    /// (`basalt @ 0db0a4faa serve/engine/process.py` 525). The old code shared one `MetricsAgg`
    /// and zeroed it in place, so this write-after-respawn landed on the new process's
    /// counters; the test is red before the fix (the swap in `reset_for_spawn`), and P30
    /// (zero the live aggregator in place, keep the same `Arc`) makes it red again.
    #[tokio::test]
    async fn a_write_that_lands_after_a_respawn_never_reaches_the_new_process() {
        let cell = new_cell();
        // The first process is live; the writer looks its aggregator up while it still is.
        cell.reset_for_spawn("engine", 1).await;
        let Some(old) = cell.metrics_for(1) else {
            panic!("gen 1 is the live process, so its aggregator is looked up");
        };
        // The respawn lands: gen 2 installs a fresh aggregator, orphaning gen 1's.
        cell.reset_for_spawn("engine", 2).await;
        // The late writes, through the aggregator the old task still holds.
        old.request_started();
        old.note_figures(5, 0, 7);
        old.note_queue(3, 4);
        // The new process's figures are untouched by the old process's late writes:
        // every counter is the fresh aggregator's 0, the hits among them (a fresh
        // Basalt process REPORTS its hits, 0 of them - the `Some(0)` of `snapshot`).
        assert_eq!(
            cell.metrics_snapshot(),
            Metrics {
                prefix_cache_hit_tokens_total: Some(0),
                ..Metrics::default()
            },
            "a late write from the old process never reached the new process's counters"
        );
        assert!(
            cell.metrics_for(1).is_none(),
            "gen 1's aggregator is orphaned once gen 2 is live"
        );
        assert!(cell.metrics_for(2).is_some(), "gen 2's aggregator is the live one");
    }

    /// TM9 round 6 (LOW L7): the aggregator swap is CANCEL-SAFE. `reset_for_spawn` stores the
    /// generation AND swaps the aggregator in one synchronous step, before its BUILD.json await,
    /// so a start future dropped at that await - the router abandons the start, the replica shuts
    /// down - still leaves a cell that belongs to the new process: `metrics()` answers the fresh
    /// aggregator, and the old process's late writes (through the aggregator its generation still
    /// names, which the abandoned cell would still have been holding) reach nothing. With the swap
    /// left after the await, the abandoned start leaves the cell naming generation 2 while its
    /// aggregator is generation 1's: `metrics_for(2)` answers nothing and `metrics()` reports the
    /// dead process (P36 bites exactly there). The future is polled EXACTLY ONCE, so nothing here
    /// waits on a timer, and TM9 round 8 makes the park CERTAIN, not a timing artifact: gen 2's
    /// `engine_bin` sits in a [`ParkedBuild`], whose BUILD.json is a FIFO with no writer, so
    /// `build_version`'s blocking read CANNOT finish inside the poll - the one poll returns
    /// Pending and the `is_pending` assert below is what proves the future is dropped AT the
    /// await, the cancel point this test guards.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_start_dropped_at_its_await_already_swapped_the_aggregator() {
        let cell = new_cell();
        cell.reset_for_spawn("engine", 1).await;
        let Some(old) = cell.metrics_for(1) else {
            panic!("gen 1 is the live process, so its aggregator is looked up");
        };
        old.note_figures(11, 3, 9);
        old.request_started();
        // The start of generation 2, polled EXACTLY ONCE and dropped at the block's end -
        // the cancel point, exactly like the router abandoning the start. The FIFO BUILD.json
        // parks it THERE: the one poll cannot run the start through.
        let mut parked = ParkedBuild::new("a_start_dropped_at_its_await_already_swapped_the_aggregator");
        let engine_bin = parked.engine_bin();
        {
            let start2 = cell.reset_for_spawn(&engine_bin, 2);
            tokio::pin!(start2);
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            assert!(
                std::future::Future::poll(start2.as_mut(), &mut cx).is_pending(),
                "the start parks at the BUILD.json read - which is where a cancel may drop it"
            );
        }
        assert!(
            cell.metrics_for(2).is_some(),
            "the new generation's aggregator is already in place, though its start never finished"
        );
        assert!(
            cell.metrics_for(1).is_none(),
            "and generation 1's is orphaned: the abandoned start cannot leave two live processes"
        );
        // The dead process's late writes - the ones the abandoned start cannot outrun.
        old.request_started();
        old.note_figures(5, 7, 9);
        old.note_queue(3, 4);
        assert_eq!(
            cell.metrics_snapshot(),
            Metrics {
                prefix_cache_hit_tokens_total: Some(0),
                ..Metrics::default()
            },
            "metrics() reports the fresh aggregator, never the dead process's figures"
        );
        parked.release();
    }

    /// TM9 round 7 (MEDIUM): the INFO words refuse a stale generation INSIDE the watch's
    /// own write - the check and the write are ONE step ([`InfoWords::update_line_for`]
    /// through `send_if_modified`), the atomic form of Python's `if self.proc is proc`
    /// (`basalt @ 0db0a4faa serve/engine/process.py` 525). The old code checked the cell's
    /// generation and THEN called `send_modify`, so a respawn landing between the two let
    /// the old process's late INFO line merge into the NEW process's map. The words carry
    /// the generation of the process they belong to (stamped by `reset_for_spawn` up
    /// front), so a line naming another generation is refused and changes nothing - and
    /// the live generation's line still merges. P37 (the stamp check removed from
    /// `update_line_for`) makes this test red.
    #[tokio::test]
    async fn an_info_line_of_a_stale_generation_never_reaches_the_new_map() {
        let cell = new_cell();
        cell.reset_for_spawn("engine", 1).await;
        // The respawn: the words belong to generation 2 from here on.
        cell.reset_for_spawn("engine", 2).await;
        // The old generation's write, done the way `feed_words` does it: check and write
        // in one step under the watch's own lock.
        let landed = cell
            .info
            .send_if_modified(|held| held.update_line_for(1, "INFO stale=1"));
        assert!(
            !landed,
            "a line naming generation 1 is refused by words that belong to generation 2"
        );
        assert!(
            cell.info.borrow().map().get("stale").is_none(),
            "the refused line left no word on the new process's map"
        );
        // The SAME line through the generation the words belong to lands.
        let landed = cell
            .info
            .send_if_modified(|held| held.update_line_for(2, "INFO stale=1"));
        assert!(landed, "the live generation's line is accepted");
        assert_eq!(
            cell.info.borrow().map().get("stale"),
            Some(&serde_json::Value::Number(1.into())),
            "and its word is on the map"
        );
    }

    /// TM9 round 7 (MEDIUM, the cancel-safety half): the respawn stamps the words' owner
    /// in the same synchronous step as the generation store and the aggregator swap,
    /// BEFORE its BUILD.json await - so a start future dropped at that await (the router
    /// abandons the start, the replica shuts down) still leaves the words naming the NEW
    /// process, and the old process's late INFO lines are refused even though the
    /// abandoned start never reached `reset`. This is the words' twin of
    /// [`a_start_dropped_at_its_await_already_swapped_the_aggregator`] (round 6, L7). The
    /// future is polled EXACTLY ONCE, so nothing here waits on a timer, and TM9 round 8
    /// makes the park CERTAIN, not a timing artifact: gen 2's `engine_bin` sits in a
    /// [`ParkedBuild`], whose BUILD.json is a FIFO with no writer, so `build_version`'s
    /// blocking read CANNOT finish inside the poll - the one poll returns Pending and the
    /// `is_pending` assert below is what proves the start is dropped AT the await, where a
    /// cancel drops it. What may never happen there is words that do not yet name
    /// generation 2 - which is exactly what P38 (the early stamp removed) leaves: `reset`
    /// never stamps, so a start dropped at the await leaves the words on the old
    /// generation and the stale line lands.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_start_dropped_at_its_await_already_stamped_the_words() {
        let cell = new_cell();
        cell.reset_for_spawn("engine", 1).await;
        // The start of generation 2, polled EXACTLY ONCE and dropped at the block's end:
        // the FIFO BUILD.json parks it at the BUILD.json read there - the cancel point
        // this test is about.
        let mut parked = ParkedBuild::new("a_start_dropped_at_its_await_already_stamped_the_words");
        let engine_bin = parked.engine_bin();
        {
            let start2 = cell.reset_for_spawn(&engine_bin, 2);
            tokio::pin!(start2);
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            assert!(
                std::future::Future::poll(start2.as_mut(), &mut cx).is_pending(),
                "the start parks at the BUILD.json read - which is where a cancel may drop it"
            );
        }
        assert_eq!(
            cell.info.borrow().generation(),
            2,
            "the words belong to generation 2 whether or not its start ever passed the await"
        );
        let landed = cell
            .info
            .send_if_modified(|held| held.update_line_for(1, "INFO stale=1"));
        assert!(
            !landed,
            "the abandoned start cannot leave a window for the old process's late INFO line"
        );
        parked.release();
    }
}
