//! What one event does to the cores (the [`Task`] of [`session_run`](super::session_run), split by
//! the 400-line rule): where each routed line goes, what a core's [`Output`]s cost, and what an
//! event settles - the control lines their holder had not read, and the board every waiter looks
//! at again.
//!
//! The routing is the Python's, line for line: `_control` under the `self.ctl` lock (P1070-1164),
//! `prompt_lock` for the held-prompt answers (P1885) and `slot_thread` for a slot's queue
//! (P2000-2007, P1749).

use std::sync::atomic::Ordering;

use crate::basalt::render::{encode_rendered, render_text, RenderModel, RenderedText};
use crate::basalt::session::{EngineFacts, Input, Now, Output, Prompt as SessionPrompt, ReadNote, TextPrompt};
use crate::basalt::vision::workdir;
use crate::basalt::wire::{Command, EngineLine};
use crate::generate::{ContentPart, Delta, GenRequest};
use crate::outcome::EngineError;
use crate::shaping::CTX_SLACK;

use super::owner_send;
use super::session_map::{claimed, pass_spec_of, spec_of};
use super::session_run::{unlink_resolved, Bound, Channel, Event, Live, RequestSide, SinkStops, Task};
use super::session_run_ctl::depth_of;
use super::session_run_live::{carries_a_token, prompt_len, round_ms, whole, PassTally, RequestOnce};
use super::session_task::{PromptIdsCell, SessionRequest};

impl Task {
    pub(super) async fn on_event(&mut self, event: Event) {
        match event {
            Event::Ctl(line) => self.pending_ctl.push_back(line.text),
            // `_hold_prompt`'s reply wait (P1902): the next hold in the order they were written.
            Event::Prompt(line) => {
                if let Some(id) = self.next_prompt() {
                    self.step(id, Input::Prompt(EngineLine::parse(&line.text))).await;
                }
            }
            Event::Slot(slot, line) => {
                self.board.slot_ends = self.ends.load(Ordering::Relaxed);
                if let Some(id) = self.slot_owner.get(slot).copied().flatten() {
                    self.step(id, Input::Slot(EngineLine::parse(&line.text))).await;
                }
            }
            // EOF is the `None` the reader's `finally` puts in every queue (P574-583): the request
            // that was not sent, the run cut short, the drain that ends "gone".
            Event::Closed(Channel::Ctl) => {
                self.ctl_closed = true;
                // A core that reads a slot queue gets its EOF from THAT queue's
                // `Closed(Slot(i))`, not the control EOF: `slot_q` is one queue per slot
                // and the pump `finally` ends each on its own `None` (P558-560, P574-583),
                // so the slot's last `BT`/`BDONE` still reach a core that owns a slot.
                for id in self.live() {
                    if self.reads_slot(id) {
                        continue;
                    }
                    self.step(id, Input::Eof).await;
                }
            }
            Event::Closed(Channel::Prompt) => {
                if let Some(id) = self.next_prompt() {
                    self.step(id, Input::Eof).await;
                }
            }
            Event::Closed(Channel::Slot(slot)) => {
                if let Some(id) = self.slot_owner.get(slot).copied().flatten() {
                    self.step(id, Input::Eof).await;
                }
            }
            // MV1b slice 5: the encode replies' EOF - Python's `_encode` raises
            // `EngineDied("the engine ended")` over the `None` the reader's
            // `finally` puts in every queue (P952-553, P574-583), and the jobs
            // still waiting for the lines never reached the pipe.
            Event::Closed(Channel::Enc) => self.enc_eof(),
            Event::Closed(Channel::Cache) => self.cache_eof(),
            Event::Closed(Channel::Trace) => self.trace_eof(),
            Event::Cache(line) => self.cache_event(line),
            Event::Trace(line) => self.trace_event(line),
            // MV1b slice 5: an `ENC OK `/`ENC ERR ` reply - the encode waiter's
            // line (reader.rs's `Dest::Enc`), never a control line.
            Event::Enc(line) => self.enc_event(&line),
            // C1a round 3b: the background encode of a rendered prompt's ids answered. The place
            // it names is the request that PARKED at its pass end waiting for them; one that is
            // not parked (already ended, or never waited) is left alone (`session_run_passes`).
            Event::Encoded(id) => self.encoded(id).await,
            // MV1b slice 6: a parked media request's pipeline answered - the
            // request resumes with its ids and embeddings file, or ends with
            // the pipeline's error (`session_run_media`).
            Event::Media(seq, outcome) => self.media_done(seq, outcome).await,
        }
    }

    /// A new request: its `SessionSpec` and its core. On a batched engine that is the
    /// `BatchCore` with the held prompt it sends first (P1417-1867, P1883-1898); on a solo one
    /// the request runs only when the control lines are free (P2017-2033 dispatches to the
    /// inline solo path, which reads the single `self.lines` queue), so while one core lives
    /// the request waits in [`Task::solo_q`].
    ///
    /// Fix 1: the queue also holds while it is NON-EMPTY and no core lives - the
    /// reservation in [`pump_solo`](Self::pump_solo) yields the free moment to a
    /// waiting encode, and a request arriving in that window takes its place at
    /// the BACK of the queue, never ahead of the requests already waiting.
    ///
    /// Fix 2 (solo admission over encode): the queue ALSO holds while an encode
    /// is in flight ([`enc_pending`](Task::enc_pending)) or waiting
    /// ([`enc_q`](Task::enc_q)) - Python's FIFO gives the encode its turn: its
    /// caller holds the FIFO across `_encode` (process.py 934-940), so a request
    /// arriving - text, ids or a cache-warm media list that resolves at once -
    /// waits for the encode instead of writing its GEN/GENI beside it. The
    /// encode's answer frees the moment and the loop's [`pump_solo`] starts the
    /// queue; no deadlock: `pump_enc` needs no free queue to run (a live core
    /// and a command in flight are its only waits, both bounded).
    pub(super) async fn add(&mut self, request: SessionRequest) {
        // Fix 2 (retired admission), fix 3 (closed lines): a retired engine
        // (fix 1's `retired`, set BEFORE the EOF lands) or closed control lines
        // take no work - the request owes the not-sent death its sibling over
        // closed lines gets, and a resolved request's combined file the unlink.
        // `ctl_job`'s request arm refuses on `ctl_closed || retired` first; this
        // guard keeps `add` honest for EVERY other caller, so a direct `add` over
        // closed lines (not yet retired) owes the same death, not a start.
        if self.retired || self.ctl_closed {
            unlink_resolved(request.embeddings.as_ref());
            request.producer.error(EngineError::Died {
                note: super::session_task::NOT_SENT.to_string(),
            });
            request.producer.end();
            return;
        }
        if self.solo
            && (self.cores.iter().any(Option::is_some)
                || !self.solo_q.is_empty()
                || self.enc_pending.is_some()
                || !self.enc_q.is_empty())
        {
            self.solo_q.push_back(request);
            return;
        }
        self.start(request).await;
    }

    /// Start one request's core: batched or solo by the READY slot count, its sink, and the
    /// first outputs (the held prompt, or the solo `GEN`/`GENI`/`GENT` head, P2034-2047).
    pub(super) async fn start(&mut self, request: SessionRequest) {
        let SessionRequest {
            request,
            producer,
            embeddings,
        } = request;
        // Fix 1: a RESOLVED media request - its prompt path is done (`MV1b`
        // slice 6's pipeline answered: ids prompt, settled cap, the combined
        // file's path) - skips the resolution and goes straight to the tail,
        // the file riding along to the spec and the request's side.
        if embeddings.is_some() {
            self.start_resolved(
                SessionRequest {
                    request,
                    producer,
                    embeddings,
                },
                None,
                None,
            )
            .await;
            return;
        }
        // S round 1c: a text prompt's unset cap and clip are resolved BEFORE the `SinkFacts`,
        // the spec and the sink are made (basalt @ 0db0a4faa, serve/handler.py 1414-1422,
        // `_completions`), so the sink's shaping sees Python's `max_new` and the spec carries
        // the resolved prompt; ids and message prompts come through unchanged.
        let (request, own) = resolve_text_prompt(request, self.facts.max_context);
        // C1a: a MEDIA-FREE message list reaches a `text_prompt` engine as the text Python's `Service.prepare`
        // renders for it (serve/service.py 1487-1504, 1515-1524), handed over as process.py 1889-1891 hands it.
        // C1a round 3b: a rendered one also carries the `RenderedText` it rendered - the session
        // encodes its ids in the background and the sink waits on them at a continuation.
        // MV1b slice 6: a MEDIA-carrying one parks - its pipeline reads, encodes and
        // prompt-paths off the loop, and re-enters admission RESOLVED (the arm
        // above) when it answers.
        let (request, own, rendered) = match resolve_message_prompt(request, self.render.as_deref(), &self.facts) {
            Ok(MessagePrompt::Untouched(request)) => (request, own, None),
            Ok(MessagePrompt::Media(request)) => {
                self.park_media(request, producer);
                return;
            }
            Ok(MessagePrompt::Text { request, prompt, text }) => (request, Some(prompt), Some(text)),
            Err(error) => {
                producer.error(error);
                producer.end();
                return;
            }
        };
        self.start_resolved(
            SessionRequest {
                request,
                producer,
                embeddings: None,
            },
            own,
            rendered,
        )
        .await;
    }

    /// The tail of [`start`](Self::start) from the request's resolved pieces on: the ids cell,
    /// the sink, the spec, the core and its first outputs. `own` is the session's own prompt (a
    /// text request's resolved prompt; a resolved media request's ids ride the REQUEST -
    /// `Prompt::Tokens` - and its `own` stays `None`), `rendered` the [`RenderedText`] a rendered
    /// prompt's background encode reads, and the request's `embeddings`
    /// (`MV1b` slice 6) the request's combined media file: every spec this makes carries it
    /// (Python's `run` passes `embeddings` to every `engine.generate`, process.py 1456, 1721),
    /// and the request's side unlinks it when it goes (`RequestSide`'s `Drop`).
    #[allow(clippy::too_many_lines)] // the tail of `start`, moved whole (the 400-line rule)
    pub(super) async fn start_resolved(
        &mut self,
        request: SessionRequest,
        mut own: Option<SessionPrompt>,
        mut rendered: Option<RenderedText>,
    ) {
        let SessionRequest {
            mut request,
            producer,
            embeddings,
        } = request;
        // C1a round 3b: a rendered prompt's ids land in this cell; a prompt that was not rendered
        // has none, so its sink never waits (`shaping/sink.rs`'s `pass_step`).
        let mut cell: Option<PromptIdsCell> = rendered
            .is_some()
            .then(|| std::sync::Arc::new(std::sync::OnceLock::new()));
        // The sink is made BEFORE the core (LE1b r1b): its `first_pass` words may REPLACE the
        // request's own for the first GEN (session_task.rs 109-116), and the `SinkFacts` it is
        // made from do not depend on the core (`sink_facts`).
        // The clip the sink's `first_pass` reads (C1a round 3b run 2b, service.py 1914): the own
        // prompt's word alone - an ids prompt, and a prompt that was not rendered, never clip.
        let prompt_clips = matches!(&own, Some(SessionPrompt::Text(text)) if text.clip);
        let mut facts = self.sink_facts(&request, cell.clone(), prompt_clips);
        // A request `spec_of` refuses (a message list) ends before its sink is made: the maker
        // runs for accepted requests only (the sink maker's contract, review finding 3).
        let mut own_spec = match spec_of(&request, own.as_ref()) {
            Ok(mut spec) => {
                // MV1b slice 6: a media request's spec carries its embeddings file.
                if let Some(path) = &embeddings {
                    spec.embeddings = Some(path.display().to_string());
                }
                spec
            }
            Err(error) => {
                if let Some(path) = &embeddings {
                    workdir::unlink_quietly(path);
                }
                producer.error(error);
                producer.end();
                return;
            }
        };
        let mut sink = (self.sinks)(&request, &facts);
        // basalt v0.10.0 `serve/service.py::Service.run`: `forced_now and has_grammar` with a
        // rendered prompt that ends with the forced opening - Python resolves it to ids before
        // the first GEN (`PromptText.resolve`), and the engine is handed the ids. The request
        // becomes that ids prompt: its spec, its facts and its sink are made again from it, so
        // the sink's first pass carries the offset of the ids prompt.
        let forced_text = rendered.as_ref().filter(|text| !text.tail.is_empty());
        if let (Some(text), Some(render)) = (forced_text, self.render.clone()) {
            if sink.forced_call_under_grammar() {
                match resolve_forced_prompt(&render, text, request.max_new, self.facts.max_context) {
                    Ok((ids, cap)) => {
                        request.input = crate::generate::Prompt::Tokens(ids);
                        request.max_new = cap;
                        own = None;
                        rendered = None;
                        cell = None;
                        facts = self.sink_facts(&request, None, false);
                        // An ids prompt `spec_of` always takes (no message list is left).
                        if let Ok(spec) = spec_of(&request, None) {
                            own_spec = spec;
                        }
                        sink = (self.sinks)(&request, &facts);
                    }
                    Err(error) => {
                        // Python raises inside `Service.run` after the turn began, so its
                        // `finally` counts the prompt as not sent (as the `pass_spec_of` arm below).
                        self.note_not_sent(&request);
                        producer.error(error);
                        producer.end();
                        return;
                    }
                }
            }
        }
        // basalt v0.10.0 serve/service.py::Service.run: the thinking-off grammar guard rewrites the
        // request's grammar before the first GEN. The own spec is taken again from the guarded
        // request (it was accepted above, so it is accepted again), the first pass's words below
        // read it, and the RequestSide keeps it for every later pass.
        if let Some(grammar) = sink.guarded_grammar() {
            request.grammar = Some(grammar);
            if let Ok(mut spec) = spec_of(&request, own.as_ref()) {
                if let Some(path) = &embeddings {
                    spec.embeddings = Some(path.display().to_string());
                }
                own_spec = spec;
            }
        }
        // The sink's first pass words (`LE1b`, `LE1b` r1c F3): pass 1 is the request's own
        // prompt, so a `Some` prompt in the words is dropped and ONLY that - the cap, the ban,
        // the reply and the grammar marks of the pass are kept (`PassWords.prompt: None`,
        // session_task.rs 110-112).
        let words = sink.first_pass().map(|mut words| {
            words.prompt = None;
            words
        });
        let spec = match words {
            None => own_spec,
            Some(words) => match pass_spec_of(&request, &words, own.as_ref()) {
                Ok(mut spec) => {
                    if let Some(path) = &embeddings {
                        spec.embeddings = Some(path.display().to_string());
                    }
                    spec
                }
                Err(error) => {
                    // TM9: the not-sent figures belong to THIS arm and not to the `spec_of`
                    // arm above: a refusal from the sink's first-pass words is after the
                    // turn - Python had set `busy` (`basalt @ 0db0a4faa serve/service.py`
                    // 1852) and passed `ensure_loaded` (1868-1884) - so its `finally`
                    // (2282-2309) adds them: the whole prompt (`last = {}`, no DONE),
                    // nothing written. (`spec_of` refuses a message list before the turn:
                    // no figures there. Today this arm is the safety net - `pass_spec_of`
                    // refuses only a message list, which `spec_of` refuses first - so the
                    // figures are unreachable, and a message list's own prompt length is 0
                    // (no ids); no test can tell this arm's refusal from `spec_of`'s.)
                    // Unreachable today: spec_of (line ~106) refuses the same Prompt::Messages input first, and words.prompt is forced None (~119-122); kept as a safety net (TM9 round 6 report, item 1c).
                    if let Some(path) = &embeddings {
                        workdir::unlink_quietly(path);
                    }
                    self.note_not_sent(&request);
                    producer.error(error);
                    producer.end();
                    return;
                }
            },
        };
        let (core, start) = self.new_core(&spec);
        // A SOLO token prompt has no engine line that counts it: the GEN head carries the ids
        // and `PT` is the text prompt's count alone (P2084), so the request's own length is the
        // count (TG1b-2). A batched engine's held prompt IS counted -
        // by the engine's own `PROMPT <handle> <n>` reply, which its core emits - and a prompt
        // `spec_of` refused never reached a core, so it owes no count either.
        let mut start = start;
        if self.solo {
            if let crate::generate::Prompt::Tokens(ids) = &request.input {
                start.push(Output::Counted {
                    n: i64::try_from(ids.len()).unwrap_or(i64::MAX),
                });
            }
        }
        // A core's place is its id for its whole life: a free place is taken, else the table grows.
        let free = self.cores.iter().position(Option::is_none);
        let id = free.unwrap_or_else(|| {
            self.cores.push(None);
            self.cores.len() - 1
        });
        // The silence clock starts with the run: from here the engine owes this request its
        // first token within `first_token` (R3b concern 3; armed at the START, like Python's
        // `silence` budget P2050 starting when the request is written - not at the submit,
        // which on a solo engine may have waited in the queue for another run).
        let first = Now(self.now().0 + self.bounds.first_token);
        if let Some(empty) = self.cores.get_mut(id) {
            *empty = Some(Live {
                core,
                req: Some(RequestSide {
                    sink,
                    producer,
                    stop_delivered: 0,
                    bound: Bound::First { at: first },
                    stalled: false,
                    stops: SinkStops::default(),
                    request,
                    own,
                    embeddings,
                    passes: PassTally::default(),
                    tm9: self.tm9.clone(),
                    generation: self.generation,
                    delivered: 0,
                    last_done: None,
                    ending: false,
                    next: None,
                    last_slot: None,
                    parked: None,
                    sent: RequestOnce::default(),
                    counted_n: None,
                    read_ms: None,
                    reused_raw: None,
                    prefill_done: None,
                    pass_tokens: 0,
                    win_done: (0, 0),
                    win_run: (0, 0),
                }),
            });
        }
        // C1a round 3b: the rendered prompt's ids are encoded OFF this loop, once its place is
        // known (`spawn_encode`).
        if let (Some(cell), Some(text), Some(render)) = (cell, rendered, self.render.clone()) {
            self.spawn_encode(id, cell, text, render);
        }
        // TM9: the request runs from here - the live count `metrics()` reads. Python's
        // `if self.proc is proc` (process.py 525): the counters belong to the LIVE
        // process - a request this task takes after a respawn swapped in a fresh aggregator
        // is not the new process's to count, and its ending is guarded the same way
        // (`metrics_for` answers no aggregator for a stale generation).
        if let Some(metrics) = self.tm9.metrics_for(self.generation) {
            metrics.request_started();
        }
        self.act(id, start).await;
    }

    /// What the session knows when it makes a request's [`SinkFacts`](super::session_task::SinkFacts)
    /// (`LE1b` r1b): the engine's READY context (`EngineFacts::max_context`, the
    /// `i64::from(ready.max_context)` of `session_map.rs` 44) and the prompt's token count when the
    /// input is ids - and, C1a round 3b, the cell a rendered prompt's background encode lands its
    /// ids in. `prompt_clips` is the own prompt's clip word, which [`Task::start`] reads off it.
    fn sink_facts(
        &self,
        request: &GenRequest,
        cell: Option<PromptIdsCell>,
        prompt_clips: bool,
    ) -> super::session_task::SinkFacts {
        super::session_task::SinkFacts {
            max_context: u32::try_from(self.facts.max_context).unwrap_or(u32::MAX),
            prompt_len: match &request.input {
                crate::generate::Prompt::Tokens(ids) => u32::try_from(ids.len()).unwrap_or(u32::MAX),
                crate::generate::Prompt::Text(_) | crate::generate::Prompt::Messages(_) => 0,
            },
            // The ids the session holds: the request's own `Prompt::Tokens` only. A text prompt and
            // a message list C1a rendered leave them None, and the engine counts both - Python's
            // `PromptText` tokenizes only when `ids()` is called (serve/prompt.py 45-53) and
            // `_prepare_text` never calls it (serve/service.py 1515-1524).
            prompt_ids: match &request.input {
                crate::generate::Prompt::Tokens(ids) => Some(std::sync::Arc::from(ids.as_slice())),
                crate::generate::Prompt::Text(_) | crate::generate::Prompt::Messages(_) => None,
            },
            // The sink reads the cell at a pass end that may continue and PARKS on it while the
            // encode runs (`shaping/sink.rs`'s `pass_step`/`resume_pass`). No other prompt carries
            // one.
            prompt_ids_later: cell,
            // The clip of the request's own prompt (service.py 1914): the sink's `first_pass` reads
            // it to tell a rendered prompt that clips from one that carries its own cap.
            prompt_clips,
            // The session's own batch answer (S2241: a batched engine skips the reasoning ban).
            batched: !self.solo,
        }
    }

    /// C1a round 3b: the rendered prompt's ids are encoded OFF the session loop - Python's
    /// `PromptText.ids()` tokenizes lazily (basalt @ 0db0a4faa serve/prompt.py 45-53) and a huge
    /// prompt must not stall the session - on a blocking task, once the request's core has its
    /// place. The task encodes with [`encode_rendered`], the very body [`render`] encodes with,
    /// fills the cell the request's sink reads and sends the loop's [`Event::Encoded`] for that
    /// place; a pass that ended in a continuation before then PARKS on the cell
    /// (`RequestSide::parked`) and that one request is resumed while the others keep running.
    ///
    /// A task with no sender back into the loop - the unit-built ones, whose `wake` is `None` -
    /// spawns nothing and leaves the cell empty.
    fn spawn_encode(&self, id: usize, cell: PromptIdsCell, text: RenderedText, render: std::sync::Arc<RenderModel>) {
        let Some(wake) = self.wake.clone() else {
            return;
        };
        tokio::task::spawn_blocking(move || {
            let value = match encode_rendered(&render, &text) {
                Ok(ids) => Ok(std::sync::Arc::from(ids)),
                Err(error) => Err(error.to_string()),
            };
            let _ = cell.set(value);
            let _ = wake.send(Event::Encoded(id));
        });
    }

    /// The solo engine's free control lines: the next queued request takes them (P2017-2033's
    /// next `generate` starts once the last one's `finally` has read its DONE). Never called on
    /// a batched engine, whose queue is always empty.
    pub(super) async fn pump_solo(&mut self) {
        if !self.solo {
            return;
        }
        // Over the engine's EOF the next queued request must NOT start: a `generate` that
        // runs after the engine died raises the not-sent `EngineDied` (P2020,2024), and the
        // loop's exit ends the queue that way (F1). Starting it here would hand it a dead
        // door and a stream that never speaks. Fix 2 (retired admission): the same holds
        // over a RETIRED engine whose EOF has not landed yet - the queue waits for the
        // loop's exit to end it with the not-sent death, never a write to the dead door.
        if self.ctl_closed || self.retired {
            return;
        }
        // Fix 1 (fair reservation): an encode WAITING for the lines takes the next free
        // moment AHEAD of the queued requests - Python's FIFO gives the encode its turn
        // before later requests (process.py 934-940: the caller holds the FIFO across
        // `_encode`), and a `solo_q` refilled by new arrivals must not starve it. A
        // command or an encode IN FLIGHT holds the lines a solo head would write beside
        // (fix 1: no `GENI` over `ctl_pending`/`enc_pending`), so the queue waits for
        // both - the loop's `pump_enc` gives the encode its moment, and the `pump_solo`
        // that follows the encode's answer starts the request.
        if !self.enc_q.is_empty() || self.enc_pending.is_some() || self.ctl_pending.is_some() {
            return;
        }
        // A `start` that refused the request (a message prompt) made no core: take the next.
        while self.cores.iter().all(Option::is_none) {
            let Some(request) = self.solo_q.pop_front() else {
                break;
            };
            self.start(request).await;
        }
    }

    /// Feed one input to one core and act on everything it asks for. The core goes when it is
    /// `finished()` - after its drain, not at its `End` (design "keep stepping a core after its
    /// End until `finished()`").
    pub(super) async fn step(&mut self, id: usize, input: Input) {
        let held_lines = self.board.ctl_free;
        let now = self.now();
        let mut out = Vec::new();
        if let Some(live) = self.cores.get_mut(id).and_then(Option::as_mut) {
            live.core.step(now, input, &mut self.board, &mut out);
        }
        self.act(id, out).await;
        // The `self.ctl` lock moved inside this core's step: it is the new holder, or the holder
        // that just gave the lines back (P1359 acquire, P1393 release).
        match (held_lines, self.board.ctl_free) {
            (true, false) => self.ctl_owner = Some(id),
            (false, true) if self.ctl_owner == Some(id) => self.ctl_owner = None,
            _ => {}
        }
        if self
            .cores
            .get(id)
            .and_then(Option::as_ref)
            .is_some_and(|live| live.core.finished())
        {
            // The drain is over: the request either goes (`drop_core`) or, between two of its
            // passes, starts the next one here (`LE1b` r1b, `session_run_passes`).
            self.end_pass_or_drop(id).await;
        }
        // TM9: the board's waiting figures ride the counters' cell - the read-time active
        // count (Python's `slots.active`, `basalt @ 0db0a4faa serve/service.py`
        // 1078-1087) subtracts the board's `queue_depth()` (process.py 1941-1944) from the
        // started count, so a request still waiting for a slot or KV room - placed before
        // its `board.admission.arrive()` (batch_end.rs) - is not counted as processing.
        // Every board change happens inside a core's step (the one `core.step` caller), so
        // the mirror is exact between steps, where `metrics()` reads. Only the LIVE
        // process's board mirrors onto its counters: a respawn swapped in a fresh aggregator,
        // so a stale task's board state must not land on the new process's (`metrics_for`
        // answers no aggregator for a stale generation).
        if let Some(metrics) = self.tm9.metrics_for(self.generation) {
            metrics.note_queue(
                depth_of(self.board.queue_depth()),
                u32::try_from(self.board.batch).unwrap_or(u32::MAX),
            );
        }
    }

    /// Everything the world owes the cores for one batch of [`Output`]s.
    pub(super) async fn act(&mut self, id: usize, outputs: Vec<Output>) {
        for output in outputs {
            match output {
                Output::Send(cmd) => self.send(id, cmd).await,
                Output::Token { id: token, logprobs } => {
                    // The run speaks: the first-token bound is spent, and from now the gap
                    // between two outputs carries the stall bound (R3b concern 3). A core whose
                    // request side is gone (`LE1b` r1c F1) delivers nothing: its consumer heard
                    // the last word at the pass's END, and the lines it still reads belong to
                    // the drain alone.
                    let stall_at = Now(self.now().0 + self.bounds.stall);
                    // The run's window figures at this delivered token (TG1b-2), read off the
                    // core before the request side is taken: a draining core stores nothing.
                    let windows = self
                        .cores
                        .get(id)
                        .and_then(Option::as_ref)
                        .map_or((0, 0), |live| live.core.window_stats());
                    if let Some(req) = self
                        .cores
                        .get_mut(id)
                        .and_then(Option::as_mut)
                        .and_then(|live| live.req.as_mut())
                    {
                        req.bound = Bound::Stall { at: stall_at };
                        let mut delta = req.sink.push(u32::try_from(token).unwrap_or(u32::MAX), logprobs);
                        // The token is delivered to this request's pass, whatever line carried it
                        // (TG1b-2 M1): the count the pass's `DONE` `windows` figure is summed with
                        // at the pass end (`basalt @ 0db0a4faa serve/service.py` 2116-2121,
                        // 2543-2546's `n - n_pass0`), raised here where the delivery happens.
                        req.pass_tokens = req.pass_tokens.saturating_add(1);
                        // The request's first token freezes its read figures (TG1b-2 M2).
                        req.sent.token_seen = true;
                        req.win_run = (whole(windows.0), whole(windows.1));
                        // The FIRST Delta that carries a token takes the request's read figures
                        // (Python's `_note`, `basalt @ 0db0a4faa serve/service.py` 1637-1645);
                        // the empty Delta a buffering shaper hands back takes nothing.
                        if !req.sent.first_sent && carries_a_token(&delta) {
                            delta.prompt_ms = req.read_ms.map(round_ms);
                            // The engine's reused figure is capped by the prompt's own length
                            // (Python's `min(int(s.get("prompt_tokens") or pp["cache"]), ...)`,
                            // `basalt @ 0db0a4faa serve/service.py` 1644-1645): here the cap is
                            // applied, once, at the first Delta that carries a token.
                            delta.reused = match prompt_len(req) {
                                Some(len) => req.reused_raw.map(|raw| raw.min(len)),
                                None => req.reused_raw,
                            };
                            req.sent.first_sent = true;
                        }
                        // A full channel is the too-slow request: `Producer::delta` raises the
                        // cancel itself, the stop watch hands it to the core as `Input::Cancel`,
                        // and the request ends on the engine's own `DONE` behind the STOP.
                        // TM9: the deltas the producer took are the request's written count -
                        // Python's `n` in the `finally` (service.py 2306) - and a delta the
                        // producer refuses (cancelled, left, too slow) was never written.
                        req.delivered = req
                            .delivered
                            .saturating_add(u32::from(req.producer.delta(&delta).is_ok()));
                        // A sink stop is NOT a client cancel: raising the producer's cancel bit
                        // here would make `Producer::delta` (generate.rs 820) refuse the tail the
                        // `finish` releases at the end. The task remembers the stop and
                        // `deliver_stops` hands the core the one `Input::ConsumerLeft` - the
                        // generator's close, r1c3's input - not the `Input::Cancel` a client
                        // cancel reaches it as.
                        if req.sink.wants_stop() {
                            req.stops.hard = true;
                        }
                        if req.sink.wants_stop_soon() {
                            req.stops.soft = true;
                        }
                    }
                }
                // The heartbeat is Python's `yield None` (P2077-2079, P2090, P2099, P2110): the
                // stream's keepalive, an empty Delta. The read-progress note is the request's
                // own display: R6.
                Output::Heartbeat => {
                    if let Some(req) = self
                        .cores
                        .get_mut(id)
                        .and_then(Option::as_mut)
                        .and_then(|live| live.req.as_mut())
                    {
                        // The keepalive goes to the CONSUMER; it is not engine liveness - the
                        // core emits it precisely because the engine went quiet - so the stall
                        // bound is not pushed forward by it.
                        req.producer.delta(&Delta::default()).ok();
                    }
                }
                // `note_slot_choice` (process_slots.py:449-453): the server's own line.
                Output::Note(note) => tracing::info!("{note}"),
                // The read-progress note is the engine's own note of a window that came: it
                // pushes the stall bound like a token does (R3b concern 3); the note itself
                // is the request's own display: R6. Its figures are the request's read state
                // (TG1b-2): the position is the slot's progress (`basalt @ 0db0a4faa
                // serve/service.py` 1162-1163), the `ms` what the first Delta reports, and the
                // LAST `RESUME` taken before the first Delta that carries a token the request's
                // `reused` (capped by the prompt's length at that Delta, S2138-2140).
                Output::Progress(note) => {
                    let stall_at = Now(self.now().0 + self.bounds.stall);
                    if let Some(req) = self
                        .cores
                        .get_mut(id)
                        .and_then(Option::as_mut)
                        .and_then(|live| live.req.as_mut())
                    {
                        req.bound = Bound::Stall { at: stall_at };
                        match note {
                            ReadNote::Read { read, ms, .. } => {
                                req.prefill_done = Some(whole(read));
                                // A Read with no `ms` keeps the previous value, and the read
                                // time freezes at the request's first token (Python's `_note`
                                // takes `prompt_progress` then, `basalt @ 0db0a4faa
                                // serve/service.py` 1637-1642). The slot row's progress above
                                // is not `_note`'s and keeps moving.
                                if let Some(ms) = ms {
                                    if !req.sent.token_seen {
                                        req.read_ms = Some(ms);
                                    }
                                }
                            }
                            ReadNote::Cached { n } => {
                                // Python's `pp["cache"]` is the LAST resume of the current run
                                // (`_note_resume` overwrites it, `_reset_read` empties it per run),
                                // so every Cached figure taken before the request's first token
                                // REPLACES the one before it, and the first token freezes it
                                // (`_note`, `basalt @ 0db0a4faa serve/service.py` 1643-1645,
                                // called for every token, 2022 and 2234; 2138-2140); the first
                                // token-carrying Delta carries it.
                                // UNCAPPED here: the cap is the prompt's own length, which the
                                // count may not have arrived by yet. The first Delta that
                                // carries a token applies it (`serve/service.py` 1644-1645).
                                if !req.sent.token_seen {
                                    req.reused_raw = Some(whole(n));
                                }
                            }
                        }
                    }
                }
                // The engine counted the prompt (TG1b-2): the count reaches the producer once
                // per REQUEST - a second pass's `PT` sends no second one, and the request-level
                // flag is what holds it, not the producer's own refusal. A negative count is
                // not sent at all.
                Output::Counted { n } => {
                    if let Some(req) = self
                        .cores
                        .get_mut(id)
                        .and_then(Option::as_mut)
                        .and_then(|live| live.req.as_mut())
                    {
                        if !req.sent.counted_sent && n >= 0 {
                            req.sent.counted_sent = true;
                            // The count the request sent is the prompt length a reported `reused`
                            // is capped by and a decoding slot row reports (TG1b-2). The request's
                            // own flag is what holds a second count; the producer's refusal is not
                            // relied on.
                            req.counted_n = Some(whole(n));
                            let _ = req.producer.counted(whole(n));
                        }
                    }
                }
                // `_mark_silent` + `_kill_silent` (P2165-2180): the reason is stored as the
                // silent note BEFORE the kill (P2172) and the engine goes at once, through
                // the BARE KILL - no QUIT and no TERM for an engine that lost step.
                Output::KillEngine { reason } => owner_send::kill_silent(&self.door, reason),
                Output::End(end) => self.finish(id, end).await,
            }
        }
    }

    /// One stdin write, in the order the cores asked for it (`Send` is a core's only way out and
    /// the owner thread is the sole writer). A failed write is passed over like the Python's
    /// `except OSError: pass` (P490-491): the engine's own end arrives as EOF.
    async fn send(&mut self, id: usize, cmd: Command) {
        if let Some(slot) = claimed(&cmd) {
            if let Some(slot_owner) = self.slot_owner.get_mut(slot) {
                *slot_owner = Some(id);
            }
        }
        // `prompt_lock`: the next reply belongs to this hold (P1885).
        if matches!(cmd, Command::Prompt { .. } | Command::PromptI { .. }) {
            self.prompt_q.push_back(id);
        }
        let (head, body) = cmd.to_parts();
        let mut bytes = head.into_bytes();
        bytes.push(b'\n');
        if let Some(raw) = body {
            bytes.extend_from_slice(&raw);
        }
        owner_send::request_write_bytes(&self.door, &bytes).await;
    }

    // The `End` itself - the pass loop's decision at the pass's END - lives in
    // [`session_run_passes`](super::session_run_passes) with the rest of the loop (400-line
    // rule, `LE1b` r1c).

    /// The core is gone, and with it every claim it held. The lines go back in the core's own
    /// `finally` before its end; clearing here is the guard, not the release.
    pub(super) fn drop_core(&mut self, id: usize) {
        if self.cores.get(id).and_then(Option::as_ref).is_none() {
            return;
        }
        self.cores[id] = None;
        // TM9: no count change here - the live count follows REQUESTS, not cores. A
        // request's ending decrements it once (`note_ending`); a core is dropped after
        // its request ended, or while the request moves on to another core.
        self.release_claims(id);
    }

    /// What one core held on the routing tables: its place in the prompt line, the slots whose
    /// lines it read, the control lines. The pass loop clears these between two passes of the
    /// SAME request (`LE1b` r1b): the new core claims them again with its own writes.
    pub(super) fn release_claims(&mut self, id: usize) {
        self.prompt_q.retain(|&waiter| waiter != id);
        for slot_owner in &mut self.slot_owner {
            if *slot_owner == Some(id) {
                *slot_owner = None;
            }
        }
        if self.ctl_owner == Some(id) {
            self.ctl_owner = None;
        }
    }
}

/// S round 1c: a text prompt's unset cap and clip, resolved before the run
/// (basalt @ 0db0a4faa, serve/handler.py 1414-1422, `_completions`): an unset `max_new` (the
/// request's 0, "the rest of the context") takes the room the context leaves -
/// `max(0, ctx - CTX_SLACK)`, or 4096 with no context - and the prompt clips. The request comes
/// back with that cap, so the sink's shaping and the pass's words see Python's `max_new`; the
/// own prompt is the session's [`SessionPrompt::Text`] with the clip, for the batch core's
/// `settle` at the PROMPT reply (serve/prompt.py 100-111). `Prompt::Tokens` and
/// `Prompt::Messages` come back unchanged, with no own prompt.
///
/// `fit_max_tokens` is a server flag Flowtilla cannot configure yet, so it is `false` here,
/// Python's default: the clip is the unset flag alone.
fn resolve_text_prompt(request: GenRequest, ctx: i64) -> (GenRequest, Option<SessionPrompt>) {
    let crate::generate::Prompt::Text(text) = &request.input else {
        return (request, None);
    };
    let unset = request.max_new == 0;
    let cap = if unset {
        if ctx > 0 {
            (ctx - CTX_SLACK).max(0)
        } else {
            4096
        }
    } else {
        i64::from(request.max_new)
    };
    let clip = unset;
    let own = SessionPrompt::Text(TextPrompt {
        body: text.clone().into_bytes(),
        plain: Vec::new(),
        cuts: Vec::new(),
        clip,
    });
    (
        GenRequest {
            max_new: u32::try_from(cap).unwrap_or(u32::MAX),
            ..request
        },
        Some(own),
    )
}

/// What [`resolve_message_prompt`] made of one request (C1a): the request it hands back, and - for
/// a message list it rendered - the session's own prompt.
enum MessagePrompt {
    /// Not this round's business - no render, an engine whose INFO carries no `text_prompt`, a
    /// prompt that is not a message list, a message list whose route has not earned
    /// [`GenRequest::render_ok`], or a message list with media on an engine that cannot render
    /// it: the request as it came, no own prompt and no ids.
    Untouched(GenRequest),
    /// A media-carrying message list on a rendering engine (`MV1b` slice 6): the request as it
    /// came - Python's `_prepare` runs the media path BEFORE any render or ids exist
    /// (serve/service.py 1515-1527), so the gates, the read, the encode and the prompt path all
    /// happen in [`park_media`](Task::park_media) off this step, and the request PARKS until its
    /// pipeline answers.
    Media(GenRequest),
    /// A media-free message list rendered into the engine's text prompt: the request with the answer
    /// cap `prepare` settled, the session's own prompt (the body with its tail last, the plain
    /// spans and the cuts) and the [`RenderedText`] it rendered. No ids go with it - the engine
    /// counts the prompt, as Python's text path leaves it counted (serve/service.py 1515-1524) -
    /// but C1a round 3b's background encode reads the `RenderedText` for the ids a continuation
    /// needs (serve/prompt.py 45-53).
    Text {
        request: GenRequest,
        prompt: SessionPrompt,
        text: RenderedText,
    },
}

/// A MEDIA-CARRYING message list takes the media branch instead
/// (`MV1b` slice 6): Python's `_prepare` runs its media path regardless of the
/// engine's `takes_text` (serve/service.py 1515-1524: the `text_prompt` fact
/// guards the TEXT path alone), so the list becomes [`MessagePrompt::Media`]
/// and [`park_media`](Task::park_media) owns it from here - the gates, the
/// read, the encode and the prompt path all happen off this step. The
/// no-vision, system/tool and video-state 400s are the server's
/// (`flowtilla-server`'s `routes/media.rs`) AND the media path's own
/// (`park_media`'s gates, as Python's `prepare` raises them); the text path
/// below adds no refusal of its own.
///
/// A MEDIA-FREE message list on a `text_prompt` engine is the text Python's
/// `Service.prepare` renders for it (basalt @ 0db0a4faa, serve/service.py
/// 1487-1504: `render_text`, the tail of S1491, the `max_new`/`clip` of
/// S1499-1502) and the engine is handed `body + tail` as one prompt (serve/engine/process.py
/// 1889-1891). `facts` is the engine's READY/INFO reading: its `info.text_prompt` says the engine
/// can be handed text and its `max_context` is what the render plans the cap with.
///
/// The answer is an enum and not a `Result<Option<..>>` because the outcomes are not one
/// value: [`MessagePrompt::Untouched`] hands the request back as it is, [`MessagePrompt::Media`]
/// parks it, and [`MessagePrompt::Text`] carries two things the caller needs apart - the request
/// with the settled cap and the own prompt - and a bare `Some` would leave the caller to unpack
/// them by position. `Err` is the render's own refusal, which the caller ends the request with in
/// the `spec_of` refusal's shape: no not-sent figures, no sink.
///
/// Every other case leaves the request and its own prompt untouched: an engine with no render
/// keeps refusing a message list in `spec_of`, an engine whose INFO has no `text_prompt` cannot
/// be handed a text prompt, and a `Prompt::Text`/`Prompt::Tokens` request is not this round's.
///
/// The gate (C): [`GenRequest::render_ok`] is the route's word that its translation carries
/// everything Python's render reads. Anthropic has earned it (LD-R slice b: `anthropic/request.rs`'s
/// `render_ok` is true), Responses has too (LD-R slice c1: `responses/request.rs`'s `render_ok`
/// is true), and `OpenAI` chat has as well (P4.1 W1: `openai/request.rs`'s `render_ok` is true,
/// a document part being expanded by `parts_of`), so their message lists render. The remaining
/// `false` producers are the test/fake defaults; those are untouched here too, so the request
/// keeps today's refusal: `spec_of`'s `Unsupported`, which the chat route answers through its
/// own error table - a 501 on `/v1/chat/completions`.
///
/// # Errors
///
/// [`render_text`]'s own `EngineError`: a 400 for a request the model refuses, a 500 for a
/// template, a 503 for an engine that has not said READY (`max_context` 0).
fn resolve_message_prompt(
    request: GenRequest,
    model: Option<&RenderModel>,
    facts: &EngineFacts,
) -> Result<MessagePrompt, EngineError> {
    if !matches!(request.input, crate::generate::Prompt::Messages(_)) {
        return Ok(MessagePrompt::Untouched(request));
    }
    // MV1b slice 6: the media branch. Python's `_prepare` takes its media path
    // regardless of the engine's `takes_text` (serve/service.py 1515-1524: the
    // `text_prompt` fact guards the TEXT path alone - `if not media and
    // takes_text`), because the media path tokenizes adapter-side and the
    // engine is handed ids. The `render_ok` gate stands (a route that has not
    // earned it keeps its message list refused), and
    // so does the no-render refusal: without a render the list stays
    // `spec_of`'s `Unsupported`.
    if carries_media(&request) {
        if !request.render_ok || model.is_none() {
            return Ok(MessagePrompt::Untouched(request));
        }
        return Ok(MessagePrompt::Media(request));
    }
    let Some(model) = model.filter(|_| facts.info.text_prompt) else {
        return Ok(MessagePrompt::Untouched(request));
    };
    // The gate (C), lane D's LD-R item: a route whose translation does not carry everything Python's
    // render reads keeps its message list refused here, exactly as an engine with no render does -
    // the caller answers `spec_of`'s `Unsupported` through its own error table: a 501 on
    // `/v1/chat/completions`. Responses is open now (slice c1), as Anthropic was (slice b).
    if !request.render_ok {
        return Ok(MessagePrompt::Untouched(request));
    }
    // The text path's render: no ids are encoded HERE, so the engine counts the prompt it is
    // handed; C1a round 3b's background encode reads the `RenderedText` this hands back.
    // Fix 1 (known_ctx): Python's `_prepare_text` resolves the context the same way
    // (service.py 1494-1500) - `max_context`, then the last known one (a failed restart
    // keeps it, process.py P436), then the starting 503 - and plans the cap with it.
    let ctx = if facts.max_context > 0 {
        facts.max_context
    } else {
        facts.known_ctx
    };
    let (text, cap) = render_text(model, &request, u32::try_from(ctx).unwrap_or(u32::MAX))?;
    // process.py 1889-1891: the engine gets `text = body + tail`, after the header built from the
    // plain spans and the cuts - the tail last, encoded on its own like the engine does.
    let mut body = text.body.as_bytes().to_vec();
    body.extend_from_slice(text.tail.as_bytes());
    let plain: Vec<(i64, i64)> = text
        .plain
        .iter()
        .map(|&(start, end)| {
            (
                i64::try_from(start).unwrap_or(i64::MAX),
                i64::try_from(end).unwrap_or(i64::MAX),
            )
        })
        .collect();
    let cuts: Vec<i64> = text
        .cuts
        .iter()
        .map(|&cut| i64::try_from(cut).unwrap_or(i64::MAX))
        .collect();
    Ok(MessagePrompt::Text {
        request: GenRequest {
            max_new: cap,
            ..request
        },
        prompt: SessionPrompt::Text(TextPrompt {
            body,
            plain,
            cuts,
            clip: text.clip,
        }),
        text,
    })
}

/// basalt v0.10.0 `serve/service.py::Service.run`: a forced call with thinking off under a
/// grammar resolves a rendered text prompt that ends with the forced opening to ids before
/// the first GEN - `PromptText.resolve`: the body and the tail encoded apart
/// ([`encode_rendered`]), then `settle` at the engine's context - so the sink's first pass
/// carries the grammar offset of an ids prompt. Returns the ids and the settled cap.
///
/// # Errors
///
/// [`encode_rendered`]'s own error, or Python's `ContextOverflow` when the prompt does not fit.
fn resolve_forced_prompt(
    render: &RenderModel,
    text: &RenderedText,
    max_new: u32,
    ctx: i64,
) -> Result<(Vec<u32>, u32), EngineError> {
    let ids = encode_rendered(render, text)?;
    let n = i64::try_from(ids.len()).unwrap_or(i64::MAX);
    let cap =
        crate::basalt::session::text_prompt::settle(n, i64::from(max_new), ctx, text.clip).map_err(|refusal| {
            EngineError::ContextOverflow {
                prompt: refusal.prompt,
                context: refusal.context,
                max_new: refusal.max_new,
                message: refusal.message,
            }
        })?;
    Ok((ids, u32::try_from(cap).unwrap_or(u32::MAX)))
}

/// Python's `media_of` (basalt @ 0db0a4faa, serve/service.py 1515-1524: `_prepare`'s
/// `media = media_of(messages)`): does ANY message of the request carry a media part? `_prepare`
/// takes its text path only when none does; a list that does carries media takes the media branch
/// (`MV1b` slice 6, [`MessagePrompt::Media`]).
fn carries_media(request: &GenRequest) -> bool {
    let crate::generate::Prompt::Messages(messages) = &request.input else {
        return false;
    };
    messages.iter().any(|message| {
        message
            .content
            .iter()
            .any(|part| matches!(part, ContentPart::Image { .. } | ContentPart::Video { .. }))
    })
}
