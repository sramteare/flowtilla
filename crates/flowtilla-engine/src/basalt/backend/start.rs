//! The `start` half of [`BasaltBackend`]: claim, fork, READY handshake,
//! and the verdicts of both outcomes.
//!
//! Python: `ProcessEngine.__init__`'s body (`serve/engine/process.py`
//! P298-491) - the spawn (P352-366), the READY loop (P371-431), and the
//! post-READY set-up (P441-491) - cut into the fork ([`BasaltBackend::fork`]),
//! the handshake (`ready::handshake`) and the set-up
//! ([`BasaltBackend::after_ready`]).

use std::path::PathBuf;
use std::process::ChildStdout;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use tokio::sync::oneshot;

use crate::backend::{Backend, Generation, LaunchSpec, Ready, SpawnReport, Spawned};
use crate::outcome::{EngineError, EngineResult};
use crate::process::spawn::{SpawnRequest, Stdin, Stdout};
use crate::process::stop::StopBounds;

use crate::basalt::argv::{self, BasaltLaunch};
use crate::basalt::metrics_agg::InfoWords;

use super::conv::ConvFigures;
use super::life::BasaltBackend;
use super::lines::{self, split_lines};
use super::owner::{self, Command, Owner};
use super::owner_send::{self as send, StopOnDrop};
use super::ready;
use super::state::{whole_secs, Bounds, Launch, RunState};

/// What [`BasaltBackend::fork`] hands back once the child exists: the
/// owner thread's handle (armed guard), the pid tree for `on_spawn`, and
/// the piped stdout the handshake reads.
struct Forked {
    /// The rendered argv + env of this launch.
    fingerprint: String,
    /// The model file the spec named.
    model_path: PathBuf,
    /// The engine's pid first, then its children.
    pids: Vec<u32>,
    /// The engine's piped stdout, unread.
    stdout: ChildStdout,
    /// The wire tap of this process, `None` when untapped.
    wire_tap: Option<Arc<super::wire_tap::WireTap>>,
    /// Owes the child its stop until the hand-over disarms it.
    guard: StopOnDrop,
}

/// The stable launch fingerprint: the rendered argv then the rendered env
/// (the `openai_child` pattern; the cwd is always the router's here).
fn fingerprint_of(argv: &[String], env: &[(String, String)]) -> String {
    let env_text: Vec<String> = env.iter().map(|(name, value)| format!("{name}={value}")).collect();
    format!("argv {}\nenv {}", argv.join(" "), env_text.join(" "))
}

impl BasaltBackend {
    /// The atomic claim of [`BasaltBackend::start_engine`]: one
    /// `send_if_modified` moves a startable state to `Starting` and hands the
    /// replaced state back as `prior` (what a failed start gives back); a busy
    /// state answers by the state itself. The generation is claimed in the same
    /// step - a reused generation gives `prior` back at once.
    fn claim_start(&self, generation: Generation) -> EngineResult<RunState> {
        // The claim is one `send_if_modified`: the replaced state goes to
        // `prior` (what a failed start gives back), and a busy state answers
        // by the state itself below.
        let mut prior = None;
        let claimed = self.run.send_if_modified(|s| match s {
            RunState::Down | RunState::Exited { .. } => {
                prior = Some(std::mem::replace(s, RunState::Starting { generation }));
                true
            }
            RunState::Running { .. } | RunState::Forked { .. } | RunState::Starting { .. } => false,
        });
        let Some(prior) = prior.filter(|_| claimed) else {
            return Err(EngineError::Start(match self.state() {
                RunState::Running { .. } => "already running".to_string(),
                RunState::Starting { .. } | RunState::Forked { .. } => "already starting".to_string(),
                RunState::Down | RunState::Exited { .. } => "the previous start just gave up, retry".to_string(),
            }));
        };
        let previous = self.last_generation.fetch_max(generation.0, Ordering::SeqCst);
        if previous >= generation.0 {
            self.run.send(prior).ok();
            return Err(EngineError::Start(format!(
                "generation {} was already used",
                generation.0
            )));
        }
        Ok(prior)
    }

    /// The body of [`Backend::start`]: the atomic claim (one start ever
    /// reaches a fork, as `openai_child`'s (M2)), the argv of ONE replica
    /// (pool cards are R5), the owner thread that forks, `on_spawn` as soon
    /// as the pid exists, the READY handshake, and `STATS` after READY.
    #[allow(clippy::too_many_lines)] // tools/lint-allows.toml: the one start body, claim through handshake verdict
    pub(super) async fn start_engine(
        &self,
        spec: &LaunchSpec,
        generation: Generation,
        mut on_spawn: SpawnReport,
    ) -> EngineResult<Ready> {
        let prior = self.claim_start(generation)?;
        // A new spawn never shows the previous engine's wire profile.
        self.wire_profile.send(None).ok();
        // Phase 4: the sidecar encoder comes up FIRST - "a GPU encoder takes its
        // VRAM before the engine sizes its cache" (basalt @ 0db0a4faa
        // serve/service.py 520-522) - and a start that cannot bring it up (a
        // missing program, a handshake that fails) gives the claim back, as
        // every failure below does. A model with no sidecar kind answers at once.
        if let Err(error) = self.begin_start(spec).await {
            self.run.send(prior).ok();
            return Err(error);
        }
        let launches = argv::launch(spec, &self.engine_bin, self.known.as_ref(), &self.opts);
        let Some(only) = launches.into_iter().next() else {
            self.run.send(prior).ok();
            return Err(EngineError::Start(
                "the launch rendered no engine (pool mode with no cards): one BasaltBackend starts one engine"
                    .to_string(),
            ));
        };
        // `argv::launch` answers one entry per pool card; the pool is R5's
        // (each card gets its own backend), so this replica takes the first
        // entry and the router names the cards that lead to it.
        let bounds = self.bounds.unwrap_or_else(|| Bounds::production(&only.argv));
        // PK1b: a folder a live process already holds is refused right
        // before the folder is made sure to exist - the check runs first,
        // so a refused start never creates the folder.
        if let Err(why) = super::folders::refuse_live_folder(&only.argv) {
            self.run.send(prior).ok();
            return Err(EngineError::Start(why));
        }
        // A disk tier's conversation folder is made sure to exist right
        // before the spawn (a deliberate divergence from modelfile.py:107,
        // see `folders::ensure_conversation_dir`): no process is forked
        // over a folder that cannot be used.
        if let Err(why) = super::folders::ensure_conversation_dir(&only.argv) {
            self.run.send(prior).ok();
            return Err(EngineError::Start(why));
        }
        // P351 (`start`, right before the spawn): before the new process is
        // visible the context is never its predecessor's, so `max_context` drops
        // to 0 here. `known_ctx` and `batch` are left alone - the Python never
        // resets them (P436 and P447 write them only after a READY with a
        // context > 0), which is what makes a failed restart keep the last
        // working engine's figures.
        self.facts.send_modify(|facts| {
            facts.max_context = 0;
        });
        let forked = self
            .fork(
                only,
                bounds.stop(),
                generation,
                PathBuf::from(spec.model_path.as_str()),
                prior,
            )
            .await?;
        // The child now exists but has not answered `READY`: the fork-to-READY
        // window is a load, and the owner published `Forked` at the fork (LA4-
        // FA2b) - `health_of` reads it as `Loading` and the pid is already
        // known. Nothing here rewrites the state: the old `Running`-to-
        // `Starting` flip-back is gone with the state that needed it, and a
        // death in the window (the owner's `Exited`) is never touched again
        // until `after_ready` - Python's `alive()` (P674-677) never reports a
        // dead process alive.
        // A new engine process is awake and has no parked figure to restore:
        // Python's `__init__` sets `asleep = False`, `parked = None` at every
        // spawn (basalt @ 0db0a4faa, serve/engine/process.py P314-315, re-run by
        // `restart`), so the previous process's sleep book never survives into
        // this one's park.
        self.suspend.reset_for_spawn();
        // A new engine process starts its restore totals fresh (Python's
        // `self.conversation_totals = None` at each spawn, P483); the
        // figures of the previous process survive it (Python resets only
        // the totals here). `send_modify` answers in place.
        self.conv_figures.send_modify(ConvFigures::new_process);
        // A new engine process starts its counters fresh; the restart SAVES the old
        // INFO map apart (Python's `restart` saves it P719, `__init__` rebuilds a
        // fresh one `self.info = {}` P322 - basalt @ 0db0a4faa,
        // serve/engine/process.py): until this start's READY the words are the new
        // process's alone, a successful start merges the save at its end (P748,
        // below) and a failed one drops it - the old words are lost with the failed
        // process. `reset` seeds the BUILD.json version, read here, where Python
        // reads it. The cell's generation is stored here too: Python's `self.proc` is
        // replaced by the new start, and the old `_pump`'s every write guards with
        // `if self.proc is proc` (P525) - the old task's and side task's late writes
        // are stale from this store on.
        self.tm9.reset_for_spawn(&self.engine_bin, generation.0).await;
        self.launch
            .send(Some(Launch {
                fingerprint: forked.fingerprint,
                model_path: forked.model_path,
            }))
            .ok();
        // The pid tree `on_spawn` reports and the `Running` at READY names: the
        // engine's pid first (the owner's tree order), then its children.
        let pids = forked.pids.clone();
        on_spawn(Spawned {
            pids: forked.pids,
            generation,
        });
        // The READY handshake (process.py:376-399): the control channel is
        // the queue the handshake reads and R3 reads on from. The version
        // gate at its READY point (EU2 step A) weighs the engine's version
        // against the verified one: the model's name and its
        // `allow-unverified-engine` option ride along.
        let mut guard = forked.guard;
        let (control_tx, control_rx) = tokio::sync::mpsc::unbounded_channel();
        let gate = ready::VersionGateInput {
            model: &spec.model,
            allow_unverified_engine: self.allow_unverified_engine,
        };
        match ready::handshake(
            forked.stdout,
            &control_tx,
            control_rx,
            bounds.ready_s,
            &self.video,
            &self.tm9.info,
            &gate,
            &self.not_understood,
            forked.wire_tap.clone(),
        )
        .await
        {
            Ok(ok) if ok.max_context > 0 => {
                // Python's `_ready_pump` logged every unparsed line as it read
                // it, the good start included (P502-503): the handshake's
                // collected lines go to the log before anything else, so they
                // stand there when `start` returns.
                owner::startfail::flush_unparsed(&self.log_path(), &ok.unparsed);
                let result = self
                    .after_ready(
                        ok,
                        &mut guard,
                        control_tx,
                        pids,
                        generation,
                        bounds,
                        forked.wire_tap.clone(),
                    )
                    .await;
                // The restart's merge (P748 `self.info = {**info, **self.info}`) runs
                // at the END of a successful start - after READY and the post-READY
                // set-up. A start that failed never reaches it: the saved old map is
                // dropped and the old words are lost with the failed process (P719's
                // save is a local of the failed `restart`).
                if result.is_ok() {
                    self.tm9.info.send_modify(InfoWords::merge_saved);
                } else {
                    self.tm9.info.send_modify(InfoWords::drop_saved);
                }
                result
            }
            Ok(no_context) => {
                // The engine answered `READY` with no usable context: Python's
                // `max_context <= 0` is a failed start (basalt @ 0db0a4faa,
                // serve/engine/process.py P409) - the unparsed lines first,
                // then end the child it just forked and refuse the start.
                owner::startfail::flush_unparsed(&self.log_path(), &no_context.unparsed);
                drop(no_context);
                self.tm9.info.send_modify(InfoWords::drop_saved);
                Err(self.zero_ready_failure(&mut guard, bounds).await)
            }
            Err(fail) => {
                self.tm9.info.send_modify(InfoWords::drop_saved);
                Err(self.start_failure(fail, &mut guard, bounds).await)
            }
        }
    }

    /// The fork half of [`BasaltBackend::start_engine`]: the
    /// [`SpawnRequest`] (piped stdin, piped stdout, the EMPTY `cuda_order`
    /// because argv's launch set the CUDA view), the owner thread, and the
    /// bounded wait for its spawn reply. The returned guard is armed from
    /// the moment the pid exists.
    async fn fork(
        &self,
        only: BasaltLaunch,
        stop_bounds: StopBounds,
        generation: Generation,
        model_path: PathBuf,
        prior: RunState,
    ) -> Result<Forked, EngineError> {
        let fingerprint = fingerprint_of(&only.argv, &only.env);
        let request = SpawnRequest {
            argv: only.argv,
            env: only.env,
            // EMPTY on purpose: argv's launch already set
            // `CUDA_VISIBLE_DEVICES` from the cards (the spawn trap of the
            // LA4 design: naming cards here too would be refused).
            cuda_order: Vec::new(),
            log_dir: self.log_dir.clone(),
            log_name: self.log_name.clone(),
            // The engine reads its commands here (QUIT included) and speaks
            // its protocol on the piped stdout (process.py:353).
            stdin: Stdin::Piped,
            stdout: Stdout::Piped,
            cwd: None,
        };
        // Unbounded: `send` is a non-blocking hand-off, so only the ladder's
        // answer and the spawn reply are waited for, and both bounded.
        let (tx, rx) = std::sync::mpsc::channel::<Command>();
        let (reply_tx, reply_rx) = oneshot::channel::<owner::SpawnReply>();
        self.ctl.send(Some(tx.clone())).ok();
        self.stop.send(Some(stop_bounds)).ok();
        // A fresh process has no silent death yet (Python's `self.silent_note =
        // None` on the restart, P328).
        self.silent.send(None).ok();
        let owner = Owner {
            rx,
            reply: reply_tx,
            run: self.run.clone(),
            request,
            wire_tap_dir: self.wire_tap.clone(),
            wire_tap_alias: self.log_name.clone(),
            generation,
            stop_bounds,
            log_path: self.log_path(),
            silent: self.silent.clone(),
            wire_profile: self.wire_profile.clone(),
        };
        if let Err(note) = owner::spawn_owner(format!("basalt-{}", self.log_name), owner) {
            // No thread, no child: the state goes back to what the claim
            // replaced (as `openai_child`'s refused start does).
            self.ctl.send(None).ok();
            self.run.send(prior).ok();
            return Err(EngineError::Start(note));
        }
        // Arm the guard the moment the owner thread exists: forking the child is
        // that thread's first act, so a start future dropped at the spawn-reply
        // await below already owns a child it must end (basalt @ 0db0a4faa,
        // serve/engine/process.py P347 - `self.proc = proc` owns it at once).
        // A reply arm that finds no child disarms it; the success hand-back keeps
        // it armed until `after_ready` takes the hand-over.
        let mut guard = StopOnDrop { tx, armed: true };
        let (_pid, pids, stdout, wire_tap) = match tokio::time::timeout(owner::SPAWN_REPLY, reply_rx).await {
            Err(_) => {
                // No answer inside the bound: no pid is known, so the state
                // goes Down (no process is nameable). Stop is still sent -
                // if the thread forked after all, it owns the child.
                let (abandon, _gone) = oneshot::channel();
                let _ = guard.tx.send(Command::Stop {
                    reply: abandon,
                    bare: false,
                    silent: None,
                });
                guard.armed = false;
                self.run.send(RunState::Down).ok();
                return Err(EngineError::TimedOut {
                    op: "start",
                    after_s: whole_secs(owner::SPAWN_REPLY),
                });
            }
            Ok(Err(_)) => {
                // The owner thread is gone; it ended any child on its way out.
                guard.armed = false;
                self.run.send(RunState::Down).ok();
                return Err(EngineError::Start(
                    "the engine's owner thread died before it reported the spawn".to_string(),
                ));
            }
            Ok(Ok(Err(note))) => {
                // The thread published Down before answering: no process ever
                // existed, so nothing is owed on the way out.
                guard.armed = false;
                return Err(EngineError::Start(note));
            }
            Ok(Ok(Ok(spawned))) => spawned,
        };
        // From here the child EXISTS and the thread owns it: the armed guard
        // travels with it, so a start future dropped before the hand-over ends
        // it through the owner thread.
        Ok(Forked {
            fingerprint,
            model_path,
            pids,
            stdout,
            wire_tap,
            guard,
        })
    }

    /// Everything the Python does after READY and before serving
    /// (process.py:441-491): the slot queues from `INFO batch_slots`, the
    /// pump thread, `STATS`, and the `Running` publish - the state this
    /// process holds now that READY came (Python's `self.ended = False`,
    /// P440: the process is live from here) - and the
    /// [`Lines`](super::lines::Lines) hand-off LAST, only once that state
    /// says `Running`, so a poller of the inbox never takes the queues of a
    /// process the wiring would refuse.
    #[allow(clippy::too_many_arguments)] // tools/lint-allows.toml: the post-READY set-up's eight distinct inputs
    async fn after_ready(
        &self,
        ok: ready::ReadyOk,
        guard: &mut StopOnDrop,
        control_tx: tokio::sync::mpsc::UnboundedSender<lines::RoutedLine>,
        pids: Vec<u32>,
        generation: Generation,
        bounds: Bounds,
        wire_tap: Option<Arc<super::wire_tap::WireTap>>,
    ) -> EngineResult<Ready> {
        // The engine reports the slots it actually runs (`INFO
        // batch_slots=N`, possibly fewer than asked, process.py:448-452).
        let batch = ok
            .info
            .get("batch_slots")
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0);
        let slots = u32::try_from(batch).unwrap_or(u32::MAX);
        // P399, P436, P447: READY names the context - it becomes BOTH
        // `max_context` and `known_ctx` (the latter survives a failed restart,
        // nothing else ever resets it) - and `batch` is the slots the engine
        // reported in `INFO batch_slots`, i.e. the very `slots` figure the
        // queues are split with below and `EngineView::info` shows. One publish,
        // in place, for all three (the Python assigns three attributes).
        let context = u64::from(ok.max_context);
        self.facts.send_modify(|facts| {
            facts.max_context = context;
            facts.known_ctx = context;
            facts.batch = slots;
        });
        // The wire profile picked at READY stays for the engine's life:
        // `engine_view` reads it, and the pump counts under it.
        let wire_profile = ok.wire_profile.clone();
        self.wire_profile.send(Some(ok.wire_profile)).ok();
        // (M7, fix run fb2) The queues are born under THIS start's generation - the number the
        // claim stamped at the top of `start_engine` - so the wiring can tell a stale set down.
        let (lines, sinks) = split_lines(
            ok.control,
            &control_tx,
            batch,
            ok.can_stop,
            self.last_generation.load(Ordering::SeqCst),
        );
        // `self.pump = threading.Thread(target=self._pump); .start()`
        // (process.py:479-480), now with the engine's real slot count.
        let pump_ctl = guard.tx.clone();
        let pump_name = format!("basalt-pump-{}", self.log_name);
        // EU2 fix 1: the pump counts malformed known-word lines itself, so
        // it takes the model's counter cell and name; the thread owns its
        // clones, the pump borrows them for its run.
        let pump_counters = Arc::clone(&self.not_understood);
        let pump_model = self.log_name.clone();
        if std::thread::Builder::new()
            .name(pump_name)
            .spawn(move || {
                ready::pump(
                    ok.pipe,
                    sinks,
                    batch,
                    &pump_ctl,
                    &pump_counters,
                    &pump_model,
                    &wire_profile,
                    wire_tap.as_ref(),
                );
            })
            .is_err()
        {
            // No pump: every queue of the [`Lines`](super::lines::Lines)
            // handed out is closed (EOF reads cleanly).
            //
            // B6: the child's end is settled HERE, before the failure is
            // answered. The `Running` publish below never ran, so the state is
            // still this start's `Forked`; leaving the guard armed would hand
            // the stop to the asynchronous `StopOnDrop` and a retry's claim
            // under a fresh generation would meet it - the
            // `EngineError::Start("already starting")` a retry died on. The
            // bounded ladder ends the child (it answered READY, so it is up)
            // and publishes `Exited` before the start returns Err.
            guard.armed = false;
            let _ = send::request_stop(&guard.tx, bounds.stop()).await;
            return Err(EngineError::Start(
                "the engine's reader thread could not start".to_string(),
            ));
        }
        // "the console's figures from now on" (process.py:485-491): a write
        // failure is passed over, exactly like the Python's `except OSError`.
        send::request_write(&guard.tx, "STATS\n").await;
        // The engine is up and READY was answered: only here does the lifecycle
        // publish `Running` (health `Ready`), after the fork-to-READY `Forked`
        // (health `Loading`) window. It goes out before the `Lines` hand-off and
        // before the hand-over, so a start future dropped during the STATS write
        // still owes, and ends, the child.
        // Conditional so it can never resurrect a death: promote to `Running` only
        // from the `Forked` this start's owner published at the fork; an `Exited`
        // the owner published meanwhile (the child died in the window, READY
        // buffered or not) is kept (P674-677).
        if let Some(&pid) = pids.first() {
            self.run.send_if_modified(|s| {
                if matches!(*s, RunState::Forked { generation: g, .. } if g.0 == generation.0) {
                    *s = RunState::Running { pid, pids, generation };
                    true
                } else {
                    false
                }
            });
        }
        // (NEW-2, fix run fe1) The queues go out only now, AFTER the `Running`
        // publish: what P440's live mark means here. A wiring task polling the
        // inbox can never take a process's `Lines` while the state still says
        // `Forked`, where `spawn_session` would refuse them and drop them
        // for good. When the publish did not happen (an `Exited` came first)
        // the `Lines` still go out: `spawn_session` refuses them, which is
        // correct.
        let _ = self.lines_tx.send(lines);
        // (M1) The hand-over is the last thing start does: a start future
        // dropped DURING the STATS write still owes its stop, and gets it.
        guard.armed = false;
        Ok(Ready {
            slots,
            max_context: ok.max_context,
            info: ok.info,
            capabilities: Some(self.capabilities()),
        })
    }
}
