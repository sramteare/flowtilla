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

use tokio::sync::oneshot;

use crate::backend::{Backend, Generation, LaunchSpec, Ready, SpawnReport, Spawned};
use crate::outcome::{EngineError, EngineResult};
use crate::process::spawn::{SpawnRequest, Stdin, Stdout};
use crate::process::stop::StopBounds;

use crate::basalt::argv::{self, BasaltLaunch};

use super::conv::ConvFigures;
use super::life::BasaltBackend;
use super::lines::{self, split_lines};
use super::owner::{self, Command, Owner};
use super::owner_send::{self as send, StopOnDrop};
use super::ready::{self, HandshakeFail};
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
    /// The body of [`Backend::start`]: the atomic claim (one start ever
    /// reaches a fork, as `openai_child`'s (M2)), the argv of ONE replica
    /// (pool cards are R5), the owner thread that forks, `on_spawn` as soon
    /// as the pid exists, the READY handshake, and `STATS` after READY.
    pub(super) async fn start_engine(
        &self,
        spec: &LaunchSpec,
        generation: Generation,
        on_spawn: SpawnReport,
    ) -> EngineResult<Ready> {
        // The claim is one `send_if_modified`: the replaced state goes to
        // `prior` (what a failed start gives back), and a busy state answers
        // by the state itself below.
        let mut prior = None;
        let claimed = self.run.send_if_modified(|s| match s {
            RunState::Down | RunState::Exited { .. } => {
                prior = Some(std::mem::replace(s, RunState::Starting { generation }));
                true
            }
            RunState::Running { .. } | RunState::Starting { .. } => false,
        });
        let Some(prior) = prior.filter(|_| claimed) else {
            return Err(EngineError::Start(match self.state() {
                RunState::Running { .. } => "already running".to_string(),
                RunState::Starting { .. } => "already starting".to_string(),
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
        // A disk tier's conversation folder is made sure to exist right
        // before the spawn (a deliberate divergence from modelfile.py:107,
        // see `folders::ensure_conversation_dir`): no process is forked
        // over a folder that cannot be used.
        if let Err(why) = super::folders::ensure_conversation_dir(&only.argv) {
            self.run.send(prior).ok();
            return Err(EngineError::Start(why));
        }
        let forked = self
            .fork(
                only,
                bounds.stop(),
                generation,
                PathBuf::from(spec.model_path.as_str()),
                prior,
            )
            .await?;
        // A new engine process starts its restore totals fresh (Python's
        // `self.conversation_totals = None` at each spawn, P483); the
        // figures of the previous process survive it (Python resets only
        // the totals here). `send_modify` answers in place.
        self.conv_figures.send_modify(ConvFigures::new_process);
        self.launch
            .send(Some(Launch {
                fingerprint: forked.fingerprint,
                model_path: forked.model_path,
            }))
            .ok();
        on_spawn(Spawned {
            pids: forked.pids,
            generation,
        });
        // The READY handshake (process.py:376-399): the control channel is
        // the queue the handshake reads and R3 reads on from.
        let mut guard = forked.guard;
        let (control_tx, control_rx) = tokio::sync::mpsc::unbounded_channel();
        match ready::handshake(forked.stdout, &control_tx, control_rx, bounds.ready_s, &self.video).await {
            Ok(ok) => self.after_ready(ok, &mut guard, control_tx).await,
            Err(fail) => Err(self.start_failure(fail, &mut guard, bounds).await),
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
            generation,
            stop_bounds,
            log_path: self.log_path(),
            silent: self.silent.clone(),
        };
        if let Err(note) = owner::spawn_owner(format!("basalt-{}", self.log_name), owner) {
            // No thread, no child: the state goes back to what the claim
            // replaced (as `openai_child`'s refused start does).
            self.ctl.send(None).ok();
            self.run.send(prior).ok();
            return Err(EngineError::Start(note));
        }
        let (_pid, pids, stdout) = match tokio::time::timeout(owner::SPAWN_REPLY, reply_rx).await {
            Err(_) => {
                // No answer inside the bound: no pid is known, so the state
                // goes Down (no process is nameable). Stop is still sent -
                // if the thread forked after all, it owns the child.
                let (abandon, _gone) = oneshot::channel();
                let _ = tx.send(Command::Stop {
                    reply: abandon,
                    bare: false,
                    silent: None,
                });
                self.run.send(RunState::Down).ok();
                return Err(EngineError::TimedOut {
                    op: "start",
                    after_s: whole_secs(owner::SPAWN_REPLY),
                });
            }
            Ok(Err(_)) => {
                self.run.send(RunState::Down).ok();
                return Err(EngineError::Start(
                    "the engine's owner thread died before it reported the spawn".to_string(),
                ));
            }
            Ok(Ok(Err(note))) => {
                // The thread published Down before answering: no process
                // ever existed.
                return Err(EngineError::Start(note));
            }
            Ok(Ok(Ok(spawned))) => spawned,
        };
        // From here the child EXISTS and the thread owns it: a start future
        // dropped before the hand-over ends it through the owner thread.
        Ok(Forked {
            fingerprint,
            model_path,
            pids,
            stdout,
            guard: StopOnDrop { tx, armed: true },
        })
    }

    /// The handshake failure mapped onto the start's verdict, the child's
    /// end taken along the way (Python's P406-431).
    async fn start_failure(&self, fail: HandshakeFail, guard: &mut StopOnDrop, bounds: Bounds) -> EngineError {
        match fail {
            HandshakeFail::TimedOut => {
                // Python's kill branch (P406-412): end it so the turn is
                // not held; the ladder's own answer does not change the
                // start's verdict.
                guard.armed = false;
                let _ = send::request_stop(&guard.tx, bounds.stop()).await;
                EngineError::TimedOut {
                    op: "start",
                    after_s: whole_secs(bounds.ready_s),
                }
            }
            HandshakeFail::Died { reason } => {
                // Python's failure branch (P425-431): the engine's own
                // reason, else "exited before it was ready". If the child
                // is gone the owner published it; the guard otherwise owes
                // a child that closed its stdout but still runs.
                if matches!(self.state(), RunState::Exited { .. }) {
                    guard.armed = false;
                }
                EngineError::Start(reason.unwrap_or_else(|| "the engine exited before it was ready".to_string()))
            }
            HandshakeFail::NoContext => {
                EngineError::Start("the engine reported READY with no usable context".to_string())
            }
            HandshakeFail::NoPipe => {
                EngineError::Start("the READY reader ended before it handed the engine's output back".to_string())
            }
        }
    }

    /// Everything the Python does after READY and before serving
    /// (process.py:441-491): the slot queues from `INFO batch_slots`, the
    /// pump thread, the [`Lines`](super::lines::Lines) hand-off, and `STATS`.
    async fn after_ready(
        &self,
        ok: ready::ReadyOk,
        guard: &mut StopOnDrop,
        control_tx: tokio::sync::mpsc::UnboundedSender<lines::RoutedLine>,
    ) -> EngineResult<Ready> {
        // The engine reports the slots it actually runs (`INFO
        // batch_slots=N`, possibly fewer than asked, process.py:448-452).
        let batch = ok
            .info
            .get("batch_slots")
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0);
        let slots = u32::try_from(batch).unwrap_or(u32::MAX);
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
        if std::thread::Builder::new()
            .name(pump_name)
            .spawn(move || ready::pump(ok.pipe, sinks, batch, &pump_ctl))
            .is_err()
        {
            // No pump: every queue of the [`Lines`](super::lines::Lines)
            // handed out is closed (EOF reads cleanly) and the child goes
            // with the guard.
            return Err(EngineError::Start(
                "the engine's reader thread could not start".to_string(),
            ));
        }
        let _ = self.lines_tx.send(lines);
        // "the console's figures from now on" (process.py:485-491): a write
        // failure is passed over, exactly like the Python's `except OSError`.
        send::request_write(&guard.tx, "STATS\n").await;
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
