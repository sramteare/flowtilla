//! The shared fixture of `basalt_le1b_passes`: the tee'd conformance fake behind a
//! `ServedBasalt` (helpers copied from `tests/basalt_le1_hooks.rs`, only those used, and the
//! stdin recording as `tests/basalt_la4_stdin.rs` does it) and the two test sinks.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Exit, Generation, LaunchSpec, Ready, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::LinesInbox;
use flowtilla_engine::basalt::backend::session_task::{
    ByteSink, PassWords, SilenceBounds, SinkEnd, SinkFacts, SinkMaker, TokenSink,
};
use flowtilla_engine::basalt::served::ServedBasalt;
use flowtilla_engine::generate::{
    Delta, FinishReason, GenEvent, GenRequest, GenState, GenStream, Lease, Prompt, Usage,
};
use flowtilla_engine::process::tree;

/// The bound of every await: the fake decodes one token per 20 ms (`fake_batch.py:20, 240`).
const WAIT: Duration = Duration::from_secs(30);

/// The replica every lease of this file names.
pub(super) const REPLICA: u64 = 7;

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_le1b_passes")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The fake wrapped in `fake_ext.py`, itself the stdin recorder's child (the same
/// `--record` flow as `basalt_la4_stdin.rs` 65-71): the two test options live in the
/// wrapper, the conformance fake stays the verbatim copy.
fn tee_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_le1b_passes/fake_ext.py")
        .display()
        .to_string()
}

fn options(dir: &Path) -> BasaltOptions {
    BasaltOptions {
        grammar: false,
        more_samplers: false,
        gbnf_grammar: false,
        debug: false,
        vision: Vision::Off,
        cache_dir: dir.join("cache"),
    }
}

fn spec(words: &[String]) -> LaunchSpec {
    LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words.to_vec())
}

/// The drop guard that ends the child when an assertion below fails (`basalt_le1_hooks.rs` 79-100).
pub(super) struct KillGuard {
    pid: u32,
    identity: Option<(u64, u32)>,
}

impl KillGuard {
    fn new(pid: u32) -> Self {
        Self {
            pid,
            identity: tree::identity(pid),
        }
    }
}

impl Drop for KillGuard {
    fn drop(&mut self) {
        if self.identity.is_some_and(|id| tree::identity(self.pid) == Some(id)) {
            let _ = Command::new("kill").args(["-9", &self.pid.to_string()]).status();
        }
    }
}

/// The engine behind a [`Served`]: the production `ServedBasalt` (production silence bounds),
/// or (`LE1b` r1d) the bare backend whose session task the test attaches itself with shrunk
/// [`SilenceBounds`] - `spawn_session_with`, as `tests/basalt_la4_bounds.rs` does.
enum Inner {
    Served(ServedBasalt),
    Bounded {
        backend: BasaltBackend,
        inbox: LinesInbox,
        sinks: SinkMaker,
        bounds: SilenceBounds,
    },
}

/// One `ServedBasalt` over the tee'd conformance fake, its stdin recorded under the scratch dir.
pub(super) struct Served {
    backend: Inner,
    dir: PathBuf,
    rec: PathBuf,
    fake_words: &'static [&'static str],
}

impl Served {
    pub(super) fn tee(name: &str, sinks: SinkMaker, fake_words: &'static [&'static str]) -> Self {
        let dir = scratch(name);
        let rec = dir.join("stdin.bin");
        let (backend, inbox) = BasaltBackend::new(tee_bin(), dir.clone(), "engine", None, options(&dir));
        Self {
            backend: Inner::Served(ServedBasalt::new(backend, inbox, REPLICA, sinks)),
            dir,
            rec,
            fake_words,
        }
    }

    /// The same fake under a session task with the test's own [`SilenceBounds`] (`LE1b` r1d).
    pub(super) fn tee_bounded(
        name: &str,
        sinks: SinkMaker,
        fake_words: &'static [&'static str],
        bounds: SilenceBounds,
    ) -> Self {
        Self::bin_bounded(name, &tee_bin(), sinks, fake_words, bounds)
    }

    /// Any engine script `bin` under the test's own bounds (`LE1b` r1d: the stub engine of
    /// `tests/basalt_la4`, which takes the `--log` word for its stdin log and ignores the
    /// `--record` word).
    pub(super) fn bin_bounded(
        name: &str,
        bin: &str,
        sinks: SinkMaker,
        fake_words: &'static [&'static str],
        bounds: SilenceBounds,
    ) -> Self {
        let dir = scratch(name);
        let rec = dir.join("stdin.bin");
        let (backend, inbox) = BasaltBackend::new(bin.to_string(), dir.clone(), "engine", None, options(&dir));
        Self {
            backend: Inner::Bounded {
                backend,
                inbox,
                sinks,
                bounds,
            },
            dir,
            rec,
            fake_words,
        }
    }

    async fn start_inner(&self, words: &[String], generation: u64, report: SpawnReport) -> Ready {
        let started = match &self.backend {
            Inner::Served(served) => bounded!(served.start(&spec(words), Generation(generation), report)),
            Inner::Bounded {
                backend,
                inbox,
                sinks,
                bounds,
            } => {
                let ready = bounded!(backend.start(&spec(words), Generation(generation), report));
                if let Ok(ready) = &ready {
                    let lines = inbox.try_recv().expect("the Lines were handed out");
                    backend
                        .spawn_session_with(lines, ready, REPLICA, Arc::clone(sinks), *bounds)
                        .expect("the task attaches to the running process");
                }
                ready
            }
        };
        started.unwrap_or_else(|err| panic!("generation {generation} never answered with READY: {err:?}"))
    }

    async fn generate_inner(&self, request: GenRequest, generation: u64) -> GenStream {
        let lease = Lease {
            replica: REPLICA,
            generation,
        };
        let stream = match &self.backend {
            Inner::Served(served) => bounded!(served.generate(lease, request)),
            Inner::Bounded { backend, .. } => bounded!(backend.generate(lease, request)),
        };
        stream.unwrap_or_else(|err| panic!("a lease of the running generation is taken, the answer was: {err}"))
    }

    /// The engine process's end (`LE1b` r1d H2: the detached release's silence kill).
    pub(super) async fn exited(&self) -> Exit {
        match &self.backend {
            Inner::Served(served) => bounded!(served.exited()),
            Inner::Bounded { backend, .. } => bounded!(backend.exited()),
        }
    }

    /// Start one generation through the `Backend` method, its `on_spawn` pid under a [`KillGuard`].
    pub(super) async fn start(&self, generation: u64) -> KillGuard {
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let mut words: Vec<String> = self.fake_words.iter().map(|word| (*word).to_string()).collect();
        words.extend([
            "--record".to_string(),
            self.rec.display().to_string(),
            "--log".to_string(),
            self.dir.join("engine.log").display().to_string(),
        ]);
        self.start_inner(&words, generation, report).await;
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        KillGuard::new(spawned.pids[0])
    }

    /// Hand a tokens-prompt request to the engine and take its stream.
    pub(super) async fn generate(&self, ids: Vec<u32>, max_new: u32, generation: u64) -> GenStream {
        self.generate_inner(
            GenRequest {
                input: Prompt::Tokens(ids),
                ..GenRequest::text(String::new(), max_new)
            },
            generation,
        )
        .await
    }

    /// The same with a session key (`r1c2`: the pass loop over a draining slot carries the
    /// request's session into the next pass's spec - the Python's slot affinity, P1514/P1604).
    pub(super) async fn generate_session(
        &self,
        ids: Vec<u32>,
        max_new: u32,
        generation: u64,
        session: &str,
    ) -> GenStream {
        self.generate_inner(
            GenRequest {
                input: Prompt::Tokens(ids),
                session: Some(session.to_string()),
                ..GenRequest::text(String::new(), max_new)
            },
            generation,
        )
        .await
    }

    /// The lines of the engine's stdin that start a run (`GEN`, `BGEN`, `SGEN`), in order.
    pub(super) fn runs(&self) -> Vec<String> {
        let bytes = std::fs::read(&self.rec).unwrap_or_else(|why| panic!("the recording is there: {why}"));
        String::from_utf8_lossy(&bytes)
            .lines()
            .filter(|line| line.starts_with("GEN ") || line.starts_with("BGEN ") || line.starts_with("SGEN "))
            .map(str::to_string)
            .collect()
    }

    /// The fake's `--log` file: `r1c` reads its `LATEBDONE <slot>` marker to tell whether a
    /// slot's late `BDONE` line has gone out yet.
    pub(super) fn log_has(&self, marker: &str) -> bool {
        std::fs::read_to_string(self.dir.join("engine.log"))
            .unwrap_or_default()
            .lines()
            .any(|line| line.starts_with(marker))
    }

    /// The sequence number of the first `--hold-bdone` event whose text is `text` exactly
    /// (`LE1b` r1e: `fake_ext` numbers every stdin line it receives and the held `BDONE`'s
    /// release under one lock, in `<log>.events`).
    pub(super) fn event_seq(&self, text: &str) -> Option<u64> {
        std::fs::read_to_string(self.dir.join("engine.log.events"))
            .unwrap_or_default()
            .lines()
            .find_map(|line| {
                let (seq, rest) = line.split_once(' ')?;
                if rest == text {
                    seq.parse().ok()
                } else {
                    None
                }
            })
    }

    /// Whether any `--hold-bdone` event's text starts with `head` (`LE1b` r1e: `HOLDCAP`,
    /// `BDONE-RELEASED`).
    pub(super) fn event_has(&self, head: &str) -> bool {
        std::fs::read_to_string(self.dir.join("engine.log.events"))
            .unwrap_or_default()
            .lines()
            .any(|line| line.split_once(' ').is_some_and(|(_, rest)| rest.starts_with(head)))
    }

    /// Let the `--hold-bdone` fake release its held `BDONE` (`LE1b` r1e): the test, not a
    /// timer, decides when.
    pub(super) fn release_bdone(&self) {
        std::fs::write(self.dir.join("engine.log.release"), b"").expect("the release file is written");
    }

    /// Whether the first `--log` line starting with `after` stands AFTER the first one starting
    /// with `before` (`r1c3`: the next pass's `BGEN` after the held `LATEBDONE`).
    pub(super) fn log_after(&self, before: &str, after: &str) -> bool {
        let text = std::fs::read_to_string(self.dir.join("engine.log")).unwrap_or_default();
        let lines: Vec<&str> = text.lines().collect();
        lines
            .iter()
            .position(|line| line.starts_with(before))
            .is_some_and(|at| lines[at + 1..].iter().any(|line| line.starts_with(after)))
    }

    /// The `STOP` lines of the engine's stdin recording (`r1c3` L2: the batch core's solo run
    /// answers a sink stop with ONE `STOP`, P1827-P1829 - `BSTOP` lines are not `STOP` lines).
    pub(super) fn stop_count(&self) -> usize {
        let bytes = std::fs::read(&self.rec).unwrap_or_default();
        String::from_utf8_lossy(&bytes)
            .lines()
            .filter(|line| *line == "STOP")
            .count()
    }

    /// Whether the engine's stdin recording already holds the exact line `line` (`r1c4`: the
    /// `PFREE` the release's "wait" end sends).
    pub(super) fn stdin_has(&self, line: &str) -> bool {
        let bytes = std::fs::read(&self.rec).unwrap_or_default();
        String::from_utf8_lossy(&bytes).lines().any(|l| l == line)
    }

    /// How many lines of the engine's stdin recording start with `head` (`LE1b` r1d: every held
    /// `PROMPTI` gets its `PFREE`).
    pub(super) fn stdin_count(&self, head: &str) -> usize {
        let bytes = std::fs::read(&self.rec).unwrap_or_default();
        String::from_utf8_lossy(&bytes)
            .lines()
            .filter(|line| line.starts_with(head))
            .count()
    }

    /// The `GEN` lines the engine's stdin received, in order.
    pub(super) fn gens(&self) -> Vec<String> {
        let bytes = std::fs::read(&self.rec).unwrap_or_else(|why| panic!("the recording is there: {why}"));
        String::from_utf8_lossy(&bytes)
            .lines()
            .filter(|line| line.starts_with("GEN "))
            .map(str::to_string)
            .collect()
    }

    /// The engine was asked to end, and did.
    pub(super) async fn unload(self) {
        let unloaded = match &self.backend {
            Inner::Served(served) => bounded!(served.unload()),
            Inner::Bounded { backend, .. } => bounded!(backend.unload()),
        };
        assert!(
            unloaded.is_ok(),
            "QUIT ends the wrapper (the scratch dir {} keeps its recording)",
            self.dir.display()
        );
    }
}

/// What a read-to-end stream answered: every `Delta` counted, the concatenated content, and the
/// ONE `Done`'s figures.
#[derive(Debug)]
pub(super) struct Ended {
    pub(super) deltas: usize,
    pub(super) text: String,
    pub(super) finish: FinishReason,
    pub(super) usage: Usage,
    pub(super) prompt_ms: f64,
    pub(super) generate_ms: f64,
}

/// Read one stream to its end; an `Error` event or a stream that ends without an end fails the
/// test.
pub(super) async fn collect_all(stream: &mut GenStream) -> Ended {
    let mut deltas = 0;
    let mut text = String::new();
    loop {
        match bounded!(stream.next()) {
            Some(GenEvent::Delta(delta)) => {
                deltas += 1;
                text.push_str(&delta.content);
            }
            Some(GenEvent::Done {
                finish_reason,
                usage,
                timings,
                ..
            }) => {
                return Ended {
                    deltas,
                    text,
                    finish: finish_reason,
                    usage,
                    prompt_ms: timings.prompt_ms,
                    generate_ms: timings.generate_ms,
                }
            }
            // IR-11: the count is not a reply token.
            Some(GenEvent::Counted { .. }) => {}
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// The sink of tests 1, 2 and 4: byte text out, and ONE second pass whose words extend the prompt
/// with every id it was pushed plus `[9, 9]`, cap 3 and `reply_at` the first prompt's length
/// (r1b brief). The optional hook carries the request's [`GenState`] (a [`std::sync::OnceLock`]
/// filled by the test once its stream exists): taking it at the pass boundary raises the cancel
/// there, as close to between-passes as the fake allows.
pub(super) struct TwoPass {
    body: ByteSink,
    ids: Vec<u32>,
    first_len: u32,
    asked: u32,
    cancel_hook: Option<Arc<std::sync::OnceLock<Arc<GenState>>>>,
}

impl TwoPass {
    pub(super) fn new(facts: &SinkFacts, cancel_hook: Option<Arc<std::sync::OnceLock<Arc<GenState>>>>) -> Self {
        let ids = facts.prompt_ids.as_ref().map_or_else(Vec::new, |ids| ids.to_vec());
        Self {
            body: ByteSink::new(),
            first_len: u32::try_from(ids.len()).unwrap_or(u32::MAX),
            ids,
            asked: 0,
            cancel_hook,
        }
    }
}

impl TokenSink for TwoPass {
    fn push(&mut self, id: u32, logprobs: Option<flowtilla_engine::basalt::wire::Logprobs>) -> Delta {
        self.ids.push(id);
        self.body.push(id, logprobs)
    }

    fn next_pass(&mut self, engine: FinishReason) -> Option<PassWords> {
        let _ = engine;
        self.asked += 1;
        if self.asked > 1 {
            return None;
        }
        if let Some(hook) = self.cancel_hook.take() {
            if let Some(state) = hook.get() {
                state.cancel();
            }
        }
        let mut prompt = self.ids.clone();
        prompt.extend_from_slice(&[9, 9]);
        Some(PassWords {
            prompt: Some(prompt),
            cap: 3,
            ban_ids: Vec::new(),
            reply_at: Some(self.first_len),
            grammar_at: None,
        })
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        self.body.finish(engine)
    }
}

/// The sink of test 3: plain bytes, and a `first_pass` that replaces the request's own words.
pub(super) struct FirstWords {
    body: ByteSink,
}

impl FirstWords {
    #[must_use]
    pub(super) fn new() -> Self {
        Self { body: ByteSink::new() }
    }
}

impl TokenSink for FirstWords {
    fn push(&mut self, id: u32, logprobs: Option<flowtilla_engine::basalt::wire::Logprobs>) -> Delta {
        self.body.push(id, logprobs)
    }

    fn first_pass(&mut self) -> Option<PassWords> {
        Some(PassWords {
            prompt: None,
            cap: 2,
            ban_ids: vec![5],
            reply_at: None,
            grammar_at: None,
        })
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        self.body.finish(engine)
    }
}
