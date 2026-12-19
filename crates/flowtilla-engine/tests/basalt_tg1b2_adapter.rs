//! TG1b-2 run (ii-a): the figures the Basalt adapter fills of what Python takes from the engine
//! (`basalt @ 0db0a4faa serve/service.py` 1104 the owners, 1162-1163 the progress, 1164-1167 the
//! windows, 1637-1645 `_note`'s first-Delta figures).
//!
//! Every test drives a RUNNING session task over a scripted engine: the conformance fake writes no
//! `PT`, no `RESUME` and no `PP` with a `ms` a test can tell apart, and its solo `DONE` carries no
//! `windows` field, so the engine here is a runtime-written stub (the `write_stub` fixture
//! `tests/basalt_la4_fix_fb2_slot_context.rs` uses) answering each command the session sends with
//! the lines a plan file names. A plan line is `HEAD RUN|output`; an output may carry `@<ms> ` (a
//! pause) or `#<path> ` / `#<path>` (hold until the test creates that file), so a run is under the
//! test's hand at the moment a row or a Delta is read.
//!
//! As in `tests/basalt_la4_solo.rs`, every await sits under [`bounded`] and every started child
//! carries a [`KillGuard`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SlotLive, SlotRow, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{PassWords, SinkEnd, SinkFacts, SinkMaker, TokenSink};
use flowtilla_engine::basalt::wire::Logprobs;
use flowtilla_engine::generate::{Delta, FinishReason, GenEvent, GenRequest, GenStream, Lease, Prompt};
use flowtilla_engine::process::tree;

#[path = "basalt_la4/write_stub.rs"]
mod write_stub;

/// The bound of every await in this file: the scripted engine holds only while a test releases it.
const WAIT: Duration = Duration::from_secs(30);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

/// The owner tag the batch tests put on their request (`GenRequest::tag`).
const TAG: u64 = 4242;

/// The five ids a tokens prompt of these tests carries.
const IDS: [u32; 5] = [104, 101, 108, 108, 111];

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
        .join("../../logs/tmp/basalt_tg1b2_adapter")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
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

/// The scripted engine: `INFO`/`READY`, then one plan run per command the session sends.
const ENGINE: &str = r"
import os, queue, sys, threading, time

args = sys.argv[1:]

def word(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default

SLOTS = int(word('--slots', '0'))
TEXT = '--text' in args
CONT = '--continuous' in args
LOG = open(word('--log'), 'a') if '--log' in args else None

info = 'INFO engine=tg1b2'
if TEXT or SLOTS >= 2:
    info += ' text_prompt=1'
if SLOTS >= 2:
    info += ' batch_slots=' + str(SLOTS)
    if CONT:
        info += ' continuous=1'
print(info, flush=True)
print('READY 4096 stop', flush=True)

plan = {}
if '--plan' in args:
    for raw in open(word('--plan')):
        raw = raw.rstrip('\n')
        if not raw.strip():
            continue
        head_run, _, text = raw.partition('|')
        head, _, run = head_run.rpartition(' ')
        plan.setdefault((head, run), []).append(text)

lock = threading.Lock()
lines = queue.Queue()

def emit(text):
    with lock:
        sys.stdout.write(text + '\n')
        sys.stdout.flush()

def log(line):
    if LOG:
        LOG.write(line + '\n')
        LOG.flush()

def reader():
    rd = sys.stdin.buffer
    while True:
        raw = rd.readline()
        if not raw:
            break
        line = raw.decode().strip()
        f = line.split()
        if f and f[0] in ('GENT', 'PROMPT'):
            # the body rides the NEXT read with no newline of its own (prompt.py:91-95), so a
            # readline alone would swallow the following command into it
            rd.read(int(f[2] if f[0] == 'GENT' else f[1]))
        lines.put(line)
    lines.put(None)

threading.Thread(target=reader, daemon=True).start()

def hold(spec):
    path = spec[1:]
    waited = 0.0
    while not os.path.exists(path) and waited < 60.0:
        time.sleep(0.01)
        waited += 0.01

calls = {}
while True:
    line = lines.get()
    if line is None or line == 'QUIT':
        os._exit(0)
    log(line)
    f = line.split()
    if not f or f[0] in ('STOP', 'STATS', 'BYIELD', 'PFREE', 'BSTOP'):
        continue
    head = f[0]
    n = calls.get(head, 0)
    calls[head] = n + 1
    run = plan.get((head, str(n)))
    if run is None:
        continue
    # `$S` stands for the slot the command named, so a plan does not have to guess which one
    # the board handed the request.
    slot = f[1] if head in ('BGEN', 'SGEN', 'BSTOP') and len(f) > 1 else ''
    run = [out.replace('$S', slot) for out in run]
    for out in run:
        if out.startswith('#'):
            rest = out.split(' ', 1)
            hold(out)
            if len(rest) > 1:
                emit(rest[1])
        elif out.startswith('@'):
            ms, _, rest = out[1:].partition(' ')
            time.sleep(float(ms) / 1000.0)
            emit(rest)
        else:
            emit(out)
";

/// The drop guard that ends the child when an assertion below fails (`basalt_la4_solo.rs` 110-131).
struct KillGuard {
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

/// One running engine with its session task attached, its plan and its stdin log.
struct Run {
    backend: BasaltBackend,
    log: PathBuf,
    _guard: KillGuard,
}

impl Run {
    /// Write the plan and the stub, start the engine, and attach a session task with `sinks`.
    async fn start(name: &str, words: &[&str], plan: &str, sinks: SinkMaker) -> Self {
        let dir = scratch(name);
        let bin = write_stub::write_stub(&dir, "engine.py", ENGINE);
        std::fs::write(dir.join("plan.txt"), plan).expect("the plan writes under the scratch dir");
        let log = dir.join("stdin.log");
        let mut all: Vec<String> = words.iter().map(|word| (*word).to_string()).collect();
        for word in [
            "--plan",
            dir.join("plan.txt").to_str().expect("the plan path is utf-8"),
            "--log",
            log.to_str().expect("the log path is utf-8"),
        ] {
            all.push(word.to_string());
        }
        let (backend, inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir));
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let ready = match bounded!(backend.start(&spec(&all), Generation(1), report)) {
            Ok(ready) => ready,
            Err(err) => panic!(
                "{}",
                write_stub::start_failure(&err, &backend.state(), &dir.join("engine.log"))
            ),
        };
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
        backend
            .spawn_session(lines, &ready, REPLICA, sinks)
            .expect("the task attaches to the running process");
        Self {
            backend,
            log,
            _guard: guard,
        }
    }

    /// What the engine was asked to run, one line per stdin line it read.
    fn stdin_log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    /// Hand a request to the engine and take its stream.
    async fn generate(&self, request: GenRequest) -> GenStream {
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation: 1
            },
            request
        ))
        .unwrap_or_else(|err| panic!("a lease of the running generation is taken, the answer was: {err}"))
    }

    /// The slot table as the trait answers it.
    async fn rows(&self) -> Vec<SlotRow> {
        bounded!(self.backend.slots()).expect("the task answers its board")
    }

    /// The engine saw `count` lines starting with `head`.
    async fn wait_logged(&self, head: &str, count: usize) {
        let started = std::time::Instant::now();
        loop {
            let log = self.stdin_log();
            let seen = log.lines().filter(|line| line.starts_with(head)).count();
            if seen >= count {
                return;
            }
            assert!(
                started.elapsed() < WAIT,
                "only {seen} of {count} {head} lines reached the engine:\n{log}"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    /// The rows until `wanted` says one of them is what the test is after, under [`WAIT`].
    async fn rows_where(&self, what: &str, wanted: impl Fn(&[SlotRow]) -> bool) -> Vec<SlotRow> {
        let started = std::time::Instant::now();
        loop {
            let rows = self.rows().await;
            if wanted(&rows) {
                return rows;
            }
            assert!(
                started.elapsed() < WAIT,
                "{what} never came; the rows stand at {rows:?}"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    /// The engine was asked to end, and did.
    async fn unload(self) {
        assert!(bounded!(self.backend.unload()).is_ok(), "QUIT ends the stub");
    }
}

/// The sink of these tests: one character of text per token, ONE second pass when it is asked for,
/// and - with `hold_first` - its FIRST push hands an empty Delta back, the shape of a shaper that
/// still holds the text (`TokenSink::push`'s contract).
struct PassSink {
    pushed: u32,
    passes: u32,
    hold_first: bool,
    /// How many further passes `next_pass` asks for.
    extra: u32,
    /// `PassWords.prompt: None` - the further pass runs the REQUEST's own prompt, so a text
    /// prompt goes out as a GENT again instead of the continuation's ids.
    own_prompt: bool,
    ids: Vec<u32>,
}

impl PassSink {
    fn new(hold_first: bool, extra: u32, own_prompt: bool) -> Self {
        Self {
            pushed: 0,
            passes: 0,
            hold_first,
            extra,
            own_prompt,
            ids: Vec::new(),
        }
    }
}

impl TokenSink for PassSink {
    fn push(&mut self, id: u32, _logprobs: Option<Logprobs>) -> Delta {
        self.pushed += 1;
        self.ids.push(id);
        if self.hold_first && self.pushed == 1 {
            return Delta::default();
        }
        Delta {
            content: "x".to_string(),
            ..Delta::default()
        }
    }

    fn next_pass(&mut self, _engine: FinishReason) -> Option<PassWords> {
        self.passes += 1;
        if self.passes > self.extra {
            return None;
        }
        let mut prompt = self.ids.clone();
        prompt.extend_from_slice(&[9, 9]);
        Some(PassWords {
            prompt: if self.own_prompt { None } else { Some(prompt) },
            cap: 8,
            ban_ids: Vec::new(),
            reply_at: None,
            grammar_at: None,
        })
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        SinkEnd {
            delta: Delta::default(),
            finish: engine,
            reasoning_tokens: 0,
            stop_sequence: None,
            completion_tokens: None,
        }
    }
}

/// The sink maker of the tests: `hold_first` holds the first push's Delta empty, `extra` further
/// passes are asked for and `own_prompt` sends them the request's own prompt.
fn pass_sinks(hold_first: bool, extra: u32, own_prompt: bool) -> SinkMaker {
    Arc::new(move |_: &GenRequest, _: &SinkFacts| Box::new(PassSink::new(hold_first, extra, own_prompt)))
}

/// Read one stream to its end, keeping every Delta and counting the `Counted` events.
async fn collect(stream: &mut GenStream) -> (Vec<Delta>, usize) {
    let mut deltas = Vec::new();
    let mut counted = 0;
    loop {
        match bounded!(stream.next()) {
            Some(GenEvent::Delta(delta)) => deltas.push(delta),
            Some(GenEvent::Counted { .. }) => counted += 1,
            Some(GenEvent::Done { .. }) => return (deltas, counted),
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// One plan line holding the run at `path`: the engine waits until the test creates it.
fn hold_line(head: &str, path: &Path) -> String {
    format!("{head}|#{}", path.display())
}

/// A tokens request carrying [`TAG`], the owner tag the slot rows must name.
fn tagged(ids: &[u32], max_new: u32) -> GenRequest {
    GenRequest {
        tag: Some(TAG),
        ..GenRequest::new(Prompt::Tokens(ids.to_vec()), max_new)
    }
}

/// A TEXT request carrying [`TAG`]: the engine tokenizes it, so the only length the session ever
/// knows of it is the count.
fn tagged_text(max_new: u32) -> GenRequest {
    GenRequest {
        tag: Some(TAG),
        ..GenRequest::text("hello".to_string(), max_new)
    }
}

/// The first Delta of a read stream that carries text.
fn first_text_delta(deltas: &[Delta]) -> &Delta {
    deltas
        .iter()
        .find(|delta| !delta.content.is_empty())
        .expect("one of the tokens makes a Delta that carries text")
}

/// Point A.1/A.2, solo: the `PT <n> <max_new>` line is the request's count, it goes out once and
/// ahead of the first Delta, and a SECOND pass's `PT` sends no second one. The count carries the
/// PT's `n` alone - its own `max_new` does not ride it (T-d).
#[tokio::test]
async fn the_solo_counted_comes_once_with_the_pt_before_the_first_delta() {
    let plan = [
        "GENT 0|PT 7 12",
        "GENT 0|@20 T 104",
        "GENT 0|@20 T 107",
        "GENT 0|DONE 2 7 5.0 40.0 stop 0 0 0",
        "GENT 1|PT 9 5",
        "GENT 1|DONE 0 9 5.0 0.0 stop 0 0 0",
    ]
    .join("\n");
    let run = Run::start(
        "solo-counted",
        &["--slots", "0", "--text"],
        &plan,
        pass_sinks(false, 1, true),
    )
    .await;
    let mut stream = run.generate(GenRequest::text("hello".to_string(), 32)).await;
    match bounded!(stream.next()) {
        Some(GenEvent::Counted { prompt_tokens }) => {
            assert_eq!(prompt_tokens, 7, "the PT's own n, not the request's cap");
        }
        other => panic!("the first event of the stream must be the Counted, got {other:?}"),
    }
    let (deltas, more) = collect(&mut stream).await;
    assert_eq!(
        more, 0,
        "a second pass's PT sends no second Counted: the request is counted once"
    );
    assert!(!deltas.is_empty(), "the two passes' tokens reach the consumer");
    run.wait_logged("GENT", 2).await;
    assert_eq!(
        run.stdin_log().lines().filter(|l| l.starts_with("GENT")).count(),
        2,
        "the second pass really ran, so its PT really was refused a second count"
    );
    run.unload().await;
}

/// Point A.1, batch: the held prompt's `PROMPT <handle> <n>` reply counts the request, and the
/// count carries that `n` alone - the event has no other field for a cap of the answer.
#[tokio::test]
async fn the_batch_counted_comes_with_the_prompt_reply_and_no_cap() {
    let plan = [
        "PROMPTI 0|PROMPT 1 5",
        "PMATCH 0|PMATCH 1 0:0 0:0",
        "BGEN 0|T 107",
        "BGEN 0|DONE 1 5 5.0 20.0 length 0 0 0",
        "BGEN 0|BADM 0 1",
        "BGEN 0|@20 BT 0 44 32 100",
        "BGEN 0|@20 BT 0 111 110 101",
        "BGEN 0|@20 BT 0 46",
        "BGEN 0|@20 BDONE 0 8 length 1.0 0 0 0",
    ]
    .join("\n");
    let run = Run::start(
        "batch-counted",
        &["--slots", "2", "--continuous"],
        &plan,
        pass_sinks(false, 0, false),
    )
    .await;
    let mut stream = run.generate(tagged(&IDS, 8)).await;
    match bounded!(stream.next()) {
        Some(GenEvent::Counted { prompt_tokens }) => {
            assert_eq!(prompt_tokens, 5, "the PROMPT reply's own n");
        }
        other => panic!("the first event of the stream must be the Counted, got {other:?}"),
    }
    let (_, more) = collect(&mut stream).await;
    assert_eq!(more, 0, "the held prompt is answered once: one Counted for the request");
    run.unload().await;
}

/// Point B.3-B.5, L1 and M2: the read figures ride the FIRST Delta that carries a token and no
/// other, but their VALUES freeze at the request's first TOKEN, empty Delta or not: Python calls
/// `_note` for every token (`basalt @ 0db0a4faa serve/service.py` 2022, 2234) and `_note` takes
/// `prompt_ms` (`round(ms, 1)`) and `reused` (the run's last `RESUME`, capped by the prompt) at the
/// first one (1637-1645). Here the shaper holds pass 1's token back, so the first Delta that
/// carries text comes in pass 2 - after pass 2's own `RESUME 3` and `PP ... 4.56` - yet it carries
/// pass 1's figures.
#[tokio::test]
async fn the_first_delta_that_carries_a_token_takes_the_read_figures() {
    let plan = [
        "GEN 0|RESUME 20",
        "GEN 0|PP 0 5 9.99",
        "GEN 0|@20 T 104",
        "GEN 0|DONE 1 5 5.0 20.0 stop 0 0 0",
        "GEN 1|RESUME 3",
        "GEN 1|PP 0 5 4.56",
        "GEN 1|@20 T 107",
        "GEN 1|@20 T 104",
        "GEN 1|DONE 2 5 1.0 40.0 stop 0 0 0",
    ]
    .join("\n");
    let run = Run::start(
        "first-delta-figures",
        &["--slots", "0"],
        &plan,
        pass_sinks(true, 1, false),
    )
    .await;
    let mut stream = run.generate(tagged(&IDS, 8)).await;
    let (deltas, _) = collect(&mut stream).await;
    let first = deltas
        .iter()
        .position(|delta| !delta.content.is_empty())
        .expect("one of the two passes' tokens makes a Delta that carries text");
    assert!(
        deltas.len() > first + 1,
        "a later Delta follows the first that carries one, so the figures are not on every Delta: {deltas:?}"
    );
    assert!(
        deltas[..first]
            .iter()
            .all(|delta| delta.prompt_ms.is_none() && delta.reused.is_none()),
        "every Delta before the first that carries a token - the empty ones a buffering shaper \
         or a heartbeat hands back - takes no read figure: {:?}",
        &deltas[..first]
    );
    assert_eq!(
        deltas[first].prompt_ms,
        Some(10.0),
        "the read time current at the request's FIRST token - pass 1's PP `ms` 9.99, rounded to \
         one decimal as Python's round(ms, 1) does - not pass 2's 4.56"
    );
    assert_eq!(
        deltas[first].reused,
        Some(5),
        "the RESUME current at the request's FIRST token - pass 1's 20, capped by the request's \
         own 5-id prompt - not pass 2's 3, which came after that token"
    );
    assert!(
        deltas[first + 1..]
            .iter()
            .all(|delta| delta.prompt_ms.is_none() && delta.reused.is_none()),
        "no later Delta carries either figure: {:?}",
        &deltas[first + 1..]
    );
    run.unload().await;
}

/// The row of the slot that owns [`TAG`] whose live figures `wanted` names, under [`WAIT`]: the
/// owner is part of the wait, so a row that names no owner never answers.
async fn owned_row(run: &Run, what: &str, wanted: impl Fn(&SlotLive) -> bool) -> SlotRow {
    let rows = run
        .rows_where(what, |rows| {
            rows.iter().any(|row| row.owner == Some(TAG) && wanted(&row.live))
        })
        .await;
    rows.into_iter()
        .find(|row| row.owner == Some(TAG) && wanted(&row.live))
        .expect("the owning slot answers")
}

/// Point C.6-C.7 and D: a batch slot row names the request's owner tag and its prompt-read
/// progress while the request reads, and the request's whole prompt length once a token went
/// out.  The request runs TWO passes and neither delivers a token before the second pass's
/// first read, so the progress the row reports is the REQUEST's own field across the pass
/// boundary - never the pass's, and never reset at one.
#[tokio::test]
async fn a_batch_slot_row_names_its_owner_and_its_progress() {
    let dir = scratch("slot-row-owner");
    let (hold1, hold3, hold5, hold6) = (
        dir.join("hold1"),
        dir.join("hold3"),
        dir.join("hold5"),
        dir.join("hold6"),
    );
    let plan = [
        "PROMPTI 0|PROMPT 1 5".to_string(),
        "PMATCH 0|PMATCH 1 0:0 0:0".to_string(),
        "BGEN 0|PP 2 5 12.34".to_string(),
        hold_line("BGEN 0", &hold1),
        "BGEN 0|DONE 0 5 5.0 0.0 length 0 0 0".to_string(),
        "BGEN 0|BADM $S 1".to_string(),
        "BGEN 0|BDONE $S 0 length 1.0 0 0 0".to_string(),
        "PROMPTI 1|PROMPT 2 7".to_string(),
        "PMATCH 1|PMATCH 2 0:0 0:0".to_string(),
        hold_line("BGEN 1", &hold3),
        "BGEN 1|PP 1 7 1.0".to_string(),
        hold_line("BGEN 1", &hold5),
        "BGEN 1|T 107".to_string(),
        hold_line("BGEN 1", &hold6),
        "BGEN 1|DONE 1 7 5.0 20.0 length 0 0 0".to_string(),
        "BGEN 1|BADM $S 1".to_string(),
        "BGEN 1|BT $S 44 32 100".to_string(),
        "BGEN 1|BDONE $S 4 length 1.0 0 0 0".to_string(),
    ]
    .join("\n");
    let run = Run::start(
        "slot-row-owner",
        &["--slots", "2", "--continuous"],
        &plan,
        pass_sinks(false, 1, false),
    )
    .await;
    let mut stream = run.generate(tagged(&IDS, 8)).await;
    // The first pass reads its prompt and delivers nothing, so the row is the reading one.
    let row = owned_row(&run, "the slot that owns the tag to read its prompt", |live| {
        live.prefill_done == Some(2)
    })
    .await;
    assert_eq!(
        row.owner,
        Some(TAG),
        "the slot names the request the routing table puts in it"
    );
    assert_eq!(
        row.live.prefill_done,
        Some(2),
        "the PP's own read figure while the request still reads its prompt"
    );
    std::fs::write(&hold1, b"").expect("the first pass ends on its BDONE");
    // The second pass, held before its first line: the figure is the REQUEST's own, and a pass
    // boundary never resets it.
    run.wait_logged("BGEN", 2).await;
    let row = owned_row(&run, "the second pass that owns the tag before it reads", |live| {
        live.prefill_done == Some(2)
    })
    .await;
    assert_eq!(
        row.live.prefill_done,
        Some(2),
        "the first pass's read figure stands across the pass boundary"
    );
    std::fs::write(&hold3, b"").expect("the second pass reads");
    let row = owned_row(&run, "the second pass to read its prompt", |live| {
        live.prefill_done == Some(1)
    })
    .await;
    assert_eq!(
        row.live.prefill_done,
        Some(1),
        "the second pass's own PP figure, on the same request-level field"
    );
    std::fs::write(&hold5, b"").expect("the second pass decodes");
    let row = owned_row(&run, "the slot that owns the tag once decoding", |live| {
        live.prefill_done == Some(5)
    })
    .await;
    assert_eq!(
        row.live.prefill_done,
        Some(5),
        "once a token went out the request has read its whole prompt: the request's own length"
    );
    std::fs::write(&hold6, b"").expect("the second pass ends");
    let (_, counted) = collect(&mut stream).await;
    assert_eq!(
        counted, 1,
        "the two PROMPT replies are one count for the request: {counted}"
    );
    run.unload().await;
}

/// Point C.6: the finished passes' windows come from that pass's own `DONE`/`BDONE` figure and the
/// tokens its run DELIVERED, the run in progress is a snapshot of the core's counter, and the
/// snapshot is back to zero on a new pass.
#[tokio::test]
async fn the_slot_rows_sum_the_finished_passes_windows() {
    let dir = scratch("slot-windows");
    let hold1 = dir.join("hold1");
    let hold2 = dir.join("hold2");
    let plan = [
        "PROMPTI 0|PROMPT 1 5".to_string(),
        "PROMPTI 1|PROMPT 2 7".to_string(),
        "PMATCH 0|PMATCH 1 0:0 0:0".to_string(),
        "PMATCH 1|PMATCH 2 0:0 0:0".to_string(),
        "BGEN 0|T 104".to_string(),
        "BGEN 0|DONE 1 5 5.0 20.0 length 0 0 0".to_string(),
        "BGEN 0|BADM $S 1".to_string(),
        "BGEN 0|BT $S 44 32 100".to_string(),
        "BGEN 0|BT $S 111 110 101".to_string(),
        hold_line("BGEN 0", &hold1),
        "BGEN 0|BDONE $S 6 length 1.0 0 0 7".to_string(),
        hold_line("BGEN 1", &hold2),
        "BGEN 1|T 107".to_string(),
        "BGEN 1|DONE 1 7 5.0 20.0 length 0 0 0".to_string(),
        "BGEN 1|BADM $S 1".to_string(),
        "BGEN 1|BT $S 44 32".to_string(),
        "BGEN 1|BDONE $S 3 length 1.0 0 0 0".to_string(),
    ]
    .join("\n");
    let run = Run::start(
        "slot-windows",
        &["--slots", "2", "--continuous"],
        &plan,
        pass_sinks(false, 1, false),
    )
    .await;
    let mut stream = run.generate(tagged(&IDS, 8)).await;
    // The first pass, held after its two BT windows: the row is the RUN's own snapshot.
    let rows = run
        .rows_where("the first pass to read its two windows", |rows| {
            rows[0].live.windows == 2 && rows[0].live.window_tokens == 6
        })
        .await;
    assert_eq!(
        (rows[0].live.windows, rows[0].live.window_tokens),
        (2, 6),
        "the run in progress is the core's own window counter: two BT windows of three tokens"
    );
    assert_eq!(
        (rows[1].live.windows, rows[1].live.window_tokens),
        (0, 0),
        "a slot with no windows answers 0/0"
    );
    assert_eq!(rows[1].owner, None, "an idle slot names no owner");
    std::fs::write(&hold1, b"").expect("the first pass ends on its BDONE");
    // The second pass, held before its first output: the finished pass's figures are added to a
    // run that starts at zero.
    run.wait_logged("BGEN", 2).await;
    let rows = run.rows().await;
    let second = rows
        .iter()
        .find(|row| row.owner == Some(TAG))
        .unwrap_or_else(|| panic!("the second pass owns no slot: {rows:?}"));
    assert_eq!(
        second.live.windows, 7,
        "the finished pass's own BDONE windows figure (7), beside a run in progress that is back \
         to zero - not the core's window count of the pass that ended: {rows:?}"
    );
    assert_eq!(
        second.live.window_tokens, 7,
        "the tokens the finished pass DELIVERED (M1): the six of its two `BT` windows beside the \
         one its `T` line carried outside any of them - {rows:?}"
    );
    std::fs::write(&hold2, b"").expect("the second pass finishes");
    let (_, counted) = collect(&mut stream).await;
    assert_eq!(
        counted, 1,
        "the request is counted once, on the first PROMPT reply: the second pass's sent none"
    );
    run.unload().await;
}

/// M1-a (TG1b-2 fix round 3): a finished pass whose `BDONE` carries a `windows` figure while the
/// pass DELIVERED more tokens than its `BT` lines carried - here the one token the engine's own
/// `T` line delivered outside any window. The finished row's `window_tokens` is the pass's WHOLE
/// delivered count (`basalt @ 0db0a4faa serve/service.py` 2116-2121 and 2543-2546,
/// `window_tokens += n - n_pass0`: every token the request got in that pass, a slot run's and a
/// solo run's alike), never the core's last `BT`-line snapshot, which would read the three tokens
/// of the one window and lose the fourth.
#[tokio::test]
async fn a_finished_pass_sums_every_token_it_delivered_not_only_its_windows_tokens() {
    let dir = scratch("slot-windows-delivered");
    let (hold1, hold2) = (dir.join("hold1"), dir.join("hold2"));
    let plan = [
        "PROMPTI 0|PROMPT 1 5".to_string(),
        "PROMPTI 1|PROMPT 2 7".to_string(),
        "PMATCH 0|PMATCH 1 0:0 0:0".to_string(),
        "PMATCH 1|PMATCH 2 0:0 0:0".to_string(),
        "BGEN 0|T 104".to_string(),
        "BGEN 0|DONE 1 5 5.0 20.0 length 0 0 0".to_string(),
        "BGEN 0|BADM $S 1".to_string(),
        "BGEN 0|BT $S 44 32 100".to_string(),
        hold_line("BGEN 0", &hold1),
        "BGEN 0|BDONE $S 4 length 1.0 0 0 7".to_string(),
        hold_line("BGEN 1", &hold2),
        "BGEN 1|T 107".to_string(),
        "BGEN 1|DONE 1 7 5.0 20.0 length 0 0 0".to_string(),
        "BGEN 1|BADM $S 1".to_string(),
        "BGEN 1|BDONE $S 1 length 1.0 0 0 0".to_string(),
    ]
    .join("\n");
    let run = Run::start(
        "slot-windows-delivered",
        &["--slots", "2", "--continuous"],
        &plan,
        pass_sinks(false, 1, false),
    )
    .await;
    let mut stream = run.generate(tagged(&IDS, 8)).await;
    // The pass's one `BT` window, held: the row is the RUN's own snapshot, the window's three
    // tokens and nothing of the delivered fourth.
    let row = owned_row(&run, "the first pass to read its one window", |live| {
        live.windows == 1 && live.window_tokens == 3
    })
    .await;
    assert_eq!(
        (row.live.windows, row.live.window_tokens),
        (1, 3),
        "the run in progress is the core's own window counter: one `BT` window of three tokens"
    );
    std::fs::write(&hold1, b"").expect("the first pass ends on its BDONE");
    // The second pass, held before its first output: the finished pass's figures join a run that
    // starts at zero, and the tokens that join are the ones the finished pass DELIVERED.
    run.wait_logged("BGEN", 2).await;
    let row = owned_row(&run, "the second pass to own its slot", |_| true).await;
    assert_eq!(
        row.live.windows, 7,
        "the finished pass's own BDONE windows figure: {:?}",
        row.live
    );
    assert_eq!(
        row.live.window_tokens, 4,
        "the four tokens the finished pass DELIVERED - the three of its `BT` window beside the one \
         its `T` line carried outside any window: {:?}",
        row.live
    );
    std::fs::write(&hold2, b"").expect("the second pass finishes");
    let (_, counted) = collect(&mut stream).await;
    assert_eq!(counted, 1, "the request is counted once: {counted}");
    run.unload().await;
}

/// M1-b (TG1b-2 fix round 3): a finished pass whose DONE carries NO `windows` figure adds NOTHING
/// to the request's window sums - Python's `if windows:` gate (`basalt @ 0db0a4faa
/// serve/service.py` 2116-2121 and 2543-2546): the four tokens this pass delivered stay out of
/// `window_tokens` and the run's own window out of `windows`, so the finished row reads the zeros
/// of a request whose passes reported no window figure.
#[tokio::test]
async fn a_finished_pass_with_no_windows_figure_adds_nothing_to_the_sums() {
    let dir = scratch("slot-windows-none");
    let (hold1, hold2) = (dir.join("hold1"), dir.join("hold2"));
    let plan = [
        "PROMPTI 0|PROMPT 1 5".to_string(),
        "PROMPTI 1|PROMPT 2 7".to_string(),
        "PMATCH 0|PMATCH 1 0:0 0:0".to_string(),
        "PMATCH 1|PMATCH 2 0:0 0:0".to_string(),
        "BGEN 0|T 104".to_string(),
        "BGEN 0|DONE 1 5 5.0 20.0 length 0 0 0".to_string(),
        "BGEN 0|BADM $S 1".to_string(),
        "BGEN 0|BT $S 44 32 100".to_string(),
        hold_line("BGEN 0", &hold1),
        "BGEN 0|BDONE $S 4 length 1.0".to_string(),
        hold_line("BGEN 1", &hold2),
        "BGEN 1|T 107".to_string(),
        "BGEN 1|DONE 1 7 5.0 20.0 length 0 0 0".to_string(),
        "BGEN 1|BADM $S 1".to_string(),
        "BGEN 1|BDONE $S 1 length 1.0".to_string(),
    ]
    .join("\n");
    let run = Run::start(
        "slot-windows-none",
        &["--slots", "2", "--continuous"],
        &plan,
        pass_sinks(false, 1, false),
    )
    .await;
    let mut stream = run.generate(tagged(&IDS, 8)).await;
    // The pass's one window is the RUN's, and the row reads it while the pass runs.
    let row = owned_row(&run, "the first pass to read its one window", |live| {
        live.windows == 1 && live.window_tokens == 3
    })
    .await;
    assert_eq!(
        (row.live.windows, row.live.window_tokens),
        (1, 3),
        "the run in progress is the core's own window counter: {row:?}"
    );
    std::fs::write(&hold1, b"").expect("the first pass ends on its windowless BDONE");
    run.wait_logged("BGEN", 2).await;
    let row = owned_row(&run, "the second pass to own its slot", |_| true).await;
    assert_eq!(
        (row.live.windows, row.live.window_tokens),
        (0, 0),
        "a pass whose DONE carried no `windows` figure sums nothing, however many tokens it \
         delivered: {:?}",
        row.live
    );
    std::fs::write(&hold2, b"").expect("the second pass finishes");
    let (_, counted) = collect(&mut stream).await;
    assert_eq!(counted, 1, "the request is counted once: {counted}");
    run.unload().await;
}

/// L1 (TG1b-2 fix round 3): Python's `pp["cache"]` is the LAST resume of the current run
/// (`_note_resume` overwrites it and `_reset_read` empties it per run, `basalt @ 0db0a4faa
/// serve/service.py` 2138-2140), so two `RESUME` figures before the first token leave the SECOND
/// one to the first Delta that carries a token - still capped by the request's own prompt length.
#[tokio::test]
async fn l1_the_last_resume_before_the_first_token_is_the_one_the_delta_reports() {
    let plan = [
        "GEN 0|RESUME 2",
        "GEN 0|RESUME 500",
        "GEN 0|@20 T 104",
        "GEN 0|DONE 1 5 5.0 20.0 stop 0 0 0",
    ]
    .join("\n");
    let run = Run::start("last-resume", &["--slots", "0"], &plan, pass_sinks(false, 0, false)).await;
    let mut stream = run.generate(tagged(&IDS, 8)).await;
    let (deltas, _) = collect(&mut stream).await;
    assert_eq!(
        first_text_delta(&deltas).reused,
        Some(5),
        "the SECOND resume (500), capped at the request's own 5-id prompt - not the first one's 2"
    );
    run.unload().await;
}

/// L2 (TG1b-2 fix round 3): Python shows `min(progress, prompt)` while the request reads
/// (`basalt @ 0db0a4faa serve/service.py` 1162-1163), so a `PP` position ABOVE the count the
/// engine gave the prompt reads as the prompt's own length, never as the engine's bigger figure.
#[tokio::test]
async fn l2_a_read_position_above_the_counted_prompt_reads_as_the_prompt_length() {
    let dir = scratch("slot-row-cap");
    let hold = dir.join("hold");
    let plan = [
        "PROMPTI 0|PROMPT 1 5".to_string(),
        "PMATCH 0|PMATCH 1 0:0 0:0".to_string(),
        "BGEN 0|PP 9 5 12.34".to_string(),
        hold_line("BGEN 0", &hold),
        "BGEN 0|DONE 0 5 5.0 0.0 length 0 0 0".to_string(),
        "BGEN 0|BADM $S 1".to_string(),
        "BGEN 0|BDONE $S 0 length 1.0".to_string(),
    ]
    .join("\n");
    let run = Run::start(
        "slot-row-cap",
        &["--slots", "2", "--continuous"],
        &plan,
        pass_sinks(false, 0, false),
    )
    .await;
    let mut stream = run.generate(tagged(&IDS, 8)).await;
    let row = owned_row(&run, "the row to report a capped progress", |live| {
        live.prefill_done.is_some()
    })
    .await;
    assert_eq!(
        row.live.prefill_done,
        Some(5),
        "the `PP`'s read position of 9, capped at the counted prompt of 5 (Python's \
         `min(progress, prompt)`): {:?}",
        row.live
    );
    std::fs::write(&hold, b"").expect("the request ends");
    let _ = collect(&mut stream).await;
    run.unload().await;
}

/// Point C.7 and D: a core that is draining - its request side gone, its `BDONE` still to come -
/// owns its slot no more: the row names no owner and keeps the default live figures.
#[tokio::test]
async fn a_draining_core_slot_names_no_owner() {
    let dir = scratch("draining-slot");
    let hold = dir.join("hold");
    let plan = [
        "PROMPTI 0|PROMPT 1 5".to_string(),
        "PMATCH 0|PMATCH 1 0:0 0:0".to_string(),
        "BGEN 0|T 104".to_string(),
        "BGEN 0|DONE 1 5 5.0 20.0 length 0 0 0".to_string(),
        "BGEN 0|BADM $S 1".to_string(),
        "BGEN 0|BT $S 44 32 100".to_string(),
        hold_line("BGEN 0", &hold),
        "BGEN 0|BDONE $S 4 length 1.0 0 0 0".to_string(),
    ]
    .join("\n");
    let run = Run::start(
        "draining-slot",
        &["--slots", "2", "--continuous"],
        &plan,
        pass_sinks(false, 0, false),
    )
    .await;
    let stream = run.generate(tagged(&IDS, 8)).await;
    let rows = run
        .rows_where("the request to own its slot", |rows| rows[0].owner == Some(TAG))
        .await;
    assert_eq!(rows[0].owner, Some(TAG), "the running request owns the slot");
    // The consumer leaves: the slot stream's `GeneratorExit` hands the slot to the release, whose
    // `BDONE` the engine holds - so the core drains with no request side behind it.
    drop(stream);
    let rows = run
        .rows_where("the draining core to give its slot up", |rows| rows[0].owner.is_none())
        .await;
    assert_eq!(
        rows[0].owner, None,
        "a core whose request side is gone answers no owner, never an unwrapped one"
    );
    assert_eq!(
        rows[0].live,
        SlotLive::default(),
        "a draining core counts nothing: its row keeps the default live figures"
    );
    std::fs::write(&hold, b"").expect("the release's BDONE comes");
    run.unload().await;
}

/// T-d: the count event carries the prompt count and NO other field. The PT line named a cut of the
/// answer (`PT 300 12`) and it does not ride the count: the pattern below names every field the
/// event has, so putting one back is a compile error, and what goes out is the PT's `n` alone.
#[tokio::test]
async fn t_d_the_count_carries_the_prompt_count_and_no_other_field() {
    let plan = [
        "GENT 0|PT 300 12",
        "GENT 0|@20 T 104",
        "GENT 0|DONE 1 5 5.0 20.0 stop 0 0 0",
    ]
    .join("\n");
    let run = Run::start(
        "counted-fields",
        &["--slots", "0", "--text"],
        &plan,
        pass_sinks(false, 0, false),
    )
    .await;
    let mut stream = run.generate(GenRequest::text("hello".to_string(), 32)).await;
    match bounded!(stream.next()) {
        Some(GenEvent::Counted { prompt_tokens }) => {
            assert_eq!(
                prompt_tokens, 300,
                "the PT's own n: the count carries the prompt and nothing else"
            );
        }
        other => panic!("the first event of the stream must be the Counted, got {other:?}"),
    }
    let (_, more) = collect(&mut stream).await;
    assert_eq!(
        more, 0,
        "the request's one Counted was the first event: no second one follows"
    );
    run.unload().await;
}

/// T-a: a TEXT prompt the engine counted at 300 whose `RESUME` reports 120 - the first Delta's
/// `reused` is the 120 the engine reported. A text prompt's length IS the count it was counted at
/// (Python caps `reused` at the prompt's own count, `basalt @ 0db0a4faa serve/service.py`
/// 1644-1645), so the `0` a session holding no ids for it used to cap the figure at is gone.
#[tokio::test]
async fn t_a_a_text_prompts_resume_under_its_count_is_the_first_deltas_reused() {
    let plan = [
        "GENT 0|PT 300 12",
        "GENT 0|RESUME 120",
        "GENT 0|@20 T 104",
        "GENT 0|DONE 1 5 5.0 20.0 stop 0 0 0",
    ]
    .join("\n");
    let run = Run::start(
        "text-reused-under",
        &["--slots", "0", "--text"],
        &plan,
        pass_sinks(false, 0, false),
    )
    .await;
    let mut stream = run.generate(tagged_text(32)).await;
    let (deltas, _) = collect(&mut stream).await;
    assert_eq!(
        first_text_delta(&deltas).reused,
        Some(120),
        "the RESUME the engine reported, under the count of 300 - not the 0 of no ids"
    );
    run.unload().await;
}

/// T-b: the same TEXT prompt counted at 300 with a `RESUME` of 500 - the figure is capped AT the
/// count, as Python's `min(int(s.get("prompt_tokens") or pp["cache"]), ...)` caps it
/// (`serve/service.py` 1644-1645).
#[tokio::test]
async fn t_b_a_text_prompts_resume_over_its_count_is_capped_at_the_count() {
    let plan = [
        "GENT 0|PT 300 12",
        "GENT 0|RESUME 500",
        "GENT 0|@20 T 104",
        "GENT 0|DONE 1 5 5.0 20.0 stop 0 0 0",
    ]
    .join("\n");
    let run = Run::start(
        "text-reused-over",
        &["--slots", "0", "--text"],
        &plan,
        pass_sinks(false, 0, false),
    )
    .await;
    let mut stream = run.generate(tagged_text(32)).await;
    let (deltas, _) = collect(&mut stream).await;
    assert_eq!(
        first_text_delta(&deltas).reused,
        Some(300),
        "the RESUME of 500 capped at the count of 300"
    );
    run.unload().await;
}

/// T-c: a TEXT prompt's slot row, once the request decodes, reports the prompt length the count
/// gave - 300 here, never the `0` of a session holding no ids for a text prompt. The engine is held
/// after its one token, so the decoding row is under the test's hand when it is read.
#[tokio::test]
async fn t_c_a_text_prompts_slot_row_reports_its_count_once_decoding() {
    let dir = scratch("text-slot-row");
    let (hold1, hold2) = (dir.join("hold1"), dir.join("hold2"));
    let plan = [
        "PROMPT 0|PROMPT 1 300".to_string(),
        "PMATCH 0|PMATCH 1 0:0 0:0".to_string(),
        hold_line("BGEN 0", &hold1),
        "BGEN 0|T 104".to_string(),
        hold_line("BGEN 0", &hold2),
        "BGEN 0|DONE 1 5 5.0 20.0 stop 0 0 0".to_string(),
        "BGEN 0|BADM $S 1".to_string(),
        "BGEN 0|BDONE $S 4 length 1.0 0 0 0".to_string(),
    ]
    .join("\n");
    let run = Run::start(
        "text-slot-row",
        &["--slots", "2", "--continuous"],
        &plan,
        pass_sinks(false, 0, false),
    )
    .await;
    let mut stream = run.generate(tagged_text(32)).await;
    // The held prompt counted the request at 300 before the run went into the slot, and nothing has
    // been read yet: the row names the owner and reports no prefill.
    let row = owned_row(&run, "the request to own its slot before it reads", |live| {
        live.prefill_done.is_none()
    })
    .await;
    assert_eq!(
        row.owner,
        Some(TAG),
        "the slot names the request the routing table puts in it"
    );
    std::fs::write(&hold1, b"").expect("the run reads its prompt and delivers its token");
    let row = owned_row(&run, "the slot that owns the tag once decoding", |live| {
        live.prefill_done.is_some()
    })
    .await;
    assert_eq!(
        row.live.prefill_done,
        Some(300),
        "a text prompt's length is the count the engine gave: 300, not the 0 of no ids"
    );
    std::fs::write(&hold2, b"").expect("the request ends");
    let (_, counted) = collect(&mut stream).await;
    assert_eq!(counted, 1, "the held prompt is counted once: {counted}");
    run.unload().await;
}
