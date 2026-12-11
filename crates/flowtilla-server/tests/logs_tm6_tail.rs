//! TM6, the engine-log tail: `tail_file` of basalt @ 0db0a4faa
//! `serve/util/logbuf.py` 141-172 as an async task with an injected poll
//! period. The fixture is a rotating log written under
//! `env!("CARGO_TARGET_TMPDIR")`: content that predates the tail is not
//! read, a partial line waits for its newline, a truncate-and-rewrite is
//! read from 0, and a missing file is waited for.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::fs::{File, OpenOptions};
use std::future::Future;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use flowtilla_server::telemetry::logs::{tail_file, LogRing, Skip};

const SRC: &str = "eng";

/// The handshake marker `spawn_tail_ready` appends until the tail shows it;
/// `msgs` filters every one of these lines out, so tests see only their own.
const READY: &str = "tail-ready-marker";

fn fixture(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&dir).expect("the tmpdir exists");
    let path = dir.join(format!("logs_tm6_tail_{name}.log"));
    let _ = std::fs::remove_file(&path);
    path
}

fn append(path: &PathBuf, bytes: &[u8]) {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("the fixture opens");
    file.write_all(bytes).expect("the write lands");
    file.flush().expect("the flush lands");
}

async fn msgs(ring: &LogRing) -> Vec<String> {
    ring.since(0, 10_000)
        .await
        .0
        .into_iter()
        .filter(|e| e.msg != READY)
        .map(|e| e.msg)
        .collect()
}

/// The raw ring, handshake markers included: `true` once the tail has echoed
/// the marker, proving it took its start position and is following.
async fn ready_seen(ring: &LogRing) -> bool {
    ring.since(0, 10_000).await.0.iter().any(|e| e.msg == READY)
}

/// Wait up to 20 s for `want` to appear among the ring's messages - a
/// loaded `check.sh` machine runs thousands of tests at once, and this
/// waits on wall-clock tail polls.
async fn wait_for(ring: &LogRing, want: &str) {
    for _ in 0..800 {
        if msgs(ring).await.iter().any(|m| m == want) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("{want:?} never arrived: {:?}", msgs(ring).await);
}

/// Assert `gone` stays out of the ring for a good while (many poll periods).
async fn wait_still_gone(ring: &LogRing, gone: &str) {
    for _ in 0..10 {
        assert!(!msgs(ring).await.iter().any(|m| m == gone), "{gone:?} entered the ring");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Spawn the tail and wait until it has provably taken its start position:
/// append the marker line every poll until the ring shows it. A line that
/// arrived was appended after the tail's start probe, so everything appended
/// later arrives too. This is bounded by the condition, not by a fixed sleep,
/// so a loaded machine cannot lose the fixture's lines to the start-position
/// race (a tail started at the file's end, logbuf.py 145-147, silently skips
/// whatever it appended before that probe).
async fn spawn_tail_ready(ring: Arc<LogRing>, path: PathBuf, skip: Option<Skip>) -> tokio::task::JoinHandle<()> {
    let task = tokio::spawn(tail_file(
        ring.clone(),
        path.clone(),
        SRC.to_string(),
        Duration::from_millis(10),
        skip,
    ));
    for _ in 0..1000 {
        append(&path, format!("{READY}\n").as_bytes());
        tokio::time::sleep(Duration::from_millis(20)).await;
        if ready_seen(&ring).await {
            return task;
        }
    }
    panic!("the tail never took its start position: marker {READY:?} never arrived");
}

/// Spawn the tail (no skip filter) and wait for the start-position handshake.
async fn spawn_tail(ring: Arc<LogRing>, path: PathBuf) -> tokio::task::JoinHandle<()> {
    spawn_tail_ready(ring, path, None).await
}

/// The tail starts at the END of the file: content written before it
/// exists is none of its business, and only what is appended after
/// arrives (logbuf.py 145-147).
#[tokio::test(flavor = "multi_thread")]
async fn logs_tm6_tail_ignores_content_that_predates_it() {
    let path = fixture("predated");
    append(&path, b"old one\nold two\n");
    let (ring, ring_task) = LogRing::new();
    tokio::spawn(ring_task.run());
    let task = spawn_tail(ring.clone(), path.clone()).await;
    append(&path, b"new one\n");
    wait_for(&ring, "new one").await;
    wait_still_gone(&ring, "old one").await;
    wait_still_gone(&ring, "old two").await;
    task.abort();
}

/// A line without its newline is held back: partial lines wait for the
/// `\n` that completes them, then go out whole (logbuf.py 158-159, 161).
#[tokio::test(flavor = "multi_thread")]
async fn logs_tm6_tail_appends_only_complete_lines() {
    let path = fixture("partial");
    let (ring, ring_task) = LogRing::new();
    tokio::spawn(ring_task.run());
    let task = spawn_tail(ring.clone(), path.clone()).await;
    append(&path, b"ab");
    wait_still_gone(&ring, "ab").await;
    wait_still_gone(&ring, "abcd").await;
    append(&path, b"cd\n");
    wait_for(&ring, "abcd").await;
    wait_still_gone(&ring, "ab").await;
    task.abort();
}

/// A rotation - truncate and rewrite from the start - is seen as the file
/// shrinking, and the tail reads the NEW file from 0 (logbuf.py 152-153).
#[tokio::test(flavor = "multi_thread")]
async fn logs_tm6_tail_rereads_from_zero_when_the_file_shrinks() {
    let path = fixture("rotate");
    append(&path, b"first line\nsecond line that is long\n");
    let (ring, ring_task) = LogRing::new();
    tokio::spawn(ring_task.run());
    let task = spawn_tail(ring.clone(), path.clone()).await;
    append(&path, b"third\n");
    wait_for(&ring, "third").await;
    // Truncate and write something SHORTER: the size drops below the tail's
    // position, which is the Python's rotation signal.
    File::create(&path).expect("the fixture truncates");
    append(&path, b"after rotate\n");
    wait_for(&ring, "after rotate").await;
    // The whole new file reads from 0: "after rotate" arrived exactly as
    // the first line of the rewritten file (the old lines stay out).
    wait_still_gone(&ring, "first line").await;
    task.abort();
}

/// A file that does not exist yet is waited for, and a file that appears
/// later is read from 0, head included (logbuf.py 145-147, 168-170). The
/// file is absent when the tail's first size probe runs: the probe is the
/// synchronous statement before the future's first await, so polling the
/// future once by hand runs it while the file still does not exist, and the
/// fixture is only created afterwards, by this test's own append.
#[tokio::test(flavor = "multi_thread")]
async fn logs_tm6_tail_waits_for_a_missing_file() {
    let path = fixture("missing");
    assert!(!path.exists(), "the fixture starts absent");
    let (ring, ring_task) = LogRing::new();
    tokio::spawn(ring_task.run());
    let mut tail = Box::pin(tail_file(
        ring.clone(),
        path.clone(),
        SRC.to_string(),
        Duration::from_millis(10),
        None,
    ));
    // One poll by hand: the first size probe runs synchronously in it, while the file is still absent.
    std::future::poll_fn(|cx| {
        let _ = tail.as_mut().poll(cx);
        std::task::Poll::Ready(())
    })
    .await;
    assert!(!path.exists(), "the probe ran with the file absent");
    let task = tokio::spawn(tail);
    // In the honest build the probe already ran in the poll above; this lets
    // even a late-starting probe (the P-late-probe control delays it 300 ms)
    // take its position while the file is still absent, before any append.
    tokio::time::sleep(Duration::from_millis(1000)).await;
    append(&path, b"head one\nhead two\n");
    wait_for(&ring, "head one").await;
    wait_for(&ring, "head two").await;
    append(&path, b"late one\n");
    wait_for(&ring, "late one").await;
    task.abort();
}

/// A `\r` before the newline is stripped, undecodable bytes come through
/// with U+FFFD, and the `skip` predicate drops a line without stopping the
/// tail (logbuf.py 163-166).
#[tokio::test(flavor = "multi_thread")]
async fn logs_tm6_tail_strips_cr_replaces_bad_bytes_and_skips_by_predicate() {
    let path = fixture("skip");
    let (ring, ring_task) = LogRing::new();
    tokio::spawn(ring_task.run());
    let skip: Skip = Arc::new(|line: &str| line.contains("SECRET"));
    let task = spawn_tail_ready(ring.clone(), path.clone(), Some(skip)).await;
    append(&path, b"crlf line\r\nSECRET hush\nvisible\n\xFF broken\n");
    wait_for(&ring, "crlf line").await;
    wait_for(&ring, "visible").await;
    wait_for(&ring, "\u{FFFD} broken").await;
    wait_still_gone(&ring, "SECRET hush").await;
    task.abort();
}

/// Tailing a big append on a CURRENT-THREAD runtime must not monopolise it:
/// each 1 MiB read pass runs on the blocking pool and the loop `yield_now`s
/// between passes, so another task ticks at least once per pass (20 MiB is 20
/// passes). Before the fix the passes were back-to-back blocking `std::fs`
/// reads with no await between them, so on one thread the ticker starved for
/// the whole append. The lines are 16 KiB, so the append is ~1280 ring lines -
/// under the command channel's bound - and consumption is not muddied by
/// backpressure drops.
#[tokio::test]
async fn logs_tm6_tail_yields_between_passes_on_a_current_thread_runtime() {
    let path = fixture("yield");
    let (ring, ring_task) = LogRing::new();
    tokio::spawn(ring_task.run());
    // The handshake marker creates the file and proves the tail took its
    // start position; the 20 MiB blob below is appended after that, so it is
    // followed in full (in ~20 one-MiB passes, the reads the ticker must see).
    let tail = spawn_tail_ready(ring.clone(), path.clone(), None).await;
    // The ticker: every time this runtime schedules it, it counts one tick.
    let ticks = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let (t_ticks, t_stop) = (ticks.clone(), stop.clone());
    let ticker = tokio::spawn(async move {
        while !t_stop.load(Ordering::Relaxed) {
            t_ticks.fetch_add(1, Ordering::Relaxed);
            tokio::task::yield_now().await;
        }
    });
    // 20 MiB of 16 KiB lines.
    let mut line = vec![b'x'; 16 * 1024 - 1];
    line.push(b'\n');
    let mut blob = Vec::with_capacity(20 * 1024 * 1024);
    while blob.len() < 20 * 1024 * 1024 {
        blob.extend_from_slice(&line);
    }
    let total = blob.len() / line.len();
    append(&path, &blob);
    // Wait for the tail to consume the whole append: the ring's id counter
    // rises to the line count.
    // Ring ids also count the handshake marker lines, so this stops k lines early; harmless for n >= 20.
    let want = i64::try_from(total).expect("the line count fits");
    for _ in 0..1000 {
        if ring.since(0, 1).await.1 >= want {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    stop.store(true, Ordering::Relaxed);
    let n = ticks.load(Ordering::Relaxed);
    let _ = ticker.await;
    tail.abort();
    assert!(
        n >= 20,
        "the ticker ticked {n} times during a 20 MiB (20 pass) append; the tail must yield between passes"
    );
}
