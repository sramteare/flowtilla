//! TM6, the engine-log tail: `tail_file` of basalt @ 0db0a4faa
//! `serve/util/logbuf.py` 141-172 as an async task with an injected poll
//! period. The fixture is a rotating log written under
//! `env!("CARGO_TARGET_TMPDIR")`: content that predates the tail is not
//! read, a partial line waits for its newline, a truncate-and-rewrite is
//! read from 0, and a missing file is waited for.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use flowtilla_server::telemetry::logs::{tail_file, LogRing};

const SRC: &str = "eng";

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
    ring.since(0, 10_000).await.0.into_iter().map(|e| e.msg).collect()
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

/// Spawn the tail and let it run a few poll periods first, so its start
/// position (the end of the file, or 0 when there is none) is taken before
/// the fixture moves.
async fn spawn_tail(ring: Arc<LogRing>, path: PathBuf) -> tokio::task::JoinHandle<()> {
    let task = tokio::spawn(tail_file(ring, path, SRC.to_string(), Duration::from_millis(10), None));
    tokio::time::sleep(Duration::from_millis(120)).await;
    task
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

/// A file that does not exist yet is waited for: the first size probe that
/// fails is not an exit, and the file that lands later is followed from
/// then on (logbuf.py 145-147, 168-170 - a fresh file is read from 0, its
/// pre-existing head included, as in the Python).
#[tokio::test(flavor = "multi_thread")]
async fn logs_tm6_tail_waits_for_a_missing_file() {
    let path = fixture("missing");
    let (ring, ring_task) = LogRing::new();
    tokio::spawn(ring_task.run());
    let task = spawn_tail(ring.clone(), path.clone()).await;
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert!(msgs(&ring).await.is_empty(), "nothing to read yet");
    append(&path, b"late one\nlate two\n");
    wait_for(&ring, "late one").await;
    wait_for(&ring, "late two").await;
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
    let skip: Arc<dyn Fn(&str) -> bool + Send + Sync> = Arc::new(|line: &str| line.contains("SECRET"));
    let task = tokio::spawn(tail_file(
        ring.clone(),
        path.clone(),
        SRC.to_string(),
        Duration::from_millis(10),
        Some(skip),
    ));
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
    // The file does not exist yet, so the tail's start position is 0 and the
    // whole append is read from the front.
    let tail = tokio::spawn(tail_file(
        ring.clone(),
        path.clone(),
        SRC.to_string(),
        Duration::from_millis(10),
        None,
    ));
    tokio::time::sleep(Duration::from_millis(50)).await;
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
