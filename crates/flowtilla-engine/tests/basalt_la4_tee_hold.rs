//! The `--hold-bdone` join of `tests/basalt_la4/tee_engine.py`: a `BDONE` the gate holds when
//! the child exits must still reach the wrapper's `stdout`. `main` joins the forwarder thread
//! (35 s at most, past the 30 s give-up) after `child.wait()`; without the join Python kills
//! the daemon thread at `main`'s return, and the child's last line dies with it.
//!
//! The run: ONE batched `BGEN` (`conformance/fake-engine/fake_batch.py` 162-261: a slot run
//! answers one `T` inline, goes `active`, and each empty poll runs one `window` - the window
//! whose token is the end id 257 makes the `BDONE` of 129). The test reads the wrapper's
//! `stdout` to the `BT` line whose last token is 257: the child writes its `BDONE` right after
//! that line, so the `QUIT` sent once the line is seen ends the child WHILE the wrapper holds
//! the `BDONE` (the gate file exists). The gate opens 300 ms later; the joined forwarder lets
//! the held line travel before the wrapper leaves. Without the join the wrapper exits at once
//! and the line never arrives.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// The bound of the wrapper's `stdout` read: past the run's ~0.1 s of work and the 300 ms gate
/// delay.
const READ: Duration = Duration::from_secs(10);

/// A scratch dir of this test under `logs/tmp/` (no `/tmp`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_tee_hold")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The wrapper under test (the shape `tests/data/le1b_r2/fixture.rs`'s `tee_bin` names).
fn tee_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/tee_engine.py")
        .display()
        .to_string()
}

/// One batched run of slot 0: `max_new` 16 keeps the run `length` past its first token, so the
/// fake's windows carry it to the end id 257 (`fake_batch.py` 106-131, 231-261) and it ends on
/// `BDONE 0 10 stop 1.0`. The words are the batched fake's (`--max-running 2`, `--ready`), as
/// `tests/data/le1b_r2/rendered_ids.rs` names them.
const RUN: &str = "BGEN 0 16 120,121";

/// The child exits while its `BDONE` is held: the line must still arrive, because `main` joins
/// the forwarder before it leaves.
#[test]
fn a_bdone_held_when_the_child_exits_still_arrives() {
    let dir = scratch("held-bdone-arrives");
    let gate = dir.join("hold-bdone");
    std::fs::File::create(&gate).expect("the gate file EXISTS before the wrapper starts");
    let rec = dir.join("rec.bin");
    let mut child = Command::new("python3")
        .arg(tee_bin())
        .arg("--record")
        .arg(&rec)
        .arg("--hold-bdone")
        .arg(&gate)
        .args(["--max-running", "2", "--ready", "512"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("the wrapper spawns");
    let mut stdin = child.stdin.take().expect("the wrapper took a stdin pipe");
    let stdout = child.stdout.take().expect("the wrapper took a stdout pipe");
    let (tx, rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let line = line.expect("the wrapper's stdout is UTF-8");
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    stdin
        .write_all(RUN.as_bytes())
        .expect("the run's line reaches the wrapper");
    stdin.write_all(b"\n").expect("the run's line ends");
    stdin.flush().expect("the run's line is flushed");

    // The window whose last token is the end id: the child's `BDONE` follows it unconditionally,
    // so the `QUIT` sent from here ends the child with the `BDONE` already written - and held.
    let deadline = Instant::now() + READ;
    let mut out = Vec::new();
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        match rx.recv_timeout(left) {
            Ok(line) => {
                let last_window = line.starts_with("BT ") && line.ends_with(" 257");
                out.push(line);
                if last_window {
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                panic!("the run never reached its last window within {READ:?}")
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                panic!("the wrapper died before the run's last window (bound {READ:?})")
            }
        }
    }
    stdin.write_all(b"QUIT\n").expect("QUIT reaches the wrapper");
    stdin.flush().expect("QUIT is flushed");
    drop(stdin);
    std::thread::sleep(Duration::from_millis(300));
    std::fs::remove_file(&gate).expect("the gate opens 300 ms after the child exited");

    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        match rx.recv_timeout(left) {
            Ok(line) => out.push(line),
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                panic!("the wrapper's stdout never reached EOF within {READ:?}")
            }
        }
    }
    let status = child.wait().expect("the wrapper is waited");
    assert!(status.success(), "the wrapper exited with {status}");
    assert!(
        out.iter().any(|line| line.starts_with("BDONE ")),
        "the held BDONE still arrived; the wrapper's stdout was:\n{}",
        out.join("\n")
    );
}
