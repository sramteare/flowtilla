//! Step 3b (integrator requirement): the `fake_ext.py` wrapper must change NOTHING of the
//! verbatim fake's stdout but the two lines it means to (`--late-bdone` moves the first
//! `BDONE`, a one-slot `--fit` republishes it on the `INFO` line). The stdin is the real
//! `--record` files of `plain-hang-up` (batched) and `solo-stop-once` (solo) under
//! `logs/tmp/basalt_le1b_passes/`, fed in three beats as the Rust engine sent it - one
//! single write would answer `PROMPT` before `READY` and take the `BSTOP`s out of the
//! queue before the `BGEN`, racing between the two runs. The expected output is the
//! verbatim fake's OWN output for the same words and the same stdin, never a value
//! hard-coded from the wrapper.

use std::io::BufRead;
use std::io::BufReader;
use std::io::Read;
use std::io::Write;
use std::path::PathBuf;
use std::process::Child;
use std::process::ChildStdin;
use std::process::Command;
use std::process::Stdio;
use std::sync::mpsc::Receiver;
use std::sync::mpsc::RecvTimeoutError;
use std::time::Duration;
use std::time::Instant;

/// The head of both recordings, fed beat by beat as the Rust engine sent it: each beat is
/// (the bytes, the answer line it waits for). One single write would answer `PROMPT` before
/// `READY` and consume `BSTOP`/`PFREE`/`QUIT` from the queue before the slot ever got a
/// window - the recorded runs sent them seconds apart.
const HEAD_BEATS: &[(&str, &str)] = &[("STATS\n", "READY "), ("PROMPTI 97,98,99\n", "PROMPT 1 3")];

/// `plain-hang-up` (`logs/tmp/basalt_le1b_passes/plain-hang-up/stdin.bin`) after the head:
/// one `BGEN 0 8 #1` answered `BADM`, the slot `BSTOP`ped (its `BDONE` the slot stream's
/// end), then `PFREE 1` and `QUIT` end the run.
const BATCHED_BEATS: &[(&str, &str)] = &[
    ("PMATCH 1\nBGEN 0 8 #1\n", "BADM 0 1"),
    ("BSTOP 0\nBSTOP 0\n", "BDONE "),
];
const BATCHED_LAST: &str = "PFREE 1\nQUIT\n";

/// `solo-stop-once` (`logs/tmp/basalt_le1b_passes/solo-stop-once/stdin.bin`) after the head:
/// one `GEN 8 #1`, `STOP`, `PFREE 1`, `QUIT` - the solo run answers no slot lines, so the
/// head's two beats and this last beat are the whole feed.
const SOLO_LAST: &str = "PMATCH 1\nGEN 8 #1\nSTOP\nPFREE 1\nQUIT\n";

/// The batched words as `plain-hang-up` ran them, minus `--late-bdone`: no test option.
const BATCHED_WORDS: &[&str] = &["--max-running", "2", "--continuous"];

/// The solo words as `solo-stop-once` ran them.
const SOLO_WORDS: &[&str] = &["--max-running", "2"];

/// The batched words WITH both test options: the first `BDONE` held 1 s, one slot published.
const LATE_FIT_WORDS: &[&str] = &["--max-running", "2", "--continuous", "--late-bdone", "1", "--fit", "1"];

/// The bound of every wait of `run`.
const BOUND: Duration = Duration::from_secs(20);

/// The verbatim fake under `conformance/`, and the wrapper next to this test - the two
/// programs the same words and the same stdin are run through.
fn fake_path(file: &str) -> PathBuf {
    let dir = if file == "fake_ext.py" {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/basalt_le1b_passes")
    } else {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../conformance/fake-engine")
    };
    dir.join(file)
}

/// Wait for the child to end under [`BOUND`]: a fake that hangs fails, it does not stall.
fn wait_bounded(child: &mut Child) -> std::process::ExitStatus {
    let deadline = Instant::now() + BOUND;
    loop {
        match child.try_wait().expect("try_wait answers") {
            Some(status) => return status,
            None if Instant::now() >= deadline => panic!("the fake did not end within 20 s"),
            None => std::thread::sleep(Duration::from_millis(25)),
        }
    }
}

/// The next line of the pump under [`BOUND`]: every awaited line is bounded.
fn next_line(rx: &Receiver<String>) -> String {
    match rx.recv_timeout(BOUND) {
        Ok(line) => line,
        Err(RecvTimeoutError::Disconnected) => panic!("the fake's stdout ended before the expected line"),
        Err(RecvTimeoutError::Timeout) => panic!("no line within 20 s"),
    }
}

/// Write one beat and read on until a line starts with `until` (it joins `lines` too).
fn beat_line(stdin: &mut ChildStdin, rx: &Receiver<String>, lines: &mut Vec<String>, beat: &str, until: &str) {
    stdin.write_all(beat.as_bytes()).expect("the beat goes in");
    stdin.flush().expect("the beat flushes");
    loop {
        let line = next_line(rx);
        let done = line.starts_with(until);
        lines.push(line);
        if done {
            return;
        }
    }
}

/// `python3 <file> <words>` with the recorded stdin fed beat by beat ([`HEAD_BEATS`] then
/// `tail`, then `last` with no expectation): its stdout's lines.
fn run(file: &str, words: &[&str], tail: &[(&str, &str)], last: &str) -> Vec<String> {
    let mut child = Command::new("python3")
        .arg(fake_path(file))
        .args(words)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("python3 spawns the fake");
    let mut stdin = child.stdin.take().expect("a stdin pipe");
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    let mut pump = BufReader::new(child.stdout.take().expect("a stdout pipe"));
    std::thread::spawn(move || loop {
        let mut line = String::new();
        match pump.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                let line = line.trim_end_matches('\n').to_string();
                if tx.send(line).is_err() {
                    break;
                }
            }
        }
    });
    let mut lines: Vec<String> = Vec::new();
    for (beat, until) in HEAD_BEATS.iter().chain(tail.iter()) {
        beat_line(&mut stdin, &rx, &mut lines, beat, until);
    }
    stdin.write_all(last.as_bytes()).expect("the last beat goes in");
    stdin.flush().expect("the last beat flushes");
    drop(stdin); // the fake's QUIT, and the stdin EOF behind it, end it
    loop {
        match rx.recv_timeout(BOUND) {
            Ok(line) => lines.push(line),
            Err(RecvTimeoutError::Disconnected) => break,
            Err(RecvTimeoutError::Timeout) => panic!("the fake stayed silent for 20 s after QUIT"),
        }
    }
    let status = wait_bounded(&mut child);
    let mut err = String::new();
    child
        .stderr
        .as_mut()
        .expect("a stderr pipe")
        .read_to_string(&mut err)
        .expect("stderr reads");
    assert!(status.success(), "{file} ended on {status}: {err}");
    assert!(err.is_empty(), "{file} wrote to stderr: {err}");
    lines
}

/// The one `INFO ` line of a fake's stdout.
fn info_line(lines: &[String]) -> String {
    let mut infos = lines.iter().filter(|line| line.starts_with("INFO "));
    let one = infos.next().expect("the fake answers exactly one INFO line");
    assert!(infos.next().is_none(), "the fake answers exactly one INFO line");
    one.clone()
}

/// The lines that are not a `BDONE`, in their order.
fn not_bdone(lines: &[String]) -> Vec<String> {
    lines
        .iter()
        .filter(|line| !line.starts_with("BDONE "))
        .cloned()
        .collect()
}

/// The batched script on the plain words: the wrapper's stdout EQUALS the verbatim fake's,
/// line list for line list.
#[test]
fn the_wrapper_passes_the_batched_run_through_unchanged() {
    let plain = run("fake_batch.py", BATCHED_WORDS, BATCHED_BEATS, BATCHED_LAST);
    let wrapped = run("fake_ext.py", BATCHED_WORDS, BATCHED_BEATS, BATCHED_LAST);
    assert!(
        plain.iter().any(|line| line.starts_with("BDONE ")),
        "the recording's BSTOPs end the slot: the fake's own output holds a BDONE"
    );
    assert_eq!(
        plain, wrapped,
        "without --late-bdone and without a one-slot --fit the wrapper changes no line"
    );
}

/// The solo script on the plain words: the same equality on the solo shape (`GEN`/`DONE`).
#[test]
fn the_wrapper_passes_the_solo_run_through_unchanged() {
    let plain = run("fake_batch.py", SOLO_WORDS, &[], SOLO_LAST);
    let wrapped = run("fake_ext.py", SOLO_WORDS, &[], SOLO_LAST);
    assert_eq!(plain, wrapped, "the solo script passes through untouched too");
}

/// Both test options on the batched script: (i) the `INFO` lines are equal once the wrapper's
/// ` batch_slots=1` is removed, (ii) the two outputs hold the SAME multiset of lines and every
/// non-`BDONE` line keeps its order - the held `BDONE` is all that moved.
#[test]
fn the_wrapper_changes_only_the_info_line_and_the_late_bdone_place() {
    let plain = run("fake_batch.py", LATE_FIT_WORDS, BATCHED_BEATS, BATCHED_LAST);
    let wrapped = run("fake_ext.py", LATE_FIT_WORDS, BATCHED_BEATS, BATCHED_LAST);
    assert_ne!(
        info_line(&plain),
        info_line(&wrapped),
        "the one-slot INFO differs - else comparison (i) pins nothing"
    );
    assert_eq!(
        info_line(&plain),
        info_line(&wrapped).replacen(" batch_slots=1", "", 1),
        "comparison (i): the INFO lines are equal with ' batch_slots=1' removed"
    );
    let stripped: Vec<String> = wrapped
        .iter()
        .map(|line| line.replacen(" batch_slots=1", "", 1))
        .collect();
    let mut multiset_plain = plain.clone();
    let mut multiset_wrapped = stripped.clone();
    multiset_plain.sort();
    multiset_wrapped.sort();
    assert_eq!(
        multiset_plain, multiset_wrapped,
        "comparison (ii): the same multiset of lines, the late BDONE moved"
    );
    assert_eq!(
        not_bdone(&plain),
        not_bdone(&stripped),
        "comparison (ii): every non-BDONE line keeps its order"
    );
}
