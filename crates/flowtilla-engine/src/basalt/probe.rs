//! Probes that ask the Basalt engine binary about itself before a model
//! starts, every one a synchronous `std::process` run with a timeout (no
//! async): the long flags the binary accepts (`serve/config.py:36-47`
//! `engine_flags_of`, `serve/config.py:436-443` `check_engine_flags`) and its
//! own plan for a model's gpu settings (`serve/engine/vision.py:48-69`
//! `model_plan`, `:72-79` `flag_refused`, beside `:741-747` `gpu_text`,
//! `:750` `GPU_MODES` and `:752-780` `check_gpu`).
//!
//! Every run follows the Python's `subprocess.run`: stdin null, stdout and
//! stderr captured in full and read on their own threads so a full pipe
//! cannot deadlock, output decoded with replacements (the Python's
//! `errors="replace"`). A binary that cannot be started (`OSError`) and one
//! killed at its timeout (`subprocess.TimeoutExpired`, after the Python has
//! killed and waited for it) answer as the same run that never happened.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::fmt::{self, Display, Formatter};
use std::io::Read;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde_json::{Map, Value};

/// config.py:41 — `subprocess.run(..., timeout=30)` of `engine_flags_of`.
pub const LIST_FLAGS_TIMEOUT: Duration = Duration::from_secs(30);
/// vision.py:57 and :76 — `subprocess.run(..., timeout=60)` of `model_plan`
/// and `flag_refused`.
pub const GPU_PLAN_TIMEOUT: Duration = Duration::from_secs(60);

/// The gpu-modes the server's `check_gpu` accepts
/// (`serve/engine/vision.py:750` `GPU_MODES`); what the cards do with one is
/// the engine's `--gpu-plan`.
const GPU_MODES: [&str; 4] = ["peer", "split", "tensor", "pool"];

/// config.py:46's `ValueError`: a binary that runs but does not list its
/// flags predates the `--list-flags` option.
#[derive(Debug)]
pub enum ProbeError {
    /// The engine binary as it was given.
    NoFlagList { engine_bin: String },
}

impl Display for ProbeError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoFlagList { engine_bin } => write!(
                f,
                "{engine_bin} does not list its flags (--list-flags): rebuild the engine"
            ),
        }
    }
}

impl std::error::Error for ProbeError {}

/// A gpu setting as the engine reads it (`serve/engine/vision.py:741-747`
/// `gpu_text`): `""` for `None`, else the text trimmed.
#[must_use]
pub fn gpu_text(value: Option<&str>) -> String {
    value.map_or_else(String::new, |text| text.trim().to_string())
}

/// `gpu_text` for a list setting (`serve/engine/vision.py:745-746`): each
/// item trimmed, joined with `","`.
#[must_use]
pub fn gpu_text_list<T: Display>(items: &[T]) -> String {
    items
        .iter()
        .map(|item| item.to_string().trim().to_string())
        .collect::<Vec<String>>()
        .join(",")
}

/// The three gpu settings read as settings
/// (`serve/engine/vision.py:752-780` `check_gpu`); what needs the cards
/// (`all`) or the model is left to the engine's `--gpu-plan`.
///
/// # Errors
/// The Python `ValueError` text, word for word, for the first setting that
/// does not read.
pub fn check_gpu(gpu: &str, mode: &str, share: &str) -> Result<(), String> {
    let text = gpu_text(Some(gpu));
    let mode_text = gpu_text(Some(mode));
    let share_text = gpu_text(Some(share));
    let mut cards: Option<usize> = None;
    if text.is_empty() {
        cards = Some(1);
    } else if text != "all" {
        let items: Vec<&str> = text.split(',').map(str::trim).collect();
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let distinct = items
            .iter()
            .all(|item| is_digits(item) && seen.insert(card_number(item)));
        if !distinct {
            return Err(format!(
                "gpu \"{text}\": expected a card number like 0, a list like 0,1 (the \
                 first is the main card), or all; see docs/configuration/gpus.md"
            ));
        }
        cards = Some(items.len());
    }
    if !mode_text.is_empty() && !GPU_MODES.contains(&mode_text.as_str()) {
        return Err(format!(
            "gpu-mode \"{mode_text}\": expected peer, split, tensor or pool; see \
             docs/configuration/gpus.md"
        ));
    }
    let shown = if text.is_empty() { "0" } else { &text };
    if cards.is_some_and(|count| count > 1) && mode_text.is_empty() {
        return Err(format!(
            "gpu {text} names {} cards: set gpu-mode to peer, split or tensor; see \
             docs/configuration/gpus.md",
            cards.unwrap_or(1)
        ));
    }
    if cards == Some(1) && !mode_text.is_empty() {
        return Err(format!(
            "gpu-mode {mode_text}: gpu names one card (gpu \"{shown}\"); a mode needs two or more"
        ));
    }
    if cards == Some(1) && !share_text.is_empty() {
        return Err(format!(
            "gpu-share: gpu names one card (gpu \"{shown}\"); shares need two or more"
        ));
    }
    if mode_text == "pool" && !share_text.is_empty() {
        return Err("gpu-share is unavailable with gpu-mode pool: each GPU runs a full replica".to_string());
    }
    if !share_text.is_empty() {
        let numbers: Option<Vec<f64>> = share_text
            .split(',')
            .map(str::trim)
            .map(|part| part.parse::<f64>().ok())
            .collect();
        let ok = numbers.as_ref().is_some_and(|nums| {
            !nums.is_empty()
                && nums.iter().all(|n| *n > 0.0 && n.is_finite())
                && cards.is_none_or(|count| nums.len() == count)
        });
        if !ok {
            let count = cards.map_or(String::new(), |count| format!(" ({count} cards)"));
            return Err(format!(
                "gpu-share \"{share_text}\": expected one positive number per card of \
                 gpu{count}, like 3,1"
            ));
        }
    }
    Ok(())
}

/// Python's `str.isdigit()` on a setting word: some digits, nothing else.
fn is_digits(word: &str) -> bool {
    !word.is_empty() && word.chars().all(|c| c.is_ascii_digit())
}

/// A card word as the number it is (Python `int(x)` in the duplicate test of
/// `vision.py:762`): `"00"` and `"0"` are one card.
fn card_number(word: &str) -> String {
    let digits = word.trim_start_matches('0');
    if digits.is_empty() {
        "0".to_string()
    } else {
        digits.to_string()
    }
}

/// Python's truthiness of a JSON value (`if plan.get("error")` of
/// `vision.py:65`).
fn json_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(truth) => *truth,
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

/// The message a JSON value makes as the Python's `ValueError(plan["error"])`:
/// a string as itself, anything else as its JSON text.
fn json_text(value: &Value) -> String {
    match value.as_str() {
        Some(text) => text.to_string(),
        None => value.to_string(),
    }
}

/// Python's `str.splitlines()`: lines may end in `\n`, `\r\n` or a lone `\r`,
/// and a trailing break adds no line (`vision.py:60` and `:62`).
fn py_lines(text: &str) -> Vec<&str> {
    let mut lines: Vec<&str> = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(at) = rest.find(['\n', '\r']) {
            lines.push(&rest[..at]);
            let step = if rest[at..].starts_with("\r\n") { 2 } else { 1 };
            rest = &rest[at + step..];
        } else {
            lines.push(rest);
            rest = "";
        }
    }
    lines
}

/// One engine run: `ran` false is the Python's `except (OSError,
/// subprocess.SubprocessError)` (`config.py:42-43`, `vision.py:58-59`,
/// `vision.py:77-78`) — the binary could not be started or was killed at its
/// timeout.
struct Run {
    ran: bool,
    code: i32,
    stdout: String,
    stderr: String,
}

/// A pipe to its last byte: a closed or unreadable pipe is an empty output,
/// decoded with replacements like the Python's `errors="replace"`.
fn read_all(mut pipe: impl Read) -> String {
    let mut bytes: Vec<u8> = Vec::new();
    let _ = pipe.read_to_end(&mut bytes);
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The one run that never happened: the Python's `except (OSError,
/// subprocess.SubprocessError)` (`config.py:42-43`, `vision.py:58-59`,
/// `vision.py:77-78`) — the binary could not be started, was killed at its
/// timeout, or was killed by a signal.
fn not_run() -> Run {
    Run {
        ran: false,
        code: -1,
        stdout: String::new(),
        stderr: String::new(),
    }
}

/// The exit code as the Python's `returncode` names it (`vision.py:68`): the
/// number the child exited with, or minus the signal that killed it — a
/// child died of `SIGSEGV` reports `(exit code -11)`, not `-1`.
fn exit_code(done: std::process::ExitStatus) -> i32 {
    done.code()
        .unwrap_or_else(|| done.signal().map_or(-1, |signal| -signal))
}

/// One reader thread's answer, waited for only until the run's own deadline:
/// a `join` would wait for the thread itself, which a grandchild that
/// inherited the pipe can hold open (and the thread blocked) for as long as
/// it lives. `None` when the deadline passes first — that run reads as the
/// Python's `TimeoutExpired`.
fn recv_pipe(pipe: &mpsc::Receiver<String>, deadline: Instant) -> Option<String> {
    pipe.recv_timeout(deadline.saturating_duration_since(Instant::now()))
        .ok()
}

/// SIGKILL the child's whole process group, then reap the child. The
/// group signal (not `Child::kill` alone) is what ends a non-exec
/// wrapper's children, which inherit the group; [`crate::process::signal::to_group`]
/// treats an already-gone group as Ok and refuses unsafe targets, and
/// `wait` runs whether or not the signal reached anyone, so a reaped
/// child answers with an ignored error there. When the group dies the
/// inherited pipes close and the reader threads end without a join.
fn kill_group_and_wait(child: &mut std::process::Child) {
    let _ = crate::process::signal::to_group(child.id(), rustix::process::Signal::KILL);
    let _ = child.wait();
}

/// One synchronous run of the engine binary, the shared body of all three
/// probes: stdin null, stdout and stderr read on their own threads so a full
/// pipe cannot deadlock, and on a timeout the child killed and reaped — its
/// output then discarded, as the Python discards its pipes on a
/// `TimeoutExpired`.
///
/// The two readers report over channels, and after the child exits their
/// answers are waited for only until the same deadline the child had: an
/// output left open by a child's own grandchild must not hold the probe past
/// its deadline, and such a run reads as timed out (`ran: false`). The child
/// runs in its own process group, so a timeout signals the whole group (a
/// non-exec wrapper's children included) before waiting for the child: the
/// inherited pipes then close and the detached readers end on their own, so
/// no thread is ever `join`ed while it may still be blocked.
fn run_engine(argv: &[&OsStr], timeout: Duration) -> Run {
    let spawned = Command::new(argv[0])
        .args(&argv[1..])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0)
        .spawn();
    let Ok(mut child) = spawned else {
        return not_run();
    };
    let out = child.stdout.take();
    let err = child.stderr.take();
    let (out_send, out_got) = mpsc::channel();
    let (err_send, err_got) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = out_send.send(out.map_or_else(String::new, read_all));
    });
    std::thread::spawn(move || {
        let _ = err_send.send(err.map_or_else(String::new, read_all));
    });
    let deadline = Instant::now() + timeout;
    let done = loop {
        match child.try_wait() {
            Ok(Some(done)) => break done,
            Ok(None) => {
                if Instant::now() >= deadline {
                    kill_group_and_wait(&mut child);
                    return not_run();
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(_) => {
                kill_group_and_wait(&mut child);
                return not_run();
            }
        }
    };
    let Some(stdout) = recv_pipe(&out_got, deadline) else {
        kill_group_and_wait(&mut child);
        return not_run();
    };
    let Some(stderr) = recv_pipe(&err_got, deadline) else {
        kill_group_and_wait(&mut child);
        return not_run();
    };
    Run {
        ran: true,
        code: exit_code(done),
        stdout,
        stderr,
    }
}

/// Name the first flag (a word starting with `--`) the engine rejects
/// (`serve/config.py:436-443` `check_engine_flags`); value words are not
/// names, and nothing is checked when the binary is unreadable (`known`
/// `None`).
///
/// # Errors
/// The Python `ValueError` text, word for word, for the first gpu setting or
/// the first unknown engine flag.
pub fn check_engine_flags(words: &[String], known: Option<&BTreeSet<String>>, place: &str) -> Result<(), String> {
    for word in words {
        if matches!(word.as_str(), "--gpu" | "--gpu-mode" | "--gpu-share") {
            let name = &word[2..];
            return Err(format!(
                "{place}: {name} is a server setting ({word}, or \"{name}\" in a model entry)"
            ));
        }
        if let Some(known) = known {
            if word.starts_with("--") && !known.contains(word) {
                return Err(format!("{place}: {word} is not an engine flag"));
            }
        }
    }
    Ok(())
}

/// The long flags the engine binary accepts, as it lists them itself
/// (`serve/config.py:36-47` `engine_flags_of`, the `--list-flags` run that
/// touches no GPU); `Ok(None)` when the binary cannot be run or times out.
///
/// # Errors
/// [`ProbeError::NoFlagList`] for a binary that runs but lists no flags or
/// exits non-zero (config.py:45-46): it predates the option.
pub fn engine_flags_of(engine_bin: &Path, timeout: Duration) -> Result<Option<BTreeSet<String>>, ProbeError> {
    let run = run_engine(&[engine_bin.as_os_str(), OsStr::new("--list-flags")], timeout);
    if !run.ran {
        return Ok(None);
    }
    let flags: BTreeSet<String> = run
        .stdout
        .split_whitespace()
        .filter(|word| word.starts_with("--"))
        .map(str::to_string)
        .collect();
    if run.code != 0 || flags.is_empty() {
        return Err(ProbeError::NoFlagList {
            engine_bin: engine_bin.to_string_lossy().into_owned(),
        });
    }
    Ok(Some(flags))
}

/// The engine's own choice for the gpu settings of a model with its flags
/// (`serve/engine/vision.py:48-69` `model_plan`, the `--gpu-plan` run): the
/// plan is the JSON object on stdout's last line, the engine having parsed
/// the flags by the model's own rules and loaded nothing.
///
/// # Errors
/// The Python `ValueError` text: `"could not check"` when the binary cannot
/// be run or times out, the plan's own `"error"` when it has one, else the
/// errors of stderr joined with `"; "` or the exit-code text.
pub fn model_plan(
    engine_bin: &Path,
    model_path: &str,
    gpu: &str,
    words: &[String],
    mode: &str,
    share: &str,
    timeout: Duration,
) -> Result<Map<String, Value>, String> {
    let bin = engine_bin.to_string_lossy().into_owned();
    let text = gpu_text(Some(gpu));
    let mode_text = gpu_text(Some(mode));
    let share_text = gpu_text(Some(share));
    let mut argv: Vec<&OsStr> = vec![engine_bin.as_os_str(), OsStr::new("--model"), OsStr::new(model_path)];
    argv.extend(words.iter().map(OsStr::new));
    argv.push(OsStr::new("--gpu-plan"));
    for (flag, value) in [
        ("--gpu", &text),
        ("--gpu-mode", &mode_text),
        ("--gpu-share", &share_text),
    ] {
        if !value.is_empty() {
            argv.push(OsStr::new(flag));
            argv.push(OsStr::new(value.as_str()));
        }
    }
    let run = run_engine(&argv, timeout);
    if !run.ran {
        return Err(format!("{bin} could not check this model's flags"));
    }
    let errors: Vec<&str> = py_lines(&run.stderr)
        .iter()
        .filter_map(|line| line.split_once("error: "))
        .map(|(_, rest)| rest.trim())
        .collect();
    let plan: Map<String, Value> = py_lines(run.stdout.trim())
        .last()
        .and_then(|line| serde_json::from_str::<Value>(line).ok())
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default();
    if let Some(error) = plan.get("error").filter(|value| json_truthy(value)) {
        return Err(json_text(error));
    }
    if run.code != 0 || plan.is_empty() {
        let joined = errors.join("; ");
        return Err(if joined.is_empty() {
            format!("{bin} could not check this model's flags (exit code {})", run.code)
        } else {
            joined
        });
    }
    Ok(plan)
}

/// Whether the engine refuses the flag: stderr says
/// `unknown argument: <group[0]>` (`serve/engine/vision.py:72-79`
/// `flag_refused`, `group` being the flag and its values); false when the
/// binary cannot be run or times out.
#[must_use]
pub fn flag_refused(engine_bin: &Path, model_path: &str, group: &[String], timeout: Duration) -> bool {
    let mut argv: Vec<&OsStr> = vec![engine_bin.as_os_str(), OsStr::new("--model"), OsStr::new(model_path)];
    argv.extend(group.iter().map(OsStr::new));
    argv.push(OsStr::new("--gpu-plan"));
    let run = run_engine(&argv, timeout);
    if !run.ran {
        return false;
    }
    group
        .first()
        .is_some_and(|first| run.stderr.contains(&format!("unknown argument: {first}")))
}
