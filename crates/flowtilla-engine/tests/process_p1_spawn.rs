//! The spawn half of the process supervisor (plan §6 P1): a new process
//! group, the parent-death-signal argv, `CUDA_VISIBLE_DEVICES` from the
//! cards in CUDA order, the caller's env, stdout+stderr to the per-replica
//! log file - all against the scripted shell children under
//! `tests/process_p1/`, never a real engine.
//!
//! Python: `ProcessEngine.__init__` (`serve/engine/process.py` L297-366)
//! and `lifeline.popen`/`_child_setup` (`serve/engine/lifeline.py` L71-82,
//! L126-134), cited per test.

// A test may expect: the children it starts are its own scripted shells,
// and a child that will not start is a bug in the test, not a case to
// answer for.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::io;
use std::os::fd::OwnedFd;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustix::process::Signal;

use flowtilla_engine::process::signal;
use flowtilla_engine::process::spawn::{
    pdeathsig_argv, pdeathsig_argv_with, setpriv_available, setpriv_path, spawn, start_argv, start_argv_with,
    SpawnRequest, NO_PDEATHSIG_WARNING,
};
use flowtilla_engine::process::stop::{stop, StopBounds, StopOutcome};
use flowtilla_engine::process::tree::{identity, parse_identity, read_tree, Member};

/// The scratch root: `logs/tmp/process_p1` (the task rule: no /tmp, no
/// /dev/null; `logs/` is git-ignored).
fn scratch_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/process_p1")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The absolute path of a test child script under `tests/process_p1/`.
/// Tests start ONLY these scripts, never a real engine (plan §6 P1).
fn script(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/process_p1")
        .join(name)
}

/// The process group of `pid`, from `/proc/<pid>/stat`: after the pid and
/// the comm (which may hold spaces and parentheses, so the last `)`
/// anchors) come the state, the ppid and the process group id.
fn process_group(pid: u32) -> Option<u32> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let close = stat.rfind(')')?;
    let mut fields = stat[close + 1..].split_whitespace();
    fields.next()?;
    fields.next()?;
    fields.next()?.parse().ok()
}

/// The child runs in a group of its own (`CommandExt::process_group(0)`,
/// `docs/design.md` §5.1 "Process guard": a terminal Ctrl+C reaches the
/// server only), its pid is the group's id, and the log holds what the
/// spawn handed it.
#[test]
fn the_child_runs_in_its_own_process_group_with_its_log() {
    let dir = scratch_dir("spawn_group");
    let mut req = SpawnRequest::new(
        vec![script("echo_env.sh").to_string_lossy().into_owned()],
        dir.join("logs"),
        "replica-0",
    );
    req.cuda_order = vec![3, 1];
    let mut child = spawn(&req).expect("the scripted child spawns");
    let pid = child.pid();

    // The new process group: the child's group id is its own pid
    // (lifeline.py L74: `os.setpgid(0, 0)`).
    assert_eq!(
        process_group(pid),
        Some(pid),
        "the child must run in a process group of its own"
    );

    let status = child
        .wait_bounded(Duration::from_secs(10))
        .expect("the wait is bounded")
        .expect("the scripted child exits on its own");
    assert!(status.success(), "the scripted child exits 0");

    // The log file under the caller-given dir (plan §6 P1).
    let log = fs::read_to_string(child.log_path()).expect("the log is readable");
    assert!(
        log.contains("CUDA_VISIBLE_DEVICES=3,1"),
        "the cards in CUDA order reach the child: {log}"
    );
    assert!(log.contains("ARGC=0"), "the argv reaches the child: {log}");

    // Every child a test starts is ended by the test: the final pid-tree
    // read holds the root and nothing else.
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// No cards: no `CUDA_VISIBLE_DEVICES` - the engine chooses
/// (`docs/design.md` §5.1: "when cards are chosen").
#[test]
fn the_cards_env_is_unset_without_cards() {
    let dir = scratch_dir("spawn_nocards");
    let req = SpawnRequest::new(
        vec![script("echo_env.sh").to_string_lossy().into_owned()],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the scripted child spawns");
    let pid = child.pid();
    child
        .wait_bounded(Duration::from_secs(10))
        .expect("the wait is bounded")
        .expect("the scripted child exits on its own");
    let log = fs::read_to_string(child.log_path()).expect("the log is readable");
    assert!(
        log.contains("CUDA_VISIBLE_DEVICES=<unset>"),
        "no cards means no CUDA_VISIBLE_DEVICES: {log}"
    );
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// The caller's env rides along, and `CUDA_VISIBLE_DEVICES` is the
/// supervisor's on top (plan §6 P1: "plus the caller's env").
#[test]
fn the_callers_env_rides_along() {
    let dir = scratch_dir("spawn_env");
    let mut req = SpawnRequest::new(
        vec![
            script("echo_env.sh").to_string_lossy().into_owned(),
            "alpha".to_string(),
        ],
        dir.join("logs"),
        "replica-0",
    );
    req.env = vec![("FLOWTILLA_TEST_WORD".to_string(), "yes".to_string())];
    req.cuda_order = vec![0];
    let mut child = spawn(&req).expect("the scripted child spawns");
    let pid = child.pid();
    child
        .wait_bounded(Duration::from_secs(10))
        .expect("the wait is bounded")
        .expect("the scripted child exits on its own");
    let log = fs::read_to_string(child.log_path()).expect("the log is readable");
    assert!(
        log.contains("WORD=yes"),
        "the caller's env word reaches the child: {log}"
    );
    assert!(log.contains("ARG1=alpha"), "the argv reaches the child: {log}");
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// stdout and stderr both land in the per-replica log file (plan §6 P1:
/// "stdout+stderr to a per-replica log file under a caller-given dir";
/// Python: the log is the child's stdout and stderr home, `process.py`
/// L352-354).
#[test]
fn stdout_and_stderr_both_land_in_the_log() {
    let dir = scratch_dir("spawn_streams");
    let req = SpawnRequest::new(
        vec![script("both_streams.sh").to_string_lossy().into_owned()],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the scripted child spawns");
    let pid = child.pid();
    child
        .wait_bounded(Duration::from_secs(10))
        .expect("the wait is bounded")
        .expect("the scripted child exits on its own");
    let log = fs::read_to_string(child.log_path()).expect("the log is readable");
    assert!(log.contains("to stdout"), "stdout lands in the log: {log}");
    assert!(log.contains("to stderr"), "stderr lands in the log: {log}");
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// The parent-death-signal argv: `setpriv --pdeathsig TERM --` in front of
/// the launch (plan §6 P1), and the one warning of a start without it -
/// "never fail the start for it".
#[test]
fn the_pdeathsig_argv_is_built_and_its_missing_warning_is_one_line() {
    let argv = vec!["bin/basalt".to_string(), "--serve".to_string()];
    assert_eq!(
        pdeathsig_argv(&argv),
        vec![
            "setpriv".to_string(),
            "--pdeathsig".to_string(),
            "TERM".to_string(),
            "--".to_string(),
            "bin/basalt".to_string(),
            "--serve".to_string(),
        ],
        "the prefix goes in front, `--` ends setpriv's own options"
    );

    let (with, warnings) = start_argv(&argv, true);
    assert_eq!(with, pdeathsig_argv(&argv));
    assert!(warnings.is_empty(), "a present setpriv warns nothing");

    let (without, warnings) = start_argv(&argv, false);
    assert_eq!(without, argv, "without setpriv the argv runs as given");
    assert_eq!(warnings.len(), 1, "exactly one warning (plan §6 P1)");
    assert!(warnings[0].contains("setpriv"), "the warning names the tool");
    assert!(
        warnings[0] == NO_PDEATHSIG_WARNING,
        "the warning is the one the module states"
    );

    // This machine has util-linux (the repo's own checks run its `choom`),
    // so the spawn takes the prefix and carries no warning.
    assert!(
        setpriv_available(),
        "setpriv is on the PATH: util-linux ships it beside choom"
    );
}

/// The spawn carries the start's warnings to the caller: none when
/// `setpriv` is there (this machine), one when it is not.
#[test]
fn the_spawn_carries_the_start_warnings() {
    let dir = scratch_dir("spawn_warnings");
    let req = SpawnRequest::new(
        vec![script("echo_env.sh").to_string_lossy().into_owned()],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the scripted child spawns");
    let pid = child.pid();
    assert_eq!(
        child.warnings().is_empty(),
        setpriv_available(),
        "the warnings answer setpriv's presence"
    );
    child
        .wait_bounded(Duration::from_secs(10))
        .expect("the wait is bounded")
        .expect("the scripted child exits on its own");
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// An empty argv is a start error before anything runs (Python: the
/// `EngineStartError` of a program that could not be started,
/// `process.py` L357-365).
#[test]
fn an_empty_argv_fails_the_start() {
    let dir = scratch_dir("spawn_empty");
    let req = SpawnRequest::new(Vec::new(), dir.join("logs"), "replica-0");
    let err = spawn(&req).expect_err("an empty argv runs nothing");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
}

/// True when the process `pid` is gone: /proc has no entry for it, or its
/// entry says `Z`. A zombie is gone in every way a test cares about: it has
/// exited, so it holds no VRAM and runs no code, and its number only waits for
/// a reaper - and waiting for that reaper is a race with whoever inherits the
/// process (a worker the leader's exit `KILL`ed was seen gone from the process
/// table within one 20 ms poll of it). A read failure that is not "no such
/// process" is transient and proves nothing (review F2's rule).
fn gone(pid: u32) -> bool {
    match fs::read_to_string(format!("/proc/{pid}/stat")) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => true,
        Err(_) => false,
        Ok(stat) => state_of_stat(&stat) == Some('Z'),
    }
}

/// True when /proc holds no entry for `pid` at all: gone AND reaped. This is
/// the reading the snapshot's prune is judged against (review F3-1), because a
/// zombie is NOT gone for good - a refresh must keep it (review E1, E3) - so a
/// caller that waits for the reap must not accept one.
fn reaped(pid: u32) -> bool {
    !Path::new(&format!("/proc/{pid}")).exists()
}

/// Polls `cond` every 20 ms up to `bound`: every wait has a bound (plan
/// §7.5), and a test's waits are no exception.
fn wait_until(cond: impl Fn() -> bool, bound: Duration) -> bool {
    let deadline = Instant::now() + bound;
    loop {
        if cond() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The spawn anchor (review B2): `PR_SET_PDEATHSIG` is armed per *thread* and
/// fires when the thread that forked exits, not when the process does (`man
/// prctl`, `PR_SET_PDEATHSIG`). `spawn()` blocks, so an adapter reaches it
/// through `tokio::task::spawn_blocking`, whose pool threads retire after
/// about 10 s idle - the engine would get SIGTERM mid-load or mid-service,
/// apparently at random. The Python pins every start to one anchor thread
/// (`serve/engine/lifeline.py` L37-57); `docs/design.md` §5.1 "Process guard"
/// says the same of the Rust. This spawns from a thread that exits at once
/// and shows the child outlives it.
///
/// The thread waits for the child's ready marker before it exits: `setpriv`
/// arms the signal *before* it execs the program, so a marker written by the
/// program proves the signal is armed - a thread that exits straight after
/// `spawn()` can leave before `setpriv` has armed it, and the test would then
/// pass for the wrong reason.
#[test]
fn the_child_outlives_the_thread_that_spawned_it() {
    // Without `setpriv` no parent-death signal is armed at all and the test
    // would prove nothing; this machine has util-linux (the repo's own checks
    // run its `choom`), as `the_pdeathsig_argv_is_built_and_its_missing_warning_is_one_line`
    // already asserts.
    assert!(setpriv_available(), "setpriv is on the PATH: the anchor test needs it");

    let dir = scratch_dir("spawn_anchor");
    let ready = dir.join("ready");
    let req = SpawnRequest::new(
        vec![
            script("anchor_ready.sh").to_string_lossy().into_owned(),
            ready.to_string_lossy().into_owned(),
        ],
        dir.join("logs"),
        "replica-0",
    );
    let (sent, received) = std::sync::mpsc::channel();
    let spawner = std::thread::spawn(move || {
        let child = spawn(&req).expect("the scripted child spawns from a short-lived thread");
        let deadline = Instant::now() + Duration::from_secs(10);
        while !ready.exists() {
            assert!(
                Instant::now() < deadline,
                "the child never became ready, so the anchor test cannot tell"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        sent.send(child).expect("the handle reaches the test");
    });
    let mut child = received.recv().expect("the spawning thread answered");
    let pid = child.pid();
    // The thread that asked is gone: `join` answers once it has exited, and
    // with it the thread `PR_SET_PDEATHSIG` was armed on.
    spawner.join().expect("the spawning thread ran to the end");

    // The handle's own poll is the answer, not `/proc`: a child the
    // parent-death signal ended is a zombie until somebody reaps it, and a
    // zombie still has a /proc entry.
    let mut ended = false;
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        if child.reap().expect("the poll is bounded").is_some() {
            ended = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        !ended,
        "the engine must outlive the thread that spawned it: PR_SET_PDEATHSIG \
         follows the forking thread (man prctl), so a spawn off a short-lived \
         thread ends the engine with it - the spawn belongs on one thread that \
         lives as long as the process (review B2)"
    );

    let bounds = StopBounds {
        quit: None,
        term: Duration::from_secs(5),
        kill: Duration::from_secs(5),
    };
    let outcome = stop(&mut child, &bounds).expect("the stop ladder runs");
    assert!(
        matches!(outcome, StopOutcome::Exited { .. }),
        "TERM ends the child: {outcome:?}"
    );
    assert!(wait_until(|| gone(pid), Duration::from_secs(10)), "the child is gone");

    // Every child a test starts is ended by the test: the final pid-tree
    // read holds the root and nothing else.
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// A handle that is dropped without being stopped (review B7): an adapter's
/// `?` early return, a start that fails after the spawn such as a READY
/// timeout, a panic. Left alone, the child and its whole group keep the cards
/// while the router believes the replica is gone, and once it exits it is
/// unreaped. The Python's lifeline plus `close()` in a `finally` cover the
/// same paths; the handle's `Drop` ends the group and reaps.
#[test]
fn a_dropped_handle_ends_the_child_it_owns() {
    let dir = scratch_dir("spawn_drop");
    let req = SpawnRequest::new(
        vec![script("sleeper.sh").to_string_lossy().into_owned()],
        dir.join("logs"),
        "replica-0",
    );
    let child = spawn(&req).expect("the scripted child spawns");
    let pid = child.pid();
    assert!(
        wait_until(|| !gone(pid), Duration::from_secs(10)),
        "the child is up before it is dropped"
    );

    // Dropped, never stopped: no `stop`, no `reap`.
    drop(child);

    // `reaped`, not `gone`: this leader's reaper is the TEST PROCESS, through
    // the handle - no one else ever waits for it. A Drop that signalled but did
    // not reap would leave the pid a zombie for the whole life of the test
    // process, and `gone` (a zombie is gone: it runs nothing and holds no VRAM)
    // would read that zombie as the end - the exact leak this message names.
    assert!(
        wait_until(|| reaped(pid), Duration::from_secs(10)),
        "the handle's Drop ends the engine and reaps it, or the card stays held \
         and the pid stays a zombie (review B7)"
    );

    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// Review R4, the VRAM leak, in the shape only `Drop` can close: a handle whose
/// leader is already reaped is not done with.
///
/// The worker here leaves the leader's process group with `setsid`
/// (`fork_crash_setsid.sh`) - and that is why the script is not `fork_crash.sh`:
/// an in-group worker is ended at the leader's exit by the group `KILL` `reap`
/// sends before the reap (decision A, review E2-SNAP), so there such a worker
/// never reaches `Drop` at all - that case is
/// `a_leader_killed_from_outside_takes_its_unrecorded_worker_with_it` above
/// (and was this test's old shape, which then asserted the `KILL`ed worker was
/// still in /proc: a race with whoever inherits and reaps it). What outlives
/// the leader here is the worker OUTSIDE the group, which the exit `KILL` cannot
/// reach by design (review F1) - the member rung of `Drop` is the only thing
/// that ends it.
///
/// Once the leader is reaped the worker reparents - the tree cannot be read
/// again - so the snapshot is the only record of it. `Drop` used to answer
/// nothing once the leader was reaped, and the worker kept the card while the
/// router believed the replica was gone.
#[test]
fn a_dropped_handle_ends_the_workers_of_a_reaped_leader() {
    use flowtilla_engine::process::spawn::Stdin;
    use std::io::Write as _;

    let dir = scratch_dir("spawn_dropped_worker");
    let pid_file = dir.join("worker.pid");
    let ready = dir.join("worker.ready");
    let mut req = SpawnRequest::new(
        vec![
            script("fork_crash_setsid.sh").to_string_lossy().into_owned(),
            pid_file.to_string_lossy().into_owned(),
            ready.to_string_lossy().into_owned(),
        ],
        dir.join("logs"),
        "replica-0",
    );
    // The leader holds on `read _hold`: its release is the test's handshake,
    // not a timer a busier box could outrun.
    req.stdin = Stdin::Piped;
    let mut child = spawn(&req).expect("the forking child spawns");
    let pid = child.pid();

    assert!(
        wait_until(|| ready.exists(), Duration::from_secs(10)),
        "the worker is up"
    );
    let worker = read_pid(&pid_file);
    // The worker is outside the leader's group, so no group signal of the
    // leader's exit - nor the handle's Drop on a failing assert below - reaches
    // it: this test's children need a guard of their own.
    let _worker_guard = KillGuard::new(worker);

    // The snapshot `Drop` will signal, taken while the leader is still the
    // worker's parent: once the leader is reaped the worker reparents and the
    // tree is gone.
    child.refresh_tree();
    assert!(
        child.members().iter().any(|m| m.pid == worker && m.pgid != pid),
        "the setsid worker is in the snapshot, recorded with the group it left \
         the leader's: {:?}",
        child.members()
    );
    // What the assert guards: the number in the pid file names a process that
    // is its OWN group leader, i.e. it left the leader's group - so the exit
    // `KILL`, which is a group signal, cannot reach it and the member rung of
    // `Drop` is the only thing that can. (The worker writes its own `$$` after
    // `setsid(2)` ran, so this is not a check that `setsid` did not fork.)
    assert_eq!(
        process_group(worker),
        Some(worker),
        "the worker is its own process group leader"
    );

    // The leader holds on its `read _hold` until this test releases it
    // below: the exit the wait sees is the script's own end, not a signal
    // from the test, and the snapshot above was read while it still held -
    // no timer races CPU load (the wait below allows 20 s).
    assert!(
        child.reap().expect("the poll is bounded").is_none(),
        "the leader is still holding on its stdin read"
    );
    // Release the leader: the snapshot above is taken. A short write to a
    // fresh pipe does not block.
    let stdin = child.stdin_mut().expect("the child's stdin is piped");
    stdin.write_all(b"go\n").expect("three bytes do not fill a fresh pipe");
    stdin.flush().expect("the flush flushes");
    assert!(
        child
            .wait_bounded(Duration::from_secs(20))
            .expect("the wait is bounded")
            .is_some(),
        "the leader ends while the worker lives"
    );
    assert!(
        !gone(worker),
        "the worker outlives its leader: the exit KILL is a group kill and this \
         worker left the group - that is the leak this test is about"
    );

    // The handle goes away with no stop ladder and no caller left to end it.
    drop(child);

    assert!(
        wait_until(|| gone(worker), Duration::from_secs(10)),
        "the handle's Drop ends the worker of a reaped leader, or the VRAM is \
         held by a process the router no longer knows about (review R4)"
    );
    assert!(wait_until(|| gone(pid), Duration::from_secs(10)), "the child is gone");

    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "no descendant survived: {tree:?}");
}

/// The pid file a forking child writes: the worker's pid, trimmed.
fn read_pid(path: &Path) -> u32 {
    fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("the pid file {} reads: {e}", path.display()))
        .trim()
        .parse()
        .unwrap_or_else(|e| panic!("the pid file holds a pid: {e}"))
}

/// `setpriv` is resolved once, against the PATH the child is spawned with, and
/// to an absolute path (review B13): the check and the exec read one PATH, so
/// a request whose `env` sets a PATH without `setpriv` falls back to the bare
/// argv with the one warning instead of failing the start with "setpriv: not
/// found", and neither a relative PATH entry nor a cwd the child does not have
/// can break the exec.
#[test]
fn setpriv_is_resolved_against_the_child_s_path() {
    // The parent's PATH has it on this machine (util-linux ships it beside
    // choom, which the repo's own checks run).
    let resolved = setpriv_path(&[]).expect("setpriv is on the parent's PATH");
    assert!(resolved.is_absolute(), "the answer is absolute: {}", resolved.display());
    assert!(resolved.is_file(), "the answer is a file: {}", resolved.display());

    // A request whose env sets a PATH without setpriv: the lookup follows the
    // child's PATH and answers None, so the start runs the bare argv.
    let without = vec![("PATH".to_string(), String::new())];
    assert!(
        setpriv_path(&without).is_none(),
        "the child's PATH decides, not the router's"
    );
    let (argv, warnings) = start_argv_with(&["bin/basalt".to_string()], setpriv_path(&without).as_deref());
    assert_eq!(argv, vec!["bin/basalt".to_string()], "the bare argv runs");
    assert_eq!(warnings, vec![NO_PDEATHSIG_WARNING.to_string()], "and the one warning");

    // The resolved program goes in front of it, absolutely.
    let (argv, warnings) = start_argv_with(&["bin/basalt".to_string()], Some(resolved.as_path()));
    assert_eq!(argv.len(), 5, "the prefix is four words: {argv:?}");
    assert_eq!(
        argv[0].as_str(),
        resolved.to_string_lossy().as_ref(),
        "argv[0] is the resolved path, not the bare name"
    );
    assert_eq!(
        &argv[1..4],
        ["--pdeathsig".to_string(), "TERM".to_string(), "--".to_string()],
        "the prefix is unchanged"
    );
    assert_eq!(argv[4], "bin/basalt");
    assert!(warnings.is_empty(), "a present setpriv warns nothing");

    // The two spellings of the prefix build the same argv, and the bare name
    // stays the documented one.
    assert_eq!(pdeathsig_argv_with(&resolved, &["bin/basalt".to_string()]), argv);
    assert_eq!(pdeathsig_argv(&["bin/basalt".to_string()])[0], "setpriv");
}

/// One question, one answer (review B13): `cuda_order` and the request's own
/// `CUDA_VISIBLE_DEVICES` are two answers to the same question, and the spawn
/// let `cuda_order` win silently - a profile-rendered `CUDA_VISIBLE_DEVICES`
/// from `{cards}` was overridden with no notice. The pair is refused at the
/// start instead, before anything is written or run.
#[test]
fn a_request_that_answers_cuda_visible_devices_twice_is_refused() {
    let dir = scratch_dir("spawn_cuda_clash");
    let mut req = SpawnRequest::new(
        vec![script("echo_env.sh").to_string_lossy().into_owned()],
        dir.join("logs"),
        "replica-0",
    );
    req.cuda_order = vec![0];
    req.env = vec![("CUDA_VISIBLE_DEVICES".to_string(), "7".to_string())];
    let err = spawn(&req).expect_err("one question, one answer");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    assert!(
        err.to_string().contains("CUDA_VISIBLE_DEVICES"),
        "the refusal names the variable: {err}"
    );
    // Nothing was started and nothing was written: the refusal is before the
    // log and the fork, so there is no child for the test to end.
    assert!(
        !dir.join("logs").exists(),
        "a refused start writes no log: {:?}",
        dir.join("logs")
    );
}

/// The child starts in the requested working directory (LB4 H1:
/// `SpawnRequest::cwd`, applied with `Command::current_dir`): the scripted
/// child runs `pwd` and its log holds that directory, not the router's own
/// cwd (Maya runs `python maya.py` from its checkout, `docs/design.md` §5.6
/// — the profile's `cwd` is what carries it down here).
#[test]
fn the_child_starts_in_the_requested_working_directory() {
    let dir = scratch_dir("spawn_cwd");
    let work = dir.join("workdir");
    fs::create_dir_all(&work).expect("the working dir creates under logs/tmp");
    let mut req = SpawnRequest::new(
        vec!["sh".to_string(), "-c".to_string(), "pwd".to_string()],
        dir.join("logs"),
        "replica-0",
    );
    req.cwd = Some(work.clone());
    let mut child = spawn(&req).expect("the scripted child spawns");
    let status = child
        .wait_bounded(Duration::from_secs(10))
        .expect("the wait is bounded")
        .expect("the scripted child exits on its own");
    assert!(status.success(), "the scripted child exits 0");
    let log = fs::read_to_string(child.log_path()).expect("the log is readable");
    // `pwd` prints the fully resolved directory; the scratch dir itself is
    // what the request handed the spawn, resolved the same way.
    let want = fs::canonicalize(&work).expect("the working dir canonicalizes");
    assert_eq!(
        log.trim(),
        want.to_string_lossy(),
        "the child's pwd is the requested cwd, and never the router's cwd"
    );
}

/// A working directory that does not exist is spawn's own io error naming
/// the path, checked before the fork — no child, no panic (LB4 H1).
#[test]
fn a_missing_working_directory_fails_the_start_naming_the_path() {
    let dir = scratch_dir("spawn_cwd_missing");
    let missing = dir.join("no-such-workdir");
    let mut req = SpawnRequest::new(
        vec![script("echo_env.sh").to_string_lossy().into_owned()],
        dir.join("logs"),
        "replica-0",
    );
    req.cwd = Some(missing.clone());
    let err = spawn(&req).expect_err("a missing cwd refuses the spawn");
    assert_eq!(err.kind(), std::io::ErrorKind::NotFound, "the kind: {err}");
    assert!(
        err.to_string().contains("no-such-workdir"),
        "the error names the path: {err}"
    );
}

/// A cwd that IS there but is no directory (a file where Maya's checkout was
/// meant to be) says so and still names the path — a missing directory and a
/// plain file are two different mistakes for whoever writes the profile.
#[test]
fn a_working_directory_that_is_a_file_says_it_is_not_a_directory() {
    let dir = scratch_dir("spawn_cwd_file");
    let file = dir.join("not-a-workdir");
    fs::write(&file, b"no directory here").expect("the file creates under logs/tmp");
    let mut req = SpawnRequest::new(vec!["true".to_string()], dir.join("logs"), "replica-0");
    req.cwd = Some(file);
    let err = spawn(&req).expect_err("a file is no working directory");
    assert_eq!(err.kind(), std::io::ErrorKind::NotADirectory, "the kind: {err}");
    assert!(err.to_string().contains("is not a directory"), "the words: {err}");
}

/// A leader killed from outside must take with it the worker it forked
/// after the last tree read (the LB4 VRAM leak): the child `sh` reads one
/// line from its piped stdin before forking the `sleep`, and the test writes
/// that line only after `spawn` returned - so the fork lands strictly after
/// the seed read `spawn` takes at the fork (ungated, the child forked before
/// that read under load and the precondition below was a coin flip). The
/// test then kills the leader before any poll has read the tree, so the
/// worker is in no snapshot and the reparenting at the leader's exit makes
/// it unreadable; only the group KILL `reap` fires while the zombie still
/// pins the pgid reaches it. The pid reaches the file by a rename, so the
/// file never exists half-written and the exists wait alone is sound.
#[test]
fn a_leader_killed_from_outside_takes_its_unrecorded_worker_with_it() {
    use flowtilla_engine::process::spawn::Stdin;
    use std::io::Write as _;

    let dir = scratch_dir("reap_group_kill");
    let member_file = dir.join("member.pid");
    let mut req = SpawnRequest::new(
        vec![
            "sh".to_string(),
            "-c".to_string(),
            // The pid lands through a `mv`: rename is atomic, so `FILE`
            // appears whole or not at all, never truncated-but-there.
            format!(
                "read _go; sleep 300 & echo $! > {file}.tmp && mv {file}.tmp {file}; wait",
                file = member_file.display()
            ),
        ],
        dir.join("logs"),
        "replica-0",
    );
    req.stdin = Stdin::Piped;
    let mut child = spawn(&req).expect("the forking child spawns");
    let pid = child.pid();
    // The guard opens its pidfd now, while the spawned process is certainly
    // alive and ours: every signal the test sends goes through that
    // descriptor, never through the bare number.
    let leader_guard = KillGuard::new(pid);

    // `spawn` has taken its seed tree read by now, so release the fork: the
    // member can only enter the tree after the seed. A short write to a
    // fresh pipe does not block.
    let stdin = child.stdin_mut().expect("the child's stdin is piped");
    stdin.write_all(b"go\n").expect("three bytes do not fill a fresh pipe");
    stdin.flush().expect("the flush flushes");

    // No poll and no refresh in between: the member records itself while the
    // snapshot is still only the seed `spawn` took before the fork.
    assert!(
        wait_until(|| member_file.exists(), Duration::from_secs(10)),
        "the member records its pid"
    );
    let member = read_pid(&member_file);
    assert!(
        !child.members().iter().any(|m| m.pid == member),
        "the member must be in no snapshot - that is the leak case; a seed \
         read that already caught it would make this test pass even broken: {:?}",
        child.members()
    );

    // KILL through the guard's verified pidfd - the descriptor names this
    // process, a pid the kernel recycled can never be reached.
    signal::to_pidfd(&leader_guard.pidfd, Signal::KILL).expect("kill the leader from outside");

    let mut reaped = false;
    let poll_deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < poll_deadline {
        if child.reap().expect("the poll is bounded").is_some() {
            reaped = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(reaped, "the poll reaps the dead leader");
    assert!(
        wait_until(|| gone(member), Duration::from_secs(2)),
        "the group KILL before the reap ended the worker no snapshot held; \
         a worker outliving its leader holds the VRAM (the LB4 leak)"
    );
    assert!(wait_until(|| gone(pid), Duration::from_secs(5)), "the leader is reaped");
}

/// The drop guard a test's children carry (the pattern of
/// `openai_child_lb4_life.rs`'s guard): an assertion failing above still
/// ends the child on unwind, so a failing test leaves nothing behind. The
/// kill goes through the pidfd opened at [`KillGuard::new`], so a pid the
/// kernel recycled after the guard was made is never reached - the
/// descriptor names the process it was opened for, not the number. The fd
/// is kept only when the start-time identity read before and after the open
/// agree (the same gate review R3 uses for members), so the fd names the
/// process the test meant. `new` panics when the pid is not a process, when
/// the pidfd cannot be opened, or when the identity moved during the open:
/// a guard is never a silent no-op.
struct KillGuard {
    pid: u32,
    pidfd: OwnedFd,
}

impl KillGuard {
    fn new(pid: u32) -> Self {
        Self::new_with(pid, stat_of, signal::open)
    }

    /// `new` with the `/proc/<pid>/stat` reader and the pidfd opener as
    /// parameters, so a test can feed synthetic errors through the real gate
    /// instead of only through the helpers: every read goes through
    /// `gone_or_panic` (a transient error is never "gone"), the identity is
    /// parsed from the very text that was read, and the open retries.
    fn new_with(
        pid: u32,
        mut stat: impl FnMut(u32) -> io::Result<String>,
        open: impl FnMut(u32) -> io::Result<OwnedFd>,
    ) -> Self {
        let Some(before) = gone_or_panic(pid, stat(pid)) else {
            panic!("KillGuard: no process {pid} to guard (NotFound)");
        };
        let id = ident_of(pid, &before);
        let pidfd = open_retrying(pid, open)
            .unwrap_or_else(|e| panic!("KillGuard: pidfd_open({pid}) failed ({:?}): {e}", e.kind()));
        let Some(after) = gone_or_panic(pid, stat(pid)) else {
            panic!("KillGuard: process {pid} exited during pidfd_open");
        };
        assert_eq!(
            ident_of(pid, &after),
            id,
            "KillGuard: process {pid} changed during pidfd_open"
        );
        Self { pid, pidfd }
    }
}

impl Drop for KillGuard {
    fn drop(&mut self) {
        let _ = signal::to_pidfd(&self.pidfd, Signal::KILL);
    }
}

/// The raw `/proc/<pid>/stat` line: `Err(NotFound)` only when the process is
/// gone for good - every other error is a transient read failure and must
/// never be read as "gone" (review F2).
fn stat_of(pid: u32) -> io::Result<String> {
    std::fs::read_to_string(format!("/proc/{pid}/stat"))
}

/// `signal::open` with the EINTR retry a raw syscall needs: at most 5 attempts
/// in all, returning the first success, the first non-Interrupted error, or
/// the last Interrupted error once the attempts are spent. The opener is a
/// parameter so the tests can feed synthetic errors.
fn open_retrying(pid: u32, mut open: impl FnMut(u32) -> io::Result<OwnedFd>) -> io::Result<OwnedFd> {
    let mut attempts = 1;
    loop {
        let err = match open(pid) {
            Ok(fd) => return Ok(fd),
            Err(err) => err,
        };
        if err.kind() != io::ErrorKind::Interrupted || attempts == 5 {
            return Err(err);
        }
        attempts += 1;
    }
}

/// The one "gone or panic" decision behind EVERY `/proc` read of the guard:
/// `None` for `NotFound` (no such process), a panic naming the pid for any
/// other read error (review F2), `Some(text)` for a line that was read.
fn gone_or_panic(pid: u32, res: io::Result<String>) -> Option<String> {
    match res {
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => panic!("KillGuard: /proc/{pid}/stat unreadable ({:?}): {e}", e.kind()),
        Ok(text) => Some(text),
    }
}

/// The start-time identity of a line read through the guard's reader (parsed
/// by the engine's own `parse_identity` from that same text): a line the
/// parser rejects is a broken read, never a silently skipped process.
fn ident_of(pid: u32, text: &str) -> (u64, u32) {
    parse_identity(text).unwrap_or_else(|| panic!("KillGuard: /proc/{pid}/stat unparsable"))
}

/// True while `pid` still is the process `recorded` names - its start time
/// and group still match - and is not a zombie: a zombie has already
/// exited, so the stop ladder does not wait for it (the reading review E1
/// fixed in the engine, made here on the recorded line because the
/// engine's state reader is crate-internal).
fn alive_as(pid: u32, recorded: (u64, u32)) -> bool {
    let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) else {
        return false;
    };
    let Some(close) = stat.rfind(')') else {
        return false;
    };
    let state: Option<char> = stat[close + 1..]
        .split_whitespace()
        .next()
        .and_then(|word| word.chars().next());
    state != Some('Z') && parse_identity(&stat) == Some(recorded)
}

/// The state letter of `pid`'s `/proc/<pid>/stat` line, `None` when the
/// process is gone or the line has no shape. [`alive_as`] above parses the
/// same line and rules a zombie out; this answers the question instead, which
/// is what the snapshot's prune (review F3-1) needs: a zombie is kept, and a
/// test has to say so before it can claim the keep is the reason.
fn state_of(pid: u32) -> Option<char> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    state_of_stat(&stat)
}

/// The state letter of a `/proc/<pid>/stat` line already read: the field after
/// the last `)` (the comm may hold spaces and parentheses, so the last `)`
/// anchors).
fn state_of_stat(stat: &str) -> Option<char> {
    let close = stat.rfind(')')?;
    stat[close + 1..]
        .split_whitespace()
        .next()
        .and_then(|word| word.chars().next())
}

/// Review F1, the setsid worker of the leader's exit: the exit `KILL` goes
/// to the process GROUP only. A worker that left the group with `setsid`
/// and sits in the snapshot is not signalled at the leader's exit - it gets
/// the stop ladder's TERM and KILL rungs and their bounds, as the ladder's
/// own docs promise (review B1) - and `group_killed_on_exit` stays false,
/// because the group never held it. The in-group half of the story is
/// `a_leader_killed_from_outside_takes_its_unrecorded_worker_with_it`
/// above: the group `KILL` ends the worker the group holds, snapshot or no
/// snapshot.
#[test]
fn a_setsid_worker_is_left_to_the_ladders_rungs_by_the_leaders_exit_kill() {
    let dir = scratch_dir("reap_setsid_exit");
    let worker_file = dir.join("worker.pid");
    // The leader holds while its worker - which leaves the group with
    // `setsid` and ends on TERM, being a `sleep` - records its pid: `wait`
    // keeps the leader alive until the test kills it, so the tree can be
    // read while the leader is still the worker's parent.
    let req = SpawnRequest::new(
        vec![
            "sh".to_string(),
            "-c".to_string(),
            format!(
                "setsid sh -c 'echo $$ > {}; exec sleep 300' & wait",
                worker_file.display()
            ),
        ],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the forking child spawns");
    let pid = child.pid();
    let leader_guard = KillGuard::new(pid);

    assert!(
        wait_until(
            || fs::read_to_string(&worker_file).is_ok_and(|text| text.trim().parse::<u32>().is_ok()),
            Duration::from_secs(10)
        ),
        "the worker records its pid"
    );
    let worker = read_pid(&worker_file);
    let _worker_guard = KillGuard::new(worker);
    let recorded = identity(worker).expect("the worker has an identity");

    // The worker is in the snapshot while the leader lives: once the leader
    // is dead its children reparent and the tree cannot be read again.
    let snapshot_deadline = Instant::now() + Duration::from_secs(10);
    let in_snapshot = loop {
        child.refresh_tree();
        if child.members().iter().any(|m| m.pid == worker) {
            break true;
        }
        if Instant::now() >= snapshot_deadline {
            break false;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!(
        in_snapshot,
        "the setsid worker is in the snapshot: {:?}",
        child.members()
    );

    // The leader is killed from outside - through the guard's pidfd, so a
    // pid the kernel recycled is never reached - and the next poll finds
    // its exit and runs the exit path's group `KILL` while the zombie
    // leader pins the pgid.
    signal::to_pidfd(&leader_guard.pidfd, Signal::KILL).expect("kill the leader from outside");
    let status = child
        .wait_bounded(Duration::from_secs(10))
        .expect("the wait is bounded")
        .expect("the leader is reaped");
    assert_eq!(
        status.signal(),
        Some(9),
        "the leader died on the test's KILL: {status:?}"
    );

    // Review F1: the setsid worker is STILL ALIVE after the reap - the exit
    // `KILL` went to the group only, and the group never held it. The old
    // reading signalled every verified snapshot member at the leader's
    // exit, ending this worker with no TERM grace of its own. `kill(2)`
    // answers before the target is observably dead, so a single reading
    // right after the reap cannot tell the two apart: the check is a
    // bounded window instead - a worker that dies within it was signalled
    // by the exit path (the plant), and a worker still alive past it was
    // left to the ladder (the fix). `sleep 300` answers no signal of its
    // own, so the green path is alive for the whole window.
    let grace_deadline = Instant::now() + Duration::from_secs(3);
    let mut left_alone = true;
    while Instant::now() < grace_deadline {
        if !alive_as(worker, recorded) {
            left_alone = false;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        left_alone,
        "the setsid worker was ended at the leader's exit: the exit KILL \
         belongs to the group only (review F1)"
    );
    assert!(
        !child.group_killed_on_exit(),
        "the group never held the setsid worker, so the exit flag is no claim on it"
    );

    // The stop ladder's rungs end it: the TERM rung signals the verified
    // snapshot member (review B1), and the worker - a `sleep` - ends on
    // TERM. The leader died before the ladder, so its own status is the
    // answer.
    let bounds = StopBounds {
        quit: None,
        term: Duration::from_secs(5),
        kill: Duration::from_secs(5),
    };
    let outcome = stop(&mut child, &bounds).expect("the stop ladder runs");
    assert!(
        matches!(outcome, StopOutcome::Exited { .. }),
        "the leader died before the ladder, so its own status is the answer: {outcome:?}"
    );
    assert!(
        wait_until(|| gone(worker), Duration::from_secs(10)),
        "the ladder's rungs end the setsid worker, or it keeps the card forever (review B1)"
    );
    assert!(wait_until(|| gone(pid), Duration::from_secs(5)), "the leader is gone");
}

/// Review E2-SNAP, the unrecorded group member at the leader's exit: the
/// leader double-forks its worker - the subshell dies at once, the worker
/// reparents, the ppid walk can never find it again - after the snapshot was
/// read, yet the worker keeps the leader's process group. The exit scan
/// harvests the group's members into the snapshot before its `KILL`, so
/// `gone()`, the ladder's rungs and `Drop` all see the worker; before the
/// harvest the group `KILL` was the only thing that reached it, and a `KILL`
/// refused (EPERM) left it holding the card with no record of it. The
/// refusal itself is not testable without a cross-uid target - the
/// `members()` assertion is the regression guard.
#[test]
fn a_double_forked_group_member_is_harvested_into_the_snapshot_at_the_leaders_exit() {
    use flowtilla_engine::process::spawn::Stdin;
    use std::io::Write as _;

    let dir = scratch_dir("reap_harvest");
    let worker_file = dir.join("worker.pid");
    // The leader double-forks: the subshell dies at once and the worker
    // reparents, while the leader holds with a `sleep` of its own until the
    // test kills it. The double fork is gated on one stdin line, which the
    // test writes only after `spawn` returned, so it lands strictly after the
    // seed tree read `spawn` takes: ungated it ran at once and under load the
    // seed read caught the subshell and the worker, which made the "in no
    // snapshot" precondition below a coin flip.
    let mut req = SpawnRequest::new(
        vec![
            "sh".to_string(),
            "-c".to_string(),
            format!(
                "read _go; (sh -c 'echo $$ > {}; exec sleep 300' &); sleep 300",
                worker_file.display()
            ),
        ],
        dir.join("logs"),
        "replica-0",
    );
    req.stdin = Stdin::Piped;
    let mut child = spawn(&req).expect("the forking child spawns");
    let pid = child.pid();
    let leader_guard = KillGuard::new(pid);

    // `spawn` has taken its seed tree read by now, so release the double fork.
    // A short write to a fresh pipe does not block.
    let stdin = child.stdin_mut().expect("the child's stdin is piped");
    stdin.write_all(b"go\n").expect("three bytes do not fill a fresh pipe");
    stdin.flush().expect("the flush flushes");

    assert!(
        wait_until(
            || fs::read_to_string(&worker_file).is_ok_and(|text| text.trim().parse::<u32>().is_ok()),
            Duration::from_secs(10)
        ),
        "the worker records its pid"
    );
    let worker = read_pid(&worker_file);
    let _worker_guard = KillGuard::new(worker);

    // The worker is in no snapshot: it double-forked after the seed read -
    // reparented, the ppid walk can never find it again.
    assert!(
        !child.members().iter().any(|m| m.pid == worker),
        "the double-forked worker must be in no snapshot - that is the gap case: {:?}",
        child.members()
    );

    // The leader is killed from outside - through the guard's pidfd, so a
    // pid the kernel recycled is never reached - and the next poll runs the
    // exit path: the scan harvests the group's members, then the group
    // `KILL` rings.
    signal::to_pidfd(&leader_guard.pidfd, Signal::KILL).expect("kill the leader from outside");
    assert!(
        child
            .wait_bounded(Duration::from_secs(10))
            .expect("the wait is bounded")
            .is_some(),
        "the leader is reaped"
    );

    // Review E2-SNAP: the worker no tree read can find is now in the
    // snapshot, verified by the start time the scan read while it lived -
    // the old code left it unrecorded, and a refused exit `KILL` would have
    // left it holding the card with no record of it.
    assert!(
        child.members().iter().any(|m| m.pid == worker && m.pgid == pid),
        "the double-forked group member is harvested into the snapshot at the \
         leader's exit, with the group it was in: {:?}",
        child.members()
    );

    // The exit `KILL` still ends the group (review F1): the worker is gone.
    assert!(
        wait_until(|| gone(worker), Duration::from_secs(5)),
        "the group KILL ended the harvested worker"
    );
    assert!(wait_until(|| gone(pid), Duration::from_secs(5)), "the leader is reaped");
}

/// Review F3, the stranger in the gap: `signal::rung`'s member loop reads
/// the start time and then signals by NUMBER - a member that dies, is reaped
/// and has its number recycled in that gap takes the signal to a stranger.
/// The leader already avoids this with its pidfd; a member recorded with one
/// is signalled through it: the descriptor names the process and not the
/// number, and a descriptor whose process is gone answers ESRCH, "gone".
///
/// Real pid reuse cannot be forced from a test, so the gap is built instead:
/// the member's liveness reading passes on a fresh child (its own start
/// time), its `pid` names that fresh child, and its pidfd names a child
/// that was killed and reaped - the shape pid reuse leaves behind. The rung
/// must signal the descriptor and not the number: the fresh child survives.
/// The plant - signalling by number - ends it.
#[test]
fn a_member_signalled_through_its_pidfd_never_reaches_a_stranger() {
    // The original child: recorded with its pidfd, then killed and reaped -
    // its descriptor outlives the process.
    let mut original = std::process::Command::new("sleep")
        .arg("300")
        .spawn()
        .expect("the original child spawns");
    let original_pid = original.id();
    let original_guard = KillGuard::new(original_pid);
    let (original_start, original_group) = identity(original_pid).expect("the original has an identity");
    let pidfd = signal::open(original_pid).expect("the kernel gives the original a pidfd");
    let recorded = Member {
        pid: original_pid,
        starttime: original_start,
        pgid: original_group,
        pidfd: Some(Arc::new(pidfd)),
    };

    // KILL through the guard's verified pidfd, never the bare number.
    signal::to_pidfd(&original_guard.pidfd, Signal::KILL).expect("kill the original");
    assert_eq!(
        original.wait().expect("the original reaps").signal(),
        Some(9),
        "the original died on the test's KILL"
    );

    // The fresh child: its own number, its own start time - the stranger the
    // member's pid field must never reach.
    let mut fresh = std::process::Command::new("sleep")
        .arg("300")
        .spawn()
        .expect("the fresh child spawns");
    let fresh_pid = fresh.id();
    let _fresh_guard = KillGuard::new(fresh_pid);
    let (fresh_start, fresh_group) = identity(fresh_pid).expect("the fresh child has an identity");

    // The member the rung sees: the liveness reading passes on the fresh
    // child, the pid names the fresh child, and the pidfd names the dead
    // original - the shape pid reuse leaves behind.
    let member = Member {
        pid: fresh_pid,
        starttime: fresh_start,
        pgid: fresh_group,
        pidfd: recorded.pidfd,
    };

    // rung(KILL): the member's signal goes through its pidfd - the dead
    // original - and ESRCH is "gone", not a refusal.
    let refused = signal::rung(None, original_pid, true, &[member], Signal::KILL);
    assert!(
        refused.is_empty(),
        "a process that is gone is not a refusal: {refused:?}"
    );

    // The fresh child survives the window: the by-number path would have
    // ended it. `kill(2)` answers before the target is observably dead, so
    // the check is a bounded window, as in the review F1 test.
    let grace_deadline = Instant::now() + Duration::from_secs(3);
    let mut survived = true;
    while Instant::now() < grace_deadline {
        if !alive_as(fresh_pid, (fresh_start, fresh_group)) {
            survived = false;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        survived,
        "the member's signal went by number and reached a stranger (review F3)"
    );

    // The fresh child is ended by the test.
    assert!(fresh.kill().is_ok(), "the fresh child is killed");
    assert!(fresh.wait().is_ok(), "the fresh child is reaped");
}

/// The guard of a test child, against pid reuse: the guard's pidfd names the
/// original child - the one the guard was made for - so when the kernel
/// recycles that number onto a fresh child and the guard's `pid` field names
/// the fresh child (the shape reuse leaves behind), the guard's `Drop` still
/// signals only the descriptor: the dead, reaped original. The fresh child
/// survives. The plant - killing by number in `Drop` - ends it.
#[test]
fn a_killguard_never_reaches_a_recycled_pid() {
    // The original: guarded (its pidfd opens at `new`), then killed and
    // reaped - the descriptor outlives the process, the number is freed.
    let mut original = std::process::Command::new("sleep")
        .arg("300")
        .spawn()
        .expect("the original child spawns");
    let original_pid = original.id();
    let mut guard = KillGuard::new(original_pid);
    // KILL through the guard's own verified pidfd, never the bare number.
    signal::to_pidfd(&guard.pidfd, Signal::KILL).expect("kill the original");
    assert_eq!(
        original.wait().expect("the original reaps").signal(),
        Some(9),
        "the original died on the test's KILL"
    );

    // The fresh child the kernel "recycles" the number onto: it carries its
    // own guard, so a failing assertion below leaks nothing.
    let mut fresh = std::process::Command::new("sleep")
        .arg("300")
        .spawn()
        .expect("the fresh child spawns");
    let fresh_pid = fresh.id();
    let _fresh_guard = KillGuard::new(fresh_pid);

    // The reuse itself: the guard's pid field now names the fresh child,
    // while its pidfd still names the reaped original.
    assert_eq!(guard.pid, original_pid, "the guard names the original");
    guard.pid = fresh_pid;
    drop(guard);

    // The fresh child is untouched: the descriptor path signals the dead
    // original and the recycled number is never signalled. `kill(2)` answers
    // before the target is observably dead, so the check is a bounded window,
    // as in the review F1 test: the by-number plant shows up in it.
    assert!(
        identity(fresh_pid).is_some(),
        "the fresh child {fresh_pid} is still there"
    );
    let grace_deadline = Instant::now() + Duration::from_secs(3);
    let mut exited = None;
    while Instant::now() < grace_deadline {
        match fresh.try_wait().expect("the fresh child answers try_wait") {
            None => std::thread::sleep(Duration::from_millis(20)),
            Some(status) => {
                exited = Some(status);
                break;
            }
        }
    }
    assert!(
        exited.is_none(),
        "the fresh child {fresh_pid} has not exited - the by-number plant ends it here"
    );

    // The fresh child is ended by the test (as in the stranger test above).
    // The dropped guard signalled ITS pidfd, which names the reaped
    // original; `_fresh_guard` holds the fresh child's own pidfd and only
    // acts here, at the end of the test.
    assert!(fresh.kill().is_ok(), "the fresh child is killed");
    assert!(fresh.wait().is_ok(), "the fresh child is reaped");
}

/// The other half of the guard: made for a LIVE child it really ends it -
/// `Drop` sends KILL through the verified pidfd and the child comes back
/// dead on signal 9. A guard that silently did nothing fails here.
#[test]
fn a_killguard_kills_its_live_child() {
    let mut child = std::process::Command::new("sleep")
        .arg("300")
        .spawn()
        .expect("the child spawns");
    let guard = KillGuard::new(child.id());
    drop(guard);

    // Bounded so the test can never hang: still running at the deadline
    // means the guard did nothing.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match child.try_wait().expect("the child answers try_wait") {
            Some(status) => {
                assert_eq!(status.signal(), Some(9), "the child died on the guard's KILL");
                return;
            }
            None if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("the guard left its live child running");
            }
            None => std::thread::sleep(Duration::from_millis(50)),
        }
    }
}

/// Review F1's retry: an EINTR from `pidfd_open` is retried, not panicked -
/// the opener answers Interrupted twice and the third (real) attempt opens
/// our own pidfd. A guard that failed on the first EINTR loses the child.
#[test]
fn open_retrying_retries_an_interrupted_open() {
    let mut calls = 0usize;
    let pidfd = open_retrying(std::process::id(), |pid| {
        calls += 1;
        if calls <= 2 {
            Err(io::Error::from(io::ErrorKind::Interrupted))
        } else {
            signal::open(pid)
        }
    })
    .expect("the third attempt opens the pidfd");
    drop(pidfd);
    assert_eq!(calls, 3, "the two Interrupted answers were retried");
}

/// The retry bound's other side: a real error is returned at once, never
/// retried - EMFILE after exactly one call.
#[test]
fn open_retrying_gives_up_on_a_real_error() {
    let mut calls = 0usize;
    let err = open_retrying(std::process::id(), |_| {
        calls += 1;
        Err(io::Error::from_raw_os_error(24))
    })
    .expect_err("EMFILE is not Interrupted, so it is returned as is");
    assert_eq!(err.raw_os_error(), Some(24), "the EMFILE rides through");
    assert_eq!(calls, 1, "a real error must not be retried");
}

/// The message of a caught panic payload: a `panic!` with formatting args
/// carries a `String`, a literal `panic!("text")` a `&'static str`; anything
/// else reads as no message (the `contains` asserts of the panic tests fail
/// then, never silently pass).
fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<String>() {
        return s.clone();
    }
    if let Some(s) = payload.downcast_ref::<&str>() {
        return (*s).to_string();
    }
    String::new()
}

/// Runs `run` under `catch_unwind(AssertUnwindSafe(..))` and returns
/// `Ok(value)` or `Err(message)` (the default hook still prints the caught
/// panic to stderr). The payload is downcast on the DEREFERENCED box,
/// `&*payload`: downcasting on `&payload` would ask the `Box` itself and
/// never match. The child stays owned by the test, which kills and waits it
/// on every path.
fn run_capturing_panic<T>(run: impl FnOnce() -> T) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).map_err(|p| panic_text(&*p))
}

/// A transient `/proc` read failure inside `new` panics ("unreadable")
/// instead of being read as "no process": a guard whose first read hit a
/// transient error would otherwise never be made for a live child. Through
/// `new_with`, so a call site reverted to `identity` fails here.
#[test]
fn new_panics_on_a_transient_stat_error() {
    let mut child = std::process::Command::new("sleep")
        .arg("300")
        .spawn()
        .expect("the child spawns");
    let pid = child.id();
    let outcome = run_capturing_panic(|| {
        KillGuard::new_with(
            pid,
            |_| Err(io::Error::from(io::ErrorKind::PermissionDenied)),
            signal::open,
        )
    });
    let Err(msg) = outcome else {
        let _ = child.kill();
        let _ = child.wait();
        panic!("a PermissionDenied stat read must panic, not read as gone");
    };
    assert!(msg.contains("unreadable"), "the panic names the read failure: {msg}");
    assert!(
        !msg.contains("no process"),
        "a transient failure is never read as gone: {msg}"
    );
    let _ = child.kill();
    let _ = child.wait();
}

/// `new` goes through `open_retrying`: an EINTR `pidfd_open` is retried, not
/// panicked, and the guard the third attempt produces really kills its child.
#[test]
fn new_retries_an_interrupted_open() {
    let mut child = std::process::Command::new("sleep")
        .arg("300")
        .spawn()
        .expect("the child spawns");
    let pid = child.id();
    let mut calls = 0usize;
    let guard = KillGuard::new_with(pid, stat_of, |p| {
        calls += 1;
        if calls <= 2 {
            Err(io::Error::from(io::ErrorKind::Interrupted))
        } else {
            signal::open(p)
        }
    });
    assert_eq!(calls, 3, "the two Interrupted answers were retried");
    drop(guard);

    // Bounded so the test can never hang: still running at the deadline
    // means the guard did nothing.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match child.try_wait().expect("the child answers try_wait") {
            Some(status) => {
                assert_eq!(status.signal(), Some(9), "the child died on the retried guard's KILL");
                return;
            }
            None if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("the retried guard left its live child running");
            }
            None => std::thread::sleep(Duration::from_millis(50)),
        }
    }
}

/// A pidfd open that fails for a real reason panics with the error: a guard
/// that could not open its descriptor would be a silent no-op.
#[test]
fn new_panics_with_the_open_error() {
    let mut child = std::process::Command::new("sleep")
        .arg("300")
        .spawn()
        .expect("the child spawns");
    let pid = child.id();
    let outcome = run_capturing_panic(|| KillGuard::new_with(pid, stat_of, |_| Err(io::Error::from_raw_os_error(24))));
    let Err(msg) = outcome else {
        let _ = child.kill();
        let _ = child.wait();
        panic!("an EMFILE pidfd_open must panic, not guard");
    };
    assert!(msg.contains("os error 24"), "the panic carries the open error: {msg}");
    let _ = child.kill();
    let _ = child.wait();
}

/// Review F3-1: the snapshot only ever grew. `merge_tree` added every member a
/// tree read found and nothing ever left, and since review F3 each member it
/// holds pins a descriptor (`tree::Member::pidfd`), so the descriptor count
/// grew with every distinct process the engine ever saw. A JIT burst - `gcc`,
/// `cc1`, `as`, `ld`, each caught by one 250 ms refresh - is recorded once and
/// held for the whole life of the handle, and with the default 1024 soft
/// `RLIMIT_NOFILE` enough residents together exhaust the router's descriptors:
/// `accept` fails, and a later `pidfd_open` fails and silently falls back to
/// by-number signalling.
///
/// The member here lives until the test ends it: recorded by a refresh while
/// it runs, the test then signals it through the pidfd its guard opened, and
/// the leader's `wait` reaps it, so /proc has no entry for it any more. The
/// next refresh must drop it - dropping the member is what releases the
/// descriptor. A member whose life was a short timer made the recording a race
/// with that timer, and a busy box lost it.
#[test]
fn a_reaped_member_leaves_the_snapshot_on_the_next_refresh() {
    let dir = scratch_dir("spawn_prune_reaped");
    let member_file = dir.join("member.pid");
    // The leader forks a member and waits for it - so the member is REAPED,
    // not left a zombie - and then holds with a sleep of its own, keeping the
    // tree readable and the leader's pid unpinned. The member is a `sleep 300`:
    // it outlives the test's recording of it, and the test ends it below.
    let req = SpawnRequest::new(
        vec![
            "sh".to_string(),
            "-c".to_string(),
            // The pid lands through a `mv`: rename is atomic, so `FILE`
            // appears whole or not at all, never truncated-but-there, and the
            // `exists()` wait below vouches for a readable pid.
            format!(
                "sleep 300 & echo $! > {file}.tmp && mv {file}.tmp {file}; wait; exec sleep 300",
                file = member_file.display()
            ),
        ],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the forking child spawns");
    let leader = child.pid();
    let _leader_guard = KillGuard::new(leader);

    assert!(
        wait_until(|| member_file.exists(), Duration::from_secs(10)),
        "the member records its pid"
    );
    let member = read_pid(&member_file);
    // Identity-checked, so a number the kernel recycled after the member was
    // reaped is never signalled - and the pidfd it holds is how the test ends
    // the member below, rather than a by-number kill.
    let member_guard = KillGuard::new(member);

    // Recorded while it runs.
    child.refresh_tree();
    assert!(
        child.members().iter().any(|m| m.pid == member),
        "the member is in the snapshot while it runs: {:?}",
        child.members()
    );

    // The test ends the member it owns - it answers no signal of its own, so
    // nothing else moves it - and the leader's `wait` reaps it: /proc has no
    // entry for it any more, and a reaped number does not come back with the
    // same start time. `reaped`, not `gone`: a zombie - exited but not yet
    // waited for - is exactly what the refresh below must KEEP (review F3-1),
    // so this wait has to see the entry, not merely the exit.
    signal::to_pidfd(&member_guard.pidfd, Signal::KILL).expect("the member takes the test's KILL");
    assert!(
        wait_until(|| reaped(member), Duration::from_secs(10)),
        "the member dies and its leader reaps it (pid {member})"
    );

    // Review F3-1: the next refresh drops it. With no prune the member stays
    // forever, holding the descriptor pinned to it for the whole life of the
    // handle.
    child.refresh_tree();
    assert!(
        !child.members().iter().any(|m| m.pid == member),
        "a member whose process is gone for good must leave the snapshot, or \
         its descriptor is held for the whole life of the handle (review \
         F3-1): {:?}",
        child.members()
    );
}

/// Review F3-1's bound: the prune drops what is gone for good, and a zombie is
/// not. A zombie still pins its process group - the group `KILL` at the
/// leader's exit reaches it, and where no init reaps them the group `KILL`
/// leaves the engine's workers exactly as such zombies (review E1) - and a `Z`
/// leader whose threads still run is still alive and may hold VRAM (review
/// E3). Dropping either would lose the record the ladder and `Drop` verify
/// against, and with it the descriptor that names the process and not the
/// number.
#[test]
fn a_zombie_member_is_not_pruned() {
    let dir = scratch_dir("spawn_prune_zombie");
    let member_file = dir.join("member.pid");
    // The leader forks a member and execs into a sleeper WITHOUT waiting for
    // it: when the member exits, nobody reaps it, and it stays a zombie for as
    // long as the leader lives. The member is a `sleep 300`, so it outlives the
    // refresh that records it and the test ends it below - a `sleep 1` raced
    // both, and a busy box lost the recording.
    let req = SpawnRequest::new(
        vec![
            "sh".to_string(),
            "-c".to_string(),
            // NO foreground child before the `exec`: an external command here
            // (a `mv`, say) is a child the leader `sh` waits for with `wait3`,
            // and `wait3` reaps ANY exited child - so a member the test had
            // just killed could be reaped by that wait and never turn into the
            // zombie this test is about. The pid therefore goes out through a
            // plain builtin redirection, and the wait below reads it only once
            // it PARSES as a pid (not merely `exists()`), the way the
            // double-fork test above does.
            format!(
                "sleep 300 & echo $! > {file}; exec sleep 300",
                file = member_file.display()
            ),
        ],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the forking child spawns");
    let leader = child.pid();
    let _leader_guard = KillGuard::new(leader);

    assert!(
        wait_until(
            || fs::read_to_string(&member_file).is_ok_and(|text| text.trim().parse::<u32>().is_ok()),
            Duration::from_secs(10)
        ),
        "the member records its pid"
    );
    let member = read_pid(&member_file);
    let recorded = identity(member).expect("the member has an identity");
    // Identity-checked, and its pidfd is how the test ends the member below.
    let member_guard = KillGuard::new(member);

    // Recorded while it runs...
    child.refresh_tree();
    assert!(
        child.members().iter().any(|m| m.pid == member),
        "the member is in the snapshot while it runs: {:?}",
        child.members()
    );

    // Wait for the leader to have execed into its sleeper before the KILL:
    // while the leader is still the `sh`, an exit waits on - the `exec` itself,
    // or anything else it reaps - can take the killed member with it, and then
    // no `Z` ever appears. `/proc/<leader>/comm` reads `sleep` only after the
    // exec, and from then on the leader is a `sleep`, which reaps nothing, so
    // the member can only become the zombie nobody reaps.
    assert!(
        wait_until(
            || fs::read_to_string(format!("/proc/{leader}/comm")).is_ok_and(|comm| comm.trim() == "sleep"),
            Duration::from_secs(10)
        ),
        "the leader has execed into its sleeper and reaps nothing (pid {leader})"
    );

    // ...then the test ends the member it owns (a `sleep 300` answers no signal
    // of its own) and it stays a zombie: its leader execed into a sleeper
    // without waiting, so its /proc entry is still there, with the start time
    // recorded here, and the prune has nothing to judge it by.
    signal::to_pidfd(&member_guard.pidfd, Signal::KILL).expect("the member takes the test's KILL");
    assert!(
        wait_until(|| state_of(member) == Some('Z'), Duration::from_secs(10)),
        "the member becomes a zombie nobody reaps (pid {member})"
    );

    // Review F3-1's bound: refresh after refresh keeps it. `alive_as` answers
    // false for a zombie - a rung must not wait for a process that holds
    // nothing - but the member is still the engine's worker, and the snapshot
    // is the record the group `KILL` and the ladder verify against.
    child.refresh_tree();
    child.refresh_tree();
    assert!(
        child.members().iter().any(|m| m.pid == member),
        "a zombie member must not be pruned - it still pins its process group \
         (review F3-1, with E1 and E3): {:?}",
        child.members()
    );
    assert!(
        !alive_as(member, recorded),
        "the member is a zombie, so no rung waits for it - which is exactly \
         why the prune must not use it as its test"
    );
}
