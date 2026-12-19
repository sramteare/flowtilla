//! The stop ladder of the process supervisor (plan §6 P1): optional QUIT
//! (Basalt reads it on stdin; the HTTP child has none), then TERM to the
//! process group, then KILL to the group, each bounded by
//! `bounds::QUIT_S`/`TERM_S`/`KILL_S`; the answer is how the engine ended -
//! exited, killed, or still running (`EngineStuck`). The tests run the
//! scripted shell children under `tests/process_p1/`, never a real engine.
//!
//! Python: `ProcessEngine.close` (`serve/engine/process.py` L2185-2233).

// A test may expect: the children it starts are its own scripted shells,
// and a child that will not start is a bug in the test, not a case to
// answer for.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use flowtilla_engine::bounds;
use flowtilla_engine::process::spawn::{spawn, SpawnRequest, Stdin};
use flowtilla_engine::process::stop::{kill_bounded, stop, stop_async, StopBounds, StopOutcome};
use flowtilla_engine::process::tree::read_tree;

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

/// True when the process `pid` is gone: /proc has no entry for it, or its
/// entry says `Z`. A zombie is gone in every way a worker-waiting test cares
/// about: it has exited, so it holds no VRAM and runs no code, and its number
/// only waits for a reaper - and the reaper of a worker whose leader died is
/// whoever inherits it, which is not the test: a container without a proper
/// PID 1 never reaps, and a bare "no /proc entry" reading would then wait on
/// a `Z` forever. A read failure that is not "no such process" is transient
/// and proves nothing (the spawn file's rule, review F2).
fn gone(pid: u32) -> bool {
    match fs::read_to_string(format!("/proc/{pid}/stat")) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => true,
        Err(_) => false,
        Ok(stat) => state_of_stat(&stat) == Some('Z'),
    }
}

/// True when /proc holds no entry for `pid` at all: gone AND reaped. The
/// leaders these tests wait on after `stop` are reaped by the handle itself:
/// the ladder's own `wait_bounded`/`reap` answers the status, so one must
/// not accept a zombie for them, and a leader whose only reaper is the
/// handle is seen reaped, never just `Z`.
fn reaped(pid: u32) -> bool {
    !Path::new(&format!("/proc/{pid}")).exists()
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

/// The ladder's production bounds are the engine's: `QUIT_S` / `TERM_S` /
/// `KILL_S` (`bounds.rs`, the single source), each 20 s - the close ladder of
/// `process.py` L2185-2233.
#[test]
fn the_stop_bounds_are_the_engine_bounds() {
    let bounds = StopBounds::from_bounds();
    assert_eq!(bounds.quit, Some(Duration::from_secs(bounds::QUIT_S)));
    assert_eq!(bounds.term, Duration::from_secs(bounds::TERM_S));
    assert_eq!(bounds.kill, Duration::from_secs(bounds::KILL_S));
}

/// The ignore-TERM child (plan §6 P1's test list): TERM is ignored, so the
/// ladder ends it with KILL, within `TERM_S` + `KILL_S`. The real bounds run
/// here: the child ignores TERM for the whole `TERM_S` wait, then KILL ends
/// it at once.
#[test]
fn term_ignoring_is_killed_by_kill_within_the_bounds() {
    let dir = scratch_dir("stop_ignore");
    let ready = dir.join("ready");
    let req = SpawnRequest::new(
        vec![
            script("ignore_term.sh").to_string_lossy().into_owned(),
            ready.to_string_lossy().into_owned(),
        ],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the TERM-ignoring child spawns");
    let pid = child.pid();

    // The trap is installed before the ready marker is written: stopping
    // only after it keeps TERM from racing the trap's installation.
    assert!(
        wait_until(|| ready.exists(), Duration::from_secs(10)),
        "the child installs its TERM trap"
    );

    let started = Instant::now();
    let outcome = stop(&mut child, &StopBounds::from_bounds()).expect("the stop ladder runs");
    let elapsed = started.elapsed();

    match outcome {
        StopOutcome::Killed { status } => {
            assert_eq!(status.signal, Some(9), "KILL ended it: {status:?}");
        }
        StopOutcome::Exited { status } => {
            panic!("the TERM-ignoring child must be killed, not exited: {status:?}");
        }
        StopOutcome::Stuck { pid } => {
            panic!("the TERM-ignoring child must be killed, not stuck: pid {pid}");
        }
    }
    assert!(
        elapsed <= Duration::from_secs(bounds::TERM_S + bounds::KILL_S) + Duration::from_secs(5),
        "the ladder is bounded by TERM_S + KILL_S: took {elapsed:?}"
    );
    assert!(
        wait_until(|| reaped(pid), Duration::from_secs(10)),
        "the child is reaped"
    );

    // Every child a test starts is ended by the test: the final pid-tree
    // read holds the root and nothing else.
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// The QUIT rung (Basalt's stdin QUIT, `docs/design.md` §5.2): the ladder
/// writes `QUIT\n`, closes stdin - "the engine must see EOF before
/// shutdown" (`process.py` L2201-2203) - and the engine ends cleanly within
/// the QUIT bound, without TERM ever being sent.
#[test]
fn quit_on_stdin_ends_the_engine_cleanly() {
    let dir = scratch_dir("stop_quit");
    let mut req = SpawnRequest::new(
        vec![script("stdin_quit.sh").to_string_lossy().into_owned()],
        dir.join("logs"),
        "replica-0",
    );
    req.stdin = Stdin::Piped;
    let mut child = spawn(&req).expect("the QUIT-reading child spawns");
    let pid = child.pid();
    assert!(
        child.stdin_mut().is_some(),
        "a piped child hands its stdin to the caller"
    );

    let quit_bound = StopBounds {
        quit: Some(Duration::from_secs(10)),
        term: Duration::from_secs(5),
        kill: Duration::from_secs(5),
    };
    let started = Instant::now();
    let outcome = stop(&mut child, &quit_bound).expect("the stop ladder runs");
    let elapsed = started.elapsed();

    assert!(
        matches!(outcome, StopOutcome::Exited { status } if status.code == Some(0)),
        "QUIT ends the engine cleanly: {outcome:?}"
    );
    assert!(
        elapsed < Duration::from_secs(10),
        "the QUIT rung answered within its bound: {elapsed:?}"
    );
    assert!(
        child.stdin_mut().is_none(),
        "the QUIT rung closed stdin: the engine saw its EOF"
    );
    let log = fs::read_to_string(child.log_path()).expect("the log is readable");
    assert!(
        log.contains("quitting"),
        "the engine answered the QUIT in its log: {log}"
    );
    assert!(
        wait_until(|| reaped(pid), Duration::from_secs(10)),
        "the child is reaped"
    );

    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// A child that already ended answers its status at once: the ladder
/// signals nothing (Python: `close` on an ended engine, `process.py`
/// L2199's `poll()` check).
#[test]
fn an_already_ended_child_answers_its_status() {
    let dir = scratch_dir("stop_ended");
    let req = SpawnRequest::new(
        vec![script("early_exit.sh").to_string_lossy().into_owned(), "5".to_string()],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the child spawns");
    let pid = child.pid();
    child
        .wait_bounded(Duration::from_secs(10))
        .expect("the wait is bounded")
        .expect("the child exits early");

    let ladder = StopBounds {
        quit: Some(Duration::from_secs(5)),
        term: Duration::from_secs(5),
        kill: Duration::from_secs(5),
    };
    let outcome = stop(&mut child, &ladder).expect("the stop ladder runs");
    assert!(
        matches!(outcome, StopOutcome::Exited { status } if status.code == Some(5)),
        "the ended child's status is the answer: {outcome:?}"
    );
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// The HTTP child's ladder has no QUIT rung to wait on: with a null stdin
/// the QUIT step is skipped at once (there is nothing to write), so TERM
/// ends the child within the TERM bound, not the QUIT bound (the generic
/// child has no stdin, plan §6 P1; Python: the QUIT write's failure falls
/// to `terminate()`, `process.py` L2205-2206).
#[test]
fn the_http_child_ladder_skips_the_quit_rung_at_once() {
    let dir = scratch_dir("stop_noquit");
    let req = SpawnRequest::new(
        vec![script("sleeper.sh").to_string_lossy().into_owned()],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the child spawns");
    let pid = child.pid();
    let ladder = StopBounds {
        quit: Some(Duration::from_secs(10)),
        term: Duration::from_secs(5),
        kill: Duration::from_secs(5),
    };
    let started = Instant::now();
    let outcome = stop(&mut child, &ladder).expect("the stop ladder runs");
    let elapsed = started.elapsed();
    assert!(
        matches!(outcome, StopOutcome::Exited { .. }),
        "TERM ends the child: {outcome:?}"
    );
    assert!(
        elapsed < Duration::from_secs(10),
        "the QUIT step was skipped, not waited out: {elapsed:?}"
    );
    assert!(
        wait_until(|| reaped(pid), Duration::from_secs(10)),
        "the child is reaped"
    );
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// The leader's death is not the engine's (review B1): a forked worker that
/// ignores TERM - the `vLLM`/`SGLang` tensor-parallel worker stuck in CUDA
/// teardown the module exists for (plan §6 P1) - keeps the VRAM, and the
/// ladder must KILL the group before it answers. The Python signals the
/// child alone (`process.py` L2206-2211), so this is the Rust's own half.
///
/// The worker installs its trap and renames its own pid into the pid file
/// before the ready marker is written, so TERM never races the trap and the
/// marker implies a whole pid file.
#[test]
fn a_worker_that_ignores_term_is_killed_before_the_ladder_answers() {
    let dir = scratch_dir("stop_worker");
    let pid_file = dir.join("worker.pid");
    let ready = dir.join("worker.ready");
    let req = SpawnRequest::new(
        vec![
            script("fork_ignore_term.sh").to_string_lossy().into_owned(),
            pid_file.to_string_lossy().into_owned(),
            ready.to_string_lossy().into_owned(),
        ],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the forking child spawns");
    let pid = child.pid();

    assert!(
        wait_until(|| ready.exists(), Duration::from_secs(10)),
        "the worker installs its TERM trap"
    );
    let worker = read_pid(&pid_file);

    // The tree holds the worker while the leader is still its parent: once
    // the leader is reaped the worker reparents and the ppid link is lost,
    // which is why the ladder reads the tree before its first signal.
    let tree = read_tree(pid).expect("the tree reads");
    assert!(tree.contains(&pid), "the leader is in its own tree: {tree:?}");
    assert!(
        tree.contains(&worker),
        "the forked worker is in the tree, or the router sees it as an outside process: {tree:?}"
    );

    let bounds = StopBounds {
        quit: None,
        term: Duration::from_secs(2),
        kill: Duration::from_secs(5),
    };
    let outcome = stop(&mut child, &bounds).expect("the stop ladder runs");
    assert!(
        matches!(outcome, StopOutcome::Killed { status } if status.signal == Some(15)),
        "the leader ended on TERM with its status, but its TERM-ignoring worker \
         outlived it and was KILLed with the group at the leader's exit \
         (decision A): the ladder answers Killed: {outcome:?}"
    );
    assert!(
        wait_until(|| gone(worker), Duration::from_secs(10)),
        "the TERM-ignoring worker is gone before the ladder answers: answering \
         while it holds the VRAM lets the router reuse the card (review B1)"
    );
    assert!(
        wait_until(|| reaped(pid), Duration::from_secs(10)),
        "the child is reaped"
    );

    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "no descendant survived: {tree:?}");
}

/// A worker that left the process group (review B1's tree half, review
/// B5's ESRCH): `setsid` takes it out of the group, so a signal to the group
/// cannot reach it and only the tree - read before the first signal - finds
/// it. And once the leader is reaped the group is empty, so the KILL rung's
/// signal to the group answers ESRCH, which is "gone" and not an error:
/// `kill(2)` answers ESRCH where `std` maps only ENOENT to
/// `ErrorKind::NotFound` (`man 2 kill`, `man 3 errno`).
#[test]
fn a_worker_outside_the_group_is_ended_and_an_empty_group_is_not_an_error() {
    let dir = scratch_dir("stop_setsid");
    let pid_file = dir.join("worker.pid");
    let ready = dir.join("worker.ready");
    let req = SpawnRequest::new(
        vec![
            script("fork_setsid.sh").to_string_lossy().into_owned(),
            pid_file.to_string_lossy().into_owned(),
            ready.to_string_lossy().into_owned(),
        ],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the forking child spawns");
    let pid = child.pid();

    assert!(
        wait_until(|| ready.exists(), Duration::from_secs(10)),
        "the worker is up"
    );
    let worker = read_pid(&pid_file);
    let tree = read_tree(pid).expect("the tree reads");
    assert!(
        tree.contains(&worker),
        "the worker that left the group is still in the tree: {tree:?}"
    );

    let bounds = StopBounds {
        quit: None,
        term: Duration::from_secs(2),
        kill: Duration::from_secs(5),
    };
    let outcome = stop(&mut child, &bounds)
        .expect("the stop ladder runs: a group that is already gone answers ESRCH, which is gone");
    assert!(
        matches!(outcome, StopOutcome::Exited { status } if status.signal == Some(15)),
        "the leader ended on TERM: {outcome:?}"
    );
    assert!(
        wait_until(|| gone(worker), Duration::from_secs(10)),
        "the worker outside the group is ended by the tree's KILL, or it keeps \
         the card forever (review B1)"
    );
    assert!(
        wait_until(|| reaped(pid), Duration::from_secs(10)),
        "the child is reaped"
    );

    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "no descendant survived: {tree:?}");
}

/// Review R3, decision A: `reap()` - the liveness poll - reaps the leader
/// early, and its KILL to the group at the leader's exit is what ends this
/// test's in-group worker: the leader is reaped *before* the ladder runs, so
/// the worker is dead before `stop` is even called and the ladder never
/// reaches its verified-member path - the rung after an early reap is
/// `a_setsid_worker_is_left_to_the_ladders_rungs_by_the_leaders_exit_kill`
/// in `process_p1_spawn.rs`. What this test guards is decision A: the stop
/// answers `Killed` carrying the leader's own status, because the group KILL
/// at the leader's exit reached a member - remove that group KILL and the
/// outcome flips to `Exited`.
#[test]
fn a_leader_reaped_before_the_ladder_still_loses_its_worker() {
    use std::io::Write as _;

    let dir = scratch_dir("stop_reaped_leader");
    let pid_file = dir.join("worker.pid");
    let ready = dir.join("worker.ready");
    let mut req = SpawnRequest::new(
        vec![
            script("fork_crash.sh").to_string_lossy().into_owned(),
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
    let tree = read_tree(pid).expect("the tree reads");
    assert!(
        tree.contains(&worker),
        "the worker is in the tree while the leader is its parent: {tree:?}"
    );

    // The leader is reaped before the ladder runs: from here on its pid and
    // its group id are numbers the kernel may hand to a stranger, and the
    // worker has reparented so the tree cannot be read again.
    assert!(
        child.reap().expect("the poll is bounded").is_none(),
        "the leader is still holding on its stdin read, so the tree was read \
         while it was the worker's parent"
    );
    // Release the leader: the tree above was read while it still held. A
    // short write to a fresh pipe does not block. The wait below is where
    // the worker dies: the reap that finds the leader's exit KILLs the group
    // before it reaps, so the in-group worker is dead before `stop` runs and
    // the ladder never signals it.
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

    let bounds = StopBounds {
        quit: None,
        term: Duration::from_secs(2),
        kill: Duration::from_secs(5),
    };
    let outcome = stop(&mut child, &bounds).expect("the stop ladder runs");
    assert!(
        matches!(outcome, StopOutcome::Killed { .. }),
        "the worker shared the leader's group and the KILL at the leader's \
         exit reached it, so the stop answers Killed (decision A) - the \
         leader's own status is still what the Killed carries: {outcome:?}"
    );
    assert!(
        wait_until(|| gone(worker), Duration::from_secs(10)),
        "the worker of the old group is ended - the group KILL at the \
         leader's exit, run by the reap inside the wait above, reached it - \
         or it keeps the card forever (review R3)"
    );
    assert!(
        wait_until(|| reaped(pid), Duration::from_secs(10)),
        "the child is reaped"
    );

    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "no descendant survived: {tree:?}");
}

/// The TERM grace belongs to the leader (decision A): the leader ignores
/// TERM only while it forks its member, so the member keeps the IGNORED
/// disposition, and the leader then resets its own trap - a signal to the
/// group ends the leader and not the member. The leader's exit ends its
/// group at once, so `stop` answers Killed (the pre-reap `KILL` reached a
/// member other than the leader) and the member is gone within 2 s - a
/// worker outliving its leader is an orphan holding VRAM.
#[test]
fn a_leader_that_ends_on_term_kills_the_member_that_outlived_it() {
    let dir = scratch_dir("stop_member_outlives");
    let member_file = dir.join("member.pid");
    let cmd = format!(
        "trap \"\" TERM; sleep 300 & echo $! > {}; trap - TERM; wait",
        member_file.display()
    );
    let req = SpawnRequest::new(
        vec!["sh".to_string(), "-c".to_string(), cmd],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the leader spawns");
    let pid = child.pid();

    // The member writes its pid a moment after the fork: wait until the
    // file exists AND parses, so the stop never runs on an unwritten file.
    assert!(
        wait_until(
            || fs::read_to_string(&member_file).is_ok_and(|text| text.trim().parse::<u32>().is_ok()),
            Duration::from_secs(10)
        ),
        "the member records its pid"
    );
    let member = read_pid(&member_file);

    let bounds = StopBounds {
        quit: None,
        term: Duration::from_secs(2),
        kill: Duration::from_secs(2),
    };
    let outcome = stop(&mut child, &bounds).expect("the stop ladder runs");
    assert!(
        matches!(outcome, StopOutcome::Killed { .. }),
        "the leader died on TERM but its group still held the TERM-ignoring \
         member, and the KILL at the leader's exit ended it: {outcome:?}"
    );
    assert!(
        wait_until(|| gone(member), Duration::from_secs(2)),
        "the member that outlived its leader is gone from /proc within 2 s"
    );
    assert!(
        wait_until(|| reaped(pid), Duration::from_secs(10)),
        "the leader is reaped"
    );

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

/// Review S1: every liveness decision in `stop` reads the handle's CURRENT
/// members - the list the leader's exit path harvests into (review E2-SNAP)
/// and the throttled tree read keeps fresh, both of which run INSIDE the
/// ladder's own `reap` and `wait_bounded` calls - and not one copy taken
/// before the first signal. A member the ladder gains while it waits is in
/// the live list only from then on: with the one early copy `gone` answers
/// true for the reaped leader, no rung runs, and `stop` answers `Exited`
/// while the member lives.
///
/// The staged member is the deterministic shape of that case, and the
/// end-to-end EPERM case it stands in for is NOT testable: a harvested
/// worker is in the group, the exit `KILL` ends every in-group worker (a
/// stopped one included - the `KILL` reaches a stopped task on this kernel),
/// and EPERM cannot be produced from a test. So the worker is forked mid
/// ladder - during the QUIT rung's wait, two seconds past the ladder's first
/// tree read - and the tree read inside those waits' polls adds it to the
/// live list: the same "members added while the ladder waits" the fix reads
/// live. It leaves the group (`setsid`) and ignores TERM, so no group signal
/// reaches it and it outlives the leader's TERM: the only way `stop` ends it
/// is through the member the live list gained. With the one early copy this
/// test fails: the worker is alive when `stop` answers `Exited`.
#[test]
fn a_worker_forked_during_the_ladder_is_ended_before_it_answers() {
    let dir = scratch_dir("stop_mid_ladder_worker");
    let pid_file = dir.join("worker.pid");
    // The leader holds two seconds - past the ladder's first tree read - then
    // forks a worker that leaves the group (setsid), ignores TERM and sleeps;
    // the leader itself keeps TERM's default disposition, so the TERM rung's
    // group signal ends it. The QUIT rung's bound is the window the worker is
    // forked in: the leader never reads its stdin, so the rung writes and
    // waits the bound out, and the polls inside that wait are where the
    // worker joins the snapshot.
    let cmd = format!(
        "sleep 2; setsid sh -c 'echo $$ > {}; trap \"\" TERM; exec sleep 300' & exec sleep 3600",
        pid_file.display()
    );
    let mut req = SpawnRequest::new(
        vec!["sh".to_string(), "-c".to_string(), cmd],
        dir.join("logs"),
        "replica-0",
    );
    req.stdin = Stdin::Piped;
    let mut child = spawn(&req).expect("the forking child spawns");
    let leader = child.pid();

    let bounds = StopBounds {
        quit: Some(Duration::from_secs(5)),
        term: Duration::from_secs(2),
        kill: Duration::from_secs(2),
    };
    let outcome = stop(&mut child, &bounds).expect("the stop ladder runs");
    assert!(
        matches!(outcome, StopOutcome::Exited { status } if status.signal == Some(15)),
        "the leader ended on TERM and its status is the answer: {outcome:?}"
    );

    // The worker joined the snapshot while the QUIT rung waited: it is in the
    // live list - the members `stop` must check (review S1).
    assert!(
        wait_until(
            || fs::read_to_string(&pid_file).is_ok_and(|text| text.trim().parse::<u32>().is_ok()),
            Duration::from_secs(10)
        ),
        "the worker recorded its pid"
    );
    let worker = read_pid(&pid_file);
    assert!(
        child.members().iter().any(|member| member.pid == worker),
        "the worker forked during the ladder is in the members: {:?}",
        child.members()
    );
    assert!(
        wait_until(|| gone(worker), Duration::from_secs(10)),
        "the worker forked during the QUIT rung is ended before the ladder \
         answers: it ignores TERM and left the group, so only the KILL rung \
         through the snapshot reaches it - with the one copy taken before the \
         first signal, stop answers Exited while this worker lives (review S1)"
    );
    assert!(
        wait_until(|| reaped(leader), Duration::from_secs(10)),
        "the leader is reaped"
    );
}

/// The async entry (review B8): `Backend::unload` is a future and one ladder
/// run blocks for up to `quit + term + kill` - 60 s at the engine's bounds,
/// 340 s with `QUIT_DISK_S` - so calling [`stop`] from it holds a tokio worker
/// for that long. [`stop_async`] runs the same ladder on a blocking-pool
/// thread and hands the handle back with the answer, which the caller still
/// owes the death note (`process.py` L2176-2183's `reap`).
#[tokio::test]
async fn the_async_ladder_answers_and_hands_the_handle_back() {
    let dir = scratch_dir("stop_async");
    let req = SpawnRequest::new(
        vec![script("sleeper.sh").to_string_lossy().into_owned()],
        dir.join("logs"),
        "replica-0",
    );
    let child = spawn(&req).expect("the child spawns");
    let pid = child.pid();
    let bounds = StopBounds {
        quit: None,
        term: Duration::from_secs(5),
        kill: Duration::from_secs(5),
    };

    let (child, outcome) = stop_async(child, bounds).await.expect("the async ladder runs");

    assert!(
        matches!(outcome, StopOutcome::Exited { .. }),
        "TERM ends the child: {outcome:?}"
    );
    assert!(
        wait_until(|| reaped(pid), Duration::from_secs(10)),
        "the child is reaped"
    );
    assert_eq!(child.pid(), pid, "the same engine came back");

    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// The bare KILL runs the last rung alone, so the TERM grace is not spent:
/// the child that ignores TERM (the same scripted shell as the ladder's
/// first test) dies on the KILL well under the `TERM_S` rung the full ladder
/// would wait out first. Python: `discard`'s `proc.kill()` (P697-702) gives
/// the process nothing to ignore.
#[test]
fn kill_bounded_ends_a_term_ignoring_child_well_under_the_term_bound() {
    let dir = scratch_dir("kill_ignore");
    let ready = dir.join("ready");
    let req = SpawnRequest::new(
        vec![
            script("ignore_term.sh").to_string_lossy().into_owned(),
            ready.to_string_lossy().into_owned(),
        ],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the TERM-ignoring child spawns");
    let pid = child.pid();
    assert!(
        wait_until(|| ready.exists(), Duration::from_secs(10)),
        "the child installs its TERM trap"
    );

    let started = Instant::now();
    let outcome = kill_bounded(&mut child, Duration::from_secs(5)).expect("the bare KILL runs");
    let elapsed = started.elapsed();

    assert!(
        matches!(outcome, StopOutcome::Killed { status } if status.signal == Some(9)),
        "the KILL ends the TERM-ignoring child: {outcome:?}"
    );
    assert!(
        elapsed < Duration::from_secs(bounds::TERM_S / 2),
        "no TERM rung runs before the KILL, so the answer comes well under the \
         {} s TERM rung the full ladder spends first: {elapsed:?}",
        bounds::TERM_S,
    );
    assert!(wait_until(|| gone(pid), Duration::from_secs(10)), "the child is gone");
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// The bare KILL of a child that already ended answers its status at once,
/// exactly as the ladder does there (`an_already_ended_child_answers_its_status`
/// on the same scripted shell): nothing is signalled and nothing is waited.
#[test]
fn kill_bounded_answers_the_status_of_an_already_exited_child() {
    let dir = scratch_dir("kill_ended");
    let req = SpawnRequest::new(
        vec![script("early_exit.sh").to_string_lossy().into_owned(), "5".to_string()],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the child spawns");
    let pid = child.pid();
    child
        .wait_bounded(Duration::from_secs(10))
        .expect("the wait is bounded")
        .expect("the child exits early");

    let started = Instant::now();
    let outcome = kill_bounded(&mut child, Duration::from_secs(5)).expect("the bare KILL runs");
    let elapsed = started.elapsed();

    assert!(
        matches!(outcome, StopOutcome::Exited { status } if status.code == Some(5)),
        "the ended child's status is the answer, as stop() gives it: {outcome:?}"
    );
    assert!(
        elapsed < Duration::from_secs(1),
        "an ended child hangs on no rung: {elapsed:?}"
    );
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// The `discard` case (P697-702): the checkpoint driver froze the engine
/// where it sleeps, so it runs no signal - and SIGKILL reaches a stopped
/// process too. A TERM rung before the KILL would only leave a TERM pending
/// for whatever the freeze wakes into (the module doc's reason for the bare
/// KILL), so this child stops itself and never wakes.
#[test]
fn kill_bounded_kills_a_child_frozen_by_sigstop() {
    let dir = scratch_dir("kill_stopped");
    let pid_file = dir.join("stopped.pid");
    // The shell records its pid, then freezes itself: the `sleep 300` is
    // never reached while the SIGSTOP holds, and KILL ends the shell where
    // it stands.
    let cmd = format!("echo $$ > {}; kill -STOP $$; sleep 300", pid_file.display());
    let req = SpawnRequest::new(
        vec!["sh".to_string(), "-c".to_string(), cmd],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the frozen child spawns");
    let pid = child.pid();
    assert!(
        wait_until(
            || fs::read_to_string(&pid_file).is_ok_and(|text| text.trim().parse::<u32>().is_ok()),
            Duration::from_secs(10)
        ),
        "the child records its pid"
    );

    let started = Instant::now();
    let outcome = kill_bounded(&mut child, Duration::from_secs(5)).expect("the bare KILL runs");
    let elapsed = started.elapsed();

    assert!(
        matches!(outcome, StopOutcome::Killed { status } if status.signal == Some(9)),
        "SIGKILL ends a stopped process: {outcome:?}"
    );
    assert!(
        elapsed < Duration::from_secs(bounds::TERM_S / 2),
        "no TERM waits on a process that cannot run it: {elapsed:?}",
    );
    assert!(wait_until(|| gone(pid), Duration::from_secs(10)), "the child is gone");
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// P1-F1: the stop ladder sends one TERM per process. This fake engine's
/// leader and forked worker each record the TERM they receive; the leader
/// waits briefly before exiting so the worker records its own TERM too.
#[test]
fn a_fake_engine_sees_one_term_per_process() {
    let dir = scratch_dir("term_once");
    let log = dir.join("terms.log");
    let ready = dir.join("worker.ready");
    let req = SpawnRequest::new(
        vec![
            "python3".to_string(),
            script("term_once.py").to_string_lossy().into_owned(),
            log.to_string_lossy().into_owned(),
            ready.to_string_lossy().into_owned(),
        ],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the fake engine spawns");
    let leader = child.pid();
    assert!(
        wait_until(|| ready.exists(), Duration::from_secs(10)),
        "the worker installs its TERM handler"
    );
    let worker: u32 = fs::read_to_string(&ready)
        .expect("the worker writes its pid")
        .trim()
        .parse()
        .expect("the worker's file holds a pid");
    assert_ne!(leader, worker, "the worker is a separate process");

    let bounds = StopBounds {
        quit: None,
        term: Duration::from_secs(5),
        kill: Duration::from_secs(5),
    };
    let outcome = stop(&mut child, &bounds).expect("the stop ladder runs");
    assert!(
        matches!(outcome, StopOutcome::Exited { .. }),
        "the fake engine ends on TERM: {outcome:?}"
    );
    assert!(
        wait_until(|| gone(worker), Duration::from_secs(10)),
        "the worker is gone"
    );
    assert!(
        wait_until(|| reaped(leader), Duration::from_secs(10)),
        "the leader is reaped"
    );

    let text = fs::read_to_string(&log).expect("the TERM log reads");
    let logged: Vec<u32> = text
        .lines()
        .map(|line| line.trim().parse().expect("the log holds pids"))
        .collect();
    let leader_terms = logged.iter().filter(|&&pid| pid == leader).count();
    let worker_terms = logged.iter().filter(|&&pid| pid == worker).count();
    assert_eq!(leader_terms, 1, "the leader gets one TERM: {logged:?}");
    assert_eq!(worker_terms, 1, "the worker gets one TERM: {logged:?}");
    assert_eq!(logged.len(), 2, "only the two engine processes got TERM: {logged:?}");

    let tree = read_tree(leader).expect("the tree reads");
    assert_eq!(tree, vec![leader], "the ladder leaves no descendant: {tree:?}");
}
