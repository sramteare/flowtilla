//! LC5-F1 (plan row LC5-F1, integrator decision 2026-12-10): the engine
//! registry - the forced stop and `KillTree` act on exactly the engine
//! children the supervisor spawned, not on the "direct child that leads its
//! own process group" guess. (P1) a reparented or daemonized engine worker
//! is never missed; (P3) a non-engine child in its own group is never
//! killed.
//!
//! Every test signals only processes it spawned itself, waits with a bound
//! (poll `/proc`, at most ~2 s), and cleans up through its own handles on
//! failure. Never `pkill`, never kill by name.

// A test may expect: the children it starts are its own scripted shells,
// and a child that will not start is a bug in the test, not a case to
// answer for.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use flowtilla_engine::process::registry::{
    drop_registry_owner_for_test, kill_all, kill_engine, live_leaders, NotRegistered,
};
use flowtilla_engine::process::spawn::{spawn, SpawnRequest, Supervised};

/// The bound every registry call in these tests waits with (the owner
/// answers in microseconds; the bound stands in for one that never answers).
const BOUND: Duration = Duration::from_secs(2);

/// The scratch directory of ONE test under `logs/tmp/` (the task rule: no
/// /tmp, no /dev/null; `logs/` is git-ignored), removed and re-created fresh.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/lc5f1_registry")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The state letter of `/proc/<pid>/stat` - the first field after the LAST
/// `)` (`proc(5)`) - `None` when the process is gone.
fn proc_state(pid: u32) -> Option<char> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let after_comm = stat.rfind(')')? + 1;
    stat[after_comm..].split_whitespace().next()?.chars().next()
}

/// True while `pid` names a process that is not a zombie: a zombie has
/// already exited and answers no signal with an effect.
fn alive(pid: u32) -> bool {
    proc_state(pid).is_some_and(|state| state != 'Z')
}

/// Polls `cond` every 20 ms until it answers true or `bound` expires; the
/// answer says whether the condition held within the bound.
fn wait_for(cond: impl Fn() -> bool, bound: Duration) -> bool {
    let until = Instant::now() + bound;
    loop {
        if cond() {
            return true;
        }
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Waits up to ~2 s for `pid` to be no live process (gone or a zombie).
fn wait_until_dead(pid: u32) -> bool {
    wait_for(|| !alive(pid), BOUND)
}

/// Spawns an engine through the supervisor - so the registry holds it - and
/// hands the handle back.
fn spawn_engine(dir: PathBuf, argv: Vec<String>, log_name: &str) -> Supervised {
    spawn(&SpawnRequest::new(argv, dir, log_name)).expect("the engine spawns")
}

/// Waits up to `bound` for the first integer line of `path` (the worker's
/// pid, echoed by the engine's script into its log) and answers it.
fn wait_for_pid_in(path: &Path, bound: Duration) -> u32 {
    let until = Instant::now() + bound;
    loop {
        if let Ok(text) = fs::read_to_string(path) {
            if let Some(pid) = text.lines().find_map(|line| line.trim().parse::<u32>().ok()) {
                return pid;
            }
        }
        assert!(
            Instant::now() < until,
            "the worker's pid appears in {} within the bound",
            path.display()
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The engine whose leader forks a worker into its own group and then exits
/// (`sh -c 'sleep 30 & echo $!; exit 0'`): the worker's pid is echoed into
/// the engine's log (the default stdout - a pipe would stay open through the
/// worker and block the read) and read back here. The leader is a zombie by
/// the time the test signals anything, and the worker has reparented to init
/// while still carrying the group - the reparented worker of (P1).
fn reparented_engine(dir: PathBuf, log_name: &str) -> (Supervised, u32) {
    let log_path = dir.join(format!("{log_name}.log"));
    let request = SpawnRequest::new(
        vec!["sh".into(), "-c".into(), "sleep 30 & echo $!; exit 0".into()],
        dir,
        log_name,
    );
    let engine = spawn(&request).expect("the engine spawns");
    let worker_pid = wait_for_pid_in(&log_path, BOUND);
    (engine, worker_pid)
}

/// (P1, test a): a reparented worker - the engine's leader forks a worker
/// into the same group and then exits, so the worker reparents to init - is
/// ended by `kill_all`: the leader's registry entry still carries the group
/// while the zombie leader pins it, and the rung's group signal reaches the
/// worker no tree read can find again.
#[test]
fn a_reparented_worker_is_ended_by_kill_all() {
    let dir = scratch("a_reparented_worker");
    let (engine, worker_pid) = reparented_engine(dir, "lc5f1_a_reparented");
    let leader_pid = engine.pid();
    assert!(
        wait_for(|| proc_state(leader_pid) == Some('Z'), BOUND),
        "the leader exits and shows as a zombie within the bound"
    );
    assert!(alive(worker_pid), "the forked worker is alive before the kill");
    let report = kill_all(BOUND);
    let dead = wait_until_dead(worker_pid);
    drop(engine);
    assert!(
        dead,
        "the reparented worker is ended by kill_all (P1): no tree read's \
         business any more, the leader's entry reaches it"
    );
    assert!(report.killed >= 1, "the engine counts as killed: {report:?}");
}

/// (P3, test b): a non-engine child of the test process in its own process
/// group - `Command::new("sleep").process_group(0)`, NOT through the
/// supervisor, so it registered nothing - survives `kill_all`: the forced
/// stop selects by provenance, not by the pgid guess. The test ends the
/// child itself through its own `Child` afterwards.
#[test]
fn a_non_engine_child_in_its_own_group_survives_kill_all() {
    let mut stranger = Command::new("sleep")
        .arg("30")
        .process_group(0)
        .spawn()
        .expect("the stranger `sleep 30` spawns");
    let pid = stranger.id();
    let report = kill_all(BOUND);
    // A wrong signal has time to show before the liveness reading.
    std::thread::sleep(Duration::from_millis(200));
    let alive_after = alive(pid);
    stranger.kill().expect("the test ends its own stranger");
    stranger.wait().expect("the test reaps its own stranger");
    assert!(
        alive_after,
        "a non-engine child in its own group survives kill_all (P3): it registered nothing"
    );
    assert_eq!(report.engines, 0, "nothing was registered: {report:?}");
    assert_eq!(report.killed, 0, "nothing was killed: {report:?}");
}

/// (test c): `kill_engine` on an unregistered pid answers `NotRegistered`
/// and signals nothing - the process is still alive afterwards. The pid is
/// engine-shaped (a direct child in its own group) so the refusal is about
/// provenance, not about the shape of the number.
#[test]
fn kill_engine_refuses_an_unregistered_pid_and_signals_nothing() {
    let mut stranger = Command::new("sleep")
        .arg("30")
        .process_group(0)
        .spawn()
        .expect("the stranger `sleep 30` spawns");
    let pid = stranger.id();
    let answer = kill_engine(pid, BOUND);
    std::thread::sleep(Duration::from_millis(200));
    let alive_after = alive(pid);
    stranger.kill().expect("the test ends its own stranger");
    stranger.wait().expect("the test reaps its own stranger");
    assert!(
        matches!(answer, Err(NotRegistered)),
        "an unregistered pid is refused, never guessed: {answer:?}"
    );
    assert!(alive_after, "the refused process is still alive");
}

/// (test d): a reaped engine is gone from `live_leaders` - `reap`
/// deregisters it (rule 2), so the forced stop no longer has an engine of
/// the supervisor's to find there.
#[test]
fn a_reaped_engine_is_gone_from_live_leaders() {
    let dir = scratch("d_reaped");
    let mut engine = spawn_engine(dir, vec!["sh".into(), "-c".into(), "exit 0".into()], "lc5f1_d_reaped");
    let pid = engine.pid();
    assert!(
        live_leaders().unwrap_or_default().contains(&pid),
        "the registered engine leads before the reap: {:?}",
        live_leaders()
    );
    assert!(
        wait_for(|| proc_state(pid) == Some('Z'), BOUND),
        "the engine exits and shows as a zombie within the bound"
    );
    let status = engine.reap().expect("the reap answers").expect("the engine ended");
    assert!(status.success(), "the engine exited 0: {status:?}");
    assert!(
        !live_leaders().unwrap_or_default().contains(&pid),
        "a reaped engine is gone from live_leaders (rule 2)"
    );
}

/// (test e, rule 3): a zombie leader with a live worker - the engine counts
/// as killed when the worker dies: "a zombie leader alone is no kill, a
/// zombie leader with a live member killed IS a kill". The worker dies by
/// the rung's group signal while the zombie leader still pins the group.
#[test]
fn a_zombie_leader_with_a_live_worker_counts_as_killed() {
    let dir = scratch("e_zombie_leader");
    let (engine, worker_pid) = reparented_engine(dir, "lc5f1_e_zombie");
    let leader_pid = engine.pid();
    assert!(
        wait_for(|| proc_state(leader_pid) == Some('Z'), BOUND),
        "the leader exits and shows as a zombie within the bound"
    );
    assert!(alive(worker_pid), "the worker is alive before the kill");
    let report = kill_all(BOUND);
    let dead = wait_until_dead(worker_pid);
    drop(engine);
    assert!(dead, "the zombie leader's live worker dies");
    assert_eq!(
        report.killed, 1,
        "a zombie leader with a live member killed IS a kill: {report:?}"
    );
}

/// (test f, rule 4): a spawn racing `kill_all` ends dead. `kill_all` CLOSES
/// the registry - an engine that registers after it began is killed at
/// registration and the registration answers so: the spawn reports the
/// stopping error and no process of it is left.
#[test]
fn a_spawn_racing_kill_all_ends_dead() {
    let dir = scratch("f_spawn_race");
    // `kill_all` first: it closes the registry (rule 4). The registry holds
    // nothing yet - this test spawned no engine before it.
    let report = kill_all(BOUND);
    assert_eq!(report.engines, 0, "the registry starts empty: {report:?}");
    // Now the spawn that races the closed registry: it registers after
    // `kill_all` began, so it is ended at registration and the spawn answers
    // the stopping error.
    let request = SpawnRequest::new(vec!["sleep".into(), "30".into()], dir, "lc5f1_f_race");
    let raced = spawn(&request);
    // Under the right answer this is the stopping error, which names the
    // engine it ended. Under P3 (the registry stayed open) it is an Ok
    // handle to a live engine: take its pid and end it through the handle -
    // the drop signals it - so a failing assertion leaves no process behind.
    let (raced_pid, reported_stopping) = match raced {
        Ok(engine) => (engine.pid(), false),
        Err(err) => {
            let text = err.to_string();
            let pid: u32 = text
                .split_whitespace()
                .find_map(|word| word.parse().ok())
                .expect("the stopping error names the engine's pid");
            (pid, true)
        }
    };
    assert!(
        reported_stopping,
        "the spawn racing kill_all reports the stopping error (rule 4)"
    );
    assert!(
        wait_until_dead(raced_pid),
        "no process of the raced spawn is left (rule 4)"
    );
}

/// (test g, rule 5): the bound path. With the owner thread made unreachable
/// (the test-only hook drops its channel), `kill_all` falls back to the
/// engine leaders the supervisor recorded at spawn (review round 3), by
/// pidfd: it SIGKILLs the engine and reports it. Children of this test's own
/// that lead their own group but are no engine - a live one and a zombie -
/// are never touched and never listed: the fallback acts on engines only.
#[test]
fn kill_all_falls_back_when_the_owner_is_unreachable() {
    let dir = scratch("g_fallback");
    // A direct engine child through the supervisor: the fallback's walk
    // finds it as a direct child that leads its own group.
    let engine = spawn_engine(dir, vec!["sleep".into(), "30".into()], "lc5f1_g_fallback");
    let engine_pid = engine.pid();
    // A zombie leader of this test's own, in a group of its own, and a live
    // one: no engine, so the fallback must neither signal nor list them.
    let mut stranger = Command::new("sleep")
        .arg("30")
        .process_group(0)
        .spawn()
        .expect("the stranger's `sleep 30` spawns");
    let stranger_pid = stranger.id();
    let mut zombie = Command::new("sleep")
        .arg("30")
        .process_group(0)
        .spawn()
        .expect("the zombie's `sleep 30` spawns");
    let zombie_pid = zombie.id();
    zombie.kill().expect("the test ends its own zombie");
    assert!(
        wait_for(|| proc_state(zombie_pid) == Some('Z'), BOUND),
        "the zombie shows as a zombie within the bound"
    );
    // Make the owner unreachable: its channel is gone (rule 5). The engine
    // is already registered - the fallback reads /proc, not the registry.
    drop_registry_owner_for_test();
    let report = kill_all(BOUND);
    let engine_dead = wait_until_dead(engine_pid);
    drop(engine);
    zombie.wait().expect("the test reaps its own zombie");
    let stranger_alive = proc_state(stranger_pid).is_some_and(|state| state != 'Z');
    let _ = stranger.kill();
    let _ = stranger.wait();
    assert!(
        engine_dead,
        "the fallback SIGKILLs the direct engine child by pidfd (rule 5)"
    );
    assert_eq!(
        report.killed, 1,
        "the fallback reports the kill, never an empty report: {report:?}"
    );
    assert!(
        stranger_alive,
        "the fallback killed a live child that is no engine: {report:?}"
    );
    assert!(
        !report.refused.contains(&zombie_pid) && !report.refused.contains(&stranger_pid),
        "the fallback listed a child that is no engine: {report:?}"
    );
}
