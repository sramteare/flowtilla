use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use flowtilla_router::api::{serialize_ledger, AccountingHook, Hooks, KillHook, PersistHook, RamNeeds, Setup};

/// The bound [`KillTree::kill_counted`] gives the engine registry to answer
/// (LC5-F1, rule 6): the registry's owner thread signals and answers in
/// microseconds; the bound stands in for one that never answers - an owner
/// thread that is gone or wedged - so the actor's loop is never held past it.
const ENGINE_KILL_BOUND: Duration = Duration::from_secs(2);

/// The process ends the router asks for (`Effect::Kill`, design.md §4.1:
/// "only the actor kills"): the engine registry ends it
/// (`flowtilla_engine::process::registry::kill_engine`).
///
/// LC5-F1 (integrator decision 2026-12-10, plan row LC5-F1): the hook acts on
/// exactly the engine children the supervisor spawned - the registry holds a
/// pin on every leader and the member snapshot [`flowtilla_engine::process::spawn::spawn`]
/// registered - and not on the "direct child that leads its own process
/// group" guess: a reparented or daemonized engine worker is never missed
/// (its leader's registry entry carries the tree), and a non-engine child in
/// its own group is never killed (it registered nothing). The per-engine kill
/// is the stop ladder's last rung's set (`Supervised::rung` semantics, review
/// R3, R7): the leader by its pidfd, its group only while the group is still
/// the engine's, and every member whose start time still matches, by its own
/// pidfd.
///
/// The cheap guard stands in front of the registry (rule 6, defence in
/// depth): pid 0, pid 1, this process's own pid and own group are refused
/// with a log line and no signal - `0` would signal every process the caller
/// may signal, `1` is init, and the own pid or own group is the server
/// itself. An unregistered pid - a stranger, a gone pid, a pid the kernel
/// recycled to a stranger - is refused with a log line and no signal too:
/// the registry answers [`NotRegistered`](flowtilla_engine::process::registry::NotRegistered),
/// and nothing is signalled. A registry whose owner is gone answers the same
/// error, never a guess (rule 5). [`KillHook::kill`] - the router's actor
/// loop calls it, and the loop must not block (review M2) - never waits: it
/// hands the kill to the registry's owner thread and returns at once, and the
/// refusal is logged from there. [`KillTree::kill_counted`] waits for the
/// answer, bounded by [`ENGINE_KILL_BOUND`], for a caller that counts kills
/// and is not the actor loop. Neither panics.
///
/// What the old form could not do and this one does not either: a worker
/// that left its leader's group after the last tree read (`setsid` late) is
/// in no snapshot and no later read can find it - the follow-up is
/// `docs/followups.md` (R5: a subreaper or a cgroup per replica).
pub struct KillTree;

impl KillHook for KillTree {
    /// Fire and forget (review M2): the actor loop that calls this must not
    /// block (`flowtilla-router` `core_task`, "The hook must not block the
    /// loop"), so the kill goes to the registry's owner thread and this
    /// returns at once; a refusal is logged from the owner thread.
    fn kill(&self, pid: u32) {
        if refused_by_guard(pid) {
            return;
        }
        flowtilla_engine::process::registry::kill_engine_then(
            pid,
            Box::new(move |answer| {
                if answer.is_err() {
                    tracing::warn!(
                        "SIGKILL refused for {pid}: the engine registry holds no engine for it \
                         (a stranger, a gone pid, or an unreachable registry)"
                    );
                }
            }),
        );
    }
}

/// The cheap guard (rule 6, integrator decision 2026-12-10) as a pure answer:
/// `true` for the pids that must never be signalled, whatever the registry
/// would say - `0` is "every process the caller may signal" (and its group
/// form the caller's own group), `1` is init, and `own_pid` / `own_group` are
/// the server itself.
#[must_use]
pub fn guard_refuses(pid: u32, own_pid: u32, own_group: u32) -> bool {
    pid == 0 || pid == 1 || pid == own_pid || pid == own_group
}

/// [`guard_refuses`] against this process, with the log line of a refusal.
fn refused_by_guard(pid: u32) -> bool {
    let own_pid = std::process::id();
    let own_group = u32::try_from(rustix::process::getpgrp().as_raw_pid()).unwrap_or(0);
    let refused = guard_refuses(pid, own_pid, own_group);
    if refused {
        tracing::warn!("SIGKILL refused for {pid}: it may not be signalled (0, 1, or this process' own pid or group)");
    }
    refused
}

impl KillTree {
    /// [`KillHook::kill`] with its answer: `true` only when the SIGKILL
    /// reached a live process of an engine the supervisor registered. A
    /// refusal (the cheap guard, an unregistered pid, an unreachable
    /// registry) or an engine with nothing live left (a zombie leader alone,
    /// `serve/server.py:898-899 @ basalt 0db0a4faa` reports only an engine
    /// that was still running) answers `false`, so the stop's reap pass
    /// reports only kills that took effect.
    #[must_use]
    pub fn kill_counted(&self, pid: u32) -> bool {
        // The cheap guard first (rule 6, integrator decision 2026-12-10):
        // these pids signal nothing, whatever the registry would say -
        // defence in depth. `0` is "every process the caller may signal" and
        // its group form is the server's own group; `1` is init; the own pid
        // or own group is the server itself.
        if refused_by_guard(pid) {
            return false;
        }
        // The registry: the pid must be an engine the supervisor spawned.
        // An unregistered pid is refused with a log line and no signal
        // (rule 6); the registry's own signal refusals (a member the kernel
        // will not signal) answer `false` inside the engine crate.
        if let Ok(killed) = flowtilla_engine::process::registry::kill_engine(pid, ENGINE_KILL_BOUND) {
            killed
        } else {
            tracing::warn!(
                "SIGKILL refused for {pid}: the engine registry holds no engine for it \
                 (a stranger, a gone pid, or an unreachable registry)"
            );
            false
        }
    }
}

/// The pids of this process's DIRECT children, read from
/// `/proc/<own pid>/task/<tid>/children` - the union over the threads, sorted
/// and deduped. The Python's close loop killed `s.engine.proc` for every
/// engine it holds (`serve/server.py:891-894 @ basalt 0db0a4faa`) and
/// `lifeline.reap()` ended whatever engine the loop no longer holds
/// (898-899); this list was the Rust's first answer to the same question.
///
/// The list is the SEAM only: it signals nothing. LC5-F1 (integrator
/// decision 2026-12-10): the forced stop no longer selects by this list -
/// [`flowtilla_engine::process::registry::kill_all`] ends exactly the
/// engines the supervisor spawned - but the shape is kept for the rule-5
/// fallback: when the registry's owner thread is unreachable, `kill_all`
/// walks this server's direct children that lead their own process group
/// (the same shape [`engine_child_pids`] filters) and signals them by
/// pidfd. A `/proc` that cannot be read answers the empty list: a force
/// then signals nothing and carries on.
#[must_use]
pub fn direct_child_pids() -> Vec<u32> {
    let mut pids: Vec<u32> = Vec::new();
    let Ok(tasks) = std::fs::read_dir(format!("/proc/{}/task", std::process::id())) else {
        return pids;
    };
    for task in tasks.flatten() {
        let Ok(text) = std::fs::read_to_string(task.path().join("children")) else {
            continue;
        };
        for word in text.split_whitespace() {
            if let Ok(pid) = word.parse::<u32>() {
                pids.push(pid);
            }
        }
    }
    pids.sort_unstable();
    pids.dedup();
    pids
}

/// The engines among this process's direct children: those that lead their
/// own process group. Every engine is spawned with `process_group(0)`
/// (`flowtilla-engine/src/process/spawn.rs`), so its pgid is its own pid; a
/// stray helper child normally runs in the server's group and is left alone.
/// Like [`direct_child_pids`], a seam only: it signals nothing. LC5-F1: the
/// forced stop selects by the registry's provenance instead (rule 6) - this
/// list and [`pgrp_of_stat`] remain only as the shape of the rule-5
/// fallback, which the registry's owner runs itself when its channel is
/// gone.
#[must_use]
pub fn engine_child_pids() -> Vec<u32> {
    direct_child_pids()
        .into_iter()
        .filter(|&pid| {
            std::fs::read_to_string(format!("/proc/{pid}/stat"))
                .ok()
                .and_then(|stat| pgrp_of_stat(&stat))
                == Some(pid)
        })
        .collect()
}

/// The process group of a `/proc/<pid>/stat` line: the third field after the
/// command name's closing `)` (state, ppid, pgrp - `proc(5)`), read after the
/// LAST `)` so a command name with `)` in it cannot shift the fields. Kept
/// for the rule-5 fallback's shape (rule 6); the engine crate's registry
/// reads the same field through [`flowtilla_engine::process::tree::identity`].
fn pgrp_of_stat(stat: &str) -> Option<u32> {
    let after_comm = stat.rfind(')')? + 1;
    stat.get(after_comm..)?.split_whitespace().nth(2)?.parse::<u32>().ok()
}

/// Where flowtilla keeps its OWN `ram-needs.json` ledger, read through the
/// given lookup: `XDG_CACHE_HOME` when it is set, non-blank and absolute
/// (the XDG base directory spec ignores a relative value) joined with
/// `flowtilla/ram-needs.json`; else `HOME` when non-blank joined with
/// `.cache/flowtilla/ram-needs.json`; else `None` - the server then runs
/// with no ledger file at all.
///
/// The path is flowtilla's own, an intentional divergence from the Python's
/// `cache_root()/ram-needs.json` (`serve/server.py:687`,
/// `serve/engine/modelfile.py:26` @ basalt 0db0a4faa): during parallel
/// operation both servers run at once, and a last-writer-wins rename onto a
/// shared path would drop the other server's records. The record format is
/// the same, so a one-time copy of the Python's file seeds this one at
/// cutover.
#[must_use]
pub fn ledger_path(var: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    let value = |name: &str| {
        var(name)
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
    };
    if let Some(xdg) = value("XDG_CACHE_HOME") {
        if Path::new(&xdg).is_absolute() {
            return Some(PathBuf::from(xdg).join("flowtilla").join("ram-needs.json"));
        }
    }
    value("HOME").map(|home| {
        PathBuf::from(home)
            .join(".cache")
            .join("flowtilla")
            .join("ram-needs.json")
    })
}

/// The counter behind the temp names of [`LedgerFile`]: one process may
/// persist twice before a rename lands, and two processes never share a
/// process id (the other half of the name).
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// The ledger seam (`Effect::PersistRamNeeds`, rule R4.4): [`serialize_ledger`]
/// written to one path exactly as the Python's `_write_ram_needs` does it
/// (`serve/router.py:237-251` @ basalt 0db0a4faa) - the parent dir created,
/// the text written to a unique temp file named
/// `.ram-needs.json.PID.COUNTER.tmp` (PID the process id, COUNTER a
/// process-wide counter) IN THE SAME DIRECTORY as the target, where a rename
/// is atomic, and the temp `rename`d over the target. Any error removes the
/// temp file and answers `Err` naming the path and the error; the core only
/// logs that (R4.4: a ledger that will not write must not fail a load).
pub struct LedgerFile {
    path: PathBuf,
}

impl LedgerFile {
    /// Write the ledger at `path`.
    #[must_use]
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }
}

impl PersistHook for LedgerFile {
    fn persist(&self, needs: &RamNeeds) -> Result<(), String> {
        write_atomic(&self.path, &serialize_ledger(&needs.ledger))
            .map_err(|err| format!("writing the RAM needs to {} failed ({err})", self.path.display()))
    }
}

/// The Python's `_write_ram_needs` (`serve/router.py:237-251
/// @ basalt 0db0a4faa`): create the parent dir, write `text` to a unique
/// temp file in the target's own directory, `rename` it over `path`; whatever
/// fails, the temp file is removed before the error comes back.
fn write_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    let temp = parent.unwrap_or_else(|| Path::new(".")).join(format!(
        ".ram-needs.json.{}.{}.tmp",
        std::process::id(),
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed),
    ));
    let done = (|| -> std::io::Result<()> {
        if let Some(parent) = parent {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&temp, text)?;
        std::fs::rename(&temp, path)
    })();
    if done.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    done
}

/// The start-up read of the ledger file (the Python's `_read_ram_needs`,
/// `serve/router.py:169-201` @ basalt 0db0a4faa), the text handed to
/// [`Setup::load_ledger`]: a missing file is no records and says nothing (the
/// Python's `FileNotFoundError` branch - the empty `Vec`), any other read
/// error answers one warning line naming the path and the error, and what
/// `load_ledger` makes of the text (its one corrupt warning line included)
/// comes back as-is. Must run before [`Setup::spawn`].
pub fn read_ledger(setup: &mut Setup, path: &Path) -> Vec<String> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        Err(err) => return vec![format!("warning: RAM needs file {} not read ({err})", path.display())],
    };
    setup.load_ledger(&path.display().to_string(), &text)
}

/// The machine hooks a production router runs with: [`KillTree`] for
/// `Effect::Kill`, and `Effect::PersistRamNeeds` to a [`LedgerFile`] when a
/// ledger path is given (from [`ledger_path`]) - without one the persist half
/// is the logging stand-in of [`Hooks::logging`] (it warns and writes
/// nothing), whose kill half is dropped here because the real one stands. The
/// accounting half is the caller's (TM10b-2a: the start-up wires the totals
/// registry, `telemetry::live_input::TotalsRegistry`, as the router's
/// `AccountingHook`).
#[must_use]
pub fn production_hooks(ledger: Option<PathBuf>, accounting: Arc<dyn AccountingHook>) -> Hooks {
    let persist: Arc<dyn PersistHook> = match ledger {
        Some(path) => Arc::new(LedgerFile::new(path)),
        None => Hooks::logging().persist,
    };
    Hooks {
        kill: Arc::new(KillTree),
        persist,
        accounting,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::io::Read;
    use std::os::unix::process::ExitStatusExt;

    use flowtilla_engine::process::spawn::{spawn, SpawnRequest, Stdout, Supervised};
    use flowtilla_router::api::Config;

    /// Spawn an engine through the supervisor - so the engine registry holds
    /// it (LC5-F1, rule 2) - and hand the handle back. The scratch log dir
    /// is the test's own under `logs/tmp/`.
    fn spawn_engine(dir: &Path, argv: Vec<String>, log_name: &str) -> Supervised {
        spawn(&SpawnRequest::new(argv, dir.to_path_buf(), log_name)).expect("the engine spawns")
    }

    /// The state letter of `/proc/<pid>/stat` - the first field after the
    /// LAST `)` (`proc(5)`) - `None` when the process is gone.
    fn proc_state(pid: u32) -> Option<char> {
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let after_comm = stat.rfind(')')? + 1;
        stat[after_comm..].split_whitespace().next()?.chars().next()
    }

    /// Waits up to `bound` for the first integer line of `path` (a pid the
    /// engine's script echoed into its log) and answers it.
    fn wait_for_pid_in(path: &Path, bound: Duration) -> u32 {
        let until = std::time::Instant::now() + bound;
        loop {
            if let Ok(text) = std::fs::read_to_string(path) {
                if let Some(pid) = text.lines().find_map(|line| line.trim().parse::<u32>().ok()) {
                    return pid;
                }
            }
            assert!(
                std::time::Instant::now() < until,
                "the pid appears in {} within the bound",
                path.display()
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// The scratch directory of ONE test under `logs/tmp/` (`lc5-` + the
    /// test's name), removed and re-created fresh.
    fn test_dir(name: &str) -> std::path::PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp").join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("logs/tmp holds the test dir");
        dir
    }

    /// Whether `dir` holds a leftover temp file of a ledger write.
    fn dir_has_tmp(dir: &Path) -> bool {
        std::fs::read_dir(dir)
            .expect("the test dir reads")
            .filter_map(Result::ok)
            .any(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
    }

    // `ledger_path`: an absolute `XDG_CACHE_HOME` wins, a relative one is
    // ignored (the XDG spec), a blank one falls back too, `HOME` alone gives
    // the cache path under it, and neither gives `None`.
    #[test]
    fn ledger_path_prefers_absolute_xdg_then_home() {
        let env = |pairs: &[(&str, &str)]| {
            let owned: Vec<(String, String)> = pairs
                .iter()
                .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
                .collect();
            move |key: &str| {
                owned
                    .iter()
                    .find(|(name, _)| name == key)
                    .map(|(_, value)| value.clone())
            }
        };
        assert_eq!(
            ledger_path(env(&[("XDG_CACHE_HOME", "/xdg/cache"), ("HOME", "/home/u")])),
            Some(PathBuf::from("/xdg/cache/flowtilla/ram-needs.json"))
        );
        assert_eq!(
            ledger_path(env(&[("XDG_CACHE_HOME", "relative/cache"), ("HOME", "/home/u")])),
            Some(PathBuf::from("/home/u/.cache/flowtilla/ram-needs.json"))
        );
        assert_eq!(
            ledger_path(env(&[("XDG_CACHE_HOME", "  "), ("HOME", "/home/u")])),
            Some(PathBuf::from("/home/u/.cache/flowtilla/ram-needs.json"))
        );
        assert_eq!(ledger_path(env(&[])), None);
    }

    // The ledger read at start rides the actor and lands back on disk:
    // `read_ledger` loads the file's two records with no warning, the stopped
    // core hands `ram_needs` to `LedgerFile::persist`, the written file
    // parses to the same JSON value as the input, and the directory holds no
    // temp file afterwards.
    #[tokio::test]
    async fn persisted_ledger_round_trips_through_the_actor() {
        let dir = test_dir("lc5-persisted_ledger_round_trips_through_the_actor");
        let input = dir.join("in.json");
        let text = "[\
            {\"pack\": \"/packs/a.gguf\", \"size_bytes\": 1024, \"cards\": [0], \"flags\": \"aaaa00000000\", \"need_mib\": 4096},\
            {\"pack\": \"/packs/b.gguf\", \"size_bytes\": 2048, \"cards\": [1, 2], \"flags\": \"bbbb11111111\", \"need_mib\": 8192}\
        ]";
        std::fs::write(&input, text).expect("the ledger text is written");
        let mut setup = Setup::new(Config::default());
        assert!(
            read_ledger(&mut setup, &input).is_empty(),
            "a good file answers no warning"
        );
        let handle = setup.spawn(
            BTreeMap::new(),
            None,
            production_hooks(None, Hooks::logging().accounting),
        );
        let core = handle.stop().await.expect("the actor hands the core back");
        let out = dir.join("out.json");
        LedgerFile::new(out.clone())
            .persist(&core.ram_needs)
            .expect("the ledger writes");
        let written = std::fs::read_to_string(&out).expect("the ledger file is there");
        let value = |t: &str| serde_json::from_str::<serde_json::Value>(t).expect("both texts are JSON");
        assert_eq!(value(&written), value(text));
        assert!(!dir_has_tmp(&dir), "no temp file is left behind");
    }

    // A path whose parent is a FILE (not a directory) is refused: the `Err`
    // names the path, and no temp file is left behind.
    #[test]
    fn persist_refuses_a_parent_that_is_a_file() {
        let dir = test_dir("lc5-persist_refuses_a_parent_that_is_a_file");
        let blocker = dir.join("notadir");
        std::fs::write(&blocker, "I am a file").expect("the blocker is written");
        let out = blocker.join("out.json");
        let err = LedgerFile::new(out.clone())
            .persist(&RamNeeds::default())
            .expect_err("the write must be refused");
        assert!(err.contains(&out.display().to_string()), "{err} must name the path");
        assert!(!dir_has_tmp(&dir), "no temp file is left behind");
    }

    // `read_ledger`: a missing file says nothing (the Python's
    // `FileNotFoundError` branch), corrupt text answers exactly the core's
    // one warning line.
    #[test]
    fn read_ledger_is_silent_when_missing_and_warns_once_when_corrupt() {
        let dir = test_dir("lc5-read_ledger");
        let mut setup = Setup::new(Config::default());
        let absent = read_ledger(&mut setup, &dir.join("absent.json"));
        assert_eq!(absent, Vec::<String>::new(), "a missing file says nothing");
        let corrupt = dir.join("corrupt.json");
        std::fs::write(&corrupt, "this is not json").expect("the corrupt text is written");
        let lines = read_ledger(&mut setup, &corrupt);
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("not read (corrupt)"), "{}", lines[0]);
    }

    // LC5-F1 (integrator decision 2026-12-10): `KillTree` acts through the
    // engine registry - exactly the engines the supervisor spawned - so the
    // test's engine is spawned through the supervisor and registered: a
    // `sleep 30` in a process group of its own dies by signal 9 through the
    // registry's rung (the leader by its pidfd). Only pids this test spawned
    // in this test are ever handed to `KillTree`: a pid the test has reaped
    // can be handed to any other process on the machine, and the registry
    // holds no engine for a stranger, so `KillTree` refuses it with a log
    // line and no signal.
    #[test]
    fn kill_tree_sigkills_the_group_of_our_own_child() {
        let dir = test_dir("lc5-kill_tree_sigkills_the_group_of_our_own_child");
        let mut engine = spawn_engine(&dir, vec!["sleep".into(), "30".into()], "lc5_kill_tree_own_child");
        let pid = engine.pid();
        KillTree.kill(pid);
        let status = engine
            .wait_bounded(Duration::from_secs(2))
            .expect("the engine is waited for")
            .expect("the killed engine ends within the bound");
        assert_eq!(status.signal(), Some(9), "SIGKILL must end the engine");
    }

    // The single-process SIGKILL, on its own: a worker that left its
    // leader's group (`setsid`, as a `vLLM` or `SGLang` worker may) is
    // missed by `kill(-pid)`, because no group carries its number, so the
    // only thing that can end it is the signal through the pidfd the tree
    // read pinned (review R3, F3 - LC5-F1 keeps the rung's set). The engine
    // and its worker are this test's own; the worker is harvested into the
    // registry's snapshot while the leader is alive, and the handle's `Drop`
    // ends the leader whatever the assertions answer.
    #[test]
    fn kill_tree_sigkills_a_child_through_its_pidfd_alone() {
        let dir = test_dir("lc5-kill_tree_sigkills_a_child_through_its_pidfd_alone");
        let log_name = "lc5_kill_tree_setsid_member";
        let request = SpawnRequest::new(
            vec!["sh".into(), "-c".into(), "setsid sleep 30 & echo $!; wait".into()],
            dir.clone(),
            log_name,
        );
        let mut engine = spawn(&request).expect("the engine spawns");
        let leader_pid = engine.pid();
        // The worker's pid: the script echoes it into the engine's log (the
        // default stdout - the leader `wait`s and so holds a pipe open, and
        // a pipe would block the read for the worker's whole life).
        let worker_pid = wait_for_pid_in(&dir.join(format!("{log_name}.log")), Duration::from_secs(2));
        // The harvest: the worker is the leader's child while the leader
        // lives, so the read finds it and pins it into the snapshot the
        // registry's kill signals.
        engine.refresh_tree();
        let counted = KillTree.kill_counted(leader_pid);
        let mut worker_gone = false;
        for _ in 0..200 {
            if matches!(proc_state(worker_pid), None | Some('Z')) {
                worker_gone = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        drop(engine);
        assert!(counted, "the engine counts as killed: a live member took the signal");
        assert!(
            worker_gone,
            "the setsid worker dies through its own pidfd in the snapshot"
        );
    }

    /// The group-leader filter's reader (kept for the rule-5 fallback's
    /// shape, rule 6): the third field after the LAST `)` of
    /// `/proc/<pid>/stat` (state, ppid, pgrp), so a command name with `)` in
    /// it cannot shift the fields.
    #[test]
    fn the_stat_fields_are_read_after_the_last_paren() {
        assert_eq!(pgrp_of_stat("42 (sleep) S 7 42 42 0"), Some(42));
        assert_eq!(pgrp_of_stat("43 (a) b) S 7 9 9 0"), Some(9));
        assert_eq!(pgrp_of_stat("garbage"), None);
    }

    /// A zombie engine leader - the supervisor's engine exited and the test
    /// has not reaped it - has nothing left to kill: `kill_counted` must say
    /// `false` (rule 3: a zombie leader alone is no kill), so the stop's
    /// reap line never reports an engine that had already ended. The engine
    /// is this test's own, spawned through the supervisor and registered.
    #[test]
    fn a_zombie_child_counts_as_no_kill() {
        let dir = test_dir("lc5-a_zombie_child_counts_as_no_kill");
        let engine = spawn_engine(
            &dir,
            vec!["sh".into(), "-c".into(), "exit 0".into()],
            "lc5_zombie_leader",
        );
        let pid = engine.pid();
        let mut zombie = false;
        for _ in 0..200 {
            if proc_state(pid) == Some('Z') {
                zombie = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let counted = KillTree.kill_counted(pid);
        drop(engine);
        assert!(zombie, "the exited leader must show as a zombie before it is reaped");
        assert!(
            !counted,
            "a zombie leader alone is no kill: kill_counted must answer false (rule 3)"
        );
    }

    /// A zombie LEADER whose group still has a live worker (an engine parent
    /// that exited while its workers run on, before the server waited on
    /// it): the worker must not keep its GPUs - the registry's rung signals
    /// the group while the zombie leader still pins it - and the engine
    /// COUNTS as killed (rule 3: a zombie leader with a live member killed
    /// IS a kill). The engine and its worker are this test's own, spawned
    /// through the supervisor.
    #[test]
    fn a_zombie_leader_still_kills_its_group() {
        let dir = test_dir("lc5-a_zombie_leader_still_kills_its_group");
        let mut request = SpawnRequest::new(
            vec!["sh".into(), "-c".into(), "sleep 30 >&- 2>&- & echo $!".into()],
            dir,
            "lc5_zombie_leader_group",
        );
        request.stdout = Stdout::Piped;
        let mut engine = spawn(&request).expect("the engine spawns");
        let pid = engine.pid();
        let mut out = String::new();
        engine
            .take_stdout()
            .expect("the piped stdout")
            .read_to_string(&mut out)
            .expect("the worker's pid is printed");
        let worker: u32 = out.trim().parse().expect("the printed pid is a number");
        let mut zombie = false;
        for _ in 0..200 {
            if proc_state(pid) == Some('Z') {
                zombie = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let counted = KillTree.kill_counted(pid);
        let mut worker_gone = false;
        for _ in 0..200 {
            if matches!(proc_state(worker), None | Some('Z')) {
                worker_gone = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        drop(engine);
        assert!(zombie, "the exited leader must show as a zombie before it is reaped");
        assert!(counted, "a zombie leader with a live member killed IS a kill (rule 3)");
        assert!(worker_gone, "the zombie leader's group must still take the SIGKILL");
    }

    // Rule 6 (integrator decision 2026-12-10): the cheap guard stands in
    // front of the registry, tested as the pure answer it is (review M3: a
    // test through `kill_counted` passed with the guard deleted, because the
    // registry refuses these unregistered pids anyway).
    #[test]
    fn the_guard_refuses_0_1_the_own_pid_and_the_own_group_and_nothing_else() {
        let (own_pid, own_group) = (4321_u32, 4300_u32);
        for refused in [0_u32, 1, own_pid, own_group] {
            assert!(
                guard_refuses(refused, own_pid, own_group),
                "{refused} must be refused: 0 is every process of the caller's permission, \
                 1 is init, and the own pid or own group is the server itself"
            );
        }
        for allowed in [2_u32, 4322, 4299, 99_999] {
            assert!(
                !guard_refuses(allowed, own_pid, own_group),
                "{allowed} is no guarded pid: the registry decides it"
            );
        }
    }
}
