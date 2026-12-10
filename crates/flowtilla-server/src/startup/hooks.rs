use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use flowtilla_router::api::{serialize_ledger, Hooks, KillHook, PersistHook, RamNeeds, Setup};
use rustix::process::Signal;

/// The process ends the router asks for (`Effect::Kill`, design.md §4.1:
/// "only the actor kills"): SIGKILL to the process group `pid` leads
/// (`flowtilla_engine::process::signal::to_group`) and SIGKILL to `pid`
/// itself through the pidfd pinned to it
/// (`flowtilla_engine::process::signal::open_target` + `to_pidfd`). The core
/// emits one `Effect::Kill` per pid of the engine's process tree
/// (`flowtilla-router/src/placements.rs` lines 5-14), so a member that left
/// the group (`setsid`, as a `vLLM` or `SGLang` worker may) is still reached
/// through its own pid while the group signal takes the members still in it.
///
/// The hook runs in the actor's loop (`KillHook`): `kill(2)` never waits, and
/// a process or group that is already gone reads `Ok` inside the engine
/// wrappers (their review B5: ESRCH is an answer, not a failure), so this
/// never blocks and never panics - a refusal for another reason (a permission
/// problem) is a `tracing::warn!` naming the pid and the error.
///
/// Review M1: the pid arrives from the router's SPAWN-TIME snapshot, so the
/// number can outlive its process and be recycled to a stranger - a stranger
/// (and, through the group signal, its whole group) must never take the
/// SIGKILL. The hook therefore opens the pidfd FIRST
/// ([`flowtilla_engine::process::signal::open_target`]), and only then walks
/// the pid's parent chain up to this process through `/proc`
/// ([`is_descendant`]). The descriptor pins the PROCESS, not the number: the
/// number can be handed out again once the process is reaped, descriptor
/// still open. What keeps a stranger out is the pin itself: a SIGKILL through
/// the descriptor can only ever reach the pinned process - reaped already, it
/// reads ESRCH and `Ok` - never whoever holds the number now, and the `/proc`
/// chain refuses a number that no longer names a live descendant of ours. A
/// pid that is gone, recycled under another tree, or reparented away answers
/// `false` and gets one `tracing::warn!` and no signal at all.
///
/// Integrator decision (c) on top of the check: when THIS process is itself
/// pid `1` - a container entrypoint - the walk proves nothing, because every
/// process on the machine descends from pid `1`. The hook then refuses every
/// kill outright ([`kill_allowed`] answers `false` for `own_pid == 1`): no
/// pidfd, no signal, one `tracing::warn!` naming the reason. The full fix
/// for pid reuse (start-time comparison through the pidfd) is LC5-F1 in
/// `docs/followups.md`.
///
/// What the descriptor does NOT pin is the GROUP, which is why the group kill
/// still goes by number: a process group has no pidfd. The known LOW of this
/// form (the integrator's list for the PR): the descendant check names `pid`,
/// but `kill(-pgid)` reaches EVERY member of that group - including a process
/// that merely JOINED it with `setpgid` and is none of ours. The engine's stop
/// ladder refuses such a group once its leader is reaped
/// (`flowtilla_engine::process::signal`); this hook signals it while `pid`
/// itself is still pinned and still ours.
///
/// Remaining limit, unchanged: a descendant that daemonized (reparented to
/// init or a subreaper) is no longer reached here - the engine's own stop
/// ladder (`flowtilla_engine::process`, which knows the tree from the inside)
/// covers those.
pub struct KillTree;

impl KillHook for KillTree {
    fn kill(&self, pid: u32) {
        let _took_effect = self.kill_counted(pid);
    }
}

impl KillTree {
    /// [`KillHook::kill`] with its answer: `true` only when the SIGKILL
    /// through the pidfd reached a live process. A refusal (pid 1, a pid that
    /// is not ours, no pidfd) or a process that was already gone (ESRCH)
    /// answers `false`, so the stop's reap pass reports only kills that took
    /// effect (`serve/server.py:898-899 @ basalt 0db0a4faa`).
    #[must_use]
    pub fn kill_counted(&self, pid: u32) -> bool {
        // Integrator decision (c) before anything else: when THIS process is
        // pid 1 (a container entrypoint) the hook refuses outright - the
        // ancestor walk cannot prove the pid is ours there, because every
        // process descends from pid 1. No pidfd is opened and nothing is
        // signalled; [`kill_allowed`] holds the same rule as a pure function.
        let own_pid = std::process::id();
        if own_pid == 1 {
            tracing::warn!(
                "SIGKILL refused for {pid}: this server is pid 1, so the descendant check cannot prove the pid is ours"
            );
            return false;
        }
        // The pidfd before the check: from here on the process the number
        // named at the open is pinned, so the `to_pidfd` kill below can only
        // reach that process - never a stranger the number moves to once the
        // process is reaped, which the descriptor answers with ESRCH - and the
        // `is_descendant` answer is taken now, while the number still stands
        // for it. `Ok(None)` is the engine's own refusal
        // (`0` - which `pidfd_open` reads as THIS process - `1`, this process'
        // pid or process group, an id that fits no `i32`): nothing was opened
        // and nothing is signalled.
        let pidfd = match flowtilla_engine::process::signal::open_target(pid) {
            Ok(Some(pidfd)) => pidfd,
            Ok(None) => {
                tracing::warn!(
                    "SIGKILL refused for {pid}: it may not be signalled (0, 1, or this process' own pid or group)"
                );
                return false;
            }
            Err(err) => {
                tracing::warn!("SIGKILL refused for {pid}: no pidfd for it ({err})");
                return false;
            }
        };
        if !kill_allowed(own_pid, pid, proc_parent) {
            tracing::warn!(
                "SIGKILL refused for {pid}: it is not a descendant of this process (a gone or recycled pid)"
            );
            return false;
        }
        // The group first, whatever state the leader is in: a leader that
        // exited before the server waited on it (a zombie) can still lead
        // live workers, and they must not keep their GPUs.
        if let Err(err) = flowtilla_engine::process::signal::to_group(pid, Signal::KILL) {
            tracing::warn!("SIGKILL to the process group of {pid} failed ({err})");
        }
        // A zombie (exited, not yet waited for) still lists as our child and
        // still takes a signal through its pidfd: it has nothing left to kill,
        // so it counts as no kill (`serve/server.py:898-899 @ basalt 0db0a4faa`
        // reports only an engine that was still running).
        if std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .ok()
            .and_then(|stat| state_of_stat(&stat))
            == Some('Z')
        {
            return false;
        }
        match rustix::process::pidfd_send_signal(&pidfd, Signal::KILL) {
            Ok(()) => true,
            Err(errno) if errno == rustix::io::Errno::SRCH => false,
            Err(err) => {
                tracing::warn!("SIGKILL to the process {pid} failed ({err})");
                false
            }
        }
    }
}

/// The longest parent chain [`is_descendant`] walks before the answer turns
/// to `false`: a real chain is a hand-full deep, and the bound is what keeps
/// a cycle in a hand-made `parent_of` from hanging the actor's loop.
const MAX_ANCESTOR_WALK: u32 = 64;

/// Is `pid` a live descendant of `own`, walking parent links through
/// `parent_of` - the `/proc` reader [`proc_parent`] in production, a fake
/// map in tests? `true` only when the chain reaches `own` itself. Everything
/// else answers `false`: a missing entry (a gone or never-existing pid), a
/// chain that runs out to init (`1`) or to `0`, and a chain that hits
/// [`MAX_ANCESTOR_WALK`] without reaching `own`. `false` asks for no signal;
/// the walk reads, it never signals, and it answers before any syscall.
fn is_descendant(pid: u32, own: u32, parent_of: impl Fn(u32) -> Option<u32>) -> bool {
    let Some(mut current) = parent_of(pid) else {
        return false;
    };
    for _ in 0..MAX_ANCESTOR_WALK {
        if current == own {
            return true;
        }
        if current == 0 || current == 1 {
            return false;
        }
        match parent_of(current) {
            Some(parent) => current = parent,
            None => return false,
        }
    }
    false
}

/// The kill decision as a pure function of the own pid, the target pid and
/// the parent map - no real pid is consulted and nothing is signalled.
/// Integrator decision (c): `false` outright when `own_pid` is `1` - a
/// server running as pid 1 (a container entrypoint) cannot use the ancestor
/// walk as a guard, because EVERY process on the machine descends from pid
/// 1, so the walk proves nothing and every kill is refused. With any other
/// own pid the answer is the [`is_descendant`] answer. `false` asks for no
/// pidfd and no signal; [`KillTree::kill`] calls this with
/// [`std::process::id`].
fn kill_allowed(own_pid: u32, pid: u32, parent_of: impl Fn(u32) -> Option<u32>) -> bool {
    if own_pid == 1 {
        return false;
    }
    is_descendant(pid, own_pid, parent_of)
}

/// The real parent link: the ppid (field 4) of `/proc/<pid>/stat`, read from
/// after the LAST `)` because the comm field (field 2) is parenthesized and
/// may hold spaces and parentheses of its own. A missing entry - a gone or
/// never-existing pid - is `None`.
fn proc_parent(pid: u32) -> Option<u32> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let after_comm = stat.rfind(')')? + 1;
    stat[after_comm..].split_whitespace().nth(1)?.parse::<u32>().ok()
}

/// The pids of this process's DIRECT children, read from
/// `/proc/<own pid>/task/<tid>/children` - the union over the threads, sorted
/// and deduped. This is what the forced stop kills, the Python's close loop
/// killing `s.engine.proc` for every engine it holds
/// (`serve/server.py:891-894 @ basalt 0db0a4faa`) and `lifeline.reap()`
/// ending whatever engine the loop no longer holds (898-899): every engine
/// this server runs is its own direct child, so the children list is exactly
/// the processes a force may end - never a stranger, never a parent.
///
/// The list is the SEAM only: it signals nothing. The caller hands each pid to
/// [`KillTree::kill`], whose pidfd pin and descendant check stand between the
/// number and any signal, so a child reaped between this read and the kill
/// answers a warning, not a stranger's death. A `/proc` that cannot be read
/// answers the empty list: a force then signals nothing and carries on.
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
/// Like [`direct_child_pids`], a seam only: it signals nothing.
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
/// LAST `)` so a command name with `)` in it cannot shift the fields.
fn pgrp_of_stat(stat: &str) -> Option<u32> {
    let after_comm = stat.rfind(')')? + 1;
    stat.get(after_comm..)?.split_whitespace().nth(2)?.parse::<u32>().ok()
}

/// The state letter of a `/proc/<pid>/stat` line (`R`, `S`, `Z`, ...): the
/// first field after the LAST `)` (`proc(5)`).
fn state_of_stat(stat: &str) -> Option<char> {
    let after_comm = stat.rfind(')')? + 1;
    stat.get(after_comm..)?.split_whitespace().next()?.chars().next()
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
/// nothing), whose kill half is dropped here because the real one stands.
#[must_use]
pub fn production_hooks(ledger: Option<PathBuf>) -> Hooks {
    let persist: Arc<dyn PersistHook> = match ledger {
        Some(path) => Arc::new(LedgerFile::new(path)),
        None => Hooks::logging().persist,
    };
    Hooks {
        kill: Arc::new(KillTree),
        persist,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::os::unix::process::{CommandExt, ExitStatusExt};

    use flowtilla_router::api::Config;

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
        let handle = setup.spawn(BTreeMap::new(), None, production_hooks(None));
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

    // `KillTree` on its OWN child: a `sleep 30` in a process group of its
    // own - a direct descendant of this test process, so the review M1
    // check passes and it dies by signal 9, now through the pidfd the hook
    // opens before the check. Only pids this test spawned in this test are
    // ever handed to `KillTree`: a pid the test has reaped can be handed to
    // any other process on the machine, and `KillTree` must refuse that
    // stranger. Pid 0 belongs to the pure `signal_target` test
    // (flowtilla-engine), never to a hook call here.
    #[test]
    fn kill_tree_sigkills_the_group_of_our_own_child() {
        let mut sleeper = std::process::Command::new("sleep")
            .arg("30")
            .process_group(0)
            .spawn()
            .expect("`sleep 30` spawns");
        KillTree.kill(sleeper.id());
        let status = sleeper.wait().expect("the sleeper is waited for");
        assert_eq!(status.signal(), Some(9), "SIGKILL must end the sleeper");
    }

    // The single-process SIGKILL, on its own: a child that is a MEMBER of
    // another group - not its leader - is missed by `kill(-pid)`, because no
    // group carries its number, so the only thing that can end it here is the
    // signal to the pidfd. Both children are this test's own; the group
    // leader is ended and reaped before any assertion answers, so a failing
    // assertion leaves no child behind.
    #[test]
    fn kill_tree_sigkills_a_child_through_its_pidfd_alone() {
        let mut leader = std::process::Command::new("sleep")
            .arg("30")
            .process_group(0)
            .spawn()
            .expect("the group leader `sleep 30` spawns");
        let leader_pid = leader.id();
        let mut member = match std::process::Command::new("sleep")
            .arg("30")
            .process_group(i32::try_from(leader_pid).expect("a child pid fits an i32"))
            .spawn()
        {
            Ok(child) => child,
            Err(e) => {
                let _ = leader.kill();
                let _ = leader.wait();
                panic!("a second `sleep 30` in the leader's group spawns: {e}");
            }
        };
        let member_pid = member.id();
        KillTree.kill(member_pid);
        let member_status = member.wait().expect("the member is waited for");
        let leader_alive_before_the_cleanup = std::path::Path::new(&format!("/proc/{leader_pid}")).exists();
        let _ = leader.kill();
        let leader_status = leader.wait().expect("the leader is waited for");
        assert_eq!(
            member_status.signal(),
            Some(9),
            "the member of another group dies by SIGKILL through its pidfd"
        );
        assert!(
            leader_alive_before_the_cleanup,
            "kill(-member_pid) hits no group: the leader is untouched"
        );
        assert_eq!(
            leader_status.signal(),
            Some(9),
            "the cleanup ends the leader this test spawned"
        );
    }

    // Review M1, pure: `is_descendant` over fake parent maps - no pid, no
    // /proc, no syscall of any kind. Our own chain answers true; a chain up
    // to init (`1`), a pid with no parent entry at all (a gone pid, the
    // missing `/proc` entry), and a cycle (the [`MAX_ANCESTOR_WALK`] bound)
    // all answer false - and `false` is "warn, signal nothing".
    #[test]
    fn is_descendant_walks_fake_parent_maps_to_a_bounded_answer() {
        let own = 100_u32;
        let map = |pairs: &[(u32, u32)]| {
            let owned: Vec<(u32, u32)> = pairs.to_vec();
            move |pid: u32| owned.iter().find(|(child, _)| *child == pid).map(|(_, parent)| *parent)
        };
        assert!(is_descendant(9, own, map(&[(9, 8), (8, own)])), "9 -> 8 -> own is ours");
        assert!(
            !is_descendant(9, own, map(&[(9, 1)])),
            "a chain that runs out to init is not ours"
        );
        assert!(
            !is_descendant(9, own, map(&[])),
            "a pid with no parent entry is not ours"
        );
        assert!(
            !is_descendant(9, own, map(&[(9, 8), (8, 9)])),
            "a cycle hits the walk bound and is not ours"
        );
    }

    /// The group-leader filter of `engine_child_pids` reads the third field
    /// after the LAST `)` of `/proc/<pid>/stat` (state, ppid, pgrp), so a
    /// command name with `)` in it cannot shift the fields; the state is the
    /// first field there.
    #[test]
    fn the_stat_fields_are_read_after_the_last_paren() {
        assert_eq!(pgrp_of_stat("42 (sleep) S 7 42 42 0"), Some(42));
        assert_eq!(pgrp_of_stat("43 (a) b) S 7 9 9 0"), Some(9));
        assert_eq!(pgrp_of_stat("garbage"), None);
        assert_eq!(state_of_stat("42 (sleep) S 7 42 42 0"), Some('S'));
        assert_eq!(state_of_stat("43 (a) Z) Z 7 9 9 0"), Some('Z'));
        assert_eq!(state_of_stat("garbage"), None);
    }

    /// A zombie - this test's own `sleep`, killed by the test and not yet
    /// waited for - still lists as a child and still takes a signal through
    /// its pidfd, but there is nothing left to kill: `kill_counted` must say
    /// `false`, so the stop's reap line never reports an engine that had
    /// already ended. Only the test's own child is ever signalled.
    #[test]
    fn a_zombie_child_counts_as_no_kill() {
        use std::os::unix::process::CommandExt;
        let mut child = std::process::Command::new("sleep")
            .arg("30")
            .process_group(0)
            .spawn()
            .expect("the test's own `sleep 30` spawns");
        let pid = child.id();
        child.kill().expect("the test ends its own child");
        let mut zombie = false;
        for _ in 0..200 {
            let state = std::fs::read_to_string(format!("/proc/{pid}/stat"))
                .ok()
                .and_then(|stat| state_of_stat(&stat));
            if state == Some('Z') {
                zombie = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let counted = KillTree.kill_counted(pid);
        child.wait().expect("the test reaps its own child");
        assert!(zombie, "the killed child must show as a zombie before it is waited for");
        assert!(
            !counted,
            "a zombie has nothing left to kill: kill_counted must answer false"
        );
    }

    /// A zombie LEADER whose group still has a live worker (a Python engine
    /// parent that crashed while its workers run on, before the server waited
    /// on it): the leader counts as no kill, but its process group still takes
    /// the SIGKILL, or the workers keep their GPUs. The test's own `sh` exits
    /// at once and leaves its background `sleep` in the group it leads; only
    /// those two processes of the test's own are ever signalled.
    #[test]
    fn a_zombie_leader_still_kills_its_group() {
        use std::io::Read;
        use std::os::unix::process::CommandExt;
        let mut leader = std::process::Command::new("sh")
            .args(["-c", "sleep 30 >&- 2>&- & echo $!"])
            .process_group(0)
            .stdout(std::process::Stdio::piped())
            .spawn()
            .expect("the test's own `sh` spawns");
        let pid = leader.id();
        let mut out = String::new();
        leader
            .stdout
            .take()
            .expect("the piped stdout")
            .read_to_string(&mut out)
            .expect("the worker's pid is printed");
        let worker: u32 = out.trim().parse().expect("the printed pid is a number");
        let state = |p: u32| {
            std::fs::read_to_string(format!("/proc/{p}/stat"))
                .ok()
                .and_then(|stat| state_of_stat(&stat))
        };
        let mut zombie = false;
        for _ in 0..200 {
            if state(pid) == Some('Z') {
                zombie = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let counted = KillTree.kill_counted(pid);
        let mut worker_gone = false;
        for _ in 0..200 {
            if matches!(state(worker), None | Some('Z')) {
                worker_gone = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        if !worker_gone {
            let _cleanup = rustix::process::kill_process_group(
                rustix::process::Pid::from_raw(i32::try_from(pid).unwrap_or(i32::MAX)).expect("a non-zero pid"),
                Signal::KILL,
            );
        }
        leader.wait().expect("the test reaps its own `sh`");
        assert!(
            zombie,
            "the exited leader must show as a zombie before it is waited for"
        );
        assert!(!counted, "a zombie leader is no kill of its own");
        assert!(worker_gone, "the zombie leader's group must still take the SIGKILL");
    }

    // Integrator decision (c), pure: `kill_allowed` over a fake own pid and
    // fake parent maps - it consults no real pid and signals nothing. A
    // server that IS pid 1 (a container entrypoint) refuses outright: the
    // ancestor walk proves nothing there, because every process descends
    // from pid 1 - so even a map that says `1234` is a child of `1` must
    // answer `false`. With another own pid the answer is the
    // [`is_descendant`] answer: own's own child is allowed, a stranger
    // whose chain runs to init is not.
    #[test]
    fn kill_allowed_refuses_everything_when_the_server_itself_is_pid_one() {
        let map = |pairs: &[(u32, u32)]| {
            let owned: Vec<(u32, u32)> = pairs.to_vec();
            move |pid: u32| owned.iter().find(|(child, _)| *child == pid).map(|(_, parent)| *parent)
        };
        assert!(
            !kill_allowed(1, 1234, map(&[(1234, 1), (1, 0)])),
            "a server that is pid 1 refuses, whatever the map says"
        );
        assert!(
            kill_allowed(500, 501, map(&[(501, 500)])),
            "with another own pid, a live child of own is allowed"
        );
        assert!(
            !kill_allowed(500, 999, map(&[(999, 7), (7, 1)])),
            "with another own pid, a stranger under init is refused"
        );
    }
}
