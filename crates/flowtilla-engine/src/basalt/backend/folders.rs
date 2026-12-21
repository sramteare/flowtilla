//! Conversation-folder rules for launched models: the folder half of the
//! Python `check_models` guard (`basalt @ 0db0a4faa, serve/server.py`
//! 526-541) and the pre-spawn heal of a model's conversation folder (a
//! deliberate divergence from
//! `basalt @ 0db0a4faa, serve/engine/modelfile.py` 107).

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};

use crate::basalt::argv;

/// The engine words of one configured model, replica by replica: what the
/// Python reads through `svc.engine.spawn` (`serve/server.py` 538).
///
/// One entry per model, in config order, holding the engine words of each
/// of its replicas: a model without a pool has one replica, its own words
/// (Python's `pools.get(svc, [svc])`, P537), and a model without engine
/// words - the mock engine, `engine.spawn = (None, [])` - has one empty
/// replica.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelLaunches {
    /// The model's alias (`svc.model`): the identity this guard checks.
    pub alias: String,
    /// The engine words of each replica; `[]` for a model without words.
    pub replicas: Vec<Vec<String>>,
}

/// `(flag_value(argv, "--conversation-cache-disk-mib") or "0") != "0"`
/// (`serve/server.py::check_models`): a STRING compare on the words
/// [`crate::basalt::argv::flag_value`] reads. The disk tier is present,
/// non-empty and not the single word `"0"`; `"000"` is a disk tier, an empty
/// value is `"0"`, and both flags take their LAST word.
#[must_use]
pub(crate) fn disk_tier(argv: &[String]) -> bool {
    argv::flag_value(argv, "--conversation-cache-disk-mib")
        .filter(|value| !value.is_empty())
        .unwrap_or("0")
        != "0"
}

/// The folder half of `serve/server.py::check_models` (aliasless): two models
/// may not share a conversation folder, because each model's chats keep their
/// own budget on it.
///
/// A replica's folder counts when `--conversation-cache-dir` has a non-empty
/// value AND [`disk_tier`] holds (`serve/server.py::check_models`). The first
/// model to name a folder keeps it; replicas of one model may share their
/// folder. The first model to clash answers `Err` with the Python's exact
/// text (the `ModelError` raised by `serve/server.py::check_models`).
///
/// # Errors
///
/// The exact text of P541 when a later model names a conversation folder
/// an earlier one already took.
pub fn check_conversation_folders(models: &[ModelLaunches]) -> Result<(), String> {
    let mut folders: HashMap<&str, &str> = HashMap::new();
    for model in models {
        for replica in &model.replicas {
            let Some(folder) = argv::flag_value(replica, "--conversation-cache-dir").filter(|dir| !dir.is_empty())
            else {
                continue;
            };
            if !disk_tier(replica) {
                continue;
            }
            match folders.entry(folder) {
                Entry::Vacant(first) => {
                    first.insert(model.alias.as_str());
                }
                Entry::Occupied(first) => {
                    if *first.get() != model.alias {
                        return Err(format!(
                            "--config: {} and {} share the conversation folder {folder}: give each its own",
                            model.alias,
                            first.get()
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Make sure the conversation folder of one launch argv exists, before its
/// engine is spawned - a DELIBERATE divergence from
/// `basalt @ 0db0a4faa, serve/engine/modelfile.py` 107: the Python creates
/// the model's cache folder once, at router start, so a folder deleted
/// while the router runs fails every later load until a person recreates
/// it; here it heals on the next load instead. The spawn's own
/// `create_dir_all` of the LOG folder (`process/spawn.rs`) is the pattern.
///
/// A launch without a disk tier (the STRING rule of P540, the same as
/// [`check_conversation_folders`]) or without a non-empty
/// `--conversation-cache-dir` (the LAST word, like every `flag_value`) has
/// nothing to heal. Otherwise:
///
/// 1. a path that exists and is a directory ([`std::fs::metadata`], which
///    follows symlinks) is left exactly as it is - never chmod'ed;
/// 2. a path that exists and is NOT a directory (a file, or a symlink to a
///    non-directory) ends the start with an error that names the path -
///    never removed, never replaced;
/// 3. a missing path is created with `DirBuilder::new().recursive(true)
///    .mode(0o700)`;
/// 4. any io error (EACCES, a read-only filesystem, ...) ends the start
///    with an error naming the folder and the io error - never a panic,
///    never a silent skip.
///
/// # Errors
///
/// A text naming the path when it exists and is not a directory, or
/// naming the folder and the io error when the missing folder cannot be
/// inspected or created.
pub fn ensure_conversation_dir(words: &[String]) -> Result<(), String> {
    if !disk_tier(words) {
        return Ok(());
    }
    let Some(folder) = argv::flag_value(words, "--conversation-cache-dir").filter(|dir| !dir.is_empty()) else {
        return Ok(());
    };
    let path = Path::new(folder);
    match std::fs::metadata(path) {
        Ok(meta) if meta.is_dir() => Ok(()),
        Ok(_) => Err(format!(
            "the conversation folder {folder} is not a directory: refuse to remove or replace it"
        )),
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(path)
            .map_err(|why| format!("cannot create the conversation folder {folder}: {why}")),
        Err(why) => Err(format!("cannot use the conversation folder {folder}: {why}")),
    }
}

/// How far [`is_our_descendant`] walks the `PPid:` chain: a real chain ends
/// at pid 1 far below this; the cap only guards a fake or corrupted tree
/// against a cycle.
const DESCENT_WALK_CAP: usize = 64;

/// A live process (not this one, nor one of its descendants) whose
/// `--conversation-cache-dir` (LAST word, like every [`argv::flag_value`])
/// names the same folder as `words`' one, or a parent or a child of it,
/// after canonicalizing both (a missing path: canonicalize its longest
/// existing ancestor and append the rest). `proc_root` is "/proc" in
/// production.
///
/// Any process whose `<proc_root>/<pid>/cmdline` (NUL-separated) carries
/// the flag counts - the engines hold the folder, not only servers.
/// Unreadable entries, vanished pids and non-UTF-8 words are skipped: a
/// process the user cannot read is not seen. This process's own pid and
/// its descendants (their `PPid:` in `<proc_root>/<pid>/status`, walked up
/// to pid 1) are skipped: a replica's own previous engine is LA4's
/// business, not this check's.
///
/// A RELATIVE folder in another process means `<ITS cwd>/<folder>`: it is
/// joined onto `<proc_root>/<pid>/cwd` (a symlink) before canonicalizing;
/// an unreadable cwd link skips the process (not seen, like an unreadable
/// cmdline). Ours stays against OUR own cwd - the engine is spawned with
/// `cwd: None` (`backend::start`), so a relative folder the engine names
/// is the router's cwd too.
///
/// Two Flowtilla starts racing each other are not covered (the scan and a
/// rival's spawn interleave freely), and this never creates, removes or
/// writes a file - it only reads. The answer is the holder's pid and its
/// folder, canonical the same way `words`' one is; when several processes
/// qualify, the lowest pid wins (the scan is sorted, never the readdir
/// order).
#[must_use]
pub fn live_folder_holder(words: &[String], proc_root: &Path) -> Option<(u32, PathBuf)> {
    let folder = argv::flag_value(words, "--conversation-cache-dir").filter(|dir| !dir.is_empty())?;
    // Our own RELATIVE folder means <OUR cwd>/<folder> - the engine is spawned
    // with `cwd: None` (`backend::start`) - anchored here as a holder's is on
    // its own cwd below, so a missing relative folder is compared absolute on
    // both sides. An unreadable cwd leaves it as named.
    let named = Path::new(folder);
    let named = if named.is_relative() {
        std::env::current_dir().map_or_else(|_| named.to_path_buf(), |cwd| cwd.join(named))
    } else {
        named.to_path_buf()
    };
    let ours = canonical_folder(&named);
    let our_pid = std::process::id();
    let mut pids: Vec<u32> = Vec::new();
    let Ok(entries) = std::fs::read_dir(proc_root) else {
        return None;
    };
    for entry in entries.flatten() {
        if let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() {
            pids.push(pid);
        }
    }
    pids.sort_unstable();
    for pid in pids {
        let Ok(raw) = std::fs::read(proc_root.join(pid.to_string()).join("cmdline")) else {
            continue;
        };
        let Some(theirs) = holder_folder(&raw) else {
            continue;
        };
        if pid == our_pid || is_our_descendant(pid, our_pid, proc_root) {
            continue;
        }
        // A RELATIVE folder in ANOTHER process means <ITS cwd>/<folder>:
        // join it onto the process's cwd link before canonicalizing. An
        // unreadable cwd link: the process is not seen (like an unreadable
        // cmdline). Ours stays against our own cwd.
        let named = Path::new(&theirs);
        let named = if named.is_relative() {
            let Ok(cwd) = std::fs::read_link(proc_root.join(pid.to_string()).join("cwd")) else {
                continue;
            };
            cwd.join(named)
        } else {
            named.to_path_buf()
        };
        let theirs = canonical_folder(&named);
        if ours == theirs || ours.starts_with(&theirs) || theirs.starts_with(&ours) {
            return Some((pid, theirs));
        }
    }
    None
}

/// The folder a raw `/proc/<pid>/cmdline` names: the word after its LAST
/// `--conversation-cache-dir`, read by position as Python's `flag_value`
/// reads an argv (basalt @ 0db0a4faa `serve/engine/flags.py` 5-13: the word
/// after the last flag; the `--flag=value` form is not read). The words are
/// NUL-separated and the trailing NUL ends the last one. A word that is not
/// UTF-8 keeps its place, so it never shifts the next word into the value;
/// a value that is not UTF-8, or empty, is no folder.
fn holder_folder(raw: &[u8]) -> Option<String> {
    let raw = raw.strip_suffix(&[0]).unwrap_or(raw);
    let words: Vec<&[u8]> = raw.split(|byte| *byte == 0).collect();
    let at = words
        .iter()
        .rposition(|word| *word == b"--conversation-cache-dir".as_slice())?;
    let value = std::str::from_utf8(words.get(at + 1)?).ok()?;
    (!value.is_empty()).then(|| value.to_string())
}

/// Whether `pid` is `our_pid` or one of its descendants: the `PPid:` line
/// of `<proc_root>/<pid>/status` ("PPid:\t123") walked up to pid 1, looking
/// for `our_pid`. An unreadable status ends the walk: not a descendant.
fn is_our_descendant(pid: u32, our_pid: u32, proc_root: &Path) -> bool {
    let mut current = pid;
    for _ in 0..DESCENT_WALK_CAP {
        let Ok(status) = std::fs::read_to_string(proc_root.join(current.to_string()).join("status")) else {
            return false;
        };
        let Some(parent) = status
            .lines()
            .find_map(|line| line.strip_prefix("PPid:"))
            .and_then(|value| value.trim().parse::<u32>().ok())
        else {
            return false;
        };
        if parent == our_pid {
            return true;
        }
        if parent <= 1 {
            return false;
        }
        current = parent;
    }
    false
}

/// The canonical form of one folder path: [`std::fs::canonicalize`] when
/// the path exists, else the longest existing ancestor canonicalized with
/// the missing rest applied onto it - the folder may not exist yet (the
/// check runs before [`ensure_conversation_dir`] creates it). The missing
/// rest is applied one component at a time: `..` pops one, `.` is skipped,
/// any other is pushed, and after each step a partial path that exists is
/// canonicalized again - a `..` can lead back into existing folders, where
/// a later component may be a symlink. So `<root>/new/../conv` with `new`
/// missing IS `<root>/conv`, and `<root>/new/../link/conv` with `link` a
/// symlink is the link's target joined with `conv`, as the kernel resolves
/// it. A path that cannot be canonicalized at all comes back as it was named.
fn canonical_folder(path: &Path) -> PathBuf {
    if let Ok(canonical) = std::fs::canonicalize(path) {
        return canonical;
    }
    // The missing tail, deepest first: the components above the longest
    // existing ancestor. `file_name` is None for `.` and `..`, so the
    // component stepped off is read from `components()` instead.
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut current = path;
    loop {
        if let Ok(base) = std::fs::canonicalize(current) {
            let mut canonical = base;
            for name in tail.iter().rev() {
                let name = Path::new(name);
                if name == Path::new("..") {
                    canonical.pop();
                } else if name != Path::new(".") {
                    canonical.push(name);
                }
                if let Ok(resolved) = std::fs::canonicalize(&canonical) {
                    canonical = resolved;
                }
            }
            return canonical;
        }
        let Some(parent) = current.parent() else {
            return path.to_path_buf();
        };
        let Some(last) = current.components().next_back() else {
            return path.to_path_buf();
        };
        tail.push(match last {
            std::path::Component::Normal(name) => name.to_os_string(),
            std::path::Component::CurDir => ".".into(),
            std::path::Component::ParentDir => "..".into(),
            std::path::Component::RootDir | std::path::Component::Prefix(_) => {
                return path.to_path_buf();
            }
        });
        current = parent;
    }
}

/// The refusal of a folder a live process already holds: the error text is
/// "the conversation folder {ours} is in use by process {pid} ({theirs});
/// give this model its own --conversation-cache-dir".
///
/// [`live_folder_holder`] with "/proc" as the proc root, for the launch's
/// final argv: Ok(()) when `words` names no non-empty
/// `--conversation-cache-dir`, when [`disk_tier`] does not hold (the rule of
/// `serve/server.py::check_models`: without a disk tier the engine never
/// writes the folder), and when no live process holds that folder or a parent
/// or a child of it.
///
/// Two Flowtilla starts racing each other are not covered; processes the
/// user cannot read are not seen; this never creates, removes or writes a
/// file.
///
/// # Errors
///
/// The text above, naming the folder, the holder's pid and the holder's
/// folder, when a live process (not this one, nor one of its descendants)
/// already holds it.
#[cfg(target_os = "linux")]
pub fn refuse_live_folder(words: &[String]) -> Result<(), String> {
    if !disk_tier(words) {
        return Ok(());
    }
    let Some(folder) = argv::flag_value(words, "--conversation-cache-dir").filter(|dir| !dir.is_empty()) else {
        return Ok(());
    };
    let Some((pid, theirs)) = live_folder_holder(words, Path::new("/proc")) else {
        return Ok(());
    };
    Err(format!(
        "the conversation folder {folder} is in use by process {pid} ({}); give this model its own --conversation-cache-dir",
        theirs.display()
    ))
}

/// Off Linux there is no /proc to scan, so the refusal never fires and the
/// warning goes out once per process ([`warn_no_proc_once`]).
///
/// # Errors
///
/// Never: `Ok(())`.
#[cfg(not(target_os = "linux"))]
pub fn refuse_live_folder(_words: &[String]) -> Result<(), String> {
    warn_no_proc_once();
    Ok(())
}

/// The one warning of the non-Linux build: this platform has no /proc, so
/// the live-folder check cannot run and a held folder would not be
/// refused. `std::sync::Once` keeps it to one line per process.
#[cfg(not(target_os = "linux"))]
fn warn_no_proc_once() {
    use std::sync::Once;
    static WARNED: Once = Once::new();
    WARNED.call_once(|| {
        eprintln!("flowtilla: the live conversation-folder check needs /proc; this platform is not checked");
    });
}
