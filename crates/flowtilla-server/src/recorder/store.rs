//! The recorder's store: where the per-day JSONL files live, how the store is
//! refused or prepared, how a record is appended, and how retention deletes
//! (`RC1b`).
//!
//! The rules are `tools/recorder/recorder.py`'s, ported:
//!
//! * [`check_store`] is `check_store_dir` (50-58): the store's real path, or any
//!   parent of it, holding a `.git` entry is refused - every git checkout and
//!   worktree has one, and recordings never go into git. On top of the Python's
//!   check this refuses a **symlink at the store path** rather than following it
//!   (the task's rule, as `replay.py`'s `check_out_dir` does), so a store can
//!   never be pointed outside itself by a link.
//! * [`prepare_store`] is `prepare_store` (65-69): the directory is made mode
//!   0700 (newly created directories at that mode directly, never at the
//!   default umask first) and an existing leaf is forced to 0700.
//! * [`append_record`] is `Recorder.write`'s open (154-160): `O_WRONLY |
//!   O_CREAT | O_APPEND | O_NOFOLLOW`, mode 0600, the mode forced with `fchmod`,
//!   the whole line in one write and flushed - the store is never written
//!   outside, and a symlink planted at a day file is refused, not followed.
//! * [`expire`] is `expire` (104-130): delete day files older than the retain
//!   days, then the oldest day files until the store is under the byte cap,
//!   never today's. Only date-shaped names are touched; every other file in the
//!   store is ignored.
//!
//! Day arithmetic is [`clock`]'s day count since the epoch, which compares dates
//! the way Python compares `datetime.date` objects.

use std::ffi::OsString;
use std::io::Write;
use std::path::{Component, Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

use crate::recorder::clock;

/// A UTC calendar date as `(year, month, day)`.
pub type Day = (i64, u32, u32);

/// The refusal of a store whose path, or a parent of it, holds a `.git` entry
/// (`recorder.py` 52-55), and of a store path that is a symlink.
///
/// Returns the store's real path (symlinks resolved, the deepest existing prefix
/// canonicalised and the rest resolved component by component - `..` included -
/// so a store not created yet is still checked). A refusal is the Python's
/// sentence plus, for the symlink, the link rule; the caller turns it into the
/// start-up refusal (rc 2).
///
/// # Errors
///
/// A clear sentence when the store path is a symlink, or when the store's real
/// path or any parent holds a `.git` entry, or when the path cannot be resolved.
pub fn check_store(store: &Path) -> Result<PathBuf, String> {
    // Drop trailing separators and `.` components before the symlink check:
    // `symlink_metadata("/path/link/")` follows the link because the trailing
    // slash asks the kernel for a directory, while the same store named without
    // it is refused. Components also collapse repeated separators and a final
    // `.`, so every spelling of the leaf is checked as the leaf itself.
    let checked = store.components().collect::<PathBuf>();
    // A symlink at the store path is refused rather than followed: the store is
    // a real directory the server owns, never a link pointing elsewhere.
    if let Ok(metadata) = std::fs::symlink_metadata(&checked) {
        if metadata.file_type().is_symlink() {
            return Err(format!(
                "recorder: refusing store {}: the path is a symlink; recordings must stay on a real directory",
                store.display()
            ));
        }
    }
    let real =
        realpath(&checked).map_err(|err| format!("recorder: cannot resolve store {}: {err}", store.display()))?;
    // `check_store_dir`'s walk: a `.git` entry at the real path or any parent is
    // a git checkout or worktree, and recordings never go into git.
    let mut candidate = real.as_path();
    loop {
        if std::fs::symlink_metadata(candidate.join(".git")).is_ok() {
            return Err(format!(
                "recorder: refusing store {}: a .git entry exists at {}; recordings must stay outside git checkouts and worktrees",
                store.display(),
                candidate.display()
            ));
        }
        match candidate.parent() {
            Some(parent) if parent != candidate => candidate = parent,
            _ => return Ok(real),
        }
    }
}

/// `prepare_store` (`recorder.py` 65-69): check the store, make it a mode 0700
/// directory, and force the existing leaf to 0700.
///
/// # Errors
///
/// [`check_store`]'s refusal, or the store existing as something other than a
/// directory, or the directory not being creatable or chmod-able.
pub fn prepare_store(store: &Path) -> Result<PathBuf, String> {
    let real = check_store(store)?;
    if real.exists() && !real.is_dir() {
        return Err(format!(
            "recorder: store {} exists but is not a directory",
            real.display()
        ));
    }
    if !real.is_dir() {
        create_store_dir(&real).map_err(|err| format!("recorder: cannot create store {}: {err}", real.display()))?;
    }
    #[cfg(unix)]
    {
        // Force the leaf to 0700 even when it already existed; a directory this
        // call created was already made with mode 0700, so there is no window
        // in which it is readable by another user before a chmod.
        std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o700))
            .map_err(|err| format!("recorder: cannot chmod store {}: {err}", real.display()))?;
    }
    Ok(real)
}

/// Make `path` and any missing ancestors, each created directory mode 0700
/// directly (`DirBuilder::mode`), never at the process default with a later
/// chmod. Existing ancestors are left as they are; the leaf is chmodded by
/// [`prepare_store`] afterwards.
fn create_store_dir(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        let mut missing = Vec::new();
        let mut current = path;
        while !current.exists() {
            missing.push(current.to_path_buf());
            match current.parent() {
                Some(parent) if parent != current => current = parent,
                _ => break,
            }
        }
        for dir in missing.iter().rev() {
            match std::fs::DirBuilder::new().mode(0o700).create(dir) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(path)
    }
}

/// One record file in the store: its date, its name and its full path.
pub type RecordFile = (Day, String, PathBuf);

/// `list_record_files` (`recorder.py` 73-90): the store's date-shaped record
/// files, sorted by name (which sorts them by date). A name that is not
/// `YYYY-MM-DD.jsonl`, or is but not a real date, or is not a file, is skipped -
/// every other file in the store is left alone.
#[must_use]
pub fn list_record_files(store: &Path) -> Vec<RecordFile> {
    let mut names: Vec<OsString> = match std::fs::read_dir(store) {
        Ok(entries) => entries
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.file_name())
            .collect(),
        Err(_) => Vec::new(),
    };
    names.sort();
    let mut files = Vec::new();
    for name in names {
        let Some(name) = name.into_string().ok() else { continue };
        let Some(day) = clock::parse_day_file(&name) else {
            continue;
        };
        let full = store.join(&name);
        if full.is_file() {
            files.push((day, name, full));
        }
    }
    files
}

/// `append_record`, the write half of `Recorder.write` (`recorder.py` 154-166):
/// the day file is opened `O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW` mode 0600
/// (the mode forced with `fchmod` after the open, as the Python's `os.fchmod`
/// does), the whole line written and flushed, and the file closed. `O_NOFOLLOW`
/// means a symlink planted at the day file is refused rather than written
/// through, and the append never leaves the store.
///
/// # Errors
///
/// The open, `fchmod` or write failing (a symlink at the path, a permission
/// problem, a full disk).
pub fn append_record(path: &Path, line: &[u8]) -> std::io::Result<()> {
    use rustix::fs::{Mode, OFlags};
    let flags = OFlags::WRONLY | OFlags::CREATE | OFlags::APPEND | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    let fd = rustix::fs::open(path, flags, Mode::from_bits_retain(0o600))?;
    let mut file = std::fs::File::from(fd);
    #[cfg(unix)]
    file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    file.write_all(line)?;
    file.flush()
}

/// `expire` (`recorder.py` 104-130), the retention rules: delete the day files
/// older than `retain_days`, then the oldest day files until the store is under
/// `max_bytes`, never today's. Returns the names deleted, in deletion order.
///
/// Age is measured against today's UTC date: a file whose date is before
/// `today - retain_days` goes (a file exactly `retain_days` old stays, as
/// Python's `day < cutoff` keeps the boundary). The byte cap deletes the oldest
/// non-today files until the total is under the cap; if today's file alone is
/// over the cap there are no victims and nothing more is deleted - the writer
/// stops recording for the day instead ([`crate::recorder::Recorder`]'s writer).
///
/// A file that cannot be deleted is skipped (and warned about), as `_remove`'s
/// `OSError` is; the walk never fails the whole expiry.
#[must_use]
pub fn expire(store: &Path, retain_days: u64, max_bytes: u64) -> Vec<String> {
    let today = clock::today();
    let today_days = clock::days_from_civil(today.0, today.1, today.2);
    let cutoff_days = today_days - i64::try_from(retain_days).unwrap_or(i64::MAX);
    let mut deleted: Vec<String> = Vec::new();
    // The age rule: every day file before the cutoff goes.
    for (day, _name, full) in list_record_files(store) {
        if clock::days_from_civil(day.0, day.1, day.2) < cutoff_days {
            remove_record_file(&full, &mut deleted);
        }
    }
    // The byte cap: the oldest non-today files go until the store is under it.
    let mut total: u64 = list_record_files(store)
        .iter()
        .map(|(_day, _name, full)| std::fs::metadata(full).map_or(0, |m| m.len()))
        .sum();
    while total > max_bytes {
        let victims: Vec<RecordFile> = list_record_files(store)
            .into_iter()
            .filter(|(day, _name, _full)| clock::days_from_civil(day.0, day.1, day.2) != today_days)
            .collect();
        let Some((_day, _name, full)) = victims.first() else {
            break;
        };
        let size = std::fs::metadata(full).map_or(0, |m| m.len());
        if !remove_record_file(full, &mut deleted) {
            break;
        }
        total = total.saturating_sub(size);
    }
    deleted
}

/// `_remove` (`recorder.py` 94-101): delete one record file, recording its name
/// in `deleted` on success. A file that cannot be deleted is warned about and
/// reports `false`, as `_remove`'s `OSError` branch does.
fn remove_record_file(full: &Path, deleted: &mut Vec<String>) -> bool {
    match std::fs::remove_file(full) {
        Ok(()) => {
            if let Some(name) = full.file_name().and_then(|name| name.to_str()) {
                deleted.push(name.to_owned());
            }
            true
        }
        Err(err) => {
            tracing::warn!("recorder: could not delete {}: {err}", full.display());
            false
        }
    }
}

/// `os.path.realpath` for a path that may not exist yet: canonicalise it when it
/// exists, else canonicalise the deepest existing prefix and resolve the rest the
/// way Python's non-strict `os.path.realpath` does: normal components are
/// appended, a `.` is skipped, and a `..` pops the last component resolved so
/// far - even past a component that does not exist - never above `/`. A relative
/// path resolves against the current directory. Symlinks in the resolved part
/// are followed (the store path itself was already refused as a symlink by
/// [`check_store`]).
fn realpath(path: &Path) -> std::io::Result<PathBuf> {
    realpath_at(path, 0)
}

/// How deep [`resolve_last`] follows symlinks whose targets are missing before
/// it keeps the path as written (a loop, or a chain this long).
const MAX_LINK_DEPTH: u32 = 40;

/// [`realpath`] at a given symlink depth (see [`resolve_last`]).
fn realpath_at(path: &Path, depth: u32) -> std::io::Result<PathBuf> {
    if let Ok(canonical) = std::fs::canonicalize(path) {
        return Ok(canonical);
    }
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    if let Ok(canonical) = std::fs::canonicalize(&absolute) {
        return Ok(canonical);
    }
    let components: Vec<Component<'_>> = absolute.components().collect();
    for end in (1..=components.len()).rev() {
        let mut prefix = PathBuf::new();
        for component in &components[..end] {
            prefix.push(component.as_os_str());
        }
        if let Ok(mut canonical) = std::fs::canonicalize(&prefix) {
            // Resolve the missing tail component by component, as Python's
            // non-strict realpath does: a `..` pops the last component resolved
            // so far (never above `/`, where `pop` is a no-op), a `.` is
            // skipped, and anything else is appended. Pushing the tail raw
            // would keep a `..` that walks back into a git checkout.
            for component in &components[end..] {
                match component {
                    Component::ParentDir => {
                        canonical.pop();
                    }
                    // `.` is skipped; `Prefix` and `RootDir` are the path's head
                    // - always part of the canonicalised prefix, since the tail
                    // starts at component 1 - so nothing is appended for them.
                    Component::CurDir | Component::Prefix(_) | Component::RootDir => {}
                    Component::Normal(_) => {
                        canonical.push(component.as_os_str());
                        canonical = resolve_last(canonical, depth);
                    }
                }
            }
            return Ok(canonical);
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        "no existing ancestor to resolve the store path",
    ))
}

/// The path so far with its last component resolved as Python's non-strict
/// `realpath` resolves it. A path that exists is canonicalised, so a symlink
/// reached after a `..` is followed. A symlink whose target is missing is read
/// and its target resolved in turn (a relative target against the link's
/// directory), so a dangling link into a git checkout still leads the `.git`
/// walk there. A symlink loop, or a chain deeper than [`MAX_LINK_DEPTH`], keeps
/// the path as written, as Python keeps a loop.
fn resolve_last(path: PathBuf, depth: u32) -> PathBuf {
    if let Ok(resolved) = std::fs::canonicalize(&path) {
        return resolved;
    }
    let is_link = std::fs::symlink_metadata(&path).is_ok_and(|meta| meta.file_type().is_symlink());
    if !is_link || depth >= MAX_LINK_DEPTH {
        return path;
    }
    let Ok(target) = std::fs::read_link(&path) else {
        return path;
    };
    let base = path.parent().map_or_else(PathBuf::new, Path::to_path_buf);
    realpath_at(&base.join(target), depth + 1).unwrap_or(path)
}
