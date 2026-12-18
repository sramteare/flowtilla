//! The RC1b recorder's store and privacy rules, driven through the public API
//! (`flowtilla_server::recorder`): the git-checkout and symlink refusals, the
//! 0700/0600 modes, the per-day file naming, the redaction of every secret
//! header, the text-or-base64 encoding, the retention rules (age and byte cap,
//! today kept) and the refused settings.
//!
//! These are the RC1a proxy's rules (`tools/recorder/recorder.py`'s
//! `check_store_dir`, `prepare_store`, `expire`, `redact_headers`, `text_or_b64`)
//! proven on the Rust store. The scratch stores live under the system temp dir -
//! outside every git checkout, as the rules require - and are removed on drop.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use base64::Engine as _;
use flowtilla_server::recorder::clock::{civil_from_days, days_from_civil, today};
use flowtilla_server::recorder::record::{
    encode_chunks, is_hop_by_hop, is_redacted, redact_headers, text_or_b64, REDACTED,
};
use flowtilla_server::recorder::store::{append_record, check_store, expire, list_record_files, prepare_store};
use flowtilla_server::recorder::{
    Recorder, RecorderConfig, DEFAULT_MAX_BYTES, DEFAULT_RECORD_CAP, DEFAULT_RETAIN_DAYS,
};

/// A scratch directory under the system temp dir, removed on drop. Every store
/// here lives inside one, outside every git checkout.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("flowtilla_rc1b_it_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("the scratch dir");
        Self(dir)
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The `YYYY-MM-DD.jsonl` name of the day `offset` days before today (UTC).
fn day_file(offset: i64) -> String {
    let (year, month, day) = today();
    let days = days_from_civil(year, month, day) - offset;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}.jsonl")
}

/// Write a day file of `bytes` `b` bytes for the day `offset` days before today.
fn write_day_file(store: &Path, offset: i64, bytes: usize) {
    let body = vec![b'b'; bytes];
    std::fs::write(store.join(day_file(offset)), body).expect("the day file writes");
}

/// A `from_env` getter over a fixed map, the test's stand-in for the process
/// environment.
fn env_map(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
    let map: HashMap<String, String> = pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect();
    move |key: &str| map.get(key).cloned()
}

// --- the git-checkout and symlink refusals ----------------------------------

/// A store whose real path, or any parent of it, holds a `.git` entry is refused
/// - the store itself under a `.git`, and a store two levels under one.
#[test]
fn a_store_in_a_git_checkout_is_refused() {
    let scratch = Scratch::new("git_store");
    let repo = scratch.join("repo");
    std::fs::create_dir_all(repo.join(".git")).expect("the .git");
    std::fs::create_dir_all(repo.join("store")).expect("the store dir");
    let err = check_store(&repo.join("store")).expect_err("a store under a .git is refused");
    assert!(err.contains(".git"), "{err}");
    assert!(err.to_lowercase().contains("git"), "{err}");

    // A worktree's `.git` is a file, not a directory; the refusal is the same.
    let worktree = scratch.join("worktree");
    std::fs::create_dir_all(worktree.join("nested")).expect("the nested dir");
    std::fs::write(worktree.join(".git"), "gitdir: /elsewhere").expect("the .git file");
    let err = check_store(&worktree.join("nested")).expect_err("a store under a worktree .git is refused");
    assert!(err.contains(".git"), "{err}");
}

/// A store path whose tail is missing but whose `..` walks back into a git
/// checkout is still refused: the fallback resolves `..` component by component
/// (Python's non-strict `os.path.realpath`), so the store's real path is the one
/// inside the checkout and the `.git` walk finds it. Nothing is created.
#[test]
fn a_dotdot_store_into_a_git_checkout_is_refused() {
    let scratch = Scratch::new("dotdot_git");
    let repo = scratch.join("repo");
    std::fs::create_dir_all(repo.join(".git")).expect("the .git");
    // `new` does not exist: the path's deepest existing prefix is the scratch
    // root, so the fallback canonicalises that and re-appends the rest, `..`
    // popping `new` as Python's realpath would.
    let store = scratch.join("new").join("..").join("repo").join("store");
    let err = check_store(&store).expect_err("a .. into a git checkout is refused");
    assert!(err.contains(".git"), "{err}");
    assert!(
        !scratch.join("new").exists(),
        "the missing prefix is never created: {}",
        scratch.join("new").display()
    );
    assert!(
        !repo.join("store").exists(),
        "the store is never created inside the checkout: {}",
        repo.join("store").display()
    );
}

/// A dangling symlink pointing into a git checkout (its target missing) is
/// still refused, also after a `..` and with a `..` after it: the fallback reads
/// the link as Python's realpath does. Nothing is created.
#[test]
fn a_dangling_symlink_into_a_git_checkout_is_refused() {
    let scratch = Scratch::new("dangling_link_git");
    let repo = scratch.join("repo");
    std::fs::create_dir_all(repo.join(".git")).expect("the .git");
    std::os::unix::fs::symlink(repo.join("missing"), scratch.join("lnk")).expect("the link");
    for store in [
        scratch.join("lnk").join("store"),
        scratch.join("new").join("..").join("lnk").join("store"),
        scratch.join("new").join("..").join("lnk").join("..").join("store"),
    ] {
        let err = check_store(&store).expect_err("a dangling link into a git checkout is refused");
        assert!(err.contains(".git"), "{}: {err}", store.display());
    }
    assert!(!scratch.join("new").exists(), "the missing prefix is never created");
    assert!(!repo.join("missing").exists(), "nothing is created inside the checkout");
    assert!(!repo.join("store").exists(), "nothing is created inside the checkout");
}

/// A chain of 45 dangling-ended symlinks into a git checkout is followed to
/// its end, as Python's realpath follows it (no depth cap), and refused.
#[test]
fn a_long_symlink_chain_into_a_git_checkout_is_refused() {
    let scratch = Scratch::new("long_chain_git");
    let repo = scratch.join("repo");
    std::fs::create_dir_all(repo.join(".git")).expect("the .git");
    std::os::unix::fs::symlink(repo.join("missing"), scratch.join("l45")).expect("the last link");
    for n in (1..45).rev() {
        std::os::unix::fs::symlink(scratch.join(&format!("l{}", n + 1)), scratch.join(&format!("l{n}")))
            .expect("a chain link");
    }
    let store = scratch.join("new").join("..").join("l1").join("store");
    let err = check_store(&store).expect_err("a long chain into a git checkout is refused");
    assert!(err.contains(".git"), "{err}");
    assert!(!repo.join("missing").exists(), "nothing is created inside the checkout");
}

/// A symlink reached after a `..` past a missing component, pointing inside a
/// git checkout, is still refused: the fallback follows it as Python's realpath
/// does, so the `.git` walk starts inside the checkout. Nothing is created.
#[test]
fn a_symlink_after_dotdot_into_a_git_checkout_is_refused() {
    let scratch = Scratch::new("dotdot_link_git");
    let repo = scratch.join("repo");
    std::fs::create_dir_all(repo.join(".git")).expect("the .git");
    std::fs::create_dir_all(repo.join("inner")).expect("the inner dir");
    std::os::unix::fs::symlink(repo.join("inner"), scratch.join("lnk")).expect("the link");
    let store = scratch.join("new").join("..").join("lnk").join("store");
    let err = check_store(&store).expect_err("a link after .. into a git checkout is refused");
    assert!(err.contains(".git"), "{err}");
    assert!(!scratch.join("new").exists(), "the missing prefix is never created");
    assert!(
        !repo.join("inner").join("store").exists(),
        "the store is never created inside the checkout"
    );
}

/// The golden: for a store path with a missing tail, the Rust fallback resolves
/// exactly as Python's non-strict `os.path.realpath` does - an existing symlink
/// is followed, `..` pops the last resolved component even past a component that
/// does not exist, `.` is skipped. Every expected path comes from `python3`
/// itself, so the test is the oracle, not a guess.
#[test]
fn realpath_matches_python_for_missing_tails() {
    let scratch = Scratch::new("realpath_golden");
    // The scratch root must be outside every git checkout for check_store to
    // answer Ok at all; the system temp dir is, but the test proves it.
    let mut candidate = scratch.0.as_path();
    loop {
        assert!(
            std::fs::symlink_metadata(candidate.join(".git")).is_err(),
            "the scratch root is inside a git checkout at {}",
            candidate.display()
        );
        match candidate.parent() {
            Some(parent) if parent != candidate => candidate = parent,
            _ => break,
        }
    }
    std::fs::create_dir_all(scratch.join("a")).expect("the a dir");
    std::os::unix::fs::symlink(scratch.join("a"), scratch.join("link")).expect("the link");
    std::os::unix::fs::symlink(scratch.join("nowhere").join("deeper"), scratch.join("dangling"))
        .expect("the dangling link");
    std::os::unix::fs::symlink("nowhere2", scratch.join("relative")).expect("the relative link");
    std::os::unix::fs::symlink("selfloop", scratch.join("selfloop")).expect("the loop");
    std::os::unix::fs::symlink("twice/../twice", scratch.join("twice")).expect("the double loop");

    let cases = [
        // `..` past a missing component: pops `missing`, lands in `a`.
        scratch.join("missing").join("..").join("a").join("store"),
        // Two `..` past two missing components.
        scratch
            .join("missing")
            .join("deeper")
            .join("..")
            .join("..")
            .join("a")
            .join("store"),
        // A missing tail after an existing prefix.
        scratch.join("a").join("missing").join("..").join("store"),
        // A symlink in the existing part is followed before the `..` pops.
        scratch.join("link").join("missing").join("..").join("store"),
        // `.` components are skipped, as Components normalises them.
        scratch.join("a").join(".").join("missing").join(".").join("store"),
        // A symlink reached only after a `..` past a missing component is
        // still followed.
        scratch.join("missing").join("..").join("link").join("store"),
        // A dangling symlink (absolute target, missing) is read and followed,
        // also when a `..` comes after it.
        scratch.join("missing").join("..").join("dangling").join("store"),
        scratch
            .join("missing")
            .join("..")
            .join("dangling")
            .join("..")
            .join("store"),
        // A dangling symlink with a relative target resolves against its own
        // directory.
        scratch.join("missing").join("..").join("relative").join("store"),
        // A symlink loop keeps the path as written.
        scratch.join("missing").join("..").join("selfloop").join("store"),
        // A loop that re-enters itself twice through `..` ends (each link is
        // resolved once).
        scratch.join("missing").join("..").join("twice").join("store"),
    ];
    for case in &cases {
        let expected = python_realpath(case);
        let real = check_store(case).unwrap_or_else(|err| panic!("{} must pass: {err}", case.display()));
        assert_eq!(real, expected, "{} resolves as Python does", case.display());
    }
}

/// Python's non-strict `os.path.realpath` for one path: the golden oracle the
/// Rust fallback is held to.
fn python_realpath(path: &Path) -> PathBuf {
    let output = std::process::Command::new("python3")
        .args(["-I", "-c", "import os,sys; print(os.path.realpath(sys.argv[1]))"])
        .arg(path)
        .output()
        .unwrap_or_else(|err| panic!("python3 runs: {err}"));
    assert!(
        output.status.success(),
        "python3 realpath of {} succeeds: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).expect("python3 writes UTF-8");
    PathBuf::from(text.trim_end_matches('\n'))
}

/// A symlink at the store path is refused rather than followed, even when its
/// target is clean.
#[test]
fn a_symlink_store_is_refused() {
    let scratch = Scratch::new("symlink_store");
    let real = scratch.join("real");
    std::fs::create_dir_all(&real).expect("the real dir");
    let link = scratch.join("link");
    std::os::unix::fs::symlink(&real, &link).expect("the symlink");
    let err = check_store(&link).expect_err("a symlink store is refused");
    assert!(err.contains("symlink"), "{err}");
    // The target itself is clean, so a store pointed at it directly is fine.
    assert!(check_store(&real).is_ok());
}

/// A clean store (no `.git` anywhere up, not a symlink) passes and resolves to an
/// absolute real path.
#[test]
fn a_clean_store_passes() {
    let scratch = Scratch::new("clean_store");
    let store = scratch.join("store");
    let real = check_store(&store).expect("a clean store passes");
    assert!(real.is_absolute(), "{real:?}");
}

/// `Recorder::new` refuses a store in a git checkout and a symlink store, and
/// accepts a clean one.
#[test]
fn recorder_new_refuses_bad_stores() {
    let scratch = Scratch::new("recorder_new");
    let repo = scratch.join("repo");
    std::fs::create_dir_all(repo.join(".git")).expect("the .git");
    let config = RecorderConfig {
        store: repo.join("store"),
        retain_days: DEFAULT_RETAIN_DAYS,
        max_bytes: DEFAULT_MAX_BYTES,
        record_cap: usize::try_from(DEFAULT_RECORD_CAP).expect("the cap fits"),
    };
    assert!(Recorder::new(config).is_err(), "a store in a git checkout is refused");

    let real = scratch.join("real");
    std::fs::create_dir_all(&real).expect("the real dir");
    let link = scratch.join("link");
    std::os::unix::fs::symlink(&real, &link).expect("the symlink");
    let config = RecorderConfig {
        store: link,
        retain_days: DEFAULT_RETAIN_DAYS,
        max_bytes: DEFAULT_MAX_BYTES,
        record_cap: usize::try_from(DEFAULT_RECORD_CAP).expect("the cap fits"),
    };
    assert!(Recorder::new(config).is_err(), "a symlink store is refused");
}

// --- the modes --------------------------------------------------------------

/// The store directory is mode 0700 (an existing 0755 one is forced to 0700) and
/// a day file is mode 0600 (an existing 0644 one is forced to 0600).
#[test]
fn store_and_day_file_modes() {
    let scratch = Scratch::new("modes");
    let store = scratch.join("store");
    std::fs::create_dir_all(&store).expect("the store dir");
    set_mode(&store, 0o755);
    prepare_store(&store).expect("the store prepares");
    assert_eq!(mode_of(&store), 0o700, "the store directory is 0700");

    let day = store.join(day_file(0));
    std::fs::write(&day, b"{}\n").expect("the day file");
    set_mode(&day, 0o644);
    append_record(&day, b"{}\n").expect("the append");
    assert_eq!(mode_of(&day), 0o600, "the day file is 0600");
}

#[cfg(unix)]
fn set_mode(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).expect("the chmod");
}

#[cfg(unix)]
fn mode_of(path: &Path) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path).expect("the metadata").permissions().mode() & 0o777
}

// --- the per-day file naming ------------------------------------------------

/// The day file name is `YYYY-MM-DD.jsonl` of a real UTC date; anything else -
/// a wrong shape, an impossible date, another extension - is not a record file.
#[test]
fn day_file_naming() {
    let scratch = Scratch::new("naming");
    let store = scratch.join("store");
    prepare_store(&store).expect("the store prepares");
    // Today's record file, a yesterday one, and three decoys.
    std::fs::write(store.join(day_file(0)), b"{}\n").expect("today");
    std::fs::write(store.join(day_file(1)), b"{}\n").expect("yesterday");
    std::fs::write(store.join("notes.txt"), b"keep").expect("a decoy");
    std::fs::write(store.join("2026-13-01.jsonl"), b"{}\n").expect("an impossible month");
    std::fs::write(store.join("2026-12-17.json"), b"{}\n").expect("a wrong extension");
    let files = list_record_files(&store);
    let names: Vec<&str> = files.iter().map(|(_d, name, _p)| name.as_str()).collect();
    assert_eq!(names.len(), 2, "only the two real day files: {names:?}");
    assert!(names.contains(&day_file(0).as_str()), "{names:?}");
    assert!(names.contains(&day_file(1).as_str()), "{names:?}");
}

// --- the privacy redaction --------------------------------------------------

/// Every secret header's value is recorded as `<redacted>`, matched
/// case-insensitively; every other header keeps its value. This is the red/restore
/// pin: break the redaction list and this fails.
#[test]
fn every_secret_header_is_redacted() {
    let pairs = vec![
        ("Authorization".to_owned(), "Bearer top-secret".to_owned()),
        ("authorization".to_owned(), "lower-secret".to_owned()),
        ("Proxy-Authorization".to_owned(), "proxy-secret".to_owned()),
        ("X-Api-Key".to_owned(), "key-secret".to_owned()),
        ("x-api-key".to_owned(), "key2-secret".to_owned()),
        ("api-key".to_owned(), "key3-secret".to_owned()),
        ("Cookie".to_owned(), "session=cookie-secret".to_owned()),
        ("Set-Cookie".to_owned(), "id=setcookie-secret".to_owned()),
        ("Content-Type".to_owned(), "application/json".to_owned()),
        ("X-Trace".to_owned(), "kept".to_owned()),
    ];
    let redacted = redact_headers(&pairs);
    // Every secret header's value is gone, replaced by the placeholder.
    for (index, (name, _)) in pairs.iter().enumerate() {
        if is_redacted(name) {
            assert_eq!(redacted[index].1, REDACTED, "{name} is redacted");
        } else {
            assert_eq!(redacted[index].1, pairs[index].1, "{name} keeps its value");
        }
    }
    // No secret value survives anywhere in the recorded pairs.
    let json = serde_json::to_string(&redacted).expect("the pairs serialise");
    for secret in [
        "top-secret",
        "lower-secret",
        "proxy-secret",
        "key-secret",
        "key2-secret",
        "key3-secret",
        "cookie-secret",
        "setcookie-secret",
    ] {
        assert!(!json.contains(secret), "the secret {secret} leaked into the record");
    }
    // The six secret names are exactly the recorder's list.
    assert_eq!(REDACTED_HEADERS_LEN, 6);
    assert!(is_redacted("COOKIE") && is_redacted("Set-Cookie") && is_redacted("API-Key"));
    // Hop-by-hop is a separate, response-only rule.
    assert!(is_hop_by_hop("Connection") && is_hop_by_hop("transfer-encoding"));
    assert!(!is_hop_by_hop("content-type"));
}

const REDACTED_HEADERS_LEN: usize = flowtilla_server::recorder::record::REDACTED_HEADERS.len();

// --- the text-or-base64 encoding --------------------------------------------

/// A body or chunk that is valid UTF-8 is recorded as text; one that is not is
/// recorded as base64 with the flag set, decoding back to the original bytes.
#[test]
fn text_or_base64_encoding() {
    assert_eq!(text_or_b64(b"hello world"), ("hello world".to_owned(), false));
    assert_eq!(text_or_b64(b""), (String::new(), false));
    // A valid multi-byte sequence is text.
    let (text, flag) = text_or_b64("héllo → 世界".as_bytes());
    assert!(!flag && text == "héllo → 世界");
    // A lone continuation byte is not UTF-8: base64, flagged, and it decodes back.
    let raw = [0xff, 0xfe, 0x00, 0x41];
    let (text, flag) = text_or_b64(&raw);
    assert!(flag);
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(&text)
        .expect("valid base64");
    assert_eq!(decoded, raw);

    // Chunks go base64 only when a piece is not UTF-8 on its own, and then EVERY
    // piece is base64 (recorder.py's per-piece decode, all-or-nothing).
    let text_pieces = vec![(1.0, b"aa".to_vec()), (2.0, b"bb".to_vec())];
    let (chunks, flag) = encode_chunks(&text_pieces);
    assert!(!flag);
    assert_eq!(chunks, vec![(1.0, "aa".to_owned()), (2.0, "bb".to_owned())]);
    let mixed = vec![(1.0, b"aa".to_vec()), (2.0, vec![0xff])];
    let (chunks, flag) = encode_chunks(&mixed);
    assert!(flag);
    assert_eq!(
        chunks[0],
        (1.0, base64::engine::general_purpose::STANDARD.encode(b"aa"))
    );
}

// --- the retention rules ----------------------------------------------------

/// The age rule: a day file older than `retain_days` goes, one exactly at the
/// boundary stays, and today's always stays.
#[test]
fn expiry_deletes_only_old_day_files() {
    let scratch = Scratch::new("expire_age");
    let store = scratch.join("store");
    prepare_store(&store).expect("the store prepares");
    write_day_file(&store, 0, 10); // today - kept
    write_day_file(&store, 13, 10); // 13 days old, within 14 - kept
    write_day_file(&store, 14, 10); // exactly 14 - the boundary, kept
    write_day_file(&store, 15, 10); // 15 days old - deleted
    std::fs::write(store.join("notes.txt"), b"keep").expect("a decoy");

    let deleted = expire(&store, 14, u64::MAX);
    assert_eq!(deleted, vec![day_file(15)], "only the 15-day-old file is deleted");
    assert!(store.join(day_file(0)).is_file(), "today stays");
    assert!(store.join(day_file(13)).is_file(), "13 days stays");
    assert!(store.join(day_file(14)).is_file(), "the boundary stays");
    assert!(!store.join(day_file(15)).exists(), "15 days is deleted");
    assert!(store.join("notes.txt").is_file(), "a non-record file is never touched");
}

/// The byte cap: the oldest day files go until the store is under the cap, and
/// today's file is never deleted even when it alone is over the cap.
#[test]
fn expiry_deletes_oldest_under_the_byte_cap() {
    let scratch = Scratch::new("expire_bytes");
    let store = scratch.join("store");
    prepare_store(&store).expect("the store prepares");
    write_day_file(&store, 2, 100);
    write_day_file(&store, 1, 100);
    write_day_file(&store, 0, 100);
    // Cap 250: the total is 300, so the oldest (2 days) goes, leaving 200 <= 250.
    let deleted = expire(&store, 14, 250);
    assert_eq!(deleted, vec![day_file(2)], "the oldest non-today file is deleted");
    assert!(store.join(day_file(1)).is_file());
    assert!(store.join(day_file(0)).is_file(), "today is never deleted");

    // Today's file alone over the cap: no victims, nothing deleted.
    let scratch2 = Scratch::new("expire_bytes_today");
    let store2 = scratch2.join("store");
    prepare_store(&store2).expect("the store prepares");
    write_day_file(&store2, 0, 100);
    let deleted = expire(&store2, 14, 50);
    assert!(deleted.is_empty(), "today's file alone over the cap deletes nothing");
    assert!(store2.join(day_file(0)).is_file());
}

/// `Recorder::expire` runs the same rules over the recorder's own store, and the
/// start-up pass deletes what the age rule says.
#[test]
fn recorder_expire_runs_the_rules() {
    let scratch = Scratch::new("recorder_expire");
    let store = scratch.join("store");
    prepare_store(&store).expect("the store prepares");
    write_day_file(&store, 0, 10);
    write_day_file(&store, 20, 10);
    let config = RecorderConfig {
        store: store.clone(),
        retain_days: 14,
        max_bytes: DEFAULT_MAX_BYTES,
        record_cap: usize::try_from(DEFAULT_RECORD_CAP).expect("the cap fits"),
    };
    let recorder = Recorder::new(config).expect("the recorder starts");
    let deleted = recorder.expire();
    assert_eq!(deleted, vec![day_file(20)], "the 20-day-old file is deleted");
    assert!(recorder.flush(), "the flush acknowledges");
    assert!(store.join(day_file(0)).is_file(), "today stays");
    assert!(!store.join(day_file(20)).exists(), "the old file is gone");
}

// --- the refused settings ---------------------------------------------------

/// `FLOWTILLA_RECORD_STORE` unset, empty or whitespace-only is the recorder OFF;
/// a set store is configured with the default bounds.
#[test]
fn config_off_when_the_store_is_unset_or_empty() {
    assert!(RecorderConfig::from_env(env_map(&[]))
        .expect("no store is off")
        .is_none());
    assert!(RecorderConfig::from_env(env_map(&[("FLOWTILLA_RECORD_STORE", "")]))
        .expect("an empty store is off")
        .is_none());
    assert!(RecorderConfig::from_env(env_map(&[("FLOWTILLA_RECORD_STORE", "   ")]))
        .expect("a whitespace store is off")
        .is_none());

    let config = RecorderConfig::from_env(env_map(&[("FLOWTILLA_RECORD_STORE", "/some/store")]))
        .expect("a set store configures")
        .expect("some config");
    assert_eq!(config.store, PathBuf::from("/some/store"));
    assert_eq!(config.retain_days, DEFAULT_RETAIN_DAYS);
    assert_eq!(config.max_bytes, DEFAULT_MAX_BYTES);
    assert_eq!(
        config.record_cap,
        usize::try_from(DEFAULT_RECORD_CAP).expect("the cap fits")
    );
}

/// The three bounds read from the environment, and an invalid one - a non-integer
/// or a number below 1 - refuses with a sentence naming the variable.
#[test]
fn config_reads_the_bounds_and_refuses_bad_ones() {
    let config = RecorderConfig::from_env(env_map(&[
        ("FLOWTILLA_RECORD_STORE", "/some/store"),
        ("FLOWTILLA_RECORD_RETAIN_DAYS", "7"),
        ("FLOWTILLA_RECORD_MAX_BYTES", "1000"),
        ("FLOWTILLA_RECORD_CAP", "2048"),
    ]))
    .expect("the bounds parse")
    .expect("some config");
    assert_eq!(config.retain_days, 7);
    assert_eq!(config.max_bytes, 1000);
    assert_eq!(config.record_cap, 2048);

    for (key, bad) in [
        ("FLOWTILLA_RECORD_RETAIN_DAYS", "0"),
        ("FLOWTILLA_RECORD_RETAIN_DAYS", "not-a-number"),
        ("FLOWTILLA_RECORD_MAX_BYTES", "0"),
        ("FLOWTILLA_RECORD_MAX_BYTES", "-1"),
        ("FLOWTILLA_RECORD_CAP", "0"),
        ("FLOWTILLA_RECORD_CAP", "huge"),
    ] {
        let env = [("FLOWTILLA_RECORD_STORE", "/some/store"), (key, bad)];
        let err = RecorderConfig::from_env(env_map(&env)).expect_err("{key}={bad} is refused");
        assert!(err.contains(key), "the refusal names {key}: {err}");
    }
}

/// An empty bound variable means the default (unset-like), not a refusal.
#[test]
fn config_empty_bound_is_the_default() {
    let config = RecorderConfig::from_env(env_map(&[
        ("FLOWTILLA_RECORD_STORE", "/some/store"),
        ("FLOWTILLA_RECORD_RETAIN_DAYS", ""),
        ("FLOWTILLA_RECORD_MAX_BYTES", "  "),
    ]))
    .expect("an empty bound is the default")
    .expect("some config");
    assert_eq!(config.retain_days, DEFAULT_RETAIN_DAYS);
    assert_eq!(config.max_bytes, DEFAULT_MAX_BYTES);
}
