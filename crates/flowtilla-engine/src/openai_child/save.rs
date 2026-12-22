use std::fmt::Write as _;
use std::net::SocketAddr;
use std::path::Path;
use std::time::{Duration, Instant};

use flowtilla_config::profile::{Endpoint, SaveCalls};
use sha2::{Digest, Sha256};

use crate::backend::{SaveOutcome, SaveTotals, SlotRow};
use crate::outcome::EngineError;

use super::probe;

pub(crate) fn file_prefix(fingerprint: &str) -> String {
    let digest = Sha256::digest(fingerprint.as_bytes());
    let mut prefix = String::with_capacity(16);
    for byte in &digest[..8] {
        let _ = write!(prefix, "{byte:02x}");
    }
    prefix
}

pub(crate) fn file_name(prefix: &str, slot: u32) -> String {
    format!("{prefix}-slot{slot}.bin")
}

pub(crate) struct RestoreOutcome {
    restored: Vec<(u32, u64)>,
    failed: Vec<(u32, String)>,
    stale: u32,
    elapsed: Duration,
    unread: Option<String>,
}

impl SaveTotals {
    pub(crate) fn add(&mut self, outcome: &SaveOutcome) {
        self.saved += outcome.saved.len() as u64;
        self.failed += outcome.failed.len() as u64 + u64::from(outcome.unread.is_some());
        self.tokens += outcome.saved.iter().map(|(_, tokens)| tokens).sum::<u64>();
        self.seconds += outcome.elapsed.as_secs_f64();
    }
}

fn bound_message(bound_s: u64) -> String {
    format!("the {bound_s} s bound ran out")
}

fn reply_tokens(body: &[u8]) -> Option<u64> {
    let value = serde_json::from_slice::<serde_json::Value>(body).ok()?;
    for key in ["n_saved", "n_restored", "n_tokens"] {
        if let Some(token) = value.get(key) {
            return token.as_u64();
        }
    }
    None
}

fn status_failure(status: u16, body: &[u8]) -> String {
    let body = String::from_utf8_lossy(body);
    let body: String = body.chars().take(200).collect();
    format!("status {status}: {body}")
}

fn request_body(prefix: &str, slot: u32) -> Vec<u8> {
    serde_json::json!({"filename": file_name(prefix, slot)})
        .to_string()
        .into_bytes()
}

fn ids(saved: &[(u32, u64)]) -> String {
    saved
        .iter()
        .map(|(id, _)| id.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

fn tokens(saved: &[(u32, u64)]) -> u64 {
    saved.iter().map(|(_, tokens)| tokens).sum()
}

fn seconds(elapsed: Duration) -> String {
    format!("{:.1}", elapsed.as_secs_f64())
}

fn failure_list(failed: &[(u32, String)]) -> String {
    failed
        .iter()
        .map(|(id, reason)| format!("slot {id} ({reason})"))
        .collect::<Vec<_>>()
        .join(", ")
}

async fn read_slot_rows(addr: SocketAddr, slots: &Endpoint, probe_bound: Duration) -> Result<Vec<SlotRow>, String> {
    let mut rows = probe::slots(addr, slots, probe_bound)
        .await
        .map_err(|error| error.to_string())?;
    rows.sort_by_key(|row| row.id);
    Ok(rows)
}

fn dedup_slot_rows(mut rows: Vec<SlotRow>) -> Vec<SlotRow> {
    rows.dedup_by_key(|row| row.id);
    rows
}

fn unread_save(started: Instant, error: String) -> SaveOutcome {
    SaveOutcome {
        saved: Vec::new(),
        failed: Vec::new(),
        small: 0,
        elapsed: started.elapsed(),
        unread: Some(error),
    }
}

fn unread_restore(started: Instant, stale: u32, error: String) -> RestoreOutcome {
    RestoreOutcome {
        restored: Vec::new(),
        failed: Vec::new(),
        stale,
        elapsed: started.elapsed(),
        unread: Some(error),
    }
}

pub(crate) async fn save_slots(
    addr: SocketAddr,
    save: &SaveCalls,
    slots: &Endpoint,
    dir: &Path,
    prefix: &str,
    probe_bound: Duration,
) -> SaveOutcome {
    let started = Instant::now();
    let deadline = started + Duration::from_secs(save.bound_s);
    let mut outcome = SaveOutcome {
        saved: Vec::new(),
        failed: Vec::new(),
        small: 0,
        elapsed: Duration::ZERO,
        unread: None,
    };
    let rows = match read_slot_rows(addr, slots, probe_bound).await {
        Ok(rows) => dedup_slot_rows(rows),
        Err(error) => return unread_save(started, error),
    };
    for (index, row) in rows.iter().enumerate() {
        let id = row.id;
        if Instant::now() >= deadline {
            let reason = bound_message(save.bound_s);
            outcome
                .failed
                .extend(rows[index..].iter().map(|row| (row.id, reason.clone())));
            break;
        }
        let path = save.save_path.replace("{slot}", &id.to_string());
        let left = deadline.saturating_duration_since(Instant::now());
        let result = probe::post_through(addr, &path, "application/json", request_body(prefix, id), left).await;
        let (status, body) = match result {
            Ok((status, _, body)) => (status, body),
            Err(error) => {
                if matches!(&error, EngineError::TimedOut { .. }) {
                    let reason = bound_message(save.bound_s);
                    outcome.failed.push((id, reason.clone()));
                    outcome
                        .failed
                        .extend(rows[index + 1..].iter().map(|row| (row.id, reason.clone())));
                    break;
                }
                outcome.failed.push((id, error.to_string()));
                continue;
            }
        };
        if status != 200 {
            outcome.failed.push((id, status_failure(status, &body)));
            continue;
        }
        let Some(saved_tokens) = reply_tokens(&body) else {
            outcome.saved.push((id, 0));
            continue;
        };
        if saved_tokens < u64::from(save.min_tokens) {
            let _ = std::fs::remove_file(dir.join(file_name(prefix, id)));
            outcome.small += 1;
        } else {
            outcome.saved.push((id, saved_tokens));
        }
    }
    outcome.elapsed = started.elapsed();
    outcome
}

pub(crate) fn remove_stale(dir: &Path, prefix: &str) -> u32 {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return 0,
        Err(_) => return 0,
    };
    let current = format!("{prefix}-");
    let mut deleted = 0;
    for entry in entries.flatten() {
        if !entry.file_type().is_ok_and(|kind| kind.is_file()) {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.ends_with(".bin")
            && name.contains("-slot")
            && !name.starts_with(&current)
            && std::fs::remove_file(entry.path()).is_ok()
        {
            deleted += 1;
        }
    }
    deleted
}

fn has_slot_files(dir: &Path, prefix: &str) -> bool {
    let current = format!("{prefix}-slot");
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        if !entry.file_type().is_ok_and(|kind| kind.is_file()) {
            return false;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        name.starts_with(&current) && name.ends_with(".bin")
    })
}

pub(crate) async fn restore_slots(
    addr: SocketAddr,
    save: &SaveCalls,
    slots: &Endpoint,
    dir: &Path,
    prefix: &str,
    probe_bound: Duration,
) -> RestoreOutcome {
    let started = Instant::now();
    let deadline = started + Duration::from_secs(save.bound_s);
    let stale = remove_stale(dir, prefix);
    let mut outcome = RestoreOutcome {
        restored: Vec::new(),
        failed: Vec::new(),
        stale,
        elapsed: Duration::ZERO,
        unread: None,
    };
    if !has_slot_files(dir, prefix) {
        outcome.elapsed = started.elapsed();
        return outcome;
    }
    let rows = match read_slot_rows(addr, slots, probe_bound).await {
        Ok(rows) => dedup_slot_rows(rows),
        Err(error) => return unread_restore(started, stale, error),
    };
    for (index, row) in rows.iter().enumerate() {
        let id = row.id;
        let path = dir.join(file_name(prefix, id));
        if !path.exists() {
            continue;
        }
        if Instant::now() >= deadline {
            let reason = bound_message(save.bound_s);
            outcome.failed.push((id, reason.clone()));
            outcome.failed.extend(rows[index + 1..].iter().filter_map(|row| {
                let remaining = dir.join(file_name(prefix, row.id));
                remaining.exists().then(|| (row.id, reason.clone()))
            }));
            break;
        }
        let request_path = save.restore_path.replace("{slot}", &id.to_string());
        let left = deadline.saturating_duration_since(Instant::now());
        let result = probe::post_through(addr, &request_path, "application/json", request_body(prefix, id), left).await;
        let (status, body) = match result {
            Ok((status, _, body)) => (status, body),
            Err(error) => {
                if matches!(&error, EngineError::TimedOut { .. }) {
                    let reason = bound_message(save.bound_s);
                    outcome.failed.push((id, reason.clone()));
                    outcome.failed.extend(rows[index + 1..].iter().filter_map(|row| {
                        let remaining = dir.join(file_name(prefix, row.id));
                        remaining.exists().then(|| (row.id, reason.clone()))
                    }));
                    break;
                }
                outcome.failed.push((id, error.to_string()));
                let _ = std::fs::remove_file(&path);
                continue;
            }
        };
        if status == 200 {
            let _ = std::fs::remove_file(path);
            outcome.restored.push((id, reply_tokens(&body).unwrap_or(0)));
        } else {
            let _ = std::fs::remove_file(&path);
            outcome.failed.push((id, status_failure(status, &body)));
        }
    }
    outcome.elapsed = started.elapsed();
    outcome
}

pub(crate) fn save_line(outcome: &SaveOutcome, _bound_s: u64, min_tokens: u32) -> Option<String> {
    if let Some(error) = &outcome.unread {
        return Some(format!(
            "conversation save: not saved: the slot table did not read: {error}"
        ));
    }
    if outcome.saved.is_empty() && outcome.failed.is_empty() {
        if outcome.small > 0 {
            return Some(format!(
                "conversation save: nothing to keep ({} under {min_tokens} tokens)",
                outcome.small
            ));
        }
        return None;
    }
    let seconds = seconds(outcome.elapsed);
    let mut line = if outcome.failed.is_empty() {
        let count = outcome.saved.len();
        let noun = if count == 1 { "conversation" } else { "conversations" };
        format!(
            "conversation save: saved {count} {noun} (slots {}; {} tokens) in {seconds}s",
            ids(&outcome.saved),
            tokens(&outcome.saved)
        )
    } else {
        let total = outcome.saved.len() + outcome.failed.len();
        if outcome.saved.is_empty() {
            format!(
                "conversation save: saved 0 of {total} conversations in {seconds}s; not saved: {}",
                failure_list(&outcome.failed)
            )
        } else {
            format!(
                "conversation save: saved {} of {total} conversations (slots {}; {} tokens) in {seconds}s; not saved: {}",
                outcome.saved.len(),
                ids(&outcome.saved),
                tokens(&outcome.saved),
                failure_list(&outcome.failed)
            )
        }
    };
    if outcome.small > 0 {
        let _ = write!(line, "; {} under {min_tokens} tokens not kept", outcome.small);
    }
    Some(line)
}

pub(crate) fn restore_line(outcome: &RestoreOutcome) -> Option<String> {
    if let Some(error) = &outcome.unread {
        let mut line = format!("conversation restore: not restored: the slot table did not read: {error}");
        if outcome.stale > 0 {
            let _ = write!(line, "; removed {} stale save files", outcome.stale);
        }
        return Some(line);
    }
    if outcome.restored.is_empty() && outcome.failed.is_empty() && outcome.stale == 0 {
        return None;
    }
    let seconds = seconds(outcome.elapsed);
    let mut line = if outcome.restored.is_empty() {
        format!("conversation restore: restored 0 conversations in {seconds}s")
    } else {
        let count = outcome.restored.len();
        let noun = if count == 1 { "conversation" } else { "conversations" };
        format!(
            "conversation restore: restored {count} {noun} (slots {}; {} tokens) in {seconds}s",
            ids(&outcome.restored),
            tokens(&outcome.restored)
        )
    };
    if !outcome.failed.is_empty() {
        let _ = write!(line, "; not restored: {}", failure_list(&outcome.failed));
    }
    if outcome.stale > 0 {
        line.push_str("; ");
        let _ = write!(line, "removed {} stale save files", outcome.stale);
    }
    Some(line)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::Duration;

    use super::*;
    use crate::backend::SlotLive;

    #[test]
    fn file_prefix_is_stable_lowercase_hex() {
        let prefix = file_prefix("abc");
        assert_eq!(prefix, "ba7816bf8f01cfea");
        assert_eq!(prefix.len(), 16);
        assert!(prefix.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        assert_eq!(prefix, file_prefix("abc"));
    }

    #[test]
    fn remove_stale_deletes_only_other_prefix_slot_files() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../logs/tmp/openai_child_save_unit")
            .join("remove_stale");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap_or_else(|error| panic!("the unit-test folder exists: {error}"));
        let prefix = "1234567890abcdef";
        for name in [
            "1234567890abcdef-slot0.bin",
            "0000000000000000-slot0.bin",
            "deadbeef-slot1.bin",
            "0000000000000000-other.bin",
            "0000000000000000-slot0.txt",
        ] {
            std::fs::write(dir.join(name), b"kv")
                .unwrap_or_else(|error| panic!("the fixture file is written: {error}"));
        }
        std::fs::create_dir(dir.join("0000000000000000-slot2.bin"))
            .unwrap_or_else(|error| panic!("the directory fixture exists: {error}"));
        assert_eq!(remove_stale(&dir, prefix), 2);
        assert!(dir.join("1234567890abcdef-slot0.bin").exists());
        assert!(!dir.join("0000000000000000-slot0.bin").exists());
        assert!(!dir.join("deadbeef-slot1.bin").exists());
        assert!(dir.join("0000000000000000-other.bin").exists());
        assert!(dir.join("0000000000000000-slot0.txt").exists());
        assert!(dir.join("0000000000000000-slot2.bin").is_dir());
        assert_eq!(remove_stale(&dir.join("missing"), prefix), 0);
        std::fs::remove_dir_all(&dir).unwrap_or_else(|error| panic!("the unit-test folder is removed: {error}"));
    }

    #[test]
    fn duplicate_slot_rows_keep_the_first_of_each_id() {
        let row = |id, n_ctx| SlotRow {
            owner: None,
            live: SlotLive::default(),
            id,
            busy: false,
            n_ctx,
            n_past: 0,
        };
        let rows = dedup_slot_rows(vec![row(1, 10), row(1, 99), row(2, 20)]);
        let kept: Vec<(u32, u64)> = rows.iter().map(|row| (row.id, u64::from(row.n_ctx))).collect();
        assert_eq!(ids(&kept), "1, 2");
        assert_eq!(tokens(&kept), 30);
        assert_eq!(format!("{kept:?}"), "[(1, 10), (2, 20)]");
    }

    #[test]
    fn restore_line_unread_appends_stale_cleanup() {
        let mut outcome = RestoreOutcome {
            restored: Vec::new(),
            failed: Vec::new(),
            stale: 2,
            elapsed: Duration::ZERO,
            unread: Some("boom".to_string()),
        };
        assert_eq!(
            restore_line(&outcome).as_deref(),
            Some("conversation restore: not restored: the slot table did not read: boom; removed 2 stale save files")
        );
        outcome.stale = 0;
        assert_eq!(
            restore_line(&outcome).as_deref(),
            Some("conversation restore: not restored: the slot table did not read: boom")
        );
    }

    #[test]
    fn save_line_formats_full_partial_small_and_unread_outcomes() {
        let full = SaveOutcome {
            saved: vec![(0, 2048), (1, 3000)],
            failed: Vec::new(),
            small: 0,
            elapsed: Duration::from_millis(1300),
            unread: None,
        };
        assert_eq!(
            save_line(&full, 10, 1024).as_deref(),
            Some("conversation save: saved 2 conversations (slots 0, 1; 5048 tokens) in 1.3s")
        );
        let partial = SaveOutcome {
            saved: vec![(0, 2048)],
            failed: vec![(1, "status 500: no".to_string())],
            small: 0,
            elapsed: Duration::ZERO,
            unread: None,
        };
        assert_eq!(
            save_line(&partial, 10, 1024).as_deref(),
            Some("conversation save: saved 1 of 2 conversations (slots 0; 2048 tokens) in 0.0s; not saved: slot 1 (status 500: no)")
        );
        let none_saved = SaveOutcome {
            saved: Vec::new(),
            failed: vec![(0, "boom".to_string())],
            small: 0,
            elapsed: Duration::ZERO,
            unread: None,
        };
        assert_eq!(
            save_line(&none_saved, 10, 1024).as_deref(),
            Some("conversation save: saved 0 of 1 conversations in 0.0s; not saved: slot 0 (boom)")
        );
        let all_small = SaveOutcome {
            saved: Vec::new(),
            failed: Vec::new(),
            small: 2,
            elapsed: Duration::ZERO,
            unread: None,
        };
        assert_eq!(
            save_line(&all_small, 10, 1024).as_deref(),
            Some("conversation save: nothing to keep (2 under 1024 tokens)")
        );
        let unread = SaveOutcome {
            saved: Vec::new(),
            failed: Vec::new(),
            small: 0,
            elapsed: Duration::ZERO,
            unread: Some("boom".to_string()),
        };
        assert_eq!(
            save_line(&unread, 10, 1024).as_deref(),
            Some("conversation save: not saved: the slot table did not read: boom")
        );
    }
}
