//! EU10 step A: the wire tap. One transcript file per engine process:
//! `<dir>/<model-alias>/<generation>.wire`, header first, then one
//! record per line in the order the bytes crossed the pipes.
//!
//! `> <line>` is a line written to the engine's stdin, `>raw <n>` plus
//! the next line (the `n` bytes base64-encoded) is a raw prompt body
//! behind its header line, and `< <line>` is a line read from the
//! engine's stdout, unframed. The stdin writer thread, the pre-READY
//! pump and the post-READY pump all write through one shared handle;
//! every record is one locked write, so records never interleave.
//! Writes are best-effort: an I/O error warns once and turns the tap
//! off for that process, never failing a request or the engine. When
//! the tap is off the callers hold no handle and check an `Option`
//! only.

use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, PoisonError};

use base64::Engine as _;

/// The transcript of one engine process.
#[allow(clippy::disallowed_types)] // tools/lint-allows.toml: the tap file is shared by the stdin writer and the two reader threads; the lock is held only for one write, never across an await
pub(crate) struct WireTap {
    /// The transcript file, `None` once a write has failed.
    file: std::sync::Mutex<Option<File>>,
    /// The model's alias, for the one warning on failure.
    alias: String,
}

#[allow(clippy::disallowed_types)] // tools/lint-allows.toml: see the struct
impl WireTap {
    /// Open `<dir>/<alias>/<generation>.wire`, making the directories
    /// and writing the header. `None` when `dir` is `None` (the tap is
    /// off) or when the file cannot be opened - one warning either way
    /// for the failure, and the process runs untapped.
    pub(crate) fn open(dir: Option<&Path>, alias: &str, generation: u64) -> Option<Arc<Self>> {
        let dir = dir?;
        // An alias is one path component: a separator, `.` or `..` or
        // an empty alias would join outside (or not into) the tap
        // dir, so refuse the tap with one warning instead.
        if alias.is_empty() || alias == "." || alias == ".." || alias.contains('/') || alias.contains('\\') {
            tracing::warn!(
                model = %alias,
                generation,
                "wire tap alias is not a single path component; continuing without it"
            );
            return None;
        }
        let parent = dir.join(alias);
        let opened = (|| -> std::io::Result<File> {
            std::fs::create_dir_all(&parent)?;
            // Never overwrite: `create_new` fails on an existing
            // `<generation>.wire`, so take `-2`, `-3`, ... until a
            // fresh name is found; any other error is a real failure.
            let mut suffix = 1u64;
            loop {
                let name = if suffix == 1 {
                    format!("{generation}.wire")
                } else {
                    format!("{generation}-{suffix}.wire")
                };
                let mut file = match std::fs::OpenOptions::new()
                    .create_new(true)
                    .write(true)
                    .open(parent.join(&name))
                {
                    Ok(file) => file,
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                        suffix += 1;
                        continue;
                    }
                    Err(error) => return Err(error),
                };
                writeln!(file, "# flowtilla wire tap v1 model={alias} generation={generation}")?;
                file.flush()?;
                return Ok(file);
            }
        })();
        match opened {
            Ok(file) => Some(Arc::new(Self {
                file: std::sync::Mutex::new(Some(file)),
                alias: alias.to_string(),
            })),
            Err(error) => {
                tracing::warn!(
                    model = %alias,
                    generation,
                    %error,
                    "wire tap could not be opened; continuing without it"
                );
                None
            }
        }
    }

    /// Write one already-formatted record (without its trailing
    /// newline). A failed write warns once and disables the tap.
    fn write_record(&self, record: &str) {
        let mut guard = self.file.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(file) = guard.as_mut() else {
            return;
        };
        if file
            .write_all(record.as_bytes())
            .and_then(|()| file.write_all(b"\n"))
            .and_then(|()| file.flush())
            .is_err()
        {
            tracing::warn!(model = %self.alias, "wire tap write failed; turning the tap off for this process");
            *guard = None;
        }
    }

    /// Record that a stdin write, already recorded by [`Self::stdin`]
    /// before the write, failed.
    pub(crate) fn stdin_write_failed(&self) {
        self.write_record("# stdin write failed");
    }

    /// Record one stdin write, as the writer thread carried it: a
    /// header line alone, or a header line plus the raw body bytes
    /// behind it (`wire::Command::to_parts` sends the body with no
    /// trailing newline).
    pub(crate) fn stdin(&self, bytes: &[u8]) {
        self.write_record(&stdin_record(bytes));
    }

    /// Record one stdout line, as the reader saw it, unframed.
    pub(crate) fn stdout(&self, line: &str) {
        self.write_record(&format!("< {line}"));
    }
}

/// The record(s) for one stdin write, joined by newlines: `> <head>`,
/// and for a write with bytes behind the first newline, `>raw <n>`
/// followed by the body base64-encoded on the next line.
fn stdin_record(bytes: &[u8]) -> String {
    let Some(at) = bytes.iter().position(|byte| *byte == b'\n') else {
        return format!("> {}", String::from_utf8_lossy(bytes));
    };
    let head = String::from_utf8_lossy(&bytes[..at]).into_owned();
    let body = &bytes[at + 1..];
    if body.is_empty() {
        return format!("> {head}");
    }
    let encoded = base64::engine::general_purpose::STANDARD.encode(body);
    format!("> {head}\n>raw {}\n{encoded}", body.len())
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)] // tools/lint-allows.toml: the unit tests assert on opened transcripts
mod tests {
    use super::stdin_record;

    #[test]
    fn existing_generation_gets_a_numeric_suffix_instead_of_overwriting() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/wire_tap_suffix");
        let _ = std::fs::remove_dir_all(&dir);
        let first = super::WireTap::open(Some(&dir), "alias", 1).expect("the first tap opens");
        first.stdin(b"STATS\n");
        let second = super::WireTap::open(Some(&dir), "alias", 1).expect("the second tap opens");
        second.stdin(b"QUIT\n");
        let third = super::WireTap::open(Some(&dir), "alias", 1).expect("the third tap opens");
        drop(third);
        drop(second);
        drop(first);
        assert_eq!(
            std::fs::read_to_string(dir.join("alias").join("1.wire")).expect("1.wire reads"),
            "# flowtilla wire tap v1 model=alias generation=1\n> STATS\n",
            "the first transcript is not overwritten"
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("alias").join("1-2.wire")).expect("1-2.wire reads"),
            "# flowtilla wire tap v1 model=alias generation=1\n> QUIT\n"
        );
        assert!(dir.join("alias").join("1-3.wire").exists(), "the third open takes -3");
    }

    #[test]
    fn unsafe_alias_is_refused_without_creating_a_directory() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/wire_tap_alias");
        let _ = std::fs::remove_dir_all(&dir);
        for alias in ["", ".", "..", "a/b", "a\\b"] {
            assert!(
                super::WireTap::open(Some(&dir), alias, 1).is_none(),
                "alias {alias:?} is refused"
            );
        }
        assert!(!dir.exists(), "no directory is created for a refused alias");
    }

    #[test]
    fn stdin_write_failed_is_a_comment_record() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/wire_tap_unit");
        let _ = std::fs::remove_dir_all(&dir);
        let tap = super::WireTap::open(Some(&dir), "alias", 1).expect("the tap opens");
        tap.stdin(b"STATS\n");
        tap.stdin_write_failed();
        drop(tap);
        let text = std::fs::read_to_string(dir.join("alias").join("1.wire")).expect("the transcript reads");
        assert_eq!(
            text,
            "# flowtilla wire tap v1 model=alias generation=1\n> STATS\n# stdin write failed\n"
        );
    }

    #[test]
    fn plain_line_is_one_record() {
        assert_eq!(stdin_record(b"STATS\n"), "> STATS");
        assert_eq!(stdin_record(b"QUIT\n"), "> QUIT");
        assert_eq!(stdin_record(b"GEN 4 1,2,3\n"), "> GEN 4 1,2,3");
    }

    #[test]
    fn raw_body_is_base64_with_exact_count() {
        // "ab" as the fake tokenizes it, behind a PROMPT header.
        assert_eq!(stdin_record(b"PROMPT 2\nab"), "> PROMPT 2\n>raw 2\nYWI=");
        // Non-UTF-8 bytes and a newline inside the body stay bytes.
        assert_eq!(stdin_record(b"PROMPT 3\n\xff\n\x00"), "> PROMPT 3\n>raw 3\n/woA");
    }
}
