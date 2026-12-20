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
        let path = dir.join(alias).join(format!("{generation}.wire"));
        let opened = (|| -> std::io::Result<File> {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let mut file = File::create(&path)?;
            writeln!(file, "# flowtilla wire tap v1 model={alias} generation={generation}")?;
            file.flush()?;
            Ok(file)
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
mod tests {
    use super::stdin_record;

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
