//! The vision scratch directory and its scratch-file naming
//! (`MV1b` slice 3, plan §2 "Cache"): `serve/engine/vision.py` 156-164
//! `_vision_dir`, 40-45 `_unlink_quietly`, and the per-attempt file names of
//! 463-464, 534-535 and 407.
//!
//! `rust_differs`: the Windows Low-integrity labeling (`vision.py` 82-153,
//! 160-163) is dropped - flowtilla serves Linux (design §2 "Image sources",
//! Windows handling) - so the directory is the plain `mkdtemp` equivalent:
//! `temp_dir()/basalt-vision-<8 hex>`, created 0700 in one step (the Python's
//! `tempfile.mkdtemp` is atomic too), removed on close (`vision.py` 642, 684:
//! `shutil.rmtree(..., ignore_errors=True)`). The attempt tags are the
//! `uuid4().hex[:8]` / `[:12]` equivalents: per-process-random plus a
//! counter, unique where the Python's uuids are.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// `vision.py` 164: `tempfile.mkdtemp(prefix="basalt-vision-")`.
const PREFIX: &str = "basalt-vision-";

/// The scratch directory: images in, embeddings out, shared with the encoder
/// by path (`vision.py` 156-159). Owned by the backend that created it;
/// removed when the last handle drops (the Python's `close()`).
#[derive(Debug)]
pub struct VisionDir {
    path: PathBuf,
}

impl VisionDir {
    /// A fresh private directory (`mkdtemp`): the name is claimed with
    /// `mkdirat` at mode 0700, retrying on a name already taken, so no other
    /// user's process can read or pre-create what lands in it.
    ///
    /// # Errors
    /// The `mkdirat` failure when the temp directory cannot be written.
    pub fn create() -> std::io::Result<Self> {
        let base = std::env::temp_dir();
        for _ in 0..1000 {
            let name = format!("{PREFIX}{}", tag(8));
            let path = base.join(&name);
            // mkdirat never follows a pre-created symlink onto the name, and
            // fails on an existing entry - the mkdtemp claim.
            match rustix::fs::mkdirat(rustix::fs::CWD, path.as_os_str(), rustix::fs::Mode::from(0o700)) {
                Ok(()) => return Ok(Self { path }),
                // rustix 1.x's `io::Result` is `Result<_, Errno>`: the name is
                // taken, claim the next one (mkdtemp's loop).
                Err(e) if e == rustix::io::Errno::EXIST => {}
                Err(e) => return Err(std::io::Error::from(e)),
            }
        }
        Err(std::io::Error::other("could not claim a scratch directory name"))
    }

    /// The directory's path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Remove the directory and everything in it, ignoring failures
    /// (`vision.py` 642, 684). Idempotent; `Drop` calls it, so the scratch
    /// never outlives the backend that owns it.
    pub fn remove(&self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

impl Drop for VisionDir {
    fn drop(&mut self) {
        self.remove();
    }
}

/// `vision.py` 40-45 `_unlink_quietly`: drop a scratch file; a file the
/// encoder still holds (or a missing file) must not fail the request.
pub fn unlink_quietly(path: &Path) {
    let _ = std::fs::remove_file(path);
}

/// The per-attempt tag (`uuid4().hex[:8]`, `vision.py` 463, 534): random per
/// process, unique per call.
#[must_use]
pub fn attempt_tag() -> String {
    tag(8)
}

/// The combined-file tag (`uuid4().hex[:12]`, `vision.py` 407, 437).
#[must_use]
pub fn combined_tag() -> String {
    tag(12)
}

/// The per-process random seed for the tags: one `RandomState` (a random key
/// per process, as the Python's uuid4 is per machine boot) plus a counter.
static SEED: OnceLock<RandomState> = OnceLock::new();
static CALLS: AtomicU64 = AtomicU64::new(0);

fn tag(hex_len: usize) -> String {
    let seed = SEED.get_or_init(RandomState::new);
    let mut hasher = seed.build_hasher();
    hasher.write_u64(CALLS.fetch_add(1, Ordering::Relaxed));
    // Hex, as `uuid4().hex` is: a u64 is at most 16 hex digits, so `{:016x}`
    // is always exactly 16 and the slice takes the leading `hex_len` of them.
    format!("{:0width$x}", hasher.finish(), width = 16)[..hex_len.min(16)].to_string()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    #[test]
    fn the_directory_is_private_and_goes_with_its_owner() {
        use std::os::unix::fs::PermissionsExt;
        let dir = VisionDir::create().unwrap();
        let path = dir.path().to_path_buf();
        assert!(path.starts_with(std::env::temp_dir()));
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        assert!(name.starts_with(PREFIX), "{name}");
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700, "mkdtemp's private mode");
        std::fs::write(path.join("a.sve"), b"x").unwrap();
        drop(dir);
        assert!(!path.exists(), "the last handle's Drop removed it");
    }

    #[test]
    fn remove_is_idempotent_and_unlink_tolerates_missing() {
        let dir = VisionDir::create().unwrap();
        dir.remove();
        dir.remove();
        assert!(!dir.path().exists());
        unlink_quietly(&dir.path().join("never-there"));
    }

    #[test]
    fn the_tags_are_distinct() {
        let mut seen = std::collections::HashSet::new();
        for _ in 0..1000 {
            assert!(seen.insert(attempt_tag()));
            assert!(seen.insert(combined_tag()));
        }
        assert_eq!(attempt_tag().len(), 8);
        assert_eq!(combined_tag().len(), 12);
    }
}
