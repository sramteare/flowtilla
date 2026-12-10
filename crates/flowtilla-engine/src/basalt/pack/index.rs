//! The pack header and section index (basalt @ 0db0a4faa `tools/model_file.py` 21-32 and
//! 277-295 `ModelFile.__init__`): the first 64 KiB hold the `<8sIIQ40s` header and the
//! `<64sQQ32s16s` entries (name NUL-padded to 64, offset, size, sha256 digest, pad), and the
//! refusals carry Python's texts - bad magic, wrong version (with the migration hint below
//! 2), a file shorter than `file_bytes`. The index checks the shape adds - `n <= MAX_SECTIONS`,
//! the index inside the window, names UTF-8, every section inside `file_bytes` - answer in
//! this module's own words, where Python would fail later or with a `struct.error`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use super::errors::{io_error, PackError, Section};
use super::layout;

/// Read the file's first 64 KiB (`model_file.py` 281-283 reads the window), or all of it when
/// the file is shorter.
fn read_window(file: &mut File) -> std::io::Result<Vec<u8>> {
    let mut window = vec![0u8; layout::HEADER_BYTES];
    let mut filled = 0;
    while filled < layout::HEADER_BYTES {
        match file.read(&mut window[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    window.truncate(filled);
    Ok(window)
}

/// Open the pack at `path` and read its index (`model_file.py` 277-295), answering the version
/// and the sections in the file's index order.
///
/// # Errors
///
/// [`PackError::Io`] when the file cannot be read; [`PackError::BadMagic`],
/// [`PackError::BadVersion`], [`PackError::Truncated`] with Python's texts;
/// [`PackError::TooManySections`], [`PackError::IndexShort`], [`PackError::BadName`] and
/// [`PackError::SectionOutside`] for an index the shape refuses.
pub(super) fn open_index(path: &Path) -> Result<(u32, BTreeMap<String, Section>), PackError> {
    let mut file = File::open(path).map_err(|err| io_error(path, err))?;
    let window = read_window(&mut file).map_err(|err| io_error(path, err))?;
    let file_size = file.metadata().map_err(|err| io_error(path, err))?.len();

    if window.len() < 8 || window[..8] != *layout::MAGIC {
        return Err(PackError::BadMagic {
            path: path.display().to_string(),
        });
    }
    if window.len() < layout::HEADER_SIZE {
        return Err(PackError::IndexShort {
            path: path.display().to_string(),
            got: window.len(),
            need: layout::HEADER_SIZE,
        });
    }
    let version = u32::from_le_bytes([window[8], window[9], window[10], window[11]]);
    if version != layout::VERSION {
        return Err(PackError::BadVersion {
            path: path.display().to_string(),
            version,
        });
    }
    let n = u32::from_le_bytes([window[12], window[13], window[14], window[15]]);
    let file_bytes = u64::from_le_bytes([
        window[16], window[17], window[18], window[19], window[20], window[21], window[22], window[23],
    ]);
    if file_size < file_bytes {
        return Err(PackError::Truncated {
            path: path.display().to_string(),
            got: file_size,
            want: file_bytes,
        });
    }
    if n as usize > layout::MAX_SECTIONS {
        return Err(PackError::TooManySections {
            path: path.display().to_string(),
            n,
        });
    }
    let need = layout::HEADER_SIZE + n as usize * layout::ENTRY_SIZE;
    if window.len() < need {
        return Err(PackError::IndexShort {
            path: path.display().to_string(),
            got: window.len(),
            need,
        });
    }

    let mut sections = BTreeMap::new();
    for i in 0..n as usize {
        let base = layout::HEADER_SIZE + i * layout::ENTRY_SIZE;
        let name = std::str::from_utf8(rstrip_nul(&window[base..base + 64]))
            .map(str::to_string)
            .map_err(|_| PackError::BadName {
                path: path.display().to_string(),
                index: i,
            })?;
        let offset = le_u64(&window[base + 64..base + 72]);
        let size = le_u64(&window[base + 72..base + 80]);
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&window[base + 80..base + 112]);
        // The shape's check: every section inside file_bytes (Python would answer short bytes
        // from `read` instead); an overflowing end is past any file.
        if offset.saturating_add(size) > file_bytes {
            return Err(PackError::SectionOutside {
                path: path.display().to_string(),
                name,
                end: offset.saturating_add(size),
                file_bytes,
            });
        }
        sections.insert(name, Section { offset, size, sha256 });
    }
    Ok((version, sections))
}

/// The entry's name with its NUL padding gone (`model_file.py` 295 `name.rstrip(b"\0")`).
fn rstrip_nul(bytes: &[u8]) -> &[u8] {
    let end = bytes.iter().rposition(|b| *b != 0).map_or(0, |i| i + 1);
    &bytes[..end]
}

/// Eight little-endian bytes as a `u64`; the ranges callers slice are inside the window the
/// index check proved.
fn le_u64(bytes: &[u8]) -> u64 {
    let mut out = [0u8; 8];
    out.copy_from_slice(bytes);
    u64::from_le_bytes(out)
}
