//! The layout constants of a `.basalt` pack (basalt @ 0db0a4faa `tools/model_file.py` 21-30):
//! the magic, the version this build reads, the migration Python's refusal names for a version
//! below it, and the sizes of the header window, the header, one index entry and the most
//! sections a window holds. A leaf module: [`super::index`] and [`super::errors`] both read it,
//! and it reads neither.

/// The magic every pack starts with (`model_file.py` 21).
pub(super) const MAGIC: &[u8; 8] = b"BASALTMF";
/// The version this build reads (`model_file.py` 22).
pub(super) const VERSION: u32 = 2;
/// The migration Python's refusal points at for a version below [`VERSION`] (`model_file.py` 24).
pub(super) const MIGRATION: &str = "tools/migrations/basalt_v1_to_v2.py";
/// The header window: the first 64 KiB hold the header and the index (`model_file.py` 26).
pub(super) const HEADER_BYTES: usize = 65536;
/// The header's size: `<8sIIQ40s` (`model_file.py` 28).
pub(super) const HEADER_SIZE: usize = 64;
/// One index entry: `<64sQQ32s16s`, 128 bytes (`model_file.py` 29).
pub(super) const ENTRY_SIZE: usize = 128;
/// The most sections a header window holds: (65536 - 64) / 128 (`model_file.py` 30).
pub(super) const MAX_SECTIONS: usize = (HEADER_BYTES - HEADER_SIZE) / ENTRY_SIZE;
