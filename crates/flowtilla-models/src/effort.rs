//! The shared `level` argument of the dialects' `effort_level` functions:
//! what the frontend holds - `None`, an `int` or a `str`.

/// The `level` argument of Python's `effort_level` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:244-245`): what the frontend holds - `None`,
/// an `int` or a `str`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EffortInput {
    /// Python's `None`.
    Null,
    /// A Python `int`.
    Int(i64),
    /// A Python `str`.
    Str(String),
}
