//! The engine wire codec: pure functions over the lines of `serve/engine/process.py`.
//!
//! No processes and no async live here.  [`EngineLine::parse`] turns one stdout line of the engine into a typed
//! value, [`Command`] turns a server intent into the line the engine's stdin expects, and `sampling` ports
//! `ProcessEngine.sampling_keys` (process.py:957-1045) key for key.

pub mod sampling;
pub mod wire;

pub use sampling::{from_request, sampling_words, Relaxed, Sampling, PENALTY_LAST_N_DEFAULT};
pub use wire::{Bdone, Command, Done, EngineErr, EngineLine, Ids, Logprobs};

/// The framing of a line off the engine's stdout: split on `\n` alone, and the `\r` a text-mode stream leaves before
/// that `\n` is not part of the line (process.py:103-105, 151-160).  A `\r` anywhere else is data and stays.
pub fn unframe(line: &str) -> &str {
    let s = line.strip_suffix('\n').unwrap_or(line);
    s.strip_suffix('\r').unwrap_or(s)
}

/// The whitespace-separated fields of a framed line.  `\r` is *not* a separator here: inside a line it is data
/// (process.py:103-105), so only a framing `\r\n` ever loses one.
pub fn fields(line: &str) -> Vec<&str> {
    line.split([' ', '\t', '\u{b}', '\u{c}'])
        .filter(|s| !s.is_empty())
        .collect()
}

/// The `k=v` words of a line, as `info_facts` and `conversation_facts` read them (process.py:88-113): the values
/// stay strings, the caller decides which are numbers.
pub fn facts(line: &str) -> Vec<(String, String)> {
    fields(line)
        .into_iter()
        .skip(1)
        .filter_map(|kv| {
            let (k, rest) = kv.split_once('=')?;
            Some((k.to_string(), rest.to_string()))
        })
        .collect()
}