//! Persisting and loading the RAM ledger (`ram-needs.json`) (`docs/plan.md` §6,
//! task 10a).
//!
//! Pure functions over text and tables — the core does no file I/O: task 12a's
//! actor reads the file and hands the text to [`parse_ledger`], and writes the
//! text [`serialize_ledger`] returns, atomically, when the core emits
//! [`Effect::PersistRamNeeds`](crate::core::types::Effect::PersistRamNeeds).
//! The file is the Python's `serve/router.py` `_read_ram_needs` and
//! `_write_ram_needs` (rules R4.4): a JSON list of `{"pack", "size_bytes",
//! "cards", "flags", "need_mib"}` records sorted by `(pack, size_bytes, sorted
//! cards, flags)` with `indent=2`.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::core::state::Core;
use crate::core::types::{Card, Effect, RamNeedKey};

/// The first 12 hex characters of the launch-words hash, as the Python takes
/// them (`_flags_of`, `serve/router.py` L126-131, rule R4.4).
const FLAGS_HASH_CHARS: usize = 12;

/// Hex digits, for the flags hash's text form.
const HEX_DIGITS: [char; 16] = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f',
];

/// The parsed ledger: the table, and whether the text was corrupt (rule R4.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LedgerParse {
    /// The records that fit; a corrupt text has none.
    pub ledger: BTreeMap<RamNeedKey, u64>,
    /// The text was not JSON or not a list (rule R4.4): the caller logs
    /// `warning: RAM needs file {path} not read (corrupt): every model starts
    /// unmeasured` and starts every model unmeasured.
    pub corrupt: bool,
}

/// Parse the `ram-needs.json` text (rule R4.4: a file that is not JSON or not
/// a list is corrupt and reads as nothing; a record that does not fit —
/// `pack` a non-empty string, `size_bytes` an int ≥ 0, `need_mib` an int ≥ 1,
/// `flags` a non-empty string, `cards` a list of ints ≥ 0, bools rejected —
/// is skipped).
///
/// Owned by task 10a (`docs/plan.md` §6).
#[must_use]
pub fn parse_ledger(_path: &str, text: &str) -> LedgerParse {
    // Python: `_read_ram_needs` (`serve/router.py` L169-201); `_path` is kept
    // for the caller's warning line, which names the file.
    let Ok(Value::Array(records)) = serde_json::from_str::<Value>(text) else {
        // Not JSON, or a JSON value that is not a list: corrupt.
        return LedgerParse {
            ledger: BTreeMap::new(),
            corrupt: true,
        };
    };
    let mut ledger = BTreeMap::new();
    for record in records {
        // A record that is not an object is skipped without condemning the file.
        let Value::Object(record) = record else { continue };
        let (Some(pack), Some(size_bytes), Some(cards), Some(flags), Some(need_mib)) = (
            record.get("pack").and_then(Value::as_str),
            // `as_u64` reads only non-negative JSON ints: bools, floats and
            // negatives all fail it, as Python's `isinstance(v, int) and not
            // isinstance(v, bool) and v >= low` does.
            record.get("size_bytes").and_then(Value::as_u64),
            record
                .get("cards")
                .and_then(Value::as_array)
                .and_then(|cards| cards.iter().map(Value::as_u64).collect::<Option<Vec<u64>>>()),
            record.get("flags").and_then(Value::as_str),
            record.get("need_mib").and_then(Value::as_u64),
        ) else {
            continue;
        };
        // A card number the router's `Card` cannot hold is a record that does
        // not fit: skipped, as any other unreadable field is.
        let cards: Option<Vec<Card>> = cards.iter().map(|card| Card::try_from(*card).ok()).collect();
        let Some(cards) = cards else { continue };
        if pack.is_empty() || flags.is_empty() || need_mib < 1 {
            continue;
        }
        let key = RamNeedKey {
            pack: pack.to_string(),
            size_bytes,
            cards: cards.into_iter().collect(),
            flags: flags.to_string(),
        };
        // A later record for the same key overwrites the earlier one, as the
        // Python's dict assignment does.
        ledger.insert(key, need_mib);
    }
    LedgerParse { ledger, corrupt: false }
}

/// The ledger as `ram-needs.json` text (rule R4.4's `_write_ram_needs`: the
/// records sorted by `(pack, size_bytes, sorted cards, flags)`, `indent=2`,
/// the fields in that order; no trailing newline, as `json.dump` writes none).
///
/// Owned by task 10a (`docs/plan.md` §6).
#[must_use]
pub fn serialize_ledger(ledger: &BTreeMap<RamNeedKey, u64>) -> String {
    // `RamNeedKey`'s own order is (pack, size_bytes, cards, flags), which is
    // the file's sort; the map's iteration writes the records in it.
    let records: Vec<Value> = ledger
        .iter()
        .map(|(key, need_mib)| {
            let mut record = Map::new();
            record.insert("pack".to_string(), Value::from(key.pack.as_str()));
            record.insert("size_bytes".to_string(), Value::from(key.size_bytes));
            record.insert(
                "cards".to_string(),
                Value::Array(key.cards.iter().map(|card| Value::from(u64::from(*card))).collect()),
            );
            record.insert("flags".to_string(), Value::from(key.flags.as_str()));
            record.insert("need_mib".to_string(), Value::from(*need_mib));
            Value::Object(record)
        })
        .collect();
    // `serde_json::to_string_pretty` indents with two spaces like `json.dump`
    // with `indent=2`. Escapes differ for non-ASCII text (Python's
    // `ensure_ascii` emits `\uXXXX`, this writes UTF-8 bytes): the JSON means
    // the same and both readers accept both.
    serde_json::to_string_pretty(&Value::Array(records)).unwrap_or_else(|_| "[]".to_string())
}

/// Merge a measured need into the ledger, keeping the maximum (rule R4.4's
/// `_save_need`: save only when the value grows; `true` when the table
/// changed and the file must be written, `false` when it stands).
///
/// Owned by task 10a (`docs/plan.md` §6).
pub fn remember_ledger(ledger: &mut BTreeMap<RamNeedKey, u64>, key: &RamNeedKey, need_mib: u64) -> bool {
    match ledger.get_mut(key) {
        Some(prev) if *prev >= need_mib => false,
        Some(prev) => {
            *prev = need_mib;
            true
        }
        None => {
            ledger.insert(key.clone(), need_mib);
            true
        }
    }
}

/// The launch-words hash of a ledger key (rule R4.4's `_flags_of`): the first
/// [`FLAGS_HASH_CHARS`] hex of `sha256(repr(words))`, the `repr` of a Python
/// list of strings, the digest from the `sha2` crate (the same `hashlib`
/// the Python hashes with).
///
/// Owned by task 10a (`docs/plan.md` §6).
#[must_use]
pub fn flags_hash(words: &[String]) -> String {
    let digest = Sha256::digest(py_repr_words(words).as_bytes());
    digest
        .iter()
        .take(FLAGS_HASH_CHARS / 2)
        .flat_map(|byte| [HEX_DIGITS[usize::from(byte >> 4)], HEX_DIGITS[usize::from(byte & 0x0f)]])
        .collect()
}

/// A ledger key as the actor builds it from a load's pack (rule R4.4's
/// `_pack_of`): the pack path as the actor read its `realpath` (file I/O is
/// not the core's), the pack size, the cards the load uses and the launch
/// words behind the flags hash.
///
/// Owned by task 10a (`docs/plan.md` §6).
#[must_use]
pub fn ledger_key(pack: &str, size_bytes: u64, cards: &BTreeSet<Card>, flags_words: &[String]) -> RamNeedKey {
    RamNeedKey {
        pack: pack.to_string(),
        size_bytes,
        cards: cards.clone(),
        flags: flags_hash(flags_words),
    }
}

/// `repr(list(words))` as Python renders it, for a list of strings (rule
/// R4.4): `['a', 'b']`, a word with a `'` and no `"` in double quotes,
/// `\n`, `\r`, `\t`, the quote character and the backslash escaped, control
/// characters as `\xNN`. Printable non-ASCII words pass through as Python's
/// `repr` does for them; Python's `\uXXXX` form for a handful of exotic
/// non-printable code points is not reproduced (launch words are plain
/// command-line arguments).
fn py_repr_words(words: &[String]) -> String {
    let inner: Vec<String> = words.iter().map(|word| py_repr_str(word)).collect();
    format!("[{}]", inner.join(", "))
}

/// `repr(word)` for one Python string.
fn py_repr_str(word: &str) -> String {
    let quote = if word.contains('\'') && !word.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(word.len() + 2);
    out.push(quote);
    for ch in word.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let code = c as u32;
                out.push_str("\\x");
                out.push(HEX_DIGITS[((code >> 4) & 0x0f) as usize]);
                out.push(HEX_DIGITS[(code & 0x0f) as usize]);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// The RAM needs ledger could not be written (rule R4.4's `_save_need` catch:
/// "a needs file that will not write must not fail a load"): the failure is
/// only logged, the run goes on unmeasured after a restart.
///
/// Owned by task 10a (`docs/plan.md` §6).
pub fn on_persist_failed(_core: &mut Core, reason: &str, _now: Instant) -> Vec<Effect> {
    // Python: `warning: saving the RAM needs to {path} failed ({e})`; the path
    // is the actor's, so `reason` carries it when there is one to name.
    vec![Effect::Log {
        line: format!("warning: saving the RAM needs failed ({reason})"),
    }]
}
