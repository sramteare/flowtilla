//! Totals and pricing in the Python file format.
//!
//! One function per function of `serve/totals.py`, in its exact file layout,
//! so the two servers read and write the SAME totals file: Flowtilla's file
//! is valid for the Python after a rollback, the Python's file is valid for
//! Flowtilla at cutover, and no import step stands between them. Pure
//! functions plus file I/O - the hub that feeds the live counters is TM10's
//! job (docs/plan.md, lane F, task TM4).
//!
//! Python: `basalt @ 0db0a4faa serve/totals.py` 18 (the keys), 21-31
//! (`totals_path_of`), 33-40 (`totals_path_for_model`), 42-53
//! (`totals_load_file`), 55-57 (`_finite_number`), 59-70 (`totals_add_saved`),
//! 73-95 (`totals_write_file`), 97-105 (`totals_reset_file`), 108-132
//! (`totals_cost`, `totals_with_cost`).
//!
//! The goldens are `tests/data/totals_tm4/` (`gen.py` runs the reference);
//! the differences Rust cannot represent - the value of a non-finite number
//! (`NaN`/`Infinity`/`1e400` are read as `null` by `lenient_non_finite`, so
//! the finite counters of such a file survive), integers past `serde_json`'s
//! range, a lone surrogate in a saved file, and the `TypeError` shapes a
//! non-number count would raise - are recorded there as `rust_differs` cases,
//! not patched away.

use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use flowtilla_models::pyfmt;
use serde_json::{Map, Value};
use tokio::sync::{mpsc, oneshot};
use tokio::time::Instant;

/// The counter names the file keeps, in the file's order.
///
/// Python: `serve/totals.py` 18.
pub const TOTALS_KEYS: [&str; 6] = ["requests", "prompt", "reused", "written", "prompt_ms", "decode_ms"];

/// The pricing fields `totals_write_file` copies when the totals carry them.
///
/// Python: `serve/totals.py` 79-83.
const COST_KEYS: [&str; 5] = [
    "cost_input_per_million",
    "cost_output_per_million",
    "cost_cache_write_per_million",
    "cost_cache_hit_per_million",
    "cost_usd",
];

/// `str(PurePosixPath(s))`: empty components collapse, a lone `.` component
/// drops, the path's own two-slash root survives, and a path with nothing
/// left is the current directory.
///
/// Python: `pathlib.PurePosixPath` as `serve/totals.py` 30 and 40 use it.
fn path_str(s: &str) -> String {
    let absolute = s.starts_with('/');
    let double_root = s.starts_with("//") && !s.starts_with("///");
    let parts: Vec<&str> = s.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    let mut out = String::new();
    if absolute {
        out.push_str(if double_root { "//" } else { "/" });
    }
    out.push_str(&parts.join("/"));
    if out.is_empty() {
        out.push('.');
    }
    out
}

/// `PurePosixPath(s).name`: the final component, and `None` for `.` and `/`.
fn path_name(s: &str) -> Option<String> {
    let text = path_str(s);
    let last = text.rsplit('/').next()?;
    if last.is_empty() || last == "." {
        None
    } else {
        Some(last.to_string())
    }
}

/// The final component with its suffix replaced: the last `.` BEYOND the
/// first character starts the suffix (a leading dot does not, and a trailing
/// dot is an empty suffix), as the golden `trailingdot.` records.
///
/// Python: `pathlib.PurePath.with_suffix` (Python 3.14 rules - the deployed
/// version), `serve/totals.py` 30 and 40.
fn name_with_suffix(name: &str, suffix: &str) -> String {
    match name.rfind('.') {
        Some(i) if i > 0 => format!("{}{suffix}", &name[..i]),
        _ => format!("{name}{suffix}"),
    }
}

/// `str(PurePosixPath(s).with_suffix(suffix))`, or the message `pathlib`
/// raises for a path whose name is empty - the `PosixPath` "has an empty
/// name" text, as the goldens record. An empty name can only spell `.`, `/`
/// or `//`, so the single quotes of `repr` never need the quote swap.
fn path_with_suffix(s: &str, suffix: &str) -> Result<String, String> {
    let text = path_str(s);
    let name = path_name(s).ok_or_else(|| format!("PosixPath('{text}') has an empty name"))?;
    Ok(match text.rfind('/') {
        Some(i) => format!("{}{}", &text[..=i], name_with_suffix(&name, suffix)),
        None => name_with_suffix(&name, suffix),
    })
}

/// Where the lifetime counters live: `--totals-file`, else
/// `<config>.totals.json` next to the config; `none`/`off` disables
/// persistence, and neither given is nowhere to keep them.
///
/// Python: `serve/totals.py` 21-31. The `Err` is the `ValueError` `pathlib`
/// raises on a config with an empty name (".", "/").
///
/// # Errors
///
/// The `pathlib` "has an empty name" message for a config that names no file.
#[must_use = "the path decides whether the totals persist; dropping it does nothing"]
pub fn totals_path_of(given: Option<&str>, config: Option<&str>) -> Result<Option<String>, String> {
    if let Some(g) = given.filter(|g| !g.is_empty()) {
        let low = g.to_lowercase();
        if low == "none" || low == "off" {
            return Ok(None);
        }
        return Ok(Some(g.to_string()));
    }
    let Some(config) = config.filter(|c| !c.is_empty()) else {
        return Ok(None);
    };
    Ok(Some(format!("{}{}", path_with_suffix(config, "")?, ".totals.json")))
}

/// The totals file of one model: the name lowercased, only ASCII letters,
/// digits and dots kept, appended before `.json` (`Qwen 3.8 FN` becomes
/// `<config>.totals.qwen3.8fn.json`).
///
/// Python: `serve/totals.py` 33-40; the `Err` message is its `ValueError`.
///
/// # Errors
///
/// The `ValueError` message of a model name with no ASCII letters or digits,
/// with the name in Python's `repr` spelling.
#[must_use = "the path decides which model's counters to read; dropping it does nothing"]
pub fn totals_path_for_model(path: &str, model: &str) -> Result<String, String> {
    let slug: String = model
        .to_lowercase()
        .chars()
        .filter(|c| c.is_ascii() && (c.is_ascii_alphanumeric() || *c == '.'))
        .collect();
    if slug.trim_matches('.').is_empty() {
        return Err(format!(
            "model name {} has no letters or digits to name its totals file",
            pyfmt::py_repr_str(model)
        ));
    }
    Ok(format!("{}.{slug}.json", path_with_suffix(path, "")?))
}

/// Which byte of a JSON document lies inside a string, the two quotes of that
/// string included. A scan that must not read a `-` or a `NaN` inside a key or
/// a value needs exactly this, and both text repairs below share it.
fn inside_a_string(raw: &[u8]) -> Vec<bool> {
    let mut mask = vec![false; raw.len()];
    let mut in_string = false;
    let mut escaped = false;
    for (i, c) in raw.iter().enumerate() {
        if in_string {
            mask[i] = true;
            if escaped {
                escaped = false;
            } else if *c == b'\\' {
                escaped = true;
            } else if *c == b'"' {
                in_string = false;
            }
        } else if *c == b'"' {
            in_string = true;
            mask[i] = true;
        }
    }
    mask
}

/// Python's `json` reads the bare token `-0` as the INT 0 (and `-0.0` as the
/// float negative zero), but `serde_json` parses both as the float -0.0 - its
/// `parse_number` turns `-0` into `F64(-0.0)` on purpose (`serde_json` 1.0.157
/// de.rs 522-527). To keep the Python's kinds, a `-0` value token outside a
/// string loses its minus before the parse: `-0.0`, `-0.5` and `-0e1` are
/// left alone, and `1e-0` is the same value either way.
fn drop_python_int_zero(raw: &[u8]) -> Vec<u8> {
    let mask = inside_a_string(raw);
    let mut out: Vec<u8> = Vec::with_capacity(raw.len());
    for (i, c) in raw.iter().enumerate() {
        if !mask[i]
            && *c == b'-'
            && raw.get(i + 1) == Some(&b'0')
            && !matches!(raw.get(i + 2), Some(b'0'..=b'9' | b'.' | b'e' | b'E'))
            // A `-` right after a digit or an exponent mark is no value's
            // minus (that text is broken JSON, and it must STAY broken: the
            // Python's json rejects the whole file, so this one must too).
            && !matches!(
                i.checked_sub(1).and_then(|j| raw.get(j)),
                Some(b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
            )
        {
            continue;
        }
        out.push(*c);
    }
    out
}

/// Replace every non-finite numeric literal outside a string with `null`.
///
/// Python's `json` reads `NaN`, `Infinity`, `-Infinity` and a float past its
/// range (`1e400` reads as `inf`), `totals_load_file` keeps them in the dict,
/// and `totals_add_saved` then skips every value `_finite_number` rejects
/// (basalt @ 0db0a4faa serve/totals.py 42-53, 55-57, 59-70). `serde_json` has
/// no value for a non-finite number and refuses the WHOLE file, which would
/// wipe the counters Python kept. So this pass swaps each such literal for
/// `null`: the key stands, [`finite_number`] rejects it, and the merge skips it
/// exactly as the Python's does. A token whose text does not parse as an `f64`
/// is left alone - the file stays broken, as Python's `json` leaves it.
fn lenient_non_finite(raw: &[u8]) -> Vec<u8> {
    /// The bytes a literal is made of: digits, the exponent marks, the sign,
    /// and the letters of `true`/`false`/`null`/`NaN`/`Infinity`. A token stops
    /// at the first byte outside this set, so `NaN` never swallows the `,` or
    /// `}` behind it - and every byte a token can start with is in the set, so
    /// the scan always advances.
    const TOKEN: &[u8] = b"0123456789.eE+-abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let mask = inside_a_string(raw);
    let mut out: Vec<u8> = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if mask[i] {
            out.push(raw[i]);
            i += 1;
            continue;
        }
        let c = raw[i];
        // Outside a string an alphabetic byte can only start `true`, `false`,
        // `null`, `NaN` or `Infinity`; a `-` or a digit starts a number. The
        // token set holds no `"`, so a scan can never cross into a string.
        if !(c.is_ascii_alphabetic() || c == b'-' || c.is_ascii_digit()) {
            out.push(c);
            i += 1;
            continue;
        }
        let start = i;
        while i < raw.len() && TOKEN.contains(&raw[i]) {
            i += 1;
        }
        let token = &raw[start..i];
        let non_finite =
            std::str::from_utf8(token).is_ok_and(|text| matches!(text.parse::<f64>(), Ok(value) if !value.is_finite()));
        if non_finite {
            out.extend_from_slice(b"null");
        } else {
            out.extend_from_slice(token);
        }
    }
    out
}

/// Read a saved totals file. A missing or broken file is a first start: the
/// empty dict, and so is a file whose top level is not a dict.
///
/// Python: `serve/totals.py` 42-53. The keys keep the file's order
/// (`serde_json`'s `preserve_order`), an integer stays an integer, and a
/// float stays a float - the bare `-0` token reads as the INT 0 the Python's
/// `json` reads it as ([`drop_python_int_zero`]).
///
/// A non-finite number does NOT break the file: Python's `json` reads
/// `NaN`/`Infinity`/`-Infinity`/`1e400` and keeps them, so this reads the file
/// too with [`lenient_non_finite`] standing in for the values `serde_json`
/// cannot hold, and the merge skips them ([`finite_number`]). What still reads
/// as a first start is what Python's `json` also refuses - malformed text, a
/// lone surrogate escape - and the integer past `serde_json`'s range, which
/// reads as the nearest float (the `rust_differs` goldens).
#[must_use = "the loaded counts are the start of every later total"]
pub fn totals_load_file(path: &Path) -> Map<String, Value> {
    let Ok(bytes) = fs::read(path) else { return Map::new() };
    let raw = drop_python_int_zero(&bytes);
    match serde_json::from_slice::<Value>(&raw) {
        Ok(Value::Object(map)) => map,
        _ => match serde_json::from_slice::<Value>(&lenient_non_finite(&raw)) {
            Ok(Value::Object(map)) => map,
            _ => Map::new(),
        },
    }
}

/// The finite-number rule: a bool is not a number, and `NaN`/`Infinity` are
/// not finite. `serde_json` holds no non-finite number at all, so a
/// number-kind value only fails on a bool (which is no number-kind value).
///
/// Python: `serve/totals.py` 55-57.
fn finite_number(v: &Value) -> bool {
    match v {
        Value::Number(n) => n.is_i64() || n.is_u64() || n.as_f64().is_some_and(f64::is_finite),
        Value::Null | Value::Bool(_) | Value::String(_) | Value::Array(_) | Value::Object(_) => false,
    }
}

/// `float(v)` of the Python's `or 0`: a number as a float, anything else as
/// 0.0. A non-number count raises a `TypeError` there where this reads 0.0
/// (recorded, out of the goldens).
fn count_f64(v: Option<&Value>) -> f64 {
    v.and_then(|v| match v {
        Value::Number(n) => n.as_f64(),
        Value::Null | Value::Bool(_) | Value::String(_) | Value::Array(_) | Value::Object(_) => None,
    })
    .unwrap_or(0.0)
}

/// `totals.get(key, 0) + v` with the int/float kinds the Python keeps: int
/// plus int stays int, anything else is a float. A sum past `i64`/`u64`
/// becomes a float where Python would keep an exact int (recorded edge).
fn add_number(current: Option<&Value>, addend: &Value) -> Value {
    let zero = Value::from(0);
    let base = current.filter(|c| finite_number(c)).unwrap_or(&zero);
    if let (Value::Number(a), Value::Number(b)) = (base, addend) {
        if let (Some(x), Some(y)) = (a.as_i64(), b.as_i64()) {
            if let Some(sum) = x.checked_add(y) {
                return Value::from(sum);
            }
        }
        if let (Some(x), Some(y)) = (a.as_u64(), b.as_u64()) {
            if let Some(sum) = x.checked_add(y) {
                return Value::from(sum);
            }
        }
    }
    let x = base.as_f64().unwrap_or(0.0);
    let y = addend.as_f64().unwrap_or(0.0);
    Value::from(x + y)
}

/// Add a saved file's counts into the live totals: only finite numbers are
/// added, and `since` moves back to the saved one so the printed window
/// covers every start the file remembers.
///
/// Python: `serve/totals.py` 59-70. A non-number `since` on the live side
/// would raise a `TypeError` there; here the saved one simply wins.
pub fn totals_add_saved(totals: &mut Map<String, Value>, saved: &Map<String, Value>) {
    for key in TOTALS_KEYS {
        let Some(v) = saved.get(key).filter(|v| finite_number(v)) else {
            continue;
        };
        let next = add_number(totals.get(key), v);
        totals.insert((*key).to_string(), next);
    }
    if let Some(since) = saved.get("since").filter(|s| finite_number(s)) {
        let moves_back = match totals.get("since").and_then(Value::as_f64) {
            Some(current) => since.as_f64().unwrap_or(f64::INFINITY) < current,
            None => true,
        };
        if moves_back {
            totals.insert("since".to_string(), since.clone());
        }
    }
}

/// `time.time()`: the wall clock as a float of seconds.
fn now_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// The `data` dict `totals_write_file` dumps: `since` (or the wall clock),
/// the six counters (0 when missing) and the pricing fields it carries, in
/// that order.
///
/// Python: `serve/totals.py` 75-83.
fn write_data(totals: &Map<String, Value>) -> Map<String, Value> {
    let mut data = Map::new();
    data.insert(
        "since".to_string(),
        totals
            .get("since")
            .cloned()
            .unwrap_or_else(|| Value::from(now_seconds())),
    );
    for key in TOTALS_KEYS {
        data.insert(
            (*key).to_string(),
            totals.get(key).cloned().unwrap_or_else(|| Value::from(0)),
        );
    }
    for key in COST_KEYS {
        if let Some(v) = totals.get(key) {
            data.insert((*key).to_string(), v.clone());
        }
    }
    data
}

/// A JSON string as Python's `json.dumps` writes it with `ensure_ascii=True`
/// (the file writer's default): the escapes of [`flowtilla_api::errors::py_string`]
/// plus every non-ASCII character as `\uXXXX`, astral characters as a
/// surrogate pair.
///
/// Python: `json.encoder.py_encode_basestring_ascii`.
fn py_string_ascii(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if u32::from(c) < 0x20 || u32::from(c) == 0x7f => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c if c.is_ascii() => out.push(c),
            c => {
                let cp = u32::from(c);
                if cp <= 0xFFFF {
                    let _ = write!(out, "\\u{cp:04x}");
                } else {
                    let v = cp - 0x10000;
                    let _ = write!(out, "\\u{:04x}\\u{:04x}", 0xD800 + (v >> 10), 0xDC00 + (v & 0x3FF));
                }
            }
        }
    }
    out.push('"');
}

/// A number as `json.dump` writes it: an int as an int, a float through
/// Python's `repr` - which is what `json.encoder` calls for every finite
/// float (`1e21` is `1e+21`, `1e-5` is `1e-05`, `100.0` keeps its `.0`).
///
/// Python: `json.encoder.floatstr`/`float.__repr__`; the spelling is
/// [`flowtilla_models::pyfmt::repr`].
fn py_float_number_text(out: &mut String, n: &serde_json::Number) {
    if n.is_i64() || n.is_u64() {
        out.push_str(&n.to_string());
    } else if let Some(f) = n.as_f64() {
        out.push_str(&pyfmt::repr(f));
    } else {
        out.push_str("null");
    }
}

/// One value of a `json.dump(data, f, indent=2)` document.
fn dump_value(out: &mut String, v: &Value, level: usize) {
    match v {
        Value::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push_str("{\n");
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(",\n");
                }
                out.push_str(&"  ".repeat(level + 1));
                py_string_ascii(out, k);
                out.push_str(": ");
                dump_value(out, val, level + 1);
            }
            out.push('\n');
            out.push_str(&"  ".repeat(level));
            out.push('}');
        }
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push_str("[\n");
            for (i, val) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(",\n");
                }
                out.push_str(&"  ".repeat(level + 1));
                dump_value(out, val, level + 1);
            }
            out.push('\n');
            out.push_str(&"  ".repeat(level));
            out.push(']');
        }
        Value::Number(n) => py_float_number_text(out, n),
        Value::String(s) => py_string_ascii(out, s),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Null => out.push_str("null"),
    }
}

/// The bytes of `json.dump(data, f, indent=2)`: two-space indent, `,`/`": "`,
/// `ensure_ascii=True`, and NO trailing newline (the Python writes none).
fn py_file_bytes(data: &Map<String, Value>) -> String {
    let mut out = String::new();
    dump_value(&mut out, &Value::Object(data.clone()), 0);
    out
}

/// mkstemp in the target's directory (basalt @ 0db0a4faa serve/totals.py 85):
/// `O_EXCL` under a fresh `tmp*.tmp` name, mode `0600` like the Python's.
fn create_temp(dir: &Path) -> std::io::Result<PathBuf> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u64, |d| u64::try_from(d.as_nanos()).unwrap_or(0));
    let mut state = nanos ^ (u64::from(std::process::id()) << 32);
    for attempt in 0..1000u64 {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(attempt | 1);
        let candidate = dir.join(format!("tmp{state:016x}.tmp"));
        match OpenOptions::new().write(true).create_new(true).open(&candidate) {
            Ok(file) => {
                // A mode the filesystem refuses leaves no temp behind (the
                // Python's mkstemp creates with 0600 and never fails here:
                // basalt @ 0db0a4faa serve/totals.py 85).
                if let Err(e) = file.set_permissions(fs::Permissions::from_mode(0o600)) {
                    drop(file);
                    let _ = fs::remove_file(&candidate);
                    return Err(e);
                }
                return Ok(candidate);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "no free temp name",
    ))
}

/// `os.path.abspath` far enough to find the directory the temp file lives
/// in: the Python normalises lexically, this joins the cwd for a relative
/// path - the directory on disk is the same either way.
fn absolute_dir(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    abs.parent().map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

/// Write the totals atomically: a temp file in the same directory, the
/// bytes, then `os.replace` - and when anything fails, the temp is removed
/// and the file that stood at `path` keeps its exact bytes (no `fsync`: the
/// Python does none).
///
/// Python: `serve/totals.py` 73-95.
///
/// # Errors
///
/// The I/O error of the temp file, the write or the rename (an `os.replace`
/// onto a directory answers `IsADirectoryError` in both languages).
pub fn totals_write_file(path: &Path, totals: &Map<String, Value>) -> std::io::Result<()> {
    let bytes = py_file_bytes(&write_data(totals));
    let dir = absolute_dir(path);
    let tmp = create_temp(&dir)?;
    let written = (|| -> std::io::Result<()> {
        let mut file = OpenOptions::new().write(true).truncate(true).open(&tmp)?;
        file.write_all(bytes.as_bytes())?;
        std::io::Write::flush(&mut file)?;
        drop(file);
        fs::rename(&tmp, path)
    })();
    written.inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })
}

/// Close a costing window: move the current file to `.prev.json` and return
/// its path, or `None` when there is nothing to reset. The move only - the
/// next file comes with the next write (the handler's own `_save_totals`
/// after a `/api/totals-reset` is the route's business, not this one's).
///
/// Python: `serve/totals.py` 97-105.
///
/// # Errors
///
/// The I/O error of the rename.
pub fn totals_reset_file(path: &Path) -> std::io::Result<Option<PathBuf>> {
    if !path.is_file() {
        return Ok(None);
    }
    // pathlib works on the text: a lone `.` component drops, so `./t.json`
    // resets to `t.prev.json` and the answer names the normalised path
    // (basalt @ 0db0a4faa serve/totals.py 99-103 over
    // pathlib.PurePosixPath.with_suffix). A path Rust cannot spell as text
    // keeps the byte-level move - Python's paths are text, this is the floor.
    let normalized = path
        .to_str()
        .map(|text| path_with_suffix(&path_str(text), ".prev.json"));
    let prev_path = if let Some(Ok(prev)) = normalized {
        PathBuf::from(prev)
    } else {
        let name = path.file_name().unwrap_or_else(|| std::ffi::OsStr::new(""));
        let bytes = OsStrExt::as_bytes(name);
        let mut prev = match bytes.iter().rposition(|b| *b == b'.') {
            Some(i) if i > 0 => bytes[..i].to_vec(),
            _ => bytes.to_vec(),
        };
        prev.extend_from_slice(b".prev.json");
        path.with_file_name(std::ffi::OsString::from_vec(prev))
    };
    fs::rename(path, &prev_path)?;
    Ok(Some(prev_path))
}

/// The four price fields with the CLI flag that sets each (basalt @ 0db0a4faa
/// serve/service.py 316-319 `field_to_cli`, serve/handler.py 708-709).
const PRICE_FIELDS: [(&str, &str); 4] = [
    ("cost_input_per_million", "cost_in"),
    ("cost_output_per_million", "cost_out"),
    ("cost_cache_write_per_million", "cost_cache_write"),
    ("cost_cache_hit_per_million", "cost_cache_hit"),
];

/// Python's `int(x)` of a number: an int stands, a float truncates toward
/// zero - the handler's `int(started_at)` (serve/handler.py 726, 743). The
/// float's text integer part is the truncation (a figure past `i64` clamps;
/// the file's `since` is a timestamp).
fn int_of(value: &Value) -> i64 {
    if let Some(int) = value.as_i64() {
        return int;
    }
    let Some(float) = value.as_f64() else {
        return 0;
    };
    let text = float.to_string();
    let cut = text.find('.').unwrap_or(text.len());
    text[..cut]
        .parse::<i64>()
        .unwrap_or(if float < 0.0 { i64::MIN } else { i64::MAX })
}

/// `time.time()` in whole seconds - the `int(time.time())` of a fresh start
/// (basalt @ 0db0a4faa serve/handler.py 741).
fn now_int_seconds() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

/// The five counters one finished request adds (basalt @ 0db0a4faa
/// serve/service.py 2305-2308): the numbers the request produced, as the JSON
/// numbers they are - an int count stays an int, a float count stays a float.
pub struct RequestAdds {
    /// The prompt tokens seen (service.py 2305).
    pub prompt: Value,
    /// The reused (cache-read) tokens (service.py 2305).
    pub reused: Value,
    /// The written (output) tokens (service.py 2306).
    pub written: Value,
    /// The prompt's milliseconds (service.py 2307).
    pub prompt_ms: Value,
    /// The decode's milliseconds (service.py 2307).
    pub decode_ms: Value,
}

/// The four pricing values the command line already put on the service before
/// the start-up read. `Some(value)` means the flag was given and its value
/// wins over the file - `0.0` is a value and wins like any other; `None` means
/// the flag was not given, the field stands at the `Service`'s own default
/// (basalt @ 0db0a4faa serve/service.py 256-259) and the file may fill it.
///
/// Python: `serve/server.py` 791-794 sets the four fields from the parsed args
/// and 801 calls `load_totals(pricing_cli)`; `serve/config.py` 418-422 is the
/// set of flag names actually on the command line; `serve/service.py` 312-325
/// skips a field whose flag was given.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CliPrices {
    /// `--cost-in` (`cost_input_per_million`).
    pub cost_in: Option<f64>,
    /// `--cost-out` (`cost_output_per_million`).
    pub cost_out: Option<f64>,
    /// `--cost-cache-write` (`cost_cache_write_per_million`).
    pub cost_cache_write: Option<f64>,
    /// `--cost-cache-hit` (`cost_cache_hit_per_million`).
    pub cost_cache_hit: Option<f64>,
}

/// The live totals of one server: what the Python's `Service` keeps in memory
/// (basalt @ 0db0a4faa serve/service.py 251-262) - the file is read once at
/// start-up ([`TotalsState::load`]) and written by [`TotalsState::save`],
/// never per request. One task owns the struct ([`TotalsOwner::spawn`]); the
/// struct itself takes no lock.
pub struct TotalsState {
    path: Option<PathBuf>,
    since: i64,
    requests: Value,
    prompt: Value,
    reused: Value,
    written: Value,
    prompt_ms: Value,
    decode_ms: Value,
    prices: [Option<f64>; 4],
    broken: bool,
}

impl TotalsState {
    /// The start-up read (basalt @ 0db0a4faa serve/service.py 295-325
    /// `load_totals`): the fresh state, the saved file merged into it, and the
    /// prices the command line did not set. `cli` carries the CLI's own values
    /// ([`CliPrices`]): a flag that was given keeps its value and is never read
    /// from the file, a flag that was not given starts at the `Service`'s
    /// default and the file may fill it. `now` is the start's whole seconds -
    /// the Python's `int(time.time())` of `started_at`.
    ///
    /// The file is only READ: a start-up never writes it (service.py 326-345's
    /// `_save_totals` is the only writer).
    #[must_use = "the state is the server's totals; dropping it loses them"]
    pub fn load(path: Option<PathBuf>, now: i64, cli: &CliPrices) -> Self {
        let given = [cli.cost_in, cli.cost_out, cli.cost_cache_write, cli.cost_cache_hit];
        let mut state = Self {
            path,
            since: now,
            requests: Value::from(0),
            prompt: Value::from(0),
            reused: Value::from(0),
            written: Value::from(0),
            prompt_ms: Value::from(0.0),
            decode_ms: Value::from(0.0),
            // The Service's own defaults (service.py 256-259), each replaced by
            // the CLI's value where the flag was given (server.py 791-794).
            prices: [
                Some(given[0].unwrap_or(0.0)),
                Some(given[1].unwrap_or(0.0)),
                given[2],
                given[3],
            ],
            broken: false,
        };
        let Some(path) = state.path.clone() else {
            return state;
        };
        let saved = totals_load_file(&path);
        if !saved.is_empty() {
            let mut snap = state.snapshot();
            totals_add_saved(&mut snap, &saved);
            for (key, slot) in [
                ("prompt", &mut state.prompt),
                ("reused", &mut state.reused),
                ("written", &mut state.written),
                ("prompt_ms", &mut state.prompt_ms),
                ("decode_ms", &mut state.decode_ms),
            ] {
                if let Some(value) = snap.get(key) {
                    *slot = value.clone();
                }
            }
            if let Some(value) = snap.get("requests") {
                state.requests = value.clone();
            }
            if let Some(value) = snap.get("since") {
                state.since = int_of(value);
            }
        }
        // `given` is in PRICE_FIELDS' order (service.py 317-320): a flag the
        // command line gave keeps the value the CLI already put on the service.
        for (index, (field, _)) in PRICE_FIELDS.iter().enumerate() {
            if given[index].is_some() {
                continue;
            }
            let value = match saved.get(*field) {
                Some(Value::Number(number)) => number.as_f64(),
                // Python's isinstance(True, int) is True: a bool in the file is
                // a number to `float(file_val)` (service.py 323-325).
                Some(Value::Bool(true)) => Some(1.0),
                Some(Value::Bool(false)) => Some(0.0),
                _ => None,
            };
            if let Some(value) = value {
                state.prices[index] = Some(value);
            }
        }
        state
    }

    /// The restored `requests` as the router core's restart seed: Python's
    /// `ServiceCore.load_totals` sets `requests_done = merged["requests"]`
    /// (basalt v0.10.0 `serve/service_core.py`), so the next finished request is
    /// numbered one past it. The count reads as Python's `int(x)`; a negative
    /// one seeds 0.
    #[must_use = "the seed is the core's restart count; dropping it restarts at zero"]
    pub fn requests_seed(&self) -> u64 {
        u64::try_from(int_of(&self.requests)).unwrap_or(0)
    }

    /// The four stored prices, in the order the handler walks them
    /// (basalt @ 0db0a4faa serve/handler.py 708-709).
    #[must_use = "the prices decide every cost figure"]
    pub fn prices(&self) -> [Option<f64>; 4] {
        self.prices
    }

    /// The `{"since": int(started_at), "requests": requests_done, **totals}`
    /// dict (basalt @ 0db0a4faa serve/handler.py 726) - the answer's totals
    /// and the file's shape, in the Python's key order.
    #[must_use = "the snapshot is what the answer and the file carry"]
    pub fn snapshot(&self) -> Map<String, Value> {
        let mut totals = Map::new();
        totals.insert("since".to_string(), Value::from(self.since));
        totals.insert("requests".to_string(), self.requests.clone());
        totals.insert("prompt".to_string(), self.prompt.clone());
        totals.insert("reused".to_string(), self.reused.clone());
        totals.insert("written".to_string(), self.written.clone());
        totals.insert("prompt_ms".to_string(), self.prompt_ms.clone());
        totals.insert("decode_ms".to_string(), self.decode_ms.clone());
        totals
    }

    /// `_save_totals` (basalt @ 0db0a4faa serve/service.py 326-345): write the
    /// snapshot with the resolved prices for the answer's shape and the RAW
    /// cache rates for the file (335-336 - a None rate stays null so it does
    /// not override "same as input" on reload). A write error sets `broken`
    /// once: the warning prints once and every later save stops trying (the
    /// `_totals_broken` stop, 293, 337-341).
    pub fn save(&mut self) {
        let Some(path) = self.path.clone() else {
            return;
        };
        if self.broken {
            return;
        }
        let mut snap = self.snapshot();
        totals_with_cost(
            &mut snap,
            self.prices[0],
            self.prices[1],
            self.prices[2],
            self.prices[3],
        );
        snap.insert(
            "cost_cache_write_per_million".to_string(),
            self.prices[2].map_or(Value::Null, Value::from),
        );
        snap.insert(
            "cost_cache_hit_per_million".to_string(),
            self.prices[3].map_or(Value::Null, Value::from),
        );
        if let Err(e) = totals_write_file(&path, &snap) {
            if !self.broken {
                self.broken = true;
                tracing::warn!("could not write totals to {}: {e}", path.display());
            }
        }
    }

    /// The `/api/pricing` body (basalt @ 0db0a4faa serve/handler.py 705-730):
    /// the four fields validated in the handler's order - the first bad field
    /// is the first `ValueError`, and nothing is stored before every field
    /// passes - then stored as `float(v)`, `_save_totals`, and the reply
    /// `{"status": "ok", "changed": [...], "totals": totals_with_cost(...)}`.
    ///
    /// # Errors
    ///
    /// The refusal sentence of the first bad price field, verbatim from
    /// handler.py 710-719 (the handler's 400 arm, 863-867).
    pub fn set_prices(&mut self, req: &Value) -> Result<Value, String> {
        let mut updates: Vec<(usize, Option<f64>)> = Vec::new();
        for (index, (field, _)) in PRICE_FIELDS.iter().enumerate() {
            let Some(given) = req.get(*field) else {
                continue;
            };
            let value = match given {
                Value::Null => None,
                Value::Number(number) => {
                    let Some(value) = number.as_f64() else {
                        return Err(format!("{field}: a number or null"));
                    };
                    if !value.is_finite() {
                        return Err(format!("{field}: a finite number or null"));
                    }
                    if value < 0.0 {
                        return Err(format!("{field}: a non-negative number or null"));
                    }
                    Some(value)
                }
                Value::Bool(_) | Value::String(_) | Value::Array(_) | Value::Object(_) => {
                    return Err(format!("{field}: a number or null"));
                }
            };
            updates.push((index, value));
        }
        for (index, value) in &updates {
            self.prices[*index] = *value;
        }
        self.save();
        let mut totals = self.snapshot();
        totals_with_cost(
            &mut totals,
            self.prices[0],
            self.prices[1],
            self.prices[2],
            self.prices[3],
        );
        let mut reply = Map::new();
        reply.insert("status".to_string(), Value::from("ok"));
        reply.insert(
            "changed".to_string(),
            Value::Array(
                updates
                    .iter()
                    .map(|(index, _)| Value::from(PRICE_FIELDS[*index].0))
                    .collect(),
            ),
        );
        reply.insert("totals".to_string(), Value::Object(totals));
        Ok(Value::Object(reply))
    }

    /// The `/api/totals-reset` op (basalt @ 0db0a4faa serve/handler.py
    /// 731-744): move the file to `.prev.json`, zero the counters (the int and
    /// float kinds of 739), `requests_done = 0`, `since` the fresh start,
    /// `_save_totals`, and the answer `{"status": "reset", "previous": ...}`.
    ///
    /// # Errors
    ///
    /// `(400, ...)` - the bare-message body of handler.py 733-735 - when no
    /// totals file is configured; `(500, ...)` when the move itself fails with
    /// an I/O error (the handler's outer arm, 855-856).
    ///
    /// Declared difference (`rust_differs`, integrator decision 2026-12-12,
    /// recorded in `tests/data/totals_reset_tm10b2a/golden.json`): Python
    /// sends NO response here - the rename's `OSError` escapes `do_POST`,
    /// whose arms catch only `EngineError` and `BadBody` (basalt @ 0db0a4faa
    /// serve/handler.py 852-860) - while Flowtilla answers `(500,
    /// server_error)` with the error text. The route must keep this answer
    /// when `/api/totals-reset` is mounted.
    pub fn reset(&mut self, now: i64) -> Result<Value, (u16, Value)> {
        let Some(path) = self.path.clone() else {
            let mut error = Map::new();
            error.insert("message".to_string(), Value::from("no totals file configured"));
            let mut body = Map::new();
            body.insert("error".to_string(), Value::Object(error));
            return Err((400, Value::Object(body)));
        };
        let prev = match totals_reset_file(&path) {
            Ok(prev) => prev,
            Err(e) => {
                let mut error = Map::new();
                error.insert("type".to_string(), Value::from("server_error"));
                error.insert("message".to_string(), Value::from(e.to_string()));
                let mut body = Map::new();
                body.insert("error".to_string(), Value::Object(error));
                return Err((500, Value::Object(body)));
            }
        };
        self.prompt = Value::from(0);
        self.reused = Value::from(0);
        self.written = Value::from(0);
        self.prompt_ms = Value::from(0.0);
        self.decode_ms = Value::from(0.0);
        self.requests = Value::from(0);
        self.since = now;
        self.save();
        let mut reply = Map::new();
        reply.insert("status".to_string(), Value::from("reset"));
        reply.insert(
            "previous".to_string(),
            prev.map_or(Value::Null, |p| Value::from(p.display().to_string())),
        );
        Ok(Value::Object(reply))
    }

    /// The five counters one finished request adds (basalt @ 0db0a4faa
    /// serve/service.py 2305-2308, `account.totals[key] += add`) and nothing
    /// else: `requests` is not touched and nothing is saved. Private, and
    /// [`TotalsState::account`] is its only caller, so the two cannot drift.
    fn add_request(&mut self, adds: &RequestAdds) {
        self.prompt = add_number(Some(&self.prompt), &adds.prompt);
        self.reused = add_number(Some(&self.reused), &adds.reused);
        self.written = add_number(Some(&self.written), &adds.written);
        self.prompt_ms = add_number(Some(&self.prompt_ms), &adds.prompt_ms);
        self.decode_ms = add_number(Some(&self.decode_ms), &adds.decode_ms);
    }

    /// One ACCOUNTED request (TM10b-2a): the five counters added exactly as
    /// `add_request` adds them, the books' `requests` SET to `number` - the
    /// router core's `requests_done` after its `+= 1` (basalt @ 0db0a4faa
    /// serve/service.py 2304, the one counter `Model::requests_done`) - then
    /// `_save_totals` (2309), which the Python runs after every request.
    ///
    /// The totals registry calls this, in the core's number order, for every
    /// request the core stored as a history row.
    pub fn account(&mut self, number: u64, adds: &RequestAdds) {
        self.add_request(adds);
        self.requests = Value::from(number);
        self.save();
    }
}

/// The bound every await of the owner's answer carries: the Python's save is
/// one small file write, and the bound only keeps a wedged owner from parking
/// a route forever (the 503 of an answer that never comes,
/// `docs/design.md` §3.1).
pub(crate) const OWNER_BOUND: Duration = Duration::from_secs(30);

/// The queue depth of the owner: a full queue is back-pressure (the sender
/// waits within [`OWNER_BOUND`]), never a drop.
const OP_QUEUE: usize = 64;

/// One operation for the owner task: the Python's `status_lock` as a message
/// (basalt @ 0db0a4faa serve/handler.py 721-728, 737-743).
pub(crate) enum TotalsOp {
    SetPrices(Value, oneshot::Sender<Result<Value, String>>),
    /// The reset op. `Some(deadline)`: the owner refuses the reset WITHOUT
    /// touching the file when `Instant::now() >= deadline`, answering
    /// [`reset_past_deadline`]'s failure - so a reset the core's sweep has
    /// already ended as failed is never applied to the file (TM10b-2a M2).
    /// `None`: no deadline - [`TotalsHandle::reset`]'s other callers keep
    /// working as before.
    Reset(Option<Instant>, oneshot::Sender<Result<Value, (u16, Value)>>),
    Snapshot(oneshot::Sender<Value>),
    Account(u64, Box<RequestAdds>, oneshot::Sender<()>),
}

/// The `(status, body)` of a reset the owner refuses because its deadline has
/// passed: the 503's bare-message body, the shape of the other reset failures
/// (`no totals file configured`'s). The owner answers this WITHOUT touching
/// the file: the refusal is reported as a failure and the core keeps its
/// count, so the file and the core agree.
///
/// Declared difference (`rust_differs`, TM10b-2a L5, beside the 500 note on
/// [`TotalsState::reset`]): Python's `/api/totals-reset` holds `status_lock`
/// with NO timeout - the answer is always the true outcome, a late reset
/// included (basalt @ 0db0a4faa serve/handler.py 737-742) - while Flowtilla's
/// owner refuses a reset whose deadline has passed, so a reset the core's
/// sweep has already ended as failed can never be applied to the file late.
fn reset_past_deadline() -> (u16, Value) {
    let mut error = Map::new();
    error.insert(
        "message".to_string(),
        Value::from("the totals reset ran past its deadline"),
    );
    let mut body = Map::new();
    body.insert("error".to_string(), Value::Object(error));
    (503, Value::Object(body))
}

/// One operation that saves, run on the blocking pool: the state goes in and
/// comes back with the answer, so the file I/O never runs on a runtime thread.
/// `None` is the `JoinError` arm - the runtime is going down, the state went
/// with the task, and the owner's loop stops (every later message then finds
/// the sender closed and the routes answer their 503).
///
/// The pattern is the router's pid probe, `crates/flowtilla-router/src/actor/
/// core_task.rs` 739, and this crate's own `routes/gates.rs` 470.
async fn on_pool<T: Send + 'static>(
    state: &mut Option<TotalsState>,
    op: impl FnOnce(TotalsState) -> (T, TotalsState) + Send + 'static,
) -> Option<T> {
    let owned = state.take()?;
    match tokio::task::spawn_blocking(move || op(owned)).await {
        Ok((answer, back)) => {
            *state = Some(back);
            Some(answer)
        }
        Err(e) => {
            tracing::error!("the totals owner's save task died: {e}");
            None
        }
    }
}

/// The owner of the live totals: ONE task owns the [`TotalsState`], one
/// message per operation. No mutex, no per-price atomics: a pricing write and
/// a reset cannot interleave, and no route ever re-reads the file.
pub struct TotalsOwner;

impl TotalsOwner {
    /// Spawn the owner on the current runtime; the state belongs to the task,
    /// the handle is the only way to it.
    ///
    /// The three operations that save run on the blocking pool: the state goes
    /// in, the answer and the state come back, and the owner awaits each one
    /// before the next message. So no file I/O runs on a runtime thread, and
    /// the saves stay in order - one per operation, before its reply - exactly
    /// as the Python's `_save_totals` under the `status_lock` does (basalt @
    /// 0db0a4faa serve/service.py 326-345, called from serve/handler.py
    /// 721-728 and 737-743). A `Snapshot` is pure and stays on the task.
    #[must_use = "the handle is the only way to the state"]
    pub fn spawn(state: TotalsState) -> TotalsHandle {
        let (tx, mut rx) = mpsc::channel(OP_QUEUE);
        tokio::spawn(async move {
            let mut state = Some(state);
            while let Some(op) = rx.recv().await {
                match op {
                    TotalsOp::SetPrices(req, reply) => {
                        match on_pool(&mut state, move |mut owned| (owned.set_prices(&req), owned)).await {
                            Some(answer) => {
                                let _ = reply.send(answer);
                            }
                            None => break,
                        }
                    }
                    TotalsOp::Reset(deadline, reply) => {
                        // The owner's deadline check, right before the file is
                        // touched: past it, the reset is refused WITHOUT
                        // touching the file, so whichever side gives up first
                        // the file and the core agree (TM10b-2a step 2b).
                        if deadline.is_some_and(|at| Instant::now() >= at) {
                            let _ = reply.send(Err(reset_past_deadline()));
                        } else {
                            match on_pool(&mut state, |mut owned| (owned.reset(now_int_seconds()), owned)).await {
                                Some(answer) => {
                                    let _ = reply.send(answer);
                                }
                                None => break,
                            }
                        }
                    }
                    TotalsOp::Snapshot(reply) => {
                        let Some(owned) = state.take() else { break };
                        let answer = Value::Object(owned.snapshot());
                        state = Some(owned);
                        let _ = reply.send(answer);
                    }
                    TotalsOp::Account(number, adds, reply) => {
                        match on_pool(&mut state, move |mut owned| (owned.account(number, &adds), owned)).await {
                            Some(()) => {
                                let _ = reply.send(());
                            }
                            None => break,
                        }
                    }
                }
            }
        });
        TotalsHandle { tx }
    }
}

/// The handle every route and the hub holds: Clone, one message per
/// operation, every answer awaited within [`OWNER_BOUND`].
#[derive(Clone)]
pub struct TotalsHandle {
    tx: mpsc::Sender<TotalsOp>,
}

/// The owner did not answer within [`OWNER_BOUND`], or is gone: the routes
/// answer the 503 of a router answer that never comes (`docs/design.md` §3.1).
#[derive(Clone, Copy, Debug)]
pub struct OwnerGone;

impl TotalsHandle {
    /// Send one op and await its answer within [`OWNER_BOUND`].
    async fn ask<T>(&self, make: impl FnOnce(oneshot::Sender<T>) -> TotalsOp) -> Result<T, OwnerGone> {
        let asked = async {
            let (tx, rx) = oneshot::channel();
            self.tx.send(make(tx)).await.map_err(|_| OwnerGone)?;
            rx.await.map_err(|_| OwnerGone)
        };
        match tokio::time::timeout(OWNER_BOUND, asked).await {
            Ok(Ok(value)) => Ok(value),
            Ok(Err(gone)) => Err(gone),
            Err(_) => Err(OwnerGone),
        }
    }

    /// [`TotalsState::set_prices`] on the owner's state.
    ///
    /// # Errors
    ///
    /// `OwnerGone` when the owner did not answer within [`OWNER_BOUND`] or is
    /// gone - the routes answer the 503. The `Err` inside the `Ok` is the
    /// refusal sentence of [`TotalsState::set_prices`].
    pub async fn set_prices(&self, req: Value) -> Result<Result<Value, String>, OwnerGone> {
        self.ask(|reply| TotalsOp::SetPrices(req, reply)).await
    }

    /// [`TotalsState::reset`] on the owner's state, `since` the owner's clock.
    ///
    /// # Errors
    ///
    /// `OwnerGone` when the owner did not answer within [`OWNER_BOUND`] or is
    /// gone. The `Err` inside the `Ok` is the `(status, body)` of
    /// [`TotalsState::reset`].
    pub async fn reset(&self) -> Result<Result<Value, (u16, Value)>, OwnerGone> {
        self.ask(|reply| TotalsOp::Reset(None, reply)).await
    }

    /// [`TotalsState::reset`] on the owner's state, AWAITED with NO timeout:
    /// the totals registry's forwarder uses it for a reset the core has
    /// started, so the forwarder hears the owner's real answer - Ok or the
    /// refusal of a past-deadline reset - and never a failure of its own
    /// (TM10b-2a step 2: the outcome reported to the router is always the one
    /// the owner applied). A dead owner is still covered by the core's sweep
    /// (`TOTALS_RESET_DEADLINE`).
    ///
    /// # Errors
    ///
    /// `OwnerGone` ONLY when the owner's channel is closed (the owner task is
    /// gone): there is no bound here, so a slow owner is awaited, not given
    /// up on. The `Err` inside the `Ok` is the `(status, body)` of
    /// [`TotalsState::reset`] - including the past-deadline refusal.
    pub(crate) async fn reset_awaited(&self, deadline: Instant) -> Result<Result<Value, (u16, Value)>, OwnerGone> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(TotalsOp::Reset(Some(deadline), tx))
            .await
            .map_err(|_| OwnerGone)?;
        rx.await.map_err(|_| OwnerGone)
    }

    /// The owner's current snapshot.
    ///
    /// # Errors
    ///
    /// `OwnerGone` when the owner did not answer within [`OWNER_BOUND`] or is
    /// gone.
    pub async fn snapshot(&self) -> Result<Value, OwnerGone> {
        self.ask(TotalsOp::Snapshot).await
    }

    /// [`TotalsState::account`] on the owner's state (TM10b-2a): the totals
    /// registry's per-model forwarder awaits it, one request at a time, in the
    /// router core's number order.
    ///
    /// # Errors
    ///
    /// `OwnerGone` when the owner did not answer within [`OWNER_BOUND`] or is
    /// gone.
    pub async fn account(&self, number: u64, adds: RequestAdds) -> Result<(), OwnerGone> {
        self.ask(|reply| TotalsOp::Account(number, Box::new(adds), reply)).await
    }
}

#[cfg(test)]
impl TotalsHandle {
    /// A handle over a channel the test drains: the test IS the owner, and
    /// answers the ops when it likes (TM10b-2a F-server's unit tests).
    pub(crate) fn from_channel(tx: mpsc::Sender<TotalsOp>) -> TotalsHandle {
        TotalsHandle { tx }
    }
}

/// `float(in_per_million or 0)`: an unset price and a zero price are both
/// the plain 0, and the plain 0 of the Python's `or` is the INT 0.
fn plain_value(price: Option<f64>) -> Value {
    match price {
        Some(v) if v.abs().to_bits() != 0 => Value::from(v),
        _ => Value::from(0),
    }
}

/// The prices applied to the counts, in US dollars: the prompt splits into
/// cache-write (new tokens) and cache-hit (reused tokens) at their own rates,
/// a rate left unset takes the plain input price, and everything divides by
/// a million.
///
/// Python: `serve/totals.py` 108-121.
#[must_use = "the cost is the number the answer asks for"]
pub fn totals_cost(
    totals: &Map<String, Value>,
    in_per_million: Option<f64>,
    out_per_million: Option<f64>,
    cache_write_per_million: Option<f64>,
    cache_hit_per_million: Option<f64>,
) -> f64 {
    let given = count_f64(totals.get("prompt"));
    let held = count_f64(totals.get("reused")).min(given);
    let plain = in_per_million.unwrap_or(0.0);
    let write = cache_write_per_million.unwrap_or(plain);
    let read = cache_hit_per_million.unwrap_or(plain);
    let out = out_per_million.unwrap_or(0.0);
    let written = count_f64(totals.get("written"));
    let fresh_part = (given - held) * write;
    let hit_part = held * read;
    let out_part = written * out;
    (fresh_part + hit_part + out_part) / 1e6
}

/// `round(x, 4)` exactly as `CPython`'s rounds: the exact binary value decides
/// the tie, and a tie goes to the even neighbour (0.03125 rounds to 0.0312,
/// 0.09375 to 0.0938 - both pinned by the goldens).
///
/// Python: `builtins.round` as `serve/totals.py` 130 uses it.
#[must_use = "the rounded cost is the number the file and the answer carry"]
fn round4(x: f64) -> f64 {
    if !x.is_finite() || x.abs().to_bits() == 0 {
        return x;
    }
    let bits = x.abs().to_bits();
    let biased = i64::try_from((bits >> 52) & 0x7FF).unwrap_or(0);
    let frac = bits & ((1u64 << 52) - 1);
    // The exact value of |x| is mant * 2^expo.
    let (mant, expo) = if biased == 0 {
        (frac, -1074i64)
    } else {
        (frac | (1u64 << 52), biased - 1075)
    };
    // |x| * 10^4 = mant * 625 * 2^(expo+4): an integer exponent leaves |x|
    // already a multiple of 1e-4, so round is |x| itself.
    let power = expo + 4;
    if power >= 0 {
        return x;
    }
    let shift = u32::try_from(-power).unwrap_or(u32::MAX);
    let numerator = u128::from(mant) * 625;
    let scaled: u128 = if shift >= 64 {
        0
    } else {
        let denom = 1u128 << shift;
        let quot = numerator >> shift;
        let twice = (numerator & (denom - 1)) << 1;
        if twice > denom {
            quot + 1
        } else if twice < denom {
            quot
        } else if quot % 2 == 1 {
            quot + 1
        } else {
            quot
        }
    };
    let whole = scaled / 10000;
    let digits = u32::try_from(scaled % 10000).unwrap_or(0);
    let rounded = format!("{whole}.{digits:04}").parse::<f64>().unwrap_or(0.0);
    if x < 0.0 {
        -rounded
    } else {
        rounded
    }
}

/// Add the prices and the computed cost to the totals for an answer or a
/// file: the plain rates show the `or 0` of the Python (an unset price is
/// the INT 0), an unset cache rate resolves to the plain one, and `cost_usd`
/// is the cost `round`ed to four decimals.
///
/// Python: `serve/totals.py` 124-132.
pub fn totals_with_cost(
    totals: &mut Map<String, Value>,
    in_per_million: Option<f64>,
    out_per_million: Option<f64>,
    cache_write_per_million: Option<f64>,
    cache_hit_per_million: Option<f64>,
) {
    let plain = plain_value(in_per_million);
    totals.insert("cost_input_per_million".to_string(), plain.clone());
    totals.insert("cost_output_per_million".to_string(), plain_value(out_per_million));
    totals.insert(
        "cost_cache_write_per_million".to_string(),
        cache_write_per_million.map_or_else(|| plain.clone(), Value::from),
    );
    totals.insert(
        "cost_cache_hit_per_million".to_string(),
        cache_hit_per_million.map_or_else(|| plain.clone(), Value::from),
    );
    let cost = totals_cost(
        totals,
        in_per_million,
        out_per_million,
        cache_write_per_million,
        cache_hit_per_million,
    );
    totals.insert("cost_usd".to_string(), Value::from(round4(cost)));
}

/// A JSON value as the `_json` writer answers it: `json.dumps(obj,
/// ensure_ascii=False)` with the default compact separators (`, ` / `: `),
/// floats through Python's `repr`.
///
/// Python: `serve/handler.py` 434-444 over the dicts `serve/totals.py` 124-132
/// builds.
#[must_use = "the text is the body to answer with"]
pub(crate) fn py_json_compact(value: &Value) -> String {
    let mut out = String::new();
    compact_into(&mut out, value);
    out
}

fn compact_into(out: &mut String, v: &Value) {
    match v {
        Value::Object(map) => {
            out.push('{');
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&flowtilla_api::errors::py_string(k));
                out.push_str(": ");
                compact_into(out, val);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, val) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                compact_into(out, val);
            }
            out.push(']');
        }
        Value::Number(n) => py_float_number_text(out, n),
        Value::String(s) => out.push_str(&flowtilla_api::errors::py_string(s)),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Null => out.push_str("null"),
    }
}
