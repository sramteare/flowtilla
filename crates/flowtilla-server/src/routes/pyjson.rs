//! `CPython`'s `json.loads` error words, for the routes that must answer a
//! broken body the way the Python does.
//!
//! `serde_json` words a broken body differently, and the Python conformance
//! goldens pin the `json` module's text (e.g.
//! `conformance/golden/python/067-responses-errors.json`: "Expecting property
//! name enclosed in double quotes: line 1 column 2 (char 1)"), so the syntax
//! here is checked by a scanner that reports `CPython`'s messages at its
//! positions: `json/decoder.py`'s `JSONDecodeError` ("line L column C (char
//! N)", counted in characters) with the messages of the C scanner it runs
//! by default. What this scanner can report: `Expecting value`, `Expecting
//! property name enclosed in double quotes`, `Expecting ':' delimiter`,
//! `Expecting ',' delimiter`, `Illegal trailing comma before end of array`,
//! `Unterminated string starting at`, `Invalid control character`,
//! `Invalid \\escape`, `Invalid \\uXXXX escape` and `Extra data`. `NaN`,
//! `Infinity` and `-Infinity` are values, as the Python's are.
//!
//! The expected messages of the unit test were recorded from python3 3.14.4;
//! the messages the goldens pin are worded identically in every 3.x. The
//! newest wording here is 3.13's `Illegal trailing comma before end of
//! array`; older Pythons worded a trailing comma `Expecting value`, which no
//! golden pins.
//!
//! Python: `json/decoder.py` + `Modules/_json.c` (the C scanner), as
//! basalt @ 0db0a4faa `serve/handler.py` 658 (`json.loads(...)`) meets them:
//! the `except ValueError` of `do_POST` hands `str(e)` straight to the
//! route's error body (864-870).
//!
//! Out of scope, filed as a workspace-wide decision (LA5): lone surrogate
//! escapes, `1e400` and integers past `serde_json`'s bounds, nesting deeper
//! than its 128, and `NaN`/`Infinity` past what the parser behind this module
//! accepts - the scanner admits them as the Python's do; the parser does not.

/// The UTF-8 BOM off `body`, as the Python's `json.loads` on bytes takes it
/// off (`json.detect_encoding` reads and drops the signature): the positions
/// are then counted in the stripped document, and a body that is only the BOM
/// is the empty document.
///
/// The strip happens ONCE, at the caller: the Python's `json.loads(bytes)`
/// takes the BOM off inside the decode, and a route hands this module the
/// bytes as they came off the wire - [`decode_error`] and [`value_error`]
/// scan what they are given.
#[must_use]
pub(crate) fn strip_utf8_bom(body: &[u8]) -> &[u8] {
    body.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(body)
}

/// The `json.loads` error of `body`: the Python's message, or `None` when
/// Python's `json.loads` would parse it - `NaN` and a bare scalar parse, an
/// empty body does not. The caller takes the BOM off first, once
/// ([`strip_utf8_bom`]), as the Python's decode of bytes does inside. A body
/// that is not valid UTF-8 is scanned as `String::from_utf8_lossy` reads it;
/// Python would fail the decode before the parse, and no golden pins that
/// body.
#[must_use]
pub(crate) fn decode_error(body: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(body);
    match scan_json(&text) {
        Ok(()) => None,
        Err((message, position)) => Some(py_json_message(scan_message(message), &text, position)),
    }
}

/// The Python's `Expecting value` at a `serde_json` error position, for the
/// request body the scanner accepts but a JSON parser has no value for: `NaN`
/// and `Infinity` are Python-parseable and `serde_json` rejects them, where
/// Python has no message to word - this reports its generic one at the
/// parser's position, counted as the Python counts it (line, column and char
/// off the whole document, [`absolute_position`]). The caller hands the body
/// with the BOM already off, once ([`strip_utf8_bom`]).
#[must_use]
pub(crate) fn value_error(body: &[u8], line: usize, column: usize) -> String {
    let text = String::from_utf8_lossy(body);
    let position = absolute_position(&text, line, column);
    py_json_message(scan_message("value"), &text, position)
}

/// `serde_json`'s 1-based (line, column) as the Python's absolute character
/// position. The column counts BYTES within its line - `serde_json`'s
/// `Position` walks bytes, so `{"é": NaN}` fails at its 7th character's 8th
/// byte - while the Python counts characters (`JSONDecodeError`'s line,
/// column and char all come off one character offset - `json/decoder.py`).
/// The line's start is found by walking the newlines before it, the failed
/// byte is `column - 1` into it, and the answer is that byte's character
/// index.
fn absolute_position(text: &str, line: usize, column: usize) -> usize {
    let mut line_start = 0;
    let mut seen = 1;
    for (offset, ch) in text.char_indices() {
        if seen == line {
            break;
        }
        if ch == '\n' {
            line_start = offset + 1;
            seen += 1;
        }
    }
    let target = (line_start + column.saturating_sub(1)).min(text.len());
    text[..target].chars().count()
}

/// A scanner failure: the message's key and the position the Python reports
/// the failure at.
type ScanError = (&'static str, usize);

/// The message key as the Python words it.
fn scan_message(key: &'static str) -> &'static str {
    match key {
        "value" => "Expecting value",
        "property name" => "Expecting property name enclosed in double quotes",
        "':' delimiter" => "Expecting ':' delimiter",
        "',' delimiter" => "Expecting ',' delimiter",
        "illegal trailing comma" => "Illegal trailing comma before end of array",
        "illegal trailing comma object" => "Illegal trailing comma before end of object",
        "unterminated string" => "Unterminated string starting at",
        "invalid control character" => "Invalid control character at",
        "invalid \\escape" => "Invalid \\escape",
        "invalid \\uXXXX escape" => "Invalid \\uXXXX escape",
        _ => "Extra data",
    }
}

/// The Python's suffix: "<message>: line <l> column <c> (char <n>)" (`json/
/// decoder.py` `JSONDecodeError.__init__`: the line counts the newlines before
/// the position, the column counts from the last one).
fn py_json_message(message: &str, text: &str, position: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    let at = position.min(chars.len());
    let line = chars[..at].iter().filter(|c| **c == '\n').count() + 1;
    let column = match chars[..at].iter().rposition(|c| *c == '\n') {
        Some(newline) => at - newline,
        None => at + 1,
    };
    format!("{message}: line {line} column {column} (char {at})")
}

/// The continuation a closed container hands back to its parent.
enum Cont {
    /// The value just closed sits inside an object.
    Object,
    /// The value just closed sits inside an array.
    Array,
}

/// What the scanner expects to read next.
enum Need {
    /// A value: at the top level, after `[`, and after `,` in an array.
    Value,
    /// A `"key"` of an object: `}` never closes here, since the open bracket
    /// already took the empty object's close.
    ObjectKey,
    /// A `:` after a key.
    Colon,
    /// The document's value is whole: only whitespace may follow.
    Done,
    /// A `,` or the `}` of an object.
    ObjectComma,
    /// A `,` or the `]` of an array.
    ArrayComma,
}

/// Where a closed value goes: the comma state of the container that held it,
/// or the end of the document when it was the top-level one.
enum Next {
    /// Read the named thing next.
    Go(Need),
    /// The document's value is whole: only whitespace may follow.
    Done,
}

/// The state a completed value hands back: the comma state of the container
/// still open on the stack - which the value does not pop, since the rest of
/// the container may follow - or the end when no container is open.
fn peek_closed(stack: &[Cont]) -> Next {
    match stack.last() {
        Some(Cont::Object) => Next::Go(Need::ObjectComma),
        Some(Cont::Array) => Next::Go(Need::ArrayComma),
        None => Next::Done,
    }
}

/// The state a value hands back once it is whole: the comma state of the
/// container still open on the stack, or `Done` when the value was the
/// top-level one. A closing bracket pops its own container before calling
/// this.
fn after_close(chars: &[char], stack: &[Cont], pos: usize, end: usize) -> Result<Need, ScanError> {
    match peek_closed(stack) {
        Next::Go(need) => Ok(need),
        Next::Done => {
            finish(chars, pos, end)?;
            Ok(Need::Done)
        }
    }
}

/// The atom at `pos`: a string, a literal, one of the Python's constant words,
/// or a number. A character that starts none of them is `Expecting value`.
fn scan_atom(chars: &[char], pos: usize) -> Result<usize, ScanError> {
    match chars[pos] {
        '"' => scan_string(chars, pos),
        't' | 'f' | 'n' | 'N' | 'I' | '-' => match words(chars, pos) {
            // A word that only starts like a constant is no atom a number
            // scanner can save either: `scan_number` words its failure.
            Some(len) => Ok(pos + len),
            None => scan_number(chars, pos),
        },
        '0'..='9' => scan_number(chars, pos),
        _ => Err(("value", pos)),
    }
}

/// The syntax check of `json.loads`: `Err` names the Python's message and the
/// character it reports the failure at. The stack keeps it iterative, so a
/// deeply nested body meets `serde_json`'s recursion bound here rather than a
/// stack overflow.
fn scan_json(text: &str) -> Result<(), ScanError> {
    let chars: Vec<char> = text.chars().collect();
    let end = chars.len();
    if skip_ws(&chars, 0) >= end {
        return Err(("value", skip_ws(&chars, 0)));
    }
    let mut stack: Vec<Cont> = Vec::new();
    let mut pos = 0;
    let mut expecting = Need::Value;
    loop {
        match expecting {
            Need::Value => {
                pos = skip_ws(&chars, pos);
                match chars.get(pos).copied() {
                    Some('{' | '[') => {
                        let object = chars[pos] == '{';
                        let close = if object { '}' } else { ']' };
                        stack.push(if object { Cont::Object } else { Cont::Array });
                        pos = skip_ws(&chars, pos + 1);
                        if chars.get(pos).copied() == Some(close) {
                            // The empty container closes before its first
                            // member: its own entry leaves the stack, and the
                            // parent says what comes next.
                            pos += 1;
                            stack.pop();
                            expecting = after_close(&chars, &stack, pos, end)?;
                        } else {
                            expecting = if object { Need::ObjectKey } else { Need::Value };
                        }
                    }
                    Some(_) => {
                        pos = scan_atom(&chars, pos)?;
                        expecting = after_close(&chars, &stack, pos, end)?;
                    }
                    None => return Err(("value", pos)),
                }
            }
            Need::ObjectKey => {
                pos = skip_ws(&chars, pos);
                if chars.get(pos).copied() != Some('"') {
                    return Err(("property name", pos));
                }
                pos = scan_string(&chars, pos)?;
                expecting = Need::Colon;
            }
            Need::Colon => {
                pos = skip_ws(&chars, pos);
                if chars.get(pos).copied() != Some(':') {
                    return Err(("':' delimiter", pos));
                }
                pos += 1;
                expecting = Need::Value;
            }
            Need::ObjectComma => {
                pos = skip_ws(&chars, pos);
                match chars.get(pos).copied() {
                    Some('}') => {
                        pos += 1;
                        stack.pop();
                        expecting = after_close(&chars, &stack, pos, end)?;
                    }
                    Some(',') => {
                        let comma = pos;
                        pos = skip_ws(&chars, pos + 1);
                        if chars.get(pos).copied() == Some('}') {
                            // The comma's own position, as the C scanner
                            // reports it: `{"a":1,}` fails at its comma.
                            return Err(("illegal trailing comma object", comma));
                        }
                        expecting = Need::ObjectKey;
                    }
                    _ => return Err(("',' delimiter", pos)),
                }
            }
            Need::ArrayComma => {
                pos = skip_ws(&chars, pos);
                match chars.get(pos).copied() {
                    Some(']') => {
                        pos += 1;
                        stack.pop();
                        expecting = after_close(&chars, &stack, pos, end)?;
                    }
                    Some(',') => {
                        let comma = pos;
                        pos = skip_ws(&chars, pos + 1);
                        if chars.get(pos).copied() == Some(']') {
                            return Err(("illegal trailing comma", comma));
                        }
                        expecting = Need::Value;
                    }
                    _ => return Err(("',' delimiter", pos)),
                }
            }
            Need::Done => return finish(&chars, pos, end),
        }
    }
}

/// The end of the top-level value: anything but whitespace after it is the
/// Python's `Extra data`.
fn finish(chars: &[char], pos: usize, end: usize) -> Result<(), ScanError> {
    let rest = skip_ws(chars, pos);
    if rest != end {
        return Err(("extra data", rest));
    }
    Ok(())
}

/// Skip the Python's whitespace (`json/decoder.py`: `' '`, `'\t'`, `'\n'`,
/// `'\r'`).
fn skip_ws(chars: &[char], mut at: usize) -> usize {
    while matches!(chars.get(at), Some(' ' | '\t' | '\n' | '\r')) {
        at += 1;
    }
    at
}

/// The word literal at `pos`: `true`, `false`, `null`, `NaN`, `Infinity`,
/// `-Infinity` - its length, or `None`. The Python's `NaN`/`Infinity`
/// constants are part of its `json` grammar.
fn words(chars: &[char], at: usize) -> Option<usize> {
    if chars[at] == '-' && starts_with(chars, at + 1, "Infinity") {
        return Some("Infinity".chars().count() + 1);
    }
    ["true", "false", "null", "NaN", "Infinity"]
        .iter()
        .find(|w| starts_with(chars, at, w))
        .map(|w| w.chars().count())
}

/// Whether `chars[at..]` spells `word`.
fn starts_with(chars: &[char], at: usize, word: &str) -> bool {
    word.chars().enumerate().all(|(i, c)| chars.get(at + i) == Some(&c))
}

/// A number, scanned the way `py_scannumber` stops: a leading zero keeps only
/// its `0` (`01` is `Extra data` at the `1`, not a number error), and a
/// fraction or exponent without its digits stops before the mark. A `-` or a
/// digitless start is `Expecting value` at the number's start.
fn scan_number(chars: &[char], at: usize) -> Result<usize, ScanError> {
    let mut pos = at;
    if chars[pos] == '-' {
        pos += 1;
    }
    match chars.get(pos).copied() {
        Some('0') => pos += 1,
        Some('1'..='9') => {
            while matches!(chars.get(pos), Some('0'..='9')) {
                pos += 1;
            }
        }
        _ => return Err(("value", at)),
    }
    if chars.get(pos) == Some(&'.') && matches!(chars.get(pos + 1), Some('0'..='9')) {
        pos += 1;
        while matches!(chars.get(pos), Some('0'..='9')) {
            pos += 1;
        }
    }
    if matches!(chars.get(pos), Some('e' | 'E')) {
        let mut exp = pos + 1;
        if matches!(chars.get(exp), Some('+' | '-')) {
            exp += 1;
        }
        if matches!(chars.get(exp), Some('0'..='9')) {
            while matches!(chars.get(exp), Some('0'..='9')) {
                exp += 1;
            }
            pos = exp;
        }
    }
    Ok(pos)
}

/// A string from its opening quote - `json/decoder.py`'s `py_scanstring`. The
/// error names the character the Python names: an invalid control character
/// or `\escape` at the offending character, an invalid `\uXXXX` at the first
/// digit that is not hex, and `Unterminated string starting at` at the
/// opening quote.
fn scan_string(chars: &[char], start: usize) -> Result<usize, ScanError> {
    let mut pos = start + 1;
    loop {
        let Some(c) = chars.get(pos).copied() else {
            return Err(("unterminated string", start));
        };
        match c {
            '"' => return Ok(pos + 1),
            '\\' => {
                let Some(esc) = chars.get(pos + 1).copied() else {
                    return Err(("unterminated string", start));
                };
                pos += 2;
                match esc {
                    '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' => {}
                    'u' => {
                        // The `u` itself: the position the C scanner reports
                        // a short `\uXXXX` at.
                        let at = pos - 1;
                        for _ in 0..4 {
                            if !chars.get(pos).is_some_and(char::is_ascii_hexdigit) {
                                return Err(("invalid \\uXXXX escape", at));
                            }
                            pos += 1;
                        }
                    }
                    // `pos - 2` is the backslash: the position the C scanner
                    // reports an invalid escape at.
                    _ => return Err(("invalid \\escape", pos - 2)),
                }
            }
            c if u32::from(c) < 0x20 => return Err(("invalid control character", pos)),
            _ => pos += 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::decode_error;

    /// Every body of the `json.loads` check table with the message python3
    /// 3.14.4 records for it - `None` where the Python parses the body. The
    /// table is the scanner's whole surface: the containers and their empty
    /// forms, both trailing-comma shapes, the string scanner's four errors,
    /// the number scanner's stops, the constant words and their look-alike
    /// and `Extra data`.
    #[test]
    fn the_python_json_message_table() {
        let cases: &[(&str, Option<&str>)] = &[
            (
                "{not json",
                Some("Expecting property name enclosed in double quotes: line 1 column 2 (char 1)"),
            ),
            ("", Some("Expecting value: line 1 column 1 (char 0)")),
            (" ", Some("Expecting value: line 1 column 2 (char 1)")),
            (
                "{",
                Some("Expecting property name enclosed in double quotes: line 1 column 2 (char 1)"),
            ),
            ("{\"a\"}", Some("Expecting ':' delimiter: line 1 column 5 (char 4)")),
            ("{\"a\" 1}", Some("Expecting ':' delimiter: line 1 column 6 (char 5)")),
            ("{\"a\":1 2}", Some("Expecting ',' delimiter: line 1 column 8 (char 7)")),
            ("[1", Some("Expecting ',' delimiter: line 1 column 3 (char 2)")),
            (
                "[1,]",
                Some("Illegal trailing comma before end of array: line 1 column 3 (char 2)"),
            ),
            (
                "{,}",
                Some("Expecting property name enclosed in double quotes: line 1 column 2 (char 1)"),
            ),
            (
                "{\"a\":1,}",
                Some("Illegal trailing comma before end of object: line 1 column 7 (char 6)"),
            ),
            (
                "{\n\"a\":1,\n}",
                Some("Illegal trailing comma before end of object: line 2 column 6 (char 7)"),
            ),
            (
                "{1:2}",
                Some("Expecting property name enclosed in double quotes: line 1 column 2 (char 1)"),
            ),
            ("[", Some("Expecting value: line 1 column 2 (char 1)")),
            (
                "\"abc",
                Some("Unterminated string starting at: line 1 column 1 (char 0)"),
            ),
            (
                "{\"a\":\"\u{1}b\"}",
                Some("Invalid control character at: line 1 column 7 (char 6)"),
            ),
            ("{\"a\":\"\\q\"}", Some("Invalid \\escape: line 1 column 7 (char 6)")),
            // The C scanner (`_json.c`, which `json.loads` uses) counts the
            // escape's position in characters past a non-ASCII one.
            ("[\"é\\q\"]", Some("Invalid \\escape: line 1 column 4 (char 3)")),
            (
                "{\"a\":\"\\u12\"}",
                Some("Invalid \\uXXXX escape: line 1 column 8 (char 7)"),
            ),
            ("nullx", Some("Extra data: line 1 column 5 (char 4)")),
            ("[1]]", Some("Extra data: line 1 column 4 (char 3)")),
            ("{\"a\":01}", Some("Expecting ',' delimiter: line 1 column 7 (char 6)")),
            ("01", Some("Extra data: line 1 column 2 (char 1)")),
            ("1.", Some("Extra data: line 1 column 2 (char 1)")),
            ("-", Some("Expecting value: line 1 column 1 (char 0)")),
            ("[,]", Some("Expecting value: line 1 column 2 (char 1)")),
            ("na", Some("Expecting value: line 1 column 1 (char 0)")),
            ("{\"a\":1", Some("Expecting ',' delimiter: line 1 column 7 (char 6)")),
            (concat!("tr", "u"), Some("Expecting value: line 1 column 1 (char 0)")),
            ("{} x", Some("Extra data: line 1 column 4 (char 3)")),
            ("[]", None),
            ("{}", None),
            ("{\"a\":[1,2,{\"b\":\"c\\nd\"}]}", None),
            ("[[[]]]", None),
            ("[null,true,false]", None),
            ("\"x\\ty\"", None),
            ("1e5", None),
            ("-3.25e-3", None),
            ("NaN", None),
            ("-Infinity", None),
            ("Infinity", None),
            ("{\"a\":\"\\u00e9\"}", None),
            ("  {\"model\":\"basalt\"}  ", None),
            (
                "{ \"a\" : 1 , \"b\" : [ 2 , ] }",
                Some("Illegal trailing comma before end of array: line 1 column 23 (char 22)"),
            ),
            ("[1 2]", Some("Expecting ',' delimiter: line 1 column 4 (char 3)")),
            ("{\"a\":.5}", Some("Expecting value: line 1 column 6 (char 5)")),
            ("{\"a\":+1}", Some("Expecting value: line 1 column 6 (char 5)")),
            ("[\"\\ud83d\\ude00\"]", None),
            ("a", Some("Expecting value: line 1 column 1 (char 0)")),
        ];
        for (body, expected) in cases {
            let got = decode_error(body.as_bytes());
            assert_eq!(got.as_deref(), *expected, "the Python message for {body:?}");
        }
    }

    /// The rows LD5's own scanner carried in round 1 (its route port, since
    /// dropped for this module) that [`the_python_json_message_table`]'s did
    /// not cover: 42 error rows and 17 accept rows, re-recorded from this
    /// interpreter (`python3 -I -c 'import json; json.loads(body)'`, C
    /// scanner 3.14.4) - the interpreter's own answers, not the round-1
    /// table's text. The module doc's out-of-scope rows (lone surrogate,
    /// past-`u64` integer) are left out.
    #[test]
    fn the_rows_moved_from_ld5s_scanner() {
        for (body, expected) in moved_rows() {
            let got = decode_error(body.as_bytes());
            assert_eq!(got.as_deref(), expected, "the Python message for {body:?}");
        }
    }

    /// The moved rows, as the table's own shape: a body and the message
    /// python3 3.14.4 records for it, `None` where the Python parses the body.
    fn moved_rows() -> Vec<(&'static str, Option<&'static str>)> {
        vec![
            (
                "{'a':1}",
                Some("Expecting property name enclosed in double quotes: line 1 column 2 (char 1)"),
            ),
            ("[1,", Some("Expecting value: line 1 column 4 (char 3)")),
            ("[}", Some("Expecting value: line 1 column 2 (char 1)")),
            ("[1,,2]", Some("Expecting value: line 1 column 4 (char 3)")),
            ("{\"a\":\n}", Some("Expecting value: line 2 column 1 (char 6)")),
            ("{\"a\"::1}", Some("Expecting value: line 1 column 6 (char 5)")),
            ("}", Some("Expecting value: line 1 column 1 (char 0)")),
            ("]", Some("Expecting value: line 1 column 1 (char 0)")),
            ("nul", Some("Expecting value: line 1 column 1 (char 0)")),
            ("+1", Some("Expecting value: line 1 column 1 (char 0)")),
            ("   ", Some("Expecting value: line 1 column 4 (char 3)")),
            ("\u{0}", Some("Expecting value: line 1 column 1 (char 0)")),
            ("{\"a\"", Some("Expecting ':' delimiter: line 1 column 5 (char 4)")),
            ("\t{\"a\"", Some("Expecting ':' delimiter: line 1 column 6 (char 5)")),
            (
                "{\"a\":1, \"b\":2 , }",
                Some("Illegal trailing comma before end of object: line 1 column 15 (char 14)"),
            ),
            (
                "[2,]",
                Some("Illegal trailing comma before end of array: line 1 column 3 (char 2)"),
            ),
            (
                "{\"a\":1 \"b\":2}",
                Some("Expecting ',' delimiter: line 1 column 8 (char 7)"),
            ),
            ("[1, 2", Some("Expecting ',' delimiter: line 1 column 6 (char 5)")),
            ("[[1]", Some("Expecting ',' delimiter: line 1 column 5 (char 4)")),
            ("[1}", Some("Expecting ',' delimiter: line 1 column 3 (char 2)")),
            (
                "[\"a\" \"b\"]",
                Some("Expecting ',' delimiter: line 1 column 6 (char 5)"),
            ),
            ("{\"a\": 1e", Some("Expecting ',' delimiter: line 1 column 8 (char 7)")),
            ("[1e]", Some("Expecting ',' delimiter: line 1 column 3 (char 2)")),
            ("[01]", Some("Expecting ',' delimiter: line 1 column 3 (char 2)")),
            (
                "{\"a\": \"x}",
                Some("Unterminated string starting at: line 1 column 7 (char 6)"),
            ),
            (
                "[\"a]",
                Some("Unterminated string starting at: line 1 column 2 (char 1)"),
            ),
            (
                "\"a\\",
                Some("Unterminated string starting at: line 1 column 1 (char 0)"),
            ),
            ("\"a\\q\"", Some("Invalid \\escape: line 1 column 3 (char 2)")),
            ("\"\\x41\"", Some("Invalid \\escape: line 1 column 2 (char 1)")),
            ("\"\\uZZ\"", Some("Invalid \\uXXXX escape: line 1 column 3 (char 2)")),
            ("\"\\u12\"", Some("Invalid \\uXXXX escape: line 1 column 3 (char 2)")),
            ("\"a\\ub\"", Some("Invalid \\uXXXX escape: line 1 column 4 (char 3)")),
            (
                "\"\u{1}\"",
                Some("Invalid control character at: line 1 column 2 (char 1)"),
            ),
            (
                "\"unterminated\nmore",
                Some("Invalid control character at: line 1 column 14 (char 13)"),
            ),
            ("{}x", Some("Extra data: line 1 column 3 (char 2)")),
            ("1 2", Some("Extra data: line 1 column 3 (char 2)")),
            ("truex", Some("Extra data: line 1 column 5 (char 4)")),
            ("null1", Some("Extra data: line 1 column 5 (char 4)")),
            ("{\"a\":1}{\"b\":2}", Some("Extra data: line 1 column 8 (char 7)")),
            ("[1] [2]", Some("Extra data: line 1 column 5 (char 4)")),
            (
                "\n\n{",
                Some("Expecting property name enclosed in double quotes: line 3 column 2 (char 3)"),
            ),
            (
                "{\"a\":1,,}",
                Some("Expecting property name enclosed in double quotes: line 1 column 8 (char 7)"),
            ),
            ("{ }", None),
            ("[ ]", None),
            ("null", None),
            ("true", None),
            ("false", None),
            ("0", None),
            ("-0", None),
            ("1.5", None),
            ("1e-5", None),
            ("1E+5", None),
            ("[1, 2]", None),
            ("{\"a\": 1, \"b\": [true, null]}", None),
            ("  {\"a\": 1}  ", None),
            ("[NaN]", None),
            ("{\"a\":NaN}", None),
            ("\"a\\u0041b\"", None),
            ("\"line1\\nline2\"", None),
        ]
    }

    /// [`value_error`] words the parser's position as the Python does: line,
    /// column and char off the whole document. The `N` of the first `NaN`
    /// sits at line 2 column 6, character 7; the second at line 3 column 18,
    /// character 40 - the formula of `JSONDecodeError` (`json/decoder.py`),
    /// checked by hand against the documents.
    #[test]
    fn the_value_error_counts_the_whole_document() {
        assert_eq!(
            "Expecting value: line 2 column 6 (char 7)",
            super::value_error(b"{\n\"a\": NaN\n}", 2, 6),
        );
        assert_eq!(
            "Expecting value: line 3 column 18 (char 40)",
            super::value_error(
                "{\n  \"model\": \"basalt\",\n  \"temperature\": NaN\n}".as_bytes(),
                3,
                18,
            ),
        );
        // The column counts bytes in its line and the Python counts
        // characters: `é` is one character and two bytes, so serde's column
        // 8 is the Python's column 7 and character 6.
        assert_eq!(
            "Expecting value: line 1 column 7 (char 6)",
            super::value_error("{\"é\": NaN}".as_bytes(), 1, 8),
        );
    }

    /// The position `serde_json` itself reports, not a hand-picked column:
    /// non-ASCII text (two-byte `é`, `ü`, four-byte emoji) before the failure,
    /// on its line and on earlier lines, so a unit mix-up between serde's
    /// column and the line start would miscount or slice inside a character.
    /// Each expectation is python3 3.14.4's own message for the same body with
    /// `NaN` spelled `Nx` - a token Python refuses at the very character where
    /// serde refuses `NaN` (`python3 -I -c 'import json; json.loads(...)'`).
    #[test]
    fn the_value_error_counts_characters_at_serde_s_own_position() {
        let cases = [
            ("{\"é\": NaN}", "Expecting value: line 1 column 7 (char 6)"),
            ("{\"😀😀\": NaN}", "Expecting value: line 1 column 8 (char 7)"),
            (
                "{\"é\":\n \"ü😀\",\n \"k\": NaN}",
                "Expecting value: line 3 column 7 (char 19)",
            ),
            ("[\"😀\", \"é\", NaN]", "Expecting value: line 1 column 12 (char 11)"),
            (
                "{\"a\\u00e9😀\": [1, NaN]}",
                "Expecting value: line 1 column 18 (char 17)",
            ),
        ];
        for (body, python) in cases {
            let Err(error) = serde_json::from_str::<serde_json::Value>(body) else {
                panic!("serde_json refuses NaN: {body}")
            };
            assert_eq!(
                python,
                super::value_error(body.as_bytes(), error.line(), error.column()),
                "{body} (serde line {} column {})",
                error.line(),
                error.column(),
            );
        }
    }

    /// The UTF-8 BOM comes off once, at the caller, as the Python's
    /// `json.loads` on bytes takes it off inside the decode
    /// (`json.detect_encoding`): the positions are then counted in the
    /// stripped document. Recorded with `python3 -I -c` (3.14.4):
    /// `json.loads(b"\xef\xbb\xbf{not json")` words its failure at char 1,
    /// and a BOM alone is the empty document's `Expecting value`.
    #[test]
    fn the_utf8_bom_comes_off_once_at_the_caller() {
        let mut body = vec![0xEF, 0xBB, 0xBF];
        body.extend_from_slice(b"{not json");
        assert_eq!(
            Some("Expecting property name enclosed in double quotes: line 1 column 2 (char 1)".to_owned()),
            decode_error(super::strip_utf8_bom(&body)),
        );
        assert_eq!(
            Some("Expecting value: line 1 column 1 (char 0)".to_owned()),
            decode_error(super::strip_utf8_bom(&[0xEF, 0xBB, 0xBF])),
        );
        assert_eq!(
            None,
            decode_error(super::strip_utf8_bom(&[0xEF, 0xBB, 0xBF, b'{', b'}'])),
            "the BOM off, the object parses"
        );
    }
}
