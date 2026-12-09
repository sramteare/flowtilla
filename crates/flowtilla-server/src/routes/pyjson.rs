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

/// The `json.loads` error of `body`: the Python's message, or `None` when
/// Python's `json.loads` would parse it - `NaN` and a bare scalar parse, an
/// empty body does not. A body that is not valid UTF-8 is scanned as
/// `String::from_utf8_lossy` reads it; Python would fail the decode before
/// the parse, and no golden pins that body.
#[must_use]
pub(crate) fn decode_error(body: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(body);
    match scan_json(&text) {
        Ok(()) => None,
        Err((message, position)) => Some(py_json_message(scan_message(message), &text, position)),
    }
}

/// The Python's `Expecting value` at a byte offset, for the request body the
/// scanner accepts but a JSON parser has no value for: `NaN` and `Infinity`
/// are Python-parseable and `serde_json` rejects them, where Python has no
/// message to word - this reports its generic one at the parser's position.
#[must_use]
pub(crate) fn value_error(body: &[u8], byte_at: usize) -> String {
    let text = String::from_utf8_lossy(body);
    let position = text.char_indices().take_while(|(at, _)| *at < byte_at).count();
    py_json_message(scan_message("value"), &text, position)
}

// The Python's `json.loads` error words.
//
// `serde_json` words a broken body differently, and the golden pins the
// Python's (`conformance/golden/python/067-responses-errors.json`: "Expecting
// property name enclosed in double quotes: line 1 column 2 (char 1)"), so the
// syntax is checked by a scanner that reports the CPython `json` module's
// messages at its positions (the messages as python3 3.14 reports them; the
// golden-pinned one is worded identically in every 3.x). What it can report:
// `Expecting value`, `Expecting property name enclosed in double quotes`,
// `Expecting ':' delimiter`, `Expecting ',' delimiter`, `Illegal trailing
// comma before end of array`, `Unterminated string starting at`, `Invalid
// control character`, `Invalid \escape`, `Invalid \uXXXX escape`, `Extra
// data` - each as "<message>: line <l> column <c> (char <n>)" with line,
// column and char counted in characters (`json/decoder.py`'s
// `JSONDecodeError`). `NaN`, `Infinity` and `-Infinity` are values here, as
// the Python's are.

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
                        pos += 1;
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
}
