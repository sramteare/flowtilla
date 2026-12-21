//! Python's `json` values for the ERNIE 5.5 dialect: `json.loads` /
//! `json.dumps(..., ensure_ascii=False)` as Python 3 spells them, where
//! `serde_json`'s `Value` cannot hold the value (`serve/models/ernie55.py`
//! and `serve/tool_calls.py::_decode_param`).
//!
//! `json.loads` accepts `NaN`, `Infinity` and `-Infinity` anywhere a value
//! may stand; a number that overflows a float (`1e400`) becomes `inf`;
//! integers are arbitrary precision; `-0` is the int `0` and `-0.0` is a
//! float. `json.dumps` writes the non-finite floats bare, ints in full and
//! floats with Python's `repr`, with `", "` and `": "` separators and keys
//! in insertion order unless `sort_keys` is asked for.
//!
//! A lone-surrogate string (`"\ud800"`) is a Python `str` but a Rust `String`
//! cannot hold it: [`PyJson::loads`] refuses it with an error naming it.

use flowtilla_models::parse::py_json_dumps_text;

/// A Python `json` value, as `json.loads` returns it.
#[derive(Debug, Clone, PartialEq)]
pub enum PyJson {
    /// `null`.
    Null,
    /// `true` / `false`.
    Bool(bool),
    /// An integer, kept as its decimal digits (arbitrary precision; `-0`
    /// is stored as `0`).
    Int(String),
    /// A float, including non-finite values.
    Float(f64),
    /// A string.
    Str(String),
    /// A list, in order.
    List(Vec<PyJson>),
    /// An object, in insertion order.
    Dict(Vec<(String, PyJson)>),
}

impl PyJson {
    /// Python's `json.loads(text)`: the value, or Python's
    /// `JSONDecodeError` message at its position. A lone surrogate is an
    /// error naming it instead (a Rust `String` cannot hold it).
    ///
    /// # Errors
    ///
    /// Python's error message for text Python refuses, or a lone-surrogate
    /// message for a string Python would accept that Rust cannot hold.
    pub fn loads(text: &str) -> Result<Self, String> {
        let chars: Vec<char> = text.chars().collect();
        let mut scan = JsonScan {
            chars: &chars,
            pos: 0,
            message: "",
            lone_hex: None,
        };
        let result = scan.value().and_then(|value| {
            scan.skip_ws();
            if scan.pos < scan.chars.len() {
                scan.message = "Extra data";
                Err(scan.pos)
            } else {
                Ok(value)
            }
        });
        match result {
            Ok(value) => Ok(value),
            Err(at) => {
                if let Some(hex) = scan.lone_hex {
                    Err(format!("lone surrogate \\u{hex:04x} in JSON string"))
                } else {
                    Err(scan.error(at))
                }
            }
        }
    }

    /// Python's `json.dumps(self, ensure_ascii=False, sort_keys=sort_keys)`.
    #[must_use]
    pub fn dumps(&self, sort_keys: bool) -> String {
        let mut out = String::new();
        self.dump_into(sort_keys, &mut out);
        out
    }

    fn dump_into(&self, sort_keys: bool, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Int(digits) => out.push_str(digits),
            Self::Float(f) => {
                if f.is_nan() {
                    out.push_str("NaN");
                } else if f.is_infinite() {
                    out.push_str(if *f < 0.0 { "-Infinity" } else { "Infinity" });
                } else {
                    out.push_str(&flowtilla_models::pyfmt::repr(*f));
                }
            }
            Self::Str(s) => out.push_str(&py_json_dumps_text(s)),
            Self::List(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    item.dump_into(sort_keys, out);
                }
                out.push(']');
            }
            Self::Dict(entries) => {
                let mut sorted: Vec<&(String, PyJson)> = entries.iter().collect();
                if sort_keys {
                    sorted.sort_by(|a, b| a.0.cmp(&b.0));
                }
                out.push('{');
                for (index, (key, value)) in sorted.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&py_json_dumps_text(key));
                    out.push_str(": ");
                    value.dump_into(sort_keys, out);
                }
                out.push('}');
            }
        }
    }
}

/// The C scanner's grammar, building the value as it scans. Error messages
/// and positions are the scanner's.
struct JsonScan<'a> {
    chars: &'a [char],
    pos: usize,
    message: &'static str,
    lone_hex: Option<u32>,
}

impl JsonScan<'_> {
    fn skip_ws(&mut self) {
        while matches!(self.chars.get(self.pos), Some(' ' | '\t' | '\n' | '\r')) {
            self.pos += 1;
        }
    }

    fn error(&self, at: usize) -> String {
        let mut line = 1;
        let mut line_start = 0;
        for (i, c) in self.chars.iter().enumerate().take(at) {
            if *c == '\n' {
                line += 1;
                line_start = i + 1;
            }
        }
        let column = at - line_start + 1;
        format!("{}: line {line} column {column} (char {at})", self.message)
    }

    fn fail<T>(&mut self, message: &'static str, at: usize) -> Result<T, usize> {
        self.message = message;
        Err(at)
    }

    fn fail_lone<T>(&mut self, hex: u32, at: usize) -> Result<T, usize> {
        self.lone_hex = Some(hex);
        self.message = "lone surrogate";
        Err(at)
    }

    fn value(&mut self) -> Result<PyJson, usize> {
        self.skip_ws();
        let Some(&c) = self.chars.get(self.pos) else {
            return self.fail("Expecting value", self.pos);
        };
        match c {
            '"' => self.string().map(PyJson::Str),
            '{' => self.object(),
            '[' => self.array(),
            't' => self.literal("true").map(|()| PyJson::Bool(true)),
            'f' => self.literal("false").map(|()| PyJson::Bool(false)),
            'n' => self.literal("null").map(|()| PyJson::Null),
            'N' => self.literal("NaN").map(|()| PyJson::Float(f64::NAN)),
            'I' => self.literal("Infinity").map(|()| PyJson::Float(f64::INFINITY)),
            '-' | '0'..='9' => self.number(),
            _ => self.fail("Expecting value", self.pos),
        }
    }

    fn literal(&mut self, word: &str) -> Result<(), usize> {
        let start = self.pos;
        for expected in word.chars() {
            match self.chars.get(self.pos) {
                Some(&c) if c == expected => self.pos += 1,
                _ => return self.fail("Expecting value", start),
            }
        }
        Ok(())
    }

    fn number(&mut self) -> Result<PyJson, usize> {
        let start = self.pos;
        if self.chars.get(self.pos) == Some(&'-') {
            self.pos += 1;
            if self.chars[self.pos..].starts_with(&['I', 'n', 'f', 'i', 'n', 'i', 't', 'y']) {
                self.pos += "Infinity".chars().count();
                return Ok(PyJson::Float(f64::NEG_INFINITY));
            }
        }
        match self.chars.get(self.pos) {
            Some('0') => self.pos += 1,
            Some('1'..='9') => {
                self.pos += 1;
                while matches!(self.chars.get(self.pos), Some(d) if d.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return self.fail("Expecting value", start),
        }
        if self.chars.get(self.pos) == Some(&'.')
            && matches!(self.chars.get(self.pos + 1), Some(d) if d.is_ascii_digit())
        {
            self.pos += 1;
            while matches!(self.chars.get(self.pos), Some(d) if d.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.chars.get(self.pos), Some('e' | 'E')) {
            let mut exp = self.pos + 1;
            if matches!(self.chars.get(exp), Some('+' | '-')) {
                exp += 1;
            }
            if matches!(self.chars.get(exp), Some(d) if d.is_ascii_digit()) {
                self.pos = exp;
                while matches!(self.chars.get(self.pos), Some(d) if d.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
        }
        let token: String = self.chars[start..self.pos].iter().collect();
        if token.contains(['.', 'e', 'E']) {
            Ok(PyJson::Float(token.parse::<f64>().unwrap_or_else(|_| {
                if token.starts_with('-') {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            })))
        } else if token == "-0" {
            Ok(PyJson::Int("0".to_string()))
        } else {
            Ok(PyJson::Int(token))
        }
    }

    /// The four hex digits at `self.pos`, advancing past them; `None`,
    /// without advancing, when they are not there.
    fn hex4(&mut self) -> Option<u32> {
        let mut value: u32 = 0;
        for offset in 0..4 {
            let digit = self.chars.get(self.pos + offset)?.to_digit(16)?;
            value = value * 16 + digit;
        }
        self.pos += 4;
        Some(value)
    }

    fn string(&mut self) -> Result<String, usize> {
        let open = self.pos;
        self.pos += 1; // the opening quote
        let mut out = String::new();
        loop {
            match self.chars.get(self.pos) {
                None => return self.fail("Unterminated string starting at", open),
                Some('"') => {
                    self.pos += 1;
                    return Ok(out);
                }
                Some('\\') => {
                    let esc = self.pos;
                    match self.chars.get(self.pos + 1) {
                        Some('"') => {
                            out.push('"');
                            self.pos += 2;
                        }
                        Some('\\') => {
                            out.push('\\');
                            self.pos += 2;
                        }
                        Some('/') => {
                            out.push('/');
                            self.pos += 2;
                        }
                        Some('b') => {
                            out.push('\u{8}');
                            self.pos += 2;
                        }
                        Some('f') => {
                            out.push('\u{c}');
                            self.pos += 2;
                        }
                        Some('n') => {
                            out.push('\n');
                            self.pos += 2;
                        }
                        Some('r') => {
                            out.push('\r');
                            self.pos += 2;
                        }
                        Some('t') => {
                            out.push('\t');
                            self.pos += 2;
                        }
                        Some('u') => {
                            self.pos += 2;
                            let Some(code) = self.hex4() else {
                                return self.fail("Invalid \\uXXXX escape", esc + 1);
                            };
                            let code = if (0xD800..0xDC00).contains(&code) {
                                // A high surrogate pairs only with a `\uDC00`-`\uDFFF` escape.
                                let paired = self.chars.get(self.pos) == Some(&'\\')
                                    && self.chars.get(self.pos + 1) == Some(&'u');
                                let low = if paired {
                                    self.pos += 2;
                                    self.hex4()
                                } else {
                                    None
                                };
                                match low {
                                    Some(l) if (0xDC00..0xE000).contains(&l) => {
                                        0x10000 + ((code - 0xD800) << 10) + (l - 0xDC00)
                                    }
                                    _ => return self.fail_lone(code, esc),
                                }
                            } else if (0xDC00..0xE000).contains(&code) {
                                return self.fail_lone(code, esc);
                            } else {
                                code
                            };
                            match char::from_u32(code) {
                                Some(c) => out.push(c),
                                None => return self.fail_lone(code, esc),
                            }
                        }
                        _ => return self.fail("Invalid \\escape", esc),
                    }
                }
                Some(&c) if (c as u32) < 0x20 => {
                    return self.fail("Invalid control character at", self.pos);
                }
                Some(&c) => {
                    out.push(c);
                    self.pos += 1;
                }
            }
        }
    }

    fn object(&mut self) -> Result<PyJson, usize> {
        self.pos += 1; // the `{`
        self.skip_ws();
        let mut entries: Vec<(String, PyJson)> = Vec::new();
        if self.chars.get(self.pos) == Some(&'}') {
            self.pos += 1;
            return Ok(PyJson::Dict(entries));
        }
        loop {
            if self.chars.get(self.pos) != Some(&'"') {
                return self.fail("Expecting property name enclosed in double quotes", self.pos);
            }
            let key = self.string()?;
            self.skip_ws();
            if self.chars.get(self.pos) != Some(&':') {
                return self.fail("Expecting ':' delimiter", self.pos);
            }
            self.pos += 1;
            let value = self.value()?;
            if let Some(slot) = entries.iter_mut().find(|(k, _)| *k == key) {
                slot.1 = value;
            } else {
                entries.push((key, value));
            }
            self.skip_ws();
            match self.chars.get(self.pos) {
                Some('}') => {
                    self.pos += 1;
                    return Ok(PyJson::Dict(entries));
                }
                Some(',') => {
                    let comma = self.pos;
                    self.pos += 1;
                    self.skip_ws();
                    if self.chars.get(self.pos) == Some(&'}') {
                        return self.fail("Illegal trailing comma before end of object", comma);
                    }
                }
                _ => return self.fail("Expecting ',' delimiter", self.pos),
            }
        }
    }

    fn array(&mut self) -> Result<PyJson, usize> {
        self.pos += 1; // the `[`
        self.skip_ws();
        let mut items = Vec::new();
        if self.chars.get(self.pos) == Some(&']') {
            self.pos += 1;
            return Ok(PyJson::List(items));
        }
        loop {
            items.push(self.value()?);
            self.skip_ws();
            match self.chars.get(self.pos) {
                Some(']') => {
                    self.pos += 1;
                    return Ok(PyJson::List(items));
                }
                Some(',') => {
                    let comma = self.pos;
                    self.pos += 1;
                    self.skip_ws();
                    if self.chars.get(self.pos) == Some(&']') {
                        return self.fail("Illegal trailing comma before end of array", comma);
                    }
                }
                _ => return self.fail("Expecting ',' delimiter", self.pos),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loads_ok(text: &str) -> PyJson {
        PyJson::loads(text).unwrap_or_else(|e| panic!("{text}: {e}"))
    }

    #[test]
    fn loads_nonfinite_anywhere() {
        let value = loads_ok(r#"{"a": NaN, "b": [Infinity, -Infinity]}"#);
        let PyJson::Dict(entries) = value else {
            panic!("an object");
        };
        assert!(matches!(&entries[0].1, PyJson::Float(f) if f.is_nan()));
        assert_eq!(
            entries[1],
            (
                "b".to_string(),
                PyJson::List(vec![PyJson::Float(f64::INFINITY), PyJson::Float(f64::NEG_INFINITY)])
            )
        );
        assert!(matches!(loads_ok("NaN"), PyJson::Float(f) if f.is_nan()));
        assert!(matches!(
            loads_ok("[NaN]"),
            PyJson::List(items) if matches!(&items[..], [PyJson::Float(f)] if f.is_nan())
        ));
    }

    #[test]
    fn loads_overflow_and_int_precision() {
        assert_eq!(PyJson::loads("1e400"), Ok(PyJson::Float(f64::INFINITY)));
        assert_eq!(PyJson::loads("-1e400"), Ok(PyJson::Float(f64::NEG_INFINITY)));
        assert_eq!(
            PyJson::loads("99999999999999999999"),
            Ok(PyJson::Int("99999999999999999999".to_string()))
        );
        assert_eq!(
            PyJson::loads("100000000000000000000"),
            Ok(PyJson::Int("100000000000000000000".to_string()))
        );
    }

    #[test]
    fn loads_signed_zero_distinction() {
        assert_eq!(PyJson::loads("-0"), Ok(PyJson::Int("0".to_string())));
        assert_eq!(PyJson::loads("0"), Ok(PyJson::Int("0".to_string())));
        assert_eq!(PyJson::loads("-0.0"), Ok(PyJson::Float(-0.0)));
        assert_eq!(PyJson::loads("0.0"), Ok(PyJson::Float(0.0)));
        assert!(matches!(loads_ok("-0.0"), PyJson::Float(f) if f.is_sign_negative()));
        assert!(matches!(loads_ok("0.0"), PyJson::Float(f) if !f.is_sign_negative()));
    }

    #[test]
    fn loads_float_vs_int_spelling() {
        assert_eq!(PyJson::loads("1e20"), Ok(PyJson::Float(1e20)));
        assert_eq!(PyJson::loads("1.5"), Ok(PyJson::Float(1.5)));
        assert_eq!(PyJson::loads("42"), Ok(PyJson::Int("42".to_string())));
        assert_eq!(PyJson::loads("-42"), Ok(PyJson::Int("-42".to_string())));
    }

    #[test]
    fn loads_surrogate_pair_and_lone_surrogate() {
        assert_eq!(PyJson::loads(r#""\ud83d\ude00""#), Ok(PyJson::Str("😀".to_string())));
        assert_eq!(
            PyJson::loads(r#""\ud800""#),
            Err("lone surrogate \\ud800 in JSON string".to_string())
        );
        assert_eq!(
            PyJson::loads(r#""\udc00""#),
            Err("lone surrogate \\udc00 in JSON string".to_string())
        );
        assert_eq!(
            PyJson::loads(r#""\ud800a""#),
            Err("lone surrogate \\ud800 in JSON string".to_string())
        );
    }

    #[test]
    fn loads_errors_keep_python_text() {
        assert_eq!(
            PyJson::loads("not json"),
            Err("Expecting value: line 1 column 1 (char 0)".to_string())
        );
        assert_eq!(
            PyJson::loads("1 2"),
            Err("Extra data: line 1 column 3 (char 2)".to_string())
        );
        assert_eq!(
            PyJson::loads(r#"{"a": }"#),
            Err("Expecting value: line 1 column 7 (char 6)".to_string())
        );
        assert_eq!(
            PyJson::loads("[1,]"),
            Err("Illegal trailing comma before end of array: line 1 column 3 (char 2)".to_string())
        );
        assert_eq!(
            PyJson::loads(r#""a\u00zz""#),
            Err("Invalid \\uXXXX escape: line 1 column 4 (char 3)".to_string())
        );
    }

    #[test]
    fn loads_duplicate_keys_keep_first_position() {
        assert_eq!(
            PyJson::loads(r#"{"a": 1, "b": 2, "a": 3}"#),
            Ok(PyJson::Dict(vec![
                ("a".to_string(), PyJson::Int("3".to_string())),
                ("b".to_string(), PyJson::Int("2".to_string())),
            ]))
        );
    }

    #[test]
    fn dumps_python_spelling() {
        let value = loads_ok(r#"{"x": NaN, "y": [Infinity, -Infinity], "z": 1e400}"#);
        assert_eq!(
            value.dumps(false),
            r#"{"x": NaN, "y": [Infinity, -Infinity], "z": Infinity}"#
        );
        assert_eq!(loads_ok("1e20").dumps(false), "1e+20");
        assert_eq!(loads_ok("100000000000000000000").dumps(false), "100000000000000000000");
        assert_eq!(loads_ok("-0").dumps(false), "0");
        assert_eq!(loads_ok("-0.0").dumps(false), "-0.0");
        assert_eq!(loads_ok("1.5").dumps(false), "1.5");
        assert_eq!(loads_ok(r#"{"x": "NaN"}"#).dumps(false), r#"{"x": "NaN"}"#);
        assert_eq!(
            loads_ok(r#"{"b": 1, "a": "héllo"}"#).dumps(false),
            r#"{"b": 1, "a": "héllo"}"#
        );
        assert_eq!(loads_ok(r#"{"b": 1, "a": 2}"#).dumps(true), r#"{"a": 2, "b": 1}"#);
    }

    #[test]
    fn dumps_escapes_strings() {
        assert_eq!(loads_ok(r#""a\"b\\c\nd""#).dumps(false), r#""a\"b\\c\nd""#);
    }
}
