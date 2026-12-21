//! Document parts in message content: Anthropic `document` blocks, Chat
//! Completions `file` parts and Responses `input_file` parts become the text
//! and image items every API's content is made of (`serve/api/documents.py`).
//!
//! This port is the text half. It has no PDF, zip or XML library and no
//! fetch, so where the Python would read a PDF, an Office file or a
//! document named by URL or path it refuses with a 400 text naming the
//! document instead of dropping it. Plain-text documents, `text` and
//! `content` sources, and every check the Python makes before such a read
//! are ported exactly, error texts included.

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use serde_json::{json, Value};

/// The part types that carry a document (`serve/api/documents.py::DOCUMENT_PARTS`).
pub const DOCUMENT_PARTS: [&str; 3] = ["document", "file", "input_file"];

/// One document's bytes after base64 (`serve/api/documents.py::MAX_DOCUMENT_BYTES`).
pub const MAX_DOCUMENT_BYTES: usize = 64 << 20;

/// Archive entries allowed in one Office zip file
/// (`serve/api/documents.py::MAX_OFFICE_ENTRIES`).
pub const MAX_OFFICE_ENTRIES: usize = 10_000;

/// The text media types read as text (`serve/api/documents.py::_TEXT_TYPES`).
const TEXT_TYPES: [&str; 7] = [
    "application/json",
    "application/xml",
    "application/x-yaml",
    "application/yaml",
    "application/csv",
    "application/javascript",
    "application/x-sh",
];

/// Office media types and their display labels
/// (`serve/api/documents.py::_OFFICE_TYPES`).
const OFFICE_TYPES: [(&str, &str); 3] = [
    (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "Word (.docx)",
    ),
    (
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "PowerPoint (.pptx)",
    ),
    (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "Excel (.xlsx)",
    ),
];

/// Whether `part` is a document part (`serve/api/documents.py::is_document`).
#[must_use]
pub fn is_document(part: &Value) -> bool {
    part.is_object()
        && part
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|kind| DOCUMENT_PARTS.contains(&kind))
}

/// Whether a content list holds a document part
/// (`serve/api/documents.py::has_document`).
#[must_use]
pub fn has_document(content: &Value) -> bool {
    content.as_array().is_some_and(|items| items.iter().any(is_document))
}

/// `content` with each document part replaced by its text and image items,
/// in place. A document beside other parts is set off from them by blank
/// lines (`serve/api/documents.py::expand_documents`).
///
/// # Errors
///
/// The `ValueError` text of the Python, byte for byte, including this
/// port's refusals of PDF, Office and URL/path documents.
pub fn expand_documents(content: &[Value]) -> Result<Vec<Value>, String> {
    let mut out = Vec::new();
    for (k, part) in content.iter().enumerate() {
        if !is_document(part) {
            out.push(part.clone());
            continue;
        }
        let mut items = document_items(part)?;
        if k > 0
            && items
                .first()
                .is_some_and(|first| first.get("type").and_then(Value::as_str) == Some("text"))
        {
            if let Some(Value::String(text)) = items.first_mut().and_then(|first| first.get_mut("text")) {
                *text = format!("\n\n{text}");
            }
        }
        if k + 1 < content.len()
            && items
                .last()
                .is_some_and(|last| last.get("type").and_then(Value::as_str) == Some("text"))
        {
            if let Some(Value::String(text)) = items.last_mut().and_then(|last| last.get_mut("text")) {
                *text = format!("{text}\n\n");
            }
        }
        out.extend(items);
    }
    Ok(out)
}

/// The items one document part expands to (`serve/api/documents.py::_document_items`).
fn document_items(part: &Value) -> Result<Vec<Value>, String> {
    let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
    if kind == "document" {
        return anthropic(part);
    }
    let spec = if kind == "file" {
        match part.get("file") {
            Some(spec) if spec.is_object() => spec,
            _ => return Err(format!("a {kind} part needs a \"file\" object with file_data")),
        }
    } else {
        part
    };
    let mut name = given(spec.get("filename")).to_string();
    if name.is_empty() {
        name = "document".to_string();
    }
    if py_truthy(spec.get("file_data")) {
        let (media, data) = data_url(spec.get("file_data").unwrap_or(&Value::Null), kind)?;
        return read(&data, &media, &name, None, want(spec.get("pages")));
    }
    if py_truthy(spec.get("file_id")) {
        return Err(format!(
            "{kind}: this server keeps no files, so a file_id cannot be read; send the file's bytes as file_data (a data: URL)"
        ));
    }
    if let Some(url) = spec.get("file_url").and_then(Value::as_str) {
        if !url.is_empty() {
            let given = given(spec.get("filename"));
            if given.is_empty() {
                name = url_name(url);
            } else {
                name = given.to_string();
            }
            let data = fetch(url, &name)?;
            return read(&data, "", &name, None, want(spec.get("pages")));
        }
    }
    Err(format!(
        "a {kind} part needs file_data (a data: URL with the file's bytes) or file_url"
    ))
}

/// An Anthropic `document` block (`serve/api/documents.py::_anthropic`).
fn anthropic(part: &Value) -> Result<Vec<Value>, String> {
    let src = match part.get("source") {
        Some(src) if src.is_object() => src,
        _ => return Err("a document block needs a source object".to_string()),
    };
    let mut name = given(part.get("title")).to_string();
    if name.is_empty() {
        name = "document".to_string();
    }
    let context = part.get("context").and_then(Value::as_str);
    match src.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let media = match src.get("media_type") {
                Some(Value::String(media)) => media.clone(),
                Some(Value::Null) | None => String::new(),
                Some(_) => {
                    return Err("a document's source.media_type must be a string".to_string());
                }
            };
            let data = b64(src.get("data"), "document source.data")?;
            read(&data, &media, &name, context, want(part.get("pages")))
        }
        Some("text") => {
            let Some(data) = src.get("data").and_then(Value::as_str) else {
                return Err("a text document's source.data must be a string".to_string());
            };
            Ok(vec![text_item(&wrap(&name, None, context, &clean(data), ""))])
        }
        Some("content") => {
            let body = src.get("content");
            if let Some(body) = body.and_then(Value::as_str) {
                return Ok(vec![text_item(&wrap(&name, None, context, body, ""))]);
            }
            let Some(blocks) = body.and_then(Value::as_array) else {
                return Err("a content document's source.content must be a string or a list of blocks".to_string());
            };
            let mut items = vec![text_item(&header(&name, None, context, None))];
            for block in blocks {
                if block.is_object() && block.get("type").and_then(Value::as_str) == Some("text") {
                    let text = block.get("text");
                    if matches!(text, Some(value) if !value.is_null() && !value.is_string()) {
                        return Err("a content document's text block must have a string text".to_string());
                    }
                    items.push(text_item(text.and_then(Value::as_str).unwrap_or("")));
                } else if block.is_object() && block.get("type").and_then(Value::as_str) == Some("image") {
                    items.push(block.clone());
                } else {
                    return Err("a content document holds text and image blocks only".to_string());
                }
            }
            items.push(text_item("\n</document>"));
            Ok(items)
        }
        Some("file") => Err(
            "document: this server keeps no files, so a file_id cannot be read; send the file's bytes as a base64 source"
                .to_string(),
        ),
        Some("url") => {
            let url = match src.get("url").and_then(Value::as_str) {
                Some(url) if !url.is_empty() => url,
                _ => return Err("a url document needs source.url".to_string()),
            };
            let given = given(part.get("title"));
            name = if given.is_empty() {
                url_name(url)
            } else {
                given.to_string()
            };
            let data = fetch(url, &name)?;
            read(&data, "", &name, context, want(part.get("pages")))
        }
        _ => Err(format!(
            "document source type {} is not supported (base64, text and content are)",
            py_value_repr(&src.get("type").cloned().unwrap_or(Value::Null))
        )),
    }
}

/// A document named by URL or path (`serve/api/documents.py::_fetch`): this
/// port has no fetch, so it refuses after the caller's own checks.
fn fetch(_source: &str, name: &str) -> Result<Vec<u8>, String> {
    Err(format!(
        "document {}: documents named by URL or path are not read by this server yet; send the file's bytes",
        py_str_repr(name)
    ))
}

/// The string value, or `""` for anything else
/// (`serve/api/documents.py::_given`).
fn given(value: Option<&Value>) -> &str {
    value.and_then(Value::as_str).unwrap_or("")
}

/// A `pages` value as the Python's `part.get("pages")` answers it: `None`
/// when missing or JSON `null`, the value otherwise.
fn want(value: Option<&Value>) -> Option<&Value> {
    value.filter(|value| !value.is_null())
}

/// Python truthiness of a JSON value, for the `if spec.get(...)` checks.
fn py_truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(number)) => number.as_f64().is_some_and(|number| number != 0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
    }
}

/// The file name a URL or a path ends in, either separator
/// (`serve/api/documents.py::_url_name`).
fn url_name(source: &str) -> String {
    let mut path = source.to_string();
    if scheme_prefix(source) {
        path = match split_url(source) {
            Some((scheme, netloc, url_path)) => {
                if url_path.is_empty() && scheme.eq_ignore_ascii_case("file") {
                    unquote(netloc)
                } else {
                    unquote(url_path)
                }
            }
            None => String::new(),
        };
    }
    let trimmed = path.trim_end_matches(['\\', '/']);
    let last = trimmed.split(['/', '\\']).next_back().unwrap_or("");
    if last.is_empty() {
        "document".to_string()
    } else {
        last.to_string()
    }
}

/// Whether `source` starts with the Python's
/// `[a-zA-Z][a-zA-Z0-9+.-]+://` scheme prefix.
fn scheme_prefix(source: &str) -> bool {
    let bytes = source.as_bytes();
    if bytes.first().is_none_or(|byte| !byte.is_ascii_alphabetic()) {
        return false;
    }
    let mut index = 1;
    while index < bytes.len() && (bytes[index].is_ascii_alphanumeric() || matches!(bytes[index], b'+' | b'-' | b'.')) {
        index += 1;
    }
    index > 1 && bytes[index..].starts_with(b"://")
}

/// `(scheme, netloc, path)` of a `scheme://...` source, or `None` where the
/// Python's `urlsplit` raises `ValueError` (an unmatched bracket in the
/// netloc).
fn split_url(source: &str) -> Option<(&str, &str, &str)> {
    let after = &source[source.find("://")? + 3..];
    let scheme = &source[..source.find("://")?];
    let end = after.find(['/', '?', '#']).unwrap_or(after.len());
    let netloc = &after[..end];
    if netloc.matches('[').count() != netloc.matches(']').count() {
        return None;
    }
    let url_path = if after.as_bytes().get(end) == Some(&b'/') {
        let rest = &after[end..];
        let path_end = rest.find(['?', '#']).unwrap_or(rest.len());
        &rest[..path_end]
    } else {
        ""
    };
    Some((scheme, netloc, url_path))
}

/// Percent-decoding as the Python's `urllib.parse.unquote` answers it: `%XX`
/// becomes its byte, every other byte stands, and the bytes decode as UTF-8
/// with replacement.
fn unquote(text: &str) -> String {
    String::from_utf8_lossy(&unquote_to_bytes(text)).into_owned()
}

/// Percent-decoding to bytes as `urllib.parse.unquote_to_bytes` answers it.
fn unquote_to_bytes(text: &str) -> Vec<u8> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' && index + 2 < bytes.len() {
            if let (Some(high), Some(low)) = (hex_digit(bytes[index + 1]), hex_digit(bytes[index + 2])) {
                out.push(high << 4 | low);
                index += 3;
                continue;
            }
        }
        out.push(bytes[index]);
        index += 1;
    }
    out
}

fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// `file_data` as (media type, bytes): a data: URL, or bare base64 as some
/// clients send it (`serve/api/documents.py::_data_url`).
fn data_url(value: &Value, kind: &str) -> Result<(String, Vec<u8>), String> {
    let Some(text) = value.as_str() else {
        return Err(format!("{kind}: file_data must be a string"));
    };
    let Some((media, params, body)) = data_url_parts(text) else {
        return Ok((String::new(), b64(Some(value), &format!("{kind} file_data"))?));
    };
    if !params.iter().any(|param| param == "base64") {
        let raw = unquote_to_bytes(body);
        if raw.len() > MAX_DOCUMENT_BYTES {
            return Err(format!(
                "{kind} file_data: a document is limited to {} MiB",
                MAX_DOCUMENT_BYTES >> 20
            ));
        }
        return Ok((media.to_string(), raw));
    }
    Ok((media.to_string(), b64_str(body, &format!("{kind} file_data"))?))
}

/// The Python's `data:([^;,]*)(;[^,]*)?,` match as (media, params, body), or
/// `None` when it does not match.
fn data_url_parts(text: &str) -> Option<(&str, Vec<String>, &str)> {
    if !text
        .as_bytes()
        .get(..5)
        .is_some_and(|head| head.eq_ignore_ascii_case(b"data:"))
    {
        return None;
    }
    let rest = &text[5..];
    let delimiter = rest.find([';', ','])?;
    let media = &rest[..delimiter];
    if rest.as_bytes()[delimiter] == b',' {
        return Some((media, Vec::new(), &rest[delimiter + 1..]));
    }
    let comma = rest[delimiter..].find(',')? + delimiter;
    let params = rest[delimiter..comma]
        .split(';')
        .map(str::trim)
        .filter(|param| !param.is_empty())
        .map(str::to_lowercase)
        .collect();
    Some((media, params, &rest[comma + 1..]))
}

/// Base64 as the Python's `base64.b64decode(..., validate=True)` answers it,
/// after the `_WS` whitespace strip (`serve/api/documents.py::_b64`).
fn b64(value: Option<&Value>, what: &str) -> Result<Vec<u8>, String> {
    match value {
        Some(Value::String(text)) => b64_str(text, what),
        _ => Err(format!("{what} must be a base64 string")),
    }
}

fn b64_str(value: &str, what: &str) -> Result<Vec<u8>, String> {
    let stripped: String = value
        .chars()
        .filter(|ch| !matches!(ch, ' ' | '\t' | '\r' | '\n' | '\x0c' | '\x0b'))
        .collect();
    if stripped.chars().count() > MAX_DOCUMENT_BYTES * 4 / 3 + 4 {
        return Err(format!(
            "{what}: a document is limited to {} MiB",
            MAX_DOCUMENT_BYTES >> 20
        ));
    }
    STANDARD
        .decode(stripped)
        .map_err(|_| format!("{what} is not valid base64"))
}

/// A document's items (`serve/api/documents.py::_read`).
fn read(
    data: &[u8],
    media: &str,
    name: &str,
    context: Option<&str>,
    want: Option<&Value>,
) -> Result<Vec<Value>, String> {
    let media = media.split(';').next().unwrap_or("").trim().to_lowercase();
    let head = &data[..data.len().min(1024)];
    let pdf = head
        .iter()
        .copied()
        .skip_while(u8::is_ascii_whitespace)
        .collect::<Vec<u8>>()
        .starts_with(b"%PDF-");
    if media == "application/pdf" || (pdf && (media.is_empty() || media == "application/octet-stream")) {
        if !pdf {
            return Err(format!(
                "document {} is not a PDF (it does not start with %PDF-)",
                py_str_repr(name)
            ));
        }
        return Err(format!(
            "document {}: PDF documents are not read by this server yet (text documents are)",
            py_str_repr(name)
        ));
    }
    if want.is_some() {
        return Err(format!(
            "document {}: pages are named in PDF documents only",
            py_str_repr(name)
        ));
    }
    if OFFICE_TYPES.iter().any(|(office, _)| *office == media)
        || media.is_empty()
        || media == "application/octet-stream"
    {
        if let Some((_kind, label)) = office_kind(data)? {
            return Err(format!(
                "document {}: {label} documents are not read by this server yet (text documents are)",
                py_str_repr(name)
            ));
        }
    }
    if let Some((_office, label)) = OFFICE_TYPES.iter().find(|(office, _)| *office == media) {
        return Err(format!("document {} is not a {label} file", py_str_repr(name)));
    }
    if media.starts_with("text/")
        || TEXT_TYPES.contains(&media.as_str())
        || ((media.is_empty() || media == "application/octet-stream") && !pdf)
    {
        let text = decode_utf8_sig(data).ok_or_else(|| format!("document {} is not UTF-8 text", py_str_repr(name)))?;
        return Ok(vec![text_item(&wrap(name, None, context, &clean(&text), ""))]);
    }
    Err(format!(
        "document {}: media type {} is not read (PDF, Word, PowerPoint, Excel and text documents are)",
        py_str_repr(name),
        py_str_repr(&media)
    ))
}

/// The Office kind of `data` by a byte check, replacing the Python's
/// `office_kind` (which opens the zip): `None` without the `PK\x03\x04`
/// signature, the first of `word/document.xml`, `ppt/presentation.xml`,
/// `xl/workbook.xml` whose name appears in the bytes, else `None`.
fn office_kind(data: &[u8]) -> Result<Option<(&'static str, &'static str)>, String> {
    if !data.starts_with(b"PK\x03\x04") {
        return Ok(None);
    }
    if count_subslice(data, b"PK\x01\x02") > MAX_OFFICE_ENTRIES {
        return Err(format!(
            "an Office archive has too many entries (more than {MAX_OFFICE_ENTRIES})"
        ));
    }
    for (needle, kind, label) in [
        ("word/document.xml", "docx", "Word (.docx)"),
        ("ppt/presentation.xml", "pptx", "PowerPoint (.pptx)"),
        ("xl/workbook.xml", "xlsx", "Excel (.xlsx)"),
    ] {
        if data.len() >= needle.len() && data.windows(needle.len()).any(|window| window == needle.as_bytes()) {
            return Ok(Some((kind, label)));
        }
    }
    Ok(None)
}

/// Non-overlapping occurrences of `needle` in `data`, as `bytes.count` counts them.
fn count_subslice(data: &[u8], needle: &[u8]) -> usize {
    let mut count = 0;
    let mut index = 0;
    while index + needle.len() <= data.len() {
        if &data[index..index + needle.len()] == needle {
            count += 1;
            index += needle.len();
        } else {
            index += 1;
        }
    }
    count
}

/// `data.decode("utf-8-sig")`: one leading BOM stripped, UTF-8 otherwise.
fn decode_utf8_sig(data: &[u8]) -> Option<String> {
    let body = data.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(data);
    std::str::from_utf8(body).ok().map(str::to_string)
}

/// Line endings and blank lines as one clean text
/// (`serve/api/documents.py::_clean`).
fn clean(text: &str) -> String {
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let text: String = text.chars().filter(|ch| *ch != '\0').collect();
    let text = text.split('\n').map(str::trim_end).collect::<Vec<&str>>().join("\n");
    let mut cleaned = String::with_capacity(text.len());
    let mut run = 0usize;
    for ch in text.chars() {
        if ch == '\n' {
            run += 1;
            if run <= 2 {
                cleaned.push('\n');
            }
        } else {
            run = 0;
            cleaned.push(ch);
        }
    }
    cleaned.trim().to_string()
}

/// A client-given name as one quoted line
/// (`serve/api/documents.py::_quoted`).
fn quoted(name: &str) -> String {
    let mut out = String::from("\"");
    let mut in_run = false;
    for ch in name.chars() {
        if ch.is_control() || ch == '\u{7f}' {
            if !in_run {
                out.push(' ');
                in_run = true;
            }
        } else {
            in_run = false;
            out.push(if ch == '"' { '\'' } else { ch });
        }
    }
    out.push('"');
    out
}

/// The document frame's opening line (`serve/api/documents.py::_header`).
fn header(name: &str, pages: Option<i64>, context: Option<&str>, read: Option<&str>) -> String {
    let pages = match pages {
        Some(pages) => format!(" pages=\"{pages}\""),
        None => String::new(),
    };
    let read = match read.filter(|read| !read.is_empty()) {
        Some(read) => format!(" read=\"{read}\""),
        None => String::new(),
    };
    let context = match context.filter(|context| !context.is_empty()) {
        Some(context) => format!("<context>{context}</context>\n"),
        None => String::new(),
    };
    format!("<document name={}{pages}{read}>\n{context}", quoted(name))
}

/// A text document inside its frame (`serve/api/documents.py::_wrap`).
fn wrap(name: &str, pages: Option<i64>, context: Option<&str>, body: &str, count: &str) -> String {
    let mut head = header(name, pages, context, None);
    if !count.is_empty() {
        if let Some(position) = head.find(">\n") {
            head.replace_range(position..position + 2, &format!(" {count}>\n"));
        }
    }
    format!("{head}{body}\n</document>")
}

/// One text item (`serve/api/documents.py::_text_item`).
fn text_item(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

/// Python's `repr()` of a `str`, faithful to the quote choice and escapes:
/// single quotes unless the text holds `'` and no `"`, then double quotes;
/// `\`, the chosen quote, `\n`, `\r` and `\t` escaped, other non-printable
/// characters as `\xNN`, `\uNNNN` or `\UNNNNNNNN`.
#[must_use]
pub fn py_str_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if ch == quote => {
                out.push('\\');
                out.push(ch);
            }
            ch if py_printable(ch) => out.push(ch),
            ch => {
                let code = ch as u32;
                if code < 0x100 {
                    let escaped = format!("\\x{code:02x}");
                    out.push_str(&escaped);
                } else if code < 0x10_000 {
                    let escaped = format!("\\u{code:04x}");
                    out.push_str(&escaped);
                } else {
                    let escaped = format!("\\U{code:08x}");
                    out.push_str(&escaped);
                }
            }
        }
    }
    out.push(quote);
    out
}

/// Whether Python's `str.isprintable` answers true for `ch`.
fn py_printable(ch: char) -> bool {
    if ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}') {
        return false;
    }
    !matches!(ch,
        '\u{ad}' | '\u{600}'..='\u{605}' | '\u{61c}' | '\u{6dd}' | '\u{70f}' | '\u{8e2}' | '\u{180e}'
        | '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{2064}' | '\u{2066}'..='\u{206f}'
        | '\u{feff}' | '\u{fff9}'..='\u{fffb}' | '\u{e000}'..='\u{f8ff}'
        | '\u{f0000}'..='\u{ffffd}' | '\u{100000}'..='\u{10fffd}')
}

/// Python's `repr()` of a JSON value, for the few `!r` places that name a
/// value that is not always a string.
fn py_value_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => py_str_repr(text),
        Value::Array(items) => {
            let parts = items.iter().map(py_value_repr).collect::<Vec<_>>();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(map) => {
            let parts = map
                .iter()
                .map(|(key, value)| format!("{}: {}", py_str_repr(key), py_value_repr(value)))
                .collect::<Vec<_>>();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text_doc(data: &str) -> Value {
        json!({"type": "document", "source": {"type": "text", "data": data}})
    }

    fn file_with(file_data: &Value) -> Value {
        json!({"type": "file", "file": {"file_data": file_data.clone()}})
    }

    #[test]
    fn py_str_repr_quote_choice_and_escapes() {
        assert_eq!(py_str_repr("plain"), "'plain'");
        assert_eq!(py_str_repr("it's"), "\"it's\"");
        assert_eq!(py_str_repr("say \"hi\""), "'say \"hi\"'");
        assert_eq!(py_str_repr("both ' and \"x\""), "'both \\' and \"x\"'");
        assert_eq!(
            py_str_repr("a\x01b\x7fc\nd\te\rf\\g"),
            "'a\\x01b\\x7fc\\nd\\te\\rf\\\\g'"
        );
        assert_eq!(py_str_repr("\u{80}\u{85}\u{a0}\u{ad}"), "'\\x80\\x85\u{a0}\\xad'");
        assert_eq!(py_str_repr("\u{100}\u{2028}\u{e000}"), "'\u{100}\\u2028\\ue000'");
        assert_eq!(py_str_repr("'"), "\"'\"");
    }

    #[test]
    fn clean_collapses_and_strips() {
        assert_eq!(clean("\n\n  hello   \r\n\r\n\r\n\r\nworld\t \n\n"), "hello\n\nworld");
        assert_eq!(clean("a\r\nb\rc\x00d   \n\n\n\nnext\n\n"), "a\nb\ncd\n\nnext");
    }

    #[test]
    fn quoted_collapses_controls_and_swaps_quotes() {
        assert_eq!(quoted("a\x01\x02b\x7fc"), "\"a b c\"");
        assert_eq!(quoted("say \"hi\""), "\"say 'hi'\"");
    }

    #[test]
    fn url_name_last_component() {
        assert_eq!(url_name("https://example.com/dir/report.pdf?x=1"), "report.pdf");
        assert_eq!(url_name("https://example.com/dir/"), "dir");
        assert_eq!(url_name("/tmp/foo/bar.txt"), "bar.txt");
        assert_eq!(url_name("C:\\Users\\x\\doc.docx"), "doc.docx");
        assert_eq!(url_name("file:///home/u/a.txt"), "a.txt");
        assert_eq!(url_name("https://example.com"), "document");
        assert_eq!(url_name("a+b://host/path%20name.txt"), "path name.txt");
        assert_eq!(url_name("x://"), "x:");
        assert_eq!(url_name("file://host/path"), "path");
    }

    #[test]
    fn is_and_has_document() {
        assert!(is_document(&json!({"type": "file"})));
        assert!(is_document(&json!({"type": "input_file"})));
        assert!(!is_document(&json!({"type": "text"})));
        assert!(!is_document(&json!("file")));
        assert!(has_document(&json!([{"type": "text"}, {"type": "document"}])));
        assert!(!has_document(&json!([{"type": "text"}])));
        assert!(!has_document(&json!("document")));
    }

    #[test]
    fn office_kind_too_many_entries() {
        let mut data = b"PK\x03\x04".to_vec();
        for _ in 0..=MAX_OFFICE_ENTRIES {
            data.extend_from_slice(b"PK\x01\x02");
        }
        assert_eq!(
            office_kind(&data),
            Err("an Office archive has too many entries (more than 10000)".to_string())
        );
    }

    #[test]
    fn b64_decoded_at_the_limit_reads_and_over_it_refuses() {
        // 64 MiB of NUL bytes: the encoded length sits under the b64 bound,
        // and clean removes every byte, leaving the bare frame.
        let encoded = STANDARD.encode(vec![0u8; MAX_DOCUMENT_BYTES]);
        assert_eq!(
            expand_documents(&[file_with(&json!(encoded))]),
            Ok(vec![text_item("<document name=\"document\">\n\n</document>")])
        );
        let over = STANDARD.encode(vec![0u8; MAX_DOCUMENT_BYTES + 3]);
        assert_eq!(
            expand_documents(&[file_with(&json!(over))]),
            Err("file file_data: a document is limited to 64 MiB".to_string())
        );
    }

    #[test]
    fn b64_encoded_length_at_the_limit_is_a_decode_error_not_a_size_error() {
        // Exactly MAX * 4 / 3 + 4 characters: the size check passes and the
        // decode (length 1 mod 4) is what refuses.
        let at_limit = "A".repeat(MAX_DOCUMENT_BYTES * 4 / 3 + 4);
        assert_eq!(
            expand_documents(&[file_with(&json!(at_limit))]),
            Err("file file_data is not valid base64".to_string())
        );
        let over_limit = "A".repeat(MAX_DOCUMENT_BYTES * 4 / 3 + 5);
        assert_eq!(
            expand_documents(&[file_with(&json!(over_limit))]),
            Err("file file_data: a document is limited to 64 MiB".to_string())
        );
    }

    #[test]
    fn percent_encoded_data_url_at_and_over_the_limit() {
        let at_limit = format!("data:text/plain,{}", "a".repeat(MAX_DOCUMENT_BYTES));
        let result = expand_documents(&[file_with(&json!(at_limit))]);
        assert!(matches!(result, Ok(items) if items.len() == 1));
        let over_limit = format!("data:text/plain,{}", "a".repeat(MAX_DOCUMENT_BYTES + 1));
        assert_eq!(
            expand_documents(&[file_with(&json!(over_limit))]),
            Err("file file_data: a document is limited to 64 MiB".to_string())
        );
    }

    #[test]
    fn expand_documents_rejects_a_bad_document() {
        assert_eq!(
            expand_documents(&[text_doc("ok"), json!({"type": "document"})]),
            Err("a document block needs a source object".to_string())
        );
    }
}
