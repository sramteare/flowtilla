//! Where a request's images and videos may come from, and the bounded read of
//! each one (`MV1b` slice 2; basalt @ 0db0a4faa `serve/engine/image_source.py`,
//! whole module).
//!
//! A request from this machine may name any path or URL. Any other request
//! gets `data:` URLs plus the hosts and directories the operator allowed
//! ([`ImageSources`], slice 1). [`load_image`] is the one entry
//! (`image_source.py` 573-589): it dispatches on the source's first 32
//! characters, enforces the byte caps, and returns the bytes or an
//! [`ImageError`] - the Python's `ValueError` (client text only) or
//! [`ImageRefused`] (client text plus the operator's log line).
//!
//! The whole read of one source - name lookup, connect and body included -
//! is bounded by [`IMAGE_READ_S`] (`image_source.py` 32, 545-570 `_bounded`):
//! on the deadline the source is refused and the stalled work is left to the
//! system, as the Python leaves its daemon thread.
//!
//! Async: [`load_image`] is an async function (the remote read is a reqwest
//! fetch; the local file read runs on the blocking pool under the same
//! deadline). Slice 6's callers are already inside the async session task; a
//! blocking caller runs it on a runtime (`Handle::block_on` /
//! `spawn_blocking`).
//!
//! Windows: dropped with the rest of the Windows handling (plan §4 hard
//! problem 10 - flowtilla serves Linux): `windows_path_refused`
//! (`image_source.py` 207-219), the `file_url_path` drive forms (196-204) and
//! the `_open_under` no-dir-fd fallback (292-299) have no counterpart here.
//! The portable `c://x`-is-a-path rule stays: it lives in the scheme regex
//! (`image_source.py` 44), and a two-letter "scheme" like `c:` never matches
//! it.

use std::fmt::Write as _;
use std::future::Future;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::time::Duration;

use base64::Engine as _;

use crate::media::ImageSources;

/// One image's bytes, from any source (`image_source.py` 30).
pub const IMAGE_MAX_BYTES: u64 = 32 << 20;
/// One video's bytes, from any source (`image_source.py` 31: a minute of 4K
/// is 300-400 MB).
pub const VIDEO_MAX_BYTES: u64 = 1 << 30;
/// One request's images, as the encoder will get them (`serve/engine/vision.py`
/// 29). The accounting that spends these budgets is slice 3's.
pub const IMAGE_REQUEST_BYTES: u64 = 1 << 30;
/// One request's videos, as read (`serve/engine/vision.py` 31). Slice 3's.
pub const VIDEO_REQUEST_BYTES: u64 = 1 << 30;
/// One source's whole read, name lookup and connect included
/// (`image_source.py` 32: `IMAGE_READ_S = 60.0`).
pub const IMAGE_READ_S: Duration = Duration::from_secs(60);
/// The User-Agent of a fetch (`image_source.py` 33, 399, 525).
pub const USER_AGENT: &str = "local-server";
/// `image_source.py` 34: the usage line of an `image` source.
pub const USAGE: &str = "an image must be a data: URL, an http(s) URL or a local file path";
/// `image_source.py` 35.
pub const POLICY: &str = "image source refused by server policy";
/// `image_source.py` 36.
pub const DATA_WORKS: &str = "A data: URL always works.";

/// What is read: its name in messages, the module constant that holds its
/// byte cap, and its usage line (`image_source.py` 60-73 `Kind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kind {
    /// The noun in client messages: `"image"` / `"video"`.
    pub noun: &'static str,
    /// The cap constant's name (`image_source.py` 69-70 looks it up in the
    /// module's globals; [`Kind::max_bytes`] answers the same value).
    pub cap: &'static str,
    /// The usage line (`image_source.py` 72-73).
    pub usage: &'static str,
}

impl Kind {
    /// The byte cap (`image_source.py` 67-70 `max_bytes`). The Python looks
    /// `self.cap` up in the module's globals and would `KeyError` on a `Kind`
    /// this module does not know; this port answers the image cap for one,
    /// which no caller can reach (`IMAGE` and `VIDEO` are the only kinds).
    #[must_use]
    pub fn max_bytes(self) -> u64 {
        match self.cap {
            "VIDEO_MAX_BYTES" => VIDEO_MAX_BYTES,
            _ => IMAGE_MAX_BYTES,
        }
    }
}

/// `image_source.py` 72: `IMAGE = Kind("image", "IMAGE_MAX_BYTES", USAGE)`.
pub const IMAGE: Kind = Kind {
    noun: "image",
    cap: "IMAGE_MAX_BYTES",
    usage: USAGE,
};

/// `image_source.py` 73: the video kind, its own usage line.
pub const VIDEO: Kind = Kind {
    noun: "video",
    cap: "VIDEO_MAX_BYTES",
    usage: "a video must be a data: URL, an http(s) URL or a local file path",
};

/// A refused or failed source: the text is for the client, `log_line` for the
/// operator (`image_source.py` 88-93 `ImageRefused`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageRefused {
    /// The client's text.
    pub message: String,
    /// The operator's log line: the peer, the why, and at most the host -
    /// never the source's query, credentials or path.
    pub log_line: String,
}

/// What [`load_image`] refuses: the Python's two error shapes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageError {
    /// A bare `ValueError` (`image_source.py` 175-186, 578, 586): the client
    /// text only, nothing for the operator's log.
    Bad(String),
    /// An [`ImageRefused`]: the client text plus the log line.
    Refused(ImageRefused),
}

impl ImageError {
    /// The client's text (the `ValueError`'s message, the `ImageRefused`'s).
    #[must_use]
    pub fn message(&self) -> &str {
        match self {
            Self::Bad(text) => text,
            Self::Refused(r) => &r.message,
        }
    }

    /// The operator's log line, `None` for a [`ImageError::Bad`] (the Python
    /// prints nothing for its bare `ValueError`s).
    #[must_use]
    pub fn log_line(&self) -> Option<&str> {
        match self {
            Self::Bad(_) => None,
            Self::Refused(r) => Some(&r.log_line),
        }
    }
}

impl std::fmt::Display for ImageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for ImageError {}

/// Client-named text as one safe, short line: no line ends or terminal
/// escapes get through (`image_source.py` 96-98 `shown`: `ascii(str(text)[:200])`).
///
/// `rust_differs`: Python's `ascii()` escapes every non-ASCII character; this
/// port does the same (a Rust `&str` cannot carry the lone surrogates the
/// Python's tests name - the JSON layer refuses or replaces them first).
#[must_use]
pub fn shown(text: &str) -> String {
    let cut: String = text.chars().take(200).collect();
    let quote = if cut.contains('\'') && !cut.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(cut.len() + 2);
    out.push(quote);
    for c in cut.chars() {
        let code = u32::from(c);
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            // The Python's repr escapes the control characters and every
            // non-ASCII character `ascii()` forces out; 0x80-0x9f are inside
            // the non-ASCII range below.
            c if code < 0x20 || code == 0x7f || code >= 0x80 => push_py_numeric(&mut out, c),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python's `\xNN` / `\uNNNN` / `\UNNNNNNNN` escape, lowercase hex
/// (`image_source.py` 98 via `ascii()`).
fn push_py_numeric(out: &mut String, c: char) {
    let code = u32::from(c);
    if code < 0x100 {
        let _ = write!(out, "\\x{code:02x}");
    } else if code < 0x10000 {
        let _ = write!(out, "\\u{code:04x}");
    } else {
        let _ = write!(out, "\\U{code:08x}");
    }
}

/// `image_source.py` 146-149 `_refused`: the policy text, with the request's
/// why and the log's peer/kind detail.
fn refused(allowed: &ImageSources, what: &str, detail: &str) -> ImageError {
    let why = allowed.why.unwrap_or_default();
    ImageError::Refused(ImageRefused {
        message: format!("{POLICY}: {}, {what}. {DATA_WORKS}", why.text()),
        log_line: format!("{POLICY}: peer={} why={} {detail}", shown(&allowed.peer), why.as_str())
            .trim_end()
            .to_string(),
    })
}

/// `image_source.py` 152-153 `_failed`: a failure text with the log's peer
/// and detail.
fn failed(allowed: &ImageSources, message: &str, detail: &str) -> ImageError {
    ImageError::Refused(ImageRefused {
        message: message.to_string(),
        log_line: format!("{message}: peer={} {detail}", shown(&allowed.peer))
            .trim_end()
            .to_string(),
    })
}

/// `image_source.py` 156-160 `_local_failed`: a local client's specific error
/// (it names the source and the reason); the log, which other clients may
/// read, does not.
fn local_failed(allowed: &ImageSources, message: &str, source: &str, reason: &str) -> ImageError {
    let said = if reason.is_empty() {
        message.to_string()
    } else {
        format!("{message} ({reason})")
    };
    ImageError::Refused(ImageRefused {
        message: format!("{}: {}", said, shown(source)),
        log_line: format!("{message}: peer={}", shown(&allowed.peer)),
    })
}

// ---------------------------------------------------------------- public addresses

/// `image_source.py` 48-52 `_V4_NOT_PUBLIC`: the v4 networks that are not the
/// public internet, by this module's own tables so the answer is the same on
/// every runtime. `(network, prefix)`.
const V4_NOT_PUBLIC: [(u32, u8); 18] = [
    (0x0000_0000, 8),  // 0.0.0.0/8
    (0x0A00_0000, 8),  // 10.0.0.0/8
    (0x6440_0000, 10), // 100.64.0.0/10
    (0x7F00_0000, 8),  // 127.0.0.0/8
    (0xA9FE_0000, 16), // 169.254.0.0/16
    (0xAC10_0000, 12), // 172.16.0.0/12
    (0xC000_0000, 24), // 192.0.0.0/24
    (0xC000_0200, 24), // 192.0.2.0/24
    (0xC01F_C400, 24), // 192.31.196.0/24
    (0xC034_C100, 24), // 192.52.193.0/24
    (0xC058_6300, 24), // 192.88.99.0/24
    (0xC0A8_0000, 16), // 192.168.0.0/16
    (0xC0AF_3000, 24), // 192.175.48.0/24
    (0xC612_0000, 15), // 198.18.0.0/15
    (0xC633_6400, 24), // 198.51.100.0/24
    (0xCB00_7100, 24), // 203.0.113.0/24
    (0xE000_0000, 4),  // 224.0.0.0/4
    (0xF000_0000, 4),  // 240.0.0.0/4
];

/// `image_source.py` 53 `_V6_UNICAST`: `2000::/3`; everything else is
/// special: mapped, link- and site-local, NAT64...
const V6_UNICAST: (u128, u8) = (0x2000_0000_0000_0000_0000_0000_0000_0000, 3);

/// `image_source.py` 54-55 `_V6_NOT_PUBLIC`: IETF, docs, 6to4, AS112, docs.
const V6_NOT_PUBLIC: [(u128, u8); 5] = [
    (0x2001_0000_0000_0000_0000_0000_0000_0000, 23), // 2001::/23
    (0x2001_0DB8_0000_0000_0000_0000_0000_0000, 32), // 2001:db8::/32
    (0x2002_0000_0000_0000_0000_0000_0000_0000, 16), // 2002::/16
    (0x2620_004F_8000_0000_0000_0000_0000_0000, 48), // 2620:4f:8000::/48
    (0x3FFF_0000_0000_0000_0000_0000_0000_0000, 20), // 3fff::/20
];

/// An address on the public internet, by this module's own tables
/// (`image_source.py` 135-143 `is_public_address`). Not the runtime's
/// `is_global` and friends: their answers differ between releases.
#[must_use]
pub fn is_public_address(text: &str) -> bool {
    match text.parse::<IpAddr>() {
        Ok(ip) => ip_is_public(&ip),
        Err(_) => false,
    }
}

fn ip_is_public(ip: &IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let bits = u128::from(u32::from(*v4));
            !V4_NOT_PUBLIC
                .iter()
                .any(|&(net, prefix)| prefix_within(bits, u128::from(net), prefix, 32))
        }
        IpAddr::V6(v6) => {
            // The Python's `not ip.scope_id`: a Rust address carries no scope
            // (a `%zone` spelling fails to parse and answers `false` above).
            let bits = u128::from(*v6);
            prefix_within(bits, V6_UNICAST.0, V6_UNICAST.1, 128)
                && !V6_NOT_PUBLIC
                    .iter()
                    .any(|&(net, prefix)| prefix_within(bits, net, prefix, 128))
        }
    }
}

/// `ip in ip_network(n)` for the tables above: the high `prefix` bits equal.
fn prefix_within(bits: u128, net: u128, prefix: u8, width: u32) -> bool {
    if prefix == 0 {
        return true;
    }
    let shift = width - u32::from(prefix);
    (bits >> shift) == (net >> shift)
}

// ---------------------------------------------------------------- data: URLs

/// `image_source.py` 172-186 `_read_data`: the bytes of a `data:` URL. The
/// cap is checked before anything is decoded (`image_source.py` 181).
fn read_data(source: &str, kind: Kind) -> Result<Vec<u8>, ImageError> {
    read_data_at(source, kind, kind.max_bytes())
}

fn read_data_at(source: &str, kind: Kind, max: u64) -> Result<Vec<u8>, ImageError> {
    let bad = |message: &str| ImageError::Bad(message.to_string());
    // `image_source.py` 173-175: `partition(",")` - the first comma.
    let Some((head, payload)) = source.split_once(',') else {
        return Err(bad("a data: URL needs a comma before its payload"));
    };
    if !head.to_ascii_lowercase().contains(";base64") {
        return Err(bad("a data: URL must be base64"));
    }
    // `image_source.py` 178: line-wrapped base64 is common - the Python
    // translates its `_WS` set (47: space, tab, CR, LF, FF, VT) out.
    let payload: String = payload
        .chars()
        .filter(|c| !matches!(c, ' ' | '\t' | '\r' | '\n' | '\u{c}' | '\u{b}'))
        .collect();
    if payload.is_empty() {
        return Err(bad("a data: URL's payload is empty"));
    }
    // `image_source.py` 181: the cap is checked before anything is decoded,
    // on the character count (the Python's `len` of the str).
    let payload_len = u64::try_from(payload.chars().count()).unwrap_or(u64::MAX);
    if payload_len > max.div_ceil(3) * 4 {
        return Err(bad(&format!("the {} is larger than {} MiB", kind.noun, max >> 20)));
    }
    // `image_source.py` 183-186: `base64.b64decode(payload, validate=True)` -
    // the standard alphabet only, padding required.
    base64::engine::general_purpose::STANDARD
        .decode(payload.as_bytes())
        .map_err(|_| bad("a data: URL's payload is not valid base64"))
}

// ---------------------------------------------------------------- files

/// `image_source.py` 190-204 `file_url_path`, posix form: the path of a
/// `file:` URL. `file://localhost/...` reads as a local path; anything else
/// after `file://` is a host and a refusal, unless `relative` reads it as a
/// relative path. The `windows` drive forms are dropped with Windows (module
/// docs); `decode` answers the percent-decoded path, `false` the literal one.
///
/// # Errors
/// The Python's `ValueError` text (200: a `file:` URL may not name another
/// host).
fn file_url_path(source: &str, relative: bool, decode: bool) -> Result<String, String> {
    // `image_source.py` 193: `source[len("file:"):]` - the prefix check is
    // case-insensitive (`FILE://` reads too), so the slice is by length.
    let rest = &source["file:".len()..];
    let rest = if let Some(after) = rest.strip_prefix("//") {
        if after.get(..10).is_some_and(|p| p.eq_ignore_ascii_case("localhost/")) {
            &after[9..]
        } else if !after.starts_with('/') && !relative {
            return Err("a file: URL may not name another host".to_string());
        } else {
            after
        }
    } else {
        rest
    };
    Ok(if decode { percent_decode(rest) } else { rest.to_string() })
}

/// `urllib.parse.unquote` (used at `image_source.py` 201): `%XX` to its byte,
/// an invalid escape left literal, the result decoded as UTF-8 with
/// replacement - as the Python's `unquote` decodes with `errors="replace"`.
fn percent_decode(s: &str) -> String {
    let src = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(s.len());
    let mut i = 0;
    while i < src.len() {
        if src[i] == b'%' && i + 2 < src.len() {
            if let (Some(&h1), Some(&h2)) = (src.get(i + 1), src.get(i + 2)) {
                if let (Some(a), Some(b)) = (to_hex(h1), to_hex(h2)) {
                    out.push(a << 4 | b);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(src[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn to_hex(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// What reading an open or a regular file ran into, mapped to the client's
/// text by the caller (`image_source.py` 261-266, 319-324).
enum LocalErr {
    /// `FileNotFoundError` (261-262).
    NotFound,
    /// `OverflowError` past the cap (230-231, 236-237).
    Oversize,
    /// The opened file is not regular (`_read_handle` 227-228).
    NotRegular,
    /// Any other `OSError` (265-266).
    Os(std::io::Error),
}

fn classify(e: std::io::Error) -> LocalErr {
    if e.kind() == std::io::ErrorKind::NotFound {
        LocalErr::NotFound
    } else {
        LocalErr::Os(e)
    }
}

/// `image_source.py` 222-238 `_read_handle`: the bytes of an open regular
/// file, at most the cap. A file that grew, or that reports no size, is
/// caught by the `limit + 1` read (235).
fn read_handle(mut file: std::fs::File, limit: u64) -> Result<Vec<u8>, LocalErr> {
    use std::io::Read;
    let info = file.metadata().map_err(LocalErr::Os)?;
    if !info.is_file() {
        return Err(LocalErr::NotRegular);
    }
    if info.len() > limit {
        return Err(LocalErr::Oversize);
    }
    let mut data = Vec::new();
    file.by_ref()
        .take(limit + 1)
        .read_to_end(&mut data)
        .map_err(LocalErr::Os)?;
    if data.len() as u64 > limit {
        return Err(LocalErr::Oversize);
    }
    Ok(data)
}

/// `image_source.py` 247-266 `_read_local_file`: a local client's file, any
/// path. `max` is the kind's cap (a test injects a smaller one).
fn read_local_file(source: &str, allowed: &ImageSources, kind: Kind, max: u64) -> Result<Vec<u8>, ImageError> {
    let mut path = source.to_string();
    if source.get(..6).is_some_and(|p| p.eq_ignore_ascii_case("file:/")) {
        // `image_source.py` 249-254: percent-decoded, as a URL is; a client
        // that joined "file://" and a path means a `%` in a name literally -
        // the decoded path wins when it exists or the literal does not.
        if let Ok(decoded) = file_url_path(source, true, true) {
            let mut chosen = decoded;
            if source.contains('%') {
                if let Ok(literal) = file_url_path(source, true, false) {
                    if Path::new(&literal).exists() && !Path::new(&chosen).exists() {
                        chosen = literal;
                    }
                }
            }
            path = chosen;
        }
    }
    if path.is_empty() {
        return Err(ImageError::Bad(kind.usage.to_string()));
    }
    // `image_source.py` 258: stat before an open, which can have side
    // effects on a device.
    match std::fs::metadata(&path) {
        Ok(info) if info.is_file() => {}
        Ok(_) => {
            return Err(local_failed(
                allowed,
                &format!("the {} path is not a regular file", kind.noun),
                source,
                "",
            ));
        }
        Err(e) => return Err(stat_error(allowed, &e, source, kind)),
    }
    match open_regular(Path::new(&path), max) {
        Ok(data) => Ok(data),
        Err(LocalErr::Oversize) => Err(local_failed(
            allowed,
            &format!("the {} is larger than {} MiB", kind.noun, max >> 20),
            source,
            "",
        )),
        Err(LocalErr::NotFound) => Err(local_failed(
            allowed,
            &format!("the {} file does not exist", kind.noun),
            source,
            "",
        )),
        Err(LocalErr::NotRegular) => Err(local_failed(
            allowed,
            &format!("the {} file could not be read", kind.noun),
            source,
            "not a regular file",
        )),
        Err(LocalErr::Os(e)) => Err(local_failed(
            allowed,
            &format!("the {} file could not be read", kind.noun),
            source,
            &strerror(&e),
        )),
    }
}

fn stat_error(allowed: &ImageSources, e: &std::io::Error, source: &str, kind: Kind) -> ImageError {
    if e.kind() == std::io::ErrorKind::NotFound {
        local_failed(allowed, &format!("the {} file does not exist", kind.noun), source, "")
    } else {
        local_failed(
            allowed,
            &format!("the {} file could not be read", kind.noun),
            source,
            &strerror(e),
        )
    }
}

/// The `OSError`'s `strerror` (`image_source.py` 266): Rust's io `Display`
/// carries it before the ` (os error N)` suffix.
fn strerror(e: &std::io::Error) -> String {
    let s = e.to_string();
    match s.find(" (os error") {
        Some(i) => s[..i].to_string(),
        None => s,
    }
}

/// Open `path` for reading without blocking on a FIFO
/// (`image_source.py` 241-244 `_open_flags`: `O_RDONLY | O_NONBLOCK |
/// O_CLOEXEC`; `O_BINARY`/`O_NOINHERIT` are Windows-only) and read it
/// (`_read_handle`).
fn open_regular(path: &Path, limit: u64) -> Result<Vec<u8>, LocalErr> {
    use rustix::fs::{Mode, OFlags};
    let fd = rustix::fs::open(path, OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC, Mode::empty())
        .map_err(|e| classify(std::io::Error::from(e)))?;
    read_handle(std::fs::File::from(fd), limit)
}

/// `image_source.py` 269-271 `_within`: `path` is `root` or below it.
fn within(path: &Path, root: &Path) -> bool {
    let p = path.to_string_lossy();
    let r = root.to_string_lossy();
    p == r || p.starts_with(&format!("{}/", r.trim_end_matches('/')))
}

/// `image_source.py` 314's `os.path.realpath`, posix form.
///
/// `rust_differs`: Rust's `canonicalize` needs the path to exist and
/// resolves `..` through the filesystem, where the Python's `realpath`
/// cancels `.`/`..` lexically and resolves symlinks component by component.
/// The lexical pass first (a missing intermediate component, a trailing
/// slash on a file), then canonicalises. The one shape where the two
/// disagree is a `..` crossing a symlink: the Python resolves the link
/// first (the escape refuses), this pass cancels it lexically - and the
/// canonicalised result is checked against the allowed directories either
/// way, while the open itself stays TOCTOU-hardened ([`open_under`]), so no
/// file outside an allowed directory is ever opened.
fn realpath(path: &str) -> Option<PathBuf> {
    let mut out = if path.starts_with('/') {
        PathBuf::from("/")
    } else {
        PathBuf::new()
    };
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                out.pop();
            }
            part => out.push(part),
        }
    }
    std::fs::canonicalize(&out).ok()
}

/// `image_source.py` 274-299 `_open_under`, the dir-fd branch (Linux has
/// `openat`/`O_NOFOLLOW`/`O_DIRECTORY`/`O_PATH`; the no-dir-fd fallback at
/// 292-299 is Windows-only and dropped): open `real`, a path with no
/// symlinks below `root`, so that a component swapped for a symlink after
/// the check is refused. The intermediates go through `O_PATH | O_DIRECTORY`
/// fds (a directory that may be traversed but not listed is fine, 280-281)
/// with `O_NOFOLLOW`; the final component opens read-only with `O_NOFOLLOW`
/// (a swap of the last component refuses too). `root` itself opens with the
/// same `O_PATH | O_DIRECTORY` flags but WITHOUT `O_NOFOLLOW`, as Python 283
/// does: `root` is the operator-named `--image-dir`, and the symlink defense
/// is for the components BELOW it (each intermediate and the final one).
fn open_under(root: &Path, real: &Path) -> Result<std::fs::File, LocalErr> {
    use rustix::fs::{Mode, OFlags};
    let through = OFlags::PATH | OFlags::DIRECTORY | OFlags::CLOEXEC;
    let walk = through | OFlags::NOFOLLOW;
    let final_flags = OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC | OFlags::NOFOLLOW;
    let relative = real
        .strip_prefix(root)
        .map_err(|_| LocalErr::Os(std::io::Error::other("the path is not under the directory")))?;
    let parts: Vec<_> = relative.components().collect();
    if parts.is_empty() {
        return Err(LocalErr::Os(std::io::Error::other("the path is the directory itself")));
    }
    let last = parts.len() - 1;
    let mut at = rustix::fs::open(root, through, Mode::empty()).map_err(|e| classify(std::io::Error::from(e)))?;
    for part in &parts[..last] {
        at = rustix::fs::openat(&at, part.as_os_str(), walk, Mode::empty())
            .map_err(|e| classify(std::io::Error::from(e)))?;
    }
    let fd = rustix::fs::openat(&at, parts[last].as_os_str(), final_flags, Mode::empty())
        .map_err(|e| classify(std::io::Error::from(e)))?;
    Ok(std::fs::File::from(fd))
}

/// `image_source.py` 302-324 `_read_allowed_file`: a file a remote request
/// names - it must resolve under an `--image-dir`. Every refusal reads the
/// same, whether the file exists or not, and nothing outside the directories
/// is opened. `max` is the kind's cap (a test injects a smaller one).
fn read_allowed_file(source: &str, allowed: &ImageSources, kind: Kind, max: u64) -> Result<Vec<u8>, ImageError> {
    let what = if allowed.dirs.is_empty() {
        "so a file path needs --image-dir on the server"
    } else {
        "and the path is not a file under the directories allowed with --image-dir"
    };
    let refused = || refused(allowed, what, "kind=path");
    // `image_source.py` 308-309: with no directories allowed, nothing of the
    // file system is touched - not even resolved.
    if allowed.dirs.is_empty() {
        return Err(refused());
    }
    let path = if source.get(..6).is_some_and(|p| p.eq_ignore_ascii_case("file:/")) {
        match file_url_path(source, false, true) {
            Ok(p) => p,
            // `image_source.py` 311 + 321-324: a `file:` URL naming another
            // host is the uniform refusal, not its own text.
            Err(_) => return Err(refused()),
        }
    } else {
        source.to_string()
    };
    if path.contains('\0') || !path.starts_with('/') {
        return Err(refused());
    }
    let Some(real) = realpath(&path) else {
        return Err(refused());
    };
    let Some(root) = allowed.dirs.iter().find(|r| within(&real, r)) else {
        return Err(refused());
    };
    if real == *root {
        return Err(refused());
    }
    match open_under(root, &real).and_then(|file| read_handle(file, max)) {
        Ok(data) => Ok(data),
        Err(LocalErr::Oversize) => Err(failed(
            allowed,
            &format!("the {} is larger than {} MiB", kind.noun, max >> 20),
            "kind=path",
        )),
        // Every other failure - missing, not regular, not readable, a
        // swapped component - reads the same refusal (321-324).
        Err(_) => Err(refused()),
    }
}

// ---------------------------------------------------------------- URLs

/// `image_source.py` 46's `_UNSAFE_URL` (`[^\x21-\x7e]|\\`): anything but
/// printable ASCII, or a backslash anywhere.
fn unsafe_url(source: &str) -> bool {
    source.chars().any(|c| !('\u{21}'..='\u{7e}').contains(&c) || c == '\\')
}

/// The host of a URL, for the log: never its credentials, path or query
/// (`image_source.py` 163-168 `_url_host`), `''`-shaped for one that does not
/// parse.
fn url_host(source: &str) -> String {
    let Some((_, rest)) = source.split_once(':') else {
        return "''".to_string();
    };
    let Some(rest) = rest.strip_prefix("//") else {
        return "''".to_string();
    };
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let netloc = &rest[..end];
    let netloc = netloc.rsplit_once('@').map_or(netloc, |(_, host)| host);
    let host = if let Some(inner) = netloc.strip_prefix('[') {
        match inner.find(']') {
            Some(close) => &inner[..close],
            None => return "''".to_string(),
        }
    } else {
        netloc.split(':').next().unwrap_or("")
    };
    shown(&host.to_lowercase())
}

/// A URL as [`urlsplit`] would give it, for the checks and the fetch.
///
/// [`urlsplit`]: Python's `urllib.parse.urlsplit`, as the tests at
/// `serve/tests/test_image_sources.py` 779-818 pin it: the userinfo check
/// reads `parts.username is not None` (502), the port check is `int()` plus
/// the 0-65535 range (500-501), and a bracketed host that is not an IPv6
/// address fails at the split.
struct UrlParts {
    scheme: String,
    /// Canonicalised (an IP literal as its runtime writes it) and lowercased.
    host: String,
    /// As written; `None` for the scheme's default.
    port: Option<u16>,
    path: String,
    /// `""` or `"?..."`, as written.
    query: String,
}

fn parse_url(source: &str) -> Result<UrlParts, ()> {
    let (scheme_raw, rest) = source.split_once(':').ok_or(())?;
    let scheme = scheme_raw.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return Err(());
    }
    let rest = rest.strip_prefix("//").ok_or(())?;
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let netloc = &rest[..end];
    let tail = &rest[end..];
    // `image_source.py` 502: userinfo refuses - one `@` in the netloc is the
    // Python's `parts.username is not None`.
    if netloc.contains('@') {
        return Err(());
    }
    let (host, port_raw) = if let Some(inner) = netloc.strip_prefix('[') {
        let close = inner.find(']').ok_or(())?;
        let after = &inner[close + 1..];
        if !after.is_empty() && !after.starts_with(':') {
            return Err(());
        }
        // A bracketed host must be an IPv6 address: `[images.example]` fails
        // at the split, as the Python's urlsplit does (the tests at
        // `test_image_sources.py` 812-818).
        let host = inner[..close]
            .parse::<std::net::Ipv6Addr>()
            .map_err(|_| ())?
            .to_string();
        (host, after.strip_prefix(':').unwrap_or(""))
    } else {
        let (host_raw, port_raw) = match netloc.split_once(':') {
            Some((host, port)) => (host, port),
            None => (netloc, ""),
        };
        if host_raw.is_empty() {
            return Err(());
        }
        // `image_source.py` 499: `(parts.hostname or "").lower()` then
        // `_canonical_host` - an IP literal as Python's `ipaddress` writes it.
        let lowered = host_raw.to_lowercase();
        let host = lowered
            .parse::<IpAddr>()
            .map_or_else(|_| lowered.clone(), |ip| ip.to_string());
        (host, port_raw)
    };
    let port = if port_raw.is_empty() {
        None
    } else {
        // `image_source.py` 500-501: the port casts and range-checks. The
        // Python's `int()` would also take a sign or underscores; digits only
        // refuses those (a refused port is a refused URL either way).
        if !port_raw.bytes().all(|b| b.is_ascii_digit()) {
            return Err(());
        }
        let n: u64 = port_raw.parse().map_err(|_| ())?;
        if n == 0 {
            // `image_source.py` 505, 507: `port or default` - a written 0 is
            // the default.
            None
        } else if n > 65535 {
            return Err(());
        } else {
            // The range check above leaves the value inside u16's range.
            #[allow(clippy::cast_possible_truncation, reason = "0 < n <= 65535 checked above")]
            Some(n as u16)
        }
    };
    let (path_query, _) = match tail.find('#') {
        Some(i) => (&tail[..i], &tail[i..]),
        None => (tail, ""),
    };
    let (path, query) = match path_query.find('?') {
        Some(i) => (&path_query[..i], &path_query[i..]),
        None => (path_query, ""),
    };
    Ok(UrlParts {
        scheme,
        host,
        port,
        path: path.to_string(),
        query: query.to_string(),
    })
}

/// `image_source.py` 44's `_SCHEME` (`[a-z][a-z0-9+.-]+://`) as a prefix
/// match on the lowercased first 32 characters: two letters at least, so
/// `c://x` is a drive, not a scheme.
fn scheme_like(low: &str) -> bool {
    let bytes = low.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_lowercase() {
        return false;
    }
    let mut i = 1;
    while i < bytes.len()
        && (bytes[i].is_ascii_lowercase() || bytes[i].is_ascii_digit() || matches!(bytes[i], b'+' | b'.' | b'-'))
    {
        i += 1;
    }
    i > 1 && low[i..].starts_with("://")
}

/// The request URL on the wire: the checked host and the effective port, the
/// path and query as written, the fragment never (urllib does not send it).
fn fetch_url_of(parts: &UrlParts, effective_port: u16, default_port: u16) -> String {
    // An IPv6 literal goes back in brackets; a name stands as written.
    let host = if parts.host.contains(':') {
        format!("[{}]", parts.host)
    } else {
        parts.host.clone()
    };
    // `image_source.py` 507: the connection goes to the effective port; the
    // Host header drops a default one, as http.client and reqwest both do.
    let port = if effective_port == default_port {
        String::new()
    } else {
        format!(":{effective_port}")
    };
    let path = if parts.path.is_empty() {
        "/".to_string()
    } else {
        parts.path.clone()
    };
    format!("{}://{host}{port}{path}{}", parts.scheme, parts.query)
}

/// The deepest error reason, for the log's `reason=`: the Python reads
/// `getattr(e, "reason", None) or e` (`image_source.py` 412) - the innermost
/// cause, never the request's own URL.
fn err_reason(e: &(dyn std::error::Error + '_)) -> String {
    let mut deepest = e.to_string();
    let mut source = e.source();
    while let Some(s) = source {
        deepest = s.to_string();
        source = s.source();
    }
    deepest
}

/// A response body read to the cap, piece by piece
/// (`image_source.py` 383-396 `_read_response`: the Python reads 64 KiB at a
/// time and stops at the cap; a body cut short surfaces as the stream's own
/// error, its `IncompleteRead`). `Response::chunk` is reqwest's pull
/// equivalent of `read1` - no feature-gated stream needed.
enum BodyErr {
    Stream(reqwest::Error),
    Oversize,
}

async fn read_limited_body(response: &mut reqwest::Response, limit: u64) -> Result<Vec<u8>, BodyErr> {
    let mut parts = Vec::new();
    let mut total: u64 = 0;
    loop {
        let piece = match response.chunk().await {
            Ok(Some(piece)) => piece,
            Ok(None) => break,
            Err(e) => return Err(BodyErr::Stream(e)),
        };
        total += piece.len() as u64;
        if total > limit {
            return Err(BodyErr::Oversize);
        }
        parts.push(piece);
    }
    Ok(parts.concat())
}

/// `image_source.py` 398-413 `_read_local_url`: a URL a LOCAL request names -
/// any http(s) URL, redirects followed (its default), the same caps and the
/// same 60 s deadline from [`load_image`]'s bound.
///
/// The client is reqwest's default, which honours the ENVIRONMENT proxies
/// (`HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY`/`NO_PROXY`): hyper-util's matcher
/// reads those unconditionally, NOT behind reqwest's `system-proxy` feature -
/// that feature only adds the macOS/Windows platform proxy settings, which are
/// moot on Linux (what flowtilla serves) and off here anyway
/// (`default-features = false`). This matches the Python's `build_opener`,
/// which keeps its `ProxyHandler` and honours the same environment proxies
/// (`test_image_sources.py` 613-616). The REMOTE path (below) disables proxies
/// outright (`.no_proxy()`), as `image_source.py` 509 requires.
async fn read_local_url(source: &str, allowed: &ImageSources, kind: Kind, max: u64) -> Result<Vec<u8>, ImageError> {
    let could_not_read = |reason: &str| {
        local_failed(
            allowed,
            &format!("the {} URL could not be read", kind.noun),
            source,
            reason,
        )
    };
    let client = match reqwest::Client::builder().user_agent(USER_AGENT).build() {
        Ok(client) => client,
        Err(e) => return Err(could_not_read(&shown(&e.to_string()))),
    };
    let mut response = match client.get(source).send().await {
        Ok(response) => response,
        Err(e) => return Err(could_not_read(&shown(&err_reason(&e)))),
    };
    let status = response.status().as_u16();
    if !(200..300).contains(&status) {
        return Err(local_failed(
            allowed,
            &format!("the {} URL answered HTTP {status}", kind.noun),
            source,
            "",
        ));
    }
    match read_limited_body(&mut response, max).await {
        Ok(data) => Ok(data),
        Err(BodyErr::Oversize) => Err(local_failed(
            allowed,
            &format!("the {} is larger than {} MiB", kind.noun, max >> 20),
            source,
            "",
        )),
        Err(BodyErr::Stream(e)) => Err(could_not_read(&shown(&err_reason(&e)))),
    }
}

/// The checked addresses for a remote URL's host (`image_source.py`
/// 509-520): an IP literal is taken as written (`None` - the caller needs no
/// pinning); a name must resolve, each address once in the resolver's order
/// (`_resolve` 416-419), to public addresses only - one refusal, and neither
/// the answers nor the log leak them (517-520; the tests at
/// `test_image_sources.py` 836-847).
///
/// # Errors
/// The fetch failure with the resolver's reason, or the non-public refusal.
async fn pinned_addresses(
    allowed: &ImageSources,
    kind: &Kind,
    host: &str,
    port: u16,
) -> Result<Option<Vec<SocketAddr>>, ImageError> {
    if host.parse::<IpAddr>().is_ok() {
        return Ok(None);
    }
    let resolved = match tokio::net::lookup_host((host, port)).await {
        Ok(addresses) => addresses,
        Err(e) => {
            let mut log = format!(
                "the {} URL could not be fetched: peer={} host={}",
                kind.noun,
                shown(&allowed.peer),
                shown(host)
            );
            let _ = write!(log, " reason={}", shown(&err_reason(&e)));
            return Err(ImageError::Refused(ImageRefused {
                message: format!("the {} URL could not be fetched", kind.noun),
                log_line: log,
            }));
        }
    };
    let mut addresses: Vec<SocketAddr> = Vec::new();
    for address in resolved {
        if !addresses.contains(&address) {
            addresses.push(address);
        }
    }
    if addresses.is_empty() || !addresses.iter().all(|a| ip_is_public(&a.ip())) {
        return Err(ImageError::Refused(ImageRefused {
            message: format!(
                "{POLICY}: the allowed host {} resolves to a non-public address; name the address itself in --image-url-host to allow it. {DATA_WORKS}",
                shown(host)
            ),
            log_line: format!(
                "{POLICY}: peer={} host={} non-public",
                shown(&allowed.peer),
                shown(host)
            ),
        }));
    }
    Ok(Some(addresses))
}

/// `image_source.py` 489-541 `_read_allowed_url`: a URL a REMOTE request
/// names - exactly an allowed host and port. A name must resolve to public
/// addresses only, and the connection goes to those; an IP literal the
/// operator named is taken as written. No proxy, no redirect.
async fn read_allowed_url(source: &str, allowed: &ImageSources, kind: Kind, max: u64) -> Result<Vec<u8>, ImageError> {
    let what = if allowed.url_hosts.is_empty() {
        "so an http(s) URL needs --image-url-host HOST on the server"
    } else {
        "and the URL's host and port are not among those allowed with --image-url-host"
    };
    let refused = refused(allowed, what, &format!("kind=url host={}", url_host(source)));
    if unsafe_url(source) {
        return Err(refused);
    }
    let Ok(parts) = parse_url(source) else {
        return Err(refused);
    };
    let default_port = if parts.scheme == "https" { 443 } else { 80 };
    let effective_port = parts.port.unwrap_or(default_port);
    // `image_source.py` 504-506: an exact host and port match; a bare entry
    // means the scheme's default ports.
    if !allowed
        .url_hosts
        .iter()
        .any(|(host, port)| *host == parts.host && port.unwrap_or(default_port) == effective_port)
    {
        return Err(refused);
    }
    let fetch_failed = |reason: Option<&str>| -> ImageError {
        let mut log = format!(
            "the {} URL could not be fetched: peer={} host={}",
            kind.noun,
            shown(&allowed.peer),
            shown(&parts.host)
        );
        if let Some(reason) = reason {
            let _ = write!(log, " reason={}", shown(reason));
        }
        ImageError::Refused(ImageRefused {
            message: format!("the {} URL could not be fetched", kind.noun),
            log_line: log,
        })
    };
    // `image_source.py` 509-520: DNS pinning. An IP literal the operator
    // named is taken as written - no lookup, no public check.
    let addresses = pinned_addresses(allowed, &kind, &parts.host, effective_port).await?;
    let mut builder = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .user_agent(USER_AGENT);
    // reqwest keeps the Host header, the SNI name and the certificate check
    // on the original host while connecting to the checked addresses - the
    // documented `resolve_to_addrs` behaviour, mirroring the Python's
    // `_PinnedConnection` (`image_source.py` 439-467). Coverage honesty: the
    // hermetic tests are plain HTTP over loopback, so they exercise the
    // pinning REFUSAL (a name resolving to a non-public address, an
    // unresolvable name) and a literal-IP fetch, but NOT a successful pin to a
    // public TLS host - that needs a reachable host and is not covered offline.
    if let Some(addresses) = &addresses {
        builder = builder.resolve_to_addrs(&parts.host, addresses);
    }
    let fetch_url = fetch_url_of(&parts, effective_port, default_port);
    let client = match builder.build() {
        Ok(client) => client,
        Err(e) => return Err(fetch_failed(Some(&e.to_string()))),
    };
    let mut response = match client.get(&fetch_url).send().await {
        Ok(response) => response,
        Err(e) => return Err(fetch_failed(Some(&err_reason(&e)))),
    };
    let status = response.status().as_u16();
    if (300..400).contains(&status) {
        // `image_source.py` 531-537: with no redirect handler, every 3xx
        // lands here; the Location is never revealed.
        return Err(ImageError::Refused(ImageRefused {
            message: format!(
                "{POLICY}: the {} URL redirected, and redirects are not followed for this client; name the final URL's host with --image-url-host on the server. {DATA_WORKS}",
                kind.noun
            ),
            log_line: format!(
                "{POLICY}: peer={} redirect={status} host={}",
                shown(&allowed.peer),
                shown(&parts.host)
            ),
        }));
    }
    if !(200..300).contains(&status) {
        return Err(failed(
            allowed,
            &format!("the {} URL answered HTTP {status}", kind.noun),
            &format!("host={}", shown(&parts.host)),
        ));
    }
    match read_limited_body(&mut response, max).await {
        Ok(data) => Ok(data),
        Err(BodyErr::Oversize) => Err(failed(
            allowed,
            &format!("the {} is larger than {} MiB", kind.noun, max >> 20),
            &format!("host={}", shown(&parts.host)),
        )),
        Err(BodyErr::Stream(e)) => Err(fetch_failed(Some(&err_reason(&e)))),
    }
}

// ---------------------------------------------------------------- the one entry

/// `image_source.py` 545-570 `_bounded`: the read with a deadline, whatever
/// blocks it. On the deadline the source is refused and the stalled work is
/// left to the system (the Python's daemon thread stays until it gives up; a
/// `spawn_blocking` worker or a cancelled lookup stays until it finishes).
async fn bounded<F>(
    read: F,
    allowed: &ImageSources,
    source: &str,
    kind: Kind,
    read_s: Duration,
) -> Result<Vec<u8>, ImageError>
where
    F: Future<Output = Result<Vec<u8>, ImageError>>,
{
    if let Ok(result) = tokio::time::timeout(read_s, read).await {
        result
    } else {
        let message = format!(
            "the {} source did not answer within {:.0} s",
            kind.noun,
            read_s.as_secs_f64()
        );
        let client_message = if allowed.local {
            format!("{message}: {}", shown(source))
        } else {
            message.clone()
        };
        Err(ImageError::Refused(ImageRefused {
            message: client_message,
            log_line: format!("{message}: peer={}", shown(&allowed.peer)),
        }))
    }
}

/// One request image's (or, with [`VIDEO`], video's) bytes, under the policy
/// (`image_source.py` 573-589 `load_image`). The policy is slice 1's
/// [`ImageSources`]; its default is the remote one with nothing allowed, so a
/// caller that passes no policy reads no file and fetches no URL.
///
/// The dispatch reads the source's first 32 characters, lowercased, exactly
/// as the Python does: `data:` -> the base64 read (no deadline: it is pure
/// work); `http://`/`https://` -> the local or remote URL fetch under the
/// deadline; another scheme -> the usage refusal; anything else -> the local
/// or allowed file read under the deadline.
///
/// # Errors
/// [`ImageError::Bad`] for the Python's bare `ValueError`s (the usage line,
/// the data: URL's defects) and [`ImageError::Refused`] for every policy
/// refusal and fetch failure, the log line carrying the peer and at most the
/// host - never the source's query, credentials or path.
pub async fn load_image(source: &str, allowed: &ImageSources, kind: Kind) -> Result<Vec<u8>, ImageError> {
    load_image_at(source, allowed, kind, IMAGE_READ_S).await
}

/// [`load_image`] with an injectable deadline (the Python's tests shrink
/// `IMAGE_READ_S`; so do these).
async fn load_image_at(
    source: &str,
    allowed: &ImageSources,
    kind: Kind,
    read_s: Duration,
) -> Result<Vec<u8>, ImageError> {
    if source.is_empty() {
        return Err(ImageError::Bad(kind.usage.to_string()));
    }
    let low: String = source.chars().take(32).flat_map(char::to_lowercase).collect();
    if low.starts_with("data:") {
        return read_data(source, kind);
    }
    if low.starts_with("http://") || low.starts_with("https://") {
        // The two fetches are different futures; each takes the bound.
        return if allowed.local {
            bounded(
                read_local_url(source, allowed, kind, kind.max_bytes()),
                allowed,
                source,
                kind,
                read_s,
            )
            .await
        } else {
            bounded(
                read_allowed_url(source, allowed, kind, kind.max_bytes()),
                allowed,
                source,
                kind,
                read_s,
            )
            .await
        };
    }
    if scheme_like(&low) && !low.starts_with("file://") {
        return Err(ImageError::Bad(kind.usage.to_string()));
    }
    let (owned_source, owned_allowed) = (source.to_string(), allowed.clone());
    let worker = if allowed.local {
        tokio::task::spawn_blocking(move || read_local_file(&owned_source, &owned_allowed, kind, kind.max_bytes()))
    } else {
        tokio::task::spawn_blocking(move || read_allowed_file(&owned_source, &owned_allowed, kind, kind.max_bytes()))
    };
    let read = async move {
        match worker.await {
            Ok(result) => result,
            // A panic in the read worker: the Python re-raises the exception
            // on the request's thread; the read functions carry no panic path
            // (no unwrap/expect in this crate), so a JoinError reports a
            // failed read.
            Err(_) => Err(ImageError::Bad(format!("the {} file could not be read", kind.noun))),
        }
    };
    bounded(read, allowed, source, kind, read_s).await
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::doc_markdown)]

    use super::*;
    use crate::media::Why;
    use std::os::unix::fs::PermissionsExt;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::mpsc::UnboundedReceiver;

    const PNG: &[u8] = b"\x89PNG\r\n\x1a\npixels";

    fn data_url() -> String {
        format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(PNG)
        )
    }

    /// A local request (`image_source.py` 40: `LOCAL`).
    fn local() -> ImageSources {
        ImageSources {
            local: true,
            why: None,
            peer: "127.0.0.1:5555".to_string(),
            ..ImageSources::default()
        }
    }

    /// A remote request with the operator's allowance (`test_image_sources.py`
    /// 730-732 `remote`).
    fn remote(hosts: &[(&str, Option<u16>)], dirs: &[&Path]) -> ImageSources {
        ImageSources {
            url_hosts: hosts.iter().map(|(h, p)| ((*h).to_string(), *p)).collect(),
            dirs: dirs.iter().map(|d| d.to_path_buf()).collect(),
            why: Some(Why::Peer),
            peer: "203.0.113.9".to_string(),
            ..ImageSources::default()
        }
    }

    fn remote_empty() -> ImageSources {
        remote(&[], &[])
    }

    /// A unique scratch directory under the system temp dir (never a literal
    /// path in a repo file).
    fn scratch(tag: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU32, Ordering};
        static SEQ: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "flowtilla-mv1b-{}-{}-{}",
            tag,
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn message_of(result: &Result<Vec<u8>, ImageError>) -> String {
        match result {
            Ok(_) => panic!("expected a refusal, read bytes"),
            Err(e) => e.message().to_string(),
        }
    }

    /// `os.mkfifo` for the non-regular-file tests (rustix exposes `mkfifoat`).
    fn mkfifo(path: &Path) {
        use rustix::fs::{Mode, OFlags};
        let dir = rustix::fs::open(
            path.parent().unwrap(),
            OFlags::PATH | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .unwrap();
        rustix::fs::mkfifoat(&dir, path.file_name().unwrap(), Mode::from_bits_retain(0o777)).unwrap();
    }

    // ------------------------------------------------------------ shown / Kind

    /// `image_source.py` 96-98: ASCII-escape, 200-character cut, one line.
    #[test]
    fn shown_escapes_and_cuts() {
        assert_eq!(shown("plain"), "'plain'");
        assert_eq!(
            shown("a\nb\rc\td\x1b[31m\u{2028}é"),
            "'a\\nb\\rc\\td\\x1b[31m\\u2028\\xe9'"
        );
        // the quote rule: double quotes when the text holds a single and no double
        assert_eq!(shown("it's"), "\"it's\"");
        assert_eq!(shown("both ' and \" mixed"), "'both \\' and \" mixed'");
        // 200 characters, cut before the escaping
        let long = "x".repeat(300);
        assert_eq!(shown(&long).chars().count(), 2 + 200);
    }

    /// `image_source.py` 30-36, 60-73: the constants and the two kinds.
    #[test]
    fn kinds_and_constants() {
        assert_eq!(IMAGE.noun, "image");
        assert_eq!(IMAGE.cap, "IMAGE_MAX_BYTES");
        assert_eq!(
            IMAGE.usage,
            "an image must be a data: URL, an http(s) URL or a local file path"
        );
        assert_eq!(IMAGE.max_bytes(), 32 << 20);
        assert_eq!(VIDEO.noun, "video");
        assert_eq!(VIDEO.cap, "VIDEO_MAX_BYTES");
        assert_eq!(
            VIDEO.usage,
            "a video must be a data: URL, an http(s) URL or a local file path"
        );
        assert_eq!(VIDEO.max_bytes(), 1 << 30);
        assert_eq!(IMAGE_REQUEST_BYTES, 1 << 30);
        assert_eq!(VIDEO_REQUEST_BYTES, 1 << 30);
        assert_eq!(USER_AGENT, "local-server");
    }

    // ------------------------------------------------------------ data: URLs

    /// `test_image_sources.py` 1398-1405 `test_accepted_from_any_policy`.
    #[tokio::test]
    async fn data_urls_accepted() {
        let b64 = base64::engine::general_purpose::STANDARD.encode(PNG);
        let wrapped: String = b64
            .as_bytes()
            .chunks(4)
            .map(|c| String::from_utf8(c.to_vec()).unwrap())
            .collect::<Vec<_>>()
            .join("\r\n");
        let sources = [
            data_url(),
            format!("DATA:image/png;BASE64,{b64}"),
            format!("data:;base64,{b64}"),
            format!("data:image/png;base64,{wrapped}"),
            format!("data:image/png;charset=x;base64, {b64}"),
        ];
        for source in &sources {
            // any policy: the data: read needs no allowance
            for allowed in [ImageSources::default(), local()] {
                let data = load_image(source, &allowed, IMAGE).await.unwrap();
                assert_eq!(data, PNG, "{source}");
            }
        }
    }

    /// `test_image_sources.py` 1407-1414 `test_invalid`: the exact texts.
    #[test]
    fn data_urls_invalid() {
        let cases = [
            ("data:", "comma"),
            ("data:image/png;base64", "comma"),
            ("data:image/png;base64,", "empty"),
            ("data:image/png,AAAA", "must be base64"),
            ("data:,hello", "must be base64"),
            ("data:;base64,@@@@", "not valid base64"),
            ("data:;base64,AAA", "not valid base64"),
            ("data:;base64,A", "not valid base64"),
            ("data:;base64,caf\u{e9}", "not valid base64"),
            ("data:;base64,a-_b", "not valid base64"),
            ("data:;base64,%41%41", "not valid base64"),
        ];
        for (source, text) in cases {
            let err = read_data(source, IMAGE).unwrap_err();
            assert!(err.message().contains(text), "{source}: {}", err.message());
        }
    }

    /// `test_image_sources.py` 1416-1426: the cap is checked before anything
    /// is decoded, and the cap itself is exact.
    #[test]
    fn data_urls_cap() {
        let huge = "A".repeat(((32usize << 20) + 2).div_ceil(3) * 4 + 4);
        let err = read_data(&format!("data:;base64,{huge}"), IMAGE).unwrap_err();
        assert!(err.message().contains("larger than 32 MiB"), "{}", err.message());
        let six = base64::engine::general_purpose::STANDARD.encode(b"123456");
        assert_eq!(
            read_data_at(&format!("data:;base64,{six}"), IMAGE, 6).unwrap(),
            b"123456"
        );
        let seven = base64::engine::general_purpose::STANDARD.encode(b"1234567");
        let err = read_data_at(&format!("data:;base64,{seven}"), IMAGE, 6).unwrap_err();
        assert!(err.message().contains("larger than"), "{}", err.message());
        // the video kind says "video" and its own cap: the cap counts the
        // base64 characters (`image_source.py` 181), so a 0 cap refuses
        let err = read_data_at("data:;base64,QUJD", VIDEO, 0).unwrap_err();
        assert!(
            err.message().contains("the video is larger than 0 MiB"),
            "{}",
            err.message()
        );
    }

    // ------------------------------------------------------------ local files

    /// `test_image_sources.py` 1204-1219 `test_special_files`: a FIFO, a
    /// directory - none hangs, all refuse.
    #[tokio::test]
    async fn local_special_files() {
        let dir = scratch("special");
        let fifo = dir.join("fifo");
        mkfifo(&fifo);
        for path in [fifo.clone(), dir.clone()] {
            let err = load_image(path.to_str().unwrap(), &local(), IMAGE).await.unwrap_err();
            assert!(err.message().contains("not a regular file"), "{}", err.message());
            assert!(err.log_line().unwrap().contains("peer='127.0.0.1:5555'"));
            assert!(!err.log_line().unwrap().contains("fifo"), "the log names no path");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `test_image_sources.py` 563-570, 618-622, 639-653: the local client's
    /// reads and specific errors.
    #[tokio::test]
    async fn local_client_reads_and_errors() {
        let dir = scratch("local");
        let image = dir.join("a b.png");
        std::fs::write(&image, PNG).unwrap();
        // any path, app-data and temp shapes alike
        let sub = dir.join(".local/share/harness/images");
        std::fs::create_dir_all(&sub).unwrap();
        let nested = sub.join("shot.png");
        std::fs::write(&nested, b"PNG+nested").unwrap();
        assert_eq!(
            load_image(nested.to_str().unwrap(), &local(), IMAGE).await.unwrap(),
            b"PNG+nested"
        );
        // specific errors: missing names the source, the log does not
        let missing = dir.join("missing.png");
        let err = load_image(missing.to_str().unwrap(), &local(), IMAGE)
            .await
            .unwrap_err();
        assert!(err.message().contains("does not exist"), "{}", err.message());
        assert!(err.message().contains("missing.png"), "{}", err.message());
        assert!(!err.message().contains(POLICY), "{}", err.message());
        assert!(!err.log_line().unwrap().contains("missing.png"));
        // a directory: "not a regular file"
        let err = load_image(dir.to_str().unwrap(), &local(), IMAGE).await.unwrap_err();
        assert!(err.message().contains("not a regular file"), "{}", err.message());
        // the oversize cap (injected: a 32 MiB file would slow the suite)
        let big = dir.join("big.png");
        std::fs::write(&big, vec![0u8; 9]).unwrap();
        let err = read_local_file(big.to_str().unwrap(), &local(), IMAGE, 8).unwrap_err();
        assert!(err.message().contains("larger than 0 MiB"), "{}", err.message());
        assert!(!err.message().contains(POLICY));
        // empty source and other schemes: the usage line
        for source in ["", "ftp://127.0.0.1/a.png", "gopher://127.0.0.1/a.png"] {
            for allowed in [local(), remote_empty()] {
                let err = load_image(source, &allowed, IMAGE).await.unwrap_err();
                assert!(
                    err.message().starts_with("an image must be"),
                    "{source}: {}",
                    err.message()
                );
            }
        }
        // `jar:file:///...` is not a scheme (no `://` after two letters): it
        // reads as a path, as the Python's `_SCHEME` does (44)
        for allowed in [local(), remote_empty()] {
            let err = load_image("jar:file:///etc/passwd!/a", &allowed, IMAGE)
                .await
                .unwrap_err();
            assert!(!err.message().starts_with("an image must be"), "{}", err.message());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `test_image_sources.py` 571-604: the `file:` URL forms for a local
    /// client, percent-decoded as a URL is.
    #[tokio::test]
    async fn local_file_url_forms() {
        let dir = scratch("fileurl");
        let image = dir.join("a b.png");
        std::fs::write(&image, PNG).unwrap();
        let forms = [
            format!("file:{}", image.to_str().unwrap()),
            format!("file://{}", image.to_str().unwrap()),
            format!("file://localhost{}", image.to_str().unwrap()),
            format!("FILE://{}", image.to_str().unwrap()),
            format!("file:{}/a%20b.png", dir.to_str().unwrap()),
        ];
        for source in forms {
            assert_eq!(load_image(&source, &local(), IMAGE).await.unwrap(), PNG, "{source}");
        }
        // percent cases: decoded when that names a file, else literal
        for (name, content) in [
            ("100%.png", "pct"),
            ("a%20c.png", "dec"),
            ("b d.png", "space"),
            ("p%41q.png", "hex"),
        ] {
            let f = dir.join(name);
            std::fs::write(&f, content).unwrap();
            let source = format!("file:{}/{}", dir.to_str().unwrap(), percent_escape(name));
            assert_eq!(
                load_image(&source, &local(), IMAGE).await.unwrap(),
                content.as_bytes(),
                "{name}"
            );
        }
        // both spellings exist: the decoded one wins
        std::fs::write(dir.join("both%20.png"), "literal").unwrap();
        std::fs::write(dir.join("both .png"), "decoded").unwrap();
        let source = format!("file://{}/both%20.png", dir.to_str().unwrap());
        assert_eq!(load_image(&source, &local(), IMAGE).await.unwrap(), b"decoded");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn percent_escape(name: &str) -> String {
        let mut out = String::new();
        for c in name.chars() {
            if c == ' ' {
                out.push_str("%20");
            } else {
                out.push(c);
            }
        }
        out
    }

    /// `test_image_sources.py` 606-611: a percent is decoded only for a
    /// remote client's allowed-dir read.
    #[tokio::test]
    async fn percent_decoded_only_for_remote() {
        let dir = scratch("pct-remote");
        std::fs::write(dir.join("a%20c.png"), PNG).unwrap();
        let allowed = remote(&[], &[&dir]);
        let source = format!("file://{}/a%20c.png", dir.to_str().unwrap());
        assert!(message_of(&load_image(&source, &allowed, IMAGE).await).contains(POLICY));
        let source = format!("file://{}/a%2520c.png", dir.to_str().unwrap());
        assert_eq!(load_image(&source, &allowed, IMAGE).await.unwrap(), PNG);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `test_image_sources.py` 1552-1557 `DriveLikeSources`: `c://x` is a
    /// path, not a scheme.
    #[tokio::test]
    async fn drive_like_sources() {
        let err = load_image("c://windows/win.ini", &remote_empty(), IMAGE)
            .await
            .unwrap_err();
        assert!(err.message().contains("--image-dir"), "{}", err.message());
        let err = load_image("c://no/such/file.png", &local(), IMAGE).await.unwrap_err();
        assert!(
            err.message().contains("does not exist") || err.message().contains("could not be read"),
            "{}",
            err.message()
        );
        // `HTTPS+x://` is a scheme (two letters at least, `+` in the class)
        let err = load_image("HTTPS+x://images.example/", &local(), IMAGE)
            .await
            .unwrap_err();
        assert!(err.message().starts_with("an image must be"), "{}", err.message());
    }

    // ------------------------------------------------------------ allowed dirs

    struct Dirs {
        base: PathBuf,
        root: PathBuf,
        outside: PathBuf,
    }

    impl Dirs {
        fn new(tag: &str) -> Dirs {
            let base = scratch(tag);
            let root = base.join("allowed");
            let outside = base.join("outside");
            std::fs::create_dir_all(&root).unwrap();
            std::fs::create_dir_all(&outside).unwrap();
            std::fs::write(root.join("a.png"), PNG).unwrap();
            std::fs::write(outside.join("secret"), b"TOP-SECRET").unwrap();
            Dirs { base, root, outside }
        }
        fn allowed(&self) -> ImageSources {
            remote(&[], &[&self.root])
        }
    }

    impl Drop for Dirs {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.base);
        }
    }

    /// `test_image_sources.py` 1023-1027 `test_inside`, 1028-1040: the
    /// spellings of an allowed file.
    #[tokio::test]
    async fn allowed_dir_inside() {
        let dirs = Dirs::new("inside");
        let allowed = dirs.allowed();
        let a = dirs.root.join("a.png");
        for source in [
            a.to_str().unwrap().to_string(),
            format!("file://{}", a.to_str().unwrap()),
            format!("{}/./a.png", dirs.root.to_str().unwrap()),
            format!("{}/sub/../a.png", dirs.root.to_str().unwrap()),
        ] {
            assert_eq!(load_image(&source, &allowed, IMAGE).await.unwrap(), PNG, "{source}");
        }
        // a symlink inside that stays inside
        std::os::unix::fs::symlink(dirs.root.join("a.png"), dirs.root.join("link.png")).unwrap();
        std::fs::create_dir(dirs.root.join("d")).unwrap();
        std::os::unix::fs::symlink("../a.png", dirs.root.join("d").join("up.png")).unwrap();
        assert_eq!(
            load_image(dirs.root.join("link.png").to_str().unwrap(), &allowed, IMAGE)
                .await
                .unwrap(),
            PNG
        );
        assert_eq!(
            load_image(dirs.root.join("d/up.png").to_str().unwrap(), &allowed, IMAGE)
                .await
                .unwrap(),
            PNG
        );
        // an allowed dir reached through a symlink: the operator's entry
        // realpaths (as `image_sources_of` does), so the allowed directory is
        // the real one, and both spellings read
        let alias = dirs.base.join("alias");
        std::os::unix::fs::symlink(&dirs.root, &alias).unwrap();
        let aliased = remote(&[], &[&dirs.root]);
        assert_eq!(
            load_image(alias.join("a.png").to_str().unwrap(), &aliased, IMAGE)
                .await
                .unwrap(),
            PNG
        );
        assert_eq!(load_image(a.to_str().unwrap(), &aliased, IMAGE).await.unwrap(), PNG);
    }

    /// `test_image_sources.py` 1042-1059 `test_escapes_and_their_text_is_one`:
    /// every escape reads the same refusal, and the text leaks nothing.
    #[tokio::test]
    async fn allowed_dir_escapes_are_one_text() {
        let dirs = Dirs::new("escapes");
        std::os::unix::fs::symlink(dirs.outside.join("secret"), dirs.root.join("link")).unwrap();
        std::os::unix::fs::symlink(&dirs.outside, dirs.root.join("dirlink")).unwrap();
        std::os::unix::fs::symlink(dirs.base.join("nothing"), dirs.root.join("dangling")).unwrap();
        std::fs::create_dir(dirs.base.join("allowed-sibling")).unwrap();
        std::fs::write(dirs.base.join("allowed-sibling/a.png"), PNG).unwrap();
        let allowed = dirs.allowed();
        let forms = [
            dirs.outside.join("secret").to_str().unwrap().to_string(),
            format!("{}/../outside/secret", dirs.root.to_str().unwrap()),
            format!("{}/link", dirs.root.to_str().unwrap()),
            format!("{}/dirlink/secret", dirs.root.to_str().unwrap()),
            format!("{}/dangling", dirs.root.to_str().unwrap()),
            format!("{}/missing.png", dirs.root.to_str().unwrap()),
            dirs.root.to_str().unwrap().to_string(),
            format!("file://{}", dirs.outside.join("secret").to_str().unwrap()),
            format!("file://{}/%2e%2e/outside/secret", dirs.root.to_str().unwrap()),
            format!("file://other-host{}", dirs.root.to_str().unwrap()),
            "relative.png".to_string(),
            "a.png".to_string(),
            "../a.png".to_string(),
            "//host/share/a.png".to_string(),
            format!("{}-sibling/a.png", dirs.root.to_str().unwrap()),
            format!("{}/a.png\u{0}.txt", dirs.root.to_str().unwrap()),
            "/etc/passwd".to_string(),
            "/does/not/exist".to_string(),
            "\\\\host\\share\\a.png".to_string(),
            "C:\\Windows\\win.ini".to_string(),
        ];
        let mut texts = std::collections::BTreeSet::new();
        for source in &forms {
            let err = load_image(source, &allowed, IMAGE).await.unwrap_err();
            assert!(err.message().contains(POLICY), "{source}");
            texts.insert(err.message().to_string());
        }
        assert_eq!(texts.len(), 1, "{texts:?}");
        let text = texts.into_iter().next().unwrap();
        assert!(text.contains("--image-dir"), "{text}");
        for leak in [dirs.root.to_str().unwrap(), "secret", "exist", "TOP"] {
            assert!(!text.contains(leak), "{leak} in {text}");
        }
    }

    /// `test_image_sources.py` 1061-1065, 1669-1696: with nothing allowed the
    /// refusal names the flag; with something allowed it says "not under" /
    /// "not among" and never repeats the allowance.
    #[tokio::test]
    async fn refusal_texts_name_the_flag() {
        let dirs = Dirs::new("texts");
        // nothing allowed
        let err = load_image(dirs.root.join("a.png").to_str().unwrap(), &remote_empty(), IMAGE)
            .await
            .unwrap_err();
        assert!(
            err.message().contains("a file path needs --image-dir on the server"),
            "{}",
            err.message()
        );
        let err = load_image("https://other.example/a.png", &remote_empty(), IMAGE)
            .await
            .unwrap_err();
        assert!(
            err.message().contains("needs --image-url-host HOST on the server"),
            "{}",
            err.message()
        );
        // dirs set: the answer does not ask to set one, nor name the directory
        let allowed = dirs.allowed();
        let elsewhere = dirs.base.join("elsewhere");
        std::fs::create_dir(&elsewhere).unwrap();
        std::fs::write(elsewhere.join("real.png"), PNG).unwrap();
        let a = load_image(elsewhere.join("real.png").to_str().unwrap(), &allowed, IMAGE)
            .await
            .unwrap_err();
        assert!(
            a.message()
                .contains("not a file under the directories allowed with --image-dir"),
            "{}",
            a.message()
        );
        assert!(!a.message().contains("needs --image-dir"));
        assert!(!a.message().contains(dirs.root.to_str().unwrap()));
        // exists or not, inside or not: the same reply
        assert_eq!(
            a.message(),
            load_image(elsewhere.join("missing.png").to_str().unwrap(), &allowed, IMAGE)
                .await
                .unwrap_err()
                .message()
        );
        assert_eq!(
            a.message(),
            load_image(dirs.root.join("missing.png").to_str().unwrap(), &allowed, IMAGE)
                .await
                .unwrap_err()
                .message()
        );
        // hosts set: the same shape
        let hosts = remote(&[("images.example", None)], &[]);
        let a = load_image("https://other.example/a.png", &hosts, IMAGE)
            .await
            .unwrap_err();
        assert!(
            a.message().contains("not among those allowed with --image-url-host"),
            "{}",
            a.message()
        );
        assert!(!a.message().contains("needs --image-url-host"));
        assert!(!a.message().contains("images.example"));
        assert_eq!(
            a.message(),
            load_image("http://10.1.2.3:8000/x.png", &hosts, IMAGE)
                .await
                .unwrap_err()
                .message()
        );
    }

    /// `test_image_sources.py` 1095-1110, 1181-1189: an unreadable file reads
    /// like a missing one; an oversize file inside the directory is told.
    #[tokio::test]
    async fn allowed_dir_odd_files() {
        let dirs = Dirs::new("odd");
        let allowed = dirs.allowed();
        // oversize inside the directory: told, not refused by policy
        let big = dirs.root.join("big.png");
        std::fs::write(&big, vec![0u8; 9]).unwrap();
        let err = read_allowed_file(big.to_str().unwrap(), &allowed, IMAGE, 8).unwrap_err();
        assert!(err.message().contains("larger than"), "{}", err.message());
        assert!(!err.message().contains(POLICY));
        // a FIFO under the directory refuses without hanging
        let fifo = dirs.root.join("fifo");
        mkfifo(&fifo);
        let err = load_image(fifo.to_str().unwrap(), &allowed, IMAGE).await.unwrap_err();
        assert!(err.message().contains(POLICY));
        // an unreadable file reads like a missing one (root reads everything:
        // then the read succeeds and there is nothing to check)
        let noperm = dirs.root.join("noperm.png");
        std::fs::write(&noperm, PNG).unwrap();
        std::fs::set_permissions(&noperm, std::fs::Permissions::from_mode(0o0)).unwrap();
        match load_image(noperm.to_str().unwrap(), &allowed, IMAGE).await {
            Ok(_) => {} // running as root: everything is readable
            Err(e) => {
                let missing = load_image(dirs.root.join("missing.png").to_str().unwrap(), &allowed, IMAGE)
                    .await
                    .unwrap_err();
                assert_eq!(e.message(), missing.message());
            }
        }
        std::fs::set_permissions(&noperm, std::fs::Permissions::from_mode(0o644)).unwrap();
    }

    /// `test_image_sources.py` 1080-1093: a traverse-only directory still
    /// reads (the dir-fd walk needs no read permission on it).
    #[tokio::test]
    async fn allowed_dir_traverse_only() {
        let dirs = Dirs::new("traverse");
        let locked = dirs.root.join("locked");
        std::fs::create_dir(&locked).unwrap();
        std::fs::write(locked.join("a.png"), PNG).unwrap();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o111)).unwrap();
        let allowed = dirs.allowed();
        assert_eq!(
            load_image(locked.join("a.png").to_str().unwrap(), &allowed, IMAGE)
                .await
                .unwrap(),
            PNG
        );
        std::fs::set_permissions(&dirs.root, std::fs::Permissions::from_mode(0o111)).unwrap();
        assert_eq!(
            load_image(locked.join("a.png").to_str().unwrap(), &allowed, IMAGE)
                .await
                .unwrap(),
            PNG
        );
        std::fs::set_permissions(&dirs.root, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    /// `test_image_sources.py` 1122-1145 `test_a_swap_to_a_symlink_after_the_check`:
    /// the TOCTOU shapes - the path resolved clean, then a component became a
    /// symlink out of the directory. The hardened open refuses.
    #[test]
    fn allowed_dir_swap_after_the_check() {
        let dirs = Dirs::new("swap");
        std::fs::create_dir(dirs.root.join("d")).unwrap();
        std::fs::write(dirs.root.join("d").join("f.png"), PNG).unwrap();
        std::fs::write(dirs.root.join("file.png"), PNG).unwrap();
        // the final component swapped
        let real = realpath(dirs.root.join("file.png").to_str().unwrap()).unwrap();
        std::fs::remove_file(dirs.root.join("file.png")).unwrap();
        std::os::unix::fs::symlink(dirs.outside.join("secret"), dirs.root.join("file.png")).unwrap();
        assert!(open_under(&dirs.root, &real).is_err());
        // an intermediate directory swapped
        let real = realpath(dirs.root.join("d/f.png").to_str().unwrap()).unwrap();
        std::fs::remove_dir_all(dirs.root.join("d")).unwrap();
        std::os::unix::fs::symlink(&dirs.outside, dirs.root.join("d")).unwrap();
        assert!(open_under(&dirs.root, &real).is_err());
        // and through the full read: the same uniform refusal
        let allowed = dirs.allowed();
        let err = read_allowed_file(real.to_str().unwrap(), &allowed, IMAGE, IMAGE.max_bytes()).unwrap_err();
        assert!(err.message().contains(POLICY));
    }

    // ------------------------------------------------------------ public tables

    /// `test_image_sources.py` 755-767 `test_public_addresses`: the whole
    /// table, deterministic.
    #[test]
    fn public_address_tables() {
        for ip in ["8.8.8.8", "93.184.216.34", "2606:4700:4700::1111", "2606:4700::1"] {
            assert!(is_public_address(ip), "{ip}");
        }
        for ip in [
            "127.0.0.1",
            "10.0.0.1",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "100.127.255.255",
            "224.0.0.1",
            "239.255.255.250",
            "0.0.0.0",
            "240.0.0.1",
            "255.255.255.255",
            "192.0.2.1",
            "198.18.0.1",
            "::1",
            "::",
            "fe80::1",
            "fe80::1%eth0",
            "fc00::1",
            "fd00:ec2::254",
            "ff02::1",
            "2001:db8::1",
            "::ffff:127.0.0.1",
            "::ffff:10.0.0.1",
            "::ffff:169.254.169.254",
            "::ffff:8.8.8.8",
            "::7f00:1",
            "::808:808",
            "fec0::1",
            "fec0:ffff::1",
            "feff::1",
            "2002:808:808::",
            "3fff::1",
            "3fff:fff::1",
            "2001:1::1",
            "2001:3::1",
            "2001:4:112::1",
            "2001:20::1",
            "2001:0:4136:e378:8000:63bf:3fff:fdd2",
            "2620:4f:8000::1",
            "100::1",
            "5f00::1",
            "64:ff9b:1::1",
            "192.31.196.1",
            "192.52.193.1",
            "192.175.48.1",
            "192.88.99.1",
            "198.51.100.1",
            "203.0.113.1",
            "2606:4700::1%eth0",
            "64:ff9b::808:808",
            "64:ff9b::a9fe:a9fe",
            "64:ff9b::7f00:1",
            "2002:7f00:1::",
            "2002:a9fe:a9fe::",
            "not an ip",
            "",
        ] {
            assert!(!is_public_address(ip), "{ip}");
        }
    }

    // ------------------------------------------------------------ URL refusals

    /// `test_image_sources.py` 779-818: a URL the policy refuses is refused
    /// before any lookup - the POLICY text proves it (a fetch would say
    /// "could not be fetched").
    async fn refused_before_any_lookup(url: &str, hosts: &[(&str, Option<u16>)]) {
        let allowed = remote(hosts, &[]);
        let err = load_image(url, &allowed, IMAGE).await.unwrap_err();
        assert!(err.message().contains(POLICY), "{url}: {}", err.message());
        assert!(err.message().contains("--image-url-host"), "{url}: {}", err.message());
        assert!(
            !err.message().contains("could not be fetched"),
            "{url}: {}",
            err.message()
        );
        assert!(err.log_line().unwrap().contains("kind=url"), "{url}");
    }

    #[tokio::test]
    async fn url_refusals_before_any_lookup() {
        for url in [
            "http://169.254.169.254/latest/meta-data/",
            "http://[fd00:ec2::254]/",
            "http://127.0.0.1:8080/",
            "https://images.example/a.png",
        ] {
            refused_before_any_lookup(url, &[]).await;
        }
        let hosts = [("images.example", None)];
        for url in [
            "http://images.example.evil.test/",
            "http://evil.test/images.example",
            "http://sub.images.example/",
            "http://images.example./",
            "http://images.example:8080/",
            "https://images.example:8443/",
            "http://images.example@evil.test/",
            "http://evil.test#@images.example/",
            "http://evil.test?@images.example/",
            "http://images.example:80@evil.test/",
            "http://user:pw@images.example/",
            "http://evil.test\\@images.example/",
            "http://images.example\\.evil.test/",
            "http://images.exam\tple/",
            "http://images.example\r\nX: y/",
            "http://images.example/ x",
            "http://[::ffff:127.0.0.1]/",
            "http://2130706433/",
            "http://0x7f.1/",
            "http://127.1/",
            "http://0177.0.0.1/",
            "http://images.example:99999/",
            "http://\u{456}mages.example/",
            "http://@images.example/",
            "http://:@images.example/",
            "http:///images.example/",
            "http://",
            "http:// images.example/",
            "http://images.example%2f.evil.test/",
            "http://images%2eexample/",
            "http://[images.example]/",
            "http://[::1",
            "http://images.example:80:80/",
            "http://images.example:-1/",
            "http://images.example:0x50/",
            "http://%69mages.example/",
        ] {
            refused_before_any_lookup(url, &hosts).await;
        }
    }

    /// `test_image_sources.py` 849-851: `localhost` named as an allowed host
    /// is not enough - it resolves to a non-public address.
    #[tokio::test]
    async fn localhost_named_as_host_is_not_enough() {
        let web = Web::start(Reply::Bytes(PNG.to_vec())).await;
        let allowed = remote(&[("localhost", Some(web.port))], &[]);
        let url = format!("http://localhost:{}{}", web.port, "/a.png");
        let err = load_image(&url, &allowed, IMAGE).await.unwrap_err();
        assert!(err.message().contains("non-public"), "{}", err.message());
        assert!(!err.message().contains("127.0.0.1"), "{}", err.message());
        assert!(!err.log_line().unwrap().contains("127.0.0.1"));
    }

    /// `test_image_sources.py` 1705-1715: an allowed host that is down - the
    /// client is told "could not be fetched", the log carries the reason.
    #[tokio::test]
    async fn allowed_host_that_is_down() {
        // a closed loopback port: connection refused, hermetic
        let allowed = remote(&[("127.0.0.1", Some(1))], &[]);
        let err = load_image("http://127.0.0.1:1/a.png", &allowed, IMAGE)
            .await
            .unwrap_err();
        assert!(err.message().contains("could not be fetched"), "{}", err.message());
        assert!(
            err.log_line().unwrap().contains("reason="),
            "{}",
            err.log_line().unwrap()
        );
        assert!(err.log_line().unwrap().contains("host='127.0.0.1'"));
        // a name that does not resolve: the same shape, the reason in the log
        let allowed = remote(&[("images.example", None)], &[]);
        let err = load_image("http://images.example/a.png", &allowed, IMAGE)
            .await
            .unwrap_err();
        assert!(err.message().contains("could not be fetched"), "{}", err.message());
        assert!(err.log_line().unwrap().contains("reason="));
    }

    // ------------------------------------------------------------ real sockets

    /// What a loopback responder sends.
    #[derive(Clone)]
    enum Reply {
        /// `200` with the body.
        Bytes(Vec<u8>),
        /// A status with headers and a body.
        Status(u16, Vec<(&'static str, String)>, Vec<u8>),
        /// Raw bytes, then the connection closes (a body cut short).
        Raw(Vec<u8>),
        /// A status line, then one byte every 50 ms forever (a drip).
        Drip(Vec<u8>),
    }

    /// The loopback responder's request record: (path, Host, User-Agent) per
    /// request, over a channel - the workspace bans every lock (clippy.toml).
    struct Web {
        port: u16,
        rx: UnboundedReceiver<(String, String, String)>,
    }

    impl Web {
        async fn start(reply: Reply) -> Web {
            let (seen_tx, seen_rx) = tokio::sync::mpsc::unbounded_channel();
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let (seen2, reply2) = (seen_tx, reply);
            tokio::spawn(async move {
                loop {
                    let Ok((mut sock, _)) = listener.accept().await else {
                        return;
                    };
                    let (seen3, reply3) = (seen2.clone(), reply2.clone());
                    tokio::spawn(async move {
                        let mut head = Vec::new();
                        let mut buf = [0u8; 8192];
                        loop {
                            match sock.read(&mut buf).await {
                                Ok(0) | Err(_) => return,
                                Ok(n) => {
                                    head.extend_from_slice(&buf[..n]);
                                    if head.windows(4).any(|w| w == b"\r\n\r\n") || head.len() > 65536 {
                                        break;
                                    }
                                }
                            }
                        }
                        let head = String::from_utf8_lossy(&head).into_owned();
                        let path = head
                            .lines()
                            .next()
                            .and_then(|l| l.split(' ').nth(1))
                            .unwrap_or("")
                            .to_string();
                        let host = header_of(&head, "Host").unwrap_or_default();
                        let ua = header_of(&head, "User-Agent").unwrap_or_default();
                        let _ = seen3.send((path, host, ua));
                        let out = match &reply3 {
                            Reply::Bytes(body) => http_response(200, &[], body),
                            Reply::Status(status, headers, body) => http_response(*status, headers, body),
                            Reply::Raw(bytes) => {
                                let _ = sock.write_all(bytes).await;
                                let _ = sock.flush().await;
                                sock.shutdown().await.ok();
                                return;
                            }
                            Reply::Drip(bytes) => {
                                let _ = sock.write_all(bytes).await;
                                let _ = sock.flush().await;
                                loop {
                                    tokio::time::sleep(Duration::from_millis(50)).await;
                                    if sock.write_all(b"X").await.is_err() {
                                        return;
                                    }
                                }
                            }
                        };
                        let _ = sock.write_all(&out).await;
                        let _ = sock.flush().await;
                        let _ = sock.shutdown().await;
                    });
                }
            });
            Web { port, rx: seen_rx }
        }

        fn url(&self, path: &str) -> String {
            format!("http://127.0.0.1:{}{}", self.port, path)
        }

        /// The requests seen so far, drained (a test reads once per listener).
        fn requests(&mut self) -> Vec<(String, String, String)> {
            let mut out = Vec::new();
            while let Ok(request) = self.rx.try_recv() {
                out.push(request);
            }
            out
        }
    }

    fn header_of(head: &str, name: &str) -> Option<String> {
        head.lines().skip(1).find_map(|line| {
            let (k, v) = line.split_once(':')?;
            k.eq_ignore_ascii_case(name).then(|| v.trim().to_string())
        })
    }

    fn http_response(status: u16, headers: &[(&'static str, String)], body: &[u8]) -> Vec<u8> {
        let mut out = format!("HTTP/1.1 {status} reply\r\n");
        for (k, v) in headers {
            let _ = write!(out, "{k}: {v}\r\n");
        }
        let _ = write!(out, "Content-Length: {}\r\n\r\n", body.len());
        let mut out = out.into_bytes();
        out.extend_from_slice(body);
        out
    }

    /// `test_image_sources.py` 807-810, 857-871: a literal entry is taken as
    /// written - the fetch goes to it, the wire carries the original host,
    /// the UA, and the path.
    #[tokio::test]
    async fn literal_host_fetches() {
        let mut web = Web::start(Reply::Bytes(PNG.to_vec())).await;
        let allowed = remote(&[("127.0.0.1", Some(web.port))], &[]);
        assert_eq!(load_image(&web.url("/a.png"), &allowed, IMAGE).await.unwrap(), PNG);
        // one request, the path and the Host as written, the UA
        assert_eq!(
            web.requests(),
            vec![(
                "/a.png".to_string(),
                format!("127.0.0.1:{}", web.port),
                USER_AGENT.to_string()
            )]
        );
        // a bare entry means the scheme's default ports
        let bare = remote(&[("127.0.0.1", None)], &[]);
        let err = load_image(&web.url("/a.png"), &bare, IMAGE).await.unwrap_err();
        assert!(err.message().contains(POLICY), "{}", err.message());
    }

    /// `test_image_sources.py` 968-1002 `Redirects`: every 3xx from a remote
    /// request is refused, the Location never revealed, one request each; a
    /// local request follows them.
    #[tokio::test]
    async fn redirects() {
        for code in [300u16, 301, 302, 303, 304, 305, 307, 308] {
            let mut web = Web::start(Reply::Status(
                code,
                vec![("Location", "http://169.254.169.254/latest/meta-data/".to_string())],
                vec![],
            ))
            .await;
            let allowed = remote(&[("127.0.0.1", Some(web.port))], &[]);
            let err = load_image(&web.url(&format!("/code/{code}")), &allowed, IMAGE)
                .await
                .unwrap_err();
            assert!(err.message().contains(POLICY), "{code}");
            assert!(err.message().contains("redirect"), "{code}");
            assert!(err.message().contains("--image-url-host"), "{code}");
            assert!(!err.message().contains("169.254"), "{code}: the target stayed out");
            assert_eq!(web.requests().len(), 1, "{code}: the Location was never followed");
        }
    }

    /// `test_image_sources.py` 982-984, 624-629: a local fetch that succeeds,
    /// with the redirect followed to a real target.
    #[tokio::test]
    async fn local_url_fetches() {
        // a tiny two-responder setup: the first redirects to the second
        let target = Web::start(Reply::Bytes(PNG.to_vec())).await;
        let redirect = Web::start(Reply::Status(302, vec![("Location", target.url("/a.png"))], vec![])).await;
        assert_eq!(
            load_image(&redirect.url("/redirect"), &local(), IMAGE).await.unwrap(),
            PNG
        );
        assert_eq!(load_image(&target.url("/a.png"), &local(), IMAGE).await.unwrap(), PNG);
        // a local URL that cannot be read
        let err = load_image("http://127.0.0.1:1/a.png", &local(), IMAGE)
            .await
            .unwrap_err();
        assert!(err.message().contains("could not be read"), "{}", err.message());
    }

    /// `test_image_sources.py` 639-650, 1345-1362: the HTTP statuses and the
    /// cut-short body, from every peer.
    #[tokio::test]
    async fn statuses_and_cut_short() {
        let web = Web::start(Reply::Status(404, vec![], b"nope".to_vec())).await;
        let allowed = remote(&[("127.0.0.1", Some(web.port))], &[]);
        for pol in [local(), allowed] {
            let err = load_image(&web.url("/nothing"), &pol, IMAGE).await.unwrap_err();
            assert!(err.message().contains("answered HTTP 404"), "{}", err.message());
        }
        // a body cut short: "could not be"
        let web = Web::start(Reply::Raw(
            b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nshort".to_vec(),
        ))
        .await;
        for pol in [local(), remote(&[("127.0.0.1", Some(web.port))], &[])] {
            let err = load_image(&web.url("/x"), &pol, IMAGE).await.unwrap_err();
            assert!(err.message().contains("could not be"), "{}", err.message());
        }
    }

    /// `test_image_sources.py` 1262-1274, 1305-1323: the cap and the deadline
    /// hold for a URL from every peer (the deadlines injected).
    #[tokio::test]
    async fn url_caps_and_deadlines() {
        for is_local in [true, false] {
            let web = Web::start(Reply::Bytes(vec![0u8; 4096])).await;
            let pol = if is_local {
                local()
            } else {
                remote(&[("127.0.0.1", Some(web.port))], &[])
            };
            // the cap: read through the internal entry with a small one
            let big = web.url("/big?sig=SIGSECRET");
            let result = if is_local {
                read_local_url(&big, &pol, IMAGE, 1024).await
            } else {
                read_allowed_url(&big, &pol, IMAGE, 1024).await
            };
            let err = result.unwrap_err();
            assert!(err.message().contains("larger than 0 MiB"), "{}", err.message());
            if is_local {
                // the local client is told its own source...
                assert!(err.message().contains("SIGSECRET"), "{}", err.message());
                // ...but the log never carries it
                assert!(!err.log_line().unwrap().contains("SIGSECRET"));
            } else {
                // the log carries the host, never the query
                assert!(err.log_line().unwrap().contains("host='127.0.0.1'"));
                assert!(!err.log_line().unwrap().contains("SIGSECRET"));
                assert!(!err.message().contains("SIGSECRET"));
            }
            // the deadline: a drip answers nothing
            let drip = Web::start(Reply::Drip(b"HTTP/1.1 200 OK\r\n\r\n".to_vec())).await;
            let drip_pol = if is_local {
                local()
            } else {
                remote(&[("127.0.0.1", Some(drip.port))], &[])
            };
            let err = load_image_at(&drip.url("/drip"), &drip_pol, IMAGE, Duration::from_millis(300))
                .await
                .unwrap_err();
            assert!(err.message().contains("did not answer within"), "{}", err.message());
            assert!(err.log_line().unwrap().contains("peer="));
        }
        // a header drip (no complete status line) also hits the deadline
        let web = Web::start(Reply::Drip(b"HTTP/1.1 200 OK\r\n".to_vec())).await;
        let err = load_image_at(&web.url("/x"), &local(), IMAGE, Duration::from_millis(300))
            .await
            .unwrap_err();
        assert!(err.message().contains("did not answer within"));
    }

    // ------------------------------------------------------------ leaks

    /// `test_image_sources.py` 1606-1630 `Leaks`: what a refused client
    /// learns, and what reaches the log.
    #[tokio::test]
    async fn logs_carry_no_query_credentials_or_path() {
        let allowed = remote_empty();
        for source in [
            "https://user:pw@images.example/private/a.png?X-Amz-Signature=SIGSECRET&token=SIGSECRET#SIGSECRET",
            "https://images.example/private/a.png?sig=SIGSECRET",
        ] {
            let err = load_image(source, &allowed, IMAGE).await.unwrap_err();
            let log = err.log_line().unwrap().to_string();
            for leak in ["SIGSECRET", "user:pw", "private", "a.png"] {
                assert!(!log.contains(leak), "{leak} in the log: {log}");
                assert!(!err.message().contains(leak), "{leak} in the answer");
            }
            assert!(log.contains("kind=url"), "{log}");
            assert!(log.contains("images.example"), "{log}");
        }
        // a path under the scratch dir that does not exist: the log carries
        // `kind=path` and never the path's names (the Python's test at
        // `test_image_sources.py` 1627-1630)
        let dir = scratch("logpath");
        let source = dir.join("private").join("SIGSECRET.png");
        let err = load_image(source.to_str().unwrap(), &allowed, IMAGE).await.unwrap_err();
        let log = err.log_line().unwrap().to_string();
        assert!(!log.contains("SIGSECRET"), "{log}");
        assert!(!log.contains("private"), "{log}");
        assert!(log.contains("kind=path"), "{log}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `test_image_sources.py` 1644-1653, 1746-1754: a local client's
    /// failures tell it, but not the log - escaped to one line.
    #[tokio::test]
    async fn local_failures_escape_and_do_not_leak() {
        let web = Web::start(Reply::Status(404, vec![], vec![])).await;
        for source in [
            web.url("/nothing?sig=SIGSECRET"),
            "/no/such/SIGSECRET.png".to_string(),
            format!("http://u:SIGSECRET@127.0.0.1:{}/nothing", web.port),
        ] {
            let err = load_image(&source, &local(), IMAGE).await.unwrap_err();
            assert!(err.message().contains("SIGSECRET"), "{source}: {}", err.message());
            let log = err.log_line().unwrap().to_string();
            assert!(!log.contains("SIGSECRET"), "{log}");
            assert_eq!(log.matches('\n').count(), 0, "one line: {log}");
        }
        // an escaped source: the log stays one safe line
        let evil = "/x\n[server] error: forged line\x1b[31m\r\u{2028}";
        let err = load_image(evil, &local(), IMAGE).await.unwrap_err();
        assert!(err.message().contains("does not exist"), "{}", err.message());
        let log = err.log_line().unwrap().to_string();
        assert_eq!(log.matches('\n').count(), 0, "{log}");
        assert!(!log.contains('\x1b'), "{log}");
        assert!(!log.contains('\r'), "{log}");
        assert!(!log.contains('\u{2028}'), "{log}");
        assert!(log.contains("peer='127.0.0.1:5555'"), "{log}");
    }

    /// `test_image_sources.py` 1655-1667: a remote answer says nothing about
    /// the file - existing, missing or outside, one text.
    #[tokio::test]
    async fn remote_answer_says_nothing_about_the_file() {
        let dirs = Dirs::new("leaks");
        let allowed = remote_empty();
        let a = load_image(dirs.outside.join("secret").to_str().unwrap(), &allowed, IMAGE)
            .await
            .unwrap_err();
        let b = load_image(dirs.base.join("no-such-name").to_str().unwrap(), &allowed, IMAGE)
            .await
            .unwrap_err();
        let c = load_image("/etc/passwd", &allowed, IMAGE).await.unwrap_err();
        assert_eq!(a.message(), b.message());
        assert_eq!(a.message(), c.message());
        assert!(a.message().contains(POLICY));
        for leak in ["secret", "TOP", dirs.base.to_str().unwrap(), "exist"] {
            assert!(!a.message().contains(leak), "{leak} in {}", a.message());
        }
    }
}
