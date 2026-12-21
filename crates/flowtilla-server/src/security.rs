//! Pure security checks ported from the Python server: `serve/security.py`
//! (lines 1-243) plus the small helpers of `serve/handler.py` (the CORS
//! writer at 389-409 and `_size_text` at 116-117).
//!
//! Everything here is a pure function (the two thin I/O helpers,
//! [`pc_name`] and [`lan_addresses`], enter [`host_names_for`] as arguments
//! in tests, so no test needs a network). No HTTP wiring lives in this
//! module; a later task mounts it on the router. `security.py:21-23`, the
//! exposure test, is already ported as `flowtilla_config::cli::exposed_without_key`.

use std::collections::BTreeSet;
use std::io::{BufRead, Read};
use std::path::Path;

/// The addresses that mean "this PC only".
///
/// Twin of `security.py:9` and of the private `LOOPBACK_NAMES` in
/// `crates/flowtilla-config/src/cli.rs:71`; that one is private, so the
/// list is repeated here by design.
const LOOPBACK_NAMES: [&str; 3] = ["localhost", "127.0.0.1", "::1"];

/// The key as a client can send it (`security.py:26-32`): an HTTP header
/// loses the spaces and line ends around its value, so a key kept with them
/// would match no request; the value is trimmed. A value that is non-empty
/// but only such characters never means "no key".
///
/// # Errors
///
/// Names the key when it was given but holds only whitespace.
pub fn api_key_of(value: &str) -> Result<String, String> {
    if !value.is_empty() && value.trim().is_empty() {
        return Err("an API key was given but it is empty".to_owned());
    }
    Ok(value.trim().to_owned())
}

/// The most the key file's first line can be and still be a key: one longer than
/// this with no newline is refused. [`api_key_from_file`] reads one byte past the
/// bound so a line that ended exactly at it at EOF is told from one cut off
/// mid-way - the first is complete and returned whole.
///
/// Python's `f.readline()` (`security.py:41`) is unbounded, so this bound is
/// ours and not the reference's: it exists so a key *source* that never ends a
/// line - a FIFO, a pipe, a file of zeroes - cannot make start-up allocate
/// without limit. An API key is an HTTP header value and nothing legitimate
/// comes near 1 MiB; past it the first line is not a key and the error says so
/// rather than handing up a truncated one.
const KEY_LINE_MAX: usize = 1 << 20;

/// The key in the first line of `path` (`security.py:35-45`), returned raw:
/// the caller passes it through [`api_key_of`]. A file that cannot be read,
/// or whose first line holds no key, never means "no key".
///
/// The read stops at the first newline, as `security.py:41`'s `f.readline()`
/// does, and not at the end of the source: `read_to_string` drained the whole
/// file, so a FIFO whose writer hands over the line and stays open - the shape
/// a secret manager gives a server - held start-up until that writer closed.
///
/// # Errors
///
/// Names the path when the file cannot be read, its first line is blank, or its
/// first line is longer than [`KEY_LINE_MAX`] bytes with no newline. A line of
/// exactly [`KEY_LINE_MAX`] bytes - whether it ends with its newline or right at
/// EOF - is a complete line and is returned whole.
pub fn api_key_from_file(path: &Path) -> Result<String, String> {
    let shown = path.display();
    let named = |error: std::io::Error| format!("--api-key-file {shown}: {error}");
    let file = std::fs::File::open(path).map_err(named)?;
    let mut line = String::new();
    let mut reader = std::io::BufReader::new(file).take(KEY_LINE_MAX as u64 + 1);
    reader.read_line(&mut line).map_err(named)?;
    if line.trim().is_empty() {
        return Err(format!("--api-key-file {shown}: no key in its first line"));
    }
    if !line.ends_with('\n') && line.len() > KEY_LINE_MAX {
        return Err(format!(
            "--api-key-file {shown}: its first line is longer than {KEY_LINE_MAX} bytes"
        ));
    }
    Ok(line)
}

/// `hmac.compare_digest`'s tool (`security.py:53-57`): equal-length bytes
/// differ nowhere, comparing every byte of equal-length inputs.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (x, y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Whether the raw header bytes `given` carry the key (`security.py:48-58`):
/// a key outside ASCII arrives as `UTF-8` from most clients and as `Latin-1`
/// from some, so both forms pass — the `Latin-1` one only when every char of
/// the key fits it (`security.py:54-57`).
#[must_use]
pub fn key_matches(given: &[u8], key: &str) -> bool {
    let mut ok = constant_time_eq(given, key.as_bytes());
    if key.chars().all(|c| u32::from(c) <= 0x00FF) {
        let latin1: Vec<u8> = key
            .chars()
            .map(|c| u8::try_from(u32::from(c)).unwrap_or(b'?'))
            .collect();
        ok |= constant_time_eq(given, &latin1);
    }
    ok
}

/// `security.py:92-93`: a bare name is lowercased letters and digits with
/// `-._`, a trailing dot falls off, and anything else is malformed.
fn bare_name(name: &str) -> String {
    let name = name.trim_end_matches('.');
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, '-' | '.' | '_'))
    {
        String::new()
    } else {
        name.to_owned()
    }
}

/// The lowercase name of a `Host` header or origin `host[:port]`
/// (`security.py:80-93`): `"[::1]:8095"` becomes `"::1"`, a bare `IPv6`
/// address is returned as it stands, and `""` means malformed.
#[must_use]
pub fn host_name(value: &str) -> String {
    let v = value.trim().to_lowercase();
    if let Some(bracketed) = v.strip_prefix('[') {
        // security.py:83-85: the bracketed form, its name returned unchecked.
        let Some(at) = bracketed.find(']') else {
            return String::new();
        };
        let rest = &bracketed[at + 1..];
        let port_ok = rest.is_empty()
            || (rest.len() > 1 && rest.starts_with(':') && rest[1..].chars().all(|c| c.is_ascii_digit()));
        return if port_ok {
            bracketed[..at].to_owned()
        } else {
            String::new()
        };
    }
    match v.matches(':').count() {
        // security.py:86-89: one colon separates a numeric port.
        1 => match v.split_once(':') {
            Some((head, port)) if !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) => bare_name(head),
            Some(_) | None => String::new(),
        },
        0 => bare_name(&v),
        // security.py:90-91: two or more colons, a bare IPv6 address.
        _ => v,
    }
}

/// Whether `name` is a numeric address (`security.py:96-101`).
#[must_use]
pub fn is_ip(name: &str) -> bool {
    name.parse::<std::net::IpAddr>().is_ok()
}

/// `name` is one of `names`, or below an entry that starts with a dot
/// (`.example.com`) — `security.py:104-106`.
#[must_use]
pub fn name_in(name: &str, names: &BTreeSet<String>) -> bool {
    names.contains(name)
        || names
            .iter()
            .any(|n| n.starts_with('.') && (name.ends_with(n.as_str()) || name == &n[1..]))
}

/// The `--allowed-host` names (`security.py:109-127`): host names, `"*"` or
/// `".example.com"` (it and below); scheme, port and path are dropped, a
/// leading dot is kept, and a bad entry is an error naming it. Duplicates
/// fall out, keeping the first of each.
///
/// # Errors
///
/// Names the entry that is not a host name.
pub fn allowed_hosts_of(items: &[String]) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    for raw in items {
        let x = raw.trim().to_lowercase();
        if x == "*" {
            if !out.contains(&x) {
                out.push(x);
            }
            continue;
        }
        let x = match x.split_once("://") {
            Some((_, rest)) => rest.to_owned(),
            None => x,
        };
        let x = match x.split_once('/') {
            Some((head, _)) => head.to_owned(),
            None => x,
        };
        let dotted = x.starts_with('.');
        let name = host_name(if dotted { &x[1..] } else { &x });
        if name.is_empty() {
            return Err(format!("allowed_hosts: '{raw}' is not a host name"));
        }
        let entry = if dotted { format!(".{name}") } else { name };
        if !out.contains(&entry) {
            out.push(entry);
        }
    }
    Ok(out)
}

/// The PC's own name, lowercase (`security.py:139` reads it from
/// `socket.gethostname()`; the files hold the same name, so no test needs
/// this). Thin I/O: `None` when neither file is there.
#[must_use]
pub fn pc_name() -> Option<String> {
    for path in ["/proc/sys/kernel/hostname", "/etc/hostname"] {
        if let Ok(text) = std::fs::read_to_string(path) {
            return Some(text.trim().to_lowercase());
        }
    }
    None
}

/// This PC's non-loopback, non-link-local `IPv4` address
/// (`security.py:61-77`'s UDP trick; `std` cannot enumerate interfaces, so
/// the hostname-resolved addresses of `security.py:71-75` are not
/// collected). Thin I/O: empty when there is no default route.
#[must_use]
pub fn lan_addresses() -> Vec<String> {
    let Ok(socket) = std::net::UdpSocket::bind("0.0.0.0:0") else {
        return Vec::new();
    };
    // a UDP connect sends nothing, it only learns the default-route address.
    if socket.connect(("10.255.255.255", 1)).is_err() {
        return Vec::new();
    }
    match socket.local_addr() {
        Ok(addr) => {
            let text = addr.ip().to_string();
            if text.starts_with("127.") || text.starts_with("169.254.") || text.starts_with("0.") {
                Vec::new()
            } else {
                vec![text]
            }
        }
        Err(_) => Vec::new(),
    }
}

/// Every non-IP name this server answers to (`security.py:130-146`):
/// `localhost`, the bind address, the allowed hosts, the trusted origins'
/// hosts and, when listening beyond this PC, its name and `LAN` addresses
/// (the `Origin` check trusts no IP). The PC name and `LAN` addresses of
/// `security.py:139-143` come in as arguments, so tests need no network.
#[must_use]
pub fn host_names_for(
    bind_host: &str,
    allowed_hosts: &[String],
    trusted_origins: &[String],
    pc_name: Option<&str>,
    lan: &[String],
) -> BTreeSet<String> {
    let mut names: BTreeSet<String> = LOOPBACK_NAMES.iter().map(|n| (*n).to_owned()).collect();
    let bind = host_name(bind_host);
    if !bind.is_empty() && bind != "0.0.0.0" && bind != "::" {
        names.insert(bind.clone());
    }
    if !LOOPBACK_NAMES.contains(&bind.as_str()) {
        if let Some(pc) = pc_name {
            let pc = pc.to_lowercase();
            names.insert(pc.clone());
            names.insert(format!("{pc}.local"));
        }
        names.insert("host.docker.internal".to_owned());
        names.extend(lan.iter().cloned());
    }
    names.extend(allowed_hosts.iter().filter(|x| x.as_str() != "*").cloned());
    for origin in trusted_origins {
        let rest = match origin.split_once("://") {
            Some((_, rest)) => rest,
            None => origin.as_str(),
        };
        let name = host_name(rest);
        if !name.is_empty() {
            names.insert(name);
        }
    }
    names
}

/// The DNS-rebinding check (`security.py:149-156`): only known names pass,
/// since a rebinding page carries its own site's name in `Host`. IPs,
/// `*.localhost` and a missing `Host` (browsers always send one) pass too.
#[must_use]
pub fn host_allowed(host: Option<&str>, names: &BTreeSet<String>, any_host: bool) -> bool {
    if any_host || host.unwrap_or("").trim().is_empty() {
        return true;
    }
    let name = host_name(host.unwrap_or(""));
    !name.is_empty() && (is_ip(&name) || name == "localhost" || name.ends_with(".localhost") || name_in(&name, names))
}

/// Whether an `Origin` may use the model without an API key
/// (`security.py:159-175`): this server's own page, a known name on any
/// port, or a listed origin. Unlike the `Host` check no IP passes on trust,
/// `"null"` fails, and non-http(s) schemes pass since no web site can send
/// them.
#[must_use]
pub fn origin_allowed(origin: &str, host: Option<&str>, names: &BTreeSet<String>, origins: &[String]) -> bool {
    let origin = origin.trim().trim_end_matches('/');
    let origin_low = origin.to_lowercase();
    if origins
        .iter()
        .any(|o| o == "*" || origin_low == o.trim().trim_end_matches('/').to_lowercase())
    {
        return true;
    }
    let Some((scheme, rest)) = origin_low.split_once("://") else {
        return false;
    };
    if scheme.is_empty() {
        return false;
    }
    if scheme != "http" && scheme != "https" {
        return true;
    }
    if let Some(h) = host {
        if !h.is_empty() && rest == h.trim().to_lowercase() {
            return true;
        }
    }
    let name = host_name(rest);
    !name.is_empty()
        && (LOOPBACK_NAMES.contains(&name.as_str()) || name.ends_with(".localhost") || name_in(&name, names))
}

/// The trusted origins (`security.py:224-243`): each an origin
/// (`scheme://host[:port]`, no path) or `"*"` when wildcards are allowed;
/// a bad entry is an error naming it. The message is the `SystemExit`
/// sentence of `security.py:240-241` without its `[server] error: ` prefix.
///
/// # Errors
///
/// Names the entry that is not an origin.
pub fn origins_of(items: &[String], key: &str, wildcard: bool) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    for raw in items {
        let x = raw.trim().trim_end_matches('/');
        if x == "*" && wildcard {
            out.push(x.to_owned());
            continue;
        }
        let bad = match x.split_once("://") {
            Some((scheme, rest)) => {
                let scheme = scheme.to_lowercase();
                (scheme != "http" && scheme != "https")
                    || rest.is_empty()
                    || rest.contains('/')
                    || rest.contains('*')
                    || x.chars().any(|c| u32::from(c) < 0x20 || c == '\u{7f}')
            }
            None => true,
        };
        if bad {
            let suffix = if wildcard { "" } else { " (no wildcards)" };
            return Err(format!(
                "{key}: '{x}' is not an origin like https://chat.example.com{suffix}"
            ));
        }
        out.push(x.to_owned());
    }
    Ok(out)
}

/// The `Content-Security-Policy` value for an HTML page (`serve/security.py::frame_ancestors`):
/// only this server's own origin, pages on this PC and the trusted origins
/// may frame the page, so another site's page cannot make its visitor click
/// the page's controls (clickjacking). The local origins are `http` then
/// `https`, each with `localhost` then `127.0.0.1`, on any port; each trusted
/// origin is stripped and its trailing `/` removed, in the given order.
#[must_use]
pub fn frame_ancestors(trusted_origins: &[String]) -> String {
    let mut parts: Vec<String> = Vec::new();
    parts.push("'self'".to_owned());
    for scheme in ["http", "https"] {
        for name in ["localhost", "127.0.0.1"] {
            parts.push(format!("{scheme}://{name}:*"));
        }
    }
    parts.extend(
        trusted_origins
            .iter()
            .map(|origin| origin.trim().trim_end_matches('/').to_owned()),
    );
    format!("frame-ancestors {}", parts.join(" "))
}

/// A byte count as the server tells it (`handler.py:116-117`):
/// `"256 MiB"`, `"64 KiB"`.
#[must_use]
pub fn size_text(n: usize) -> String {
    if n >= 1 << 20 {
        format!("{} MiB", n >> 20)
    } else {
        format!("{} KiB", n >> 10)
    }
}

/// The hand-written stand-in for `_CORS_HEADER_RE` (`handler.py:87`,
/// `handler.py:405`'s full match): the whole value is header token
/// characters, commas and spaces, and not empty.
fn cors_header_value_ok(value: &str) -> bool {
    !value.is_empty()
        && value.chars().all(|c| {
            matches!(c, '!' | '#' | '$' | '%' | '&' | '\'' | '*' | '+' | '-' | '.' | '^' | '_' | '`' | '|' | '~'
                | ',' | ' ' | '0'..='9' | 'A'..='Z' | 'a'..='z')
        })
}

/// The CORS headers of a response (`handler.py:389-409`): only for `/v1/*`
/// and a listed `Origin`. Empty when CORS is off, the path (before `?`) is
/// not under `/v1/`, or the `Origin` is not listed. `Vary: Origin` travels
/// with an echoed origin, as `handler.py:398` sends it first; a requested
/// header list that is empty, longer than 4096 chars, or carries a character
/// outside `_CORS_HEADER_RE` falls back to the default list
/// (`handler.py:404-406`).
#[must_use]
pub fn cors_headers(
    path: &str,
    origin: Option<&str>,
    requested: Option<&str>,
    cors_origins: &[String],
) -> Vec<(&'static str, String)> {
    let route = match path.split_once('?') {
        Some((route, _)) => route,
        None => path,
    };
    if cors_origins.is_empty() || !route.starts_with("/v1/") {
        return Vec::new();
    }
    let mut out: Vec<(&'static str, String)> = Vec::new();
    let origin = origin.unwrap_or("").trim_end_matches('/');
    let allow = if cors_origins.iter().any(|o| o == "*") {
        "*".to_owned()
    } else if !origin.is_empty() && cors_origins.iter().any(|o| o == origin) {
        out.push(("Vary", "Origin".to_owned()));
        origin.to_owned()
    } else {
        return Vec::new();
    };
    out.push(("Access-Control-Allow-Origin", allow));
    out.push(("Access-Control-Allow-Methods", "GET, POST, OPTIONS".to_owned()));
    // echo the requested headers: "*" does not cover Authorization.
    let asked = requested.unwrap_or("").trim();
    let asked = if asked.is_empty() || asked.chars().count() > 4096 || !cors_header_value_ok(asked) {
        "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta".to_owned()
    } else {
        asked.to_owned()
    };
    out.push(("Access-Control-Allow-Headers", asked));
    out.push(("Access-Control-Max-Age", "600".to_owned()));
    out.push(("Access-Control-Expose-Headers", "X-Request-Id".to_owned()));
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod tests {
    use super::*;

    fn words(items: &[&str]) -> Vec<String> {
        items.iter().map(|w| (*w).to_owned()).collect()
    }

    /// `LOCAL` of `test_security.py:26`.
    fn local() -> BTreeSet<String> {
        LOOPBACK_NAMES.iter().map(|n| (*n).to_owned()).collect()
    }

    fn cors(path: &str, origin: Option<&str>, asked: Option<&str>, origins: &[&str]) -> Vec<(&'static str, String)> {
        cors_headers(path, origin, asked, &words(origins))
    }

    fn header(out: &[(&'static str, String)], name: &str) -> Option<String> {
        out.iter().find(|(k, _)| *k == name).map(|(_, v)| v.clone())
    }

    fn no_headers() -> Vec<(&'static str, String)> {
        Vec::new()
    }

    // ported from HostNames.test_host_name (test_security.py:30-37).
    #[test]
    fn test_host_name() {
        assert_eq!(host_name("Example.COM:8080"), "example.com");
        assert_eq!(host_name("localhost"), "localhost");
        assert_eq!(host_name("[::1]:8095"), "::1");
        assert_eq!(host_name("[::1]"), "::1");
        assert_eq!(host_name("host.example.com."), "host.example.com");
        for bad in ["", "a:b", "[::1", "[::1]x", "a b", "evil.com/x"] {
            assert_eq!(host_name(bad), "", "{bad}");
        }
    }

    // ported from HostNames.test_allowed_hosts_of (test_security.py:39-46);
    // Python's `5` and `[3]` cannot be items of a Rust list of strings.
    #[test]
    fn test_allowed_hosts_of() {
        assert_eq!(allowed_hosts_of(&[]).unwrap(), Vec::<String>::new());
        assert_eq!(
            allowed_hosts_of(&words(&["host.Example.com"])).unwrap(),
            words(&["host.example.com"])
        );
        assert_eq!(
            allowed_hosts_of(&words(&[
                "https://a.example.com:8443/x",
                ".example.org",
                "*",
                "box",
                "nas.lan"
            ]))
            .unwrap(),
            words(&["a.example.com", ".example.org", "*", "box", "nas.lan"])
        );
        for bad in [words(&["bad name"]), words(&["http://"])] {
            assert!(allowed_hosts_of(&bad).is_err(), "{bad:?}");
        }
    }

    // ported from HostNames.test_names_from_the_bind_address
    // (test_security.py:48-59); the PC name and LAN address of the mocked
    // `lan_addresses` and `socket.gethostname` come in as arguments.
    #[test]
    fn test_names_from_the_bind_address() {
        let lan = words(&["192.168.1.20"]);
        let pc = Some("box1");
        assert_eq!(host_names_for("127.0.0.1", &[], &[], pc, &lan), local());
        assert_eq!(host_names_for("localhost", &[], &[], pc, &lan), local());
        let names = host_names_for("0.0.0.0", &[], &[], pc, &lan);
        assert!(names.contains("box1"));
        assert!(names.contains("box1.local"));
        assert!(names.contains("192.168.1.20"));
        assert!(host_names_for("10.0.0.7", &[], &[], pc, &lan).contains("10.0.0.7"));
        let names = host_names_for(
            "127.0.0.1",
            &words(&["host.example.com", "*"]),
            &words(&["https://chat.example.net"]),
            pc,
            &lan,
        );
        assert!(names.contains("host.example.com"));
        assert!(names.contains("chat.example.net"));
        assert!(!names.contains("*"));
    }

    // ported from HostCheck.test_accepted (test_security.py:63-66).
    #[test]
    fn host_check_accepted() {
        let mut names = local();
        names.insert("box".to_owned());
        names.insert(".example.org".to_owned());
        for host in [
            "localhost:8095",
            "LOCALHOST",
            "127.0.0.1:1",
            "[::1]:8095",
            "192.168.1.20:8095",
            "[fe80::1]",
            "app.localhost:8095",
            "box:8095",
            "a.example.org",
            "example.org:443",
        ] {
            assert!(host_allowed(Some(host), &names, false), "{host}");
        }
        assert!(host_allowed(None, &names, false));
        assert!(host_allowed(Some(""), &names, false));
    }

    // ported from HostCheck.test_refused (test_security.py:68-72): a
    // rebinding page sends its own name; lookalikes stay out.
    #[test]
    fn host_check_refused() {
        let mut names = local();
        names.insert("box".to_owned());
        names.insert(".example.org".to_owned());
        for host in [
            "evil.example.com",
            "evil.example.com:8095",
            "localhost.evil.com",
            "127.0.0.1.nip.io",
            "box.evil.com",
            "xexample.org",
            "bad host",
            "a:b:c:d:e:f:g:h:i",
        ] {
            assert!(!host_allowed(Some(host), &names, false), "{host}");
        }
    }

    // ported from HostCheck.test_any_host (test_security.py:74-75).
    #[test]
    fn host_check_any_host() {
        assert!(host_allowed(Some("evil.example.com"), &local(), true));
    }

    // ported from OriginCheck.test_accepted (test_security.py:79-90).
    #[test]
    fn origin_check_accepted() {
        let mut names = local();
        names.insert("box".to_owned());
        assert!(origin_allowed(
            "http://127.0.0.1:8095",
            Some("127.0.0.1:8095"),
            &names,
            &[]
        ));
        assert!(origin_allowed(
            "http://192.168.1.20:8095",
            Some("192.168.1.20:8095"),
            &names,
            &[]
        ));
        assert!(origin_allowed(
            "http://localhost:3000",
            Some("127.0.0.1:8095"),
            &names,
            &[]
        ));
        assert!(origin_allowed(
            "http://[::1]:3000/",
            Some("127.0.0.1:8095"),
            &names,
            &[]
        ));
        assert!(origin_allowed("https://box", Some("127.0.0.1:8095"), &names, &[]));
        assert!(origin_allowed(
            "https://chat.example.com",
            Some("x"),
            &names,
            &words(&["https://chat.example.com"])
        ));
        assert!(origin_allowed(
            "https://any.example.com",
            Some("x"),
            &names,
            &words(&["*"])
        ));
        for origin in ["chrome-extension://abcdef", "moz-extension://1234-5678", "app://."] {
            assert!(origin_allowed(origin, Some("127.0.0.1:8095"), &names, &[]), "{origin}");
        }
    }

    // ported from OriginCheck.test_refused (test_security.py:92-96).
    #[test]
    fn origin_check_refused() {
        let mut names = local();
        names.insert("box".to_owned());
        for origin in [
            "http://evil.example.com",
            "http://1.2.3.4",
            "http://192.168.1.99:8095",
            "null",
            "",
            "http://localhost.evil.com",
            "https://box.evil.com",
            "://x",
        ] {
            assert!(
                !origin_allowed(
                    origin,
                    Some("127.0.0.1:8095"),
                    &names,
                    &words(&["https://chat.example.com"])
                ),
                "{origin}"
            );
        }
    }

    // ported from ApiKeyForms.test_the_key_loses_what_a_header_cannot_carry
    // (test_security.py:455-461); Python's `api_key_of(12345)` and
    // `api_key_of(None)` have no Rust form: the parameter is a `str`.
    #[test]
    fn test_the_key_loses_what_a_header_cannot_carry() {
        assert_eq!(api_key_of(" s3cret ").unwrap(), "s3cret");
        assert_eq!(api_key_of("s3cret\r\n").unwrap(), "s3cret");
        assert_eq!(api_key_of("two words").unwrap(), "two words");
        assert_eq!(api_key_of("").unwrap(), "");
    }

    // ported from ApiKeyForms.test_a_blank_key_is_an_error_not_no_key
    // (test_security.py:463-466).
    #[test]
    fn test_a_blank_key_is_an_error_not_no_key() {
        for blank in [" ", "\r\n", "\t "] {
            assert_eq!(
                api_key_of(blank).unwrap_err(),
                "an API key was given but it is empty",
                "{blank:?}"
            );
        }
    }

    // ported from ApiKeyForms.test_a_key_file_gives_its_first_line
    // (test_security.py:468-477); the key files live under `logs/tmp/`.
    #[test]
    fn test_a_key_file_gives_its_first_line() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp");
        std::fs::create_dir_all(&dir).expect("logs/tmp exists");
        let path = dir.join("lc3a-test_a_key_file_gives_its_first_line.txt");
        std::fs::write(&path, "s3cret\nnotes\n").expect("the key file writes");
        assert_eq!(api_key_of(&api_key_from_file(&path).unwrap()).unwrap(), "s3cret");
        std::fs::write(&path, "\ns3cret\n").expect("the blank key file writes");
        let err = api_key_from_file(&path).unwrap_err();
        assert!(err.contains("no key in its first line"), "{err}");
        let missing = Path::new(&format!("{}.missing", path.display())).to_path_buf();
        let err = api_key_from_file(&missing).unwrap_err();
        assert!(err.starts_with("--api-key-file"), "{err}");
    }

    // The bound in `api_key_from_file` is one condition - refuse a line that has
    // no newline AND runs past `KEY_LINE_MAX` - and `cargo-mutants` found flips of
    // it that no test caught: `&&` to `||`, the `!` dropped, the comparison flipped
    // `>` to `<`, and (once the EOF off-by-one was fixed, from `>=`) the `>` to
    // `>=`. The four tests below pin it.
    //
    // A key file whose first line never ends is the shortest line that reaches the
    // check: one byte, `k`. Under `||` or under `<` that file is refused, so the
    // key must come back whole - which is also what `security.py:41`'s
    // `f.readline()` hands a file with no trailing newline.
    #[test]
    fn test_a_key_file_without_a_final_newline_gives_its_key() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp");
        std::fs::create_dir_all(&dir).expect("logs/tmp exists");
        let path = dir.join("lc3a-test_a_key_file_without_a_final_newline_gives_its_key.txt");
        std::fs::write(&path, "k").expect("the key file writes");
        assert_eq!(api_key_of(&api_key_from_file(&path).unwrap()).unwrap(), "k");
        let _ = std::fs::remove_file(&path);
    }

    // The other side of the bound: `KEY_LINE_MAX` key bytes followed by their
    // newline. The newline ends the line, so nothing was truncated and it is a key
    // even though the total runs one byte past the cap. Dropping the `!` makes this
    // line's own length enough to refuse it - the length is only a problem when the
    // read ran out mid-line, never once a newline has ended it.
    #[test]
    fn test_a_first_line_of_exactly_the_cap_with_its_newline_is_accepted() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp");
        std::fs::create_dir_all(&dir).expect("logs/tmp exists");
        let path = dir.join("lc3a-test_a_first_line_of_exactly_the_cap_with_its_newline_is_accepted.txt");
        let mut line = "a".repeat(KEY_LINE_MAX);
        line.push('\n');
        assert_eq!(line.len(), KEY_LINE_MAX + 1);
        std::fs::write(&path, &line).expect("the key file writes");
        let read = api_key_from_file(&path).expect("the capped line is accepted");
        assert_eq!(read, line);
        assert_eq!(api_key_of(&read).unwrap(), line.trim_end_matches('\n'));
        let _ = std::fs::remove_file(&path);
    }

    // And the refusal itself: the file holds `KEY_LINE_MAX + 1` bytes and no
    // newline, so its first line really runs past the bound - the read runs one
    // byte past the cap mid-line and the error says so rather than handing up a
    // truncated one. Dropping the `!`, or `>` to `<`, turns this into an `Ok`.
    //
    // The EOF-at-cap case is the sibling and not this test's job: a file of
    // exactly `KEY_LINE_MAX` bytes with no newline is a complete line and is now
    // accepted - that off-by-one is fixed and pinned by
    // `test_a_first_line_of_exactly_the_cap_ending_at_eof_is_accepted`, which is
    // the test that kills the `>` to `>=` mutant here.
    #[test]
    fn test_a_first_line_past_the_cap_is_refused() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp");
        std::fs::create_dir_all(&dir).expect("logs/tmp exists");
        let path = dir.join("lc3a-test_a_first_line_past_the_cap_is_refused.txt");
        std::fs::write(&path, "a".repeat(KEY_LINE_MAX + 1)).expect("the key file writes");
        let err = api_key_from_file(&path).unwrap_err();
        assert!(err.contains("longer than"), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    // The case the old bound got wrong: the first line is EXACTLY `KEY_LINE_MAX`
    // bytes and ends right there at EOF with no newline. That line is complete -
    // `security.py:41`'s `f.readline()` hands it back whole - so it is a key, not
    // a truncation. The old `take(KEY_LINE_MAX)` could not tell a line that ended
    // at the cap from one cut off mid-way, so it refused this file.
    #[test]
    fn test_a_first_line_of_exactly_the_cap_ending_at_eof_is_accepted() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp");
        std::fs::create_dir_all(&dir).expect("logs/tmp exists");
        let path = dir.join("lc3a-test_a_first_line_of_exactly_the_cap_ending_at_eof_is_accepted.txt");
        let line = "a".repeat(KEY_LINE_MAX);
        assert_eq!(line.len(), KEY_LINE_MAX);
        std::fs::write(&path, &line).expect("the key file writes");
        let read = api_key_from_file(&path).expect("the EOF-at-cap line is accepted");
        assert_eq!(read, line);
        assert_eq!(api_key_of(&read).unwrap(), line);
        let _ = std::fs::remove_file(&path);
    }

    // S1 (the LC3 review round): the key file is read up to its first newline
    // and not to the end of the source, as `security.py:41`'s `f.readline()`
    // reads. A FIFO whose writer hands over the line and then stays open is the
    // shape that proved it - a secret manager's pipe, or any key source with no
    // EOF - and `read_to_string` drained the whole source, so start-up sat in
    // the read until that writer closed.
    //
    // The bound is the test's own: a read that hangs must fail the test rather
    // than hang the suite, so the answer is collected over a channel with a
    // timeout and the writer is released whichever way it goes.
    #[test]
    fn a_key_source_that_never_ends_does_not_hold_the_first_line() {
        use std::io::Write;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{mpsc, Arc};

        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp");
        std::fs::create_dir_all(&dir).expect("logs/tmp exists");
        let path = dir.join("lc3-s1-key-source.fifo");
        let _ = std::fs::remove_file(&path);
        let made = std::process::Command::new("mkfifo")
            .arg(&path)
            .status()
            .expect("mkfifo runs (coreutils); this test needs it to make a FIFO key source");
        assert!(made.success(), "mkfifo made the FIFO at {}", path.display());

        // The writer opens for writing, which blocks until a reader arrives, and
        // the reader's open blocks until a writer does: they meet here. It then
        // writes one line, flushes, and keeps the pipe open - no EOF.
        let stop = Arc::new(AtomicBool::new(false));
        let writer_stop = Arc::clone(&stop);
        let writer_path = path.clone();
        let writer = std::thread::spawn(move || {
            let mut source = std::fs::OpenOptions::new()
                .write(true)
                .open(&writer_path)
                .expect("the FIFO opens for writing");
            source.write_all(b"s3cret\n").expect("the line writes");
            source.flush().expect("the line reaches the reader");
            while !writer_stop.load(Ordering::SeqCst) {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        });

        let (tx, rx) = mpsc::channel();
        let reader_path = path.clone();
        std::thread::spawn(move || {
            let _ = tx.send(api_key_from_file(&reader_path));
        });
        let read = rx.recv_timeout(std::time::Duration::from_secs(10));
        stop.store(true, Ordering::SeqCst);
        let _ = writer.join();
        let _ = std::fs::remove_file(&path);
        let key = read.expect("the first line arrives without the source ending");
        assert_eq!(api_key_of(&key.unwrap()).unwrap(), "s3cret");
    }

    // ported from ApiKeyForms.test_a_key_outside_ascii_matches_as_utf8_and_as_latin1
    // (test_security.py:479-488). `as_read(key, enc)` re-decodes the encoded
    // bytes as Latin-1, so the raw bytes http.server hands the handler are
    // exactly the bytes of `enc`. `ApiKeyForms.test_a_utf8_key_over_http`
    // drives the HTTP server and is not ported here.
    #[test]
    fn test_a_key_outside_ascii_matches_as_utf8_and_as_latin1() {
        assert!(key_matches(b"s3cret", "s3cret"));
        assert!(!key_matches(b"s3cret ", "s3cret"));
        assert!(!key_matches(b"", "s3cret"));
        assert!(key_matches("clé".as_bytes(), "clé")); // as_read("clé", "utf-8")
        assert!(key_matches(&[b'c', b'l', 0xE9], "clé")); // as_read("clé", "latin-1")
        assert!(key_matches("ключ".as_bytes(), "ключ")); // as_read("ключ", "utf-8")
        assert!(!key_matches("ключ".as_bytes(), "ключx"));
    }

    // `serve/security.py::frame_ancestors`: no trusted origins.
    #[test]
    fn frame_ancestors_without_trusted_origins() {
        assert_eq!(
            frame_ancestors(&[]),
            "frame-ancestors 'self' http://localhost:* http://127.0.0.1:* https://localhost:* https://127.0.0.1:*"
        );
    }

    // `serve/security.py::frame_ancestors`: trusted origins are stripped and
    // their trailing `/` removed, in the given order.
    #[test]
    fn frame_ancestors_with_trusted_origins() {
        assert_eq!(
            frame_ancestors(&words(&[" https://chat.example.com/ ", "http://dash.example.org//"])),
            "frame-ancestors 'self' http://localhost:* http://127.0.0.1:* https://localhost:* https://127.0.0.1:* https://chat.example.com http://dash.example.org"
        );
    }

    // `_size_text` (handler.py:116-117).
    #[test]
    fn size_text_formats_like_the_python() {
        assert_eq!(size_text(256 << 20), "256 MiB");
        assert_eq!(size_text(64 << 10), "64 KiB");
    }

    // `_cors` (handler.py:389-409): off by default.
    #[test]
    fn cors_off_by_default() {
        assert_eq!(
            cors("/v1/chat/completions", Some("https://a.example.com"), None, &[]),
            no_headers()
        );
    }

    // `_cors` (handler.py:391): only `/v1/*` gets CORS headers.
    #[test]
    fn cors_non_v1_path_empty() {
        assert_eq!(
            cors("/props", Some("https://a.example.com"), None, &["*"]),
            no_headers()
        );
        assert_eq!(cors("/v1", Some("https://a.example.com"), None, &["*"]), no_headers());
        let out = cors("/v1/models?x=1", None, None, &["*"]);
        assert_eq!(header(&out, "Access-Control-Allow-Origin").as_deref(), Some("*"));
    }

    // `_cors` (handler.py:396-401): a listed origin echoes, with `Vary`.
    #[test]
    fn cors_listed_origin_echoes_with_vary() {
        let out = cors(
            "/v1/chat/completions",
            Some("https://chat.example.com/"),
            None,
            &["https://chat.example.com"],
        );
        assert_eq!(
            header(&out, "Access-Control-Allow-Origin").unwrap(),
            "https://chat.example.com"
        );
        assert_eq!(header(&out, "Vary").unwrap(), "Origin");
        assert_eq!(
            header(&out, "Access-Control-Allow-Methods").unwrap(),
            "GET, POST, OPTIONS"
        );
        assert_eq!(
            header(&out, "Access-Control-Allow-Headers").unwrap(),
            "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta"
        );
        assert_eq!(header(&out, "Access-Control-Max-Age").unwrap(), "600");
        assert_eq!(header(&out, "Access-Control-Expose-Headers").unwrap(), "X-Request-Id");
    }

    // `_cors` (handler.py:394-395): "*" allows every page, no `Vary`.
    #[test]
    fn cors_wildcard_lists_star() {
        let out = cors("/v1/models", None, None, &["*"]);
        assert_eq!(header(&out, "Access-Control-Allow-Origin").unwrap(), "*");
        assert!(header(&out, "Vary").is_none());
    }

    // `_cors` (handler.py:404-406): a requested list carrying a control
    // character falls back to the default list.
    #[test]
    fn cors_requested_control_char_falls_back() {
        let out = cors("/v1/models", None, Some("a\r\nb"), &["*"]);
        assert_eq!(
            header(&out, "Access-Control-Allow-Headers").unwrap(),
            "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta"
        );
    }

    // `_cors` (handler.py:405): a requested list over 4096 chars falls back.
    #[test]
    fn cors_requested_over_4096_falls_back() {
        let out = cors("/v1/models", None, Some(&"a".repeat(4097)), &["*"]);
        assert_eq!(
            header(&out, "Access-Control-Allow-Headers").unwrap(),
            "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta"
        );
    }

    // `_cors` (handler.py:404-407): a valid requested list is echoed.
    #[test]
    fn cors_requested_valid_echoed() {
        let out = cors(
            "/v1/models",
            None,
            Some("authorization, content-type, x-api-key"),
            &["*"],
        );
        assert_eq!(
            header(&out, "Access-Control-Allow-Headers").unwrap(),
            "authorization, content-type, x-api-key"
        );
    }

    // `origins_of` (security.py:224-243).
    #[test]
    fn origins_of_follows_the_python_rules() {
        assert_eq!(origins_of(&[], "k", true).unwrap(), Vec::<String>::new());
        assert_eq!(origins_of(&words(&["*"]), "k", true).unwrap(), words(&["*"]));
        assert!(origins_of(&words(&["*"]), "k", false)
            .unwrap_err()
            .contains("(no wildcards)"));
        assert_eq!(
            origins_of(&words(&["https://chat.example.com/"]), "--trusted-origins", false).unwrap(),
            words(&["https://chat.example.com"])
        );
        assert!(origins_of(&words(&["https://a/x"]), "k", false).is_err());
        assert!(origins_of(&words(&["ftp://a"]), "k", false).is_err());
    }

    // the thin I/O helpers: they must not panic on a real machine.
    #[test]
    fn io_helpers_do_not_panic() {
        let _ = pc_name();
        let _ = lan_addresses();
    }
}
