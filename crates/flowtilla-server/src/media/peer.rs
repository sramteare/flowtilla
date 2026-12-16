//! The peer classification: which requests are provably from this machine
//! (basalt @ 0db0a4faa `serve/security.py` 178-221).
//!
//! `remote_reason` is the one decision the media policy is built on
//! (`handler.py` 322 calls it for every request that is not
//! `--image-remote-only`): `None` when the request is provably local, the
//! [`Why`] code when it is not. Only the socket peer can make a request local;
//! headers can only make it remote - a proxy's forwarding headers, a Host that
//! is not a loopback name, any Origin or a Fetch Metadata value other than
//! `none`, which a desktop app's main process sends. No web page counts as
//! local, the server's own neither.
//!
//! `rust_differs` (documented, not faked): the Python's `headers.defects` arm
//! (`security.py` 211-212) - unparsable header lines, which `http.server`'s
//! parser drops whatever follows, hiding a proxy's own - has no counterpart
//! here: `hyper` refuses a malformed request line or header at parse time (400
//! before any handler runs), so a request that reaches a handler carries no
//! defects. The `headers` code stands for the missing-header-map case
//! (`remote_reason(addr, None)`, `serve/tests/test_image_sources.py` 179), and
//! the malformed-line test of `test_a_malformed_line_cannot_hide_a_proxys_header`
//! (278-290) is answered by hyper's 400 instead of the policy's `headers`:
//! either way the proxy's header never makes the request local.

use std::net::{IpAddr, SocketAddr};

use axum::http::{header, HeaderMap, HeaderName};
use flowtilla_engine::media::Why;

/// The proxies' own headers (`serve/security.py` 13-16): ordinary clients send
/// none of them.
const FORWARDING_HEADERS: [&str; 16] = [
    "forwarded",
    "via",
    "x-real-ip",
    "x-client-ip",
    "client-ip",
    "true-client-ip",
    "x-cluster-client-ip",
    "cf-connecting-ip",
    "fastly-client-ip",
    "x-originating-ip",
    "x-remote-ip",
    "x-remote-addr",
    "x-host",
    "x-proxyuser-ip",
    "wl-proxy-client-ip",
    "proxy-connection",
];

/// The proxies' header prefixes (`serve/security.py` 17-18).
const FORWARDING_PREFIXES: [&str; 8] = [
    "x-forwarded-",
    "x-original-",
    "x-envoy-",
    "x-amzn-",
    "x-azure-",
    "x-appengine-",
    "cf-",
    "tailscale-",
];

/// `security.py` 178-183 `peer_of`: the socket peer's address as text; `""`
/// when there is none.
#[must_use]
pub fn peer_of(peer: Option<SocketAddr>) -> String {
    peer.map_or_else(String::new, |peer| peer.ip().to_string())
}

/// `security.py` 186-192 `loopback_peer`: `127.0.0.0/8`, `::1` or an IPv4-mapped
/// `::ffff:127.x`; anything else, this machine's LAN address too, is not.
#[must_use]
pub fn loopback_peer(address: &str) -> bool {
    let Ok(ip) = address.parse::<IpAddr>() else {
        return false;
    };
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        // Python's `(ip.ipv4_mapped or ip).is_loopback`: the mapped form is
        // judged as the v4 address it carries.
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(v6.is_loopback(), |v4| v4.is_loopback()),
    }
}

/// `security.py` 80-93 `host_name`: the lowercase name of a Host header or
/// origin `host[:port]` (`"[::1]:8095"` -> `"::1"`); `""` when malformed.
///
/// `rust_differs` (documented): the Python's `str.isdigit`/`str.isalnum` read
/// Unicode digits and letters; this port reads ASCII digits for the port and
/// Unicode-alphanumeric for the name's characters, so a Host carrying a
/// Unicode-digit port is refused here where the Python would read it. A Host
/// header carries one in no real client.
fn host_name(value: &str) -> String {
    let v = value.trim().to_lowercase();
    if let Some(rest) = v.strip_prefix('[') {
        let Some((name, after)) = rest.split_once(']') else {
            return String::new();
        };
        // `sep and (not rest or (rest[:1] == ":" and rest[1:].isdigit()))`
        if after.is_empty()
            || (after.starts_with(':') && !after[1..].is_empty() && after[1..].bytes().all(|b| b.is_ascii_digit()))
        {
            return name.to_string();
        }
        return String::new();
    }
    let mut v = v.as_str();
    if v.matches(':').count() == 1 {
        // The count above leaves exactly one colon, so the split always stands.
        let Some((name, port)) = v.split_once(':') else {
            return String::new();
        };
        if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
            return String::new();
        }
        v = name;
    } else if v.contains(':') {
        // a bare IPv6 address
        return v.to_string();
    }
    let v = v.trim_end_matches('.');
    if v.is_empty()
        || !v
            .chars()
            .all(|c| c.is_alphanumeric() || c == '-' || c == '.' || c == '_')
    {
        String::new()
    } else {
        v.to_string()
    }
}

/// `security.py` 195-198 `_loopback_host`: a Host value only a client of this
/// machine sends. Any other name fails, which also covers a rebinding page.
fn loopback_host(host: &str) -> bool {
    let name = host_name(host);
    name == "localhost" || loopback_peer(&name) || name == "0.0.0.0" || name == "::"
}

/// `security.py` 201-221 `remote_reason`: `None` when a request is provably
/// from this machine, else why not. The check order is the Python's: the peer
/// first (`no-peer`, then `peer`), then the headers (`headers`,
/// `forwarded`), then Host (`host`), then Origin and Sec-Fetch-Site (`origin`).
///
/// `headers` is `None` only where a caller holds no header map at all - a
/// served request always carries one (the module doc's `rust_differs`).
#[must_use]
pub fn remote_reason(peer: Option<SocketAddr>, headers: Option<&HeaderMap>) -> Option<Why> {
    let Some(peer) = peer else {
        return Some(Why::NoPeer);
    };
    if !loopback_peer(&peer_of(Some(peer))) {
        return Some(Why::Peer);
    }
    let Some(headers) = headers else {
        return Some(Why::Headers);
    };
    // `names = [k.lower().replace("_", "-") for k in headers.keys()]`: a header
    // name with underscores reads the same as its dashed spelling.
    let forwarded = headers.keys().any(|name: &HeaderName| {
        let normalised = name.as_str().to_lowercase().replace('_', "-");
        FORWARDING_HEADERS.contains(&normalised.as_str())
            || FORWARDING_PREFIXES.iter().any(|prefix| normalised.starts_with(prefix))
    });
    if forwarded {
        return Some(Why::Forwarded);
    }
    // `hosts = headers.get_all("Host") or []`: exactly one, and a loopback name.
    let hosts: Vec<_> = headers.get_all(header::HOST).into_iter().collect();
    if hosts.len() != 1 || !hosts[0].to_str().is_ok_and(loopback_host) {
        return Some(Why::Host);
    }
    // Any Origin, or a Sec-Fetch-Site other than `none`.
    let origin = headers.get_all(header::ORIGIN).into_iter().next().is_some()
        || headers
            .get_all(HeaderName::from_static("sec-fetch-site"))
            .into_iter()
            .any(|value| value.to_str().map_or(true, |v| !v.trim().eq_ignore_ascii_case("none")));
    if origin {
        return Some(Why::Origin);
    }
    None
}

#[cfg(test)]
mod tests {
    #![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

    use super::*;
    use axum::http::HeaderValue;

    fn addr(text: &str) -> Option<SocketAddr> {
        text.parse::<SocketAddr>()
            .ok()
            .or_else(|| text.parse::<IpAddr>().ok().map(|ip| SocketAddr::new(ip, 1)))
    }

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (name, value) in pairs {
            map.insert(
                HeaderName::from_bytes(name.as_bytes()).expect("header name"),
                HeaderValue::from_str(value).expect("header value"),
            );
        }
        map
    }

    /// `serve/tests/test_image_sources.py` 167-173 `test_table`: the loopback
    /// peer table, verbatim.
    #[test]
    fn the_loopback_peer_table() {
        for address in [
            "127.0.0.1",
            "127.0.0.2",
            "127.255.255.254",
            "::1",
            "0:0:0:0:0:0:0:1",
            "::ffff:127.0.0.1",
            "::ffff:7f00:1",
            "::ffff:127.9.9.9",
        ] {
            assert!(loopback_peer(address), "{address}");
        }
        for address in [
            "10.0.0.1",
            "192.168.2.205",
            "172.17.0.1",
            "169.254.169.254",
            "::ffff:10.0.0.1",
            "0.0.0.0",
            "::",
            "::127.0.0.1",
            "fe80::1",
            "2001:db8::1",
            "",
            "localhost",
            "127.0.0.1.evil",
            "127.1",
        ] {
            assert!(!loopback_peer(address), "{address}");
        }
    }

    /// `test_image_sources.py` 175-180 `test_no_peer_is_remote`: no peer is
    /// remote, a loopback peer with no headers is `headers`, and a plain
    /// loopback request is local.
    #[test]
    fn no_peer_is_remote_and_a_plain_loopback_request_is_local() {
        // Python's empty peer forms (None, (), "", ("",), [None]) all read as
        // no-peer through `peer_of`; a Rust caller holds no peer as `None`.
        assert_eq!(remote_reason(None, Some(&headers(&[]))), Some(Why::NoPeer));
        assert_eq!(remote_reason(None, None), Some(Why::NoPeer));
        let peer = addr("127.0.0.1").expect("the peer");
        assert_eq!(remote_reason(Some(peer), None), Some(Why::Headers));
        assert_eq!(
            remote_reason(Some(peer), Some(&headers(&[("Host", "127.0.0.1:1")]))),
            None,
            "a plain loopback request is local"
        );
    }

    /// `test_image_sources.py` 182-192 `test_host_values`: the Host table,
    /// verbatim - loopback names pass, every other name is `host`, and a
    /// request with no Host or two Hosts is `host` too.
    #[test]
    fn the_host_values_table() {
        let peer = addr("127.0.0.1").expect("the peer");
        for host in [
            "127.0.0.1:8080",
            "localhost:8080",
            "LOCALHOST",
            "[::1]:8080",
            "127.0.0.2",
            "0.0.0.0:8080",
            "[::ffff:127.0.0.1]:1",
        ] {
            let map = headers(&[("Host", host)]);
            assert_eq!(remote_reason(Some(peer), Some(&map)), None, "{host}");
        }
        for host in [
            "box.tailnet.ts.net",
            "192.168.2.205:8080",
            "evil.example",
            "foo.localhost",
            "localhost.evil.example",
            "127.0.0.1.nip.io",
            "",
            "a b",
        ] {
            let map = headers(&[("Host", host)]);
            assert_eq!(remote_reason(Some(peer), Some(&map)), Some(Why::Host), "{host}");
        }
        // No Host at all, and two Hosts: both `host`.
        assert_eq!(remote_reason(Some(peer), Some(&headers(&[]))), Some(Why::Host));
        let mut two = HeaderMap::new();
        two.append(header::HOST, HeaderValue::from_static("127.0.0.1"));
        two.append(header::HOST, HeaderValue::from_static("127.0.0.1"));
        assert_eq!(remote_reason(Some(peer), Some(&two)), Some(Why::Host));
    }

    /// `test_image_sources.py` 258-269 `test_each_forwarding_header_makes_a_request_remote`:
    /// every forwarding header, in every spelling the test lists, at every
    /// value - including the empty one.
    #[test]
    fn each_forwarding_header_makes_a_request_remote() {
        let forwarding = [
            "Forwarded",
            "X-Forwarded-For",
            "X-Forwarded-Host",
            "X-Forwarded-Proto",
            "X-Forwarded-Port",
            "X-Forwarded-Server",
            "X-Real-IP",
            "Via",
            "True-Client-IP",
            "CF-Connecting-IP",
            "CF-Ray",
            "Fastly-Client-IP",
            "X-Client-IP",
            "X-Cluster-Client-IP",
            "Client-IP",
            "X-Original-Forwarded-For",
            "X-Envoy-External-Address",
            "X-Amzn-Trace-Id",
            "Tailscale-User-Login",
            "x-forwarded-for",
            "X_Forwarded_For",
            "Proxy-Connection",
        ];
        let peer = addr("127.0.0.1").expect("the peer");
        for name in forwarding {
            for value in ["203.0.113.9", "127.0.0.1", "localhost", ""] {
                let map = headers(&[("Host", "127.0.0.1"), (name, value)]);
                assert_eq!(
                    remote_reason(Some(peer), Some(&map)),
                    Some(Why::Forwarded),
                    "{name}: {value:?}"
                );
            }
        }
    }

    /// `test_image_sources.py` 271-276 `test_header_cannot_grant_local`: a
    /// non-loopback peer stays remote whatever the headers say.
    #[test]
    fn headers_cannot_grant_local() {
        let peer = addr("203.0.113.9").expect("the peer");
        for name in ["X-Forwarded-For", "X-Real-IP", "Forwarded"] {
            let map = headers(&[("Host", "127.0.0.1"), (name, "127.0.0.1")]);
            assert_eq!(remote_reason(Some(peer), Some(&map)), Some(Why::Peer), "{name}");
        }
        let map = headers(&[
            ("Host", "127.0.0.1"),
            ("Origin", "http://127.0.0.1"),
            ("Sec-Fetch-Site", "same-origin"),
        ]);
        assert_eq!(remote_reason(Some(peer), Some(&map)), Some(Why::Peer));
    }

    /// `test_image_sources.py` 297-306 `test_ordinary_clients_stay_local`: the
    /// SDK, Anthropic and curl header sets stay local.
    #[test]
    fn ordinary_clients_stay_local() {
        let peer = addr("127.0.0.1").expect("the peer");
        let sdk = [
            ("User-Agent", "OpenAI/Python 2.1.0"),
            ("Accept", "application/json"),
            ("Authorization", "Bearer unused"),
            ("X-Stainless-Lang", "python"),
            ("X-Stainless-Package-Version", "2.1.0"),
            ("X-Stainless-OS", "Linux"),
            ("X-Stainless-Arch", "x64"),
            ("X-Stainless-Runtime", "CPython"),
            ("X-Stainless-Runtime-Version", "3.12"),
            ("X-Stainless-Retry-Count", "0"),
            ("Connection", "keep-alive"),
            ("Accept-Encoding", "gzip, deflate"),
            ("Host", "127.0.0.1:8080"),
        ];
        let anthropic = [
            ("User-Agent", "Anthropic/Python 0.5"),
            ("anthropic-version", "2023-06-01"),
            ("x-api-key", "k"),
            ("Host", "localhost:8080"),
        ];
        let curl = [("User-Agent", "curl/8.5"), ("Accept", "*/*"), ("Host", "127.0.0.1")];
        for set in [sdk.as_slice(), anthropic.as_slice(), curl.as_slice()] {
            let map = headers(set);
            assert_eq!(remote_reason(Some(peer), Some(&map)), None);
        }
    }

    /// `test_image_sources.py` 323-372 the BrowserPages group, in its pure
    /// half: any Origin is `origin`, a Sec-Fetch-Site other than `none` is
    /// `origin`, and the server's own page is remote too.
    #[test]
    fn browser_pages_are_remote() {
        let peer = addr("127.0.0.1").expect("the peer");
        // Another site's page (323-328).
        let evil = headers(&[
            ("Host", "127.0.0.1"),
            ("Origin", "https://evil.example"),
            ("Sec-Fetch-Site", "cross-site"),
            ("Sec-Fetch-Mode", "cors"),
        ]);
        assert_eq!(remote_reason(Some(peer), Some(&evil)), Some(Why::Origin));
        // The origin forms (330-336): every one is remote, the empty included.
        for origin in [
            "https://evil.example",
            "http://localhost:3000",
            "http://127.0.0.1:9999",
            "null",
            "chrome-extension://abcdef",
            "app://.",
            "",
        ] {
            let map = headers(&[("Host", "127.0.0.1"), ("Origin", origin)]);
            assert_eq!(remote_reason(Some(peer), Some(&map)), Some(Why::Origin), "{origin:?}");
        }
        // Fetch metadata alone (338-342): every value but `none` is remote.
        for value in ["cross-site", "same-site", "same-origin", "weird", ""] {
            let map = headers(&[("Host", "127.0.0.1"), ("Sec-Fetch-Site", value)]);
            assert_eq!(remote_reason(Some(peer), Some(&map)), Some(Why::Origin), "{value:?}");
        }
        // A desktop app's main process (344-348): `none` and nothing else stays
        // local.
        let desktop = headers(&[
            ("Host", "127.0.0.1"),
            ("Sec-Fetch-Site", "none"),
            ("Sec-Fetch-Mode", "no-cors"),
            ("Sec-Fetch-Dest", "empty"),
        ]);
        assert_eq!(remote_reason(Some(peer), Some(&desktop)), None);
        // A desktop app's pages (350-358): any Origin, whatever else it says.
        for set in [
            vec![
                ("Host", "127.0.0.1"),
                ("Origin", "app://bundle"),
                ("Sec-Fetch-Site", "none"),
            ],
            vec![
                ("Host", "127.0.0.1"),
                ("Origin", "app://bundle"),
                ("Sec-Fetch-Site", "cross-site"),
            ],
            vec![
                ("Host", "127.0.0.1"),
                ("Origin", "null"),
                ("Sec-Fetch-Site", "cross-site"),
            ],
            vec![("Host", "127.0.0.1"), ("Sec-Fetch-Site", "cross-site")],
            vec![("Host", "127.0.0.1"), ("Sec-Fetch-Site", "none"), ("Origin", "")],
        ] {
            let map = headers(&set);
            assert_eq!(remote_reason(Some(peer), Some(&map)), Some(Why::Origin));
        }
        // The server's own page (366-372): remote too - an XSS in it must not
        // become a file read.
        let own = headers(&[
            ("Host", "127.0.0.1:8080"),
            ("Origin", "http://127.0.0.1:8080"),
            ("Sec-Fetch-Site", "same-origin"),
            ("Sec-Fetch-Mode", "cors"),
            ("Referer", "http://127.0.0.1:8080/"),
        ]);
        assert_eq!(remote_reason(Some(peer), Some(&own)), Some(Why::Origin));
        // The rebinding page (390-394): its Host is not a loopback name, so the
        // Host check gives it away even with its Origin agreeing.
        let page = headers(&[
            ("Host", "evil.example:8080"),
            ("Origin", "http://evil.example:8080"),
            ("Sec-Fetch-Site", "same-origin"),
        ]);
        assert_eq!(remote_reason(Some(peer), Some(&page)), Some(Why::Host));
    }

    /// `peer_of` (178-183): the address as text, "" when there is none.
    #[test]
    fn peer_of_reads_the_address_as_text() {
        assert_eq!(peer_of(None), "");
        assert_eq!(peer_of(addr("127.0.0.1")), "127.0.0.1");
        assert_eq!(peer_of(addr("::1")), "::1");
        assert_eq!(peer_of(addr("::ffff:127.0.0.1")), "::ffff:127.0.0.1");
    }
}
