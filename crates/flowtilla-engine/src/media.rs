//! The per-request media policy a generation carries: [`ImageSources`], the
//! frozen "what this request may name" record (basalt @ 0db0a4faa
//! `serve/engine/image_source.py` 76-85 `ImageSources`), and [`Why`], the seven
//! remote reasons of `serve/engine/image_source.py` 37-43 `WHY_REMOTE`.
//!
//! The policy has two halves. The OPERATOR half - `url_hosts`, `dirs`,
//! `remote_only` - is the server's settings, checked once at start-up
//! (`image_sources_of`, ported in `flowtilla-server`'s `media` module, which
//! builds this type). The REQUEST half - `local`, `why`, `peer` - is read off
//! the connection per request (`handler.py` 320-323 `_image_access`), which is
//! why the record travels on [`GenRequest`](crate::generate::GenRequest) from
//! the route to the engine: the media read (slice 2's `load_image`) enforces
//! the policy here, not at the route.
//!
//! The default is the remote policy with nothing allowed
//! (`image_source.py` 3-5: "`ImageSources()` is that remote policy with nothing
//! allowed, so a caller that passes no policy reads no file and fetches no
//! URL"): no host, no directory, `local` false, `why` `no-peer`, no peer.
//!
//! `MV1b` slice 1 carries the policy only: nothing reads a source yet (slice 2
//! owns `load_image`, the caps, the DNS pinning and the refusal texts of
//! `WHY_REMOTE`). The `Why` codes and the `peer` string are kept exactly as
//! Python spells them because the log lines and the client texts of slice 2
//! repeat them verbatim.

use std::path::PathBuf;

/// Why a request is not local: the seven keys of `WHY_REMOTE`
/// (basalt @ 0db0a4faa `serve/engine/image_source.py` 37-43). Python carries
/// the reason as a bare string and `""` for a local request; this port carries
/// it as the enum and `None` for local, and [`Why::as_str`] answers the code
/// the log line writes (`why={allowed.why}`, `image_source.py` 149).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Why {
    /// `peer`: this client is not on the server's machine.
    Peer,
    /// `no-peer`: the client's address is unknown. The default of a fresh
    /// policy (`image_source.py` 84: `why: str = "no-peer"`).
    #[default]
    NoPeer,
    /// `forwarded`: the request came through a proxy (a forwarding header).
    Forwarded,
    /// `headers`: the request's headers are malformed.
    Headers,
    /// `host`: the request's Host is not a loopback name.
    Host,
    /// `origin`: the request came from a web page.
    Origin,
    /// `remote-only`: the server treats every client as remote
    /// (`--image-remote-only`).
    RemoteOnly,
}

impl Why {
    /// The code Python writes: the `WHY_REMOTE` key itself
    /// (`serve/engine/image_source.py` 37-43, read at 147-149).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Peer => "peer",
            Self::NoPeer => "no-peer",
            Self::Forwarded => "forwarded",
            Self::Headers => "headers",
            Self::Host => "host",
            Self::Origin => "origin",
            Self::RemoteOnly => "remote-only",
        }
    }

    /// The reason text the client sees: the `WHY_REMOTE` values
    /// (`serve/engine/image_source.py` 37-43), read by the refusal builders
    /// of `basalt::vision::sources` (`image_source.py` 146-149 `_refused`).
    #[must_use]
    pub fn text(self) -> &'static str {
        match self {
            Self::Peer => "this client is not on the server's machine",
            Self::NoPeer => "the client's address is unknown",
            Self::Forwarded => "the request came through a proxy",
            Self::Headers => "the request's headers are malformed",
            Self::Host => "the request's Host is not a loopback name",
            Self::Origin => "the request came from a web page",
            Self::RemoteOnly => "the server treats every client as remote (--image-remote-only)",
        }
    }

    /// The code back: the inverse of [`Why::as_str`], `None` for a code the
    /// table has no entry for - Python's `WHY_REMOTE.get(allowed.why,
    /// WHY_REMOTE["no-peer"])` fallback reads an unknown code as `no-peer`
    /// (`serve/engine/image_source.py` 147).
    #[must_use]
    pub fn from_code(code: &str) -> Option<Self> {
        Some(match code {
            "peer" => Self::Peer,
            "no-peer" => Self::NoPeer,
            "forwarded" => Self::Forwarded,
            "headers" => Self::Headers,
            "host" => Self::Host,
            "origin" => Self::Origin,
            "remote-only" => Self::RemoteOnly,
            _ => return None,
        })
    }
}

/// What one request may name as an image or a video
/// (basalt @ 0db0a4faa `serve/engine/image_source.py` 76-85 `ImageSources`).
///
/// `url_hosts`: the `--image-url-host` entries as `(host, port or None for the
/// scheme's default)`, parsed and canonicalised at start-up. `dirs`: the
/// `--image-dir` entries as real paths. `remote_only`: no request counts as
/// local. `local`, `why` and `peer` come from the request's connection
/// (`handler.py` 320-323 `_image_access`): `local` true exactly when `why` is
/// `None` (Python's `""`), and `peer` is the socket peer's address as text
/// (`security.py` 178-183 `peer_of`), `""` when there is none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageSources {
    /// The allowed URL hosts and ports: `(host, port)`, `port` `None` for the
    /// scheme's default (80/443, `image_source.py` 504-507).
    pub url_hosts: Vec<(String, Option<u16>)>,
    /// The allowed directories, as real paths (`image_source.py` 119-123).
    pub dirs: Vec<PathBuf>,
    /// `--image-remote-only`: no request counts as local
    /// (`handler.py` 322: `remote-only` wins over the connection's own reason).
    pub remote_only: bool,
    /// The request counts as local: it may name any path or URL
    /// (`image_source.py` 3-4, 587-588).
    pub local: bool,
    /// Why the request is not local, `None` when it is (Python's `""`).
    pub why: Option<Why>,
    /// The socket peer's address as text, `""` when there is none
    /// (`security.py` 178-183 `peer_of`).
    pub peer: String,
}

impl Default for ImageSources {
    /// The remote policy with nothing allowed: a caller that passes no policy
    /// reads no file and fetches no URL
    /// (basalt @ 0db0a4faa `serve/engine/image_source.py` 3-5, 80-85: the
    /// dataclass defaults, `ImageSources()`).
    fn default() -> Self {
        Self {
            url_hosts: Vec::new(),
            dirs: Vec::new(),
            remote_only: false,
            local: false,
            why: Some(Why::NoPeer),
            peer: String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `image_source.py` 1846-1849 `test_the_default_policy_allows_nothing`:
    /// the default is remote (`local` false), allows no host and no directory,
    /// and carries `no-peer` as its reason with no peer.
    #[test]
    fn the_default_policy_allows_nothing() {
        let sources = ImageSources::default();
        assert!(!sources.local);
        assert!(sources.url_hosts.is_empty(), "no host allowed");
        assert!(sources.dirs.is_empty(), "no directory allowed");
        assert!(!sources.remote_only);
        assert_eq!(sources.why, Some(Why::NoPeer));
        assert_eq!(sources.peer, "");
    }

    /// The `WHY_REMOTE` keys, verbatim (`serve/engine/image_source.py` 37-43).
    #[test]
    fn the_why_codes_are_the_seven_remote_reasons() {
        let codes: [(&Why, &str); 7] = [
            (&Why::Peer, "peer"),
            (&Why::NoPeer, "no-peer"),
            (&Why::Forwarded, "forwarded"),
            (&Why::Headers, "headers"),
            (&Why::Host, "host"),
            (&Why::Origin, "origin"),
            (&Why::RemoteOnly, "remote-only"),
        ];
        for (why, code) in codes {
            assert_eq!(why.as_str(), code);
            assert_eq!(Why::from_code(code), Some(*why));
        }
        assert_eq!(Why::from_code("nonsense"), None);
        assert_eq!(Why::default(), Why::NoPeer);
    }
}
