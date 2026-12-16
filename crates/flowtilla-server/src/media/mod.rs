//! The per-connection image access policy (`MV1b` slice 1): which requests count
//! as local, and what the operator's `--image-dir`/`--image-url-host`/
//! `--image-remote-only` settings allow.
//!
//! The port maps three Python modules onto two files:
//!
//! * [`peer`] - `serve/security.py` 178-221 (`peer_of`, `loopback_peer`,
//!   `_loopback_host`, `remote_reason`) and the forwarding tables of
//!   `serve/security.py` 13-18: the socket peer and the headers decide whether
//!   a request is provably from this machine. Only the socket peer can make a
//!   request local; headers can only make it remote.
//! * [`access`] - `serve/engine/image_source.py` 101-132 (`parse_url_host`,
//!   `image_sources_of`, `_canonical_host`) for the operator's settings, and
//!   `serve/handler.py` 320-323 (`_image_access`) for the per-request fold of
//!   the two: the [`ImageSources`] record the engine's media read (slice 2)
//!   enforces, which travels on [`GenRequest`](flowtilla_engine::generate::GenRequest)'s
//!   `image_access`.
//!
//! The startup checks Python runs in `serve/server.py` 628-635 live here too:
//! the vision gate ([`reject_image_options_without_vision`]) and the operator
//! policy's own validation ([`image_sources_of`]), which `flowtilla-server`'s
//! `main` runs before the server listens, as the Python's `main` does.
//!
//! WHAT IS NOT HERE YET: the source READS - `load_image`, the caps, the 60 s
//! bound, the DNS pinning and the public-address tables, the directory walk and
//! the refusal/log-line hygiene of `serve/engine/image_source.py` 146-589 - are
//! slice 2's, in the engine. This module builds the policy; nothing enforces a
//! read yet.
//!
//! WINDOWS: the Python's Windows-only rules (`windows_path_refused`, the
//! `file_url_path` drive forms, the Low-integrity temp labeling) are dropped -
//! flowtilla serves Linux - with the portable `c://x`-is-a-path rule kept where
//! a scheme is parsed (slice 2's `_SCHEME`, `serve/engine/image_source.py` 44:
//! two letters at least, so `c://x` is a drive, not a scheme). Nothing here
//! parses schemes, so the rule lands with slice 2.

pub mod access;
pub mod peer;

pub use access::{image_sources_of, parse_url_host, reject_image_options_without_vision, request_access};
pub use peer::{loopback_peer, peer_of, remote_reason};
