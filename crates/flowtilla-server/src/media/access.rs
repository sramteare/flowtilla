//! The operator's image-source settings and the per-request fold of them
//! (`MV1b` slice 1).
//!
//! * [`image_sources_of`] - `serve/engine/image_source.py` 116-125: the
//!   `--image-url-host`/`--image-dir`/`--image-remote-only` settings as a
//!   checked [`ImageSources`], a bad entry a refusal in the Python's own words.
//!   The Python runs it in `main` before the server listens
//!   (`serve/server.py:632-635`); so does `flowtilla-server`'s `main`.
//! * [`parse_url_host`] - `image_source.py` 101-113 with `_canonical_host`
//!   128-132: one `--image-url-host` entry, `HOST` or `HOST:PORT` (`[ADDR]` for
//!   IPv6), as `(host, port)`. No wildcards; an IP is canonicalised the way
//!   Python's `ipaddress` writes it (Rust's `IpAddr` parses and prints the same
//!   grammar for every form the Python's accepts - leading zeros and the short
//!   `127.1` form refused by both).
//! * [`request_access`] - `serve/handler.py` 320-323 `_image_access`: the
//!   operator policy with the request's own connection folded in - `remote-only`
//!   first, then [`remote_reason`](super::peer::remote_reason), `local` true
//!   exactly when no reason stands, and the peer's address as text.
//! * [`reject_image_options_without_vision`] - `serve/server.py:628-630`: the
//!   start-up gate, image options given with every model's vision off.
//!
//! The Python checks a `--image-url-host` entry a second time at PARSE time
//! (its argparse type `serve/config.py:665-671`, the refusal of
//! `test_image_sources.py::Options::test_bad_flags`); this build checks the
//! entries once, here at start-up, where the Python's `image_sources_of` checks
//! them too - the command line and the config file's `"server"` section read
//! through the same merge (`flowtilla-config`'s `model_settings`), so both
//! paths answer the same refusal at the same point.

use std::net::SocketAddr;
use std::path::PathBuf;

use axum::http::HeaderMap;
use flowtilla_config::cli::ModelSettings;
use flowtilla_engine::basalt::argv::{vision_of_mode, Vision};
use flowtilla_engine::media::{ImageSources, Why};
use flowtilla_models::pyfmt::py_repr_str;

use super::peer::{peer_of, remote_reason};

/// The refusal `image_source.py` 107 and 112 raise: the entry as given, in
/// Python's `repr`.
fn entry_refusal(text: &str) -> String {
    format!("expected HOST or HOST:PORT, not {}", py_repr_str(text))
}

/// `image_source.py` 45's `_ENTRY` (`(\[[0-9a-f:.]+\]|[a-z0-9._-]+)(?::([0-9]{1,5}))?`)
/// as a hand-rolled fullmatch over the lowercased entry: the host part, then an
/// optional 1-to-5-digit port, then nothing. `None` where the regex does not
/// fullmatch.
fn split_entry(low: &str) -> Option<(&str, Option<&str>)> {
    let host: &str = if let Some(rest) = low.strip_prefix('[') {
        let end = rest.find(']')?;
        let inner = &rest[..end];
        if inner.is_empty() || !inner.bytes().all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'.') {
            return None;
        }
        &low[..end + 2]
    } else {
        let end = low
            .find(|c: char| !(c.is_ascii_lowercase() || c.is_ascii_digit() || c == '.' || c == '_' || c == '-'))
            .unwrap_or(low.len());
        if end == 0 {
            return None;
        }
        &low[..end]
    };
    let rest = &low[host.len()..];
    if rest.is_empty() {
        return Some((host, None));
    }
    let port = rest.strip_prefix(':')?;
    if port.is_empty() || port.len() > 5 || !port.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((host, Some(port)))
}

/// `image_source.py` 128-132 `_canonical_host`: an IP literal as Python's
/// `ipaddress` writes it, any other name as it stands.
fn canonical_host(host: &str) -> String {
    host.parse::<std::net::IpAddr>()
        .map_or_else(|_| host.to_string(), |ip| ip.to_string())
}

/// `image_source.py` 101-113 `parse_url_host`: a `--image-url-host` entry,
/// `HOST` or `HOST:PORT` (`[ADDR]` for IPv6), as `(host, port)`. No wildcards;
/// a leading, trailing or doubled dot, an empty host, a port outside
/// `0 < port < 65536` and an unparsable IPv6 literal are the Python's
/// `ValueError`.
///
/// # Errors
/// The Python's `ValueError` text (`image_source.py` 107, 112).
pub fn parse_url_host(text: &str) -> Result<(String, Option<u16>), String> {
    let low = text.trim().to_lowercase();
    let Some((host_raw, port_raw)) = split_entry(&low) else {
        return Err(entry_refusal(text));
    };
    let port = match port_raw {
        None => None,
        Some(port) => {
            let n: u32 = port.parse().unwrap_or(u32::MAX);
            if !(0 < n && n < 65_536) {
                return Err(entry_refusal(text));
            }
            // The range check above leaves the value inside u16's range.
            #[allow(clippy::cast_possible_truncation, reason = "0 < n < 65536 checked above")]
            Some(n as u16)
        }
    };
    // The dot rules read the host as the entry wrote it, brackets included
    // (`image_source.py` 106: `host[0] == "." or host[-1] == "." or ".." in
    // host`), so `[::..]` is refused by the doubled dot before the IPv6 parse
    // ever sees it - the same text either way.
    if !host_raw.starts_with('[') && (host_raw.starts_with('.') || host_raw.ends_with('.') || host_raw.contains("..")) {
        return Err(entry_refusal(text));
    }
    let host = if let Some(inner) = host_raw.strip_prefix('[').and_then(|h| h.strip_suffix(']')) {
        inner
            .parse::<std::net::Ipv6Addr>()
            .map_err(|_| entry_refusal(text))?
            .to_string()
    } else {
        host_raw.to_string()
    };
    Ok((canonical_host(&host), port))
}

/// `os.path.expanduser` as this workspace reads it (`flowtilla-config`'s
/// `schema.rs` `expanduser`, the one the config file's own `image-dir`
/// entries went through at load): a leading `~` as the home directory. The
/// Python's `os.path.expanduser` also reads `~user`; a config file's entries
/// are already expanded here, and a command line's `~user` form is not a form
/// this server has ever read.
fn expanduser(item: &str) -> PathBuf {
    let home = std::env::var("HOME").ok();
    match (home, item) {
        (Some(home), "~") => PathBuf::from(home),
        (Some(home), rest) => match rest.strip_prefix("~/") {
            Some(tail) => PathBuf::from(home).join(tail),
            None => PathBuf::from(item),
        },
        (None, _) => PathBuf::from(item),
    }
}

/// `image_source.py` 116-125 `image_sources_of`: the operator's settings -
/// `--image-url-host`, `--image-dir`, `--image-remote-only` - as the checked
/// [`ImageSources`]. Every directory is `expanduser`ed and resolved to its real
/// path, and must be a directory; every host entry is [`parse_url_host`];
/// duplicates fall out (the Python's `dict.fromkeys`, first seen first).
///
/// # Errors
/// The Python's `ValueError` text: `--image-dir {d}: not a directory`
/// (`image_source.py` 122) or the entry refusal above.
pub fn image_sources_of(hosts: &[&str], dirs: &[&str], remote_only: bool) -> Result<ImageSources, String> {
    let mut url_hosts: Vec<(String, Option<u16>)> = Vec::new();
    for host in hosts {
        let parsed = parse_url_host(host)?;
        if !url_hosts.contains(&parsed) {
            url_hosts.push(parsed);
        }
    }
    let mut real_dirs: Vec<PathBuf> = Vec::new();
    for dir in dirs {
        let expanded = expanduser(dir);
        // `os.path.realpath` then `os.path.isdir`: a path that does not exist
        // cannot be resolved, and one that is not a directory is refused - the
        // Python's two steps answer the same text.
        let real = std::fs::canonicalize(&expanded).map_err(|_| format!("--image-dir {dir}: not a directory"))?;
        if !real.is_dir() {
            return Err(format!("--image-dir {dir}: not a directory"));
        }
        if !real_dirs.contains(&real) {
            real_dirs.push(real);
        }
    }
    Ok(ImageSources {
        url_hosts,
        dirs: real_dirs,
        remote_only,
        ..ImageSources::default()
    })
}

/// `handler.py` 320-323 `_image_access`: what one request may name, from its
/// own connection. `remote-only` wins over the connection's own reason; the
/// peer's address rides as text whatever the reason; `local` is true exactly
/// when no reason stands (Python's `local=not why`, its `""` reading as this
/// port's `None`).
#[must_use]
pub fn request_access(operator: &ImageSources, peer: Option<SocketAddr>, headers: Option<&HeaderMap>) -> ImageSources {
    let why = if operator.remote_only {
        Some(Why::RemoteOnly)
    } else {
        remote_reason(peer, headers)
    };
    ImageSources {
        url_hosts: operator.url_hosts.clone(),
        dirs: operator.dirs.clone(),
        remote_only: operator.remote_only,
        local: why.is_none(),
        why,
        peer: peer_of(peer),
    }
}

/// `serve/server.py:628-630`: `--image-url-host` or `--image-dir` given with
/// every model's vision off (every placement variant of every model, the
/// Python's `placement_variants`) and no mock engine, is a refused start:
/// image input is off, so the options name sources nothing can read.
///
/// # Errors
/// The Python's `fail()` text.
pub fn reject_image_options_without_vision(settings: &[ModelSettings]) -> Result<(), String> {
    let Some(first) = settings.first() else {
        return Ok(());
    };
    if first.image_url_host().is_empty() && first.image_dir().is_empty() {
        return Ok(());
    }
    if first.args.mock_engine {
        return Ok(());
    }
    for model in settings {
        // `placement_variants(a)` (`serve/server.py:193-203`): the entry's
        // variants, or the entry itself when it has none.
        let variants: &[ModelSettings] = if model.variants.is_empty() {
            std::slice::from_ref(model)
        } else {
            &model.variants
        };
        for variant in variants {
            // The argparse default is `"off"` (`serve/config.py:754`), and the
            // mode the Python compares is the parsed setting's: `vision_of_mode`
            // reads the same words (`argv.rs`'s port of `vision_mode`).
            let vision = variant.get("--vision").map_or(Vision::Off, vision_of_mode);
            if vision != Vision::Off {
                return Ok(());
            }
        }
    }
    Err("--image-url-host and --image-dir need --vision (image input is off)".to_string())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

    use super::*;
    use std::fs;

    fn tmp(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("flowtilla_mv1b_{tag}"))
    }

    /// `test_image_sources.py` 1799-1803 `test_bad_flags`: the entries the
    /// Python's argparse type refuses - a URL, a wildcard, a non-digit port.
    #[test]
    fn bad_host_entries_are_refused() {
        for text in [
            "https://a.example/x",
            "*.a.example",
            "a.example:http",
            "",
            "a..b",
            ".a",
            "a.",
            "a.example:0",
            "a.example:65536",
            "a.example:99999",
            "[not-ipv6]",
            "[::1]x",
            "a b",
            "a.example:8080:9090",
            // A bare IPv6 literal: the entry regex (`image_source.py` 45) takes
            // IPv6 only in brackets.
            "::ffff:127.0.0.1",
        ] {
            let error = parse_url_host(text).expect_err(text);
            assert_eq!(
                error,
                format!("expected HOST or HOST:PORT, not {}", py_repr_str(text)),
                "{text}"
            );
        }
    }

    /// `test_image_sources.py` 769-801 `AllowedHosts::test_entries` and 829-834
    /// `test_case_of_the_host_does_not_matter`, in the parse half: the entries
    /// read as `(host, port)`, case-folded, IP literals canonicalised, bare
    /// entries portless.
    #[test]
    fn good_host_entries_parse() {
        assert_eq!(
            parse_url_host("a.example").expect("a name"),
            ("a.example".to_string(), None)
        );
        assert_eq!(
            parse_url_host("b.example:81").expect("a port"),
            ("b.example".to_string(), Some(81))
        );
        assert_eq!(
            parse_url_host("A.EXAMPLE:81").expect("a case"),
            ("a.example".to_string(), Some(81))
        );
        assert_eq!(
            parse_url_host(" 127.0.0.1:8080 ").expect("spaces"),
            ("127.0.0.1".to_string(), Some(8080))
        );
        assert_eq!(parse_url_host("[::1]").expect("IPv6"), ("::1".to_string(), None));
        assert_eq!(
            parse_url_host("[::1]:8080").expect("IPv6 port"),
            ("::1".to_string(), Some(8080))
        );
        assert_eq!(
            parse_url_host("[0:0:0:0:0:0:0:1]").expect("the long form"),
            ("::1".to_string(), None)
        );
        assert_eq!(
            parse_url_host("[::ffff:127.0.0.1]").expect("a mapped literal"),
            ("::ffff:127.0.0.1".to_string(), None)
        );
        assert_eq!(
            parse_url_host("a.example:00080").expect("a padded port"),
            ("a.example".to_string(), Some(80))
        );
        assert_eq!(
            parse_url_host("a.example:65535").expect("the top port"),
            ("a.example".to_string(), Some(65535))
        );
        // The doubled-dot rule reads the bracketed host as written too
        // (`image_source.py` 106).
        assert!(parse_url_host("[::..]").is_err());
    }

    /// `test_image_sources.py` 1814-1816 `test_a_missing_directory` and
    /// 1818-1820 `test_directory_is_resolved`: a directory that is not there is
    /// refused in the Python's words; one that is arrives as its real path.
    #[test]
    fn directories_are_resolved_and_checked() {
        let error = image_sources_of(&[], &["no-such-dir-here"], false).expect_err("missing");
        assert_eq!(error, "--image-dir no-such-dir-here: not a directory");

        let dir = tmp("dirs");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create");
        let sources = image_sources_of(&[], &[dir.to_str().expect("utf8")], false).expect("the directory");
        assert_eq!(sources.dirs, vec![fs::canonicalize(&dir).expect("real")]);
        // A file is not a directory.
        let file = tmp("a-file");
        fs::write(&file, b"x").expect("write");
        let error = image_sources_of(&[], &[file.to_str().expect("utf8")], false).expect_err("a file");
        assert_eq!(
            error,
            format!("--image-dir {}: not a directory", file.to_str().expect("utf8"))
        );
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_file(&file);
    }

    /// `test_image_sources.py` 1846-1849 `test_the_default_policy_allows_nothing`
    /// and 427-431 `test_off_by_default`: the policy reads the settings, and
    /// unset reads as nothing allowed and not remote-only.
    #[test]
    fn the_policy_reads_the_settings_and_duplicates_fall_out() {
        let bare = image_sources_of(&[], &[], false).expect("nothing given");
        assert_eq!(bare, ImageSources::default());
        assert!(!bare.remote_only);

        let dir = tmp("dedupe");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create");
        let real = fs::canonicalize(&dir).expect("real");
        // The same directory twice and the same host in two spellings: one
        // entry each, first seen first (`dict.fromkeys`, 124).
        let sources = image_sources_of(
            &["a.example", "A.EXAMPLE", "b.example:81"],
            &[dir.to_str().expect("utf8"), real.to_str().expect("utf8")],
            true,
        )
        .expect("the settings");
        assert_eq!(
            sources.url_hosts,
            vec![("a.example".to_string(), None), ("b.example".to_string(), Some(81))]
        );
        assert_eq!(sources.dirs, vec![real]);
        assert!(sources.remote_only);
        let _ = fs::remove_dir_all(&dir);
    }

    /// `handler.py` 320-323 `_image_access` through `RemoteOnly`
    /// (`test_image_sources.py` 407-431): `--image-remote-only` makes every
    /// request remote whatever its connection says, and the peer still rides.
    #[test]
    fn remote_only_makes_every_request_remote() {
        let operator = ImageSources {
            remote_only: true,
            ..ImageSources::default()
        };
        let peer: Option<SocketAddr> = "127.0.0.1:1".parse().ok();
        let mut headers = axum::http::HeaderMap::new();
        headers.insert(
            axum::http::header::HOST,
            axum::http::HeaderValue::from_static("127.0.0.1"),
        );
        let access = request_access(&operator, peer, Some(&headers));
        assert!(!access.local);
        assert_eq!(access.why, Some(Why::RemoteOnly));
        assert_eq!(access.peer, "127.0.0.1");
        // The default policy is remote with nothing allowed: a local-looking
        // request still reads no file and fetches no URL until the operator
        // allows one.
        let plain = request_access(&ImageSources::default(), peer, Some(&headers));
        assert!(plain.local, "a plain loopback request is local");
        assert_eq!(plain.why, None);
        assert_eq!(plain.peer, "127.0.0.1");
    }

    /// One model's settings as the gate reads them: its merged words (the
    /// `--vision` as given), its mock-engine switch.
    fn one_model(vision: Option<&str>, mock_engine: bool) -> ModelSettings {
        let mut argv = Vec::new();
        if let Some(word) = vision {
            argv.push("--vision".to_string());
            argv.push(word.to_string());
        }
        ModelSettings {
            args: flowtilla_config::cli::ServerArgs {
                mock_engine,
                ..Default::default()
            },
            argv,
            ..model_settings_tail()
        }
    }

    /// The fields [`one_model`] does not name: nothing else the gate reads.
    fn model_settings_tail() -> ModelSettings {
        ModelSettings {
            args: flowtilla_config::cli::ServerArgs::default(),
            path: None,
            argv: Vec::new(),
            file_words: Vec::new(),
            cli_words: Vec::new(),
            cli_source: Vec::new(),
            skipped: Vec::new(),
            placements: Vec::new(),
            variants: Vec::new(),
            placement_group: None,
            from_shape: false,
            engine_bin_cli_ignored: None,
        }
    }

    /// `serve/server.py:628-630`: the gate refuses image options with every
    /// model's vision off, passes with one model on, passes with the mock
    /// engine, and passes with no image options at all.
    #[test]
    fn the_vision_gate() {
        // No image options: nothing to gate.
        assert!(reject_image_options_without_vision(&[one_model(None, false)]).is_ok());
        // Image options, every model's vision off (the default): refused.
        let refused = |settings: Vec<ModelSettings>| {
            let mut settings = settings;
            // The gate reads the image options off the first model's words, as
            // the Python reads them off `a = settings[0][0]`.
            settings[0].argv.extend(["--image-dir".to_string(), "pics".to_string()]);
            reject_image_options_without_vision(&settings).expect_err("refused")
        };
        assert_eq!(
            refused(vec![one_model(None, false)]),
            "--image-url-host and --image-dir need --vision (image input is off)"
        );
        assert_eq!(
            refused(vec![one_model(Some("off"), false)]),
            "--image-url-host and --image-dir need --vision (image input is off)"
        );
        // One model with vision on: the options have something to read.
        let mut on = one_model(Some("dynamic"), false);
        on.argv.extend(["--image-dir".to_string(), "pics".to_string()]);
        assert!(reject_image_options_without_vision(&[one_model(None, false), on]).is_ok());
        // The mock engine: no refusal (Python's `not a.mock_engine`).
        let mut mocked = one_model(None, true);
        mocked.argv.extend(["--image-dir".to_string(), "pics".to_string()]);
        assert!(reject_image_options_without_vision(&[mocked]).is_ok());
        // A url-host entry alone gates the same (`a.image_url_host or
        // a.image_dir`).
        let mut host = one_model(None, false);
        host.argv
            .extend(["--image-url-host".to_string(), "a.example".to_string()]);
        assert!(reject_image_options_without_vision(&[host]).is_err());
    }
}
