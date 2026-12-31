//! The wire profile: which engine protocol a started engine speaks.
//!
//! The engine's version, known at READY (the `INFO engine=` word, else the
//! BUILD.json seed), picks one of the verified ranges in [`RANGES`]. A range
//! says what the wire reader may accept from its engines: the 0.10.0 range and
//! every newer range carry the `PMATCH` `:turn` reply, the older range does not
//! (the live 0.7.2 fork has no `:turn` literal). `ERR context_kv_room` is NOT a
//! version fact — the 0.7.2 fork backports it — so it stays accepted on every
//! profile. `media_cache` is an INFO fact, not a version fact: it comes from
//! the `INFO media_cache=1` word wherever the engine prints it.

use std::fmt;

use crate::basalt::metrics_agg::InfoWords;

/// One verified engine protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProtocolId {
    /// Engines from 0.0.0 up to (not including) 0.10.0.
    V07,
    /// Engines from 0.10.0 up to (not including) 0.11.0.
    V010,
    /// Engines from 0.11.0 up to (not including) 0.13.0, under the v010 rules.
    /// These engines also print an unsolicited `WAIT` heartbeat (0.11.0), which
    /// the reader must know (a separate port), and answer `LEFT`/`PHEAD`
    /// (0.12.0), commands flowtilla does not send.
    V011,
}

impl fmt::Display for ProtocolId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProtocolId::V07 => write!(f, "v07"),
            ProtocolId::V010 => write!(f, "v010"),
            ProtocolId::V011 => write!(f, "v011"),
        }
    }
}

/// One verified range: `(protocol, start, end)`, start inclusive and end
/// exclusive.
pub type VersionRange = (ProtocolId, (u32, u32, u32), (u32, u32, u32));

/// The one table of verified ranges, in version order. A version in a range
/// speaks that protocol; a version at or past the last range's end is
/// newer than every verified range.
pub const RANGES: [VersionRange; 3] = [
    (ProtocolId::V07, (0, 0, 0), (0, 10, 0)),
    (ProtocolId::V010, (0, 10, 0), (0, 11, 0)),
    (ProtocolId::V011, (0, 11, 0), (0, 13, 0)),
];

/// The start (inclusive) of the newest verified range, 0.11.0: the ranges are
/// v07 for `[0.0.0, 0.10.0)`, v010 for `[0.10.0, 0.11.0)`, and v011 for
/// `[0.11.0, 0.13.0)`. An engine at or past the newest range's end, 0.13.0, is
/// refused unless the model sets `allow-unverified-engine`. Raise the ranges
/// only after an engine-delta run and the ports it lists.
pub const VERIFIED_ENGINE_VERSION: (u32, u32, u32) = RANGES[RANGES.len() - 1].1;

/// The profile one started engine runs under, built once at READY and kept
/// for the engine's life.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // the four flags are independent facts of the engine, not states
pub struct WireProfile {
    /// The protocol the engine's version picks.
    pub protocol: ProtocolId,
    /// The version the profile was picked from, `None` for the fallback.
    pub version: Option<(u32, u32, u32)>,
    /// `PMATCH` entries may end with `:turn` (every protocol from V010 on).
    pub pmatch_turn: bool,
    /// The engine advertised `media_cache=1` in its INFO words.
    pub media_cache: bool,
    /// No version was known at READY: the newest protocol was picked.
    pub fallback: bool,
    /// Newer than every verified range, started under the model's
    /// `allow-unverified-engine` override.
    pub unverified: bool,
}

/// Why [`select`] refused: the engine's version is newer than every
/// verified range and the model did not set `allow-unverified-engine`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    /// The version the engine reported.
    pub version: (u32, u32, u32),
}

impl Refusal {
    /// The refusal's exact text for `model`: the newer-than-every-range
    /// clause plus the override hint. The single source of the refusal
    /// text — the READY handshake answers it, and the unverified warning
    /// reuses [`Self::newer_text`].
    #[must_use]
    pub fn message(&self, model: &str) -> String {
        format!(
            "{}; set allow-unverified-engine: true on model {model} to run it anyway",
            self.newer_text()
        )
    }

    /// The clause naming the reported version and the newest verified
    /// range's end, shared by the refusal and the unverified warning.
    #[must_use]
    pub fn newer_text(&self) -> String {
        let (major, minor, patch) = self.version;
        let (_, start, end) = RANGES[RANGES.len() - 1];
        format!(
            "engine {major}.{minor}.{patch} is newer than every verified version \
             (the newest verified range is {} up to, not including, {})",
            fmt_version(start),
            fmt_version(end)
        )
    }
}

/// A `(major, minor, patch)` tuple as the words say it: `0.11.0`.
fn fmt_version((major, minor, patch): (u32, u32, u32)) -> String {
    format!("{major}.{minor}.{patch}")
}

/// The one profile pick, shared by the live READY handshake and the wire
/// replay: fold the pre-READY `INFO` lines into fresh [`InfoWords`],
/// seeded with `build_json_version` (the BUILD.json `version`, `None`
/// when the caller has none - the replay passes `None`, transcripts
/// carry no BUILD.json), apply the READY `engine=` overwrite, and pick
/// by the version that holds. A transcript without `INFO engine=`
/// therefore uses the same fallback as live: the seed, else the newest
/// protocol as a `fallback`.
///
/// # Errors
/// A version newer than every verified range, unless `allow_unverified`.
pub fn profile_for(
    info_lines: &[&str],
    build_json_version: Option<serde_json::Value>,
    allow_unverified: bool,
) -> Result<WireProfile, Refusal> {
    let mut words = InfoWords::default();
    words.set_version(build_json_version.unwrap_or(serde_json::Value::Null));
    for line in info_lines {
        words.update_line(line);
    }
    words.engine_override();
    let parsed = words
        .ready_version()
        .as_deref()
        .and_then(crate::basalt::wire::engine_version);
    select(parsed, &words, allow_unverified)
}

/// Pick the profile for an engine whose version (the INFO `engine=` word,
/// else the BUILD.json seed, else `None`) is `version`: a version in a
/// verified range picks that range's protocol, a newer version is a
/// [`Refusal`] unless `allow_unverified` (then the newest protocol,
/// `unverified`), and no version picks the newest protocol as a `fallback`.
/// `pmatch_turn` is true for every protocol but V07; `media_cache` comes from the
/// INFO words, on every protocol.
///
/// # Errors
/// A version newer than every verified range, unless `allow_unverified`.
pub fn select(
    version: Option<(u32, u32, u32)>,
    info: &InfoWords,
    allow_unverified: bool,
) -> Result<WireProfile, Refusal> {
    let media_cache = media_cache_of(info);
    let Some(version) = version else {
        let (protocol, _, _) = RANGES[RANGES.len() - 1];
        return Ok(WireProfile {
            protocol,
            version: None,
            pmatch_turn: protocol != ProtocolId::V07,
            media_cache,
            fallback: true,
            unverified: false,
        });
    };
    for &(protocol, start, end) in &RANGES {
        if start <= version && version < end {
            return Ok(WireProfile {
                protocol,
                version: Some(version),
                pmatch_turn: protocol != ProtocolId::V07,
                media_cache,
                fallback: false,
                unverified: false,
            });
        }
    }
    // Newer than every range (older than every range cannot happen: V07
    // starts at 0.0.0).
    if !allow_unverified {
        return Err(Refusal { version });
    }
    let (protocol, _, _) = RANGES[RANGES.len() - 1];
    Ok(WireProfile {
        protocol,
        version: Some(version),
        pmatch_turn: protocol != ProtocolId::V07,
        media_cache,
        fallback: false,
        unverified: true,
    })
}

/// Whether the INFO words carry `media_cache=1` (an integer 1, or its
/// string form).
fn media_cache_of(info: &InfoWords) -> bool {
    match info.map().get("media_cache") {
        Some(serde_json::Value::Number(n)) => n.as_u64() == Some(1),
        Some(serde_json::Value::String(s)) => s == "1",
        _ => false,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)] // tools/lint-allows.toml: the unit table asserts on select's answers
mod tests {
    use super::{select, ProtocolId, WireProfile, VERIFIED_ENGINE_VERSION};
    use crate::basalt::metrics_agg::InfoWords;

    fn info(line: Option<&str>) -> InfoWords {
        let mut words = InfoWords::default();
        if let Some(line) = line {
            words.update_line(line);
        }
        words
    }

    fn picked(version: Option<(u32, u32, u32)>, line: Option<&str>, allow: bool) -> WireProfile {
        select(version, &info(line), allow).expect("the version picks a profile")
    }

    #[test]
    fn verified_version_is_the_newest_range_start() {
        assert_eq!(VERIFIED_ENGINE_VERSION, (0, 11, 0));
    }

    #[test]
    fn profile_for_engine_word_beats_the_build_seed() {
        let profile = super::profile_for(
            &["INFO engine=0.7.2"],
            Some(serde_json::Value::String("0.10.0".to_string())),
            false,
        )
        .expect("the engine word picks a profile");
        assert_eq!(profile.protocol, ProtocolId::V07);
        assert_eq!(profile.version, Some((0, 7, 2)));
    }

    #[test]
    fn profile_for_build_seed_used_without_engine_word_and_none_falls_back() {
        let seeded = super::profile_for(
            &["INFO text_prompt=1"],
            Some(serde_json::Value::String("0.10.0".to_string())),
            false,
        )
        .expect("the build seed picks a profile");
        assert_eq!(seeded.protocol, ProtocolId::V010);
        assert!(!seeded.fallback);
        let fallback = super::profile_for(&["INFO text_prompt=1"], None, false).expect("no version falls back");
        assert_eq!(fallback.protocol, ProtocolId::V011);
        assert!(fallback.fallback);
        assert_eq!(fallback.version, None);
    }

    #[test]
    fn profile_for_newer_refuses_without_allow_and_is_unverified_with_it() {
        assert!(super::profile_for(&["INFO engine=0.13.0"], None, false).is_err());
        let profile =
            super::profile_for(&["INFO engine=0.13.0"], None, true).expect("the override picks the newest profile");
        assert!(profile.unverified);
        assert_eq!(profile.protocol, ProtocolId::V011);
    }

    #[test]
    fn the_fake_engine_version_is_v07() {
        let profile = picked(Some((0, 0, 1)), None, false);
        assert_eq!(profile.protocol, ProtocolId::V07);
        assert_eq!(profile.version, Some((0, 0, 1)));
        assert!(!profile.pmatch_turn);
        assert!(!profile.media_cache);
        assert!(!profile.fallback);
        assert!(!profile.unverified);
    }

    #[test]
    fn the_live_072_is_v07() {
        let profile = picked(Some((0, 7, 2)), None, false);
        assert_eq!(profile.protocol, ProtocolId::V07);
        assert!(!profile.pmatch_turn);
    }

    #[test]
    fn versions_below_010_are_v07() {
        assert_eq!(picked(Some((0, 9, 99)), None, false).protocol, ProtocolId::V07);
        assert_eq!(picked(Some((0, 0, 0)), None, false).protocol, ProtocolId::V07);
    }

    #[test]
    fn the_010_range_is_v010() {
        for version in [(0, 10, 0), (0, 10, 7)] {
            let profile = picked(Some(version), None, false);
            assert_eq!(profile.protocol, ProtocolId::V010, "{version:?}");
            assert!(profile.pmatch_turn, "{version:?}");
            assert!(!profile.unverified);
        }
    }

    #[test]
    fn a_newer_version_is_refused() {
        let words = info(None);
        assert_eq!(select(Some((0, 13, 0)), &words, false).unwrap_err().version, (0, 13, 0));
        assert!(select(Some((0, 14, 0)), &words, false).is_err());
        assert!(select(Some((1, 0, 0)), &words, false).is_err());
    }

    #[test]
    fn a_newer_version_with_the_override_is_unverified_newest() {
        let profile = picked(Some((0, 13, 0)), None, true);
        assert_eq!(profile.protocol, ProtocolId::V011);
        assert!(profile.unverified);
        assert!(profile.pmatch_turn);
        assert!(!profile.fallback);
        assert_eq!(profile.version, Some((0, 13, 0)));
    }

    #[test]
    fn no_version_falls_back_to_the_newest() {
        let profile = picked(None, None, false);
        assert_eq!(profile.protocol, ProtocolId::V011);
        assert_eq!(profile.version, None);
        assert!(profile.fallback);
        assert!(profile.pmatch_turn);
        assert!(!profile.unverified);
    }

    #[test]
    fn media_cache_comes_from_the_info_words_on_every_protocol() {
        assert!(picked(Some((0, 10, 0)), Some("INFO media_cache=1"), false).media_cache);
        assert!(picked(Some((0, 7, 2)), Some("INFO media_cache=1"), false).media_cache);
        assert!(!picked(Some((0, 10, 0)), Some("INFO media_cache=0"), false).media_cache);
        assert!(!picked(Some((0, 10, 0)), Some("INFO engine=0.10.0"), false).media_cache);
        assert!(!picked(Some((0, 10, 0)), None, false).media_cache);
    }

    #[test]
    fn a_0101_patch_is_accepted_as_v010_not_unverified() {
        for version in [(0, 10, 1), (0, 10, 99)] {
            let profile = picked(Some(version), None, false);
            assert_eq!(profile.protocol, ProtocolId::V010, "{version:?}");
            assert!(profile.pmatch_turn, "{version:?}");
            assert!(!profile.unverified, "{version:?} is inside the v010 range");
            assert!(!profile.fallback, "{version:?}");
        }
    }

    #[test]
    fn a_0130_is_refused_with_the_pinned_text() {
        let words = info(None);
        let refusal = select(Some((0, 13, 0)), &words, false).unwrap_err();
        assert_eq!(refusal.version, (0, 13, 0));
        assert_eq!(
            refusal.newer_text(),
            "engine 0.13.0 is newer than every verified version (the newest verified range is 0.11.0 up to, not including, 0.13.0)"
        );
        assert_eq!(
            refusal.message("A"),
            "engine 0.13.0 is newer than every verified version (the newest verified range is 0.11.0 up to, not including, 0.13.0); \
             set allow-unverified-engine: true on model A to run it anyway"
        );
    }

    #[test]
    fn the_011_and_012_range_is_v011() {
        for version in [(0, 11, 0), (0, 11, 4), (0, 12, 0), (0, 12, 9)] {
            let profile = picked(Some(version), None, false);
            assert_eq!(profile.protocol, ProtocolId::V011, "{version:?}");
            assert!(profile.pmatch_turn, "{version:?}");
            assert!(!profile.unverified, "{version:?}");
            assert!(!profile.fallback, "{version:?}");
            assert_eq!(profile.version, Some(version), "{version:?}");
        }
    }

    #[test]
    fn the_010_range_stays_v010_beside_v011() {
        let v010 = picked(Some((0, 10, 99)), None, false);
        assert_eq!(v010.protocol, ProtocolId::V010);
        let v011 = picked(Some((0, 11, 0)), None, false);
        assert_eq!(v011.protocol, ProtocolId::V011);
    }

    #[test]
    fn protocol_display() {
        assert_eq!(ProtocolId::V07.to_string(), "v07");
        assert_eq!(ProtocolId::V010.to_string(), "v010");
        assert_eq!(ProtocolId::V011.to_string(), "v011");
    }
}
