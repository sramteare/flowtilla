//! Task A6: one RAM floor rule.
//!
//! The Python `ram_floor_of` (`basalt-ram-room` `serve/server.py` L506-511) is
//! `max(reserve or RAM_RESERVE_DEFAULT_MIB) + RAM_FLOOR_BEAT_MIB`: the highest
//! reserve of any model - a model that names none counts as the 2048 default -
//! and the 1024 MiB margin on top. A model whose reserve is *under* the default
//! therefore lowers the floor under the 3072 MiB the default gives.
//!
//! The floor rule existed twice: `flowtilla_config::cli::ram_floor_of` followed
//! the Python; `flowtilla_router::ram::floor_of` seeded the highest with the
//! default and skipped the `None` reserves, so it never went under 3072 - and
//! the two disagreed whenever every reserve was under 2048. This test pins both
//! functions to the Python figure on the same all-under-default inputs, so it
//! fails while the router copy keeps its own answer.

use flowtilla_config::cli::ram_floor_of;
use flowtilla_router::ram::floor_of;

/// The Python `ram_floor_of` (`serve/server.py` L506-511) recomputed by hand:
/// the highest reserve (`None` -> `RAM_RESERVE_DEFAULT_MIB` = 2048) and
/// `RAM_FLOOR_BEAT_MIB` = 1024 on top.
fn python_floor(reserves: &[Option<i64>]) -> u64 {
    let highest = reserves
        .iter()
        .map(|reserve| reserve.unwrap_or(2048))
        .max()
        .unwrap_or(2048);
    (highest + 1024).cast_unsigned()
}

/// Every model names a reserve under `RAM_RESERVE_DEFAULT_MIB`: the floor is
/// that reserve and the margin, so under the 3072 the default reserve gives.
/// Both floor rules must reach the Python figure, and each other.
#[test]
fn both_floor_rules_follow_the_python_when_every_reserve_is_under_the_default() {
    let cases: &[&[Option<i64>]] = &[
        &[Some(512)],
        &[Some(512), Some(1024)],
        &[Some(1024), Some(1024)],
        &[Some(1), Some(2), Some(2047)],
    ];
    for reserves in cases {
        let as_u64: Vec<Option<u64>> = reserves.iter().map(|reserve| reserve.map(i64::cast_unsigned)).collect();
        let config = ram_floor_of(reserves);
        let router = floor_of(&as_u64);
        let python = python_floor(reserves);
        assert_eq!(
            config, python,
            "`config::ram_floor_of` follows the Python: {reserves:?}"
        );
        assert_eq!(router, python, "`router::floor_of` follows the Python: {reserves:?}");
        assert_eq!(config, router, "one rule, one answer: {reserves:?}");
    }
}
