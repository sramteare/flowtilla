//! The model cache's start-up checks and the RAM floor they count with: the
//! two functions the start-up binary runs before anything loads. Python:
//! `serve/server.py` (tree basalt-ram-room) - `RAM_FLOOR_BEAT_MIB` and
//! `RAM_RESERVE_DEFAULT_MIB` (L487-488), `check_model_cache` (L491-503),
//! `ram_floor_of` (L506-511) and `model_cache_plan` (L514-528).
//!
//! adapted: `suspend.available()` and `meminfo_mib("MemTotal")` are machine
//! reads this crate does not do (`cli::model_cache_plan`'s own note), so they
//! come in as arguments here exactly as the start-up wiring will hand them in.
//!
//! `flowtilla-router/tests/parity_sweep3.rs` ports the same rows over the
//! router's rig; the crate that owns these functions is this one, so the table
//! stands here too.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use flowtilla_config::cli;

/// The Python `ram_floor_of` (`serve/server.py:506-511`) recomputed by hand:
/// the highest reserve (`None` = no `--ram-reserve-mib` in the model's words =
/// `RAM_RESERVE_DEFAULT_MIB` 2048) and `RAM_FLOOR_BEAT_MIB` 1024 on top.
fn python_floor(reserves: &[Option<i64>]) -> u64 {
    let highest = reserves
        .iter()
        .map(|reserve| reserve.unwrap_or(2048))
        .max()
        .unwrap_or(2048);
    (highest + 1024).cast_unsigned()
}

/// Python: `serve/server.py:506-511` `ram_floor_of` - the highest
/// `--ram-reserve-mib` of any model and the margin on top; a model naming none
/// counts with the engine's own default (`serve/server.py:488`), and a reserve
/// *under* the default lowers the floor under the 3072 the default gives.
#[test]
fn test_the_ram_floor_is_the_highest_reserve_and_the_margin() {
    let cases: &[&[Option<i64>]] = &[
        &[None],
        &[None, None],
        &[Some(5000), Some(1000)],
        &[Some(512), Some(1024)],
        &[Some(0)],
        &[],
    ];
    for reserves in cases {
        assert_eq!(
            cli::ram_floor_of(reserves),
            python_floor(reserves),
            "the floor follows the Python: {reserves:?}"
        );
    }
    assert_eq!(cli::ram_floor_of(&[None]), 3072, "the default reserve and the margin");
    assert_eq!(
        cli::ram_floor_of(&[Some(5000), Some(1000)]),
        6024,
        "the highest reserve wins"
    );
    assert_eq!(
        cli::ram_floor_of(&[Some(0)]),
        1024,
        "a model that names 0 keeps nothing free"
    );
}

/// Python: `serve/server.py:494-495` (`if not a.model_cache_mib: return`) and
/// `serve/server.py:517-518` (`if not a.model_cache_mib: return 0, 0`) - an off
/// cache is a fine setting however impossible the rest of the start looks, and
/// it prints nothing (no `tagged("parking", ...)` line).
#[test]
fn test_an_unset_cache_is_off_and_prints_nothing() {
    let two = [None, None];
    for (models, mock, linux, total) in [(2, false, true, Some(65536)), (1, true, false, None)] {
        let off = cli::model_cache_plan(0, mock, models, &two, linux, total).expect("off is a fine setting");
        assert_eq!(
            (off.budget_mib, off.floor_mib),
            (0, 0),
            "off parks nothing and keeps nothing"
        );
        assert_eq!(off.line, None, "an off cache prints no parking line");
    }
}

/// Python: `serve/server.py:491-503` `check_model_cache` - every `fail()` of a
/// setting that cannot work, in the Python's own words and its own order.
#[test]
fn test_a_setting_that_cannot_work_stops_the_start() {
    let two = [None, None];
    let refused = |mib, mock, models, linux| {
        cli::model_cache_plan(mib, mock, models, &two, linux, Some(65536))
            .expect_err("a setting that cannot work stops the start")
    };
    assert_eq!(
        refused(-1, false, 2, true),
        "--model-cache-mib -1 must be 0 (off) or more"
    );
    // The negative bound is checked first: a mock engine with a negative
    // budget is refused for its budget, as the Python's first `if` says.
    assert!(refused(-5, true, 1, false).contains("must be 0 (off) or more"));
    assert!(
        refused(100, false, 1, true).contains("it needs two or more models in --config"),
        "one model parks nothing"
    );
    assert_eq!(
        refused(100, true, 2, true),
        "--model-cache-mib needs the engine, not --mock-engine"
    );
    assert!(
        refused(100, false, 2, false).contains("needs the driver's process suspend, which is Linux only"),
        "the suspend the cache needs is Linux's"
    );
    // Two models is the least the cache works with, and three is fine.
    cli::model_cache_plan(100, false, 3, &two, true, Some(65536)).expect("three models park one");
}

/// Python: `serve/server.py:514-528` `model_cache_plan` - the room the machine
/// can park is `MemTotal - floor` (`serve/server.py:521`): a budget over it
/// fails naming the figures, a budget exactly up to it stands, and a machine
/// whose whole RAM is under the floor has no room at all. The line a working
/// setting prints is the Python's `tagged("parking", ...)` (`util/console.py:10`
/// with `LABEL_WIDTH = 8`).
#[test]
fn test_the_room_the_machine_can_park_is_the_bound() {
    let two = [None, None];
    let floor: u64 = 3072;
    let room: i64 = 65536 - 3072;
    let plan = cli::model_cache_plan(room, false, 2, &two, true, Some(65536)).expect("exactly the room parks");
    assert_eq!((plan.budget_mib, plan.floor_mib), (room, floor));
    assert_eq!(
        plan.line.expect("an on cache prints its start line"),
        "[server] parking  up to 62464 MiB of switched-away models, least recently used out first; \
         ends one when RAM available drops under 3072 MiB"
    );
    let plan = cli::model_cache_plan(20000, false, 2, &two, true, Some(65536)).expect("well under the room parks");
    assert_eq!((plan.budget_mib, plan.floor_mib), (20000, floor));
    assert_eq!(
        cli::model_cache_plan(room + 1, false, 2, &two, true, Some(65536)).expect_err("one MiB over the room fails"),
        "--model-cache-mib 62465 is more than this machine can park: 65536 MiB of RAM, 3072 MiB of it kept free \
         (ram-reserve-mib 2048)"
    );
    // The floor is the highest reserve of any model, so the room shrinks with it.
    assert_eq!(
        cli::model_cache_plan(56321, false, 2, &[Some(8192), Some(2048)], true, Some(65536))
            .expect_err("the models' own reserves cut the room"),
        "--model-cache-mib 56321 is more than this machine can park: 65536 MiB of RAM, 9216 MiB of it kept free \
         (ram-reserve-mib 8192)"
    );
    // A machine whose whole RAM is under the floor has no room for a cache.
    assert_eq!(
        cli::model_cache_plan(1, false, 2, &two, true, Some(2000)).expect_err("no room at all"),
        "--model-cache-mib 1 is more than this machine can park: 2000 MiB of RAM, 3072 MiB of it kept free \
         (ram-reserve-mib 2048)"
    );
    // A machine the read failed (`meminfo_mib` answers `None`) is not checked:
    // `serve/server.py:521` `if total is not None and ...`.
    let plan = cli::model_cache_plan(10_000_000, false, 2, &two, true, None).expect("no reading, no bound");
    assert_eq!((plan.budget_mib, plan.floor_mib), (10_000_000, floor));
}
