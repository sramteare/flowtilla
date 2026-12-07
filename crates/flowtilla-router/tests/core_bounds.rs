//! Every router-side bound, checked against the constants tables of
//! `docs/design-rules-scheduling.md` §7 and `docs/design-rules-cards-ram.md` §6.

#![allow(clippy::doc_markdown)]

use std::time::Duration;

use flowtilla_router::bounds;

/// Python: adapted: `PARK_BUSY_WAIT_S = 3.0`, `serve/router.py` L34; there is
/// no test for the value itself, only for the retry it bounds.
#[test]
fn a_busy_park_is_retried_for_three_seconds() {
    assert_eq!(bounds::PARK_BUSY_WAIT_S, Duration::from_secs(3));
}

/// Python: adapted: the 0.1 s retry step of `_park`, `serve/router.py` L1551.
#[test]
fn a_busy_park_is_retried_every_tenth_of_a_second() {
    assert_eq!(bounds::PARK_BUSY_RETRY_S, Duration::from_millis(100));
}

/// Python: adapted: `GUARD_BEAT_S = 2.0`, `serve/router.py` L35.
#[test]
fn the_ram_floor_guard_beats_every_two_seconds() {
    assert_eq!(bounds::GUARD_BEAT_S, Duration::from_secs(2));
}

/// Python: adapted: `VRAM_STEP_MIB = 8192`, `serve/router.py` L36.
#[test]
fn free_vram_is_compared_in_eight_gib_steps() {
    assert_eq!(bounds::VRAM_STEP_MIB, 8192);
}

/// Python: adapted: `FREE_CACHE_S = 2.0`, `serve/router.py` L38.
#[test]
fn a_card_reading_is_kept_for_two_seconds() {
    assert_eq!(bounds::FREE_CACHE_S, Duration::from_secs(2));
}

/// Python: adapted: `OUTSIDE_MIB = 4096`, `serve/router.py` L39; strict `>`,
/// 0 disables the check.
#[test]
fn an_outside_process_takes_a_card_above_four_gib() {
    assert_eq!(bounds::OUTSIDE_MIB, 4096);
}

/// Python: adapted: `HOLD_BEAT_S = 0.05`, `serve/router.py` L41.
#[test]
fn the_worker_wait_is_bounded_while_a_hold_has_a_pid() {
    assert_eq!(bounds::HOLD_BEAT_S, Duration::from_millis(50));
}

/// Python: adapted: `HOLD_ANSWER_S = 1.0`, `serve/router.py` L43.
#[test]
fn a_reserve_waits_one_second_for_its_hold() {
    assert_eq!(bounds::HOLD_ANSWER_S, Duration::from_secs(1));
}

/// Python: adapted: the 0.05 s poll of `_await_hold`, `serve/router.py` L1068.
#[test]
fn a_reserve_polls_its_hold_every_fiftieth_of_a_second() {
    assert_eq!(bounds::HOLD_POLL_S, Duration::from_millis(50));
}

/// Python: adapted: `BEST_STEP = float("inf")`, `serve/router.py` L44.
#[test]
fn the_worst_free_key_is_infinite() {
    assert_eq!(bounds::BEST_STEP, f64::INFINITY);
}

/// Python: adapted: `WORKER_BACKOFF_S = 0.05`, `serve/router.py` L45.
#[test]
fn a_worker_that_errors_backs_off() {
    assert_eq!(bounds::WORKER_BACKOFF_S, Duration::from_millis(50));
}

/// Python: adapted: `WORKER_ERR_S = 1.0`, `serve/router.py` L47.
#[test]
fn the_same_worker_error_prints_once_a_second() {
    assert_eq!(bounds::WORKER_ERR_S, Duration::from_secs(1));
}

/// Python: adapted: `POOL_SESSION_LIMIT = 1024`, `serve/router.py` L59.
#[test]
fn a_pool_keeps_one_thousand_sessions() {
    assert_eq!(bounds::POOL_SESSION_LIMIT, 1024);
}

/// Python: adapted: `POOL_PREFIX_LIMIT = 16`, `serve/router.py` L60.
#[test]
fn a_replica_keeps_sixteen_recent_prefixes() {
    assert_eq!(bounds::POOL_PREFIX_LIMIT, 16);
}

/// Python: adapted: `POOL_PREFIX_CHARS = 4096`, `serve/router.py` L61.
#[test]
fn a_prefix_is_cut_to_four_thousand_chars() {
    assert_eq!(bounds::POOL_PREFIX_CHARS, 4096);
}

/// Python: adapted: the 32-char prefix minimum of `prefix_length`,
/// `serve/router.py` L68.
#[test]
fn a_prefix_shorter_than_thirty_two_chars_is_ignored() {
    assert_eq!(bounds::PREFIX_MIN_CHARS, 32);
}

/// Python: adapted: the preference gap of `_grant`, `serve/router.py` L1255.
#[test]
fn a_preferred_replica_may_be_two_ahead_of_the_least_loaded() {
    assert_eq!(bounds::PREFERENCE_GAP, 2);
}

/// Python: adapted: `TURN_POLL_S = 0.5`, `serve/handler.py` L90.
#[test]
fn a_queued_request_notices_a_hang_up_every_half_second() {
    assert_eq!(bounds::TURN_POLL_S, Duration::from_millis(500));
}

/// Python: adapted: the client watch, `serve/handler.py` L375.
#[test]
fn the_client_watch_polls_every_half_second() {
    assert_eq!(bounds::CLIENT_WATCH_S, Duration::from_millis(500));
}

/// Python: adapted: `QUEUE_BEAT_S = 10.0`, `serve/service.py` L69.
#[test]
fn a_queued_stream_beats_every_ten_seconds() {
    assert_eq!(bounds::QUEUE_BEAT_S, Duration::from_secs(10));
}

/// Python: adapted: the idle loop period `max(1, min(30, s/4))`,
/// `serve/service.py` L949 and L1000.
#[test]
fn the_idle_period_is_a_quarter_of_the_bound_within_one_and_thirty_seconds() {
    assert_eq!(bounds::IDLE_PERIOD_MIN_S, 1);
    assert_eq!(bounds::IDLE_PERIOD_MAX_S, 30);
    assert_eq!(bounds::IDLE_PERIOD_DIVISOR, 4);
}

/// Python: adapted: `REGISTER_WAIT_S = 60.0`, `serve/startup.py` L15.
#[test]
fn a_model_waits_a_minute_to_register() {
    assert_eq!(bounds::REGISTER_WAIT_S, Duration::from_secs(60));
}

/// Python: adapted: `RETRY_AFTER_S = 5`, `serve/startup.py` L16.
#[test]
fn a_starting_server_answers_retry_after_five() {
    assert_eq!(bounds::RETRY_AFTER_S, 5);
}

/// Python: adapted: `RAM_RESERVE_DEFAULT_MIB = 2048` and
/// `RAM_FLOOR_BEAT_MIB = 1024`, `basalt-ram-room` `serve/server.py` L487-488.
#[test]
fn the_floor_is_the_default_reserve_plus_its_beat() {
    assert_eq!(bounds::RAM_RESERVE_DEFAULT_MIB, 2048);
    assert_eq!(bounds::RAM_FLOOR_BEAT_MIB, 1024);
    assert_eq!(
        bounds::RAM_RESERVE_DEFAULT_MIB + bounds::RAM_FLOOR_BEAT_MIB,
        bounds::RAM_FLOOR_DEFAULT_MIB
    );
    assert_eq!(bounds::RAM_FLOOR_DEFAULT_MIB, 3072);
}

/// Python: adapted: the flags hash is `sha256` hex `[:12]`,
/// `basalt-ram-room` `serve/router.py` L126-130.
#[test]
fn the_flags_hash_is_twelve_hex_chars() {
    assert_eq!(bounds::FLAGS_HASH_CHARS, 12);
}

/// Python: adapted: NVML lists at most 64 processes per card,
/// `serve/util/vram.py` L39-43.
#[test]
fn nvml_lists_sixty_four_processes_per_card() {
    assert_eq!(bounds::NVML_PROCESSES_PER_CARD, 64);
}

/// Python: adapted: a model cache budget under 1 MiB is a ValueError,
/// `serve/parking.py` L11-74.
#[test]
fn a_model_cache_needs_at_least_one_mib() {
    assert_eq!(bounds::CACHE_MIN_MIB, 1);
}

/// Python: adapted: `SLEEP_RAM_MARGIN_MIB = 8192`, a `Service` class attribute
/// before `sleep` (`serve/service.py` L823).
#[test]
fn a_sleep_leaves_eight_gib_of_ram_free() {
    assert_eq!(bounds::SLEEP_RAM_MARGIN_MIB, 8192);
}

/// Python: adapted: the fuzz bounds, `serve/tests/test_router_fuzz.py` L196-210.
#[test]
fn the_fuzz_bounds_are_the_ones_the_python_uses() {
    assert_eq!(bounds::FUZZ_SEEDS, 50);
    assert_eq!(bounds::FUZZ_CHAT_S, Duration::from_secs(10));
    assert_eq!(bounds::FUZZ_CARDS_POST_S, Duration::from_secs(2));
    assert_eq!(bounds::FUZZ_SETTLE_S, Duration::from_secs(4));
    assert_eq!(bounds::FUZZ_THREAD_S, Duration::from_secs(15));
    assert_eq!(bounds::FUZZ_FINAL_S, Duration::from_secs(10));
    assert_eq!(bounds::FUZZ_CARDS, 2);
}
