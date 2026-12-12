//! TG1b-2: a running request's `tok_s` is Python's `_rate_of` (basalt @ 0db0a4faa
//! `serve/service.py` 1660-1668): the rate over the samples of the last 2 s (`RATE_WINDOW_S`, 75)
//! once they span at least 0.25 s (`RATE_MIN_SPAN_S`, 84), within the newest 1024 samples
//! (`RATE_SAMPLES`, 76); otherwise the mean since the first token, its span floored at 0.25 s.

use flowtilla_router::api::TurnFigures;
use std::sync::atomic::Ordering;

const MS: u64 = 1_000_000;
const T0: u64 = 1_765_000_000_000_000_000;

/// A request whose tokens came at these unix-ns stamps; the first is its first token.
fn figures(stamps: &[u64]) -> TurnFigures {
    let figures = TurnFigures::default();
    if let Some(first) = stamps.first() {
        figures.first_token_unix_ns.store(*first, Ordering::Relaxed);
    }
    for stamp in stamps {
        figures.note_token(*stamp);
    }
    figures
}

fn close(got: f64, want: f64, what: &str) {
    assert!((got - want).abs() < 1e-9, "{what}: got {got}, want {want}");
}

/// A request that ran fast, stalled for 5 s, then ran slowly: the rate is the last 2 s's
/// (9 tokens over 0.9 s = 10 tok/s), not the lifetime mean (110 tokens over 6.9 s).
#[test]
fn a_stall_leaves_the_rate_of_the_last_two_seconds() {
    let mut stamps: Vec<u64> = (0..100).map(|k| T0 + k * 10 * MS).collect();
    let resumed = T0 + 990 * MS + 5_000 * MS;
    stamps.extend((0..10).map(|k| resumed + k * 100 * MS));
    let now = resumed + 900 * MS;
    close(figures(&stamps).tok_s(now), 9.0 / 0.9, "the window's rate");
}

/// A young request whose samples span under 0.25 s: the mean with its span floored at 0.25 s
/// (3 tokens / 0.25 s = 12), not 3 / 0.1 s.
#[test]
fn a_young_request_takes_the_floored_mean() {
    let stamps = [T0, T0 + 50 * MS, T0 + 100 * MS];
    close(figures(&stamps).tok_s(T0 + 100 * MS), 3.0 / 0.25, "the floored mean");
}

/// Only the newest 1024 samples count: 1000 tokens 1 us apart, then 1000 tokens 1 ms apart.
/// The oldest kept sample is token 977, so the rate is 1023 tokens over 1000.023 ms.
#[test]
fn only_the_newest_1024_samples_count() {
    let mut stamps: Vec<u64> = (0..1000).map(|k| T0 + k * 1_000).collect();
    stamps.extend((1..=1000).map(|k| T0 + 999_000 + k * MS));
    let now = T0 + 999_000 + 1000 * MS;
    close(
        figures(&stamps).tok_s(now),
        1023.0 / 1.000_023,
        "the 1024-sample window's rate",
    );
}

/// No token yet: 0.0 (Python returns 0.0 before `first_token`).
#[test]
fn no_token_is_zero() {
    close(TurnFigures::default().tok_s(T0), 0.0, "before the first token");
}
