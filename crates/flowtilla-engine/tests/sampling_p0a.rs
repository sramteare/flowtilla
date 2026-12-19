//! P0a round 3: [`Sampling`] carries everything the Python service forwards to
//! the engine (`serve/config.py`'s `SAMPLING_KEYS`, `serve/service.py`'s
//! `with_defaults`): the whole words at Python's own ranges - a `top_k` of -1
//! (off) and a seed down to -2^63 - the penalty window, and the
//! engine-specific samplers in `extra`, as given and in key order.
//!
//! The round-trip runs through the `FakeBackend`, the engine a phase-1
//! generation is driven through, which keeps the request it accepted
//! ([`FakeBackend::last_request`][flowtilla_engine::fake::FakeBackend::last_request]):
//! the fields must reach the engine whole, not merely survive a clone.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;

use flowtilla_config::sampling::SamplingValue;
use flowtilla_engine::backend::Backend;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::generate::{GenEvent, GenRequest, GenStream, Sampling};

mod common;

use common::{gen, spec, swallow};

/// An engine that is up, under generation 5, answering one token (the
/// `fake_methods.rs` fixture).
async fn up() -> FakeBackend {
    let be = FakeBackend::builder("A").reply(vec!["one".to_string()]).build();
    be.start(&spec("A", &[0]), gen(5), swallow()).await.expect("start");
    be
}

/// Read a generation to its end: the fake answers its reply and reports the
/// `Done`; an engine failure is a test failure, not a value.
async fn drain(stream: &mut GenStream) {
    while let Some(event) = stream.next().await {
        match event {
            GenEvent::Done { .. } => break,
            GenEvent::Error(err) => panic!("the engine failed the request: {err}"),
            GenEvent::Delta(_) | GenEvent::Counted { .. } => {}
        }
    }
}

/// One generation of `request` on the up fake, read to its end, then the
/// sampling the engine accepted.
async fn round_trip(be: &FakeBackend, request: GenRequest) -> Sampling {
    let mut stream = be
        .generate(
            flowtilla_engine::generate::Lease {
                replica: 0,
                generation: 5,
            },
            request,
        )
        .await
        .expect("the engine answers");
    drain(&mut stream).await;
    be.last_request().expect("the engine took the request").sampling
}

/// A `top_k` of -1 (Python's "0 or -1 = off: every token", `serve/config.py`
/// L534) and a seed of -2^63 (Python's lowest seed, `SAMPLING_KEYS`:
/// `-2**63 <= v < 2**64`) reach the engine whole: the `u32`/`u64` fields this
/// struct carried before could name neither.
#[tokio::test]
async fn top_k_minus_one_and_seed_minus_2_pow_63_reach_the_engine() {
    let be = up().await;
    let request = GenRequest {
        sampling: Sampling {
            top_k: Some(-1),
            seed: Some(i64::MIN), // -2^63: Python's lowest seed
            ..Sampling::default()
        },
        ..GenRequest::text("hi".to_string(), 1)
    };
    let sampling = round_trip(&be, request).await;
    assert_eq!(sampling.top_k, Some(-1));
    assert_eq!(sampling.seed, Some(i64::MIN));
}

/// The engine-specific samplers ride in `extra` as given - `tfs` as the
/// decimal and `relaxed_drafting` as the whole Python's `SAMPLING_KEYS` types
/// them - in the map's key order (`relaxed_drafting` before `tfs`), and the
/// penalty window rides beside them.
#[tokio::test]
async fn extra_and_penalty_last_n_reach_the_engine_in_order() {
    let be = up().await;
    let mut extra = BTreeMap::new();
    extra.insert("tfs".to_string(), SamplingValue::Decimal(0.95));
    extra.insert("relaxed_drafting".to_string(), SamplingValue::Whole(1));
    let request = GenRequest {
        sampling: Sampling {
            penalty_last_n: Some(64),
            extra,
            ..Sampling::default()
        },
        ..GenRequest::text("hi".to_string(), 1)
    };
    let sampling = round_trip(&be, request).await;
    assert_eq!(sampling.penalty_last_n, Some(64));
    assert_eq!(sampling.extra.get("tfs"), Some(&SamplingValue::Decimal(0.95)));
    assert_eq!(sampling.extra.get("relaxed_drafting"), Some(&SamplingValue::Whole(1)));
    // In order: a `BTreeMap` iterates in key order, and the copy the engine
    // keeps holds the same order.
    let keys: Vec<&str> = sampling.extra.keys().map(String::as_str).collect();
    assert_eq!(keys, vec!["relaxed_drafting", "tfs"]);
}

/// A bool of the JSON request reaches the engine as a `Flag`, not as a
/// number: `relaxed_drafting: false` must send `relax=0` where the number 0
/// sends `relax=0.0`, and `experimental_speed_projection` is sent only as a
/// bool, `cvec=0|1` (`serve/engine/process.py` L1023-1027, L1047-1050). The
/// `Flag` is Python's bool: `float(v)` reads the bool-is-int `1.0`/`0.0`,
/// while `_whole` refuses it, as it refuses a string.
#[tokio::test]
async fn a_flag_reaches_the_engine_as_a_flag() {
    let be = up().await;
    let mut extra = BTreeMap::new();
    extra.insert("relaxed_drafting".to_string(), SamplingValue::Flag(false));
    extra.insert("experimental_speed_projection".to_string(), SamplingValue::Flag(true));
    let request = GenRequest {
        sampling: Sampling {
            extra,
            ..Sampling::default()
        },
        ..GenRequest::text("hi".to_string(), 1)
    };
    let sampling = round_trip(&be, request).await;
    assert_eq!(
        sampling.extra.get("relaxed_drafting"),
        Some(&SamplingValue::Flag(false))
    );
    assert_eq!(
        sampling.extra.get("experimental_speed_projection"),
        Some(&SamplingValue::Flag(true))
    );
    assert_eq!(SamplingValue::Flag(true).as_whole(), None, "_whole refuses a bool");
    // Exact `1.0`/`0.0`, compared bit for bit (the Python `float(True)` /
    // `float(False)`).
    assert_eq!(SamplingValue::Flag(true).as_f64().to_bits(), 1.0_f64.to_bits());
    assert_eq!(SamplingValue::Flag(false).as_f64().to_bits(), 0.0_f64.to_bits());
}
