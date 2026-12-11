//! TM9 commit 1 (the integrator-approved hook): `Backend::engine_info` and the
//! [`ServedBasalt`] delegation, one property per test.
//!
//! The property of test 1 is the trait default: an `impl Backend` that does not override
//! `engine_info` answers `Unsupported("engine_info")`, in the same shape `metrics`'
//! default answers it (`basalt @ 0db0a4faa serve/engine/process.py` 110-121, 381,
//! 523-526 name the INFO words the override will carry; the hook itself is Rust-side).
//! [`FakeBackend`] is the impl the router tests drive, so it stands for "every other
//! impl keeps the default" here; the full list of impls is in the run report.
//!
//! The property of test 2 is the delegation: [`ServedBasalt`] answers what its wrapped
//! [`BasaltBackend`] answers, never a value of its own. It is built with the construction
//! half of the harness `tests/basalt_le2_served.rs` uses (the smallest served harness:
//! `BasaltBackend::new` + [`ServedBasalt::new`], no spawn - `BasaltBackend::new` only
//! builds channels and `engine_info` reads no process state, so starting the conformance
//! fake `tests/basalt_la4/engine.sh` would add nothing observable in commit 1, where the
//! wrapped backend keeps the trait default). Deleting the delegation stays invisible to
//! this test until TM9 commit 2 gives [`BasaltBackend`] an override; from then on
//! `tests/basalt_tm9.rs` drives real INFO words through this same [`ServedBasalt`] path,
//! and the delegation is guarded there.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use flowtilla_engine::backend::Backend;
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SinkMaker};
use flowtilla_engine::basalt::served::ServedBasalt;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::outcome::EngineError;

/// The replica the served harnesses name (`tests/basalt_le2_served.rs`).
const REPLICA: u64 = 7;

/// The engine binary the harness names; never executed here (nothing spawns).
fn engine_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/engine.sh")
        .display()
        .to_string()
}

fn options() -> BasaltOptions {
    BasaltOptions {
        grammar: false,
        more_samplers: false,
        gbnf_grammar: false,
        debug: false,
        vision: Vision::Off,
        cache_dir: PathBuf::from("logs/tmp/basalt_tm9_hooks/cache"),
    }
}

/// The test sink of the served harnesses (`tests/basalt_le2_served.rs` 92-94).
fn sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
}

/// The trait default reaches [`FakeBackend`]: `engine_info` answers
/// `Unsupported("engine_info")`, and `metrics` keeps answering its own default - the
/// two defaults answer in the same shape, each with its own op name.
#[tokio::test]
async fn basalt_tm9_fake_backend_answers_unsupported_engine_info() {
    let be = FakeBackend::builder("A").build();
    let info = be.engine_info().await;
    assert_eq!(
        info,
        Err(EngineError::Unsupported("engine_info")),
        "the default body answers Unsupported, exactly as metrics' default does"
    );
    let metrics = be.metrics().await;
    assert_eq!(
        metrics,
        Err(EngineError::Unsupported("metrics")),
        "metrics keeps its own default body"
    );
}

/// [`ServedBasalt::engine_info`] delegates: it answers exactly what the wrapped
/// [`BasaltBackend`] answers - here the backend's own `Unsupported` gate before the
/// first INFO word - not a value of its own: a canned answer here would hide the
/// backend's implementation.
#[tokio::test]
async fn basalt_tm9_served_basalt_delegates_engine_info_to_the_backend() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/basalt_tm9_hooks/delegation");
    let (backend, inbox) = BasaltBackend::new(engine_bin(), dir, "engine", None, options());
    let served = ServedBasalt::new(backend, inbox, REPLICA, sinks());
    let through_wrapper = served.engine_info().await;
    let through_backend = served.backend().engine_info().await;
    assert_eq!(
        through_wrapper, through_backend,
        "ServedBasalt answers what the wrapped backend answers"
    );
    assert_eq!(
        through_wrapper,
        Err(EngineError::Unsupported("engine_info")),
        "before the first INFO word the wrapped backend's own implementation answers \
         Unsupported - TM9's gate (no INFO word has arrived), not the trait's default"
    );
}
