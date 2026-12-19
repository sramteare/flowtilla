//! LE3 run r2, H1 at the router level: a mock replica - an engine with no
//! process, hence no pid tree to report - must still be granted a request.
//!
//! The router stores whatever `start` reports on spawn (`registry.rs` ~107:
//! `core.pids.insert(replica, pids)`) and `engine_lives`
//! (`schedule/grant.rs` 200-202: `core.pids.get(&replica).is_none_or(|tree|
//! !tree.is_empty())`) reads an EMPTY tree as a dead engine. So a backend
//! that reports `pids: vec![]` leaves its replica ungrantable forever; the
//! no-process mock must report no spawn at all (no entry -> `is_none_or` ->
//! lives), and never a synthetic pid, because the router kills reported pid
//! trees for real (`Effect::Kill`).
//!
//! The pattern is `actor.rs`' smallest end-to-end one: a `Core` with one
//! cold-registered model, a `Router` over it with that replica's backend, a
//! join whose swap-load runs the backend, and the grant read off the reply
//! waiter on the paused clock.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::mock::backend::MockBackend;
use flowtilla_engine::mock::{MockEngine, MockOptions};

use flowtilla_router::actor::{Hooks, ReplicaBackend, Router};
use flowtilla_router::core::state::{Config, Core};
use flowtilla_router::core::types::{ReplicaId, Reply};

mod common;

use common::{cold_replica, drive, registered_model, settle};

/// The bound on every await this file adds around the handle.
const T: Duration = Duration::from_secs(60);

/// The mock backend of the one replica: the engine replays a scripted ids
/// script and the grant never reaches the sink maker, so the sinks are a
/// panic that says so.
fn mock_backend() -> MockBackend {
    let engine = Arc::new(
        MockEngine::from_ids(vec![vec![7, 8, 9]], MockOptions::default())
            .expect("a script of plain ids tokenizes by needing no tokenizer"),
    );
    MockBackend::new(
        engine,
        Arc::new(|_req, _facts| panic!("a grant never reaches the sink maker")),
    )
}

/// A request to a cold-registered mock replica is granted: the load runs the
/// mock through the actor, the mock reports no spawn (it has no process), and
/// the absence of a pid tree reads as a live engine - so the queued turn gets
/// `Reply::Granted` naming that replica.
#[tokio::test(start_paused = true)]
async fn a_mock_replica_is_granted_a_request() {
    let mut core = Core::new(Config::default());
    let model = core.next_model();
    let replica = cold_replica(&mut core, model, None);
    registered_model(&mut core, "mock", model, vec![replica], Vec::new());
    let mut backends: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> = BTreeMap::new();
    backends.insert(replica, Arc::new(mock_backend()));
    let handle = Router::spawn(core, backends, None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the swap's load goes on the bounded channel");
    drive().await;

    assert_eq!(
        settle(waiter).await.expect("the mock replica answers the join"),
        Reply::Granted { turn, replica },
        "a mock replica with no pid tree is a live engine, so its turn is granted"
    );

    let stopped = tokio::time::timeout(T, handle.stop())
        .await
        .expect("the actor stops on request")
        .expect("the stop answers");
    assert!(
        stopped.pids.get(&replica).is_none_or(|tree| !tree.is_empty()),
        "the mock replica is not booked under an empty pid tree: {:?}",
        stopped.pids
    );
}
