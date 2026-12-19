//! The staged-model hook (lane E, rule 12c's `add_service`): a model the
//! start-up wiring books with [`Setup::stage_model`] stands in NONE of the
//! core's books until its slot turns READY, when
//! [`registry::on_registered`](flowtilla_router::registry::on_registered)
//! installs its entry and replicas under the slot's name. In the Python a
//! starting or a refused model is in none of the router's books until
//! `add_service` at READY (`serve/router.py` 699-713 @ basalt 0db0a4faa), and
//! a request for a not-yet-ready name waits (`serve/router.py` 726-735), a
//! failed one answering its failure (503, `serve/handler.py` 874-875). These
//! tests pin the five faces of that: held before ready (a), installed with its
//! staged replica and its own backend at ready (b), answered with the refusal
//! and never booked when the slot fails (c), two slots booking only the ready
//! one (d), and the staged booking installing exactly what `Setup::model`
//! books (e).
//!
//! The wiring is `Setup::stage_model` + `Setup::startup_for` (the slots carry
//! the staged ids, no fresh reservation) + `Setup::spawn_with_registry`, the
//! registration reports come in through `RouterHandle::registry`, and the
//! books are read through `Views` and the `Core` `stop` hands back - the same
//! door `tests/actor.rs` drives the actor through.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::manual_async_fn,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport, Spawned,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::outcome::{EngineError, EngineResult};

use flowtilla_router::actor::{ReplicaBackend, RouterHandle};
use flowtilla_router::api::{Checked, Config, Hooks, Outcome, Reply, Setup, SlotEntry, StartupView, Views};
use flowtilla_router::core::types::{ModelId, ModelView, ReplicaId};

mod common;

use common::{drive, settle};

/// A backend that counts the starts the actor asks it for and then brings the
/// engine up (the spawn reported, `Ready` answered): the backends map is keyed
/// by `ReplicaId` (`docs/design.md` §3.1), so a start counted under the staged
/// replica is the proof that the backend of THAT replica is the one the router
/// used - and a start that ends well is what lets the granted join's load
/// finish and its grant arrive.
struct RecordingBackend {
    starts: Arc<AtomicUsize>,
}

impl Backend for RecordingBackend {
    fn start(
        &self,
        _spec: &LaunchSpec,
        generation: EngineGeneration,
        mut on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        self.starts.fetch_add(1, Ordering::SeqCst);
        async move {
            on_spawn(Spawned {
                pids: vec![4242],
                generation,
            });
            Ok(Ready {
                slots: 1,
                max_context: 0,
                info: BTreeMap::new(),
                capabilities: None,
            })
        }
    }

    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        async { Err(EngineError::Unsupported("the recording backend never unloads")) }
    }

    fn park(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        async { Err(EngineError::Unsupported("the recording backend never parks")) }
    }

    fn wake(&self, _free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        async { Err(EngineError::Unsupported("the recording backend never wakes")) }
    }

    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        async { Err(EngineError::Unsupported("the recording backend never evicts")) }
    }

    fn sleep(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        async { Err(EngineError::Unsupported("the recording backend never sleeps")) }
    }

    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        async { Err(EngineError::Unsupported("the recording backend never wakes from sleep")) }
    }

    fn exited(&self) -> impl Future<Output = Exit> + Send {
        std::future::pending::<Exit>()
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::new().with_can_unload(true)
    }

    fn death_note(&self) -> Option<String> {
        None
    }

    fn weights_bytes(&self) -> Option<u64> {
        None
    }

    fn launch_fingerprint(&self) -> String {
        "recording".to_string()
    }
}

/// The backends map of `tests/actor.rs`' `one_backend`: one engine under one
/// replica.
fn one_backend(replica: ReplicaId, engine: Arc<dyn ReplicaBackend>) -> BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> {
    let mut backends = BTreeMap::new();
    backends.insert(replica, engine);
    backends
}

/// A round trip through the work channel: when the read is back, every
/// command sent before it has been read by the loop - one the gate holds
/// included (`tests/actor.rs`' `synced`).
async fn synced(handle: &RouterHandle) {
    let waiter = handle.views(Views::Slots).expect("the actor takes the read");
    settle(waiter).await.expect("the views read always answers");
}

/// The registry's published state as the HTTP layer reads it.
fn startup_view(handle: &RouterHandle) -> StartupView {
    handle
        .startup()
        .expect("this router was started with the registry")
        .borrow_and_update()
        .clone()
}

/// (a) A staged model is not in the books before ready: its `Join` is held at
/// the registry's gate - the wait of `serve/router.py` 726-735 - and no view
/// lists it (`core.models` membership is the Python's `services`).
#[tokio::test(start_paused = true)]
async fn a_staged_model_is_held_at_the_gate_until_ready() {
    let mut setup = Setup::new(Config::default());
    let (model, _replica) = setup.stage_model("Alpha", 0, Vec::new());
    let registry = setup.startup_for([(model, SlotEntry::new("Alpha", "a.basalt", 0))]);
    let handle = setup.spawn_with_registry(registry, BTreeMap::new(), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("room on the bounded channel");
    synced(&handle).await;

    let view = startup_view(&handle);
    assert_eq!(view.waiting, 1, "the join for the staged model stands in the registry");
    let views = handle.views(Views::Telemetry).expect("the actor takes the read");
    let Reply::Telemetry(telemetry) = settle(views).await.expect("the read answers") else {
        panic!("the views read answers with its figures");
    };
    assert!(
        telemetry.models.iter().all(|entry| entry.model != "Alpha"),
        "a staged model is in none of the books before its slot is ready"
    );

    let stopped = handle.stop().await.expect("the actor stops");
    assert!(
        !stopped.models.contains_key(&model),
        "the stop books nothing that was staged"
    );
    if let Ok(Reply::Granted { .. }) = settle(waiter).await {
        panic!("the staged model was granted before it was ready");
    }
}

/// (b) After `ctl.ready(index, ..)` the held `Join` proceeds: the model is
/// booked with its staged replica - one model per name, no second stub - and
/// the backend keyed by that replica is the one used (rule 12c's `add_service`
/// at READY, `serve/router.py` 699-713).
#[tokio::test(start_paused = true)]
async fn ready_installs_the_staged_model_with_its_replica_and_backend() {
    let mut setup = Setup::new(Config::default());
    let (model, replica) = setup.stage_model("Alpha", 0, Vec::new());
    let registry = setup.startup_for([(model, SlotEntry::new("Alpha", "a.basalt", 0))]);
    let starts = Arc::new(AtomicUsize::new(0));
    let engine: Arc<dyn ReplicaBackend> = Arc::new(RecordingBackend {
        starts: Arc::clone(&starts),
    });
    let handle = setup.spawn_with_registry(registry, one_backend(replica, engine), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("room on the bounded channel");
    synced(&handle).await;
    assert_eq!(
        startup_view(&handle).waiting,
        1,
        "the join stands until the slot is ready"
    );

    handle
        .registry()
        .ready(0, Checked::served("Alpha"))
        .expect("the report stands");
    synced(&handle).await;

    assert_eq!(
        settle(waiter).await.expect("the woken join is answered"),
        Reply::Granted { turn, replica },
        "the held join proceeds on the staged replica"
    );
    drive().await;
    assert_eq!(
        starts.load(Ordering::SeqCst),
        1,
        "the backend keyed by the staged replica is the one the actor used"
    );

    let stopped = handle.stop().await.expect("the actor stops");
    assert_eq!(stopped.models.len(), 1, "one model per name: no second stub");
    let entry = stopped.models.get(&model).expect("the staged model is booked");
    assert_eq!(entry.name, "Alpha", "the model stands under the slot's name");
    assert_eq!(entry.replicas, vec![replica], "the staged replica is the model's");
    assert!(
        stopped.replicas.contains_key(&replica),
        "the staged replica joins the core's books"
    );
}

/// (c) `ctl.failed(index, why)` gives the held `Join` the refusal's answer -
/// the Python's `ModelUnavailable` text, `serve/router.py` 726-735 mapped to
/// the 503 of `serve/handler.py` 874-875 - and the model never appears in the
/// books: a `Views` read lists no such model.
#[tokio::test(start_paused = true)]
async fn a_failed_slot_answers_its_join_and_never_books() {
    let mut setup = Setup::new(Config::default());
    let (model, replica) = setup.stage_model("Alpha", 0, Vec::new());
    let registry = setup.startup_for([(model, SlotEntry::new("Alpha", "a.basalt", 0))]);
    let handle = setup.spawn_with_registry(registry, BTreeMap::new(), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("room on the bounded channel");
    synced(&handle).await;

    handle.registry().failed(0, "no weights").expect("the report stands");
    synced(&handle).await;

    let Reply::Error {
        error: Outcome::ModelUnavailable { message },
    } = settle(waiter).await.expect("the refusal is answered")
    else {
        panic!("the failed slot answers its join with the refusal");
    };
    assert_eq!(
        message, "Alpha did not start: no weights",
        "the refusal's text, as the Python's"
    );

    let views = handle.views(Views::Telemetry).expect("the actor takes the read");
    let Reply::Telemetry(telemetry) = settle(views).await.expect("the read answers") else {
        panic!("the views read answers with its figures");
    };
    assert!(
        telemetry.models.iter().all(|entry| entry.model != "Alpha"),
        "the refused model is in no book"
    );

    let stopped = handle.stop().await.expect("the actor stops");
    assert!(
        !stopped.models.contains_key(&model),
        "a failed slot never books its model"
    );
    assert!(!stopped.replicas.contains_key(&replica), "nor its replica");
}

/// (d) Two slots, one ready and one failed: only the ready one is booked -
/// the per-model refusal of rule 12c over the staged hook.
#[tokio::test(start_paused = true)]
async fn two_slots_book_only_the_ready_one() {
    let mut setup = Setup::new(Config::default());
    let (alpha, alpha_replica) = setup.stage_model("Alpha", 0, Vec::new());
    let (beta, beta_replica) = setup.stage_model("Beta", 1, Vec::new());
    let registry = setup.startup_for([
        (alpha, SlotEntry::new("Alpha", "a.basalt", 0)),
        (beta, SlotEntry::new("Beta", "b.basalt", 0)),
    ]);
    let starts = Arc::new(AtomicUsize::new(0));
    let engine: Arc<dyn ReplicaBackend> = Arc::new(RecordingBackend {
        starts: Arc::clone(&starts),
    });
    let handle = setup.spawn_with_registry(registry, one_backend(alpha_replica, engine), None, Hooks::logging());

    let alpha_turn = handle.ids().next_turn();
    let alpha_waiter = handle
        .join(alpha_turn, alpha, true, false, None, String::new())
        .expect("room on the bounded channel");
    let beta_turn = handle.ids().next_turn();
    let beta_waiter = handle
        .join(beta_turn, beta, true, false, None, String::new())
        .expect("room on the bounded channel");
    synced(&handle).await;
    assert_eq!(
        startup_view(&handle).waiting,
        2,
        "both joins stand until their slots move"
    );

    handle
        .registry()
        .ready(0, Checked::served("Alpha"))
        .expect("the report stands");
    handle.registry().failed(1, "no vram").expect("the report stands");
    synced(&handle).await;

    assert_eq!(
        settle(alpha_waiter).await.expect("the ready one proceeds"),
        Reply::Granted {
            turn: alpha_turn,
            replica: alpha_replica
        },
        "the ready slot's join proceeds on its staged replica"
    );
    let Reply::Error {
        error: Outcome::ModelUnavailable { message },
    } = settle(beta_waiter).await.expect("the failed one is refused")
    else {
        panic!("the failed slot answers its join with the refusal");
    };
    assert_eq!(message, "Beta did not start: no vram");

    let stopped = handle.stop().await.expect("the actor stops");
    assert_eq!(stopped.models.len(), 1, "only the ready slot is booked");
    assert!(stopped.models.contains_key(&alpha), "the ready one is in the books");
    assert!(!stopped.models.contains_key(&beta), "the failed one is not");
    assert!(stopped.replicas.contains_key(&alpha_replica));
    assert!(
        !stopped.replicas.contains_key(&beta_replica),
        "the refused replica is not booked"
    );
}

/// The `/metrics` figures' model rows of one router, read off `Views::
/// Telemetry` - the same door tests (a) and (c) read.
async fn telemetry_rows(handle: &RouterHandle) -> Vec<ModelView> {
    let views = handle.views(Views::Telemetry).expect("the actor takes the read");
    let Reply::Telemetry(telemetry) = settle(views).await.expect("the read answers") else {
        panic!("the views read answers with its figures");
    };
    telemetry.models
}

/// (e) What a staged booking installs at ready is EXACTLY what `Setup::model`
/// books: the same model row and the same replica row, field for field - the
/// staged entry and its replicas join the books under the slot's name as the
/// direct book left them (`add_service` at READY, `serve/router.py` 699-713 @
/// basalt 0db0a4faa), so the two bookings are indistinguishable once the slot
/// stands READY.
#[tokio::test(start_paused = true)]
async fn a_staged_booking_installs_exactly_what_setup_model_books() {
    // The direct book: `Setup::model`, in the core's books from the start.
    let mut direct_setup = Setup::new(Config::default());
    let (direct_model, direct_replica) = direct_setup.model("Alpha", 0, Vec::new());
    let direct = direct_setup.spawn(BTreeMap::new(), None, Hooks::logging());

    // The staged book of the SAME name, card and placements, registered at
    // ready through the registry's own door.
    let mut staged_setup = Setup::new(Config::default());
    let (staged_model, staged_replica) = staged_setup.stage_model("Alpha", 0, Vec::new());
    let registry = staged_setup.startup_for([(staged_model, SlotEntry::new("Alpha", "a.basalt", 0))]);
    let staged = staged_setup.spawn_with_registry(registry, BTreeMap::new(), None, Hooks::logging());

    staged
        .registry()
        .ready(0, Checked::served("Alpha"))
        .expect("the report stands");
    synced(&staged).await;
    synced(&direct).await;

    // Both Setups drew their ids from the same counters, so the rows name the
    // same ids - the comparison below is field for field, not by shape alone.
    assert_eq!(direct_model, staged_model, "the two bookings draw the same model id");
    assert_eq!(direct_replica, staged_replica, "and the same replica id");

    let direct_rows = telemetry_rows(&direct).await;
    let staged_rows = telemetry_rows(&staged).await;
    assert_eq!(direct_rows.len(), 1, "the direct book lists the model once");
    assert_eq!(staged_rows.len(), 1, "the staged booking installs the model once");
    let direct_row = &direct_rows[0];
    let staged_row = &staged_rows[0];
    assert_eq!(direct_row.model, staged_row.model, "the model row's name");
    assert_eq!(direct_row.pool, staged_row.pool, "the model row's pool flag");
    assert_eq!(
        direct_row.replicas.len(),
        staged_row.replicas.len(),
        "the model row's replica count"
    );
    for (direct_rep, staged_rep) in direct_row.replicas.iter().zip(&staged_row.replicas) {
        assert_eq!(direct_rep.replica, staged_rep.replica, "the replica row's id");
        assert_eq!(
            direct_rep.generation, staged_rep.generation,
            "the replica row's generation"
        );
        assert_eq!(direct_rep.cards, staged_rep.cards, "the replica row's cards");
        assert_eq!(
            direct_rep.loading, staged_rep.loading,
            "the replica row's load under way"
        );
    }

    direct.stop().await.expect("the actor stops");
    staged.stop().await.expect("the actor stops");
}

/// The ids the tests name, kept honest: a staged model's id comes from the
/// core's counters like every other id (`docs/design.md` §3.2), and a second
/// stage draws a second one - no two staged models share an id.
#[test]
fn staged_ids_come_from_the_cores_counters() {
    let mut setup = Setup::new(Config::default());
    let (first, first_replica) = setup.stage_model("Alpha", 0, Vec::new());
    let (second, second_replica) = setup.stage_model("Beta", 1, Vec::new());
    assert_ne!(first, second, "the two staged models draw distinct ids");
    assert_ne!(first_replica, second_replica, "and so do their replicas");
    let _: ModelId = first;
    let _: ReplicaId = second_replica;
}
