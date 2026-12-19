//! PL1a: placement launch specs reach the launch (the actor side of
//! `docs/plan.md` PL1a). `Setup::placement_launch_spec(model, placement, spec)`
//! keys a launch spec by `(model, placement)` - the variant's words and cards
//! the start-up wiring books per placement (Python books one Service per
//! placement, `serve/server.py` 765-776 @ basalt 0db0a4faa; PL1b hands them
//! over) - and the actor's `launch_spec` reads the placement's spec FIRST for
//! a replica that stands on a placement, then the model-wide
//! [`Setup::launch_spec`](flowtilla_router::api::Setup::launch_spec), then the
//! name-only fallback. The replica's own cards ride on top where the stored
//! spec names none (`PL1b`: `place()` calls `use_placement` after it records
//! its choice, R1.8's `use`, and a placement's spec carries the engine's cards
//! alone, the replica's books carrying the encoder card folded in), so a fresh
//! load launches on the placement's engine cards.
//!
//! The door is `flowtilla_router::api` and the engine's words ride a recording
//! `flowtilla_engine::backend::Backend` of this file, the same rig
//! `tests/api_launch_spec.rs` uses; the done-when's "a load on each of two
//! placements launches with its own words and cards" is one test here, and the
//! live DeepSeek shape (`"gpu": "all"` + `"gpu-mode": "split"` ahead of
//! `"gpu": "any"`, the config's own expansion) is another.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::unwrap_used
)]

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::mpsc;

use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport, Spawned,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::outcome::{EngineError, EngineResult};

use flowtilla_router::api::{Config, Hooks, Reply, Setup, Views};
use flowtilla_router::core::types::ReplicaId;

mod common;

use common::settle;

/// A test backend that reports the [`LaunchSpec`] of EVERY start it takes over
/// a channel, in order (the workspace bans the locks - clippy.toml: "use
/// channels or task-local state instead" - so the recording rides the channel
/// the test holds the reading end of): the tests read them back to check what
/// the actor handed each launch - the placement's words and the placement's
/// cards (PL1a).
struct SpecRecorder {
    /// The specs of the starts taken, in order, to the test.
    tx: mpsc::UnboundedSender<LaunchSpec>,
    /// The next pid to report, so each start's tree is its own.
    next_pid: AtomicU32,
}

impl SpecRecorder {
    /// A recorder over the channel the test reads: the sending end and the
    /// reading end, the test keeping the latter.
    fn new() -> (Self, mpsc::UnboundedReceiver<LaunchSpec>) {
        let (tx, rx) = mpsc::unbounded_channel();
        (
            Self {
                tx,
                next_pid: AtomicU32::new(4000),
            },
            rx,
        )
    }
}

/// Waits, bounded, until `total` specs have been recorded in all, pushing
/// every one onto `into` (the test's own list, so a second load's wait reads
/// the second spec and keeps the first's).
async fn await_specs(rx: &mut mpsc::UnboundedReceiver<LaunchSpec>, into: &mut Vec<LaunchSpec>, total: usize) {
    tokio::time::timeout(Duration::from_secs(30), async {
        while into.len() < total {
            match rx.recv().await {
                Some(spec) => into.push(spec),
                None => panic!("the recorder ended before {total} starts"),
            }
        }
    })
    .await
    .expect("the backend saw its start");
}

impl Backend for SpecRecorder {
    /// Records the spec, reports one pid and comes up: the start's whole
    /// answer, so the load ends and the actor needs no clock to drive it.
    fn start(
        &self,
        spec: &LaunchSpec,
        generation: EngineGeneration,
        mut on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        let _ = self.tx.send(spec.clone());
        let pid = self.next_pid.fetch_add(1, Ordering::SeqCst);
        on_spawn(Spawned {
            pids: vec![pid],
            generation,
        });
        std::future::ready(Ok(Ready {
            slots: 1,
            max_context: 4096,
            info: BTreeMap::new(),
            capabilities: None,
        }))
    }

    /// Ends quietly.
    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        std::future::ready(Ok(()))
    }

    /// Cannot park: the test never asks a park of it.
    fn park(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        std::future::ready(Err(EngineError::Unsupported("park")))
    }

    /// Nothing to wake.
    fn wake(&self, _free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        std::future::ready(Ok(()))
    }

    /// Ends quietly.
    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        std::future::ready(Ok(()))
    }

    /// Cannot sleep: the test never asks a sleep of it.
    fn sleep(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        std::future::ready(Err(EngineError::Unsupported("sleep")))
    }

    /// Nothing to wake.
    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        std::future::ready(Ok(()))
    }

    /// The process never goes: the recorder has no process.
    fn exited(&self) -> impl Future<Output = Exit> + Send {
        std::future::pending()
    }

    /// The plain `ProcessEngine` capabilities, like the fakes'.
    fn capabilities(&self) -> Capabilities {
        Capabilities::new().with_can_unload(true)
    }

    /// It never died.
    fn death_note(&self) -> Option<String> {
        None
    }

    /// The weights size is unknown.
    fn weights_bytes(&self) -> Option<u64> {
        None
    }

    /// The one fingerprint of this recorder.
    fn launch_fingerprint(&self) -> String {
        "spec-recorder".to_string()
    }
}

/// One engine word pair, as a placement's spec carries it.
fn words(value: &str) -> Vec<String> {
    vec!["--words".to_string(), value.to_string()]
}

/// A rig over one cold model `"m"` on one card, two placements (card 0 and
/// card 1, one group each) and one per-placement spec each, spawned behind a
/// [`SpecRecorder`]. The model is written with a card of its own (9): every
/// launch must carry the placements' cards, never the written one. Returns the
/// handle, the reading end of the recorded specs, the model and the two
/// placements.
fn two_placements() -> (
    flowtilla_router::api::RouterHandle,
    mpsc::UnboundedReceiver<LaunchSpec>,
    flowtilla_router::core::types::ModelId,
    flowtilla_router::core::types::PlacementId,
    flowtilla_router::core::types::PlacementId,
) {
    let mut setup = Setup::new(Config::default());
    let p0 = setup.placement(0, Some(BTreeSet::from([0u32])), None);
    let p1 = setup.placement(0, Some(BTreeSet::from([1u32])), None);
    let (model, replica) = setup.model("m", 9, vec![p0, p1]);
    setup.placement_launch_spec(
        model,
        p0,
        LaunchSpec::new("m", "/packs/a.basalt").with_engine_words(words("a")),
    );
    setup.placement_launch_spec(
        model,
        p1,
        LaunchSpec::new("m", "/packs/b.basalt").with_engine_words(words("b")),
    );
    let (recorder, rx) = SpecRecorder::new();
    let recorder = Arc::new(recorder);
    let backends: BTreeMap<ReplicaId, Arc<dyn flowtilla_router::api::ReplicaBackend>> = BTreeMap::from([(
        replica,
        Arc::clone(&recorder) as Arc<dyn flowtilla_router::api::ReplicaBackend>,
    )]);
    let handle = setup.spawn(backends, None, Hooks::logging());
    (handle, rx, model, p0, p1)
}

/// Waits, bounded, until the model's engine reads up or down in the router's
/// published figures (a replica's generation: `Some` with an engine standing,
/// `None` with none), and returns the last telemetry the read answered with.
async fn await_engine(
    handle: &flowtilla_router::api::RouterHandle,
    name: &str,
    up: bool,
) -> flowtilla_router::api::TelemetryView {
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let views = handle.views(Views::Telemetry).expect("the actor takes the read");
            let reply = settle(views).await.expect("the read answers");
            let Reply::Telemetry(telemetry) = reply else {
                panic!("the views read answers with its figures");
            };
            let generation = telemetry
                .models
                .iter()
                .find(|entry| entry.model == name)
                .and_then(|entry| entry.replicas.first())
                .and_then(|replica| replica.generation);
            if up == generation.is_some() {
                return *telemetry;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the engine's state settles")
}

/// PL1a done-when: a load on each of two placements launches with its own
/// words and cards. The first load takes the first placement - the round-robin
///'s pointer is at its first tied candidate - and the second load, after the
/// unload and the round-robin's move past the placement the first load used
/// (R1.6), takes the second: its pack path, its engine words and its cards,
/// never the card the model was written with.
#[tokio::test]
async fn a_load_on_each_of_two_placements_launches_with_its_own_words_and_cards() {
    let (handle, mut rx, model, _p0, _p1) = two_placements();

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the load is queued");
    settle(waiter).await.expect("the load is answered");
    let mut specs = Vec::new();
    await_specs(&mut rx, &mut specs, 1).await;
    assert_eq!(specs.len(), 1, "the first load launched once");
    assert_eq!(specs[0].model_path, "/packs/a.basalt", "the first placement's pack");
    assert_eq!(specs[0].engine_words, words("a"), "the first placement's words");
    assert_eq!(
        specs[0].cards,
        vec![0],
        "the first placement's cards, not the written 9"
    );

    let _waiter = handle.unload(model, None, None, None).expect("the unload is queued");
    await_engine(&handle, "m", false).await;

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the load is queued");
    settle(waiter).await.expect("the load is answered");
    await_specs(&mut rx, &mut specs, 2).await;
    assert_eq!(specs.len(), 2, "the second load launched once more");
    assert_eq!(specs[1].model_path, "/packs/b.basalt", "the second placement's pack");
    assert_eq!(specs[1].engine_words, words("b"), "the second placement's words");
    assert_eq!(
        specs[1].cards,
        vec![1],
        "the second placement's cards, not the written 9"
    );

    handle.stop().await.expect("the actor stopped");
}

/// PL1a done-when: split then any on the live DeepSeek shape. The placements
/// are the config crate's own expansion of the shape the live entry writes
/// (`"gpu": "all"` with `"gpu-mode": "split"` - one placement over every card -
/// ahead of `"gpu": "any"` - one placement per card, `serve/config.py` 183-200
/// @ basalt 0db0a4faa), booked as they expand. The load takes the split - the
/// first group's one candidate - and launches ONE engine with all its cards and
/// the split's own words: a split placement is one engine, not a pool.
#[tokio::test]
async fn split_then_any_on_the_live_deepseek_shape_launches_one_engine() {
    use flowtilla_config::placements::parse_placements;
    let shape = serde_json::json!([
        { "gpu": "all", "gpu-mode": "split" },
        { "gpu": "any" }
    ]);
    let stood = parse_placements("models.deepseek41", &shape, 4).expect("the live shape parses");
    assert_eq!(stood.len(), 5, "the split plus one placement per card: {stood:?}");

    let mut setup = Setup::new(Config::default());
    let placements: Vec<_> = stood
        .iter()
        .map(|one| {
            setup.placement(
                one.group,
                Some(one.cards.iter().copied().collect::<BTreeSet<u32>>()),
                one.gpu_mode,
            )
        })
        .collect();
    let (model, replica) = setup.model("ds", 9, placements.clone());
    // The split's spec: the words and the gpu-mode the config's own expansion
    // carries for it (PL1b books a placement's variant into its spec).
    setup.placement_launch_spec(
        model,
        placements[0],
        LaunchSpec::new("ds", "/packs/ds.basalt")
            .with_engine_words(stood[0].words.clone())
            .with_gpu_mode(Some("split".to_string())),
    );
    let (recorder, mut rx) = SpecRecorder::new();
    let recorder = Arc::new(recorder);
    let backends: BTreeMap<ReplicaId, Arc<dyn flowtilla_router::api::ReplicaBackend>> = BTreeMap::from([(
        replica,
        Arc::clone(&recorder) as Arc<dyn flowtilla_router::api::ReplicaBackend>,
    )]);
    let handle = setup.spawn(backends, None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the load is queued");
    settle(waiter).await.expect("the load is answered");

    let mut specs = Vec::new();
    await_specs(&mut rx, &mut specs, 1).await;
    assert_eq!(specs.len(), 1, "the split is ONE engine: one start, not a pool's");
    assert_eq!(specs[0].model_path, "/packs/ds.basalt");
    assert_eq!(specs[0].engine_words, stood[0].words, "the split's own words");
    assert_eq!(specs[0].gpu_mode.as_deref(), Some("split"), "the split's gpu-mode");
    assert_eq!(
        specs[0].cards,
        vec![0, 1, 2, 3],
        "every card of the split, as one engine's cards, not the written 9"
    );
    // one engine, not a pool: the router books the model with one replica.
    let telemetry = await_engine(&handle, "ds", true).await;
    let entry = telemetry
        .models
        .iter()
        .find(|entry| entry.model == "ds")
        .expect("the model");
    assert!(!entry.pool, "a split placement is not a pool");
    assert_eq!(entry.replicas.len(), 1);

    handle.stop().await.expect("the actor stopped");
}

/// PL1a: the placement's spec is read FIRST - where a model carries both a
/// model-wide spec and a placement's own, the launch on that placement takes
/// the placement's words (the model-wide spec is the fallback, not the default
/// over a placement's).
#[tokio::test]
async fn the_placement_spec_is_read_before_the_model_wide_one() {
    let mut setup = Setup::new(Config::default());
    let p0 = setup.placement(0, Some(BTreeSet::from([0u32])), None);
    let (model, replica) = setup.model("m", 9, vec![p0]);
    setup.launch_spec(
        model,
        LaunchSpec::new("m", "/packs/wide.basalt").with_engine_words(words("wide")),
    );
    setup.placement_launch_spec(
        model,
        p0,
        LaunchSpec::new("m", "/packs/own.basalt").with_engine_words(words("own")),
    );
    let (recorder, mut rx) = SpecRecorder::new();
    let recorder = Arc::new(recorder);
    let backends: BTreeMap<ReplicaId, Arc<dyn flowtilla_router::api::ReplicaBackend>> = BTreeMap::from([(
        replica,
        Arc::clone(&recorder) as Arc<dyn flowtilla_router::api::ReplicaBackend>,
    )]);
    let handle = setup.spawn(backends, None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the load is queued");
    settle(waiter).await.expect("the load is answered");

    let mut specs = Vec::new();
    await_specs(&mut rx, &mut specs, 1).await;
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].model_path, "/packs/own.basalt", "the placement's spec wins");
    assert_eq!(specs[0].engine_words, words("own"));
    assert_eq!(specs[0].cards, vec![0], "the placement's cards ride on top");

    handle.stop().await.expect("the actor stopped");
}

/// PL1a: where no placement spec stands, the model-wide spec launches - with
/// the placement's cards on top (the `use` of `_place` joined them at the
/// place, R1.8). A model with no placements at all keeps today's model-wide
/// reading (`tests/api_launch_spec.rs` pins that).
#[tokio::test]
async fn the_model_wide_spec_launches_where_no_placement_spec_stands() {
    let mut setup = Setup::new(Config::default());
    let p0 = setup.placement(0, Some(BTreeSet::from([0u32])), None);
    let (model, replica) = setup.model("m", 9, vec![p0]);
    setup.launch_spec(
        model,
        LaunchSpec::new("m", "/packs/wide.basalt").with_engine_words(words("wide")),
    );
    let (recorder, mut rx) = SpecRecorder::new();
    let recorder = Arc::new(recorder);
    let backends: BTreeMap<ReplicaId, Arc<dyn flowtilla_router::api::ReplicaBackend>> = BTreeMap::from([(
        replica,
        Arc::clone(&recorder) as Arc<dyn flowtilla_router::api::ReplicaBackend>,
    )]);
    let handle = setup.spawn(backends, None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the load is queued");
    settle(waiter).await.expect("the load is answered");

    let mut specs = Vec::new();
    await_specs(&mut rx, &mut specs, 1).await;
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].model_path, "/packs/wide.basalt", "the model-wide spec");
    assert_eq!(specs[0].engine_words, words("wide"));
    assert_eq!(specs[0].cards, vec![0], "the placement's cards, not the written 9");

    handle.stop().await.expect("the actor stopped");
}

/// `PL1b` review (MEDIUM): a placement's stored spec carries the ENGINE's
/// cards while the replica's books carry the placement's cards with the
/// encoder card folded in (`_placement_cards`, serve/router.py:87-97 @ basalt
/// 0db0a4faa; `use_placement` moves the fold onto the replica) - the launch
/// takes the stored spec's cards, never the fold. This test failed before the
/// actor read the stored spec's cards first.
#[tokio::test]
async fn the_stored_spec_cards_stand_over_the_folded_replica_cards() {
    let mut setup = Setup::new(Config::default());
    // The placement books engine card 0 with its encoder card 1 folded in.
    let p0 = setup.placement(0, Some(BTreeSet::from([0u32, 1u32])), None);
    let (model, replica) = setup.model("m", 9, vec![p0]);
    setup.placement_launch_spec(model, p0, LaunchSpec::new("m", "/packs/a.basalt").with_cards(vec![0]));
    let (recorder, mut rx) = SpecRecorder::new();
    let recorder = Arc::new(recorder);
    let backends: BTreeMap<ReplicaId, Arc<dyn flowtilla_router::api::ReplicaBackend>> = BTreeMap::from([(
        replica,
        Arc::clone(&recorder) as Arc<dyn flowtilla_router::api::ReplicaBackend>,
    )]);
    let handle = setup.spawn(backends, None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the load is queued");
    settle(waiter).await.expect("the load is answered");
    let mut specs = Vec::new();
    await_specs(&mut rx, &mut specs, 1).await;
    assert_eq!(
        specs[0].cards,
        vec![0],
        "the engine's cards, never the folded encoder card"
    );

    handle.stop().await.expect("the actor stopped");
}
