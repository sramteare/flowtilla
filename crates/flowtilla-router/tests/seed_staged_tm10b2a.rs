//! TM10b-2a seed run (lane A): [`Setup::seed_requests`] reaches a staged model.
//!
//! Python seeds `requests_done` from the model's totals file at start-up
//! (`self.requests_done = merged["requests"]`, basalt @ 0db0a4faa
//! serve/service.py 310-311), so the first history row after a restart is
//! `r_{seed + 1:04d}` (2326). A staged model (`Setup::stage_model`, rule 12c)
//! stands in `Core::staged` until its slot turns READY, when
//! `registry::on_registered` installs its entry into the books as it stands;
//! the seed has to be written into that staged entry, or the restart seed is
//! dropped and the first request numbers from zero.
//!
//! The wiring is the one of `tests/staged_registry.rs` - `Setup::stage_model` +
//! `Setup::startup_for` + `Setup::spawn_with_registry`, the slot reported READY
//! through `RouterHandle::registry`, the engine the start-up grants brought up
//! by `flowtilla_engine::fake::FakeBackend` - and the accounting seam is the
//! [`AccountingHook`] the actor hands each accounted request to. The test stages
//! one model, seeds it 41, brings its slot to READY, runs one request to its
//! stored summary, and asserts the accounted number is 42 - the history row
//! `r_0042`.

use std::collections::BTreeMap;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

use flowtilla_engine::fake::FakeBackend;

use flowtilla_router::actor::ReplicaBackend;
use flowtilla_router::api::{AccountingHook, Checked, Config, Hooks, Reply, RequestSummary, Setup, SlotEntry, Views};
use flowtilla_router::core::types::{Generation, ReplicaId, RequestRecord};

mod common;

use common::{drive, settle};

/// The backends map of `tests/staged_registry.rs`' `one_backend`: one engine
/// under one replica.
fn one_backend(replica: ReplicaId, engine: Arc<dyn ReplicaBackend>) -> BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> {
    let mut backends = BTreeMap::new();
    backends.insert(replica, engine);
    backends
}

/// The accounting hook that records instead of logging: every accounted request
/// the actor hands it rides an unbounded channel to the test (the locks are
/// banned, `clippy.toml`: "use channels or task-local state instead").
struct Capturing {
    tx: Sender<(String, u64)>,
}

impl AccountingHook for Capturing {
    fn accounted(&self, model: &str, number: u64, _generation: Option<Generation>, _summary: &RequestSummary) {
        let _ = self.tx.send((model.to_string(), number));
    }

    fn totals_reset(&self, _model: &str, _ticket: u64) {}
}

/// Everything the hook recorded, in emission order; the test drains the
/// channel after the actor has stopped, so every send has landed.
fn recorded(rx: &Receiver<(String, u64)>) -> Vec<(String, u64)> {
    let mut numbers = Vec::new();
    while let Ok(pair) = rx.try_recv() {
        numbers.push(pair);
    }
    numbers
}

/// The summary the route reports, every field set to a value no default has
/// (the shape of `tests/accounting_tm10b2a.rs`' `reported`), so a stored
/// summary equal to this one is exactly the reported one.
fn reported() -> RequestSummary {
    RequestSummary {
        path: "/v1/chat/completions".to_string(),
        slot: Some(2),
        started_unix_s: 1_700_000_000.5,
        duration_s: 1.25,
        finish: "stop".to_string(),
        prompt_tokens: 11,
        reused: Some(3),
        output_tokens: 7,
        prompt_ms: Some(40.0),
        decode_ms: Some(80.0),
        generated: Some(9),
        ttft_s: Some(0.1),
        drafts_offered: Some(4),
        drafts_accepted: Some(2),
        hit_rate: Some(0.5),
        pcie_share: Some(0.25),
        ssd_share: Some(0.75),
        draft_len: Some(3.5),
    }
}

/// A round trip through the work channel: when the read is back, every command
/// sent before it has been read by the loop (the shape of
/// `tests/staged_registry.rs`' `synced`).
async fn synced(handle: &flowtilla_router::actor::RouterHandle) {
    let waiter = handle
        .views(Views::Slots)
        .unwrap_or_else(|err| panic!("the actor takes the read: {err}"));
    settle(waiter)
        .await
        .unwrap_or_else(|err| panic!("the views read always answers: {err}"));
}

/// Python: adapted - a model seeded from its totals file at start-up numbers
/// its first request from the seed, staged or not (`serve/service.py` 310-311,
/// 2326 @ basalt 0db0a4faa).
///
/// The property: a staged model seeded 41, brought READY and serving one
/// request to its stored summary, accounts that request as 42 - the history
/// row `r_0042` - because the seed landed on the staged entry `on_registered`
/// installs. A seed dropped at the staged gate would number it 1.
#[tokio::test(start_paused = true)]
async fn a_seeded_staged_model_numbers_its_first_request_from_the_seed() {
    let mut setup = Setup::new(Config::default());
    let (model, replica) = setup.stage_model("Alpha", 0, Vec::new());
    setup.seed_requests(model, 41);
    let registry = setup.startup_for([(model, SlotEntry::new("Alpha", "a.basalt", 0))]);
    let engine = Arc::new(FakeBackend::builder("Alpha").build());
    let (tx, rx) = channel();
    let accounting: Arc<dyn AccountingHook> = Arc::new(Capturing { tx });
    let mut hooks = Hooks::logging();
    hooks.accounting = accounting;
    let handle = setup.spawn_with_registry(registry, one_backend(replica, engine), None, hooks);

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .unwrap_or_else(|err| panic!("room on the bounded channel: {err}"));
    synced(&handle).await;
    handle
        .registry()
        .ready(0, Checked::served("Alpha"))
        .unwrap_or_else(|err| panic!("the report stands: {err}"));
    synced(&handle).await;

    let reply = settle(waiter)
        .await
        .unwrap_or_else(|err| panic!("the woken join is answered: {err}"));
    assert_eq!(
        reply,
        Reply::Granted { turn, replica },
        "the held join proceeds on the staged replica"
    );
    drive().await;

    let generation = handle
        .engine(replica)
        .unwrap_or_else(|| panic!("the engine stands"))
        .generation;
    handle
        .request_ended(turn, replica, generation, Some(reported()))
        .unwrap_or_else(|err| panic!("the ending report has room: {err}"));
    drive().await;

    let stopped = handle
        .stop()
        .await
        .unwrap_or_else(|err| panic!("the actor stops: {err}"));

    assert_eq!(
        recorded(&rx),
        vec![("Alpha".to_string(), 42)],
        "the seeded staged model accounts its first request from the seed: 42, not 1"
    );

    let records: Vec<RequestRecord> = stopped
        .history
        .get(&model)
        .unwrap_or_else(|| panic!("the model has a history"))
        .iter()
        .cloned()
        .collect();
    assert_eq!(records.len(), 1, "one stored request: {records:?}");
    assert_eq!(
        records[0].number,
        Some(42),
        "the stored record is number 42: {records:?}"
    );
    let rendered = flowtilla_router::records::rows(&records, 10);
    assert_eq!(
        rendered[0]["id"].as_str(),
        Some("r_0042"),
        "the history row renders as r_0042: {rendered:?}"
    );
}
