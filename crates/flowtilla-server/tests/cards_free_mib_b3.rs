//! B3: `GET /v1/cards`'s `free_mib` reflects the CURRENT card memory - the
//! scripted machine's figures, residents included - and not the boot snapshot
//! (`docs/design.md` §3.4: a sampler task reads `Hardware` on a fixed period
//! and sends `Event::Hw`; NVML never runs inside the core or on a handler).
//!
//! Python: `Router.card_state` (`serve/router.py` L1297-1315) answers each
//! card's `free_mib` from `Router.free_vram` (L401-408) - `vram.free_mib`
//! (`serve/util/vram.py` L76-86: NVML's `memory.free >> 20`, `None` where
//! unreadable), cached per card for `FREE_CACHE_S = 2.0` s. The Rust view
//! reads the router's last snapshot, and the card sampler
//! (`flowtilla_server::cards_sampler`) is what keeps that snapshot current
//! while the server serves - these tests drive it with `FakeHardware`, on a
//! spare port, with no load, unload or swap request anywhere: the readings
//! change on the machine's side (a resident engine holding memory, a card
//! NVML cannot read) and the view follows within the test's budget.
//!
//! The refresh needs no telemetry: the sampler is wired beside the telemetry
//! hub in `run`, never through it, so a `FLOWTILLA_TELEMETRY=off` boot
//! refreshes the card view alike - `the_helper_refreshes_without_telemetry`
//! stands in for that boot by driving the sampler's own step with no
//! telemetry wired at all.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use flowtilla_engine::fake::FakeBackend;
use flowtilla_hw::fake::FakeHardware;
use flowtilla_hw::hardware::Hardware;
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::cards_sampler;
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The free MiB the test server's boot snapshot carries (`testing.rs`'s
/// `machine_snapshot`): the figure the view shows before any sampler tick -
/// and the figure the bug froze the view at.
const BOOT_FREE: u64 = 20_000;
/// The first scripted machine's figures: card 0 and card 1, both different
/// from the boot figure and from each other.
const FIRST_FREE: u64 = 11_111;
const SECOND_FREE: u64 = 22_222;
/// The lower figure a resident engine's memory leaves on card 0: the reading
/// a re-scripted machine answers after the "load".
const RESIDENT_FREE: u64 = 3_333;
/// The scripted total - a figure different from every free figure above, so a
/// row built on the total (or on a used memory) fails these tests.
const TOTAL_MIB: u64 = 24_576;
/// The sampler's period in the tests: short enough that a bounded wait of a
/// few hundred milliseconds sees several ticks, long enough not to spin.
const PERIOD: Duration = Duration::from_millis(20);
/// The bound of a wait for a reading to land: several sampler periods plus
/// the actor's own trip, with room for a loaded test machine.
const BUDGET: Duration = Duration::from_secs(5);

/// One scripted card: the NVML reader's shape - listed with its total and
/// (optionally) its free MiB, `None` where the card cannot be read.
fn card(index: u32, free_mib: Option<u64>) -> flowtilla_hw::hardware::CardReading {
    flowtilla_hw::hardware::CardReading {
        nvml_index: index,
        cuda_index: Some(index),
        total_mib: Some(TOTAL_MIB),
        free_mib,
        processes: Some(Vec::new()),
    }
}

/// A scripted two-card machine: every card listed, the free figures as given
/// (`None` = a card NVML cannot read).
fn machine(free: [Option<u64>; 2]) -> Arc<FakeHardware> {
    let fake = FakeHardware::new();
    fake.set_card_count(2);
    fake.set_cards(vec![card(0, free[0]), card(1, free[1])]);
    fake.set_available_ram_mib(65_536);
    Arc::new(fake)
}

/// One server with the resident model `A` on card 0 and its engine wired:
/// the boot snapshot the server pushes stands at [`BOOT_FREE`] on both cards.
async fn server_with_a_resident() -> (TestServer, Arc<FakeBackend>) {
    let engine = Arc::new(FakeBackend::builder("A").build());
    let server = TestServer::start_with(&["A"], vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>], |_| {})
        .await
        .expect("the server starts");
    (server, engine)
}

/// Waits, bounded, for card `card`'s `free_mib` to read `want`, and answers
/// with the whole view once it does. A reading that never lands fails the
/// test by name: the view is what B3 is about.
async fn wait_for_free_mib(server: &TestServer, card: usize, want: Value) -> Value {
    let deadline = tokio::time::Instant::now() + BUDGET;
    loop {
        let (status, state) = server.get_json("/v1/cards").await;
        assert_eq!(status, 200, "the card view answers: {state}");
        let free = state["cards"][card]["free_mib"].clone();
        if free == want {
            return state;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "card {card} never reached free_mib {want} within {} s: {state}",
            BUDGET.as_secs()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// B3, the core: the sampler keeps `/v1/cards` current. The view starts at
/// the boot figure, follows the scripted machine's first reading, follows a
/// re-scripted machine whose card 0 lost free memory (the resident engine's
/// weights), and follows it back up (the engine's memory released - the
/// unload direction, simulated on the machine's side with no unload request);
/// through all of it the model stands resident on its card and no engine op
/// was ever asked for - the readings refreshed the view, nothing else moved.
#[tokio::test]
async fn the_cards_view_follows_the_machine_reading() {
    let (server, engine) = server_with_a_resident().await;
    // The boot reading: the view stands at the boot figure before any tick.
    let (status, state) = server.get_json("/v1/cards").await;
    assert_eq!(status, 200, "{state}");
    assert_eq!(state["cards"][0]["free_mib"], json!(BOOT_FREE), "{state}");
    assert_eq!(state["cards"][1]["free_mib"], json!(BOOT_FREE), "{state}");

    // The scripted machine and the sampler `run` spawns: every card it
    // reads, residents included, on a fixed period.
    let fake = machine([Some(FIRST_FREE), Some(SECOND_FREE)]);
    let reader: Arc<dyn Hardware> = fake.clone();
    let sampler = cards_sampler::CardsSampler::spawn(server.handle(), reader, PERIOD);

    // The first reading lands: the view carries the scripted figures,
    // changed from the boot snapshot.
    wait_for_free_mib(&server, 0, json!(FIRST_FREE)).await;
    wait_for_free_mib(&server, 1, json!(SECOND_FREE)).await;

    // A resident engine holds memory on card 0: the machine's reading drops,
    // and the view follows it - the figure the bug froze at boot.
    fake.set_cards(vec![card(0, Some(RESIDENT_FREE)), card(1, Some(SECOND_FREE))]);
    wait_for_free_mib(&server, 0, json!(RESIDENT_FREE)).await;

    // The engine's memory released (the unload direction): the reading rises
    // back, and the view follows - with no unload request anywhere.
    fake.set_cards(vec![card(0, Some(FIRST_FREE)), card(1, Some(SECOND_FREE))]);
    wait_for_free_mib(&server, 0, json!(FIRST_FREE)).await;

    // The view followed the readings and nothing else moved: the model still
    // stands on its card, and the sampler triggered no start, no unload, no
    // park and no wake - a reading refreshes readings, it decides nothing.
    let (status, state) = server.get_json("/v1/cards").await;
    assert_eq!(status, 200, "{state}");
    assert_eq!(state["cards"][0]["residents"], json!(["A"]), "{state}");
    assert_eq!(engine.starts(), 0, "the sampler triggered a start");
    assert_eq!(engine.unloads(), 0, "the sampler triggered an unload");
    assert_eq!(engine.parks(), 0, "the sampler triggered a park");
    assert_eq!(engine.wakes(), 0, "the sampler triggered a wake");
    sampler.stop().await;
}

/// B3, the None half: a card the machine cannot read stays `null` in the
/// view - Python's `vram.free_mib` answers `None` (`serve/util/vram.py`
/// L76-86) and `card_state` carries it as it is - never zero, and never a
/// figure the boot snapshot made up. The readable card beside it follows the
/// reading as usual.
#[tokio::test]
async fn an_unreadable_card_reports_null_not_zero() {
    let (server, _engine) = server_with_a_resident().await;
    let fake = machine([Some(FIRST_FREE), None]);
    let reader: Arc<dyn Hardware> = fake.clone();
    let sampler = cards_sampler::CardsSampler::spawn(server.handle(), reader, PERIOD);

    // The readable card follows the reading...
    wait_for_free_mib(&server, 0, json!(FIRST_FREE)).await;
    // ...and the unreadable one answers `null` - the boot figure is gone,
    // and zero would be a figure the machine never said.
    let state = wait_for_free_mib(&server, 1, Value::Null).await;
    assert!(state["cards"][1]["free_mib"].is_null(), "{state}");
    assert_ne!(state["cards"][1]["free_mib"], json!(0), "{state}");
    sampler.stop().await;
}

/// B3, the helper and the telemetry-off boot: the sampler's single step
/// refreshes the view with no period to wait on and no telemetry wired at
/// all - the `FLOWTILLA_TELEMETRY=off` boot's card view refreshes through
/// this same step (`run` wires the sampler beside the telemetry hub, never
/// through it), and the step itself names no telemetry.
#[tokio::test]
async fn the_helper_refreshes_without_telemetry() {
    let (server, _engine) = server_with_a_resident().await;
    let fake = machine([Some(7_777), Some(8_888)]);
    let reader: Arc<dyn Hardware> = fake.clone();
    // One step, driven here rather than by a period: the reading reaches the
    // actor the same door the sampler's loop and the boot reading take.
    assert!(
        cards_sampler::sample_once(&server.handle(), &reader, Instant::now()),
        "the reading reached the actor"
    );
    wait_for_free_mib(&server, 0, json!(7_777)).await;
    wait_for_free_mib(&server, 1, json!(8_888)).await;
}
