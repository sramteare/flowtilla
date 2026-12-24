use std::time::Duration;

use flowtilla_config::sampling::VramBudget;
use flowtilla_config::schema::ModelKind;
use flowtilla_hw::hardware::{CardReading, Snapshot};
use flowtilla_router::bounds::{QUEUE_DEADLINE, WORKER_BACKOFF_S};
use flowtilla_router::choice;
use flowtilla_router::core::state::Config;
use flowtilla_router::core::types::{
    Card, Effect, Event, ModelId, OpId, OpKind, OpResult, ReplicaId, Turn, TurnId, TurnKind, TurnState,
};
use flowtilla_router::driver::Driver;
use flowtilla_router::records::RequestSummary;

mod common;

use common::{cards, cold_replica, end_turn, placed, registered_model, resident, started_ops};

struct BusyService {
    driver: Driver,
    first: TurnId,
    second: TurnId,
    service_turn: TurnId,
}

fn service_driver(services: bool) -> Driver {
    Driver::new(Config {
        co_resident: true,
        services,
        ..Config::default()
    })
}

fn share_driver() -> Driver {
    Driver::new(Config {
        co_resident: true,
        services: true,
        card_share: true,
        card_share_reserve_mib: 1_000,
        ..Config::default()
    })
}

fn set_budget(driver: &mut Driver, model: ModelId, budget: u64) {
    match driver.core_mut().models.get_mut(&model) {
        Some(entry) => entry.vram_budget = Some(VramBudget::All(budget)),
        None => panic!("missing model {model:?}"),
    }
}

fn make_service(driver: &mut Driver, model: ModelId) {
    match driver.core_mut().models.get_mut(&model) {
        Some(entry) => entry.kind = ModelKind::Embeddings,
        None => panic!("missing model {model:?}"),
    }
}

fn cold_on(driver: &mut Driver, name: &str, card: Card) -> ModelId {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = cold_replica(core, model, cards(&[card]));
    registered_model(core, name, model, vec![replica], Vec::new())
}

fn resident_on(driver: &mut Driver, name: &str, card: Card, budget: Option<u64>) -> (ModelId, ReplicaId) {
    let (model, replica) = resident(driver.core_mut(), name, cards(&[card]));
    if let Some(budget) = budget {
        set_budget(driver, model, budget);
    }
    (model, replica)
}

fn placed_on(driver: &mut Driver, name: &str, card: Card, budget: Option<u64>) -> (ModelId, ReplicaId) {
    let (model, replica, _) = placed(driver, name, &[&[card]]);
    if let Some(budget) = budget {
        set_budget(driver, model, budget);
    }
    (model, replica)
}

fn sample_cards(driver: &mut Driver, free_mib: &[Option<u64>], total_mib: &[Option<u64>]) {
    let snapshot = Snapshot {
        taken_at: driver.now(),
        cards: free_mib
            .iter()
            .zip(total_mib)
            .enumerate()
            .map(|(index, (free, total))| {
                let Ok(index) = u32::try_from(index) else {
                    panic!("card index does not fit u32");
                };
                CardReading {
                    nvml_index: index,
                    cuda_index: Some(index),
                    total_mib: *total,
                    free_mib: *free,
                    processes: None,
                }
            })
            .collect(),
        available_ram_mib: Some(64 * 1_024),
    };
    driver.step(Event::Hw(snapshot));
}

fn sample_one(driver: &mut Driver, free_mib: [Option<u64>; 1], total_mib: [Option<u64>; 1]) {
    sample_cards(driver, &free_mib, &total_mib);
}

fn sample_two(driver: &mut Driver, free_mib: [Option<u64>; 2], total_mib: [Option<u64>; 2]) {
    sample_cards(driver, &free_mib, &total_mib);
}

fn sample_three(driver: &mut Driver, free_mib: [Option<u64>; 3], total_mib: [Option<u64>; 3]) {
    sample_cards(driver, &free_mib, &total_mib);
}

fn queue_turn(driver: &mut Driver, model: ModelId) -> TurnId {
    let now = driver.now();
    let core = driver.core_mut();
    let turn = core.next_turn();
    core.turns.insert(
        turn,
        Turn {
            model,
            kind: TurnKind::Request,
            holds: false,
            own_generation: false,
            state: TurnState::Queued {
                at: now,
                deadline: now + QUEUE_DEADLINE,
            },
            error: None,
            session: None,
            prefix: String::new(),
            live: None,
        },
    );
    core.queue.push_back(turn);
    if core.next_deadline.is_none() {
        core.next_deadline = Some(now + WORKER_BACKOFF_S);
    }
    turn
}

fn open_op(driver: &Driver) -> Option<(OpId, OpKind)> {
    let core = driver.core();
    driver
        .effects()
        .iter()
        .filter_map(|effect| match effect {
            Effect::StartOp { op, kind, .. } => Some((*op, *kind)),
            Effect::Reply(_)
            | Effect::Kill { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::PidProbe { .. }
            | Effect::ApplyVramReserve { .. }
            | Effect::RequestAccounted { .. }
            | Effect::TotalsReset { .. }
            | Effect::Log { .. }
            | Effect::SwapNote(_) => None,
        })
        .find(|(op, _)| core.ops.contains_key(op))
}

fn answer_open(driver: &mut Driver) {
    loop {
        let Some((op, kind)) = open_op(driver) else {
            return;
        };
        let result = match kind {
            OpKind::Unload => Ok(OpResult::Done),
            OpKind::Load => Ok(OpResult::Loaded { measured_mib: None }),
            OpKind::Park | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => {
                panic!("the pass opened {kind:?}, which this test does not answer")
            }
        };
        driver.complete_op(op, result);
    }
}

fn chat(driver: &mut Driver, model: ModelId) -> TurnId {
    let turn = driver.join(model);
    answer_open(driver);
    turn
}

fn end_with_summary(driver: &mut Driver, turn: TurnId, slot: u32, prompt: u32, output: u32) {
    let (replica, generation) = {
        let core = driver.core();
        let Some(current) = core.turns.get(&turn) else {
            panic!("missing turn {turn:?}");
        };
        match &current.state {
            TurnState::Running {
                replica, generation, ..
            } => (*replica, *generation),
            TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => {
                panic!("turn {turn:?} is not running")
            }
        }
    };
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: Some(Box::new(RequestSummary {
            slot: Some(slot),
            prompt_tokens: prompt,
            output_tokens: output,
            ..RequestSummary::default()
        })),
    });
}

fn is_running(driver: &Driver, turn: TurnId) -> bool {
    matches!(
        driver.core().turns.get(&turn).map(|turn| &turn.state),
        Some(TurnState::Running { .. })
    )
}

fn is_queued(driver: &Driver, turn: TurnId) -> bool {
    matches!(
        driver.core().turns.get(&turn).map(|turn| &turn.state),
        Some(TurnState::Queued { .. })
    )
}

fn is_failed(driver: &Driver, turn: TurnId) -> bool {
    matches!(
        driver.core().turns.get(&turn).map(|turn| &turn.state),
        Some(TurnState::Failed)
    )
}

fn has_load_or_unload(driver: &Driver) -> bool {
    started_ops(driver.effects())
        .iter()
        .any(|(_, kind)| matches!(*kind, OpKind::Load | OpKind::Unload))
}

fn has_op(ops: &[(ReplicaId, OpKind)], replica: ReplicaId, kind: OpKind) -> bool {
    ops.iter()
        .any(|(candidate_replica, candidate_kind)| *candidate_replica == replica && *candidate_kind == kind)
}

fn busy_setup_with_services(services: bool) -> (Driver, ModelId, TurnId, TurnId) {
    let mut driver = service_driver(services);
    sample_two(&mut driver, [Some(90_000), Some(90_000)], [Some(97_887), Some(97_887)]);
    let (llm_zero, _) = resident_on(&mut driver, "llm-zero", 0, None);
    let (llm_one, _) = resident_on(&mut driver, "llm-one", 1, None);
    let first = chat(&mut driver, llm_zero);
    let second = chat(&mut driver, llm_one);
    (driver, llm_zero, first, second)
}

fn busy_setup() -> (Driver, ModelId, TurnId, TurnId) {
    busy_setup_with_services(true)
}

fn finish_busy(mut driver: Driver, first: TurnId, second: TurnId) -> BusyService {
    let (service, _, _) = placed(&mut driver, "service", &[&[0], &[1]]);
    make_service(&mut driver, service);
    let service_turn = driver.join(service);
    BusyService {
        driver,
        first,
        second,
        service_turn,
    }
}

#[test]
fn a_service_waits_while_every_card_is_busy() {
    let (driver, _, first, second) = busy_setup();
    let scenario = finish_busy(driver, first, second);
    assert!(
        !has_load_or_unload(&scenario.driver)
            && is_running(&scenario.driver, scenario.first)
            && is_running(&scenario.driver, scenario.second)
            && is_queued(&scenario.driver, scenario.service_turn)
    );
}

#[test]
fn an_asr_service_waits_like_an_embeddings_one() {
    let (mut driver, llm_zero, _, _) = busy_setup();
    let (service, _, _) = placed(&mut driver, "service", &[&[0], &[1]]);
    match driver.core_mut().models.get_mut(&service) {
        Some(entry) => entry.kind = ModelKind::Asr,
        None => panic!("missing model {service:?}"),
    }
    let service_turn = driver.join(service);
    let new_turn = chat(&mut driver, llm_zero);
    assert!(is_running(&driver, new_turn) && is_queued(&driver, service_turn) && !has_load_or_unload(&driver));
}

#[test]
fn a_busy_llm_keeps_serving_while_a_service_waits() {
    let (driver, llm_zero, first, second) = busy_setup();
    let mut scenario = finish_busy(driver, first, second);
    let new_turn = chat(&mut scenario.driver, llm_zero);
    assert!(
        is_running(&scenario.driver, new_turn)
            && is_queued(&scenario.driver, scenario.service_turn)
            && !has_load_or_unload(&scenario.driver)
    );
}

#[test]
fn a_waiting_service_never_drains_a_busy_llm() {
    let (driver, llm_zero, first, second) = busy_setup();
    let mut scenario = finish_busy(driver, first, second);
    let new_turn = chat(&mut scenario.driver, llm_zero);
    end_turn(&mut scenario.driver, scenario.first);
    assert!(
        is_running(&scenario.driver, new_turn)
            && !started_ops(scenario.driver.effects())
                .iter()
                .any(|(_, kind)| *kind == OpKind::Unload)
            && is_queued(&scenario.driver, scenario.service_turn)
    );
}

#[test]
fn a_service_takes_the_idle_card() {
    let mut driver = Driver::new(Config {
        co_resident: true,
        services: true,
        swap_fewest_tokens: true,
        ..Config::default()
    });
    sample_two(&mut driver, [Some(90_000), Some(90_000)], [Some(97_887), Some(97_887)]);
    let (busy, busy_replica) = resident_on(&mut driver, "busy", 0, None);
    let (idle, idle_replica) = resident_on(&mut driver, "idle", 1, None);
    let busy_first = chat(&mut driver, busy);
    end_with_summary(&mut driver, busy_first, 1, 10, 0);
    let idle_first = chat(&mut driver, idle);
    end_with_summary(&mut driver, idle_first, 1, 1000, 0);
    let busy_turn = chat(&mut driver, busy);
    let (service, service_replica, _) = placed(&mut driver, "service", &[&[0], &[1]]);
    make_service(&mut driver, service);
    let _service_turn = driver.join(service);
    answer_open(&mut driver);
    let ops = started_ops(driver.effects());
    assert!(
        has_op(&ops, service_replica, OpKind::Load)
            && has_op(&ops, idle_replica, OpKind::Unload)
            && !ops.iter().any(|(replica, _)| *replica == busy_replica)
            && is_running(&driver, busy_turn)
            && !driver.core().residents.contains(&idle)
    );
}

#[test]
fn a_service_shares_beside_a_busy_budgeted_llm() {
    let mut driver = share_driver();
    sample_two(&mut driver, [Some(49_887), Some(90_000)], [Some(97_887), Some(97_887)]);
    let (llm, llm_replica) = resident_on(&mut driver, "llm", 0, Some(48_000));
    let llm_turn = chat(&mut driver, llm);
    let (service, service_replica) = placed_on(&mut driver, "service", 0, Some(4_000));
    make_service(&mut driver, service);
    let _service_turn = driver.join(service);
    answer_open(&mut driver);
    let ops = started_ops(driver.effects());
    assert!(
        has_op(&ops, service_replica, OpKind::Load)
            && !has_op(&ops, llm_replica, OpKind::Unload)
            && is_running(&driver, llm_turn)
    );
}

#[test]
fn a_service_waits_when_budgets_do_not_fit_then_loads_once_the_llm_is_idle() {
    let mut driver = share_driver();
    sample_two(&mut driver, [Some(2_887), Some(90_000)], [Some(97_887), Some(97_887)]);
    let (llm, llm_replica) = resident_on(&mut driver, "llm", 0, Some(95_000));
    let llm_turn = chat(&mut driver, llm);
    let (service, service_replica) = placed_on(&mut driver, "service", 0, Some(4_000));
    make_service(&mut driver, service);
    let service_turn = driver.join(service);
    let waited = is_queued(&driver, service_turn) && !has_load_or_unload(&driver);
    end_turn(&mut driver, llm_turn);
    answer_open(&mut driver);
    let ops = started_ops(driver.effects());
    assert!(
        waited
            && has_op(&ops, service_replica, OpKind::Load)
            && has_op(&ops, llm_replica, OpKind::Unload)
            && !driver.core().residents.contains(&llm)
    );
}

#[test]
fn a_waiting_service_turn_ends_at_its_queue_deadline_without_cutting_anything() {
    let (driver, _, first, second) = busy_setup();
    let mut scenario = finish_busy(driver, first, second);
    scenario.driver.advance(QUEUE_DEADLINE + Duration::from_secs(1));
    assert!(
        is_failed(&scenario.driver, scenario.service_turn)
            && is_running(&scenario.driver, scenario.first)
            && is_running(&scenario.driver, scenario.second)
            && !has_load_or_unload(&scenario.driver)
    );
}

#[test]
fn services_off_a_service_kind_swaps_like_a_chat_model() {
    let mut driver = service_driver(false);
    sample_two(&mut driver, [Some(2_887), Some(90_000)], [Some(97_887), Some(97_887)]);
    let (llm, llm_replica) = resident_on(&mut driver, "llm", 0, Some(95_000));
    let llm_turn = chat(&mut driver, llm);
    let (service, service_replica) = placed_on(&mut driver, "service", 0, Some(4_000));
    make_service(&mut driver, service);
    let service_turn = driver.join(service);
    let waited = is_queued(&driver, service_turn) && !has_load_or_unload(&driver);
    end_turn(&mut driver, llm_turn);
    answer_open(&mut driver);
    let ops = started_ops(driver.effects());
    assert!(
        waited
            && has_op(&ops, service_replica, OpKind::Load)
            && has_op(&ops, llm_replica, OpKind::Unload)
            && !driver.core().residents.contains(&llm)
    );

    let (driver, llm_zero, first, second) = busy_setup_with_services(false);
    let mut scenario = finish_busy(driver, first, second);
    let new_turn = scenario.driver.join(llm_zero);
    assert!(is_queued(&scenario.driver, new_turn));
}

#[derive(Clone, Copy, Debug)]
enum ParityScenario {
    ColdJoin,
    BusyColdJoin,
    LeastLoaded,
    Split,
}

fn parity_effects(services: bool, scenario: ParityScenario) -> String {
    let mut driver = service_driver(services);
    match scenario {
        ParityScenario::ColdJoin => {
            sample_two(&mut driver, [Some(90_000), None], [Some(97_887), None]);
            let first = cold_on(&mut driver, "cold-first", 0);
            let second = cold_on(&mut driver, "cold-second", 0);
            let _first_turn = driver.join(first);
            let _second_turn = driver.join(second);
            let third = cold_on(&mut driver, "cold-third", 0);
            let _third_turn = driver.join(third);
        }
        ParityScenario::BusyColdJoin => {
            sample_two(&mut driver, [Some(90_000), Some(90_000)], [Some(97_887), Some(97_887)]);
            let (busy, _) = resident_on(&mut driver, "busy", 0, None);
            let _busy_turn = chat(&mut driver, busy);
            let cold = placed_on(&mut driver, "cold", 0, None).0;
            let _cold_turn = driver.join(cold);
        }
        ParityScenario::LeastLoaded => {
            sample_two(&mut driver, [Some(1_000), Some(1_000)], [Some(97_887), Some(97_887)]);
            let (least, _) = resident_on(&mut driver, "least", 0, None);
            let (busy, _) = resident_on(&mut driver, "busy", 1, None);
            let _least_turn = chat(&mut driver, least);
            let _busy_turn_one = chat(&mut driver, busy);
            let _busy_turn_two = chat(&mut driver, busy);
            let (third, _, _) = placed(&mut driver, "third", &[&[0], &[1]]);
            let _third_turn = driver.join(third);
        }
        ParityScenario::Split => {
            sample_two(&mut driver, [Some(90_000), Some(90_000)], [Some(97_887), Some(97_887)]);
            let (split, _, _) = placed(&mut driver, "split", &[&[0], &[1]]);
            let single_zero = placed_on(&mut driver, "single-zero", 0, None).0;
            let single_one = placed_on(&mut driver, "single-one", 1, None).0;
            let _split_turn = driver.join(split);
            let _single_zero_turn = driver.join(single_zero);
            let _single_one_turn = driver.join(single_one);
        }
    }
    format!("{:?}", driver.effects())
}

#[test]
fn with_services_on_and_no_service_every_decision_is_unchanged() {
    for scenario in [
        ParityScenario::ColdJoin,
        ParityScenario::BusyColdJoin,
        ParityScenario::LeastLoaded,
        ParityScenario::Split,
    ] {
        assert_eq!(
            parity_effects(false, scenario),
            parity_effects(true, scenario),
            "scenario {scenario:?}"
        );
    }
}

#[test]
fn a_cold_llm_loads_beside_while_a_service_waits() {
    let mut driver = service_driver(true);
    sample_three(
        &mut driver,
        [Some(90_000), Some(90_000), Some(90_000)],
        [Some(97_887), Some(97_887), Some(97_887)],
    );
    let (llm_zero, llm_zero_replica) = resident_on(&mut driver, "llm-zero", 0, None);
    let (llm_one, llm_one_replica) = resident_on(&mut driver, "llm-one", 1, None);
    let _first = chat(&mut driver, llm_zero);
    let _second = chat(&mut driver, llm_one);
    let (service, _, _) = placed(&mut driver, "service", &[&[0], &[1]]);
    make_service(&mut driver, service);
    let service_turn = driver.join(service);
    let (cold, cold_replica) = placed_on(&mut driver, "cold", 2, None);
    let _cold_turn = driver.join(cold);
    let ops = started_ops(driver.effects());
    assert!(
        has_op(&ops, cold_replica, OpKind::Load)
            && is_queued(&driver, service_turn)
            && !has_op(&ops, llm_zero_replica, OpKind::Unload)
            && !has_op(&ops, llm_one_replica, OpKind::Unload)
    );
}

#[test]
fn a_resident_with_only_a_queued_turn_is_not_idle_for_a_service() {
    let mut driver = service_driver(true);
    sample_one(&mut driver, [Some(90_000)], [Some(97_887)]);
    let (llm, _) = resident_on(&mut driver, "llm", 0, None);
    let _queued_turn = queue_turn(&mut driver, llm);
    let (service, _, _) = placed(&mut driver, "service", &[&[0]]);
    make_service(&mut driver, service);
    assert!(choice::service_waits(driver.core(), service, &[]));
}
