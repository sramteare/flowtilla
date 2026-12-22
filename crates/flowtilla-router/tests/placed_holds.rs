//! Placed holds (P6.10 slice 1): the router chooses the cards for a
//! reserve that names only a count, among free or idle-resident cards.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::BTreeSet;
use std::time::Duration;

use flowtilla_config::placements::GpuMode;
use flowtilla_hw::hardware::{CardReading, PidIdentity, Snapshot};
use flowtilla_router::core::state::{Config, Model, Placement, Replica};
use flowtilla_router::core::types::{
    Card, Cards, Effect, Event, Generation, HoldId, HoldState, ModelId, Need, OpId, OpKind, OpResult, Place, ReplicaId,
    ReplicaState, Reply, Reserve, ReserveAnswer, Turn, TurnId, TurnKind, TurnState, Views,
};
use flowtilla_router::driver::Driver;

fn driver_placed() -> Driver {
    Driver::new(Config {
        co_resident: true,
        placed_holds: true,
        ..Config::default()
    })
}

fn reserved(effects: &[Effect]) -> Vec<(HoldId, ReserveAnswer)> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Reply(Reply::Reserved { hold, answer, .. }) => Some((*hold, answer.clone())),
            Effect::Reply(_)
            | Effect::StartOp { .. }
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
        .collect()
}

fn telemetry(driver: &mut Driver) -> flowtilla_router::api::TelemetryView {
    let effects = driver.step(Event::Views(Views::Telemetry));
    effects
        .iter()
        .find_map(|effect| {
            let Effect::Reply(reply) = effect else {
                return None;
            };
            let Reply::Telemetry(view) = reply else {
                return None;
            };
            Some((**view).clone())
        })
        .expect("telemetry view")
}

fn sample(driver: &mut Driver, free: &[(u32, u64)]) {
    let snapshot = Snapshot {
        taken_at: driver.now(),
        cards: free
            .iter()
            .map(|(card, mib)| CardReading {
                nvml_index: *card,
                cuda_index: Some(*card),
                total_mib: Some(65536),
                free_mib: Some(*mib),
                processes: Some(Vec::new()),
            })
            .collect(),
        available_ram_mib: Some(64 * 1024),
    };
    driver.step(Event::Hw(snapshot));
}

fn place(
    driver: &mut Driver,
    count: u32,
    holder: &str,
    pid: Option<u32>,
    wait: Option<Duration>,
    max: Option<Duration>,
) -> (TurnId, Vec<Effect>) {
    let turn = driver.core().next_turn();
    let effects = driver.step(Event::Place(Place {
        count,
        holder: holder.to_string(),
        pid,
        wait,
        max,
        turn,
    }));
    (turn, effects)
}

fn reserve(driver: &mut Driver, cards: &[Card], holder: &str, pid: Option<u32>) -> Vec<Effect> {
    let turn = driver.core().next_turn();
    driver.step(Event::Reserve(Reserve {
        cards: cards.to_vec(),
        holder: holder.to_string(),
        pid,
        turn,
    }))
}

fn resident(driver: &mut Driver, name: &str, cards: Cards) -> (ModelId, ReplicaId, Generation) {
    let model = driver.core().next_model();
    let replica = driver.core().next_replica();
    let generation = driver.core().next_generation();
    driver.core_mut().replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Resident {
                placement: None,
                generation,
                pid: Some(u32::try_from(replica.0).expect("small").saturating_add(1000)),
                draining: None,
                drain_deadline: None,
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards,
        },
    );
    driver
        .core_mut()
        .models
        .insert(model, Model::new(name.to_string(), vec![replica], Vec::new()));
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);
    (model, replica, generation)
}

fn make_busy(driver: &mut Driver, model: ModelId, replica: ReplicaId, generation: Generation) -> TurnId {
    let turn = driver.core().next_turn();
    driver.core_mut().turns.insert(
        turn,
        Turn {
            model,
            kind: TurnKind::Request,
            holds: true,
            own_generation: false,
            state: TurnState::Running { replica, generation },
            error: None,
            session: None,
            prefix: String::new(),
            live: None,
        },
    );
    driver.core_mut().running += 1;
    *driver.core_mut().running_by.entry(model).or_insert(0) += 1;
    turn
}

fn end_running(driver: &mut Driver, turn: TurnId) -> Vec<Effect> {
    let (replica, generation) = match &driver.core().turns.get(&turn).expect("turn").state {
        TurnState::Running { replica, generation } => (*replica, *generation),
        other @ (TurnState::Queued { .. } | TurnState::Failed | TurnState::Left) => {
            panic!("turn {turn:?} is not running: {other:?}")
        }
    };
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: None,
    })
}

fn liveness(driver: &mut Driver, pid: u32, start_time_ticks: u64, alive: bool) -> Vec<Effect> {
    driver.step(Event::PidLiveness {
        identity: PidIdentity { pid, start_time_ticks },
        alive,
    })
}

fn holds_for(driver: &Driver, holder: &str) -> Vec<(HoldId, BTreeSet<Card>, HoldState)> {
    driver
        .core()
        .holds
        .iter()
        .filter(|(_, hold)| hold.holder == holder)
        .map(|(id, hold)| (*id, hold.cards.clone(), hold.state.clone()))
        .collect()
}

fn started_ops(driver: &Driver) -> Vec<(OpId, OpKind)> {
    let core = driver.core();
    driver
        .effects()
        .iter()
        .filter_map(|effect| {
            let Effect::StartOp { op, kind, .. } = effect else {
                return None;
            };
            Some((*op, *kind))
        })
        .filter(|(op, _)| core.ops.contains_key(op))
        .collect()
}

fn answer_open(driver: &mut Driver) {
    while let Some((op, kind)) = started_ops(driver).first().copied() {
        let result = match kind {
            OpKind::Unload => Ok(OpResult::Done),
            OpKind::Load => Ok(OpResult::Loaded { measured_mib: None }),
            other @ (OpKind::Park | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep) => {
                panic!("unexpected open op {other:?}")
            }
        };
        driver.complete_op(op, result);
    }
}

/// Pins: with both cards free the place takes the most free VRAM, and a
/// second place takes the other card.
#[test]
fn both_free_takes_most_free_vram_then_the_other_card() {
    let mut driver = driver_placed();
    sample(&mut driver, &[(0, 32768), (1, 8192)]);
    place(&mut driver, 1, "first", None, None, None);
    assert_eq!(
        holds_for(&driver, "first"),
        vec![(
            holds_for(&driver, "first")[0].0,
            BTreeSet::from([0]),
            HoldState::Resident
        )],
        "card 0 has the most free VRAM"
    );
    place(&mut driver, 1, "second", None, None, None);
    assert_eq!(
        holds_for(&driver, "second")
            .iter()
            .map(|(_, cards, state)| (cards.clone(), state.clone()))
            .collect::<Vec<_>>(),
        vec![(BTreeSet::from([1]), HoldState::Resident)],
        "the second place takes the other card"
    );
    assert!(driver.core().pending_places.is_empty());
}

#[test]
fn telemetry_shows_waiting_places_and_sorted_expiry_errors() {
    let mut waiting = driver_placed();
    sample(&mut waiting, &[(0, 32768), (1, 8192)]);
    place(&mut waiting, 2, "occupier", None, None, None);
    place(&mut waiting, 1, "waiting", None, Some(Duration::from_secs(60)), None);
    place(&mut waiting, 1, "second", None, Some(Duration::from_secs(60)), None);
    let waiting_view = telemetry(&mut waiting);

    let now = waiting.now();
    {
        let front = waiting.core_mut().pending_places.front_mut().expect("waiting place");
        front.since = now.checked_sub(Duration::from_secs(5)).expect("recent instant");
        front.wait_until = now.checked_sub(Duration::from_secs(1)).expect("recent instant");
    }
    let saturated_view = telemetry(&mut waiting);

    let mut expired = driver_placed();
    sample(&mut expired, &[(0, 32768), (1, 8192)]);
    place(&mut expired, 2, "occupier", None, None, None);
    place(&mut expired, 1, "zeta", None, Some(Duration::from_secs(0)), None);
    place(&mut expired, 1, "alpha", None, Some(Duration::from_secs(0)), None);
    let expired_view = telemetry(&mut expired);

    assert!(
        waiting_view.places.len() == 2
            && waiting_view.places[0].holder == "waiting"
            && waiting_view.places[0].cards == 1
            && waiting_view.places[1].holder == "second"
            && waiting_view.places[1].cards == 1
            && waiting_view.place_errors.is_empty()
            && saturated_view.places.len() == 2
            && saturated_view.places[0].waited_s >= 5.0
            && saturated_view.places[0].wait_left_s == 0.0
            && expired_view.places.is_empty()
            && expired_view.place_errors
                == vec![
                    ("alpha".to_string(), "no free or idle card within wait-s".to_string()),
                    ("zeta".to_string(), "no free or idle card within wait-s".to_string()),
                ],
        "waiting={waiting_view:?}; saturated={saturated_view:?}; expired={expired_view:?}"
    );
}

#[test]
fn a_place_waits_while_the_gpu_control_is_held_then_books() {
    let mut driver = driver_placed();
    sample(&mut driver, &[(0, 32768), (1, 8192)]);
    driver.core_mut().sleep.op = Some(OpId(0));
    let (turn, effects) = place(&mut driver, 1, "job", None, Some(Duration::from_secs(60)), None);
    assert!(reserved(&effects).is_empty(), "no booking reply while held");
    assert!(driver.core().holds.is_empty(), "no booking while held");
    assert!(!driver.core().place_errors.contains_key("job"), "no refusal recorded");
    assert_eq!(driver.core().pending_places.len(), 1, "the place stays queued");
    assert_eq!(
        driver.core().pending_places[0].place.turn,
        turn,
        "the queued turn is kept"
    );
    driver.core_mut().sleep.op = None;
    driver.step(Event::Tick);
    assert_eq!(holds_for(&driver, "job").len(), 1, "the place books after release");
    assert!(
        driver.core().pending_places.is_empty(),
        "the booked place leaves the queue"
    );
}

/// Pins: a free card beats a card with an idle resident, and the idle
/// model is untouched.
#[test]
fn free_card_beats_idle_resident() {
    let mut driver = driver_placed();
    sample(&mut driver, &[(0, 16384), (1, 16384)]);
    let (model, _replica, _gen) = resident(&mut driver, "idle", Some(BTreeSet::from([0])));
    let (_turn, effects) = place(&mut driver, 1, "job", None, None, None);
    assert_eq!(
        holds_for(&driver, "job")
            .iter()
            .map(|(_, cards, _)| cards.clone())
            .collect::<Vec<_>>(),
        vec![BTreeSet::from([1])],
        "the place takes the free card 1"
    );
    assert!(
        driver.core().residents.contains(&model),
        "the idle model stays resident"
    );
    assert!(
        !effects.iter().any(|effect| matches!(effect, Effect::StartOp { .. })),
        "no ending is opened for the idle model"
    );
}

/// Pins: a busy card is never chosen; when the card 1 model goes idle
/// the waiting place books card 1 and its drain ends it, while the card 0
/// model keeps running.
#[test]
fn busy_cards_are_never_chosen_until_one_goes_idle() {
    let mut driver = driver_placed();
    sample(&mut driver, &[(0, 16384), (1, 16384)]);
    let (a, a_replica, a_gen) = resident(&mut driver, "A", Some(BTreeSet::from([0])));
    let a_turn = make_busy(&mut driver, a, a_replica, a_gen);
    let (b, b_replica, b_gen) = resident(&mut driver, "B", Some(BTreeSet::from([1])));
    let b_turn = make_busy(&mut driver, b, b_replica, b_gen);
    let (_turn, effects) = place(&mut driver, 1, "job", None, Some(Duration::from_secs(60)), None);
    assert!(driver.core().holds.is_empty(), "nothing booked while both are busy");
    assert_eq!(driver.core().pending_places.len(), 1, "the place waits");
    assert!(
        !effects.iter().any(|effect| matches!(effect, Effect::StartOp { .. })),
        "no ending started"
    );
    let effects = end_running(&mut driver, b_turn);
    assert_eq!(
        holds_for(&driver, "job")
            .iter()
            .map(|(_, cards, _)| cards.clone())
            .collect::<Vec<_>>(),
        vec![BTreeSet::from([1])],
        "the place books card 1 once B is idle"
    );
    assert!(
        effects.iter().any(
            |effect| matches!(effect, Effect::StartOp { replica, kind: OpKind::Unload, .. } if *replica == b_replica)
        ),
        "the existing drain ends B"
    );
    assert!(
        !effects
            .iter()
            .any(|effect| matches!(effect, Effect::StartOp { replica, .. } if *replica == a_replica)),
        "A is never cut"
    );
    driver.complete_op(
        *driver
            .core()
            .ops
            .iter()
            .find(|(_, record)| record.target == b_replica)
            .expect("B ending")
            .0,
        Ok(OpResult::Done),
    );
    assert!(!driver.core().residents.contains(&b), "B is drained");
    assert!(driver.core().residents.contains(&a), "A still resident");
    assert!(
        matches!(driver.core().turns[&a_turn].state, TurnState::Running { .. }),
        "A's turn still runs"
    );
}

/// A model with one replica and one placement per card set.
fn add_split(
    driver: &mut Driver,
    name: &str,
    on: &[&[Card]],
    groups: Option<&[usize]>,
) -> (ModelId, Vec<flowtilla_router::core::types::PlacementId>) {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = core.next_replica();
    core.replicas.insert(
        replica,
        Replica {
            cards: None,
            model,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            state: ReplicaState::Cold,
        },
    );
    let mut placements = Vec::new();
    for (index, set) in on.iter().enumerate() {
        let placement = core.next_placement();
        core.placements.insert(
            placement,
            Placement {
                cards: Some(set.iter().copied().collect()),
                gpu_mode: None,
                group: groups.map_or(index, |group| group[index]),
            },
        );
        placements.push(placement);
    }
    core.models
        .insert(model, Model::new(name.to_string(), vec![replica], placements.clone()));
    (model, placements)
}

fn chat(driver: &mut Driver, model: ModelId) -> TurnId {
    let turn = driver.join(model);
    answer_open(driver);
    end_running(driver, turn);
    turn
}

/// Pins: an idle split resident may lose one card to a placed reserve
/// and shrinks (P6.7) to the other; a busy split waits.
#[test]
fn idle_split_shrinks_for_a_placed_reserve() {
    let mut driver = Driver::new(Config {
        co_resident: true,
        placed_holds: true,
        replace_grace: Some(Duration::from_secs(60)),
        replace_drain: true,
        ..Config::default()
    });
    let (d, d_placements) = add_split(&mut driver, "D", &[&[0, 1], &[0]], Some(&[0, 1]));
    driver
        .core_mut()
        .placements
        .get_mut(&d_placements[0])
        .expect("split")
        .gpu_mode = Some(GpuMode::Split);
    chat(&mut driver, d);
    assert_eq!(driver.core().models[&d].active, Some(d_placements[0]), "D loads split");
    let busy_turn = driver.join(d);
    assert!(
        matches!(driver.core().turns[&busy_turn].state, TurnState::Running { .. }),
        "D busy"
    );
    sample(&mut driver, &[(0, 8192), (1, 32768)]);
    place(&mut driver, 1, "job", None, Some(Duration::from_secs(60)), None);
    assert!(driver.core().holds.is_empty(), "a busy split is never chosen");
    assert_eq!(driver.core().pending_places.len(), 1);
    end_running(&mut driver, busy_turn);
    answer_open(&mut driver);
    assert_eq!(
        holds_for(&driver, "job")
            .iter()
            .map(|(_, cards, state)| (cards.clone(), state.clone()))
            .collect::<Vec<_>>(),
        vec![(BTreeSet::from([1]), HoldState::Resident)],
        "the place takes card 1 only"
    );
    assert_eq!(
        driver.core().models[&d].active,
        Some(d_placements[1]),
        "D shrinks to card 0"
    );
    assert_eq!(
        driver.core().replicas[&driver.core().models[&d].replicas[0]].cards,
        Some(BTreeSet::from([0])),
        "D's engine stands on card 0"
    );
    assert!(driver.core().replacing.is_empty(), "the shrink is done");
}

/// Pins: a placed hold with `max` is released at `until` with the reason
/// in `card_errors`, and the card is free again.
#[test]
fn max_releases_the_hold_at_until() {
    let mut driver = driver_placed();
    sample(&mut driver, &[(0, 32768), (1, 8192)]);
    let at = driver.now();
    place(&mut driver, 1, "job", None, None, Some(Duration::from_secs(10)));
    let (id, cards, state) = holds_for(&driver, "job").into_iter().next().expect("hold");
    assert_eq!((cards, state), (BTreeSet::from([0]), HoldState::Resident));
    assert_eq!(driver.core().holds[&id].until, Some(at + Duration::from_secs(10)));
    let mark = driver.mark();
    let effects = driver.advance(Duration::from_secs(10));
    assert!(!driver.core().holds.contains_key(&id), "the hold is released at until");
    assert_eq!(
        driver.core().card_errors.get(&0).map(String::as_str),
        Some("the hold ran past its max-s"),
        "the reason is recorded on the card"
    );
    assert!(
        !effects.iter().any(|effect| matches!(effect, Effect::Kill { .. })),
        "nothing is killed"
    );
    assert!(driver.core().pending_places.is_empty());
    place(&mut driver, 1, "next", None, None, None);
    assert_eq!(
        holds_for(&driver, "next")
            .iter()
            .map(|(_, cards, _)| cards.clone())
            .collect::<Vec<_>>(),
        vec![BTreeSet::from([0])],
        "the card is free again"
    );
    let _ = mark;
}

/// Pins: with `placed_holds` off, `on_place` refuses with the placed-
/// holds message and books nothing; a named reserve still works. Also
/// the other refusals: blank holder, `count == 0`, `pid == Some(0)`.
#[test]
fn placed_holds_off_refuses_but_named_reserve_works() {
    let mut driver = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    sample(&mut driver, &[(0, 16384), (1, 16384)]);
    let (_turn, effects) = place(&mut driver, 1, "job", None, None, None);
    assert_eq!(
        reserved(&effects),
        vec![(
            HoldId(0),
            ReserveAnswer::Invalid {
                message: "placed reserves need the placed-holds server option".to_string()
            }
        )],
        "the placed-holds message, in full"
    );
    assert!(driver.core().holds.is_empty() && driver.core().pending_places.is_empty());
    reserve(&mut driver, &[1], "job", None);
    assert_eq!(holds_for(&driver, "job").len(), 1, "a named reserve still books");

    let mut driver = driver_placed();
    sample(&mut driver, &[(0, 16384), (1, 16384)]);
    assert_eq!(
        reserved(&place(&mut driver, 1, "  ", None, None, None).1),
        vec![(
            HoldId(0),
            ReserveAnswer::Invalid {
                message: "\"holder\": the name of the work that takes the cards".to_string()
            }
        )]
    );
    assert_eq!(
        reserved(&place(&mut driver, 0, "job", None, None, None).1),
        vec![(
            HoldId(0),
            ReserveAnswer::Invalid {
                message: "\"count\": how many cards the placed reserve needs, a positive whole number".to_string()
            }
        )]
    );
    assert_eq!(
        reserved(&place(&mut driver, 1, "job", Some(0), None, None).1),
        vec![(
            HoldId(0),
            ReserveAnswer::Invalid {
                message: "\"pid\": the holder's process, a positive whole number".to_string()
            }
        )]
    );
    assert!(driver.core().holds.is_empty());
}

/// Pins: a granted placed hold is reaped when its holder's pid exits.
#[test]
fn pid_exit_reaps_a_granted_placed_hold() {
    let mut driver = driver_placed();
    sample(&mut driver, &[(0, 16384), (1, 16384)]);
    place(&mut driver, 1, "job", Some(4242), None, None);
    assert_eq!(holds_for(&driver, "job").len(), 1, "the pid place books provisionally");
    liveness(&mut driver, 4242, 7, true);
    assert_eq!(
        holds_for(&driver, "job")[0].2,
        HoldState::Resident,
        "the hold lands once the pid is read"
    );
    driver.step(Event::HolderExited {
        identity: PidIdentity {
            pid: 4242,
            start_time_ticks: 7,
        },
    });
    assert!(driver.core().holds.is_empty(), "the granted hold is reaped");
}

/// Pins: `wait-s` expiry removes the place, records the full reason,
/// and books nothing.
#[test]
fn wait_expiry_records_no_free_or_idle_card() {
    let mut driver = driver_placed();
    sample(&mut driver, &[(0, 16384), (1, 16384)]);
    let (a, a_r, a_g) = resident(&mut driver, "A", Some(BTreeSet::from([0])));
    make_busy(&mut driver, a, a_r, a_g);
    let (b, b_r, b_g) = resident(&mut driver, "B", Some(BTreeSet::from([1])));
    make_busy(&mut driver, b, b_r, b_g);
    let (_turn, _) = place(&mut driver, 1, "job", None, Some(Duration::from_secs(5)), None);
    let effects = driver.advance(Duration::from_secs(5));
    assert!(
        driver.core().pending_places.is_empty(),
        "the place is removed at wait_until"
    );
    assert_eq!(
        driver.core().place_errors.get("job").map(String::as_str),
        Some("no free or idle card within wait-s"),
        "the wait-s record, in full"
    );
    assert!(driver.core().holds.is_empty(), "nothing was booked");
    assert!(
        reserved(&effects)
            .iter()
            .any(|(_, answer)| *answer == ReserveAnswer::Pending),
        "the turn answered Pending at HOLD_ANSWER_S"
    );
}

/// Pins: with no pid and no `wait-s` the place stays until
/// `PLACE_WAIT_DEFAULT`, then is removed with the default-bound record.
#[test]
fn orphan_place_uses_the_default_wait_bound() {
    let mut driver = driver_placed();
    sample(&mut driver, &[(0, 16384), (1, 16384)]);
    let (a, a_r, a_g) = resident(&mut driver, "A", Some(BTreeSet::from([0])));
    make_busy(&mut driver, a, a_r, a_g);
    let (b, b_r, b_g) = resident(&mut driver, "B", Some(BTreeSet::from([1])));
    make_busy(&mut driver, b, b_r, b_g);
    place(&mut driver, 1, "job", None, None, None);
    assert_eq!(driver.core().pending_places.len(), 1);
    driver.advance(Duration::from_secs(3600));
    assert!(driver.core().pending_places.is_empty(), "removed at the default bound");
    assert_eq!(
        driver.core().place_errors.get("job").map(String::as_str),
        Some("no free or idle card within the default wait bound"),
        "the default-bound record, in full"
    );
    assert!(driver.core().holds.is_empty());
}

/// Pins: a pid death while waiting removes the place at once, records
/// "the holder exited while waiting", answers `Released`, books nothing.
/// Via `HolderExited` and via `PidLiveness` with `alive == false`.
#[test]
fn pid_death_while_waiting_removes_the_place() {
    for via_liveness in [false, true] {
        let mut driver = driver_placed();
        sample(&mut driver, &[(0, 16384), (1, 16384)]);
        let (a, a_r, a_g) = resident(&mut driver, "A", Some(BTreeSet::from([0])));
        make_busy(&mut driver, a, a_r, a_g);
        let (b, b_r, b_g) = resident(&mut driver, "B", Some(BTreeSet::from([1])));
        make_busy(&mut driver, b, b_r, b_g);
        let (turn, _) = place(&mut driver, 1, "job", Some(99), Some(Duration::from_secs(60)), None);
        assert_eq!(driver.core().pending_places.len(), 1);
        let effects = if via_liveness {
            liveness(&mut driver, 99, 5, false)
        } else {
            driver.step(Event::HolderExited {
                identity: PidIdentity {
                    pid: 99,
                    start_time_ticks: 77,
                },
            })
        };
        assert!(driver.core().pending_places.is_empty(), "removed at once");
        assert_eq!(
            driver.core().place_errors.get("job").map(String::as_str),
            Some("the holder exited while waiting"),
            "the record, in full"
        );
        assert!(driver.core().holds.is_empty(), "nothing booked");
        assert_eq!(
            reserved(&effects),
            vec![(
                HoldId(0),
                ReserveAnswer::Released("the holder exited while waiting".to_string())
            )],
            "the waiting turn answers Released on turn {turn:?}"
        );
    }
}

/// Pins: FIFO - when one card becomes idle the FIRST waiting place gets
/// it and the second keeps waiting.
#[test]
fn fifo_first_place_gets_the_idle_card() {
    let mut driver = driver_placed();
    sample(&mut driver, &[(0, 16384), (1, 16384)]);
    let (a, a_r, a_g) = resident(&mut driver, "A", Some(BTreeSet::from([0])));
    make_busy(&mut driver, a, a_r, a_g);
    let (b, b_r, b_g) = resident(&mut driver, "B", Some(BTreeSet::from([1])));
    let b_turn = make_busy(&mut driver, b, b_r, b_g);
    place(&mut driver, 1, "first", None, Some(Duration::from_secs(60)), None);
    place(&mut driver, 1, "second", None, Some(Duration::from_secs(60)), None);
    assert_eq!(driver.core().pending_places.len(), 2);
    end_running(&mut driver, b_turn);
    assert_eq!(
        holds_for(&driver, "first")
            .iter()
            .map(|(_, cards, _)| cards.clone())
            .collect::<Vec<_>>(),
        vec![BTreeSet::from([1])],
        "the first place gets card 1"
    );
    assert_eq!(holds_for(&driver, "second").len(), 0, "the second keeps waiting");
    assert_eq!(driver.core().pending_places.len(), 1);
    assert_eq!(driver.core().pending_places[0].place.holder, "second");
    answer_open(&mut driver);
    assert_eq!(holds_for(&driver, "first")[0].2, HoldState::Resident);
    assert_eq!(holds_for(&driver, "second").len(), 0);
}

#[test]
fn huge_place_durations_are_refused_and_the_core_keeps_running() {
    let mut driver = driver_placed();
    sample(&mut driver, &[(0, 32768), (1, 8192)]);
    let (_, wait_effects) = place(&mut driver, 1, "wait-too-large", None, Some(Duration::MAX), None);
    let wait_message = reserved(&wait_effects)
        .into_iter()
        .find_map(|(_, answer)| {
            if let ReserveAnswer::Invalid { message } = answer {
                Some(message)
            } else {
                None
            }
        })
        .expect("wait-s refusal");
    assert_eq!(wait_message, "\"wait-s\" is too large");
    let (_, max_effects) = place(&mut driver, 1, "max-too-large", None, None, Some(Duration::MAX));
    let max_message = reserved(&max_effects)
        .into_iter()
        .find_map(|(_, answer)| {
            if let ReserveAnswer::Invalid { message } = answer {
                Some(message)
            } else {
                None
            }
        })
        .expect("max-s refusal");
    assert_eq!(max_message, "\"max-s\" is too large");
    reserve(&mut driver, &[0], "after", None);
    assert_eq!(
        holds_for(&driver, "after").len(),
        1,
        "the core still books named reserves"
    );
}

#[test]
fn a_count_between_one_and_all_cards_is_refused() {
    let mut driver = driver_placed();
    sample(&mut driver, &[(0, 32768), (1, 8192)]);
    let (_, effects) = place(&mut driver, 3, "too-many", None, None, None);
    let message = reserved(&effects)
        .into_iter()
        .find_map(|(_, answer)| {
            if let ReserveAnswer::Invalid { message } = answer {
                Some(message)
            } else {
                None
            }
        })
        .expect("count refusal");
    assert_eq!(message, "\"cards\": 1 or all 2 cards on this server");
    assert!(
        driver.core().pending_places.is_empty(),
        "the invalid place is not queued"
    );
}

#[test]
fn a_later_place_expires_while_the_front_waits() {
    let mut driver = driver_placed();
    sample(&mut driver, &[(0, 32768), (1, 8192)]);
    place(&mut driver, 2, "occupier", None, None, None);
    place(&mut driver, 1, "front", None, Some(Duration::from_secs(60)), None);
    let (second_turn, _) = place(&mut driver, 1, "second", None, Some(Duration::from_secs(5)), None);
    assert_eq!(driver.core().pending_places.len(), 2);
    let now = driver.now();
    driver
        .core_mut()
        .pending_places
        .get_mut(1)
        .expect("second place")
        .wait_until = now.checked_sub(Duration::from_secs(1)).expect("recent instant");
    let effects = driver.step(Event::Tick);
    assert_eq!(driver.core().pending_places.len(), 1, "only the front remains");
    assert_eq!(driver.core().pending_places[0].place.holder, "front");
    assert_eq!(
        driver.core().place_errors.get("second").map(String::as_str),
        Some("no free or idle card within wait-s")
    );
    assert!(
        effects.iter().any(|effect| matches!(
            effect,
            Effect::Reply(Reply::Reserved {
                turn,
                answer: ReserveAnswer::Held(message),
                ..
            }) if *turn == second_turn && message == "no free or idle card within wait-s"
        )),
        "the expired place receives its full refusal reply"
    );
}

#[test]
fn a_stuck_resident_card_is_not_chosen() {
    let mut driver = driver_placed();
    sample(&mut driver, &[(0, 16384)]);
    let (_model, replica, generation) = resident(&mut driver, "stuck", Some(BTreeSet::from([0])));
    driver.core_mut().replicas.get_mut(&replica).expect("replica").state =
        ReplicaState::Stuck { pid: 4242, generation };
    place(&mut driver, 1, "job", None, Some(Duration::from_secs(60)), None);
    assert!(driver.core().holds.is_empty(), "the stuck card is not booked");
    assert_eq!(driver.core().pending_places.len(), 1, "the place waits");
    assert!(
        !driver.core().place_errors.contains_key("job"),
        "no refusal is recorded"
    );
}

#[test]
fn a_dead_pid_records_the_provisional_place_refusal() {
    let mut driver = driver_placed();
    sample(&mut driver, &[(0, 16384), (1, 16384)]);
    let (turn, _) = place(&mut driver, 1, "job", Some(4242), Some(Duration::from_secs(60)), None);
    assert_eq!(driver.core().placed_turns.get(&turn).map(String::as_str), Some("job"));
    assert_eq!(holds_for(&driver, "job").len(), 1, "the pid place books provisionally");
    liveness(&mut driver, 4242, 7, false);
    assert_eq!(
        driver.core().place_errors.get("job").map(String::as_str),
        Some("pid 4242 is not running")
    );
    assert!(driver.core().placed_turns.is_empty(), "the provisional turn is cleared");
    assert!(driver.core().pending_places.is_empty(), "the place is gone");
    assert!(driver.core().holds.is_empty(), "the refused provisional hold is gone");
}

#[cfg(feature = "internals")]
#[test]
fn an_orphan_empty_pending_place_is_an_invariant_violation() {
    let mut driver = driver_placed();
    sample(&mut driver, &[(0, 16384)]);
    driver.core_mut().sleep.op = Some(OpId(0));
    let (turn, _) = place(&mut driver, 1, "job", None, Some(Duration::from_secs(60)), None);
    driver.core_mut().pending_places.clear();
    let result = flowtilla_router::core::invariants::check(driver.core());
    assert!(
        matches!(
            result,
            Err(flowtilla_router::core::invariants::Violation::PendingHoldGone { turn: actual })
                if actual == turn
        ),
        "{result:?}"
    );
}
