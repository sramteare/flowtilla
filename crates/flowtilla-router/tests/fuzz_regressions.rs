#![allow(clippy::expect_used)]

mod common;

use common::{placed, resident};
use flowtilla_router::core::state::Config;
use flowtilla_router::core::types::{Event, Generation, Join, ReplicaState};
use flowtilla_router::driver::Driver;

#[test]
fn a_swap_does_not_open_on_a_head_whose_only_engine_cannot_load() {
    let mut driver = Driver::new(Config::default());
    let (_old, _) = resident(&mut driver, "m0", common::cards(&[0]));
    let (head, replica, _) = placed(&mut driver, "m1", &[&[0]]);
    driver
        .core_mut()
        .replicas
        .get_mut(&replica)
        .expect("the head's replica")
        .state = ReplicaState::Stuck {
        pid: 9000,
        generation: Generation(1),
    };
    let turn = driver.core().next_turn();
    driver.step(Event::Join(Join {
        turn,
        model: head,
        holds: true,
        own_generation: false,
        session: None,
        prefix: String::new(),
    }));
    assert!(driver.core().swap.is_none(), "the head had no loadable engine");
}
