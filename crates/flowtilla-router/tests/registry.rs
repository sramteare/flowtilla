//! The start-up registry at Core level (task 12c): a model is registered after
//! the server listens; a request for a model not yet registered waits at most
//! [`bounds::REGISTER_WAIT_S`] and then gets the Python's 503 text, a model
//! whose checks failed gets its reason, a name nothing answers to after every
//! slot is checked is the caller's 404; a model that cannot be served is
//! refused alone and the others still register; every model failing stops the
//! start.
//!
//! Python: `serve/tests/test_startup.py` classes `Loading`, `Waiting`,
//! `RegistryRules` and `BackgroundChecks` (the registry half), and
//! `serve/tests/test_router.py` class `Startup`, ported without HTTP. The
//! registry is a pure state machine beside the `Core` (rule 12c): `serve()`
//! listening is [`Registry::new`] (every slot `starting`, the page and the
//! model list already answer), `add_service(svc, index)` is
//! [`Registry::ready`] plus the model joining the core's books, and
//! `router.await_model(name)` is [`Registry::await_model`]: it answers
//! immediately what the Python raises there (`ServerStarting` -> a 503 with
//! `Retry-After`, `ModelUnavailable` -> a 503 with the reason) or holds the
//! request, and a clock jump with [`crate::driver::Driver::advance`] followed
//! by [`Registry::tick`] is the wait running out. A request that goes on to be
//! served is an `Event::Join` on the driver, its answer the `Reply` effect,
//! "the engine finished loading" an `Event::OpDone` the test sends.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unchecked_time_subtraction,
    clippy::unwrap_used
)]

use std::time::Duration;

use flowtilla_router::bounds;
use flowtilla_router::core::state::Config;
use flowtilla_router::core::types::{Effect, Event, ModelId, OpKind, OpResult, Outcome, Reply, TurnId};
use flowtilla_router::driver::Driver;
use flowtilla_router::registry::{start_load_failure, Await, Checked, Registry, SlotState, StartLoad};

mod common;

use common::{cold_replica, registered_model};

/// The two configured models of `Up.names` (`serve/tests/test_startup.py`
/// L36): the alias and the model file's name.
const NAMES: [(&str, &str); 2] = [("Alpha", "a.basalt"), ("Beta", "b.basalt")];

/// A server whose router has a registry and no model yet (`Up`,
/// `serve/tests/test_startup.py` L35-53): the driver is the listening
/// `serve()`, the registry its `Registry(self.names)`.
struct Up {
    driver: Driver,
    registry: Registry,
}

fn up() -> Up {
    let driver = Driver::new(Config::default());
    let registry = Registry::new(driver.core().ids(), NAMES);
    Up { driver, registry }
}

/// `Up.register(index, name)` (`serve/tests/test_startup.py` L52):
/// `router.add_service(service(name), index)` - the slot turns ready with the
/// service's served names, and the model joins the core's books as the actor's
/// registration will (task 6b wires it). The waiters the Python's
/// `cv.notify_all()` wakes are returned, as every registration point returns
/// them.
fn register(up: &mut Up, index: usize, alias: &str) -> Vec<(TurnId, Await)> {
    let answers = up.registry.ready(index, Checked::served(alias));
    let model = up.registry.slots()[index].model;
    let replica = cold_replica(up.driver.core_mut(), model, None);
    registered_model(up.driver.core_mut(), alias, model, vec![replica], Vec::new());
    answers
}

/// The model of slot `index`, as the handler names its request's model after
/// `await_model` let it through.
fn slot_model(up: &Up, index: usize) -> ModelId {
    up.registry.slots()[index].model
}

/// `Waiting.chat(model)` (`serve/tests/test_startup.py` L67-68): a request for
/// `name` taking its id from the core's counter, as the handler's will
/// (`docs/design.md` §3.2), and `Router.await_model` waiting for its slot.
fn chat(up: &mut Up, name: &str) -> (TurnId, Await) {
    let turn = up.driver.core().next_turn();
    let answer = up.registry.await_model(name, turn, up.driver.now());
    (turn, answer)
}

/// The clock jump that runs the registration wait out (the Python blocks in
/// `Registry.wait` for `REGISTER_WAIT_S`; here the driver's clock passes the
/// bound and the registry answers its waiters, rule 12c).
fn wait_out(up: &mut Up) -> Vec<(TurnId, Await)> {
    up.driver.advance(bounds::REGISTER_WAIT_S);
    up.registry.tick(up.driver.now())
}

/// The `start` of a registration pass that checks every model well: the Python
/// `register()` with `model_plan` mocked to answer (the plan itself is the
/// Basalt adapter's probe, phase 2).
fn plan_every(slot: &flowtilla_router::registry::Slot) -> Checked {
    Checked::served(slot.name.clone())
}

// ---------------------------------------------------------------- Loading ----

/// Python: tests/test_startup.py::Loading::test_the_page_and_the_model_list_answer_before_any_model_exists
/// (adapted: the page's HTML and its HTTP status are task 6b's; what the
/// registry answers before any model exists is the model list's rows, one per
/// configured slot, straight from the config - `Registry.placeholder`).
#[test]
fn the_page_and_the_model_list_answer_before_any_model_exists() {
    let up = up();
    let rows = up.registry.rows();
    assert_eq!(
        rows.iter().map(|row| row.id.as_str()).collect::<Vec<_>>(),
        vec!["Alpha", "Beta"]
    );
    assert!(
        rows.iter()
            .all(|row| row.status_value == "starting" && row.status_error.is_none()),
        "every slot is `starting` before its checks finish: {rows:?}"
    );
    assert!(
        rows.iter().all(|row| row.object == "model"),
        "every row is a model row: {rows:?}"
    );
}

/// Python: tests/test_startup.py::Loading::test_status_says_how_many_are_checked
/// (adapted: the `/v1/status` envelope and the `loaded` row of a registered
/// model are the model's own - task 6b; what the registry owns is the start-up
/// status and the `failed` row's reason).
#[test]
fn status_says_how_many_are_checked() {
    let mut up = up();
    let status = up.registry.status();
    assert_eq!(status.state(), "starting");
    assert_eq!((status.total, status.checked), (2, 0));
    assert_eq!(status.failed, Vec::new());

    register(&mut up, 0, "Alpha");
    up.registry.failed(1, "no such flag");
    up.registry.finish();

    let status = up.registry.status();
    assert_eq!(status.state(), "ready");
    assert_eq!((status.total, status.checked), (2, 2));
    assert_eq!(status.failed.len(), 1, "the refused model is named: {status:?}");
    assert_eq!(status.failed[0].model, "Beta");
    assert_eq!(status.failed[0].error.as_deref(), Some("no such flag"));

    let rows = up.registry.rows();
    assert_eq!(
        rows.len(),
        1,
        "only the refused slot still rows from the config: {rows:?}"
    );
    assert_eq!(rows[0].id, "Beta");
    assert_eq!(rows[0].status_value, "failed");
    assert_eq!(rows[0].status_error.as_deref(), Some("no such flag"));
}

/// Python: tests/test_startup.py::Loading::test_health_and_the_page_state_before_a_model_is_registered
/// (adapted: `/health`'s 503 body and `Retry-After` header are the HTTP
/// layer's, task 6b; what the registry answers is the same fact the Python
/// reads there: `router.registering` - the start-up frame with nothing checked
/// yet and both models listed).
#[test]
fn health_and_the_page_state_before_a_model_is_registered() {
    let up = up();
    assert!(
        up.registry.registering(),
        "the start is not over: /health says starting"
    );
    let frame = up.registry.frame();
    assert_eq!(frame.startup.checked, 0);
    assert_eq!(frame.models.len(), 2);
}

/// Python: tests/test_startup.py::Loading::test_a_route_that_needs_a_model_answers_503_with_retry_after
/// (adapted: `/metrics`'s HTTP mapping is task 6b's; the registry answers the
/// Python's `router.shown()` the same way for `/metrics`, `/slots` and every
/// other route that needs a model: ServerStarting - the 503 text plus the
/// `Retry-After`, never a silent wait).
#[test]
fn a_route_that_needs_a_model_answers_503_with_retry_after() {
    let mut up = up();
    let shown = up.registry.shown();
    match &shown {
        Await::Starting { message } => {
            assert!(
                message.contains("starting"),
                "the Python's text says starting: {message}"
            );
        }
        other @ (Await::Proceed { .. } | Await::Held | Await::Failed { .. } | Await::Unknown) => {
            panic!("nothing is registered, so the route cannot show a model: {other:?}")
        }
    }
    assert_eq!(
        shown.retry_after(),
        Some(Duration::from_secs(bounds::RETRY_AFTER_S)),
        "the 503 carries Retry-After"
    );
    assert_eq!(
        shown.reply(),
        Some(Effect::Reply(Reply::Error {
            error: Outcome::ModelUnavailable {
                message: up.registry.starting_text(),
            },
        })),
        "the answer the HTTP layer maps to the 503"
    );

    register(&mut up, 0, "Alpha");
    assert_eq!(
        up.registry.shown(),
        Await::Proceed {
            model: slot_model(&up, 0)
        },
        "the first registered model is the one the routes show"
    );
}

// ---------------------------------------------------------------- Waiting ----

/// Python: tests/test_startup.py::Waiting::test_a_request_waits_for_its_model_to_register
/// (adapted: the `threading.Timer(0.3)` and the wall clock become the driver's
/// exact 300 ms jump, and the 200 body is 6b's; the order is the Python's:
/// the request waits, Beta registers after it, the request is served by Beta).
#[test]
fn a_request_waits_for_its_model_to_register() {
    let mut up = up();
    let (turn, answer) = chat(&mut up, "Beta");
    assert_eq!(answer, Await::Held, "Beta is not registered yet: the request waits");
    assert_eq!(up.registry.waiting(), 1);

    // The Timer fires: `router.add_service(service("Beta"), 1)` at t = 300 ms.
    up.driver.advance(Duration::from_millis(300));
    let answers = register(&mut up, 1, "Beta");
    assert_eq!(
        answers,
        vec![(
            turn,
            Await::Proceed {
                model: slot_model(&up, 1)
            }
        )],
        "the wait is answered with the model it waited for"
    );

    // And the request goes on: it joins the core, makes Beta load and is
    // granted - the Core level of the Python's 200 answered by Beta.
    let beta = slot_model(&up, 1);
    let request = up.driver.join(beta);
    let load = last_load(&up);
    up.driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(
        up.driver.effects().iter().any(|effect| matches!(effect,
            Effect::Reply(Reply::Granted { turn: granted, .. }) if *granted == request)),
        "Beta serves the request that waited for it: {:?}",
        up.driver.effects()
    );
}

/// The `Load` of one effect, `None` for any other effect: rule 12c's
/// requests make their model load, and the grant runs on that load's engine.
fn op_load(effect: &Effect) -> Option<flowtilla_router::core::types::OpId> {
    match effect {
        Effect::StartOp {
            op, kind: OpKind::Load, ..
        } => Some(*op),
        Effect::StartOp { .. }
        | Effect::Reply(_)
        | Effect::Kill { .. }
        | Effect::PersistRamNeeds
        | Effect::ReadRam
        | Effect::PidProbe { .. }
        | Effect::ApplyVramReserve { .. }
        | Effect::RequestAccounted { .. }
        | Effect::TotalsReset { .. }
        | Effect::Log { .. }
        | Effect::SwapNote(_) => None,
    }
}

/// The op of the last `Load` the core asked the actor to start.
fn last_load(up: &Up) -> flowtilla_router::core::types::OpId {
    up.driver
        .effects()
        .iter()
        .rev()
        .find_map(op_load)
        .expect("a queued request for a cold model opens its load")
}

/// Python: tests/test_startup.py::Waiting::test_a_model_that_is_up_does_not_wait_for_the_others
/// (adapted: the wall-clock bound becomes the stronger Core fact: an answer
/// with nothing armed and no waiter parked).
#[test]
fn a_model_that_is_up_does_not_wait_for_the_others() {
    let mut up = up();
    register(&mut up, 0, "Alpha");
    let (_turn, answer) = chat(&mut up, "Alpha");
    assert_eq!(
        answer,
        Await::Proceed {
            model: slot_model(&up, 0)
        },
        "Alpha answers at once while Beta is still starting"
    );
    assert_eq!(up.registry.waiting(), 0, "nothing was parked for Alpha");
}

/// Python: tests/test_startup.py::Waiting::test_the_wait_is_bounded_and_ends_in_503_with_retry_after
/// (adapted: the Python patches `REGISTER_WAIT_S` to 0.3 s; the port keeps the
/// real 60 s bound and moves the driver's fake clock across it - the patch was
/// only ever a way to make the clock jump).
#[test]
fn the_wait_is_bounded_and_ends_in_503_with_retry_after() {
    let mut up = up();
    let (turn, answer) = chat(&mut up, "Alpha");
    assert_eq!(answer, Await::Held);

    // Inside the bound the wait holds: nothing is answered at 59 s.
    up.driver.advance(bounds::REGISTER_WAIT_S - Duration::from_secs(1));
    assert!(
        up.registry.tick(up.driver.now()).is_empty(),
        "the bound has not run out"
    );

    let answers = wait_out(&mut up);
    assert_eq!(answers.len(), 1);
    assert_eq!(answers[0].0, turn);
    match &answers[0].1 {
        Await::Starting { message } => {
            assert!(
                message.contains("starting"),
                "the Python's text says starting: {message}"
            );
        }
        other @ (Await::Proceed { .. } | Await::Held | Await::Failed { .. } | Await::Unknown) => {
            panic!("the wait ran out, so the answer is the start-up 503: {other:?}")
        }
    }
    assert_eq!(
        answers[0].1.retry_after(),
        Some(Duration::from_secs(bounds::RETRY_AFTER_S)),
        "the 503 carries Retry-After"
    );
}

/// Python: tests/test_startup.py::Waiting::test_a_model_whose_checks_failed_answers_with_the_reason
#[test]
fn a_model_whose_checks_failed_answers_with_the_reason() {
    let mut up = up();
    up.registry.failed(0, "Alpha.basalt: no such pack");
    let (_turn, answer) = chat(&mut up, "Alpha");
    assert_eq!(
        answer,
        Await::Failed {
            message: "Alpha did not start: Alpha.basalt: no such pack".to_string()
        },
        "the request gets the reason, as the Python's ModelUnavailable"
    );
    assert_eq!(answer.retry_after(), None, "a refused model carries no Retry-After");
}

/// Python: tests/test_startup.py::Waiting::test_the_file_name_is_a_route_too_and_an_unknown_name_is_a_404_once_all_are_checked
/// (adapted: the 503 and the 404 statuses are the HTTP mapping of these two
/// answers, task 6b; the names and the order are the Python's).
#[test]
fn the_file_name_is_a_route_too_and_an_unknown_name_is_a_404_once_all_are_checked() {
    let mut up = up();
    up.registry.failed(1, "bad");
    register(&mut up, 0, "Alpha");
    up.registry.finish();

    let (_turn, unknown) = chat(&mut up, "zzz");
    assert_eq!(
        unknown,
        Await::Unknown,
        "no slot answers to zzz once all are checked: the caller's 404"
    );

    let (_turn, beta) = chat(&mut up, "b.basalt");
    assert_eq!(
        beta,
        Await::Failed {
            message: "Beta did not start: bad".to_string()
        },
        "the model file's name is a route to its slot too"
    );
}

// ---------------------------------------------------------- RegistryRules ----

/// Python: tests/test_startup.py::RegistryRules::test_wait_outcomes
/// (adapted: the Python's 0.05 s `wait` timeouts are its test knob; the port
/// runs the outcome sequence against the real `REGISTER_WAIT_S` bound on the
/// fake clock - same outcomes, same order).
#[test]
fn wait_outcomes() {
    let mut up = up_with(&[("A", "a"), ("B", "b")]);

    let (turn_a, answer) = chat(&mut up, "A");
    assert_eq!(answer, Await::Held);
    let answers = wait_out(&mut up);
    assert_eq!(answers.len(), 1, "the wait for A ran out");
    assert_eq!(answers[0].0, turn_a);
    assert!(
        matches!(answers[0].1, Await::Starting { .. }),
        "the bound is `starting`"
    );

    up.registry.failed(0, "x");
    let (_, answer) = chat(&mut up, "A");
    assert_eq!(
        answer,
        Await::Failed {
            message: "A did not start: x".to_string()
        },
        "after the failure is known the outcome is `failed`"
    );

    let (turn_nope, answer) = chat(&mut up, "nope");
    assert_eq!(
        answer,
        Await::Held,
        "an unknown name may be the real name of a model not read yet"
    );

    let answers = register(&mut up, 1, "B");
    assert!(answers.is_empty(), "B's registration answers no waiter");
    let answers = up.registry.finish();
    assert_eq!(
        answers,
        vec![(turn_nope, Await::Unknown)],
        "once every slot is checked a name nothing answers to is unknown"
    );

    let (_, answer) = chat(&mut up, "B");
    assert_eq!(
        answer,
        Await::Proceed {
            model: slot_model(&up, 1)
        },
        "the ready slot is `ready`"
    );
}

/// Python: tests/test_startup.py::RegistryRules::test_router_waits_raise_the_api_errors
/// (adapted: the two Python exceptions are the two answers the HTTP layer
/// maps, task 6b; `router.multi` and `router.front` are the registry's reads).
#[test]
fn router_waits_raise_the_api_errors() {
    let mut up = up_with(&[("A", "a")]);
    let (_turn, answer) = chat(&mut up, "A");
    assert_eq!(answer, Await::Held);
    let answers = wait_out(&mut up);
    assert!(
        matches!(&answers[0].1, Await::Starting { message } if message == &up.registry.starting_text()),
        "the wait out raises ServerStarting with the start-up text: {answers:?}"
    );

    up.registry.failed(0, "why");
    let (_, answer) = chat(&mut up, "A");
    assert_eq!(
        answer,
        Await::Failed {
            message: "A did not start: why".to_string()
        },
        "the refused model raises ModelUnavailable with its reason"
    );

    assert!(!up.registry.multi(), "one configured model is not multi");
    assert!(
        matches!(up.registry.shown(), Await::Starting { .. }),
        "`router.front` before any model is registered raises ServerStarting"
    );
}

/// A registry over the named entries, on a fresh driver.
fn up_with(names: &[(&str, &str)]) -> Up {
    let driver = Driver::new(Config::default());
    let registry = Registry::new(driver.core().ids(), names.iter().copied());
    Up { driver, registry }
}

/// Python: tests/test_startup.py::RegistryRules::test_placeholder_and_loading_model_entry_report_context
/// (adapted: the `loading` model entry reports the engine's measured and
/// configured context and belongs to the Service - phase 2/6b; the registry's
/// placeholder half is ported: a slot with no Service rows its configured
/// `max_context`, 0 where the config said none).
#[test]
fn placeholder_and_loading_model_entry_report_context() {
    let driver = Driver::new(Config::default());
    let registry = Registry::new(
        driver.core().ids(),
        vec![
            flowtilla_router::registry::SlotEntry::new("A", "a", 524_288),
            flowtilla_router::registry::SlotEntry::new("B", "b", 0),
        ],
    );
    let rows = registry.rows();
    assert_eq!(rows[0].n_ctx, 524_288, "the configured context rows as it was written");
    assert_eq!(
        rows[1].n_ctx, 0,
        "a model without a configured context has none to report"
    );
}

// ------------------------------------------------------- BackgroundChecks ----

/// Python: tests/test_startup.py::BackgroundChecks::test_a_failed_engine_plan_is_a_model_error_not_an_exit
/// (adapted: `plan_of`/`model_plan` are the Basalt adapter's engine probes,
/// phase 2; what is ported is the registry's rule they end in - a model whose
/// engine check failed is refused alone, named on the server log, and the
/// start goes on with the others).
#[test]
fn a_failed_engine_plan_is_a_model_error_not_an_exit() {
    let mut up = up();
    let pass = up.registry.run_checks(&mut |slot| {
        if slot.file == "b.basalt" {
            Err("no card".to_string())
        } else {
            Ok(plan_every(slot))
        }
    });
    assert!(
        pass.effects.iter().any(|effect| matches!(effect,
            Effect::Log { line } if line == "[server] error: model 'Beta': no card")),
        "the refused model is named on the log: {:?}",
        pass.effects
    );
    assert_eq!(
        up.registry.slots().iter().map(|slot| slot.state).collect::<Vec<_>>(),
        vec![SlotState::Ready, SlotState::Failed]
    );
    assert_eq!(up.registry.slots()[1].error.as_deref(), Some("no card"));
    assert_eq!(up.registry.fatal(), None, "a refused model does not stop the start");
    assert!(up.registry.done(), "the others registered, so the start finished");
}

// ------------------------------------------------------- Startup (main) ----

/// A registry over Startup's config-style entries, where an entry with no
/// alias is named by its model file (`run_main`,
/// `serve/tests/test_router.py` L829).
fn startup_with(models: &[&str]) -> Up {
    let driver = Driver::new(Config::default());
    let registry = Registry::new(driver.core().ids(), models.iter().copied().map(|m| (m, m)));
    Up { driver, registry }
}

/// Python: tests/test_startup.py::Loading is covered above;
/// Python: tests/test_router.py::Startup::test_every_entry_is_checked_with_its_own_words
/// (adapted: the words each entry is checked with - the merged engine flags -
/// are built by the config half and the Basalt adapter's probe, phase 2; what
/// is ported is the registry's half of the same fact: every entry is checked
/// exactly once, in the config's order, and all end registered).
#[test]
fn every_entry_is_checked_with_its_own_words() {
    let mut up = startup_with(&["a.basalt", "b.basalt"]);
    let mut seen: Vec<String> = Vec::new();
    let pass = up.registry.run_checks(&mut |slot| {
        seen.push(slot.file.clone());
        Ok(plan_every(slot))
    });
    assert_eq!(
        seen,
        vec!["a.basalt", "b.basalt"],
        "every entry is checked, in the config's order"
    );
    assert!(pass.effects.is_empty(), "nothing failed: {:?}", pass.effects);
    assert_eq!(
        up.registry.slots().iter().map(|slot| slot.state).collect::<Vec<_>>(),
        vec![SlotState::Ready, SlotState::Ready]
    );
    assert_eq!(up.registry.fatal(), None);
    assert!(up.registry.done());
}

/// Python: tests/test_router.py::Startup::test_a_flag_an_entry_refuses_leaves_that_model_out_and_the_others_serve
/// (adapted: the flag refusal is discovered by the engine probe, phase 2; the
/// ported part is the registration pass's per-model refusal, with the entry's
/// own words named on the log).
#[test]
fn a_flag_an_entry_refuses_leaves_that_model_out_and_the_others_serve() {
    let mut up = startup_with(&["a.basalt", "b.basalt"]);
    let pass = up.registry.run_checks(&mut |slot| {
        if slot.file == "b.basalt" {
            Err("b.basalt: unknown argument: --spec".to_string())
        } else {
            Ok(plan_every(slot))
        }
    });
    assert_eq!(
        up.registry.slots().iter().map(|slot| slot.state).collect::<Vec<_>>(),
        vec![SlotState::Ready, SlotState::Failed],
        "the refusing model is left out and the other serves"
    );
    assert!(
        up.registry.slots()[1]
            .error
            .as_deref()
            .is_some_and(|why| why.contains("unknown argument: --spec")),
        "the slot keeps the reason: {:?}",
        up.registry.slots()[1].error
    );
    assert!(
        pass.effects.iter().any(|effect| matches!(effect, Effect::Log { line }
            if line.contains("b.basalt: unknown argument: --spec"))),
        "stderr names the model's own words: {:?}",
        pass.effects
    );
    assert_eq!(up.registry.fatal(), None);
    assert!(up.registry.done());
}

/// Python: tests/test_router.py::Startup::test_every_model_failing_stops_the_start
/// (adapted: the exit code 2 is the actor's mapping of the registry's `fatal`
/// - the Python's `registry.abort` and main()'s loop).
#[test]
fn every_model_failing_stops_the_start() {
    let mut up = startup_with(&["a.basalt", "b.basalt"]);
    let pass = up
        .registry
        .run_checks(&mut |slot| Err(format!("{}: unknown argument: --spec", slot.file)));
    assert_eq!(up.registry.fatal(), Some("no model passed its checks"));
    assert!(up.registry.done(), "a fatal start leaves nothing waiting");
    assert!(
        pass.effects.iter().any(
            |effect| matches!(effect, Effect::Log { line } if line == "[server] error: no model passed its checks")
        ),
        "the reason is printed once: {:?}",
        pass.effects
    );
    assert!(
        up.registry.slots().iter().all(|slot| slot.state == SlotState::Failed),
        "every model was refused: {:?}",
        up.registry.slots()
    );
}

/// Python: tests/test_router.py::Startup::test_a_kv_the_entry_cannot_take_fails_it_and_a_top_level_one_is_skipped
/// (adapted: the first half - a per-entry flag the engine refuses fails that
/// model alone - is the registration pass; the second half, dropping a
/// top-level flag from the words a model is launched with, is words built by
/// the probe, phase 2, so it is deferred with the rest of the probes).
#[test]
fn a_kv_the_entry_cannot_take_fails_it_and_a_top_level_one_is_skipped() {
    let mut up = startup_with(&["a.basalt", "b.basalt"]);
    up.registry.run_checks(&mut |slot| {
        if slot.file == "b.basalt" {
            Err("b.basalt: unknown argument: --kv".to_string())
        } else {
            Ok(plan_every(slot))
        }
    });
    assert_eq!(
        up.registry.slots().iter().map(|slot| slot.state).collect::<Vec<_>>(),
        vec![SlotState::Ready, SlotState::Failed],
        "a kv the entry cannot take fails that model alone"
    );
    assert_eq!(up.registry.fatal(), None);
}

/// Python: tests/test_router.py::Startup::test_a_context_past_the_maximum_stops_the_start
/// (adapted: the message is what the engine probe answers, phase 2; the
/// registry's half - every model refused because of it stops the start - is
/// ported).
#[test]
fn a_context_past_the_maximum_stops_the_start() {
    let mut up = startup_with(&["b.basalt"]);
    let pass = up.registry.run_checks(&mut |slot| {
        Err(format!(
            "{}: --max-context 2097152 is past the model's maximum context of 1048576 tokens",
            slot.file
        ))
    });
    assert_eq!(up.registry.fatal(), Some("no model passed its checks"));
    assert!(
        pass.effects.iter().any(|effect| matches!(effect, Effect::Log { line }
            if line.contains("past the model's maximum"))),
        "stderr says why: {:?}",
        pass.effects
    );
}

// Python: tests/test_router.py::Startup::test_a_top_level_flag_a_model_refuses_is_left_out
// - deferred: the words the engine is asked with are built by the config half
//   and the Basalt adapter's probe (phase 2), not by the registry.

/// Python: tests/test_router.py::Startup::test_a_flag_no_model_has_stops_the_start
/// (adapted: reading the engine's flag list is the adapter's probe, phase 2;
/// what is ported is the start ending on it before any model is checked:
/// `give_up` is `Registry::abort` - fatal, every slot left starting, nothing
/// to serve until the server ends).
#[test]
fn a_flag_no_model_has_stops_the_start() {
    let mut up = startup_with(&["a.basalt"]);
    up.registry.abort("--spc is not an engine flag");
    assert_eq!(up.registry.fatal(), Some("--spc is not an engine flag"));
    assert!(up.registry.done());
    assert!(
        up.registry.slots().iter().all(|slot| slot.state == SlotState::Starting),
        "no model was checked: {:?}",
        up.registry.slots()
    );
    assert!(
        matches!(up.registry.shown(), Await::Starting { .. }),
        "until the server ends, requests are answered starting"
    );
}

/// Python: tests/test_router.py::Startup::test_the_models_are_checked_after_the_server_listens
/// (adapted: `serve()` is the driver coming up with the registry; the order is
/// recorded the Python's way - the listener is up while the models are still
/// all `starting` and a request is held, and only then are the entries
/// checked).
#[test]
fn the_models_are_checked_after_the_server_listens() {
    // The Python config: one entry, `{"models": [{"model": "a.basalt"}]}`.
    let mut up = startup_with(&["a.basalt"]);
    let mut order: Vec<&str> = vec!["listen"];
    // The server listens before any model exists: nothing is checked yet and
    // a request is held for its slot.
    assert_eq!(up.registry.status().checked, 0);
    let (_turn, answer) = chat(&mut up, "a.basalt");
    assert_eq!(answer, Await::Held);

    let pass = up.registry.run_checks(&mut |slot| {
        order.push("plan");
        Ok(plan_every(slot))
    });
    assert_eq!(order, vec!["listen", "plan"]);
    assert_eq!(pass.effects, Vec::new());
}

// ------------------------------------------------ name resolution (5a->12c) --

/// Python: tests/test_router.py::Routing::test_every_api_routes_by_name
/// (adapted: the per-route table is the HTTP surface, task 6b; the routing
/// every one of them does is the registry's lookup - a requested name names
/// exactly one model, and the request then runs on that model's engine).
#[test]
fn every_api_routes_by_name() {
    let mut up = up();
    register(&mut up, 0, "Alpha");
    register(&mut up, 1, "Beta");

    let (turn, answer) = chat(&mut up, "Beta");
    let Await::Proceed { model } = answer else {
        panic!("Beta is registered: {answer:?}")
    };
    assert_eq!(model, slot_model(&up, 1), "the alias names Beta's model");

    let request = up.driver.join(model);
    let load = last_load(&up);
    up.driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(
        up.driver.effects().iter().any(|effect| matches!(effect,
            Effect::Reply(Reply::Granted { turn: granted, replica })
                if *granted == request
                    && *replica == up.driver.core().models[&model].replicas[0])),
        "Beta answers the request its name picked: {:?}",
        up.driver.effects()
    );
    let _ = turn;
}

/// Python: tests/test_router.py::Routing::test_the_file_name_picks_too
/// (adapted: the pack file's name is a route the same way a path's last
/// segment names its model in the Python's `served_names`).
#[test]
fn the_file_name_picks_too() {
    let mut up = up();
    register(&mut up, 0, "Alpha");
    register(&mut up, 1, "Beta");
    let (_turn, answer) = chat(&mut up, "b.basalt");
    assert_eq!(
        answer,
        Await::Proceed {
            model: slot_model(&up, 1)
        },
        "the model file's name names Beta too"
    );
}

/// Python: tests/test_router.py::Routing::test_a_wrong_name_is_the_normal_error_with_no_swap
/// (adapted: the 404 status is task 6b's; what is ported is that a wrong name
/// answers through the registry alone - nothing reaches the core, so no turn
/// is taken and no swap starts).
#[test]
fn a_wrong_name_is_the_normal_error_with_no_swap() {
    let mut up = up();
    register(&mut up, 0, "Alpha");
    register(&mut up, 1, "Beta");
    up.registry.finish();

    let mark = up.driver.mark();
    for name in ["C", ""] {
        let (_turn, answer) = chat(&mut up, name);
        assert_eq!(answer, Await::Unknown, "{name:?} names no model");
    }
    assert!(
        up.driver.effects_since(mark).is_empty(),
        "nothing was asked of the core"
    );
    assert!(up.driver.core().turns.is_empty(), "no turn was taken");
    assert!(up.driver.core().swap.is_none(), "and no swap started");
}

// --------------------------------------------------- start-up load failure ----

/// Python: adapted: no Python test answers a start-up `RamShort` with a 503 -
/// ram-room's main() ends the server on any boot error (`test_router.py`
/// Startup exits 1); `docs/morning-questions.md` item 5 takes the Flowtilla
/// default: a start-up `RamShort` answers 503 and a later request loads, while
/// every other start-up load failure still ends the server the Python does.
/// The registry-level fact: the model stays registered, the start is not
/// fatal, and the decision function says who exits.
#[test]
fn a_start_up_ram_short_answers_503_instead_of_exiting() {
    let mut up = up();
    up.registry.run_checks(&mut |slot| Ok(plan_every(slot)));
    register_no_checks(&mut up, 0);
    register_no_checks(&mut up, 1);
    assert!(up.registry.done());

    // The first model's start-up load came back short of RAM: the server
    // stands and both models stay answerable, so the next request gets its
    // load answered (the F2 503 with the figures is the schedule's own answer
    // for a registered model, task 5e).
    assert_eq!(
        start_load_failure(&Outcome::RamShort {
            model: "Alpha".to_string(),
            need_mib: 60_000,
            available_mib: 40_000,
            floor_mib: 3072,
            wrapped: None,
        }),
        StartLoad::AnswerAndLoadLater,
        "a start-up RamShort does not end the server (morning-questions 5)"
    );
    assert_eq!(
        start_load_failure(&Outcome::EngineDied {
            message: "the engine died".to_string()
        }),
        StartLoad::ServerEnds,
        "any other start-up load failure ends it, as the Python's rc = 1"
    );
    assert_eq!(up.registry.fatal(), None, "the start itself was not a failure");
    let (_turn, answer) = chat(&mut up, "Alpha");
    assert!(
        matches!(answer, Await::Proceed { .. }),
        "Alpha is registered: its next request is loaded"
    );
}

/// `add_service` for a slot a registration pass already made ready: the model
/// joins the core's books (the actor's other half, task 6b).
fn register_no_checks(up: &mut Up, index: usize) {
    let alias = up.registry.slots()[index].name.clone();
    let model = up.registry.slots()[index].model;
    let replica = cold_replica(up.driver.core_mut(), model, None);
    registered_model(up.driver.core_mut(), &alias, model, vec![replica], Vec::new());
}

// ------------------------------------------------- the published view ----

/// The state the HTTP layer reads (task 12c's wiring): the published view is
/// the registry's slots, names, front and finish as one value - the routes'
/// name resolution while every check still runs, and the decision the waiting
/// handler re-reads on every wake.
///
/// Python: tests/test_startup.py::Loading::test_the_page_and_the_model_list_answer_before_any_model_exists
/// (the view is what the handler reads over `Router`/`Registry` there) and
/// `Waiting::test_the_file_name_is_a_route_too_and_an_unknown_name_is_a_404_once_all_are_checked`
/// (the `outcome_of` decision, `Registry.wait`'s loop body).
#[test]
fn the_published_view_answers_names_before_any_model_exists() {
    let up = up();
    let view = up.registry.view();
    assert!(view.registering() && !view.done(), "the registration runs");
    assert_eq!(view.shown(), None, "nothing stands to be shown");
    assert_eq!(
        view.starting_text(),
        "the server is starting: 0 of 2 models checked; try again shortly"
    );
    // rule 12c, `Slot.answers_to`: the listed name and the model file's name
    // resolve to the reserved id before the Service was ever read.
    assert_eq!(view.model_of("Beta"), Some(slot_model(&up, 1)));
    assert_eq!(view.model_of("b.basalt"), Some(slot_model(&up, 1)));
    assert_eq!(view.model_of("Gamma"), None);
    // The loop body's decision (rule 12c, `Registry.wait`): a starting slot
    // holds, an unknown name holds too - it may still be a real name that has
    // not been read - and no answer yet is `Held` for the waiting handler.
    assert_eq!(view.outcome_of("Beta"), Await::Held);
    assert_eq!(view.outcome_of("Gamma"), Await::Held);
}

/// The view tracks the registration: the first registered model is the front,
/// its name resolves to `Proceed`, a refused model answers its reason, and the
/// finish turns an unknown name into the caller's 404 (`Registry.wait`'s
/// `unknown`).
///
/// Python: tests/test_startup.py::Loading::test_status_says_how_many_are_checked
/// and `Waiting::test_a_model_whose_checks_failed_answers_with_the_reason`
/// (the same decisions the handler's wait loop reads).
#[test]
fn the_view_follows_the_registration_to_the_finish() {
    let mut up = up();
    register(&mut up, 0, "Alpha");
    let view = up.registry.view();
    assert_eq!(
        view.shown(),
        Some(slot_model(&up, 0)),
        "the front is the first model up"
    );
    assert_eq!(
        view.outcome_of("Alpha"),
        Await::Proceed {
            model: slot_model(&up, 0)
        }
    );
    assert_eq!(view.outcome_of("b.basalt"), Await::Held, "the other slot still stands");
    assert_eq!(
        view.starting_text(),
        "the server is starting: 1 of 2 models checked; try again shortly"
    );
    up.registry.failed(1, "no such file");
    let view = up.registry.view();
    assert_eq!(
        view.outcome_of("Beta"),
        Await::Failed {
            message: "Beta did not start: no such file".to_string()
        }
    );
    up.registry.finish();
    let view = up.registry.view();
    assert!(view.done() && !view.registering());
    assert_eq!(view.outcome_of("Gamma"), Await::Unknown, "spent, once all are checked");
}

/// The actor's gate speaks in ids, not names (task 12c's wiring): an id whose
/// slot stands `starting` parks the wait like a name does, the registration
/// wakes it with `Proceed`, and an id no slot carries is `Unknown` at once -
/// ids are reserved once, so nothing parks on a stranger.
///
/// Python: tests/test_startup.py::RegistryRules::test_wait_outcomes (adapted
/// to the id a `Join` reaches the actor under, rule 12c's boundary).
#[test]
fn an_unregistered_id_parks_and_its_registration_wakes_it() {
    let mut up = up();
    let beta = slot_model(&up, 1);
    let turn = up.driver.core().next_turn();
    assert_eq!(up.registry.await_model_id(beta, turn, up.driver.now()), Await::Held);
    let answers = up.registry.ready(1, Checked::served("Beta"));
    assert_eq!(answers, vec![(turn, Await::Proceed { model: beta })]);
    // An id no slot carries never parks: the actor gate's caller drew it from
    // nowhere, and the Python's early return answers it at once (404).
    let stranger = up.driver.core().next_model();
    let turn = up.driver.core().next_turn();
    assert_eq!(
        up.registry.await_model_id(stranger, turn, up.driver.now()),
        Await::Unknown
    );
}

/// The bound of a wait held by id is the same `REGISTER_WAIT_S` (rule 12c):
/// `next_wait_deadline` is the beat the actor arms its timer at, and the tick
/// past it answers the start-up 503 with the Python's text.
///
/// Python: tests/test_startup.py::Waiting::test_the_wait_is_bounded_and_ends_in_503_with_retry_after.
#[test]
fn a_wait_held_by_id_runs_out_at_the_same_bound() {
    let mut up = up();
    let beta = slot_model(&up, 1);
    let turn = up.driver.core().next_turn();
    up.registry.await_model_id(beta, turn, up.driver.now());
    assert_eq!(
        up.registry.next_wait_deadline(),
        Some(up.driver.now() + bounds::REGISTER_WAIT_S)
    );
    up.driver.advance(bounds::REGISTER_WAIT_S);
    let answers = up.registry.tick(up.driver.now());
    assert_eq!(answers.len(), 1);
    assert_eq!(answers[0].0, turn);
    let Await::Starting { message } = &answers[0].1 else {
        panic!("the wait ran out without the start-up answer: {:?}", answers[0].1);
    };
    assert_eq!(
        message,
        "the server is starting: 0 of 2 models checked; try again shortly"
    );
    assert_eq!(up.registry.next_wait_deadline(), None, "nothing stands after its bound");
}

/// A registration goes through the core's one writer, not past it (rule 12c,
/// `add_service`): the actor mirrors the registry's `ready` into an
/// `Event::Registered` that `Core::handle` dispatches to `registry::on_registered`,
/// so the model joins `Core::models` inside `handle` - and the invariant checker
/// (`debug_assertions`/test build) runs over the state it just produced. A model
/// the actor had added straight to `core.models` (the shape M-C4 had, bypassing
/// the core's one writer) would leave this handler and its checker unrun for the
/// registration, so a plant that writes the field directly fails here.
///
/// Python: adapted from `test_startup.py::Waiting::test_a_request_waits_for_its_model_to_register`
/// (the `add_service` step, ported to the core's event vocabulary).
#[test]
fn a_registration_is_taken_by_the_core_and_checked() {
    let mut up = up();
    let alpha = slot_model(&up, 0);
    assert!(
        !up.driver.core().models.contains_key(&alpha),
        "the server listens before any model is on the core's books"
    );
    // `Core::handle` runs `on_registered` and, in this build, the invariant
    // checker over the model it just took: a registration that broke an
    // invariant would panic right here rather than return.
    up.driver.step(Event::Registered {
        model: alpha,
        name: "Alpha".to_string(),
    });
    assert_eq!(up.driver.core().models[&alpha].name, "Alpha");
    up.driver.assert_invariants();
    // The Service's own name renames the slot's model in place (`and_modify`),
    // one entry still, and the checker stands over the renamed row too.
    up.driver.step(Event::Registered {
        model: alpha,
        name: "Alpha-7b".to_string(),
    });
    assert_eq!(up.driver.core().models[&alpha].name, "Alpha-7b");
    assert_eq!(up.driver.core().models.len(), 1, "one model, renamed not duplicated");
    up.driver.assert_invariants();
}
