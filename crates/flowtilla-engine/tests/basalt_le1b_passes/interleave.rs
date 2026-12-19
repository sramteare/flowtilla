//! `LE1b` r1d interleaving: several requests on the batched fake driven through orders of
//! {sink stop, client `cancel()`, hang-up (the stream dropped), the fake's late `BDONE`} chosen
//! from a fixed seed list by a small LCG. For every seed: each stream the client still reads
//! ends exactly once, every held prompt gets its `PFREE` (`PFREE` count == `PROMPTI` count in
//! the stdin recording - the batch run's `finally` of `basalt @ 0db0a4faa,
//! serve/engine/process.py` L1436-1441, on every end while the engine lives), and the session
//! task still serves: a last plain request completes.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::helpers::{collect_all, Served};
use crate::stop_bound::StopHit;
use flowtilla_engine::basalt::backend::session_task::{SinkFacts, SinkMaker};
use flowtilla_engine::generate::{GenEvent, GenRequest, GenStream};

/// Two slots, slot streams, the first `BDONE` held 0.5 s.
const LATE: &[&str] = &["--max-running", "2", "--continuous", "--late-bdone", "0.5"];

/// The same with no held `BDONE`.
const PROMPT: &[&str] = &["--max-running", "2", "--continuous"];

/// Knuth's MMIX LCG: a fixed sequence per seed, no `rand` crate.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n
    }
}

/// What the client does to one request.
#[derive(Clone, Copy, Debug)]
enum Act {
    /// Read it to its end.
    Read,
    /// `cancel()` after the first delta, then read to the end.
    Cancel,
    /// Drop the stream after the first delta (the hang-up).
    Drop,
}

/// One request's plan: the sink's stop push (`None` = no stop), the client's act and its delay.
#[derive(Clone, Copy, Debug)]
struct Plan {
    stop: Option<usize>,
    act: Act,
    delay_ms: u64,
}

fn plan(rng: &mut Lcg) -> Plan {
    let stop = match rng.below(3) {
        0 => None,
        n => Some(usize::try_from(n).unwrap_or(1) + 1),
    };
    let act = match rng.below(3) {
        0 => Act::Read,
        1 => Act::Cancel,
        _ => Act::Drop,
    };
    Plan {
        stop,
        act,
        delay_ms: [0, 100, 250][usize::try_from(rng.below(3)).unwrap_or(0)],
    }
}

/// Read a stream to its channel's end; the number of terminal events it carried.
async fn terminals(stream: &mut GenStream) -> usize {
    let mut ends = 0;
    loop {
        match tokio::time::timeout(Duration::from_secs(30), stream.next())
            .await
            .expect("the stream ends inside its bound")
        {
            Some(GenEvent::Done { .. } | GenEvent::Error(_)) => ends += 1,
            Some(GenEvent::Delta(_) | GenEvent::Counted { .. }) => {}
            None => return ends,
        }
    }
}

async fn run_seed(seed: u64) {
    let mut rng = Lcg(seed);
    let late = rng.below(2) == 0;
    let plans = [plan(&mut rng), plan(&mut rng), plan(&mut rng)];
    // The sinks are made in request order: the n-th made takes the n-th plan's stop, and any
    // later one (the last plain request) none.
    let stops: Vec<Option<usize>> = plans.iter().map(|p| p.stop).collect();
    let made = Arc::new(AtomicUsize::new(0));
    let maker: SinkMaker = Arc::new(move |_request: &GenRequest, _facts: &SinkFacts| {
        let at = stops.get(made.fetch_add(1, Ordering::SeqCst)).copied().flatten();
        Box::new(StopHit::new(at))
    });
    let words = if late { LATE } else { PROMPT };
    let engine = Served::tee(&format!("r1d-interleave-{seed}"), maker, words);
    let _guard = engine.start(1).await;
    let mut streams = Vec::new();
    for _ in &plans {
        streams.push(Some(engine.generate(vec![97, 98, 99], 8, 1).await));
    }
    for (index, p) in plans.iter().enumerate() {
        let mut stream = streams[index].take().expect("each stream is taken once");
        let ends = match p.act {
            Act::Read => terminals(&mut stream).await,
            Act::Cancel | Act::Drop => {
                let first = tokio::time::timeout(Duration::from_secs(30), stream.next())
                    .await
                    .expect("the stream answers");
                let mut ends = usize::from(matches!(first, Some(GenEvent::Done { .. } | GenEvent::Error(_))));
                tokio::time::sleep(Duration::from_millis(p.delay_ms)).await;
                if matches!(p.act, Act::Drop) {
                    drop(stream);
                    continue;
                }
                stream.state().cancel();
                if first.is_some() {
                    ends += terminals(&mut stream).await;
                }
                ends
            }
        };
        assert_eq!(
            ends, 1,
            "seed {seed} (late {late}) plan {p:?}: the stream ends exactly once"
        );
    }
    let mut freed = false;
    for _ in 0..100 {
        if engine.stdin_count("PFREE ") == engine.stdin_count("PROMPTI ") {
            freed = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(
        freed,
        "seed {seed} (late {late}) {plans:?}: every held prompt is freed: PROMPTI {} PFREE {}",
        engine.stdin_count("PROMPTI "),
        engine.stdin_count("PFREE ")
    );
    let mut last = engine.generate(vec![97, 98, 99], 4, 1).await;
    let ended = collect_all(&mut last).await;
    assert_eq!(
        ended.text.len(),
        4,
        "seed {seed}: the session still serves a plain request"
    );
    engine.unload().await;
}

/// Seeds 1-10 (two halves so the two run side by side under nextest's slow bound).
#[tokio::test]
async fn interleavings_first_ten_seeds_end_once_and_free_every_prompt() {
    for seed in 1..=10 {
        run_seed(seed).await;
    }
}

/// Seeds 11-20.
#[tokio::test]
async fn interleavings_second_ten_seeds_end_once_and_free_every_prompt() {
    for seed in 11..=20 {
        run_seed(seed).await;
    }
}
