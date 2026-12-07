//! Tests of the mock engine (`flowtilla_engine::mock`).
//!
//! Python: `serve/engine/mock.py:1-82` (`MockEngine`),
//! `serve/engine/slots.py:21-45` (`AdmissionQueue`) and
//! `serve/util/text.py:7` (`IM_END`), beside the code they assert on.
//!
//! Every expected id list comes from the BASALT `MockEngine` run pasted as a
//! comment above its test, with `ByteTokenizer()` (no tokenizer dir, as the
//! Python mock tests use) and `list(m.generate(ids, max_new, {},
//! threading.Event()))`.

// A test may expect: its own fixtures are bugs, not outcomes.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::generate::{GenState, Sampling};
use flowtilla_engine::mock::{MockEngine, MockError, MockOptions, Route};
use flowtilla_models::byte_tok::ByteTokenizer;

fn engine(scripts: &[&str], opts: MockOptions) -> Arc<MockEngine> {
    let tok = ByteTokenizer::new();
    let owned: Vec<String> = scripts.iter().map(|s| (*s).to_string()).collect();
    Arc::new(MockEngine::from_scripts(&tok, &owned, opts).unwrap())
}

async fn drain(mut rx: tokio::sync::mpsc::Receiver<u32>) -> Vec<u32> {
    let mut out = Vec::new();
    while let Some(t) = rx.recv().await {
        out.push(t);
    }
    out
}

async fn run_once(eng: &Arc<MockEngine>, ids: Vec<u32>, max_new: usize) -> Vec<u32> {
    let rx = eng.generate(ids, max_new, Sampling::default(), GenState::new());
    drain(rx).await
}

/// python: `t1 [72, 105, 257]`
#[tokio::test]
async fn one_script_replays_it_then_im_end() {
    let eng = engine(&["Hi"], MockOptions::default());
    assert_eq!(run_once(&eng, vec![1, 2, 3], 20).await, vec![72, 105, 257]);
    assert_eq!(eng.max_context(), 32768); // python: `tmax 32768`
}

/// python: `t2a [72]`, `t2b []`
#[tokio::test]
async fn max_new_caps_the_script() {
    let eng = engine(&["Hi"], MockOptions::default());
    assert_eq!(run_once(&eng, vec![1, 2, 3], 1).await, vec![72]);
    assert_eq!(run_once(&eng, vec![1, 2, 3], 0).await, Vec::<u32>::new());
}

/// python: `t3 [[97, 257], [98, 257], [99, 257], [99, 257]]`, then `script [99, 257]`
#[tokio::test]
async fn many_scripts_walk_then_repeat_the_last() {
    let eng = engine(&["a", "b", "c"], MockOptions::default());
    let mut got = Vec::new();
    for _ in 0..4 {
        got.push(run_once(&eng, vec![1], 20).await);
    }
    assert_eq!(got, vec![vec![97, 257], vec![98, 257], vec![99, 257], vec![99, 257]]);
    assert_eq!(eng.script(), vec![99, 257]);
}

/// python: `t4 [122, 122, 122, 257]` (route `len(ids)` on `["x", "yy", "zzz"]`)
#[tokio::test]
async fn route_picks_the_script_and_out_of_range_sends_nothing() {
    let route: Route = Box::new(|ids: &[u32]| ids.len());
    let tok = ByteTokenizer::new();
    let owned = ["x", "yy", "zzz"].map(String::from);
    let eng = Arc::new(
        MockEngine::from_scripts(&tok, &owned, MockOptions::default())
            .unwrap()
            .with_route(route),
    );
    assert_eq!(run_once(&eng, vec![1, 2], 20).await, vec![122, 122, 122, 257]);
    // A route index out of range is Python's IndexError: recorded, nothing sent.
    assert_eq!(run_once(&eng, vec![1, 2, 3, 4], 20).await, Vec::<u32>::new());
    let requests = eng.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[1].0, vec![1, 2, 3, 4]);
}

/// python: `t5a []` (cancel set before the first token),
/// `t5b 72 []` (cancel after the first token stops the stream)
#[tokio::test]
async fn cancel_stops_the_stream() {
    let opts = MockOptions {
        delay: Duration::from_millis(20),
        ..MockOptions::default()
    };
    let eng = engine(&["Hi"], opts);

    let state = GenState::new();
    state.cancel();
    let rx = eng.generate(vec![1, 2, 3], 20, Sampling::default(), Arc::clone(&state));
    assert_eq!(drain(rx).await, Vec::<u32>::new());

    let state = GenState::new();
    let mut rx = eng.generate(vec![1, 2, 3], 20, Sampling::default(), Arc::clone(&state));
    assert_eq!(rx.recv().await, Some(72));
    state.cancel();
    assert_eq!(drain(rx).await, Vec::<u32>::new());
}

/// python: `t5c 72 []` — the same cancel after the first token with delay 0:
/// the generator is pulled, so the `next()` after a cancel returns without a
/// token and the drain sees nothing more.
#[tokio::test]
async fn cancel_at_zero_delay_sends_no_further_token() {
    let eng = engine(&["Hi"], MockOptions::default());
    let state = GenState::new();
    let mut rx = eng.generate(vec![1, 2, 3], 20, Sampling::default(), Arc::clone(&state));
    assert_eq!(rx.recv().await, Some(72));
    state.cancel();
    assert_eq!(drain(rx).await, Vec::<u32>::new());
}

/// python: `t6 [([1], {}), ([2, 2], {'temperature': 0.5}), ([3, 3, 3], {})] [3, 3, 3]`
#[tokio::test]
async fn requests_and_last_prompt_record_arrival_order() {
    let eng = engine(&["Hi"], MockOptions::default());
    let second = Sampling {
        temperature: Some(0.5),
        ..Sampling::default()
    };
    let first = Sampling::default();
    for (ids, sampling) in [
        (vec![1u32], first.clone()),
        (vec![2, 2], second.clone()),
        (vec![3, 3, 3], first.clone()),
    ] {
        let rx = eng.generate(ids, 20, sampling, GenState::new());
        drain(rx).await;
    }
    let requests = eng.requests();
    let prompts: Vec<Vec<u32>> = requests.iter().map(|(p, _)| p.clone()).collect();
    assert_eq!(prompts, vec![vec![1], vec![2, 2], vec![3, 3, 3]]);
    assert_eq!(requests[0].1, first);
    assert_eq!(requests[1].1, second);
    assert_eq!(requests[2].1, first);
    assert_eq!(eng.last_prompt(), vec![3, 3, 3]);
}

/// python: `t7 peak batch 1 depth 0` (batch mode is what moves `peak`,
/// mock.py:49-50); four serial requests there never overlap, so the peak is 1.
#[tokio::test]
async fn batch_two_caps_concurrency_and_admits_fifo() {
    let opts = MockOptions {
        delay: Duration::from_millis(30),
        batch: 2,
        ..MockOptions::default()
    };
    let eng = engine(&["Hi"], opts);
    let (first_tx, mut first_rx) = tokio::sync::mpsc::unbounded_channel::<usize>();
    let mut streams = Vec::new();
    for i in 0..4usize {
        let prompt = vec![u32::try_from(i).unwrap()];
        streams.push((i, eng.generate(prompt, 20, Sampling::default(), GenState::new())));
    }
    let mut handles = Vec::new();
    for (i, mut rx) in streams {
        let first_tx = first_tx.clone();
        handles.push(tokio::spawn(async move {
            let mut got = Vec::new();
            while let Some(t) = rx.recv().await {
                if got.is_empty() {
                    let _ = first_tx.send(i);
                }
                got.push(t);
            }
            assert_eq!(got, vec![72, 105, 257]); // python: t1, every request gets its full script
        }));
    }
    drop(first_tx);
    let mut order = Vec::new();
    while let Some(i) = first_rx.recv().await {
        order.push(i);
    }
    for h in handles {
        h.await.unwrap();
    }
    assert_eq!(order.len(), 4);
    let mut first_two = vec![order[0], order[1]];
    first_two.sort_unstable();
    assert_eq!(first_two, vec![0, 1]); // the two slots fill first
    assert!(order[2] < order[3]); // and the waiting ones enter in arrival order
    assert_eq!(eng.peak(), 2); // never more than `batch` generating at once
    assert_eq!(eng.queue_depth(), 0); // python: `depth 0` once all are done
}

/// python: `t8 peak no-batch 0` (batch 0 never counts); `batch if batch >= 2
/// else 0` (mock.py:26) makes 1 mean 0 too.
#[tokio::test]
async fn no_admission_runs_everything_at_once() {
    for batch in [0, 1] {
        let eng = engine(
            &["Hi"],
            MockOptions {
                batch,
                ..MockOptions::default()
            },
        );
        let mut handles = Vec::new();
        for _ in 0..3 {
            let rx = eng.generate(vec![1], 20, Sampling::default(), GenState::new());
            handles.push(tokio::spawn(drain(rx)));
        }
        for h in handles {
            assert_eq!(h.await.unwrap(), vec![72, 105, 257]); // all three completed
        }
        assert_eq!(eng.peak(), 0); // python: peak untouched outside batch mode
    }
}

/// python: `t9 [260, 257]` (`<|image_pad|>` is one special id with `parse_special`)
#[tokio::test]
async fn scripts_tokenize_specials() {
    let eng = engine(&["<|image_pad|>"], MockOptions::default());
    assert_eq!(run_once(&eng, vec![1], 20).await, vec![260, 257]);
}

#[tokio::test]
async fn no_scripts_is_an_error() {
    let tok = ByteTokenizer::new();
    assert!(matches!(
        MockEngine::from_scripts(&tok, &[], MockOptions::default()),
        Err(MockError::NoScripts)
    ));
    assert!(matches!(
        MockEngine::from_ids(vec![], MockOptions::default()),
        Err(MockError::NoScripts)
    ));
}
