//! Shared harness of the LA3 run 4 tests (`tests/basalt_session_la3_batch.rs`).

use std::time::Duration;

use flowtilla_engine::basalt::session::{BatchFacts, EngineFacts, InfoFacts, Now, SessionSpec};

pub fn t(secs: f64) -> Now {
    Now(Duration::from_secs_f64(secs))
}

/// The facts of the `heldprompt_solo_*` transcripts: `stop` in `READY`, `--max-running 2` and
/// no batch switches; `silence_s` 300.0 is P73's default, far from every timing these tests use.
pub fn facts(silence_s: f64) -> EngineFacts {
    EngineFacts {
        can_stop: true,
        silence_s,
        info: InfoFacts::default(),
        eos_ids: Vec::new(),
        max_context: 4096,
        // P399/P436/P447: one READY names both figures - the same context.
        known_ctx: 4096,
        batch: BatchFacts::default(),
        slot_context: None,
        generation: 0,
    }
}

/// The ids of an ascii prompt, the way the transcript's `list(b'...')` drive names them.
pub fn bytes_ids(text: &str) -> Vec<i64> {
    text.as_bytes().iter().map(|&b| i64::from(b)).collect()
}

/// One `generate_batched` drive: prompt ids, `max_new`, the sampling keys.
pub fn spec(text: &str, max_new: i64, keys: &str) -> SessionSpec {
    SessionSpec {
        prompt: flowtilla_engine::basalt::session::Prompt::Ids(bytes_ids(text)),
        max_new,
        keys: keys.to_string(),
        embeddings: None,
        session: None,
        pin_session: false,
        last_slot: None,
    }
}
