//! The cached-conversation-token book (P6.5, step B): data only, nothing
//! reads it yet.
//!
//! A Basalt engine keeps, per slot, the KV cache of the last conversation
//! that ran on that slot. This module keeps the figure a later step needs to
//! choose a swap victim by "fewest cached conversation tokens lost":
//! [`record`] books, per replica, the tokens (`prompt_tokens +
//! output_tokens`) of the last request that ended on each slot, tagged with
//! the engine generation they belong to, and [`cached_tokens`] sums the
//! figures that still belong to the replica's current generation.
//!
//! The figure is an estimate: it counts only the last request per slot,
//! from the summaries the router heard, and the engine's on-disk
//! conversation cache is not counted.

use crate::core::state::{ConvBook, Core};
use crate::core::transitions::replica_generation;
use crate::core::types::{Generation, ModelId, ReplicaId};
use crate::records::RequestSummary;

/// Book the finished request's slot on `replica` at `generation` (P6.5,
/// step B).
///
/// No summary, or a summary with `slot == None`, records nothing: no slot
/// was assigned, so there is no conversation to book. Otherwise a missing
/// book, or one of a different generation, is replaced with an empty book
/// of `generation` first, and `slots[slot]` is set to the request's
/// `prompt_tokens + output_tokens` - an overwrite, because the slot now
/// holds this conversation.
pub(crate) fn record(core: &mut Core, replica: ReplicaId, generation: Generation, summary: Option<&RequestSummary>) {
    let Some(summary) = summary else {
        return;
    };
    let Some(slot) = summary.slot else {
        return;
    };
    let needs_fresh = match core.conv_tokens.get(&replica) {
        Some(book) => book.generation != generation,
        None => true,
    };
    if needs_fresh {
        core.conv_tokens.insert(
            replica,
            ConvBook {
                generation,
                slots: std::collections::BTreeMap::new(),
            },
        );
    }
    if let Some(book) = core.conv_tokens.get_mut(&replica) {
        book.slots.insert(
            slot,
            u64::from(summary.prompt_tokens) + u64::from(summary.output_tokens),
        );
    }
}

#[allow(dead_code)]
/// The model's cached conversation tokens (P6.5, step B): the sum, over
/// the model's replicas, of the slot values of each replica whose book's
/// generation equals the replica's current generation.
///
/// A replica with no current generation (cold, down) or a book of an older
/// generation counts 0. Unknown model counts 0. Adds saturate.
pub(crate) fn cached_tokens(core: &Core, model: ModelId) -> u64 {
    let Some(entry) = core.models.get(&model) else {
        return 0;
    };
    let mut total = 0_u64;
    for replica in &entry.replicas {
        let Some(current) = core
            .replicas
            .get(replica)
            .and_then(|entry| replica_generation(&entry.state))
        else {
            continue;
        };
        let Some(book) = core.conv_tokens.get(replica) else {
            continue;
        };
        if book.generation != current {
            continue;
        }
        for value in book.slots.values() {
            total = total.saturating_add(*value);
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::core::state::{Config, ConvBook, Core, Model, Replica};
    use crate::core::types::{Generation, ModelId, Need, ReplicaId, ReplicaState};
    use crate::records::RequestSummary;
    use crate::schedule::conv_book::{cached_tokens, record};

    fn summary(slot: Option<u32>, prompt_tokens: u32, output_tokens: u32) -> RequestSummary {
        RequestSummary {
            slot,
            prompt_tokens,
            output_tokens,
            ..RequestSummary::default()
        }
    }

    fn resident(core: &mut Core, model: ModelId, replica: ReplicaId, generation: Generation) {
        core.replicas.insert(
            replica,
            Replica {
                model,
                state: ReplicaState::Resident {
                    placement: None,
                    generation,
                    pid: None,
                    draining: None,
                    drain_deadline: None,
                },
                ram_need: Need::Unmeasured,
                size_bytes: None,
                cards: None,
            },
        );
    }

    fn core_with(model: ModelId, replica: ReplicaId, generation: Generation) -> Core {
        let mut core = Core::new(Config::default());
        core.models
            .insert(model, Model::new("m".to_string(), vec![replica], Vec::new()));
        resident(&mut core, model, replica, generation);
        core
    }

    #[test]
    fn cached_tokens_sums_only_books_of_the_current_generation() {
        let model = ModelId(1);
        let replica = ReplicaId(1);
        let generation = Generation(7);
        let mut core = core_with(model, replica, generation);
        record(&mut core, replica, generation, Some(&summary(Some(1), 100, 20)));
        record(&mut core, replica, generation, Some(&summary(Some(2), 10, 5)));
        assert_eq!(cached_tokens(&core, model), 135);
        // A book of an older generation counts 0.
        core.conv_tokens.insert(
            replica,
            ConvBook {
                generation: Generation(6),
                slots: BTreeMap::from([(1, 999)]),
            },
        );
        assert_eq!(cached_tokens(&core, model), 0);
    }

    #[test]
    fn cached_tokens_counts_nothing_when_the_replica_is_cold() {
        let model = ModelId(1);
        let replica = ReplicaId(1);
        let generation = Generation(7);
        let mut core = core_with(model, replica, generation);
        record(&mut core, replica, generation, Some(&summary(Some(1), 100, 20)));
        assert_eq!(cached_tokens(&core, model), 120);
        if let Some(entry) = core.replicas.get_mut(&replica) {
            entry.state = ReplicaState::Cold;
        }
        assert_eq!(cached_tokens(&core, model), 0);
    }

    #[test]
    fn cached_tokens_unknown_model_is_zero() {
        let core = Core::new(Config::default());
        assert_eq!(cached_tokens(&core, ModelId(99)), 0);
    }

    #[test]
    fn cached_tokens_counts_only_the_models_own_replicas() {
        let mut core = Core::new(Config::default());
        let (a, a_replica, b, b_replica) = (ModelId(1), ReplicaId(1), ModelId(2), ReplicaId(2));
        core.models
            .insert(a, Model::new("a".to_string(), vec![a_replica], Vec::new()));
        core.models
            .insert(b, Model::new("b".to_string(), vec![b_replica], Vec::new()));
        resident(&mut core, a, a_replica, Generation(1));
        resident(&mut core, b, b_replica, Generation(1));
        record(&mut core, a_replica, Generation(1), Some(&summary(Some(0), 100, 20)));
        record(&mut core, b_replica, Generation(1), Some(&summary(Some(0), 10, 5)));
        assert_eq!(cached_tokens(&core, a), 120);
        assert_eq!(cached_tokens(&core, b), 15);
    }

    #[test]
    fn record_replaces_the_book_on_a_new_generation() {
        let model = ModelId(1);
        let replica = ReplicaId(1);
        let mut core = core_with(model, replica, Generation(1));
        record(&mut core, replica, Generation(1), Some(&summary(Some(1), 100, 20)));
        record(&mut core, replica, Generation(2), Some(&summary(Some(0), 5, 5)));
        let book = &core.conv_tokens[&replica];
        assert_eq!(book.generation, Generation(2));
        assert_eq!(book.slots, BTreeMap::from([(0, 10)]));
    }
}
