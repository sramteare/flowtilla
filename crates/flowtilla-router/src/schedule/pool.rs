//! Pools: the replicas of a model (P1), the replica a generation turn of a pool
//! goes to (P2) and the unload of a pool's replicas (P3).
//!
//! Split out of `schedule` for task 5d (`docs/plan.md` §6). A pool is one model
//! with several engines (`Model::replicas`, the primary first); only the primary
//! is a router model, so the turns, the residents, `running_by` and the queue all
//! key on it, and a swap loads and ends **every** replica (P1, S1 steps 3, 5 and
//! 7). This module is the pool's reads and its pure books: the replica choice and
//! its session/prefix memory, the prefix comparison P2 ranks on, and the per
//! replica lists the swap's phases and the unload walk.
//!
//! Nothing here adds a field to [`Core`]. The pool unload's fold - whether every
//! replica is down, so the primary leaves `residents` - is derived from the
//! replica states, and the replica choice reads [`Core::in_flight`],
//! [`Core::pool_sessions`] and [`Core::pool_prefixes`], all of which already
//! exist.

use crate::bounds::{POOL_PREFIX_LIMIT, POOL_SESSION_LIMIT, PREFERENCE_GAP, PREFIX_MIN_CHARS};
use crate::core::state::Core;
use crate::core::types::{ModelId, ReplicaId, ReplicaState, SessionKey};

/// Whether `model` is a pool: a model with several engines (P1).
///
/// Rule P1, `docs/design-rules-scheduling.md` §3 (`Router.pools`). The flag and
/// the count are both read, as `crate::views` reads them for the `/slots` gpu
/// mode: a model registered with one engine and the flag on is not a pool, and
/// one with several engines and the flag off is.
#[must_use]
pub(crate) fn is_pool(core: &Core, model: ModelId) -> bool {
    core.models
        .get(&model)
        .is_some_and(|entry| entry.pool && entry.replicas.len() > 1)
}

/// The replicas a pool rule reads, in pool order (P1): `pools.get(svc, (svc,))`,
/// which is `Model::replicas` and the empty list for a model the core does not
/// know.
#[must_use]
pub(crate) fn replicas_of(core: &Core, model: ModelId) -> Vec<ReplicaId> {
    core.models
        .get(&model)
        .map_or_else(Vec::new, |entry| entry.replicas.clone())
}

/// The replicas of `model` whose engine is up, in pool order (T7, P1).
///
/// A grant needs a resident engine, so P2's `least` and its affinity walk read
/// this list and not every replica: the Python's pool is loaded as a whole (S1
/// steps 3 and 7), so every one of its replicas is resident there, and a Rust
/// pool part way through a load must not be granted on an engine that is not up.
fn resident(core: &Core, model: ModelId) -> Vec<ReplicaId> {
    replicas_of(core, model)
        .into_iter()
        .filter(|replica| {
            matches!(
                core.replicas.get(replica).map(|entry| &entry.state),
                Some(ReplicaState::Resident { .. })
            )
        })
        .collect()
}

/// The in-flight count P2 compares (P2 step 1): a replica no generation turn was
/// ever granted on counts 0, as the Python's `in_flight` dict does not hold it.
fn flight(core: &Core, replica: ReplicaId) -> u64 {
    core.in_flight.get(&replica).copied().unwrap_or(0)
}

/// The shared prefix of two prompts, ignoring short incidental matches (P2,
/// `prefix_length`).
///
/// Rule P2 step 2's comparison, `docs/design-rules-scheduling.md` §3
/// (`serve/router.py` L64-77). Two prompts that are equal share all of it;
/// otherwise the first `PREFIX_MIN_CHARS` characters must match on both sides and
/// the answer is the longest common prefix, found by the same binary search. The
/// counts and the slices are Python `str` semantics - characters, not bytes - so
/// a multi-byte prompt is cut at character boundaries.
#[must_use]
pub(crate) fn prefix_length(prompt: &str, previous: &str) -> usize {
    if prompt == previous {
        return prompt.chars().count();
    }
    let mut low = PREFIX_MIN_CHARS;
    let mut high = prompt.chars().count().min(previous.chars().count());
    if high < low || !previous.starts_with(&head(prompt, low)) {
        return 0;
    }
    while low < high {
        let middle = (low + high).div_ceil(2);
        if previous.starts_with(&head(prompt, middle)) {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    low
}

/// The first `chars` characters of `text` (P2's `prompt[:n]`, on `str`
/// semantics).
fn head(text: &str, chars: usize) -> String {
    text.chars().take(chars).collect()
}

/// The replica a generation turn of a pool goes to (P2 steps 1-3), or `None`
/// where the pool has no resident engine to grant on.
///
/// Rule P2, `docs/design-rules-scheduling.md` §3 (`Router._grant` L1239-1255).
/// The least in-flight replica, first in pool order on ties; a preferred one -
/// the session's last replica, or the one whose recent prefixes share the longest
/// prefix with this turn's - replaces it while it is no more than
/// `PREFERENCE_GAP` further along. Step 4's books are [`remember`]'s and step 5's
/// counter is the grant's.
#[must_use]
pub(crate) fn pick(core: &Core, model: ModelId, session: Option<SessionKey>, prefix: &str) -> Option<ReplicaId> {
    let replicas = resident(core, model);
    // `min_by_key` keeps the first of several equal minima, which is "the first
    // replica in pool order on ties" (P2 step 1).
    let least = *replicas.iter().min_by_key(|replica| flight(core, **replica))?;
    let mut chosen = least;
    if let Some(preferred) = preferred(core, model, &replicas, session, prefix) {
        if flight(core, preferred) < flight(core, least) + PREFERENCE_GAP {
            chosen = preferred;
        }
    }
    Some(chosen)
}

/// The preferred replica of P2 step 2, or `None` where neither a session key nor
/// a prefix names one.
fn preferred(
    core: &Core,
    model: ModelId,
    replicas: &[ReplicaId],
    session: Option<SessionKey>,
    prefix: &str,
) -> Option<ReplicaId> {
    if let Some(key) = session {
        return core
            .pool_sessions
            .get(&model)?
            .entries
            .iter()
            .find(|(kept, _)| *kept == key)
            .map(|(_, replica)| *replica)
            .filter(|replica| replicas.contains(replica));
    }
    if prefix.is_empty() {
        return None;
    }
    // `max` over `(affinity, replica)` keeps the first of several equal maxima,
    // which is what the Python's `max(..., key=item[0])` does; `affinity` is
    // `(longest shared prefix, -in_flight)` (P2 step 2).
    let mut best: Option<(usize, i64, ReplicaId)> = None;
    for replica in replicas {
        let length = affinity_length(core, *replica, prefix);
        let rank = (length, -(flight(core, *replica).cast_signed()));
        if best.is_none_or(|(blen, bflight, _)| rank > (blen, bflight)) {
            best = Some((rank.0, rank.1, *replica));
        }
    }
    // A candidate with no shared prefix at all is not preferred (P2 step 2:
    // "iff its length > 0").
    best.filter(|(length, _, _)| *length > 0).map(|(_, _, replica)| replica)
}

/// The longest prefix this turn shares with one replica's recent ones (P2 step
/// 2's `max(prefix_length(...) for p in pool_prefixes[replica])`, 0 where it
/// remembers none).
fn affinity_length(core: &Core, replica: ReplicaId, prefix: &str) -> usize {
    let Some(recent) = core.pool_prefixes.get(&replica) else {
        return 0;
    };
    let mut longest = 0;
    for kept in recent {
        longest = longest.max(prefix_length(prefix, kept));
    }
    longest
}

/// P2 step 4's books: the session's replica, moved to the end of the LRU and the
/// oldest dropped past `POOL_SESSION_LIMIT`, or - with no session key and a
/// prefix - the prefix moved or appended to the replica's recent ones, longest
/// last, past `POOL_PREFIX_LIMIT`.
///
/// Rule P2 step 4, `docs/design-rules-scheduling.md` §3 (`serve/router.py`
/// L1256-1266). A turn with neither keeps no memory, as the Python's `elif`
/// leaves it.
pub(crate) fn remember(core: &mut Core, model: ModelId, session: Option<SessionKey>, prefix: &str, replica: ReplicaId) {
    if let Some(key) = session {
        let sessions = core.pool_sessions.entry(model).or_default();
        if let Some(at) = sessions.entries.iter().position(|(kept, _)| *kept == key) {
            sessions.entries.remove(at);
        }
        sessions.entries.push((key, replica));
        // `OrderedDict.popitem(last=False)`: the least recently used goes first.
        if sessions.entries.len() > POOL_SESSION_LIMIT {
            sessions.entries.remove(0);
        }
        return;
    }
    if prefix.is_empty() {
        return;
    }
    let recent = core.pool_prefixes.entry(replica).or_default();
    if let Some(at) = recent.iter().position(|kept| kept == prefix) {
        recent.remove(at);
    }
    recent.push_back(prefix.to_string());
    // A deque with `maxlen` drops the oldest on the append.
    while recent.len() > POOL_PREFIX_LIMIT {
        recent.pop_front();
    }
}

/// The first replica of `model`, in pool order, whose engine is still up (P1,
/// S1 step 5): the next one a pool's ending runs on, and `None` where every one
/// of them is down.
#[must_use]
pub(crate) fn next_loaded(core: &Core, model: ModelId) -> Option<ReplicaId> {
    replicas_of(core, model).into_iter().find(|replica| {
        !matches!(
            core.replicas.get(replica).map(|entry| &entry.state),
            None | Some(ReplicaState::Cold)
        )
    })
}

/// The first replica of `model`, in pool order, whose engine is up and is **not**
/// parked in the cache books (P1, S1 step 5's per-replica loop with the model
/// cache on): the next one a pool's old is parked or ended on, and `None` where
/// every one of them is down or parked.
///
/// A parked replica is out of the swap's way already - the books hold it - so a
/// pool's old moves on to its next replica instead of being asked to park one
/// twice. Python's `_swap` walks `replicas_for(old)` and parks the ones that are
/// `loaded()` (`serve/router.py` L1478-1483), and a replica asleep in RAM is not
/// loaded.
#[must_use]
pub(crate) fn next_up(core: &Core, model: ModelId) -> Option<ReplicaId> {
    replicas_of(core, model).into_iter().find(|replica| {
        !matches!(
            core.replicas.get(replica).map(|entry| &entry.state),
            None | Some(ReplicaState::Cold | ReplicaState::Parked { .. })
        )
    })
}

/// Whether every engine of `model` is out of the swap's way: parked in the cache
/// books or down (P1, S1 step 5's end on the park path).
///
/// A pool's old leaves `residents` only then. Python parks **every** replica of
/// the old before it removes the old (`serve/router.py` L1478-1488:
/// `for replica in self.replicas_for(old): ... self._park(replica)`, then
/// `self.residents.remove(old)`), so the first one being parked is not enough
/// while another still runs on its card.
#[must_use]
pub(crate) fn all_parked_or_down(core: &Core, model: ModelId) -> bool {
    let replicas = replicas_of(core, model);
    !replicas.is_empty()
        && replicas.iter().all(|replica| {
            matches!(
                core.replicas.get(replica).map(|entry| &entry.state),
                None | Some(ReplicaState::Cold | ReplicaState::Parked { .. })
            )
        })
}

/// Whether every engine of `model` is down (P1, S1 step 5, P3's finally): the
/// model leaves `residents` only then, so an idle unload of one replica of a pool
/// leaves the pool a resident while another replica serves.
#[must_use]
pub(crate) fn all_down(core: &Core, model: ModelId) -> bool {
    let replicas = replicas_of(core, model);
    !replicas.is_empty()
        && replicas.iter().all(|replica| {
            matches!(
                core.replicas.get(replica).map(|entry| &entry.state),
                None | Some(ReplicaState::Cold)
            )
        })
}

/// The first replica of `model`, in pool order, that is loading (S1 step 7): the
/// next one of a pool's replicas whose weights load starts, and `None` where
/// every one of them has finished.
#[must_use]
pub(crate) fn next_loading(core: &Core, model: ModelId) -> Option<ReplicaId> {
    replicas_of(core, model).into_iter().find(|replica| {
        matches!(
            core.replicas.get(replica).map(|entry| &entry.state),
            Some(ReplicaState::Loading { .. })
        )
    })
}

/// The replicas of `model` whose engine is up and that carry no op (S1 step 3):
/// the ones a swap's load claims. A replica that already carries one - the first
/// of them, whose `StartOp` the opening effect carries - is left alone.
#[must_use]
pub(crate) fn unclaimed(core: &Core, model: ModelId) -> Vec<ReplicaId> {
    replicas_of(core, model)
        .into_iter()
        .filter(|replica| {
            !core
                .replicas
                .get(replica)
                .is_some_and(|entry| crate::core::transitions::replica_carries_op(&entry.state))
        })
        .collect()
}

/// The replicas of `model` still carrying an ending (P3, S1's exception path):
/// the ones whose answer is still to come, so the fold waits for the last of them.
#[must_use]
pub(crate) fn unloading(core: &Core, model: ModelId) -> Vec<ReplicaId> {
    replicas_of(core, model)
        .into_iter()
        .filter(|replica| {
            matches!(
                core.replicas.get(replica).map(|entry| &entry.state),
                Some(ReplicaState::Unloading { .. })
            )
        })
        .collect()
}

/// The replicas a pool unload ends (P3 step 1): the one the command names for an
/// idle unload of a single replica, and every replica of the model otherwise.
#[must_use]
pub(crate) fn unload_targets(core: &Core, model: ModelId, targeted: Option<ReplicaId>) -> Vec<ReplicaId> {
    match targeted {
        Some(replica) => vec![replica],
        None => replicas_of(core, model),
    }
}

/// The replicas of `model` whose engine is up (P1, S1's exception path's
/// `loaded` list): the ones a failed load leaves behind and S1's exception
/// path's graceful ends run on. The replica whose load failed is never among
/// them: the release that runs ahead of the endings takes its claim back to
/// Cold or Stuck first.
#[must_use]
pub(crate) fn loaded_beside(core: &Core, model: ModelId) -> Vec<ReplicaId> {
    replicas_of(core, model)
        .into_iter()
        .filter(|replica| {
            matches!(
                core.replicas.get(replica).map(|entry| &entry.state),
                Some(ReplicaState::Resident { .. })
            )
        })
        .collect()
}
