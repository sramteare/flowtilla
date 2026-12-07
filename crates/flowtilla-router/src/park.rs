//! Parking: the model cache, park, the wake check and evict (`docs/plan.md` §6,
//! task 11a).

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{Effect, Generation};

/// The parked models with the MiB each holds, least recently used first, against one budget (R3.1).
///
/// Python: `ModelCache` (`serve/parking.py` L14-74), rule R3.1. The books hold no memory; they
/// decide what the budget allows. Generic over the key: the core keys by `ReplicaId`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelCache<K> {
    /// The budget in MiB. 0 means the books are off (R3.1, `Config::cache_mib`); only `new`
    /// refuses it, the `Default` off-state is the core's no-cache state.
    pub budget_mib: u64,
    /// The parked keys with the RAM each holds, least recently used first (R3.1, R3.3).
    pub entries: Vec<(K, u64)>,
}

impl<K> Default for ModelCache<K> {
    /// The off books: no budget, nothing parked (`Config::cache_mib` 0, R3.1).
    fn default() -> Self {
        Self {
            budget_mib: 0,
            entries: Vec::new(),
        }
    }
}

impl<K: PartialEq + Clone> ModelCache<K> {
    /// A cache with `budget_mib` of room; below 1 MiB it is refused with the Python's text (R3.1).
    ///
    /// Python: `ModelCache.__init__` raising `ValueError` (`serve/parking.py` L17-19).
    ///
    /// # Errors
    ///
    /// `Err` with the Python's message when `budget_mib` is below 1.
    pub fn new(budget_mib: u64) -> Result<Self, String> {
        if budget_mib < 1 {
            return Err("the model cache budget must be at least 1 MiB".to_string());
        }
        Ok(Self {
            budget_mib,
            entries: Vec::new(),
        })
    }

    /// Whether `key` is parked (R3.1).
    ///
    /// Python: `__contains__` (`serve/parking.py` L22-23).
    pub fn contains(&self, key: &K) -> bool {
        self.entries.iter().any(|(k, _)| k == key)
    }

    /// How many models are parked (R3.1).
    ///
    /// Python: `__len__` (`serve/parking.py` L25-26).
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing is parked (R3.1; the `len` companion clippy asks for).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The MiB the parked models hold in total (R3.1).
    ///
    /// Python: `total_mib` (`serve/parking.py` L28-29).
    #[must_use]
    pub fn total_mib(&self) -> u64 {
        self.entries.iter().map(|(_k, mib)| *mib).sum()
    }

    /// The MiB `key` holds, or `None` when it is not parked (R3.1; Python raises `KeyError`).
    ///
    /// Python: `held_mib` (`serve/parking.py` L31-32).
    pub fn held_mib(&self, key: &K) -> Option<u64> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_k, mib)| *mib)
    }

    /// The parked models, least recently used first (R3.1).
    ///
    /// Python: `keys` (`serve/parking.py` L34-36).
    #[must_use]
    pub fn keys(&self) -> Vec<&K> {
        self.entries.iter().map(|(k, _mib)| k).collect()
    }

    /// The models to evict, least recently used first, so that `need_mib` more fits the budget;
    /// empty when it fits as it is; `None` when it cannot fit even with the cache empty (R3.1).
    ///
    /// Python: `eviction_for` (`serve/parking.py` L38-49).
    #[must_use]
    pub fn eviction_for(&self, need_mib: u64) -> Option<Vec<K>> {
        if need_mib > self.budget_mib {
            return None;
        }
        let mut out: Vec<K> = Vec::new();
        let mut total = self.total_mib();
        for (key, mib) in &self.entries {
            if total + need_mib <= self.budget_mib {
                break;
            }
            out.push(key.clone());
            total -= *mib;
        }
        Some(out)
    }

    /// `key` is parked now, holding `mib`; it becomes the most recently used, and a re-park moves
    /// it back to that place with its new figure (R3.1; Python's `max(0, int(mib))` is a `u64`).
    ///
    /// Python: `add` (`serve/parking.py` L51-55).
    pub fn add(&mut self, key: K, mib: u64) {
        if let Some(pos) = self.entries.iter().position(|(k, _mib)| *k == key) {
            self.entries.remove(pos);
        }
        self.entries.push((key, mib));
    }

    /// `key` leaves the cache (woken or evicted); the MiB it held, or `None` when it was not
    /// parked (R3.1; Python raises `KeyError`).
    ///
    /// Python: `take` (`serve/parking.py` L57-59).
    pub fn take(&mut self, key: &K) -> Option<u64> {
        let pos = self.entries.iter().position(|(k, _mib)| k == key)?;
        Some(self.entries.remove(pos).1)
    }

    /// The models to evict, least recently used first, when the parked total exceeds the budget
    /// (a model held more than was estimated); R3.2 names them after `add`.
    ///
    /// Python: `over_budget` (`serve/parking.py` L61-70).
    #[must_use]
    pub fn over_budget(&self) -> Vec<K> {
        let mut out: Vec<K> = Vec::new();
        let mut total = self.total_mib();
        for (key, mib) in &self.entries {
            if total <= self.budget_mib {
                break;
            }
            out.push(key.clone());
            total -= *mib;
        }
        out
    }

    /// The model to evict when the machine's available RAM is under `floor_mib`: the least
    /// recently used one; `None` when RAM is fine, unreadable, or nothing is parked (R3.1).
    ///
    /// Python: `short_of_ram` (`serve/parking.py` L72-78).
    #[must_use]
    pub fn short_of_ram(&self, available_mib: Option<u64>, floor_mib: u64) -> Option<K> {
        let available = available_mib?;
        if available >= floor_mib {
            return None;
        }
        self.entries.first().map(|(key, _mib)| key.clone())
    }
}

/// A process was observed gone (design.md §4.1, rule R3.4): the parked copies
/// leave the books, the holds of that pid are reaped and a dead engine's
/// replica stops claiming its cards.
///
/// Owned by task 11a for the books (`docs/plan.md` §6); the reap of the holds
/// with that pid is task 9d's and the dead engine's re-pick is task 8a's.
pub fn on_process_exited(_core: &mut Core, _pid: u32, _generation: Generation, _now: Instant) -> Vec<Effect> {
    // owned by task 11a (plan §6)
    Vec::new()
}

/// A park, evict or wake finished (rules S7, R3.2, R3.4): the cache books take
/// the answer, a busy park is retried until `PARK_BUSY_WAIT_S` and then the
/// replica is ended instead.
///
/// Owned by task 11a (`docs/plan.md` §6).
pub fn on_op_done(
    _core: &mut Core,
    _op: crate::core::types::OpId,
    _result: Result<crate::core::types::OpResult, crate::core::types::Outcome>,
    _now: Instant,
) -> Vec<Effect> {
    // owned by task 11a (plan §6)
    Vec::new()
}

/// The core's deadline (rules S7, R3.5, R4.8): a busy park retries every
/// `PARK_BUSY_RETRY_S` until `PARK_BUSY_WAIT_S`.
///
/// Owned by task 11a (`docs/plan.md` §6).
pub fn on_tick(_core: &mut Core, _now: Instant) -> Vec<Effect> {
    // owned by task 11a (plan §6)
    Vec::new()
}
