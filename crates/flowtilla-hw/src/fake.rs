//! `FakeHardware`: scripted readings and injected failures for tests
//! (`docs/plan.md` §3, task 3).
//!
//! Every reading has a setter, every method counts its calls, and each method
//! has a one-shot failure: the next call fails once, then the script answers
//! again. Deterministic - no clock, no randomness - so a test drives it exactly.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::hardware::{CardReading, Hardware, HwError, PidIdentity};

/// How many times each [`FakeHardware`] method was called, failed calls
/// included.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallCounts {
    /// Calls to [`Hardware::card_count`].
    pub card_count: u64,
    /// Calls to [`Hardware::cards`].
    pub cards: u64,
    /// Calls to [`Hardware::available_ram_mib`].
    pub available_ram_mib: u64,
    /// Calls to [`Hardware::pid_memory_mib`].
    pub pid_memory_mib: u64,
    /// Calls to [`Hardware::pid_identity`].
    pub pid_identity: u64,
}

/// A [`Hardware`] that answers with whatever was scripted into it and counts
/// every call.
pub struct FakeHardware {
    card_count: u32,
    cards: Vec<CardReading>,
    available_ram_mib: u64,
    pid_memory: BTreeMap<u32, u64>,
    pid_identity: BTreeMap<u32, u64>,
    fail_card_count: AtomicBool,
    fail_cards: AtomicBool,
    fail_available_ram_mib: AtomicBool,
    fail_pid_memory_mib: AtomicBool,
    fail_pid_identity: AtomicBool,
    card_count_calls: AtomicU64,
    cards_calls: AtomicU64,
    available_ram_mib_calls: AtomicU64,
    pid_memory_mib_calls: AtomicU64,
    pid_identity_calls: AtomicU64,
}

impl Default for FakeHardware {
    fn default() -> Self {
        Self::new()
    }
}

impl FakeHardware {
    /// The empty machine: no cards, no RAM, no pids, nothing failing.
    #[must_use]
    pub fn new() -> Self {
        Self {
            card_count: 0,
            cards: Vec::new(),
            available_ram_mib: 0,
            pid_memory: BTreeMap::new(),
            pid_identity: BTreeMap::new(),
            fail_card_count: AtomicBool::new(false),
            fail_cards: AtomicBool::new(false),
            fail_available_ram_mib: AtomicBool::new(false),
            fail_pid_memory_mib: AtomicBool::new(false),
            fail_pid_identity: AtomicBool::new(false),
            card_count_calls: AtomicU64::new(0),
            cards_calls: AtomicU64::new(0),
            available_ram_mib_calls: AtomicU64::new(0),
            pid_memory_mib_calls: AtomicU64::new(0),
            pid_identity_calls: AtomicU64::new(0),
        }
    }

    /// Script the card count.
    pub fn set_card_count(&mut self, count: u32) {
        self.card_count = count;
    }

    /// Script the cards.
    pub fn set_cards(&mut self, cards: Vec<CardReading>) {
        self.cards = cards;
    }

    /// Script the available RAM in MiB.
    pub fn set_available_ram_mib(&mut self, mib: u64) {
        self.available_ram_mib = mib;
    }

    /// Script the RAM process `pid` holds, in MiB.
    pub fn set_pid_memory_mib(&mut self, pid: u32, mib: u64) {
        self.pid_memory.insert(pid, mib);
    }

    /// Script the start time (clock ticks) of process `pid`.
    pub fn set_pid_identity(&mut self, pid: u32, start_time_ticks: u64) {
        self.pid_identity.insert(pid, start_time_ticks);
    }

    /// Forget process `pid`: both of its pid readings answer `None`, as for a
    /// process that exited.
    pub fn remove_pid(&mut self, pid: u32) {
        self.pid_memory.remove(&pid);
        self.pid_identity.remove(&pid);
    }

    /// Fail the next [`Hardware::card_count`] call once.
    pub fn fail_next_card_count(&mut self) {
        self.fail_card_count.store(true, Ordering::SeqCst);
    }

    /// Fail the next [`Hardware::cards`] call once.
    pub fn fail_next_cards(&mut self) {
        self.fail_cards.store(true, Ordering::SeqCst);
    }

    /// Fail the next [`Hardware::available_ram_mib`] call once.
    pub fn fail_next_available_ram_mib(&mut self) {
        self.fail_available_ram_mib.store(true, Ordering::SeqCst);
    }

    /// Fail the next [`Hardware::pid_memory_mib`] call once.
    pub fn fail_next_pid_memory_mib(&mut self) {
        self.fail_pid_memory_mib.store(true, Ordering::SeqCst);
    }

    /// Fail the next [`Hardware::pid_identity`] call once.
    pub fn fail_next_pid_identity(&mut self) {
        self.fail_pid_identity.store(true, Ordering::SeqCst);
    }

    /// How many times each method was called, failed calls included.
    #[must_use]
    pub fn counts(&self) -> CallCounts {
        CallCounts {
            card_count: self.card_count_calls.load(Ordering::SeqCst),
            cards: self.cards_calls.load(Ordering::SeqCst),
            available_ram_mib: self.available_ram_mib_calls.load(Ordering::SeqCst),
            pid_memory_mib: self.pid_memory_mib_calls.load(Ordering::SeqCst),
            pid_identity: self.pid_identity_calls.load(Ordering::SeqCst),
        }
    }
}

impl Hardware for FakeHardware {
    fn card_count(&self) -> Result<u32, HwError> {
        self.card_count_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_card_count.swap(false, Ordering::SeqCst) {
            return Err(HwError::Failed("card_count".to_owned()));
        }
        Ok(self.card_count)
    }

    fn cards(&self) -> Result<Vec<CardReading>, HwError> {
        self.cards_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_cards.swap(false, Ordering::SeqCst) {
            return Err(HwError::Failed("cards".to_owned()));
        }
        Ok(self.cards.clone())
    }

    fn available_ram_mib(&self) -> Result<u64, HwError> {
        self.available_ram_mib_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_available_ram_mib.swap(false, Ordering::SeqCst) {
            return Err(HwError::Failed("available_ram_mib".to_owned()));
        }
        Ok(self.available_ram_mib)
    }

    fn pid_memory_mib(&self, pid: u32) -> Result<Option<u64>, HwError> {
        self.pid_memory_mib_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_pid_memory_mib.swap(false, Ordering::SeqCst) {
            return Err(HwError::Failed("pid_memory_mib".to_owned()));
        }
        Ok(self.pid_memory.get(&pid).copied())
    }

    fn pid_identity(&self, pid: u32) -> Result<Option<PidIdentity>, HwError> {
        self.pid_identity_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_pid_identity.swap(false, Ordering::SeqCst) {
            return Err(HwError::Failed("pid_identity".to_owned()));
        }
        Ok(self
            .pid_identity
            .get(&pid)
            .map(|&start_time_ticks| PidIdentity { pid, start_time_ticks }))
    }
}
