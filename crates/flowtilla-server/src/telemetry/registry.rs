//! Counters, gauges and histograms.

use std::collections::BTreeMap;

/// The time-to-first-token bucket bounds, verbatim from the reference
/// (basalt @ 0db0a4faa serve/prometheus.py 12-14).
pub const TTFT_BUCKETS: [f64; 12] = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0];

/// The end-to-end latency bucket bounds, verbatim from the reference
/// (basalt @ 0db0a4faa serve/prometheus.py 12-14).
pub const E2E_BUCKETS: [f64; 11] = [0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0];

/// The time-per-output-token bucket bounds, verbatim from the reference
/// (basalt @ 0db0a4faa serve/prometheus.py 12-14).
pub const TPOT_BUCKETS: [f64; 9] = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0];

/// The label pairs a generic counter or gauge is keyed by, sorted before the
/// key is built so the same pair set always lands on the same key.
pub type Labels = Vec<(String, String)>;

/// The two draft counters of one speculative-decoding request, each optional
/// on its own (basalt @ 0db0a4faa serve/prometheus.py 54 spells the pair).
/// They travel together because [`PromStats::record`] takes them as one
/// argument: the crate's clippy runs pedantic with `-D warnings`, and
/// `too_many_arguments` counts `self`, so a seven-argument method would need
/// a suppression the repo's lint gate does not carry an entry for.
#[derive(Clone, Copy)]
pub struct Drafts {
    pub offered: Option<u64>,
    pub accepted: Option<u64>,
}

/// One cumulative histogram with fixed upper bounds
/// (basalt @ 0db0a4faa serve/prometheus.py 18-38): `counts` holds one slot
/// per bound plus the +Inf slot, each slot counting the observed values at or
/// below that bound; non-finite and negative values are skipped entirely.
pub struct Histogram {
    buckets: &'static [f64],
    counts: Vec<u64>,
    sum: f64,
    count: u64,
}

impl Histogram {
    /// A histogram over the given bounds: one count slot per bound plus the
    /// +Inf slot (basalt @ 0db0a4faa serve/prometheus.py 21-25).
    #[must_use]
    pub fn new(buckets: &'static [f64]) -> Self {
        Self {
            buckets,
            counts: vec![0; buckets.len() + 1],
            sum: 0.0,
            count: 0,
        }
    }

    /// One observation (basalt @ 0db0a4faa serve/prometheus.py 27-35): a
    /// non-finite or negative value is skipped; every other value joins the
    /// sum, the count, every bucket bound at or above it, and the +Inf slot.
    pub fn observe(&mut self, value: f64) {
        if !value.is_finite() || value < 0.0 {
            return;
        }
        self.sum += value;
        self.count += 1;
        for (i, bound) in self.buckets.iter().enumerate() {
            if value <= *bound {
                self.counts[i] += 1;
            }
        }
        let last = self.counts.len() - 1;
        self.counts[last] += 1;
    }

    /// The plain snapshot: buckets, counts, sum and count
    /// (basalt @ 0db0a4faa serve/prometheus.py 37-38).
    #[must_use]
    pub fn snapshot(&self) -> HistogramSnapshot {
        HistogramSnapshot {
            buckets: self.buckets.to_vec(),
            counts: self.counts.clone(),
            sum: self.sum,
            count: self.count,
        }
    }
}

/// The plain result of [`Histogram::snapshot`].
pub struct HistogramSnapshot {
    pub buckets: Vec<f64>,
    pub counts: Vec<u64>,
    pub sum: f64,
    pub count: u64,
}

/// The plain result of [`PromStats::snapshot`]
/// (basalt @ 0db0a4faa serve/prometheus.py 68-76): the three histograms, the
/// finished map in first-seen order and the two draft counters.
pub struct PromSnapshot {
    pub ttft: HistogramSnapshot,
    pub e2e: HistogramSnapshot,
    pub tpot: HistogramSnapshot,
    pub finished: Vec<(String, u64)>,
    pub drafts_offered: u64,
    pub drafts_accepted: u64,
}

/// One model's stats inside a [`RegistrySnapshot`], in the order the model
/// was first seen.
pub struct ModelSnapshot {
    pub model: String,
    pub stats: PromSnapshot,
}

/// One generic counter inside a [`RegistrySnapshot`].
pub struct CounterSnapshot {
    pub name: String,
    pub labels: Labels,
    pub value: u64,
}

/// One generic gauge inside a [`RegistrySnapshot`].
pub struct GaugeSnapshot {
    pub name: String,
    pub labels: Labels,
    pub value: f64,
}

/// The plain result of [`Registry::snapshot`]: the per-model stats in
/// first-seen order, then the generic counters and gauges in key order.
pub struct RegistrySnapshot {
    pub models: Vec<ModelSnapshot>,
    pub counters: Vec<CounterSnapshot>,
    pub gauges: Vec<GaugeSnapshot>,
}

/// One model's cumulative counters and latency histograms
/// (basalt @ 0db0a4faa serve/prometheus.py 41-76).
pub struct PromStats {
    ttft: Histogram,
    e2e: Histogram,
    tpot: Histogram,
    finished: Vec<(String, u64)>,
    drafts_offered: u64,
    drafts_accepted: u64,
}

impl PromStats {
    /// The empty stats (basalt @ 0db0a4faa serve/prometheus.py 44-50).
    #[must_use]
    pub fn new() -> Self {
        Self {
            ttft: Histogram::new(&TTFT_BUCKETS),
            e2e: Histogram::new(&E2E_BUCKETS),
            tpot: Histogram::new(&TPOT_BUCKETS),
            finished: Vec::new(),
            drafts_offered: 0,
            drafts_accepted: 0,
        }
    }

    /// One finished request (basalt @ 0db0a4faa serve/prometheus.py 52-66):
    /// an empty `finish` counts as "unknown"; the tpot histogram observes
    /// `(decode_ms / 1000) / output_tokens` only when `output_tokens > 0` and
    /// `decode_ms > 0`; a `None` or zero draft counter skips. `output_tokens`
    /// is a `u32` so the tpot division converts with `f64::from`, exact for
    /// every value one request can produce. The two draft counters
    /// accumulate with saturation, so the value differs from the reference's
    /// only past `u64::MAX`, where Python's `int` keeps counting
    /// (basalt @ 0db0a4faa serve/prometheus.py 63-66).
    pub fn record(
        &mut self,
        finish: &str,
        ttft_s: Option<f64>,
        duration_s: Option<f64>,
        decode_ms: Option<f64>,
        output_tokens: u32,
        drafts: Drafts,
    ) {
        let Drafts {
            offered: drafts_offered,
            accepted: drafts_accepted,
        } = drafts;
        let reason = if finish.is_empty() { "unknown" } else { finish };
        match self.finished.iter_mut().find(|(key, _)| key == reason) {
            Some((_, count)) => *count += 1,
            None => self.finished.push((reason.to_owned(), 1)),
        }
        if let Some(value) = ttft_s {
            self.ttft.observe(value);
        }
        if let Some(value) = duration_s {
            self.e2e.observe(value);
        }
        if output_tokens > 0 {
            if let Some(ms) = decode_ms {
                if ms > 0.0 {
                    self.tpot.observe(ms / 1000.0 / f64::from(output_tokens));
                }
            }
        }
        if let Some(offered) = drafts_offered.filter(|value| *value > 0) {
            self.drafts_offered = self.drafts_offered.saturating_add(offered);
        }
        if let Some(accepted) = drafts_accepted.filter(|value| *value > 0) {
            self.drafts_accepted = self.drafts_accepted.saturating_add(accepted);
        }
    }

    /// The plain snapshot (basalt @ 0db0a4faa serve/prometheus.py 68-76).
    #[must_use]
    pub fn snapshot(&self) -> PromSnapshot {
        PromSnapshot {
            ttft: self.ttft.snapshot(),
            e2e: self.e2e.snapshot(),
            tpot: self.tpot.snapshot(),
            finished: self.finished.clone(),
            drafts_offered: self.drafts_offered,
            drafts_accepted: self.drafts_accepted,
        }
    }
}

impl Default for PromStats {
    fn default() -> Self {
        Self::new()
    }
}

/// The registry the hub task owns: one [`PromStats`] per model in first-seen
/// order, plus the generic counters and gauges later families key by
/// (family name, sorted label pairs).
pub struct Registry {
    models: Vec<(String, PromStats)>,
    counters: BTreeMap<(String, Labels), u64>,
    gauges: BTreeMap<(String, Labels), f64>,
}

impl Registry {
    /// The empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            models: Vec::new(),
            counters: BTreeMap::new(),
            gauges: BTreeMap::new(),
        }
    }

    /// The model's stats, created on first sight (first-seen order kept).
    pub fn model(&mut self, name: &str) -> &mut PromStats {
        let index = if let Some(index) = self.models.iter().position(|(model, _)| model == name) {
            index
        } else {
            self.models.push((name.to_owned(), PromStats::new()));
            self.models.len() - 1
        };
        &mut self.models[index].1
    }

    /// Sets one generic gauge: the last value wins, keyed by the family name
    /// and the sorted label pairs.
    pub fn record_gauge(&mut self, name: &str, labels: Labels, value: f64) {
        let mut sorted = labels;
        sorted.sort();
        self.gauges.insert((name.to_owned(), sorted), value);
    }

    /// Adds one generic counter: keyed by the family name and the sorted
    /// label pairs, accumulated with saturation. Python ints do not overflow,
    /// and a panic inside `handle` would kill the hub thread, after which
    /// every send drops.
    pub fn record_counter(&mut self, name: &str, labels: Labels, by: u64) {
        let mut sorted = labels;
        sorted.sort();
        let entry = self.counters.entry((name.to_owned(), sorted)).or_insert(0);
        *entry = entry.saturating_add(by);
    }

    /// The plain snapshot: the models in first-seen order, then the generic
    /// counters and gauges in key order.
    #[must_use]
    pub fn snapshot(&self) -> RegistrySnapshot {
        RegistrySnapshot {
            models: self
                .models
                .iter()
                .map(|(model, stats)| ModelSnapshot {
                    model: model.clone(),
                    stats: stats.snapshot(),
                })
                .collect(),
            counters: self
                .counters
                .iter()
                .map(|((name, labels), value)| CounterSnapshot {
                    name: name.clone(),
                    labels: labels.clone(),
                    value: *value,
                })
                .collect(),
            gauges: self
                .gauges
                .iter()
                .map(|((name, labels), value)| GaugeSnapshot {
                    name: name.clone(),
                    labels: labels.clone(),
                    value: *value,
                })
                .collect(),
        }
    }
}

impl Default for Registry {
    fn default() -> Self {
        Self::new()
    }
}
