//! The live state as the `/metrics` input (`TM10b`, lane A): the per-model
//! totals that outlive an engine's respawn, and - in the TM10b-2 run - the
//! snapshot of the live state and its corpus-shaped JSON that
//! [`MetricsInput::from_json`](crate::telemetry::assemble) parses.
//!
//! Python: basalt @ 0db0a4faa `serve/service.py` 1196-1263 (`Service.metrics`,
//! `prom_snapshot`), `serve/totals.py` (the per-model totals file).

use std::path::PathBuf;

/// The per-model totals accumulator (`TM10b` G4 + G6): one totals book per
/// model, kept across its engine's respawns (corpus case 30), written to the
/// model's own totals file, with the best whole requests recorded against the
/// engine generation they ran on. Cheap to clone; every clone is the same
/// registry.
///
/// STUB in the hooks commit: it keeps nothing yet. The TM10b-2 run fills it
/// (the feed from a finished request, the books, the file, the best records).
#[derive(Debug, Clone, Default)]
pub struct TotalsRegistry {
    _private: (),
}

impl TotalsRegistry {
    /// The registry for the configured models. `path` is the totals file as
    /// `totals::totals_path_of` resolves it (`None`: no file, the books live
    /// in memory only); each model's file is `totals::totals_path_for_model`
    /// of it. `models` are the configured model names, in config order.
    #[must_use]
    pub fn spawn(path: Option<PathBuf>, models: &[String]) -> Self {
        let _ = (path, models);
        Self::default()
    }
}
