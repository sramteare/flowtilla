//! The live state as the `/metrics` input (`TM10b`, lane A): the per-model
//! totals that outlive an engine's respawn, the snapshot of the live state
//! [`live_snapshot`] reads, and its corpus-shaped JSON [`metrics_input_json`]
//! writes for [`MetricsInput::from_json`](crate::telemetry::assemble) to parse.
//!
//! Python: basalt @ 0db0a4faa `serve/service.py` 1196-1263 (`Service.metrics`,
//! `prom_snapshot`), 1038-1041 (`telemetry_extra`), `serve/router.py` 784-817
//! (`swap_status`, `Router.metrics`), `serve/server.py` 781-801 (the totals
//! start-up), `serve/totals.py` (the per-model totals file).
//!
//! STUBS in the `TM10b-2a` hooks commit: every signature here is final; the
//! bodies answer empty values until the `TM10b-2a` run fills them.

use flowtilla_router::api::{ModelId, RouterHandle, StartupView};
use serde_json::Value;
use tokio::sync::watch;

use crate::facts::EngineFacts;
use crate::telemetry::hw::Extra;
use crate::telemetry::totals::{CliPrices, RequestAdds, TotalsHandle};
use crate::telemetry::TelemetryHandle;

/// What [`live_snapshot`] and [`telemetry_extra`] read, borrowed from the
/// server's shared state for one read. The figures of the running requests
/// come through `router`'s `Views::Slots` (each `SlotTarget::live`, the
/// `TurnFigures` of `TG1b-2`'s frozen surface), the engines' own figures
/// through `router.engine(replica)` (`engine_view_op`, `metrics_op`,
/// `slot_table_op`), the router's own through `Views::Telemetry` and
/// `Views::History`.
pub struct LiveHandles<'a> {
    /// The router: views and each replica's engine.
    pub router: &'a RouterHandle,
    /// The configured models, in config order, with their names.
    pub models: &'a [(ModelId, String)],
    /// The engines' configured facts (context, vision, video).
    pub facts: &'a EngineFacts,
    /// The router's start time, seconds since the epoch (`Router.created`).
    pub created: u64,
    /// The start-up registry's view, when the server runs one.
    pub startup: Option<&'a watch::Receiver<StartupView>>,
    /// The per-model totals.
    pub totals: &'a TotalsRegistry,
    /// The telemetry hub's handle: its latest snapshot (hardware read once per
    /// scrape by the sampler, never by this read) and the Prometheus registry.
    pub telemetry: Option<&'a TelemetryHandle>,
}

/// One read of the live state: owned, typed, taken at one moment.
///
/// STUB: holds nothing until the `TM10b-2a` run.
#[derive(Debug, Default)]
pub struct LiveSnapshot {
    _private: (),
}

/// Read the live state once. Every engine read is bounded; a read that runs
/// out answers that figure's empty value, never a hang.
///
/// STUB: answers an empty snapshot.
pub async fn live_snapshot(handles: &LiveHandles<'_>) -> LiveSnapshot {
    // The stub's one await keeps the final `async` signature (the body reads
    // the router's views and engines with awaits).
    std::future::ready(()).await;
    let _ = handles;
    LiveSnapshot::default()
}

/// The snapshot as the corpus `input` (`{now, services, router}`), with the
/// non-finite floats JSON cannot hold as `(RFC 6901 pointer, value)` pairs and
/// `null` at those places: what `MetricsInput::from_json` takes. Pure.
///
/// STUB: answers an empty object and no floats.
#[must_use]
pub fn metrics_input_json(snapshot: &LiveSnapshot) -> (Value, Vec<(String, f64)>) {
    let _ = snapshot;
    (Value::Object(serde_json::Map::new()), Vec::new())
}

/// The shown model's speeds for the hardware sampler (Python's
/// `telemetry_extra`: `tok_s`, `prefill_tok_s_mean`, the slot rows' `tok_s`).
/// Bounded like [`live_snapshot`]; it runs every sampler period.
///
/// STUB: answers no speeds.
pub async fn telemetry_extra(handles: &LiveHandles<'_>, model: &str) -> Extra {
    std::future::ready(()).await;
    let _ = (handles, model);
    Extra::default()
}

/// What the totals start-up reads (basalt @ 0db0a4faa `serve/server.py`
/// 781-801): the `--totals-file` given, the config file's path, the configured
/// model names in config order, whether the server runs more than one model
/// (`multi`: then each model gets its own file), `--totals-reset`, the pricing
/// flags given on the command line and the start time.
pub struct TotalsSetup<'a> {
    /// `--totals-file`, as given.
    pub given: Option<&'a str>,
    /// The config file's path.
    pub config: Option<&'a str>,
    /// The configured model names, in config order.
    pub models: &'a [String],
    /// More than one model: each model's totals go to its own file.
    pub multi: bool,
    /// `--totals-reset`: each file is reset (its previous content saved apart).
    pub reset: bool,
    /// The pricing flags the command line gave.
    pub prices: CliPrices,
    /// The start time, seconds since the epoch.
    pub now: i64,
}

/// What the totals start-up answers: the registry, the models it refused
/// (their index in config order and the reason - Python's `refuse(i, why)`, a
/// start-up refusal of that model alone) and the lines it printed (the
/// `--totals-reset` notes).
///
/// The caller logs each note as the `totals` tag's line and refuses each model
/// through the start-up registry exactly as Python's `refuse` does
/// (`registry.failed(index, why)`, basalt @ 0db0a4faa `serve/server.py`
/// 838-841): `flowtilla_router::api::RegistryCtl::failed(index, why)`, with the
/// index in config order.
pub struct TotalsStart {
    /// The registry.
    pub registry: TotalsRegistry,
    /// The refused models: `(index, reason)`.
    pub refusals: Vec<(usize, String)>,
    /// The start-up lines to log (`reset <model>, previous saved to <path>`).
    pub notes: Vec<String>,
}

/// The per-model totals accumulator (`TM10b` G4 + G6): one totals book per
/// model, kept across its engine's respawns (corpus case 30), written to the
/// model's own totals file, with the best whole requests recorded against the
/// engine generation they ran on. Cheap to clone; every clone is the same
/// registry.
///
/// STUB: it keeps nothing until the `TM10b-2a` run fills it.
#[derive(Debug, Clone, Default)]
pub struct TotalsRegistry {
    _private: (),
}

impl TotalsRegistry {
    /// The totals start-up (basalt @ 0db0a4faa `serve/server.py` 781-801).
    ///
    /// STUB: an empty registry, no refusal, no note.
    #[must_use]
    pub fn spawn(setup: &TotalsSetup<'_>) -> TotalsStart {
        let _ = setup;
        TotalsStart {
            registry: Self::default(),
            refusals: Vec::new(),
            notes: Vec::new(),
        }
    }

    /// One finished request's counters for `model` (basalt @ 0db0a4faa
    /// `serve/service.py` 2303-2309 and 2582-2588): the feed the route calls
    /// once per finished request - wherever it reports the request's end to the
    /// core with a TM8 `RequestSummary` (Python accounts every request that
    /// reached its run, whatever its finish, in the same block that appends the
    /// history row the summary feeds). Never blocks the route.
    ///
    /// The `RequestAdds` from the summary (`flowtilla_router::records::RequestSummary`),
    /// key by key as Python adds them (`account.totals[key] += add`):
    /// - `prompt` = `summary.prompt_tokens` (Python's `seen`,
    ///   `prompt_tokens_seen(len(ids), last)`, the row's `prompt_tokens`), a JSON int;
    /// - `reused` = `summary.reused`, or 0 when `None` (`last.get("reused") or 0`), a JSON int;
    /// - `written` = `summary.output_tokens` (Python's `n`, the row's `output_tokens`), a JSON int;
    /// - `prompt_ms` = `summary.prompt_ms`, or 0.0 when `None` (`last.get("prompt_ms") or 0.0`), a JSON float;
    /// - `decode_ms` = `summary.decode_ms`, or 0.0 when `None` (`last.get("decode_ms") or 0.0`), a JSON float.
    ///
    /// `requests` (Python's `requests_done += 1`) is counted here, not passed in.
    ///
    /// STUB: drops the counters.
    pub fn add_request(&self, model: &str, adds: RequestAdds) {
        let _ = (model, adds);
    }

    /// One model's totals owner, for the routes that act on one service's
    /// books: `/api/pricing` and `/api/totals-reset` take the SHOWN model's
    /// (`shown = router.shown()`, basalt @ 0db0a4faa serve/handler.py 705-744,
    /// then `set_prices` / the reset on that service alone). The registry
    /// keeps one [`TotalsHandle`] per configured model - the single owner of
    /// that model's books and file, never a second one - and this answers a
    /// clone of it. `None` for a name the registry does not hold.
    ///
    /// STUB: answers `None`.
    #[must_use]
    pub fn handle(&self, model: &str) -> Option<TotalsHandle> {
        let _ = model;
        None
    }
}
