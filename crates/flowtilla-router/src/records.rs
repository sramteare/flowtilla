//! Per-request records: the finished request's summary the route reports with
//! `RequestEnded`; the router stores it in its model's history and never reads
//! it (lane F, TM8).

/// One finished request's report: the engine figures of the request the route
/// ended, carried to the router on `Event::RequestEnded` and stored on the
/// model's history record without the router reading any of it. The keys are
/// the history row's (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RequestSummary {
    /// The endpoint the request ran on; feeds the row's `path` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub path: String,
    /// The slot the request landed on; feeds the row's `slot` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub slot: Option<u32>,
    /// When the request started, in unix seconds; feeds the row's `time` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub started_unix_s: f64,
    /// How long the request took, in seconds; feeds the row's `duration_s` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub duration_s: f64,
    /// The API's finish string, stored as given; feeds the row's `finish` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub finish: String,
    /// The prompt's token count; feeds the row's `prompt_tokens` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub prompt_tokens: u32,
    /// The prefix tokens the cache reused; feeds the row's `reused` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub reused: Option<u32>,
    /// The tokens the engine output; feeds the row's `output_tokens` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub output_tokens: u32,
    /// The prompt phase's milliseconds, where the engine reports them; feeds
    /// the row's `prompt_ms` key (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub prompt_ms: Option<f64>,
    /// The decode phase's milliseconds, where the engine reports them; feeds
    /// the row's `decode_tok_s` figure (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub decode_ms: Option<f64>,
    /// The tokens the engine counts as generated; feeds the row's
    /// `decode_tok_s` figure (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub generated: Option<u32>,
    /// The time to the first token, in seconds; feeds the row's `ttft_s` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub ttft_s: Option<f64>,
    /// The speculative drafts the engine offered; feeds the row's
    /// `drafts_offered` key (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub drafts_offered: Option<u64>,
    /// The speculative drafts the engine accepted; feeds the row's
    /// `drafts_accepted` key (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub drafts_accepted: Option<u64>,
    /// The cache's hit rate over the window; feeds the row's `hit_rate` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub hit_rate: Option<f64>,
    /// The `PCIe` share of the window; feeds the row's `pcie_share` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub pcie_share: Option<f64>,
    /// The SSD share of the window; feeds the row's `ssd_share` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub ssd_share: Option<f64>,
    /// The window's mean draft length; feeds the row's `draft_len` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub draft_len: Option<f64>,
}
