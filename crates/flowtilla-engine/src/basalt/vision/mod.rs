//! The Basalt adapter's media pipeline (`MV1b`, plan §2 "Image sources" and
//! §3 slices 2-4): reading a request's image or video sources under the
//! per-request policy, normalizing them, and the encoded-answer cache with
//! its scratch directory.
//!
//! Slice 2 is the policy read alone - [`sources::load_image`], the caps, the
//! DNS pinning and the refusal texts of `serve/engine/image_source.py`.
//! Slice 3 adds [`cache`] (the `EngineVision` cache: LRU, pins, verified
//! reads, the raw-key fast path, the combined file) and [`workdir`] (the
//! scratch directory); the normalize itself lives in `flowtilla-models`'
//! `vision` module (pure, no tokio). Slice 4 adds [`video`] (the read, the
//! ENCV words, the reply parse, the budget resolution).
//!
//! The ENC/ENCV orchestration over the engine pipe (plan §3 slice 5) is not
//! here yet: [`cache::Encoder`] is the seam it implements, and the cache's
//! `prepare` / `encode_images_with` / `encode_media_with` are what it drives.

pub mod cache;
pub mod sources;
pub mod video;
pub mod workdir;
