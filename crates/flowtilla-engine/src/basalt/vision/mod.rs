//! The Basalt adapter's media pipeline (`MV1b`, plan §2 "Image sources" and
//! §3 slice 2): reading a request's image or video sources under the
//! per-request policy.
//!
//! Slice 2 is the policy read alone - [`sources::load_image`], the caps, the
//! DNS pinning and the refusal texts of `serve/engine/image_source.py`.
//! Normalize, the cache, the scratch dir, the video rows and the ENC
//! orchestration (plan §3 slices 3-5) are not here yet.

pub mod sources;
