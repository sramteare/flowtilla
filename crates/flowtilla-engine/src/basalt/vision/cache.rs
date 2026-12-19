//! The encoded-image/video cache and its scratch lifecycle
//! (`MV1b` slice 3, plan §2 "Cache"): `serve/engine/vision.py`'s `Vision`
//! cache half as the engine's dynamic path uses it - the `EngineVision`
//! semantics (645-738): one `ENC` line for every uncached image, the LRU with
//! pins, the verified single-read provenance, the raw-key fast path, the
//! combined per-request file and the request budgets.
//!
//! # The seam for slices 5 and 6
//!
//! The engine pipe stays out of this module. The cache is synchronous (the
//! Python's is); slice 5 drives it from a `spawn_blocking` task (the
//! `session_run_steps.rs:282-294` precedent) with an [`Encoder`] that bridges
//! the engine pipe through a blocking rendezvous:
//!
//! 1. slice 5/6 reads the request's sources (`sources::load_image`, async),
//! 2. [`VisionCache::prepare`] normalizes and books the raw keys (sync),
//! 3. the request holds its read bytes against the waiting pool
//!    ([`VisionCache::hold_waiting`], `service.py` 1552-1559) - the guard
//!    releases in the `finally` (a `Drop`, panics included),
//! 4. [`VisionCache::encode_images_with`] / [`VisionCache::encode_media_with`]
//!    plan the misses, hand the scratch jobs to the [`Encoder`] (one `ENC`
//!    line for all image misses; one `ENCV` per video), publish the answers
//!    whole, and release the pins,
//! 5. the returned `req-*.sve` path goes into `SessionSpec::embeddings`
//!    (slice 6); the request teardown unlinks it through
//!    [`workdir::unlink_quietly`] (the Python's `run()` `finally` and the
//!    prepare-exception unlink, `service.py` 1489-1494).
//!
//! The [`Encoder`] implementation must not call back into the cache: the
//! state lock is held across the encode call, as the Python's is
//! (`vision.py` 705-737).
//!
//! `rust_differs`: the sidecar's `_encode_one` (512-546) is not ported - the
//! dynamic path (`EngineVision._encode_pinned`) is what flowtilla serves
//! (`LC5c`). The sidecar path re-normalizes on a tampered raw-key hit; the
//! dynamic path encodes the bytes the request brought under the normalized
//! key (`vision.py` 704-710, 725-726) - ported as written.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
#[allow(clippy::disallowed_types)] // tools/lint-allows.toml: the cache is shared state, not router state
use std::sync::{Arc, Mutex, MutexGuard};

use sha2::{Digest, Sha256};

use flowtilla_models::vision::{self, NormalizeError};

use super::sources::IMAGE_REQUEST_BYTES;
use super::video::{video_key, video_rows, VideoOptions, VideoRows};
use super::workdir::{self, VisionDir};

/// `vision.py` 27: `VISION_CACHE_BYTES = 1 << 30` - room for about 64 images.
pub const VISION_CACHE_BYTES: u64 = 1 << 30;
/// `vision.py` 30: `IMAGE_WAITING_BYTES = 2 << 30` - all requests' read images
/// waiting for their turn to encode. The accounting that spends it is the
/// service's (`service.py` 1554-1559, `images_waiting`); slice 6 raises the
/// 409 with [`IMAGE_WAITING_REFUSAL`].
pub const IMAGE_WAITING_BYTES: u64 = 2 << 30;
/// The `ModelBusy` text of `service.py` 1558 (a 409; slice 6's shape).
pub const IMAGE_WAITING_REFUSAL: &str = "too many images are waiting to be encoded; try again shortly";
/// `vision.py` 331: the raw-key map's bound (FIFO beyond it).
pub const RAW_KEYS_MAX: usize = 256;

/// What the engine's answer means for the request (`process.py` 930-960's two
/// error shapes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodeFailure {
    /// The engine answered `ENC ERR <why>`: the client text is
    /// "the {image|video} could not be read: {why}" (`process.py` 956; an
    /// empty why reads "the engine refused it").
    Refused(String),
    /// The engine died or stayed silent (`process.py`'s `EngineDied`): slice
    /// 5 retires the engine and answers 503; the cache carries the text only.
    Died(String),
}

/// The encode step, as slice 5 implements it over the engine pipe.
pub trait Encoder {
    /// Every uncached image in one call (`vision.py` 687: "so it borrows its
    /// slots once"): one reply line per job, in order. The lines are what
    /// `process.py` 954 returns - `line[4:]`, the `ENC ` prefix stripped:
    /// `OK <n> <nx> <ny> <ms>` or `ERR <why>` (the latter as
    /// [`EncodeFailure::Refused`]).
    ///
    /// # Errors
    /// [`EncodeFailure`] as the engine's answer says.
    fn encode_images(&mut self, jobs: &[(PathBuf, PathBuf)]) -> Result<Vec<String>, EncodeFailure>;

    /// One video's ENCV round trip: its `OK <groups> <nx> <ny> <ms> <times>`
    /// or `ERR <why>` line, stripped the same way.
    ///
    /// # Errors
    /// [`EncodeFailure`] as the engine's answer says.
    fn encode_video(&mut self, video: &Path, part: &Path, words: &str) -> Result<String, EncodeFailure>;
}

/// What [`VisionCache`] refuses: the Python's error shapes of the encode path.
#[derive(Debug)]
pub enum CacheError {
    /// A bare `ValueError`: the client text (a normalize refusal, an `ENC ERR`
    /// answer, the request's image budget).
    Refused(String),
    /// The engine died mid-encode (`process.py`'s `EngineDied`) or answered a
    /// malformed line: slice 5 retires and answers 503 (or 500 for a
    /// malformed answer - the text carries the diagnosis).
    Died(String),
    /// The `ModelBusy` of `service.py` 1558: the waiting-to-encode pool is
    /// full - a 409 in slice 6's shape, with the Python's text
    /// ([`IMAGE_WAITING_REFUSAL`]).
    ModelBusy(String),
    /// An `OSError` from the scratch dir: the Python propagates it and the
    /// request fails as a server error.
    Io(std::io::Error),
}

impl std::fmt::Display for CacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused(text) | Self::Died(text) | Self::ModelBusy(text) => f.write_str(text),
            Self::Io(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for CacheError {}

impl From<NormalizeError> for CacheError {
    fn from(error: NormalizeError) -> Self {
        Self::Refused(error.message)
    }
}

impl From<std::io::Error> for CacheError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// One published answer (`vision.py` 198, 575): the file, the image tokens,
/// the bytes, the publish digest.
#[derive(Debug, Clone)]
struct Entry {
    path: PathBuf,
    tokens: usize,
    bytes: usize,
    digest: String,
}

/// The cache state, under one lock as the Python's is (`vision.py` 197-202).
#[derive(Default)]
struct State {
    /// The LRU: oldest first. `_pin` moves a key to the end, a publish pushes
    /// at the end, eviction takes from the front (`vision.py` 507, 575,
    /// 610-617).
    entries: VecDeque<(String, Entry)>,
    cache_bytes: u64,
    /// Image -> requests using it (`vision.py` 200).
    pinned: HashMap<String, usize>,
    /// A cached video's rows, beside its cache entry (`vision.py` 201).
    videos: HashMap<String, VideoRows>,
    /// Raw image sha256 -> normalized cache key (`vision.py` 202), FIFO
    /// beyond [`RAW_KEYS_MAX`].
    raw_keys: Vec<(String, String)>,
}

/// One job of [`VisionCache::encode_media_with`]: the kind, the bytes
/// (`prepare`'s output for an image, the raw video bytes for a video), and -
/// for a video - the sampling asked for (`vision.py` 424-427's
/// `(kind, data, opts)`).
#[derive(Debug, Clone, PartialEq)]
pub enum MediaJob<'a> {
    /// An image: the options are always `None` (`service.py` 1577).
    Image(&'a [u8]),
    /// A video with its options.
    Video(&'a [u8], VideoOptions),
}

/// What one job came back as (`service.py` 1529's split: an image's token
/// count, a video's rows).
#[derive(Debug, Clone, PartialEq)]
pub enum MediaResult {
    /// An image's token count.
    Image(usize),
    /// A video's rows.
    Video(VideoRows),
}

/// The resident encoder's cache: the work directory, the LRU, the pins and
/// the budgets (`vision.py` 645-738's `EngineVision`).
#[allow(clippy::disallowed_types)] // tools/lint-allows.toml: the cache is shared state, not router state
pub struct VisionCache {
    dir: VisionDir,
    /// [`VISION_CACHE_BYTES`], as a field: the Python's tests patch the module
    /// constant (`test_vision_cache.py` 66-68), so these do too.
    budget: u64,
    /// The bytes every request holds between its read and its encode
    /// (`service.py` 1554's `images_waiting`).
    waiting: AtomicU64,
    /// [`IMAGE_WAITING_BYTES`], as a field for the tests to shrink.
    waiting_limit: u64,
    state: Mutex<State>,
}

impl VisionCache {
    /// A cache with a fresh scratch directory (`vision.py` 651:
    /// `_vision_dir(cfg.get("engine_bin"))` - the engine process writes the
    /// `.part`, so the directory is the engine's).
    ///
    /// # Errors
    /// The scratch directory's creation failure.
    pub fn new() -> Result<Self, std::io::Error> {
        Ok(Self::with_dir(VisionDir::create()?))
    }

    /// A cache over a given scratch directory (the tests; the backend's own
    /// directory otherwise).
    #[must_use]
    #[allow(clippy::disallowed_types)] // tools/lint-allows.toml: the cache is shared state, not router state
    pub fn with_dir(dir: VisionDir) -> Self {
        Self {
            dir,
            budget: VISION_CACHE_BYTES,
            waiting: AtomicU64::new(0),
            waiting_limit: IMAGE_WAITING_BYTES,
            state: Mutex::new(State::default()),
        }
    }

    /// The waiting-pool limit (`service.py` 1557's `IMAGE_WAITING_BYTES`; the
    /// Python's tests patch the module constant, so these set the field).
    #[must_use]
    pub fn with_waiting_limit(mut self, limit: u64) -> Self {
        self.waiting_limit = limit;
        self
    }

    /// The cache budget (`vision.py` 27's constant; the tests shrink it as
    /// the Python's do).
    #[must_use]
    pub fn with_budget(mut self, budget: u64) -> Self {
        self.budget = budget;
        self
    }

    /// The scratch directory's path.
    #[must_use]
    pub fn dir(&self) -> &Path {
        self.dir.path()
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// `vision.py` 305-338 `Vision.read`, minus the source read: the request's
    /// `(source, raw bytes)` pairs in (slice 5/6 read them through
    /// `sources::load_image`), the bytes the encoder will get out - each source
    /// once, deduped by the SOURCE STRING as the Python's is (`vision.py` 314:
    /// two distinct sources with the same bytes are read, normalized and
    /// budgeted separately; a repeated source shares one payload, the `Arc`),
    /// the raw-key fast path handing back the raw bytes, the rest normalized,
    /// and the [`IMAGE_REQUEST_BYTES`] budget spent per source as it goes.
    ///
    /// The sources' raw bytes ride as `Arc<[u8]>` (fix 1): the reader shares
    /// one payload per distinct source, and the fast path hands that same
    /// `Arc` back - no per-occurrence copy of an already-read image.
    ///
    /// # Errors
    /// [`CacheError::Refused`] with the normalize refusal or the request's
    /// image-budget text; [`CacheError::Io`] never (the normalize is pure).
    pub fn prepare(&self, sources: &[(&str, Arc<[u8]>)]) -> Result<Vec<Arc<[u8]>>, CacheError> {
        self.prepare_within(sources, IMAGE_REQUEST_BYTES)
    }

    /// [`prepare`] with an injectable cap (the Python's tests shrink
    /// `IMAGE_REQUEST_BYTES`; so do these).
    fn prepare_within(&self, sources: &[(&str, Arc<[u8]>)], cap: u64) -> Result<Vec<Arc<[u8]>>, CacheError> {
        let mut seen: HashMap<&str, usize> = HashMap::new();
        let mut out: Vec<Arc<[u8]>> = Vec::new();
        let mut total: u64 = 0;
        for (source, raw) in sources {
            if let Some(&at) = seen.get(*source) {
                // vision.py 337: `out.append(seen[source])` - the same source's
                // bytes, one payload shared (the `Arc`), never copied per
                // occurrence.
                out.push(Arc::clone(&out[at]));
                continue;
            }
            let rkey = key_of(raw);
            // vision.py 318-325: the raw-key fast path - a hit hands back the
            // raw bytes, and the encode re-derives the normalized key.
            let hit = {
                let state = self.lock();
                state
                    .raw_keys
                    .iter()
                    .find(|(raw_key, _)| *raw_key == rkey)
                    .is_some_and(|(_, nkey)| state.entries.iter().any(|(k, _)| k == nkey))
            };
            // Fix 1: the fast path hands the source's own `Arc` back - the
            // bytes are shared, never copied per occurrence.
            let data: Arc<[u8]> = if hit {
                Arc::clone(raw)
            } else {
                // vision.py 326: the normalize runs outside the lock.
                let normalized = vision::normalize(raw)?;
                if normalized.converted() {
                    // vision.py 327-332: record raw -> normalized - a dict,
                    // so an existing raw key keeps its place - FIFO bounded.
                    let nkey = key_of(normalized.as_bytes());
                    let mut state = self.lock();
                    if let Some(slot) = state.raw_keys.iter_mut().find(|(raw_key, _)| *raw_key == rkey) {
                        slot.1 = nkey;
                    } else {
                        state.raw_keys.push((rkey.clone(), nkey));
                        if state.raw_keys.len() > RAW_KEYS_MAX {
                            state.raw_keys.remove(0);
                        }
                    }
                }
                Arc::from(normalized.into_owned())
            };
            // vision.py 333-335: the budget is spent per source - two distinct
            // sources with the same bytes each count (the dedup above is by
            // the source string, `vision.py` 314's `source not in seen`).
            total += data.len() as u64;
            if total > cap {
                return Err(CacheError::Refused(format!(
                    "the request's images are larger than {} MiB",
                    cap >> 20
                )));
            }
            seen.insert(source, out.len());
            out.push(data);
        }
        Ok(out)
    }

    /// `vision.py` 402-422 `Vision.encode` over the dynamic
    /// [`Encoder`]: the request's images into one embeddings file; the file
    /// and each image's token count. The pins are released and the cache
    /// evicted whatever the outcome (the Python's `finally`).
    ///
    /// # Errors
    /// [`CacheError`] as the encode path answers.
    pub fn encode_images_with(
        &self,
        images: &[Arc<[u8]>],
        enc: &mut dyn Encoder,
    ) -> Result<(PathBuf, Vec<usize>), CacheError> {
        let mut pins = Vec::new();
        let outcome = (|| {
            let encoded = self.encode_pinned(images, &mut pins, enc)?;
            let combined = self.combined_path();
            Self::write_combined(&combined, encoded.iter().map(|(blob, _)| &blob[..]))?;
            Ok((combined, encoded.into_iter().map(|(_, n)| n).collect()))
        })();
        // vision.py 417-422: the pins go, then the eviction.
        self.release_pins(&mut pins);
        outcome
    }

    /// `vision.py` 424-452 `Vision.encode_media`: the request's images and
    /// videos, in prompt order, into one embeddings file; the file and per
    /// item the result. The pins are released and the cache evicted whatever
    /// the outcome (the Python's `finally`).
    ///
    /// # Errors
    /// [`CacheError`] as the encode path answers.
    pub fn encode_media_with(
        &self,
        jobs: &[MediaJob<'_>],
        enc: &mut dyn Encoder,
    ) -> Result<(PathBuf, Vec<MediaResult>), CacheError> {
        let mut pins = Vec::new();
        let outcome = (|| {
            // vision.py 429: the images first, in one batch.
            let images: Vec<Arc<[u8]>> = jobs
                .iter()
                .filter_map(|job| match job {
                    MediaJob::Image(data) => Some(Arc::from(*data)),
                    MediaJob::Video(..) => None,
                })
                .collect();
            let encoded = self.encode_pinned(&images, &mut pins, enc)?;
            // vision.py 430-436: prompt order, the image results walking.
            let mut parts: Vec<(Arc<[u8]>, MediaResult)> = Vec::new();
            let mut k = 0;
            for job in jobs {
                match job {
                    MediaJob::Image(_) => {
                        let (blob, tokens) = &encoded[k];
                        k += 1;
                        parts.push((Arc::from(blob.as_slice()), MediaResult::Image(*tokens)));
                    }
                    MediaJob::Video(data, options) => {
                        let (blob, rows) = self.encode_video(data, options, &mut pins, enc)?;
                        parts.push((Arc::from(blob), MediaResult::Video(rows)));
                    }
                }
            }
            let combined = self.combined_path();
            Self::write_combined(&combined, parts.iter().map(|(blob, _)| &blob[..]))?;
            Ok((combined, parts.into_iter().map(|(_, result)| result).collect()))
        })();
        self.release_pins(&mut pins);
        outcome
    }

    /// `vision.py` 686-738 `EngineVision._encode_pinned`: every image not
    /// cached yet goes to the encoder in one call, so it borrows its slots
    /// once. Returns each image's `(verified bytes, token count)`, in request
    /// order; the pins are the caller's to release.
    #[allow(clippy::too_many_lines)] // tools/lint-allows.toml: the port's own structure
    fn encode_pinned(
        &self,
        images: &[Arc<[u8]>],
        pins: &mut Vec<String>,
        enc: &mut dyn Encoder,
    ) -> Result<Vec<(Vec<u8>, usize)>, CacheError> {
        let rkeys: Vec<String> = images.iter().map(|data| key_of(data)).collect();
        // vision.py 692-703: the first lookup pass, under the lock.
        let (mut keys, mut datas, need_norm) = {
            let state = self.lock();
            let mut keys: Vec<Option<String>> = Vec::new();
            let mut datas: HashMap<String, Arc<[u8]>> = HashMap::new();
            let mut need_norm: Vec<(usize, String, Arc<[u8]>)> = Vec::new();
            for (i, (data, rkey)) in images.iter().zip(&rkeys).enumerate() {
                let nkey = state
                    .raw_keys
                    .iter()
                    .find(|(raw_key, _)| raw_key == rkey)
                    .map(|(_, nkey)| nkey.clone());
                match nkey {
                    Some(nkey) if state.entries.iter().any(|(k, _)| *k == nkey) => {
                        keys.push(Some(nkey.clone()));
                        datas.insert(nkey, data.clone());
                    }
                    Some(_) => {
                        // vision.py 698-700: known raw key, answer gone -
                        // normalize now.
                        keys.push(None);
                        need_norm.push((i, rkey.clone(), data.clone()));
                    }
                    None => {
                        keys.push(Some(rkey.clone()));
                        datas.insert(rkey.clone(), data.clone());
                    }
                }
            }
            (keys, datas, need_norm)
        };
        // vision.py 704: the normalize runs outside the lock.
        let normalized: Vec<(usize, String, Arc<[u8]>)> = need_norm
            .iter()
            .map(|(i, rkey, data)| {
                Ok((
                    *i,
                    rkey.clone(),
                    Arc::from(vision::normalize(data).map_err(CacheError::from)?.into_owned()),
                ))
            })
            .collect::<Result<_, CacheError>>()?;
        let mut state = self.lock();
        // vision.py 705-710: the normalized keys, booked.
        for (i, rkey, data) in &normalized {
            let key = key_of(data);
            if let Some(slot) = state.raw_keys.iter_mut().find(|(raw_key, _)| raw_key == rkey) {
                slot.1.clone_from(&key);
            } else {
                state.raw_keys.push((rkey.clone(), key.clone()));
                if state.raw_keys.len() > RAW_KEYS_MAX {
                    state.raw_keys.remove(0);
                }
            }
            keys[*i] = Some(key.clone());
            datas.insert(key, data.clone());
        }
        // vision.py 711-712: every key pinned for the duration.
        for key in keys.iter().flatten() {
            pin_locked(&mut state, key, pins);
        }
        // vision.py 713-720: the verified reads; the misses go to the encoder.
        let mut results: HashMap<String, (Vec<u8>, usize)> = HashMap::new();
        let mut todo: Vec<String> = Vec::new();
        for key in keys.iter().flatten() {
            if todo.iter().any(|k| k == key) || results.contains_key(key) {
                continue; // `dict.fromkeys`: unique, first-seen order.
            }
            match read_verified_locked(&mut state, key) {
                Some(blob) => {
                    let tokens = state
                        .entries
                        .iter()
                        .find(|(k, _)| k == key)
                        .map_or(0, |(_, entry)| entry.tokens);
                    results.insert(key.clone(), (blob, tokens));
                }
                None => todo.push(key.clone()),
            }
        }
        // vision.py 721-723: per attempt, as on the sidecar path: the engine
        // holds an image while it reads it.
        let tag = workdir::attempt_tag();
        let jobs: Vec<(PathBuf, PathBuf)> = todo
            .iter()
            .map(|key| {
                (
                    self.dir.path().join(format!("{key}-{tag}.img")),
                    self.dir.path().join(format!("{key}-{tag}.part")),
                )
            })
            .collect();
        // vision.py 724-726: the images written under names of this attempt.
        for ((img, _), key) in jobs.iter().zip(&todo) {
            std::fs::write(img, &datas[key][..])?;
        }
        // vision.py 727-733: one ENC for every miss. The lock is held across
        // the call, as the Python's is; the scratch goes whatever the answer
        // (the Python's `finally`, 734-737).
        let outcome = if jobs.is_empty() {
            Ok(())
        } else {
            match enc.encode_images(&jobs) {
                Ok(lines) => {
                    let mut outcome: Result<(), CacheError> = Ok(());
                    if lines.len() != todo.len() {
                        outcome = Err(CacheError::Died(format!(
                            "the engine answered {} images for {} asked",
                            lines.len(),
                            todo.len()
                        )));
                    }
                    for ((key, (_, part)), line) in todo.iter().zip(&jobs).zip(&lines) {
                        if outcome.is_err() {
                            break;
                        }
                        // vision.py 730: `int(line.split()[1])`.
                        let tokens = match reply_tokens(line) {
                            Ok(tokens) => tokens,
                            Err(error) => {
                                outcome = Err(error);
                                break;
                            }
                        };
                        let out = self.dir.path().join(format!("{key}.sve"));
                        // vision.py 732: published whole - a reader never sees
                        // half of it.
                        if let Err(error) = std::fs::rename(part, &out) {
                            outcome = Err(CacheError::Io(error));
                            break;
                        }
                        match remember_locked(&mut state, key, &out, tokens, self.budget) {
                            Ok((blob, tokens)) => {
                                results.insert(key.clone(), (blob, tokens));
                            }
                            Err(error) => {
                                outcome = Err(error);
                                break;
                            }
                        }
                    }
                    outcome
                }
                Err(failure) => Err(encode_failure(failure, "image")),
            }
        };
        // vision.py 734-737: the scratch goes, also when the pipe is gone.
        for (img, part) in &jobs {
            workdir::unlink_quietly(img);
            workdir::unlink_quietly(part);
        }
        outcome?;
        // vision.py 738: per key, in request order.
        keys.iter()
            .map(|key| {
                let key = key
                    .as_ref()
                    .ok_or_else(|| CacheError::Died("an image lost its cache key".to_string()))?;
                results
                    .get(key)
                    .cloned()
                    .ok_or_else(|| CacheError::Died("the engine answered fewer images than asked".to_string()))
            })
            .collect()
    }

    /// `vision.py` 454-478 `_encode_video`: one video through ENCV, cached by
    /// its bytes and the sampling asked for.
    fn encode_video(
        &self,
        data: &[u8],
        options: &VideoOptions,
        pins: &mut Vec<String>,
        enc: &mut dyn Encoder,
    ) -> Result<(Vec<u8>, VideoRows), CacheError> {
        // vision.py 456-457: the words and the key.
        let words = options.words();
        let key = video_key(data, &words);
        let mut state = self.lock();
        pin_locked(&mut state, &key, pins);
        // vision.py 460-462: a hit with its rows.
        let rows = state.videos.get(&key).cloned();
        let blob = read_verified_locked(&mut state, &key);
        if let (Some(blob), Some(rows)) = (blob, rows) {
            return Ok((blob, rows));
        }
        // vision.py 463-465: per attempt, as for an image.
        let tag = workdir::attempt_tag();
        let vid = self.dir.path().join(format!("{key}-{tag}.vid"));
        let part = self.dir.path().join(format!("{key}-{tag}.part"));
        let out = self.dir.path().join(format!("{key}.sve"));
        std::fs::write(&vid, data)?;
        // vision.py 466-469: the scratch video goes, also when the pipe is
        // gone.
        let line = match enc.encode_video(&vid, &part, &words) {
            Ok(line) => line,
            Err(failure) => {
                workdir::unlink_quietly(&vid);
                workdir::unlink_quietly(&part);
                return Err(encode_failure(failure, "video"));
            }
        };
        workdir::unlink_quietly(&vid);
        if !line.starts_with("OK") {
            // vision.py 470-473.
            workdir::unlink_quietly(&part);
            return Err(match line.strip_prefix("ERR") {
                Some(why) => CacheError::Refused(format!(
                    "the video could not be read: {}",
                    if why.trim().is_empty() {
                        "the engine refused it"
                    } else {
                        why.trim()
                    }
                )),
                None => CacheError::Refused("the video could not be read: the vision encoder stopped".to_string()),
            });
        }
        // vision.py 474-477: published whole, the rows booked, the answer
        // remembered.
        std::fs::rename(&part, &out)?;
        let rows = video_rows(&line).map_err(CacheError::Died)?;
        state.videos.insert(key.clone(), rows.clone());
        let tokens = usize::try_from(rows.groups)
            .ok()
            .and_then(|groups| groups.checked_mul(rows.rows))
            .ok_or_else(|| CacheError::Died("the video reply's rows do not fit a token count".to_string()))?;
        let (blob, _) = remember_locked(&mut state, &key, &out, tokens, self.budget)?;
        Ok((blob, rows))
    }

    /// The combined file's name (`vision.py` 407, 437:
    /// `req-{uuid4().hex[:12]}.sve`).
    fn combined_path(&self) -> PathBuf {
        self.dir.path().join(format!("req-{}.sve", workdir::combined_tag()))
    }

    /// `vision.py` 408-414: the combined write; no partial file is left
    /// behind.
    fn write_combined<'a>(combined: &Path, blobs: impl Iterator<Item = &'a [u8]>) -> Result<(), CacheError> {
        match Self::write_combined_inner(combined, blobs) {
            Ok(()) => Ok(()),
            Err(error) => {
                workdir::unlink_quietly(combined);
                Err(CacheError::Io(error))
            }
        }
    }

    fn write_combined_inner<'a>(combined: &Path, blobs: impl Iterator<Item = &'a [u8]>) -> std::io::Result<()> {
        use std::io::Write;
        let mut file = std::fs::File::create(combined)?;
        // A write that fails midway leaves a partial file; the caller unlinks
        // it (vision.py 412-414).
        for blob in blobs {
            file.write_all(blob)?;
        }
        file.flush()?;
        Ok(())
    }

    /// The cache's entry keys, oldest first (the LRU order).
    #[must_use]
    pub fn entry_keys(&self) -> Vec<String> {
        self.lock().entries.iter().map(|(k, _)| k.clone()).collect()
    }

    /// The number of cached entries.
    #[must_use]
    pub fn cache_len(&self) -> usize {
        self.lock().entries.len()
    }

    /// The bytes the cache holds.
    #[must_use]
    pub fn cache_bytes(&self) -> u64 {
        self.lock().cache_bytes
    }

    /// The number of keys pinned right now.
    #[must_use]
    pub fn pinned_len(&self) -> usize {
        self.lock().pinned.len()
    }

    /// Whether the key has a cache entry.
    #[must_use]
    pub fn has_entry(&self, key: &str) -> bool {
        self.lock().entries.iter().any(|(k, _)| k == key)
    }

    /// The normalized key a raw key maps to (`vision.py` 202).
    #[must_use]
    pub fn raw_key(&self, rkey: &str) -> Option<String> {
        self.lock()
            .raw_keys
            .iter()
            .find(|(raw_key, _)| raw_key == rkey)
            .map(|(_, nkey)| nkey.clone())
    }

    /// The number of raw-key mappings held.
    #[must_use]
    pub fn raw_key_count(&self) -> usize {
        self.lock().raw_keys.len()
    }

    /// A cached video's rows (`vision.py` 201).
    #[must_use]
    pub fn video_rows_of(&self, key: &str) -> Option<VideoRows> {
        self.lock().videos.get(key).cloned()
    }

    /// `service.py` 1552-1559: hold the request's read bytes against
    /// [`IMAGE_WAITING_BYTES`] between the read and the encode. The Python
    /// counts each distinct payload once (`{id(d): d for d in datas}` - the
    /// identity is the payload, so a shared [`Arc`] counts once and two
    /// sources with the same bytes count twice), refuses with the `ModelBusy`
    /// text when the pool is full, and gives the bytes back in the `finally`.
    /// The guard releases on `Drop`, panics included.
    ///
    /// # Errors
    /// [`CacheError::ModelBusy`] with [`IMAGE_WAITING_REFUSAL`]; the pool is
    /// untouched.
    pub fn hold_waiting(&self, datas: &[Arc<[u8]>]) -> Result<WaitingGuard<'_>, CacheError> {
        let held = held_bytes(datas);
        let mut current = self.waiting.load(Ordering::Acquire);
        loop {
            if current.saturating_add(held) > self.waiting_limit {
                return Err(CacheError::ModelBusy(IMAGE_WAITING_REFUSAL.to_string()));
            }
            match self
                .waiting
                .compare_exchange_weak(current, current + held, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return Ok(WaitingGuard { cache: self, held }),
                Err(observed) => current = observed,
            }
        }
    }

    /// The bytes held waiting to be encoded (`service.py` 1554's
    /// `images_waiting`).
    #[must_use]
    pub fn waiting_bytes(&self) -> u64 {
        self.waiting.load(Ordering::Acquire)
    }

    /// Release the pins of one finished request (`vision.py` 417-422): each
    /// refcount down, a zero removed, then the eviction.
    pub fn release_pins(&self, pins: &mut Vec<String>) {
        let mut state = self.lock();
        for key in pins.drain(..) {
            if let Some(count) = state.pinned.get_mut(&key) {
                *count -= 1;
                if *count == 0 {
                    state.pinned.remove(&key);
                }
            }
        }
        evict_locked(&mut state, self.budget);
    }
}

/// The request's held bytes released by the [`VisionCache::hold_waiting`]
/// guard - `service.py` 1559-1566's `finally`, as a `Drop`.
pub struct WaitingGuard<'a> {
    cache: &'a VisionCache,
    held: u64,
}

impl Drop for WaitingGuard<'_> {
    fn drop(&mut self) {
        self.cache.waiting.fetch_sub(self.held, Ordering::AcqRel);
    }
}

impl std::fmt::Debug for WaitingGuard<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WaitingGuard").field("held", &self.held).finish()
    }
}

/// The distinct payloads' bytes (`service.py` 1552: `{id(d): d ...}` - the
/// identity is the payload, so a shared [`Arc`] counts once and two distinct
/// payloads with the same bytes count twice).
fn held_bytes(datas: &[Arc<[u8]>]) -> u64 {
    let mut seen: HashSet<*const u8> = HashSet::new();
    datas
        .iter()
        .filter(|data| seen.insert(data.as_ref().as_ptr()))
        .map(|data| data.len() as u64)
        .sum()
}

/// `vision.py` 503-507 `_pin`: the refcount up, the LRU touch.
fn pin_locked(state: &mut State, key: &str, pins: &mut Vec<String>) {
    *state.pinned.entry(key.to_string()).or_insert(0) += 1;
    pins.push(key.to_string());
    if let Some(at) = state.entries.iter().position(|(k, _)| k == key) {
        if let Some(entry) = state.entries.remove(at) {
            state.entries.push_back(entry);
        }
    }
}

/// `vision.py` 580-599 `_read_verified`: a cache hit as the verified bytes the
/// request will send, or `None` to fall through to a re-encode. The file is
/// read ONCE and its digest checked against the one taken at publish.
fn read_verified_locked(state: &mut State, key: &str) -> Option<Vec<u8>> {
    let path = state
        .entries
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, entry)| entry.path.clone())?;
    let Ok(blob) = std::fs::read(&path) else {
        forget_locked(state, key);
        return None;
    };
    let expected = state
        .entries
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, entry)| entry.digest.clone())?;
    if sha256_hex(&blob) != expected {
        forget_locked(state, key);
        return None;
    }
    Some(blob)
}

/// `vision.py` 571-578 `_remember`: publish an encoder's answer - read and
/// digest its bytes ONCE, and hand them back, so the request that published
/// them sends the very bytes it verified.
fn remember_locked(
    state: &mut State,
    key: &str,
    out: &Path,
    tokens: usize,
    budget: u64,
) -> Result<(Vec<u8>, usize), CacheError> {
    let blob = std::fs::read(out)?;
    let entry = Entry {
        path: out.to_path_buf(),
        tokens,
        bytes: blob.len(),
        digest: sha256_hex(&blob),
    };
    // A re-publish of a key that is still listed (it cannot be: the verified
    // read forgets a bad one first) replaces it in place, as the Python's dict
    // assignment does.
    if let Some(at) = state.entries.iter().position(|(k, _)| k == key) {
        state.entries.remove(at);
    }
    let bytes = entry.bytes as u64;
    state.entries.push_back((key.to_string(), entry));
    state.cache_bytes += bytes;
    evict_locked(state, budget);
    Ok((blob, tokens))
}

/// `vision.py` 601-608 `_forget`: drop a cache entry and its file when
/// provenance fails. The caller's pin is left in place, so the image is
/// re-encoded rather than left missing under a request that is already using
/// it.
fn forget_locked(state: &mut State, key: &str) {
    if let Some(at) = state.entries.iter().position(|(k, _)| k == key) {
        if let Some((_, entry)) = state.entries.remove(at) {
            workdir::unlink_quietly(&entry.path);
            state.cache_bytes = state.cache_bytes.saturating_sub(entry.bytes as u64);
            state.videos.remove(key);
        }
    }
}

/// `vision.py` 610-617 `_evict`: oldest first, skipping the pinned, until the
/// budget fits; unlink failures swallowed (`unlink_quietly`).
fn evict_locked(state: &mut State, budget: u64) {
    while state.cache_bytes > budget {
        let Some(at) = state.entries.iter().position(|(k, _)| !state.pinned.contains_key(k)) else {
            break;
        };
        let Some((key, entry)) = state.entries.remove(at) else {
            break;
        };
        workdir::unlink_quietly(&entry.path);
        state.cache_bytes = state.cache_bytes.saturating_sub(entry.bytes as u64);
        state.videos.remove(&key);
    }
}

/// `vision.py` 730: `int(line.split()[1])` of an `OK <n> ...` reply.
fn reply_tokens(line: &str) -> Result<usize, CacheError> {
    let mut words = line.split_whitespace();
    if words.next() != Some("OK") {
        return Err(CacheError::Died(format!(
            "the engine's answer is not an OK line: {line:?}"
        )));
    }
    match words.next().and_then(|n| n.parse::<usize>().ok()) {
        Some(tokens) => Ok(tokens),
        None => Err(CacheError::Died(format!(
            "the engine's answer has no token count: {line:?}"
        ))),
    }
}

/// The encode failure as the cache's error, with the Python's client text
/// (`process.py` 956: the why, or "the engine refused it" when empty).
fn encode_failure(failure: EncodeFailure, noun: &str) -> CacheError {
    match failure {
        EncodeFailure::Refused(why) => CacheError::Refused(format!(
            "the {noun} could not be read: {}",
            if why.trim().is_empty() {
                "the engine refused it"
            } else {
                why.trim()
            }
        )),
        EncodeFailure::Died(why) => CacheError::Died(why),
    }
}

/// `vision.py` 319: `sha256(data).hexdigest()[:32]`.
fn key_of(data: &[u8]) -> String {
    sha256_hex(data).chars().take(32).collect()
}

fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    format!("{:x}", hasher.finalize())
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::case_sensitive_file_extension_comparisons
    )]

    use super::*;
    use std::sync::Arc;

    /// The fake encoder's answer bytes (`test_vision_cache.py` 17: `SVE`).
    const SVE: &[u8] = b"sve";
    /// `test_vision_cache.py` 18: `BUDGET = 64 * len(SVE)`.
    const BUDGET: u64 = 64 * SVE.len() as u64;

    fn key(name: &str) -> String {
        sha256_hex(name.as_bytes()).chars().take(32).collect()
    }

    fn cache() -> VisionCache {
        VisionCache::new().unwrap().with_budget(BUDGET)
    }

    /// `test_vision_cache.py` 20-25 `Eng`: writes the answer bytes to every
    /// `.part` and answers `OK 7 2 2 5`.
    struct Eng {
        seen_imgs: Vec<String>,
        seen_videos: Vec<(String, String)>,
        fail: bool,
    }

    impl Eng {
        fn new() -> Self {
            Self {
                seen_imgs: Vec::new(),
                seen_videos: Vec::new(),
                fail: false,
            }
        }
    }

    impl Encoder for Eng {
        fn encode_images(&mut self, jobs: &[(PathBuf, PathBuf)]) -> Result<Vec<String>, EncodeFailure> {
            if self.fail {
                return Err(EncodeFailure::Refused("boom".to_string()));
            }
            for (img, part) in jobs {
                self.seen_imgs
                    .push(img.file_name().unwrap().to_string_lossy().into_owned());
                std::fs::write(part, SVE).unwrap();
            }
            Ok(vec!["OK 7 2 2 5".to_string(); jobs.len()])
        }

        fn encode_video(&mut self, video: &Path, part: &Path, _words: &str) -> Result<String, EncodeFailure> {
            if self.fail {
                return Err(EncodeFailure::Refused("boom".to_string()));
            }
            self.seen_videos.push((
                video.file_name().unwrap().to_string_lossy().into_owned(),
                part.file_name().unwrap().to_string_lossy().into_owned(),
            ));
            std::fs::write(part, SVE).unwrap();
            Ok("OK 3 3 2 12 0.3,1.5,2.4".to_string())
        }
    }

    /// An encoder that refuses every video (`test_video.py` 208-215's fake
    /// engine's `ERR` line).
    struct VideoRefusing;

    impl Encoder for VideoRefusing {
        fn encode_images(&mut self, _: &[(PathBuf, PathBuf)]) -> Result<Vec<String>, EncodeFailure> {
            unreachable!()
        }
        fn encode_video(&mut self, _: &Path, _: &Path, _: &str) -> Result<String, EncodeFailure> {
            Err(EncodeFailure::Refused("FFmpeg cannot open the video".to_string()))
        }
    }

    fn blobs(names: &[&str]) -> Vec<Arc<[u8]>> {
        names.iter().map(|n| Arc::from(n.as_bytes())).collect()
    }

    /// `test_vision_cache.py` 60-62 `readable`: every image's bytes in one
    /// combined file, each with its token count.
    fn readable(cache: &VisionCache, names: &[&str]) -> bool {
        let images = blobs(names);
        let mut eng = Eng::new();
        match cache.encode_images_with(&images, &mut eng) {
            Ok((combined, counts)) => {
                std::fs::read(&combined).is_ok_and(|bytes| bytes == SVE.repeat(names.len()))
                    && counts == vec![7; names.len()]
            }
            Err(_) => false,
        }
    }

    /// A minimal valid 1x1 RGB TIFF with one grey value: a real convertible
    /// input for the raw-key tests (the Python's tests fake `normalize`; the
    /// port's normalize is a pure function, so the goldens' own format is the
    /// input instead).
    fn tiff_grey(width: u32, value: u8) -> Vec<u8> {
        // 9 IFD entries: header 8 + 2 + 9*12 = 118; the next-IFD 4 -> 122;
        // BitsPerSample's three shorts at 122; the pixels at 128.
        let mut out = Vec::new();
        out.extend_from_slice(b"II");
        out.extend_from_slice(&42u16.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&9u16.to_le_bytes());
        let entries: [(u16, u16, u32, u32); 9] = [
            (256, 4, 1, width),     // ImageWidth
            (257, 4, 1, 1),         // ImageLength
            (258, 3, 3, 122),       // BitsPerSample (offset)
            (259, 3, 1, 1),         // Compression: none
            (262, 3, 1, 2),         // Photometric: RGB
            (273, 4, 1, 128),       // StripOffsets
            (277, 3, 1, 3),         // SamplesPerPixel
            (278, 4, 1, 1),         // RowsPerStrip
            (279, 4, 1, 3 * width), // StripByteCounts
        ];
        for (tag, kind, count, value_at) in entries {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            if kind == 3 && count == 1 {
                out.extend_from_slice(&u16::try_from(value_at).unwrap_or(0).to_le_bytes());
                out.extend_from_slice(&0u16.to_le_bytes());
            } else {
                out.extend_from_slice(&value_at.to_le_bytes());
            }
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes());
        for _ in 0..width {
            out.extend_from_slice(&[value, value, value]);
        }
        out
    }

    #[test]
    fn a_request_with_more_images_than_fit() {
        // test_vision_cache.py 152-158: 80 images three times over; the cache
        // never holds more than the budget's 64.
        let cache = cache();
        let images: Vec<&str> = (0..80)
            .map(|i| -> &str { Box::leak(format!("a{i}").into_boxed_str()) })
            .collect();
        for _ in 0..3 {
            assert!(readable(&cache, &images));
        }
        assert!(cache.cache_len() <= 64);
    }

    #[test]
    fn one_chat_past_the_old_cap() {
        // test_vision_cache.py 160-166: a growing history, every turn readable.
        let cache = cache();
        let mut history: Vec<String> = Vec::new();
        for turn in 1..67 {
            history.push(format!("c{turn}"));
            let names: Vec<&str> = history.iter().map(String::as_str).collect();
            assert!(readable(&cache, &names), "turn {turn}");
        }
    }

    #[test]
    fn one_chat_does_not_break_another() {
        // test_vision_cache.py 168-178: eight interleaved chats.
        let cache = cache();
        let mut chats: Vec<Vec<String>> = (0..8).map(|_| Vec::new()).collect();
        for (c, chat) in chats.iter_mut().enumerate() {
            for n in 0..8 {
                chat.push(format!("chat{c}-{n}"));
                let names: Vec<&str> = chat.iter().map(String::as_str).collect();
                assert!(readable(&cache, &names));
            }
        }
        chats[0].push("chat0-new".to_string());
        let names: Vec<&str> = chats[0].iter().map(String::as_str).collect();
        assert!(readable(&cache, &names));
        let names: Vec<&str> = chats[1].iter().map(String::as_str).collect();
        assert!(readable(&cache, &names));
    }

    #[test]
    fn least_recently_used_goes_first() {
        // test_vision_cache.py 180-188.
        let cache = cache();
        let first: Vec<&str> = (0..64)
            .map(|n| -> &str { Box::leak(format!("i{n}").into_boxed_str()) })
            .collect();
        assert!(readable(&cache, &first));
        assert!(readable(&cache, &["i0"]));
        assert!(readable(&cache, &["new"]));
        assert!(cache.has_entry(&key("i0")));
        assert!(!cache.has_entry(&key("i1")));
        assert!(!cache.dir().join(format!("{}.sve", key("i1"))).exists());
    }

    #[test]
    fn the_budget_is_bytes() {
        // test_vision_cache.py 190-198: the budget counts bytes, and the
        // scratch files go with the entries.
        let cache = VisionCache::new().unwrap().with_budget(10 * SVE.len() as u64);
        let images: Vec<Arc<[u8]>> = (0..30).map(|n| Arc::from(format!("i{n}").into_bytes())).collect();
        let mut eng = Eng::new();
        cache.encode_images_with(&images, &mut eng).unwrap();
        assert_eq!(cache.cache_len(), 10);
        assert_eq!(cache.cache_bytes(), 10 * SVE.len() as u64);
        let sve_files = std::fs::read_dir(cache.dir())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| {
                let name = e.file_name().into_string().unwrap_or_default();
                name.ends_with(".sve") && !name.starts_with("req-")
            })
            .count();
        assert_eq!(sve_files, 10);
    }

    #[test]
    fn concurrent_requests_with_overlapping_images() {
        // test_vision_cache.py 200-227, minus the artificial pause (the port's
        // pins and eviction carry the same invariants under real threads):
        // two requests sharing images, both readable, no pins left, the cache
        // within budget.
        let cache = Arc::new(cache());
        let a_images: Vec<Arc<[u8]>> = (0..10).map(|i| Arc::from(format!("a{i}").into_bytes())).collect();
        let b_images: Vec<Arc<[u8]>> = a_images[5..]
            .iter()
            .cloned()
            .chain((0..128).map(|i| Arc::from(format!("b{i}").into_bytes())))
            .collect();
        let (ca, cb) = (Arc::clone(&cache), Arc::clone(&cache));
        let ta = std::thread::spawn(move || {
            let mut eng = Eng::new();
            ca.encode_images_with(&a_images, &mut eng).is_ok()
        });
        let tb = std::thread::spawn(move || {
            let mut eng = Eng::new();
            cb.encode_images_with(&b_images, &mut eng).is_ok()
        });
        assert!(ta.join().unwrap());
        assert!(tb.join().unwrap());
        assert_eq!(cache.pinned_len(), 0);
        assert!(cache.cache_len() <= 64);
    }

    #[test]
    fn a_failed_encode_leaves_no_combined_file_and_releases_pins() {
        // test_vision_cache.py 229-256's shape: the failure path leaves no
        // partial req-*.sve and no pins. (The Python's midway-write failure
        // needs its `open` patch; the port's write failure unlinks the partial
        // file the same way - `write_combined`.)
        let cache = cache();
        let mut eng = Eng::new();
        eng.fail = true;
        let error = cache.encode_images_with(&blobs(&["a", "b"]), &mut eng).unwrap_err();
        assert_eq!(error.to_string(), "the image could not be read: boom");
        assert!(std::fs::read_dir(cache.dir()).unwrap().next().is_none());
        assert_eq!(cache.pinned_len(), 0);
    }

    #[test]
    fn a_tampered_cached_sve_is_detected_and_re_encoded() {
        // test_vision_cache.py 258-283's provenance, on the ordinary path:
        // the verified read fails, the entry is forgotten, the image is
        // re-encoded - and the second attempt writes scratch files of its own.
        let cache = cache();
        let mut eng = Eng::new();
        cache.encode_images_with(&blobs(&["a"]), &mut eng).unwrap();
        let first_img = eng.seen_imgs[0].clone();
        std::fs::write(cache.dir().join(format!("{}.sve", key("a"))), b"evil").unwrap();
        let (combined, counts) = cache.encode_images_with(&blobs(&["a"]), &mut eng).unwrap();
        assert_eq!(std::fs::read(&combined).unwrap(), SVE);
        assert_eq!(counts, vec![7]);
        assert_ne!(eng.seen_imgs[1], first_img, "a second attempt, a second tag");
    }

    #[test]
    fn the_raw_hash_fast_path_verifies_and_recovers() {
        // test_vision_cache.py 285-303 on the dynamic path, with a real
        // convertible input: prepare books raw -> normalized; the second
        // prepare takes the fast path and hands back the raw bytes; the
        // tampered answer is detected and re-encoded, never sent.
        let cache = cache();
        let tiff = tiff_grey(1, 77);
        let prepared = cache.prepare(&[("img", Arc::from(tiff.as_slice()))]).unwrap();
        assert_ne!(&*prepared[0], tiff.as_slice(), "the TIFF converted to a PNG");
        let rkey = sha256_hex(&tiff).chars().take(32).collect::<String>();
        let nkey = cache.raw_key(&rkey).expect("the raw key booked");
        assert_eq!(nkey, key_of(&prepared[0]));
        let mut eng = Eng::new();
        cache.encode_images_with(&prepared, &mut eng).unwrap();
        // The fast path is live: the same raw source comes back as it was.
        let again = cache.prepare(&[("img", Arc::from(tiff.as_slice()))]).unwrap();
        assert_eq!(&*again[0], tiff.as_slice(), "the raw-key fast path");
        // Tamper the cached answer on disk; the raw source still takes the
        // fast path into prepare, and the encode detects the tamper.
        std::fs::write(cache.dir().join(format!("{nkey}.sve")), b"evil").unwrap();
        let (combined, counts) = cache.encode_images_with(&again, &mut eng).unwrap();
        assert_eq!(std::fs::read(&combined).unwrap(), SVE, "verified, never the evil");
        assert_eq!(counts, vec![7]);
    }

    #[test]
    fn a_raw_key_whose_answer_was_evicted_re_normalizes() {
        // The need_norm branch (vision.py 698-700): the raw key is known but
        // its answer gone - the bytes normalize again and cache under the
        // normalized key.
        let cache = VisionCache::new().unwrap().with_budget(3 * SVE.len() as u64);
        for name in ["a", "b", "c"] {
            cache.encode_images_with(&blobs(&[name]), &mut Eng::new()).unwrap();
        }
        // "d" pushes "a" out (oldest, unpinned).
        cache.encode_images_with(&blobs(&["d"]), &mut Eng::new()).unwrap();
        assert!(!cache.has_entry(&key("a")));
        // The raw key still maps; the answer is gone: re-normalize, re-cache.
        let raw: Arc<[u8]> = Arc::from(&b"a"[..]);
        let mut eng = Eng::new();
        cache.encode_images_with(std::slice::from_ref(&raw), &mut eng).unwrap();
        assert!(cache.has_entry(&key("a")));
        assert_eq!(eng.seen_imgs.len(), 1);
    }

    #[test]
    fn two_distinct_sources_with_the_same_bytes_count_separately() {
        // The review's finding: the Python's read() dedupes by the SOURCE
        // string (vision.py 314), so two sources carrying one payload are read,
        // normalized and budgeted each - a raw-key dedup counted only one.
        let cache = cache();
        let tiff = tiff_grey(1, 7);
        let prepared = cache
            .prepare(&[
                ("a.png", Arc::from(tiff.as_slice())),
                ("b.png", Arc::from(tiff.as_slice())),
            ])
            .unwrap();
        assert_eq!(prepared.len(), 2);
        assert!(!Arc::ptr_eq(&prepared[0], &prepared[1]), "two payloads");
        // The budget counts each source: the cap the first exactly fits refuses
        // at the second.
        let one = tiff.len() as u64;
        let error = cache
            .prepare_within(
                &[
                    ("a.png", Arc::from(tiff.as_slice())),
                    ("b.png", Arc::from(tiff.as_slice())),
                ],
                one.saturating_sub(1),
            )
            .unwrap_err();
        assert_eq!(error.to_string(), "the request's images are larger than 0 MiB");
    }

    #[test]
    fn a_repeated_source_shares_one_payload_and_counts_once() {
        // vision.py 337: `out.append(seen[source])` - the same source's bytes,
        // one payload shared (no per-occurrence copy); the budget, spent per
        // unique source, counts the repetition once.
        let cache = cache();
        let tiff = tiff_grey(1, 7);
        let prepared = cache
            .prepare(&[
                ("a.png", Arc::from(tiff.as_slice())),
                ("a.png", Arc::from(tiff.as_slice())),
            ])
            .unwrap();
        assert_eq!(prepared.len(), 2);
        assert!(Arc::ptr_eq(&prepared[0], &prepared[1]), "one payload, shared");
        // The cap the single payload exactly fits admits the repetition.
        let one = tiff.len() as u64;
        cache
            .prepare_within(
                &[
                    ("a.png", Arc::from(tiff.as_slice())),
                    ("a.png", Arc::from(tiff.as_slice())),
                ],
                one,
            )
            .unwrap();
    }

    #[test]
    fn the_waiting_budget_holds_and_releases() {
        // service.py 1552-1559: the read bytes hold against the pool between
        // the read and the encode; the finally gives them back.
        let cache = VisionCache::new().unwrap().with_waiting_limit(12);
        let a: Arc<[u8]> = Arc::from(&b"aaaaaa"[..]);
        let b: Arc<[u8]> = Arc::from(&b"bbbbbb"[..]);
        let guard = cache.hold_waiting(&[Arc::clone(&a), Arc::clone(&b)]).unwrap();
        assert_eq!(cache.waiting_bytes(), 12);
        // The pool full: the next hold refuses with the ModelBusy text, and
        // the pool is untouched.
        let error = cache.hold_waiting(&[Arc::from(&b"cccccc"[..])]).unwrap_err();
        assert!(
            matches!(error, CacheError::ModelBusy(ref text) if text == IMAGE_WAITING_REFUSAL),
            "{error}"
        );
        assert_eq!(cache.waiting_bytes(), 12);
        drop(guard);
        assert_eq!(cache.waiting_bytes(), 0);
    }

    #[test]
    fn the_waiting_budget_counts_payloads_the_way_service_py_does() {
        // service.py 1552's `{id(d): d ...}`: a shared payload counts once;
        // two distinct payloads with the same bytes count twice.
        let cache = VisionCache::new().unwrap().with_waiting_limit(12);
        let shared: Arc<[u8]> = Arc::from(&b"aaaaaa"[..]);
        let guard = cache.hold_waiting(&[Arc::clone(&shared), shared]).unwrap();
        assert_eq!(cache.waiting_bytes(), 6);
        drop(guard);
        let twin_a: Arc<[u8]> = Arc::from(&b"zzzzzz"[..]);
        let twin_b: Arc<[u8]> = Arc::from(&b"zzzzzz"[..]);
        assert!(!Arc::ptr_eq(&twin_a, &twin_b));
        let guard = cache.hold_waiting(&[twin_a, twin_b]).unwrap();
        assert_eq!(cache.waiting_bytes(), 12);
        drop(guard);
        assert_eq!(cache.waiting_bytes(), 0);
    }

    #[test]
    fn raw_keys_map_stays_bounded() {
        // test_vision_cache.py 337-348: 300 distinct sources, the map never
        // passes 256.
        let cache = cache();
        for width in 1..=300u32 {
            let tiff = tiff_grey(width, 77);
            cache.prepare(&[("img", Arc::from(tiff))]).unwrap();
        }
        assert!(cache.raw_key_count() <= RAW_KEYS_MAX);
        assert_eq!(cache.raw_key_count(), RAW_KEYS_MAX);
    }

    #[test]
    fn the_publish_is_atomic_and_the_scratch_goes() {
        // vision.py 732, 734-737: the answer published whole under `{key}.sve`
        // with the verified bytes; no `.part`/`.img` left behind; the combined
        // file named `req-*.sve`.
        let cache = cache();
        let (combined, _) = cache.encode_images_with(&blobs(&["a", "b"]), &mut Eng::new()).unwrap();
        let name = combined.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        assert!(name.starts_with("req-") && name.ends_with(".sve"), "{name}");
        assert!(combined.starts_with(cache.dir()));
        for name in ["a", "b"] {
            let path = cache.dir().join(format!("{}.sve", key(name)));
            assert_eq!(std::fs::read(&path).unwrap(), SVE);
        }
        let leftovers: Vec<_> = std::fs::read_dir(cache.dir())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| {
                let name = e.file_name().into_string().unwrap_or_default();
                name.ends_with(".part") || name.ends_with(".img") || name.ends_with(".vid")
            })
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
    }

    #[test]
    fn media_jobs_keep_their_order_and_the_videos_cache_by_options() {
        // vision.py 424-452, 454-478: images and videos in prompt order; the
        // video cached by its bytes and the sampling; its rows beside the
        // entry.
        let cache = cache();
        let options = VideoOptions {
            max_tokens: 8192,
            fps: None,
            max_frames: Some(8),
        };
        let jobs = [
            MediaJob::Image(b"a"),
            MediaJob::Video(b"clip", options.clone()),
            MediaJob::Image(b"b"),
        ];
        let mut eng = Eng::new();
        let (combined, results) = cache.encode_media_with(&jobs, &mut eng).unwrap();
        assert_eq!(std::fs::read(&combined).unwrap(), SVE.repeat(3));
        assert_eq!(
            results,
            vec![
                MediaResult::Image(7),
                MediaResult::Video(VideoRows {
                    groups: 3,
                    rows: 6,
                    times: vec![0.3, 1.5, 2.4],
                }),
                MediaResult::Image(7),
            ]
        );
        // The images went in one batch, the video in its own ENCV.
        assert_eq!(eng.seen_imgs.len(), 2);
        assert_eq!(eng.seen_videos.len(), 1);
        assert!(eng.seen_videos[0].0.ends_with(".vid"));
        assert!(eng.seen_videos[0].1.ends_with(".part"));
        // The video's key covers the bytes and the words.
        let words = options.words();
        let vkey = video_key(b"clip", &words);
        assert!(cache.has_entry(&vkey));
        assert_eq!(
            cache.video_rows_of(&vkey),
            Some(VideoRows {
                groups: 3,
                rows: 6,
                times: vec![0.3, 1.5, 2.4],
            })
        );
        // The same video at another sampling: a different key, encoded again.
        let other = VideoOptions {
            max_tokens: 2048,
            fps: None,
            max_frames: Some(8),
        };
        let other_words = other.words();
        let jobs = [MediaJob::Video(b"clip", other)];
        let mut eng = Eng::new();
        cache.encode_media_with(&jobs, &mut eng).unwrap();
        assert_eq!(eng.seen_videos.len(), 1);
        assert!(cache.has_entry(&video_key(b"clip", &other_words)));
        assert_eq!(cache.pinned_len(), 0);
    }

    #[test]
    fn a_video_err_refuses_with_the_clients_text() {
        // vision.py 470-473 on the dynamic path.
        let cache = cache();
        let jobs = [MediaJob::Video(
            b"clip",
            VideoOptions {
                max_tokens: 8192,
                fps: None,
                max_frames: None,
            },
        )];
        let error = cache.encode_media_with(&jobs, &mut VideoRefusing).unwrap_err();
        assert_eq!(
            error.to_string(),
            "the video could not be read: FFmpeg cannot open the video"
        );
        assert_eq!(cache.pinned_len(), 0);
        assert!(std::fs::read_dir(cache.dir()).unwrap().next().is_none());
    }
}
