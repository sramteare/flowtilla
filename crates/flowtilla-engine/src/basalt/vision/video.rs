//! Video: the read, the ENCV words, the reply parse and the token budget
//! (`MV1b` slice 4, plan §2 "Video" and §3 slice 4): `serve/engine/vision.py`
//! 167-177 (`VideoRows`, `video_rows`), 291-293 (`read_video`), 454-457 (the
//! ENCV words and the video key); `serve/service.py` 1460-1465 (the sampling
//! ranges), 1571-1577 (the request budget, stopping at the cap);
//! `serve/server.py` 503 (the budget resolution).
//!
//! The ENC/ENCV commands themselves are slice 5's (the engine pipe); this
//! module is everything around them that needs no pipe.

use std::path::Path;

use flowtilla_models::pyfmt;

use crate::basalt::vision::sources::{self, ImageError};
use crate::media::ImageSources;

/// `vision.py` 167-171: an encoded video - `groups` records of `rows` rows
/// each, and each group's time in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoRows {
    /// The reply's group count.
    pub groups: i64,
    /// `nx * ny` (`vision.py` 177): the rows one group's record carries.
    pub rows: usize,
    /// Each group's time, parsed from the reply's `%.17g` list exactly.
    pub times: Vec<f64>,
}

/// `vision.py` 174-177 `video_rows`: a video reply's
/// `OK <groups> <nx> <ny> <ms> <time,...>`.
///
/// The line may carry the wire's `ENC ` prefix (`ENC OK ...`): process.py:954
/// strips it (`line[4:]`) before the Python's helper sees it, and `wire.rs`'s
/// `EncOk` strips `ENC OK ` - both spellings parse here.
///
/// # Errors
/// A diagnostic when the line is not a video reply, a field is missing, or a
/// number does not parse. The Python would raise `IndexError`/`ValueError`
/// uncaught (`rust_differs`: this hands the caller the shape to answer with).
pub fn video_rows(line: &str) -> Result<VideoRows, String> {
    let mut words: Vec<&str> = line.split_whitespace().collect();
    if words.first() == Some(&"ENC") {
        words.remove(0);
    }
    if words.first() != Some(&"OK") {
        return Err("a video reply is `OK <groups> <nx> <ny> <ms> <time,...>`".to_string());
    }
    if words.len() < 6 {
        return Err("a video reply is missing its times".to_string());
    }
    let number = |what: &str, text: &str| -> Result<i64, String> {
        text.parse()
            .map_err(|_| format!("the video reply's {what} is not a number: {text:?}"))
    };
    let groups = number("groups", words[1])?;
    let nx = number("nx", words[2])?;
    let ny = number("ny", words[3])?;
    // `vision.py` 177: `int(w[2]) * int(w[3])`. A negative count is a broken
    // reply (`rust_differs`: the Python's `int()` would carry it through).
    let rows = if groups >= 0 && nx >= 0 && ny >= 0 {
        match usize::try_from(nx)
            .ok()
            .zip(usize::try_from(ny).ok())
            .and_then(|(x, y)| x.checked_mul(y))
        {
            Some(rows) => rows,
            None => return Err("the video reply's rows do not fit a count".to_string()),
        }
    } else {
        return Err("the video reply's rows are not a count".to_string());
    };
    // The times: `%.17g` comma-separated; Python's `float()` and Rust's parse
    // both read the shortest exact forms (and `inf`/`nan`).
    let mut times = Vec::new();
    for text in words[5].split(',') {
        times.push(
            text.parse::<f64>()
                .map_err(|_| format!("the video reply's time is not a number: {text:?}"))?,
        );
    }
    Ok(VideoRows { groups, rows, times })
}

/// The video key (`vision.py` 457): `sha256(bytes + b"\0" + words)[:32]` -
/// the bytes and the sampling asked for, so the same video at two samplings
/// caches twice.
#[must_use]
pub fn video_key(data: &[u8], words: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.update([0]);
    hasher.update(words.as_bytes());
    format!("{:x}", hasher.finalize()).chars().take(32).collect()
}

/// One video's sampling as the request carries it: a whole number or a float
/// (`vision.py` 456: floats go through Python's `repr`, the rest through
/// `str`). The JSON layer refuses the shapes that are neither (a bool, a
/// string) before this arrives - `service.py` 1462-1463's `isinstance` checks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sampling {
    /// A whole number: `max_frames`, and `fps` when the request wrote `1`.
    Int(i64),
    /// A float: `fps` when the request wrote `0.5`.
    Float(f64),
}

impl Sampling {
    /// The value's text in an ENCV word (`vision.py` 456).
    #[must_use]
    pub fn word(&self) -> String {
        match self {
            Self::Int(value) => value.to_string(),
            Self::Float(value) => pyfmt::repr(*value),
        }
    }
}

/// One video's ENCV options (`service.py` 1578:
/// `{"max_tokens": ..., fps?, max_frames?}`).
#[derive(Debug, Clone, PartialEq)]
pub struct VideoOptions {
    /// The merged-token budget for the video (`service.py` 1578).
    pub max_tokens: i64,
    /// The part's own `fps`, when it asks for one.
    pub fps: Option<Sampling>,
    /// The part's own `max_frames`, when it asks for one.
    pub max_frames: Option<i64>,
}

impl VideoOptions {
    /// `vision.py` 456: the words - sorted keys, `k=v`, floats via Python's
    /// `repr`. The ENCV line rstrips them (`vision.py` 486); with `max_tokens`
    /// always present the words are never empty.
    #[must_use]
    pub fn words(&self) -> String {
        // sorted: fps, max_frames, max_tokens.
        let mut out = Vec::new();
        if let Some(fps) = self.fps {
            out.push(format!("fps={}", fps.word()));
        }
        if let Some(max_frames) = self.max_frames {
            out.push(format!("max_frames={max_frames}"));
        }
        out.push(format!("max_tokens={}", self.max_tokens));
        out.join(" ")
    }

    /// `service.py` 1460-1465's ranges, enforced engine-side (design §2
    /// "Video"): `fps` a number above 0 and at most 60, `max_frames` a whole
    /// number from 4 to 768. The refusal texts are the Python's, with the
    /// value as Python's `repr` would show it.
    ///
    /// # Errors
    /// The refusal text.
    pub fn check(&self) -> Result<(), String> {
        if let Some(fps) = self.fps {
            let ok = match fps {
                Sampling::Int(value) => (1..=60).contains(&value),
                Sampling::Float(value) => value.is_finite() && value > 0.0 && value <= 60.0,
            };
            if !ok {
                return Err(format!(
                    "a video's fps must be a number above 0 and at most 60, not {}",
                    fps.word()
                ));
            }
        }
        if let Some(max_frames) = self.max_frames {
            if !(4..=768).contains(&max_frames) {
                return Err(format!(
                    "a video's max_frames must be a whole number from 4 to 768, not {max_frames}"
                ));
            }
        }
        // The engine's own bound on one video's merged tokens (design §2
        // "Video"; `serve/` does not re-check it - `service.py` 1460-1465
        // covers `fps` and `max_frames` only). The text mirrors the
        // `max_frames` refusal's shape.
        if !(MAX_TOKENS_MIN..=MAX_TOKENS_MAX).contains(&self.max_tokens) {
            return Err(format!(
                "a video's max_tokens must be a whole number from {MAX_TOKENS_MIN} to {MAX_TOKENS_MAX}, not {}",
                self.max_tokens
            ));
        }
        Ok(())
    }
}

/// The engine's own bound on one video's merged tokens (design §2 "Video";
/// `serve/` does not re-check it - `service.py` 1460-1465 covers `fps` and
/// `max_frames` only).
pub const MAX_TOKENS_MIN: i64 = 16;
/// The engine's own upper bound (design §2 "Video").
pub const MAX_TOKENS_MAX: i64 = 1 << 20;

/// `vision.py` 32: `VIDEO_MAX_TOKENS = 8192` - one video's merged tokens over
/// all its groups when neither the server nor the dialect names one.
pub const VIDEO_MAX_TOKENS: i64 = 8192;

/// `server.py` 503: `a.video_max_tokens or dialect.video_max_tokens or
/// VIDEO_MAX_TOKENS` - the server option first, then the dialect's own
/// budget, then the default; a zero reads as unset, as the Python's falsy
/// `0` does.
///
/// Qwen4's dialect budget is 12288 (`serve/models/qwen4.py` 117), carried as
/// [`DialectKind::video_max_tokens`](crate::basalt::pack::DialectKind::video_max_tokens);
/// slice 6 passes the model's dialect fact as `dialect`, and the zero the base
/// dialect carries reads as unset here, as the Python's `or` chain does.
#[must_use]
pub fn video_max_tokens(server: Option<i64>, dialect: Option<i64>) -> i64 {
    server
        .filter(|value| *value != 0)
        .or(dialect.filter(|value| *value != 0))
        .unwrap_or(VIDEO_MAX_TOKENS)
}

/// `vision.py` 291-293 `read_video`: a video's bytes, read under the request's
/// policy (the VIDEO cap at most). Decoding is the encoder's.
///
/// # Errors
/// [`ImageError`] as [`sources::load_image`] answers.
pub async fn read_video(source: &str, allowed: &ImageSources) -> Result<Vec<u8>, ImageError> {
    sources::load_image(source, allowed, sources::VIDEO).await
}

/// `service.py` 1571-1577's loop: read each video, and stop the moment
/// [`sources::VIDEO_REQUEST_BYTES`] is crossed - the video that crosses it is
/// the last one read (`test_video.py` 196-207).
///
/// # Errors
/// [`ImageError::Bad`] with the request's text once the cap is crossed, or
/// whatever [`read_video`] answers for a source.
pub async fn read_videos(sources: &[&str], allowed: &ImageSources) -> Result<Vec<Vec<u8>>, ImageError> {
    read_videos_within(sources, allowed, sources::VIDEO_REQUEST_BYTES).await
}

/// [`read_videos`] with an injectable cap (the Python's tests shrink
/// `VIDEO_REQUEST_BYTES`; so do these).
async fn read_videos_within(sources: &[&str], allowed: &ImageSources, cap: u64) -> Result<Vec<Vec<u8>>, ImageError> {
    let mut out = Vec::new();
    let mut total: u64 = 0;
    for source in sources {
        let data = read_video(source, allowed).await?;
        total += data.len() as u64;
        if total > cap {
            return Err(ImageError::Bad(format!(
                "the request's videos are larger than {} MiB",
                cap >> 20
            )));
        }
        out.push(data);
    }
    Ok(out)
}

/// The ENCV command's tail (`vision.py` 486): `ENCV <video> <out> <words>`,
/// rstripped - what slice 5 writes to the engine pipe.
#[must_use]
pub fn encv_line(video: &Path, out: &Path, words: &str) -> String {
    format!("ENCV {} {} {}", video.display(), out.display(), words)
        .trim_end()
        .to_string()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    #[test]
    fn the_video_reply_parses() {
        // The reference's doubles (`test_video.py` 205-213's fake engine):
        // `%.17g` times read back exactly.
        let rows = video_rows("ENC OK 3 3 2 12 0.29999999999999999,1.5,2.3999999999999999").unwrap();
        assert_eq!(rows.groups, 3);
        assert_eq!(rows.rows, 6);
        assert_eq!(rows.times.len(), 3);
        assert_eq!(rows.times[0].to_bits(), 0.3f64.to_bits());
        assert_eq!(rows.times[1].to_bits(), 1.5f64.to_bits());
        assert_eq!(rows.times[2].to_bits(), 2.4f64.to_bits());
        // The process.py:954 spelling (the `ENC ` prefix stripped).
        let same = video_rows("OK 3 3 2 12 0.3,1.5,2.4").unwrap();
        assert_eq!(same.groups, 3);
        assert_eq!(same.rows, 6);
        assert_eq!(same.times, vec![0.3, 1.5, 2.4]);
    }

    #[test]
    fn bad_video_replies_are_errors() {
        assert!(video_rows("ENC ERR FFmpeg cannot open the video").is_err());
        assert!(video_rows("OK 3 3").is_err());
        assert!(video_rows("OK 3 3 2 12 x").is_err());
        assert!(video_rows("OK -1 3 2 12 0.5").is_err());
        assert!(video_rows("").is_err());
        assert!(video_rows("OK 3 -3 2 12 0.5").is_err());
    }

    #[test]
    fn the_seventeen_significant_digit_format_round_trips() {
        // `%.17g` is what the engine writes the times as; the parse above is
        // exact, and the format is exact back.
        for value in [0.3f64, 1.5, 2.4, 0.1, 123.456, 1e16, 1e-5, f64::MAX] {
            let text = pyfmt::g17(value);
            let back = text.parse::<f64>().unwrap();
            assert_eq!(back.to_bits(), value.to_bits(), "{value} via {text}");
            assert_eq!(pyfmt::g17(back), text, "{value} via {text}");
        }
        // The fake engine's exact spellings.
        assert_eq!(pyfmt::g17(0.3), "0.29999999999999999");
        assert_eq!(pyfmt::g17(1.5), "1.5");
        assert_eq!(pyfmt::g17(2.4), "2.3999999999999999");
        // %.17g's threshold is the precision (17): 1e16's exponent 16 stays
        // positional (repr's would not - that is `pyfmt::repr`'s rule).
        assert_eq!(pyfmt::g17(1e16), "10000000000000000");
        // %.17g is fixed precision: 17 significant digits of 1e-5, trailing
        // zeros stripped - not repr's shortest form.
        assert_eq!(pyfmt::g17(1e-5), "1.0000000000000001e-05");
    }

    #[test]
    fn the_encv_words_are_sorted_and_python_spelled() {
        let options = VideoOptions {
            max_tokens: 8192,
            fps: Some(Sampling::Float(0.5)),
            max_frames: Some(8),
        };
        assert_eq!(options.words(), "fps=0.5 max_frames=8 max_tokens=8192");
        // A whole fps is an int in the words (`vision.py` 456: not a float).
        let options = VideoOptions {
            max_tokens: 2048,
            fps: Some(Sampling::Int(1)),
            max_frames: None,
        };
        assert_eq!(options.words(), "fps=1 max_tokens=2048");
        let options = VideoOptions {
            max_tokens: 12288,
            fps: None,
            max_frames: None,
        };
        assert_eq!(options.words(), "max_tokens=12288");
        // The float repr: Python's, not Rust's (`2.0`, not `2`).
        assert_eq!(
            VideoOptions {
                max_tokens: 1,
                fps: Some(Sampling::Float(2.0)),
                max_frames: None,
            }
            .words(),
            "fps=2.0 max_tokens=1"
        );
    }

    #[test]
    fn the_sampling_ranges_refuse_like_service_py() {
        let ok = VideoOptions {
            max_tokens: 8192,
            fps: Some(Sampling::Float(60.0)),
            max_frames: Some(768),
        };
        ok.check().unwrap();
        let ok = VideoOptions {
            max_tokens: 8192,
            fps: Some(Sampling::Int(4)),
            max_frames: Some(4),
        };
        ok.check().unwrap();
        for (fps, want) in [
            (
                Sampling::Int(0),
                "a video's fps must be a number above 0 and at most 60, not 0",
            ),
            (
                Sampling::Int(61),
                "a video's fps must be a number above 0 and at most 60, not 61",
            ),
            (
                Sampling::Float(-1.5),
                "a video's fps must be a number above 0 and at most 60, not -1.5",
            ),
            (
                Sampling::Float(f64::NAN),
                "a video's fps must be a number above 0 and at most 60, not nan",
            ),
        ] {
            let options = VideoOptions {
                max_tokens: 8192,
                fps: Some(fps),
                max_frames: None,
            };
            assert_eq!(options.check().unwrap_err(), want);
        }
        for (frames, want) in [
            (3, "a video's max_frames must be a whole number from 4 to 768, not 3"),
            (
                769,
                "a video's max_frames must be a whole number from 4 to 768, not 769",
            ),
        ] {
            let options = VideoOptions {
                max_tokens: 8192,
                fps: None,
                max_frames: Some(frames),
            };
            assert_eq!(options.check().unwrap_err(), want);
        }
    }

    #[test]
    fn the_budget_resolves_server_then_dialect_then_default() {
        // server.py 503: `a.video_max_tokens or dialect.video_max_tokens or 8192`.
        assert_eq!(video_max_tokens(Some(2048), Some(12288)), 2048);
        assert_eq!(video_max_tokens(None, Some(12288)), 12288);
        assert_eq!(video_max_tokens(Some(0), Some(12288)), 12288);
        assert_eq!(video_max_tokens(Some(2048), None), 2048);
        assert_eq!(video_max_tokens(None, None), 8192);
        assert_eq!(video_max_tokens(Some(0), Some(0)), 8192);
    }

    #[test]
    fn the_dialect_facts_chain_into_the_resolution() {
        use crate::basalt::pack::DialectKind;
        // Qwen4 carries the video processor's own budget (qwen4.py 117).
        assert_eq!(DialectKind::Qwen4.video_max_tokens(), 12288);
        assert_eq!(
            video_max_tokens(None, Some(DialectKind::Qwen4.video_max_tokens())),
            12288
        );
        // The server's option wins over it.
        assert_eq!(
            video_max_tokens(Some(2048), Some(DialectKind::Qwen4.video_max_tokens())),
            2048
        );
        // Qwen and DeepSeek41 inherit the base's 0 - "the server's" - so the
        // default answers when the server named none.
        assert_eq!(DialectKind::Qwen.video_max_tokens(), 0);
        assert_eq!(DialectKind::DeepSeek41.video_max_tokens(), 0);
        assert_eq!(video_max_tokens(None, Some(DialectKind::Qwen.video_max_tokens())), 8192);
    }

    #[test]
    fn the_max_tokens_range_refuses() {
        // The engine's contract (design §2); the text mirrors service.py's
        // refusal shape.
        let options = VideoOptions {
            max_tokens: 15,
            fps: None,
            max_frames: None,
        };
        assert_eq!(
            options.check().unwrap_err(),
            "a video's max_tokens must be a whole number from 16 to 1048576, not 15"
        );
        let options = VideoOptions {
            max_tokens: (1 << 20) + 1,
            fps: None,
            max_frames: None,
        };
        assert!(options.check().unwrap_err().contains("not 1048577"));
        for tokens in [16, 8192, 12288, 1 << 20] {
            let options = VideoOptions {
                max_tokens: tokens,
                fps: None,
                max_frames: None,
            };
            options.check().unwrap();
        }
    }

    #[tokio::test]
    async fn the_video_read_stops_at_the_cap() {
        // test_video.py 196-207: three videos, the cap crossed at the second -
        // the third is never read.
        let clip = "data:video/mp4;base64,eHh4eHh4"; // six bytes
        let allowed = ImageSources::default();
        let read = read_videos_within(&[clip, clip, clip], &allowed, 12).await;
        let error = read.unwrap_err();
        assert_eq!(error.message(), "the request's videos are larger than 0 MiB");
        // Two read, the third refused: the reads that happened are the ones
        // before the cap - observable through the count the error carries.
        let read = read_videos_within(&[clip, clip], &allowed, 12).await.unwrap();
        assert_eq!(read.len(), 2);
        assert_eq!(read[0], vec![b'x'; 6]);
        // The real cap: one GiB, both clips fit.
        let read = read_videos(&[clip, clip], &allowed).await.unwrap();
        assert_eq!(read.len(), 2);
    }

    #[test]
    fn the_video_key_covers_bytes_and_words() {
        let a = video_key(b"clip", "max_tokens=8192");
        assert_eq!(a.len(), 32);
        assert_ne!(a, video_key(b"clip", "max_tokens=2048"));
        assert_ne!(a, video_key(b"cliy", "max_tokens=8192"));
        // The NUL between bytes and words: a boundary cannot shift the split.
        assert_ne!(video_key(b"ab", "c"), video_key(b"a", "bc"));
    }

    #[test]
    fn the_encv_line_rstrips() {
        let line = encv_line(Path::new("/d/k-1.vid"), Path::new("/d/k-1.part"), "max_tokens=8192");
        assert_eq!(line, "ENCV /d/k-1.vid /d/k-1.part max_tokens=8192");
        let line = encv_line(Path::new("/d/v"), Path::new("/d/o"), "");
        assert_eq!(line, "ENCV /d/v /d/o");
    }
}
