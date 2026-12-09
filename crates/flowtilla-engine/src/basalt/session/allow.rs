//! The silence allowance and the 10 s heartbeat, as one struct (design `logs/briefs/DESIGN-session-core.md`,
//! "allow.rs"): the time the engine is allowed to say nothing, and how every line moves it.
//!
//! Python keeps these as locals of `_solo`/`_control` (process.py:2050-2116, 1076-1094); here they are state the
//! glue walks with [`Now`](super::Now) values.  All times are f64 seconds exactly as Python's `time.monotonic()`
//! differences: [`Now`] is a [`Duration`] and every conversion is written out.

use super::Now;

/// The engine may hold its silence this long before the watchdog ends it (process.py:73-74);
/// `ProcessEngine.silence_s` overrides it and `0.0` waits forever (process.py:2050).
pub const ENGINE_SILENCE_S: f64 = 300.0;

/// The first allowance counts a prompt of at most this many tokens (process.py:76).
pub const PP_CHUNK_MAX: i64 = 32768;

/// ... and reads them at this floor rate, tokens per second (process.py:81).
pub const PP_FLOOR_TOK_S: f64 = 50.0;

/// A `PP` may take this many times the previous chunk's time (process.py:82).
pub const PP_SLACK: f64 = 3.0;

/// Seconds of quiet after which the HTTP stream gets a heartbeat (process.py:2077-2079).
pub const HEARTBEAT_S: f64 = 10.0;

/// The silence allowance of one read: what [`Allowance::expired`] compares against, and what resets it.
///
/// The clock is never read inside: every move takes the [`Now`] the glue has.  A `0.0` allowance means wait
/// forever (process.py:2050, 1076).
#[derive(Clone, Debug, PartialEq)]
pub struct Allowance {
    /// `silence` in Python: `float(silence_s or 0)` (process.py:2050, 1076).
    silence: f64,
    /// `allow` (process.py:2051, 1077).
    allow: f64,
    /// `heard`: when any line last arrived (process.py:2052, 2077).
    heard: f64,
    /// `beat`: when the heartbeat was last due and sent (process.py:2053, 2077-2079).
    beat: f64,
    /// `read_to`: tokens the last `PP`/`RESUME` counted through (process.py:2052, 2095, 2126, 1143).
    read_to: i64,
}

impl Allowance {
    /// The solo read's allowance (process.py:2050-2052): `silence + min(prompt_len, PP_CHUNK_MAX) / PP_FLOOR_TOK_S`
    /// when `silence_s > 0`, else `0.0` — wait forever.
    ///
    /// `now` is the instant the command went out: Python stamps `heard, read_to = time.monotonic(), 0` and
    /// `beat = heard` right after the send (process.py:2052-2053, 2144), so the first heartbeat and the first
    /// silence check run from the send, not from zero.
    #[must_use]
    pub fn solo(silence_s: f64, prompt_len: i64, now: Now) -> Self {
        Self::start(silence_s, prompt_len, now)
    }

    /// The batch control read's allowance (process.py:1076-1079) — the same formula and the same stamping as
    /// [`Allowance::solo`] (process.py:2051-2053, 1079).
    #[must_use]
    pub fn control(silence_s: f64, prompt_len: i64, now: Now) -> Self {
        Self::start(silence_s, prompt_len, now)
    }

    fn start(silence_s: f64, prompt_len: i64, now: Now) -> Self {
        let cap = capped_secs(prompt_len);
        Self {
            silence: silence_s,
            allow: if silence_s > 0.0 {
                silence_s + cap / PP_FLOOR_TOK_S
            } else {
                0.0
            },
            heard: now.0.as_secs_f64(),
            beat: now.0.as_secs_f64(),
            read_to: 0,
        }
    }

    /// A `T` line: the answer has begun, the allowance is the plain silence again (process.py:2080-2081).
    pub fn on_token(&mut self) {
        self.allow = self.silence;
    }

    /// A well-formed `PT <n> <max_new>` line (process.py:2084-2089): the text counted `counted` tokens, so the
    /// first chunk may take their floor time — the initial formula again, over `counted` (wire.rs parsed the
    /// digits, [`EngineLine::Pt`](super::super::wire::EngineLine::Pt)).
    pub fn on_pt(&mut self, counted: i64) {
        let cap = capped_secs(counted);
        self.allow = if self.silence > 0.0 {
            self.silence + cap / PP_FLOOR_TOK_S
        } else {
            0.0
        };
    }

    /// A well-formed `PP` line at read position `read_pos`, with `rate` the engine's own `tok/s` or `0.0`
    /// (process.py:2093-2099): the chunk since the last note may take [`PP_SLACK`] times its own time, never
    /// less than the silence.
    pub fn on_pp(&mut self, read_pos: i64, rate: f64) {
        let chunk = read_pos - self.read_to;
        self.read_to = read_pos;
        if self.silence > 0.0 && rate > 0.0 && chunk > 0 {
            let chunk_f = f64::from(i32::try_from(chunk).unwrap_or(0));
            self.allow = self.silence.max(PP_SLACK * chunk_f / rate);
        }
    }

    /// A `RESUME <n>` line: the first chunk starts after the `n` reused tokens (process.py:2123-2128, 1139-1143).
    pub fn on_resume(&mut self, n: i64) {
        self.read_to = n;
    }

    /// Any line counts as output: `heard` and `beat` move to `now` (process.py:2077).
    pub fn heard(&mut self, now: Now) {
        let t = now.0.as_secs_f64();
        self.heard = t;
        self.beat = t;
    }

    /// True when the engine has owed an answer since [`Allowance::expired`] first said yes.
    ///
    /// Solo compares against `heard` alone (`progress_at: None`, process.py:2064-2068 — the raise at the
    /// deadline and the re-check before a heartbeat use the same `heard + allow`).  The batch passes the
    /// engine's `batch_progress` as `progress_at`: the window runs from the later of the two
    /// (process.py:1083).  `allow == 0.0` never expires (process.py:1076, 1083, 2050).
    #[must_use]
    pub fn expired(&self, now: Now, progress_at: Option<Now>) -> bool {
        self.allow > 0.0 && now.0.as_secs_f64() >= self.baseline(progress_at) + self.allow
    }

    /// Seconds of quiet up to `now` — the `{:.0f}` figure of Python's silent message
    /// (process.py:2065, 2149).
    #[must_use]
    pub fn quiet(&self, now: Now) -> f64 {
        now.0.as_secs_f64() - self.heard
    }

    /// The instant the next [`HEARTBEAT_S`] heartbeat is due: `beat + 10.0` (process.py:2077-2079).
    #[must_use]
    pub fn beat_deadline(&self) -> Now {
        Now(std::time::Duration::from_secs_f64(self.beat + HEARTBEAT_S))
    }

    /// The instant [`Allowance::expired`] first says yes; `None` when the allowance is `0.0` and the wait is
    /// forever (invariant 5: the glue's `deadline()` is never later than the real expiry).
    #[must_use]
    pub fn deadline(&self, progress_at: Option<Now>) -> Option<Now> {
        if self.allow > 0.0 {
            Some(Now(std::time::Duration::from_secs_f64(
                self.baseline(progress_at) + self.allow,
            )))
        } else {
            None
        }
    }

    /// True when [`HEARTBEAT_S`] passed since the last beat (process.py:2077).
    #[must_use]
    pub fn beat_due(&self, now: Now) -> bool {
        now.0.as_secs_f64() - self.beat >= HEARTBEAT_S
    }

    /// The heartbeat went out at `now` (process.py:2078).
    pub fn beat(&mut self, now: Now) {
        self.beat = now.0.as_secs_f64();
    }

    /// The live `allow` in seconds (`0.0`: wait forever).
    #[must_use]
    pub fn allow(&self) -> f64 {
        self.allow
    }

    fn baseline(&self, progress_at: Option<Now>) -> f64 {
        match progress_at {
            Some(p) => self.heard.max(p.0.as_secs_f64()),
            None => self.heard,
        }
    }
}

/// Python's `min(n, PP_CHUNK_MAX) / PP_FLOOR_TOK_S` (process.py:2051, 2087): the cap as an exact `f64` —
/// clamped below the `i32` bound the cap itself imposes, and a count past `i32` is past any engine's context.
fn capped_secs(n: i64) -> f64 {
    f64::from(i32::try_from(n.min(PP_CHUNK_MAX)).unwrap_or(0))
}
