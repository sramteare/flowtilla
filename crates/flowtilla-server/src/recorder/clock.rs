//! The recorder's UTC clock: the ISO 8601 `start` stamp, the per-day file
//! name and the date arithmetic the retention rules need (`RC1b`).
//!
//! `tools/recorder/recorder.py` reads its time off `datetime`/`time`; this
//! crate adds no date crate, so the two figures the record needs are computed
//! from `SystemTime` by hand:
//!
//! * [`iso_ms`] is Python's `iso_ms` (`recorder.py` 30-31):
//!   `%Y-%m-%dT%H:%M:%S` plus `.%03dZ` of the millisecond;
//! * [`day_name`] is `start_dt.strftime('%Y-%m-%d')`, the per-day file's
//!   `YYYY-MM-DD` stem;
//! * [`days_from_civil`]/[`civil_from_days`] are Howard Hinnant's civil-date
//!   algorithms, which turn a UTC calendar date into the day count since
//!   1970-01-01 and back. The retention rules compare dates by that day count
//!   (`recorder.py`'s `expire` compares `datetime.date` objects; a day count is
//!   the same comparison as an integer).
//!
//! Every figure is UTC, as the record's `start` is UTC (`recorder.py`
//! `utc_now`).

/// The seconds in a day.
const SECS_PER_DAY: u64 = 86_400;

/// Today's UTC calendar date `(year, month, day)` - the `utc_now().date()` of
/// `recorder.py`'s `expire`, the day the retention rules measure age and the
/// "never today's file" bound against.
#[must_use]
pub fn today() -> (i64, u32, u32) {
    let (secs, _) = now_utc();
    let (year, month, day, _, _, _) = utc_from_secs(secs);
    (year, month, day)
}

/// The current UTC time as (seconds since the unix epoch, milliseconds).
///
/// A `SystemTime` before the epoch - a clock set before 1970, which a serving
/// machine never has - reads as the epoch rather than panicking, as the record
/// is still a valid (if wrong) stamp; the server refuses to start on a clock
/// this far off long before a request is recorded.
#[must_use]
pub fn now_utc() -> (u64, u32) {
    let since = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    (since.as_secs(), since.subsec_millis())
}

/// Python's `iso_ms` (`recorder.py` 30-31): `%Y-%m-%dT%H:%M:%S.%03dZ`, the
/// milliseconds from the sub-second part. `secs` is seconds since the epoch and
/// `millis` the milliseconds of that second (0-999).
#[must_use]
pub fn iso_ms(secs: u64, millis: u32) -> String {
    let (year, month, day, hour, minute, second) = utc_from_secs(secs);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

/// The per-day file's stem for a request that started at `secs`:
/// `%Y-%m-%d`, the UTC date (`recorder.py` `Recorder.write`'s
/// `start_dt.strftime('%Y-%m-%d')`).
#[must_use]
pub fn day_name(secs: u64) -> String {
    let (year, month, day, _, _, _) = utc_from_secs(secs);
    format!("{year:04}-{month:02}-{day:02}")
}

/// The UTC calendar time of `secs` since the epoch:
/// `(year, month, day, hour, minute, second)`.
#[must_use]
pub fn utc_from_secs(secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let days = i64::try_from(secs / SECS_PER_DAY).unwrap_or(i64::MAX);
    let second_of_day = secs % SECS_PER_DAY;
    let (year, month, day) = civil_from_days(days);
    (
        year,
        month,
        day,
        u32::try_from(second_of_day / 3600).unwrap_or(u32::MAX),
        u32::try_from((second_of_day % 3600) / 60).unwrap_or(u32::MAX),
        u32::try_from(second_of_day % 60).unwrap_or(u32::MAX),
    )
}

/// Parse a per-day file stem (`YYYY-MM-DD`) into a validated UTC date, the
/// `datetime.date(int(...), int(...), int(...))` of `list_record_files`
/// (`recorder.py` 84-87): the shape is exactly four-two-two digits joined by
/// hyphens, and the date must be a real one (a month of 13 or a February 30 is
/// `None`, as Python's `ValueError` skip is). The `.jsonl` suffix is not part of
/// the stem here; [`parse_day_file`] checks the whole file name.
#[must_use]
pub fn parse_day(stem: &str) -> Option<(i64, u32, u32)> {
    let bytes = stem.as_bytes();
    // `^(\d{4})-(\d{2})-(\d{2})$`: ten bytes, hyphens at 4 and 7, digits
    // everywhere else.
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return None;
    }
    for (index, byte) in bytes.iter().enumerate() {
        if index == 4 || index == 7 {
            continue;
        }
        if !byte.is_ascii_digit() {
            return None;
        }
    }
    let year: i64 = stem.get(0..4)?.parse().ok()?;
    let month: u32 = stem.get(5..7)?.parse().ok()?;
    let day: u32 = stem.get(8..10)?.parse().ok()?;
    // `datetime.date` takes years 1..=9999; the four-digit shape still admits
    // `0000`, which Python rejects and this must skip as retention does.
    if !(1..=9999).contains(&year) || day < 1 || day > days_in_month(year, month) {
        return None;
    }
    Some((year, month, day))
}

/// Parse a per-day file NAME (`YYYY-MM-DD.jsonl`, `recorder.py`'s `DATE_RE`)
/// into its validated date. A name that is not date-shaped, or is date-shaped
/// but not a real date, is `None` - every other file in the store is ignored by
/// the retention walk, exactly as `list_record_files`'s `DATE_RE.match` skip is.
#[must_use]
pub fn parse_day_file(name: &str) -> Option<(i64, u32, u32)> {
    let stem = name.strip_suffix(".jsonl")?;
    parse_day(stem)
}

/// The day count since 1970-01-01 of a UTC calendar date (Hinnant's
/// `days_from_civil`). The retention rules compare two dates by this count.
#[must_use]
pub fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let year = year - i64::from(month <= 2);
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let year_of_era = year - era * 400;
    let month_of_era = i64::from(if month > 2 { month - 3 } else { month + 9 });
    let day_of_year = (153 * month_of_era + 2) / 5 + i64::from(day) - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

/// The HTTP-date form of `secs` since the epoch (IMF-fixdate, as hyper writes
/// the response `date` header: `Thu, 17 Dec 2026 19:18:00 GMT`). Hyper's h1
/// encoder appends this header to a response that has none; the recorder's
/// record includes it as sent.
#[must_use]
pub fn http_date(secs: u64) -> String {
    const WEEKDAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let days = i64::try_from(secs / SECS_PER_DAY).unwrap_or(i64::MAX);
    let second_of_day = secs % SECS_PER_DAY;
    let (year, month, day) = civil_from_days(days);
    let weekday = usize::try_from((days + 4).rem_euclid(7)).unwrap_or(0);
    let month_name = MONTHS
        .get(usize::try_from(month).unwrap_or(0).saturating_sub(1))
        .copied()
        .unwrap_or("Jan");
    let weekday_name = WEEKDAYS.get(weekday).copied().unwrap_or("Thu");
    format!(
        "{weekday_name}, {day:02} {month_name} {year:04} {:02}:{:02}:{:02} GMT",
        second_of_day / 3600,
        (second_of_day % 3600) / 60,
        second_of_day % 60
    )
}

/// The UTC calendar date of a day count since 1970-01-01 (Hinnant's
/// `civil_from_days`), the inverse of [`days_from_civil`].
#[must_use]
pub fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let shifted = days + 719_468;
    let era = if shifted >= 0 { shifted } else { shifted - 146_096 } / 146_097;
    let day_of_era = shifted - era * 146_097;
    let year_of_era = (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_of_era = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_of_era + 2) / 5 + 1;
    let month = if month_of_era < 10 {
        month_of_era + 3
    } else {
        month_of_era - 9
    };
    (
        if month <= 2 { year + 1 } else { year },
        u32::try_from(month).unwrap_or(0),
        u32::try_from(day).unwrap_or(0),
    )
}

/// The days in a UTC month, leap years included (`datetime.date`'s own bound).
#[must_use]
pub fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap(year) => 29,
        2 => 28,
        _ => 0,
    }
}

/// A leap year on the Gregorian calendar (`datetime`'s rule).
#[must_use]
pub fn is_leap(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}
