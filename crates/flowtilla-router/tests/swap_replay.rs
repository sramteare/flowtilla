//! P6.5 replay: how many swaps each swap policy would have made on a day
//! of real swap events, replayed through `busy_pick`.
//!
//! The ignored test reads the events file named by `FLOWTILLA_REPLAY_EVENTS`
//! (JSON Lines, one swap event per line) and prints, per restart segment,
//! the actual swaps and the swaps each policy would have made. It is
//! ignored so the normal gate never runs it: run it by hand with
//! `--ignored --nocapture`.
//!
//! The events carry no token counts, so a resident's `cached_tokens` in
//! the simulation is a proxy: the whole seconds since its simulated load
//! (conversations pile up while a model is resident). The printed output
//! says the same. Every other resident fact is fixed (`running: 0`,
//! `queued: 0`, no conflict, no hold), so the two policies differ only
//! through that proxy and the simulated streak book.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use flowtilla_router::core::types::{ModelId, PlacementId};
use flowtilla_router::swap_policy::{self, Candidate, ResidentFacts, SwapPolicy};

/// Whether an event line marks the start or the end of an operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Start,
    End,
}

/// What an event line did: load a model, or unload one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Load,
    Unload,
}

/// One parsed event line, with the card set and the timestamp decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SwapEvent {
    phase: Phase,
    op: u64,
    kind: Kind,
    model: String,
    cards: BTreeSet<u32>,
    for_model: String,
    timestamp_secs: i64,
    timestamp_raw: String,
}

/// One placement a model was seen loading on, in first-seen order.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ModelPlacement {
    id: PlacementId,
    cards: BTreeSet<u32>,
}

/// What one simulated segment left behind, for the table and the tests.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SimOutcome {
    swaps: usize,
    decisions_with_choice: usize,
    demands: usize,
    residents: Vec<String>,
    streak: BTreeMap<String, u32>,
}

/// A simulated resident: which model, on which cards, loaded when.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SimResident {
    model: ModelId,
    name: String,
    cards: BTreeSet<u32>,
    load_secs: i64,
}

/// The simulated resident set of one segment, driven by one policy.
struct Simulator {
    policy: SwapPolicy,
    ids: BTreeMap<String, ModelId>,
    names: BTreeMap<ModelId, String>,
    placements: BTreeMap<String, Vec<ModelPlacement>>,
    residents: Vec<SimResident>,
    streak: BTreeMap<ModelId, u32>,
    swaps: usize,
    decisions_with_choice: usize,
    demands: usize,
}

/// A required string field of an event line, or `None` when it is absent
/// or not a string.
fn string_field(value: &serde_json::Value, key: &str) -> Option<String> {
    value.get(key).and_then(serde_json::Value::as_str).map(str::to_owned)
}

/// Parse a `"0"` or `"0, 1"` card list into a set of card numbers.
fn parse_cards(text: &str) -> Option<BTreeSet<u32>> {
    if text.trim().is_empty() {
        return None;
    }
    let mut cards = BTreeSet::new();
    for part in text.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return None;
        }
        cards.insert(part.parse::<u32>().ok()?);
    }
    Some(cards)
}

/// Parse exactly two decimal digits, as a date or time field.
fn parse_two_digits(text: &str) -> Option<u32> {
    if text.len() != 2 || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse::<u32>().ok()
}

/// Days in a month, honouring leap years.
fn days_in_month(month: u32, year: i64) -> Option<u32> {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => Some(31),
        4 | 6 | 9 | 11 => Some(30),
        2 => Some(
            if year.rem_euclid(4) == 0 && (year.rem_euclid(100) != 0 || year.rem_euclid(400) == 0) {
                29
            } else {
                28
            },
        ),
        _ => None,
    }
}

/// Days from 1970-01-01 to a civil date (Howard Hinnant's algorithm).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let shifted_year = if month <= 2 { year - 1 } else { year };
    let era = shifted_year.div_euclid(400);
    let year_of_era = shifted_year - era * 400;
    let month_prime = (month + 9) % 12;
    let day_of_year = (153 * month_prime + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + i64::from(day_of_year);
    era * 146_097 + day_of_era - 719_468
}

/// Parse an RFC 3339 UTC timestamp (`...Z`, fractional seconds allowed)
/// into whole seconds since the epoch. Offsets other than `Z` are rejected.
fn parse_timestamp_secs(text: &str) -> Option<i64> {
    let (date_part, time_part) = text.split_once('T')?;
    let (year_text, rest) = date_part.split_once('-')?;
    let (month_text, day_text) = rest.split_once('-')?;
    if year_text.len() != 4 || !year_text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let year = year_text.parse::<i64>().ok()?;
    let month = parse_two_digits(month_text)?;
    let day = parse_two_digits(day_text)?;
    if !(1..=12).contains(&month) || day == 0 || day > days_in_month(month, year)? {
        return None;
    }
    let time_without_zone = time_part.strip_suffix('Z')?;
    let (main_part, fraction) = match time_without_zone.split_once('.') {
        Some((main, fraction)) => (main, Some(fraction)),
        None => (time_without_zone, None),
    };
    if let Some(fraction) = fraction {
        if fraction.is_empty() || !fraction.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
    }
    let (hour_text, rest) = main_part.split_once(':')?;
    let (minute_text, second_text) = rest.split_once(':')?;
    let hour = parse_two_digits(hour_text)?;
    let minute = parse_two_digits(minute_text)?;
    let second = parse_two_digits(second_text)?;
    if hour >= 24 || minute >= 60 || second >= 60 {
        return None;
    }
    Some(days_from_civil(year, month, day) * 86_400 + i64::from(hour * 3_600 + minute * 60 + second))
}

/// Parse one event line. `None` means the line is malformed: bad JSON,
/// a missing or mistyped field, an unknown value, or an undecodable
/// card list or timestamp.
fn parse_event_line(line: &str) -> Option<SwapEvent> {
    let value: serde_json::Value = serde_json::from_str(line).ok()?;
    let phase = match string_field(&value, "event")?.as_str() {
        "start" => Phase::Start,
        "end" => Phase::End,
        _ => return None,
    };
    let op = value.get("op").and_then(serde_json::Value::as_u64)?;
    if op == 0 {
        return None;
    }
    let kind = match string_field(&value, "kind")?.as_str() {
        "load" => Kind::Load,
        "unload" => Kind::Unload,
        _ => return None,
    };
    let model = string_field(&value, "model")?;
    if model.is_empty() {
        return None;
    }
    let cards = parse_cards(&string_field(&value, "cards")?)?;
    let for_model = string_field(&value, "for_model")?;
    if for_model.is_empty() {
        return None;
    }
    let timestamp_raw = string_field(&value, "timestamp")?;
    let timestamp_secs = parse_timestamp_secs(&timestamp_raw)?;
    Some(SwapEvent {
        phase,
        op,
        kind,
        model,
        cards,
        for_model,
        timestamp_secs,
        timestamp_raw,
    })
}

/// Parse every line, keeping only `start` lines and counting the rest of
/// the failures as malformed. Well-formed `end` lines are not kept and
/// are not malformed.
fn parse_lines<'a>(lines: impl Iterator<Item = &'a str>) -> (Vec<SwapEvent>, usize) {
    let mut starts = Vec::new();
    let mut malformed = 0_usize;
    for line in lines {
        match parse_event_line(line) {
            Some(event) if event.phase == Phase::Start => starts.push(event),
            Some(_) => {}
            None => malformed += 1,
        }
    }
    (starts, malformed)
}

/// Split `start` lines into segments at each line with `op == 1` (a router
/// restart, after which residents are empty again). A line with `op == 1`
/// starts a new segment; no empty segment is produced.
fn split_segments(starts: Vec<SwapEvent>) -> Vec<Vec<SwapEvent>> {
    let mut segments: Vec<Vec<SwapEvent>> = Vec::new();
    let mut current: Vec<SwapEvent> = Vec::new();
    for event in starts {
        if event.op == 1 && !current.is_empty() {
            segments.push(std::mem::take(&mut current));
        }
        current.push(event);
    }
    if !current.is_empty() {
        segments.push(current);
    }
    segments
}

/// Each model's placements in a segment: the distinct card sets of its
/// own `load` lines, in first-seen order. All placements are group 0.
/// The events record where each model actually loaded, which reflects
/// the config of that time.
fn placements_for_segment(segment: &[SwapEvent]) -> BTreeMap<String, Vec<ModelPlacement>> {
    let mut placements: BTreeMap<String, Vec<ModelPlacement>> = BTreeMap::new();
    let mut next_id = 1_u64;
    for event in segment {
        if event.kind != Kind::Load {
            continue;
        }
        let entry = placements.entry(event.model.clone()).or_default();
        if entry.iter().any(|placement| placement.cards == event.cards) {
            continue;
        }
        entry.push(ModelPlacement {
            id: PlacementId(next_id),
            cards: event.cards.clone(),
        });
        next_id += 1;
    }
    placements
}

/// The actual swaps in a segment: a `load` of model X counts once when
/// an `unload ... for X` came before it and after X's previous load,
/// however many olds that load ended. Idle unloads (`for_model == "-"`)
/// never count.
fn count_actual_swaps(segment: &[SwapEvent]) -> usize {
    let mut pending: BTreeSet<String> = BTreeSet::new();
    let mut swaps = 0_usize;
    for event in segment {
        match event.kind {
            Kind::Unload => {
                if event.for_model != "-" {
                    pending.insert(event.for_model.clone());
                }
            }
            Kind::Load => {
                if pending.remove(&event.model) {
                    swaps += 1;
                }
            }
        }
    }
    swaps
}

/// Whether two card sets share a card.
fn cards_intersect(first: &BTreeSet<u32>, second: &BTreeSet<u32>) -> bool {
    first.iter().any(|card| second.contains(card))
}

/// Whether a placement is free: its cards intersect no resident's cards.
fn is_free(cards: &BTreeSet<u32>, residents: &[SimResident]) -> bool {
    residents
        .iter()
        .all(|resident| !cards_intersect(cards, &resident.cards))
}

/// The residents whose cards intersect a placement, in load order.
fn victims_for(cards: &BTreeSet<u32>, residents: &[SimResident]) -> Vec<ModelId> {
    residents
        .iter()
        .filter(|resident| cards_intersect(cards, &resident.cards))
        .map(|resident| resident.model)
        .collect()
}

/// The token proxy for a resident: whole seconds since its simulated
/// load, or zero when the demand is not after the load.
fn proxy_tokens(load_secs: i64, now_secs: i64) -> u64 {
    u64::try_from(now_secs.saturating_sub(load_secs)).unwrap_or(0)
}

/// The resident facts the busy pick sees: no load, no conflict, no hold,
/// the token proxy for `cached_tokens`, and the streak book for `streak`.
fn facts_for(residents: &[SimResident], now_secs: i64, streak: &BTreeMap<ModelId, u32>) -> Vec<ResidentFacts> {
    residents
        .iter()
        .map(|resident| ResidentFacts {
            model: resident.model,
            running: 0,
            queued: 0,
            conflicts_head: false,
            hold: false,
            cached_tokens: proxy_tokens(resident.load_secs, now_secs),
            streak: streak.get(&resident.model).copied().unwrap_or(0),
        })
        .collect()
}

/// Whether a busy demand has a choice: at least two candidates have
/// different victim sets, so the policies can disagree.
fn has_choice(candidates: &[Candidate]) -> bool {
    let Some(first) = candidates.first() else {
        return false;
    };
    candidates.len() >= 2 && candidates.iter().any(|candidate| candidate.victims != first.victims)
}

/// Update the streak book exactly as the router does under
/// fewest-tokens: the ended residents gain one, every other resident's
/// entry is removed, and non-residents keep theirs. The residents read
/// here are those standing before the swap.
fn update_streak_book(streak: &mut BTreeMap<ModelId, u32>, residents_before: &[SimResident], victims: &[ModelId]) {
    for resident in residents_before {
        if victims.contains(&resident.model) {
            let entry = streak.entry(resident.model).or_insert(0);
            *entry = entry.saturating_add(1);
        } else {
            streak.remove(&resident.model);
        }
    }
}

impl Simulator {
    /// A fresh simulation for a segment: no residents, no streaks.
    fn new(segment: &[SwapEvent], policy: SwapPolicy) -> Self {
        let mut ids: BTreeMap<String, ModelId> = BTreeMap::new();
        let mut names: BTreeMap<ModelId, String> = BTreeMap::new();
        let mut next_id = 1_u64;
        for event in segment {
            if !ids.contains_key(&event.model) {
                let id = ModelId(next_id);
                next_id += 1;
                ids.insert(event.model.clone(), id);
                names.insert(id, event.model.clone());
            }
        }
        Self {
            policy,
            ids,
            names,
            placements: placements_for_segment(segment),
            residents: Vec::new(),
            streak: BTreeMap::new(),
            swaps: 0,
            decisions_with_choice: 0,
            demands: 0,
        }
    }

    /// Run the whole segment and report what the simulation left behind.
    fn run(&mut self, segment: &[SwapEvent]) -> SimOutcome {
        for event in segment {
            self.step(event);
        }
        SimOutcome {
            swaps: self.swaps,
            decisions_with_choice: self.decisions_with_choice,
            demands: self.demands,
            residents: self.residents.iter().map(|resident| resident.name.clone()).collect(),
            streak: self
                .streak
                .iter()
                .filter_map(|(id, count)| self.names.get(id).map(|name| (name.clone(), *count)))
                .collect(),
        }
    }

    /// One event: a `load` is a demand, an idle `unload` (`for_model`
    /// is `"-"`) removes its model, and an `unload` for a model is
    /// ignored (the simulation makes its own evictions).
    fn step(&mut self, event: &SwapEvent) {
        match event.kind {
            Kind::Load => {
                let Some(&model) = self.ids.get(&event.model) else {
                    return;
                };
                self.demand(event, model);
            }
            Kind::Unload => {
                if event.for_model != "-" {
                    return;
                }
                let Some(&model) = self.ids.get(&event.model) else {
                    return;
                };
                self.residents.retain(|resident| resident.model != model);
            }
        }
    }

    /// A demand for a model: nothing when it is already resident; the
    /// first free placement when one exists; otherwise a busy pick.
    fn demand(&mut self, event: &SwapEvent, model: ModelId) {
        self.demands += 1;
        if self.residents.iter().any(|resident| resident.model == model) {
            return;
        }
        let Some(placements) = self.placements.get(&event.model).cloned() else {
            return;
        };
        if let Some(free) = placements
            .iter()
            .find(|placement| is_free(&placement.cards, &self.residents))
        {
            self.residents.push(SimResident {
                model,
                name: event.model.clone(),
                cards: free.cards.clone(),
                load_secs: event.timestamp_secs,
            });
            return;
        }
        self.busy_load(event, model, &placements);
    }

    /// A busy demand: one candidate per placement, `busy_pick` decides,
    /// its first tied placement wins, its victims end, and the model
    /// loads there. One swap, however many victims.
    fn busy_load(&mut self, event: &SwapEvent, model: ModelId, placements: &[ModelPlacement]) {
        let candidates: Vec<Candidate> = placements
            .iter()
            .map(|placement| Candidate {
                placement: placement.id,
                group: 0,
                step: 0.0,
                victims: victims_for(&placement.cards, &self.residents),
            })
            .collect();
        if has_choice(&candidates) {
            self.decisions_with_choice += 1;
        }
        let facts = facts_for(&self.residents, event.timestamp_secs, &self.streak);
        let Some(pick) = swap_policy::busy_pick(self.policy, &candidates, &facts) else {
            return;
        };
        let Some(winning) = pick.tied.first().copied() else {
            return;
        };
        let Some(candidate) = candidates.iter().find(|candidate| candidate.placement == winning) else {
            return;
        };
        let victims = candidate.victims.clone();
        if matches!(self.policy, SwapPolicy::FewestTokens { .. }) {
            update_streak_book(&mut self.streak, &self.residents, &victims);
        }
        self.residents.retain(|resident| !victims.contains(&resident.model));
        let Some(winning_cards) = placements
            .iter()
            .find(|placement| placement.id == winning)
            .map(|placement| placement.cards.clone())
        else {
            return;
        };
        self.residents.push(SimResident {
            model,
            name: event.model.clone(),
            cards: winning_cards,
            load_secs: event.timestamp_secs,
        });
        self.swaps += 1;
    }
}

/// Simulate one segment under one policy.
fn simulate_segment(segment: &[SwapEvent], policy: SwapPolicy) -> SimOutcome {
    Simulator::new(segment, policy).run(segment)
}

/// Replay the events file named by `FLOWTILLA_REPLAY_EVENTS`, if set.
///
/// Prints one row per segment and a TOTAL row, then the malformed-line
/// count and the proxy statement. With the variable unset it prints one
/// line and passes. Ignored: this is a day-of-data report, not a gate.
#[test]
#[ignore = "replay: set FLOWTILLA_REPLAY_EVENTS and run with --ignored --nocapture"]
fn replay_swap_events() {
    let Some(path) = std::env::var_os("FLOWTILLA_REPLAY_EVENTS") else {
        println!("FLOWTILLA_REPLAY_EVENTS is unset; skipping replay");
        return;
    };
    let path = PathBuf::from(path);
    let content = match fs::read_to_string(&path) {
        Ok(content) => content,
        Err(error) => panic!("cannot read {}: {error}", path.display()),
    };
    let (starts, malformed) = parse_lines(content.lines());
    assert!(!starts.is_empty(), "no start lines in {}", path.display());
    let segments = split_segments(starts);
    println!("segment_start segment_end demands actual_swaps ported_swaps fewest_tokens_swaps decisions_with_choice");
    let mut total_demands = 0_usize;
    let mut total_actual = 0_usize;
    let mut total_ported = 0_usize;
    let mut total_fewest = 0_usize;
    let mut total_decisions = 0_usize;
    for segment in &segments {
        let (Some(first), Some(last)) = (segment.first(), segment.last()) else {
            continue;
        };
        let actual = count_actual_swaps(segment);
        let ported = simulate_segment(segment, SwapPolicy::Ported);
        let fewest = simulate_segment(segment, SwapPolicy::FewestTokens { fairness: 3 });
        println!(
            "{} {} {} {} {} {} {}",
            first.timestamp_raw,
            last.timestamp_raw,
            ported.demands,
            actual,
            ported.swaps,
            fewest.swaps,
            ported.decisions_with_choice,
        );
        total_demands += ported.demands;
        total_actual += actual;
        total_ported += ported.swaps;
        total_fewest += fewest.swaps;
        total_decisions += ported.decisions_with_choice;
    }
    println!("TOTAL - - {total_demands} {total_actual} {total_ported} {total_fewest} {total_decisions}");
    println!("malformed lines: {malformed}");
    println!("proxy: cached_tokens is whole seconds since simulated load (events carry no token counts)");
}

/// Build a `start` event for a unit test from plain pieces.
fn ev(op: u64, kind: &str, model: &str, cards: &str, for_model: &str, timestamp: &str) -> SwapEvent {
    let kind = match kind {
        "load" => Kind::Load,
        "unload" => Kind::Unload,
        other => panic!("test kind {other:?} is not load or unload"),
    };
    SwapEvent {
        phase: Phase::Start,
        op,
        kind,
        model: model.to_owned(),
        cards: match parse_cards(cards) {
            Some(cards) => cards,
            None => panic!("test cards {cards:?} do not parse"),
        },
        for_model: for_model.to_owned(),
        timestamp_secs: match parse_timestamp_secs(timestamp) {
            Some(secs) => secs,
            None => panic!("test timestamp {timestamp:?} does not parse"),
        },
        timestamp_raw: timestamp.to_owned(),
    }
}

/// The placement card sets of a model, as sorted card lists.
fn placement_cards(placements: &BTreeMap<String, Vec<ModelPlacement>>, model: &str) -> Vec<Vec<u32>> {
    placements
        .get(model)
        .map(|list| {
            list.iter()
                .map(|placement| placement.cards.iter().copied().collect())
                .collect()
        })
        .unwrap_or_default()
}

/// Segments split at each `op == 1`, including a segment before the
/// first restart and no empty segment between consecutive restarts.
#[test]
fn segments_split_at_op_one() {
    let starts = vec![
        ev(2, "load", "A", "0", "-", "2026-12-20T00:00:00Z"),
        ev(3, "load", "B", "1", "-", "2026-12-20T00:00:10Z"),
        ev(1, "load", "C", "0", "-", "2026-12-20T00:01:00Z"),
        ev(1, "load", "D", "0", "-", "2026-12-20T00:02:00Z"),
        ev(2, "load", "E", "1", "-", "2026-12-20T00:02:10Z"),
    ];
    let segments = split_segments(starts);
    let lengths: Vec<usize> = segments.iter().map(Vec::len).collect();
    assert_eq!(lengths, vec![2, 1, 2]);
    assert_eq!(
        segments
            .first()
            .and_then(|segment| segment.first())
            .map(|event| event.model.as_str()),
        Some("A"),
        "the segment before the first restart is kept"
    );
    assert_eq!(
        segments
            .get(1)
            .and_then(|segment| segment.first())
            .map(|event| event.model.as_str()),
        Some("C"),
        "the first op 1 line starts a one-event segment"
    );
    assert_eq!(
        segments
            .get(2)
            .and_then(|segment| segment.first())
            .map(|event| event.model.as_str()),
        Some("D"),
        "consecutive op 1 lines make one-event segments, not empty ones"
    );
}

/// Placements are the distinct card sets of a model's own loads, in
/// first-seen order, and do not leak across segments.
#[test]
fn placements_are_distinct_load_card_sets_per_segment() {
    let first = vec![
        ev(1, "load", "A", "0", "-", "2026-12-20T00:00:00Z"),
        ev(2, "load", "A", "0, 1", "-", "2026-12-20T00:00:10Z"),
        ev(3, "load", "A", "0", "-", "2026-12-20T00:00:20Z"),
        ev(4, "load", "A", "1", "-", "2026-12-20T00:00:30Z"),
        ev(5, "load", "B", "1", "-", "2026-12-20T00:00:40Z"),
    ];
    let placements = placements_for_segment(&first);
    assert_eq!(placement_cards(&placements, "A"), vec![vec![0], vec![0, 1], vec![1]]);
    assert_eq!(placement_cards(&placements, "B"), vec![vec![1]]);
    let second = vec![ev(1, "load", "A", "2", "-", "2026-12-20T00:01:00Z")];
    assert_eq!(placement_cards(&placements_for_segment(&second), "A"), vec![vec![2]]);
}

/// A load preceded by two unloads for it counts once; an idle unload
/// and a reload with no unload for it do not count.
#[test]
fn actual_swaps_count_two_olds_for_one_load_once() {
    let segment = vec![
        ev(1, "load", "A", "0", "-", "2026-12-20T00:00:00Z"),
        ev(2, "load", "B", "1", "-", "2026-12-20T00:00:10Z"),
        ev(3, "unload", "A", "0", "X", "2026-12-20T00:00:20Z"),
        ev(4, "unload", "B", "1", "X", "2026-12-20T00:00:30Z"),
        ev(5, "load", "X", "0", "-", "2026-12-20T00:00:40Z"),
        ev(6, "unload", "X", "0", "-", "2026-12-20T00:00:50Z"),
        ev(7, "load", "Y", "1", "-", "2026-12-20T00:01:00Z"),
        ev(8, "load", "X", "1", "-", "2026-12-20T00:01:10Z"),
    ];
    assert_eq!(count_actual_swaps(&segment), 1);
    // An unload for X before X's first load still counts for that load.
    let before_first = vec![
        ev(1, "unload", "A", "0", "X", "2026-12-20T00:00:00Z"),
        ev(2, "load", "X", "0", "-", "2026-12-20T00:00:10Z"),
    ];
    assert_eq!(count_actual_swaps(&before_first), 1);
}

/// A load on a card no resident uses loads without a swap.
#[test]
fn free_placement_loads_without_a_swap() {
    let segment = vec![
        ev(1, "load", "A", "0", "-", "2026-12-20T00:00:00Z"),
        ev(2, "load", "B", "1", "-", "2026-12-20T00:00:10Z"),
    ];
    let outcome = simulate_segment(&segment, SwapPolicy::Ported);
    assert_eq!(outcome.swaps, 0);
    assert_eq!(outcome.demands, 2);
    assert_eq!(outcome.residents, vec!["A", "B"]);
}

/// A busy demand with one placement ending two residents counts one
/// swap and ends both, in load order.
#[test]
fn busy_demand_with_two_victims_counts_one_swap() {
    let segment = vec![
        ev(1, "load", "A", "0", "-", "2026-12-20T00:00:00Z"),
        ev(2, "load", "B", "1", "-", "2026-12-20T00:00:10Z"),
        ev(3, "load", "C", "0, 1", "-", "2026-12-20T00:00:20Z"),
    ];
    let outcome = simulate_segment(&segment, SwapPolicy::FewestTokens { fairness: 3 });
    assert_eq!(outcome.swaps, 1);
    assert_eq!(outcome.residents, vec!["C"]);
    assert_eq!(outcome.decisions_with_choice, 0);
}

/// Ported ends the first placement's victim; fewest-tokens ends the
/// younger (cheaper by the proxy) one. Both make one swap for the
/// final demand, on different placements.
#[test]
fn busy_demand_evicts_per_policy() {
    // C is seeded with placements on both cards (its second load is a
    // resident no-op), then idle-unloaded, so A and B load free and
    // only the final C demand is busy.
    let segment = vec![
        ev(1, "load", "C", "0", "-", "2026-12-20T00:00:00Z"),
        ev(2, "load", "C", "1", "-", "2026-12-20T00:00:05Z"),
        ev(3, "unload", "C", "0", "-", "2026-12-20T00:00:06Z"),
        ev(4, "load", "A", "0", "-", "2026-12-20T00:00:10Z"),
        ev(5, "load", "B", "1", "-", "2026-12-20T00:01:40Z"),
        ev(6, "load", "C", "0", "-", "2026-12-20T00:01:50Z"),
    ];
    let ported = simulate_segment(&segment, SwapPolicy::Ported);
    let fewest = simulate_segment(&segment, SwapPolicy::FewestTokens { fairness: 3 });
    assert_eq!(ported.swaps, 1);
    assert_eq!(fewest.swaps, 1);
    assert_eq!(ported.decisions_with_choice, 1);
    assert_eq!(fewest.decisions_with_choice, 1);
    assert_eq!(
        ported.residents,
        vec!["B", "C"],
        "ported ends A, the first placement's victim"
    );
    assert_eq!(
        fewest.residents,
        vec!["A", "C"],
        "fewest-tokens ends B, the younger resident"
    );
}

/// An idle unload frees its card for the next load; an unload for a
/// model is ignored by the simulation, so the next load still evicts.
#[test]
fn idle_unload_frees_a_card() {
    let idle = vec![
        ev(1, "load", "A", "0", "-", "2026-12-20T00:00:00Z"),
        ev(2, "unload", "A", "0", "-", "2026-12-20T00:00:10Z"),
        ev(3, "load", "B", "0", "-", "2026-12-20T00:00:20Z"),
    ];
    let outcome = simulate_segment(&idle, SwapPolicy::Ported);
    assert_eq!(outcome.swaps, 0);
    assert_eq!(outcome.residents, vec!["B"]);
    let for_model = vec![
        ev(1, "load", "A", "0", "-", "2026-12-20T00:00:00Z"),
        ev(2, "unload", "A", "0", "B", "2026-12-20T00:00:10Z"),
        ev(3, "load", "B", "0", "-", "2026-12-20T00:00:20Z"),
    ];
    let outcome = simulate_segment(&for_model, SwapPolicy::Ported);
    assert_eq!(outcome.swaps, 1, "the for-B unload is ignored, B evicts A");
    assert_eq!(outcome.residents, vec!["B"]);
}

/// Under fewest-tokens, an ended resident's streak grows, a surviving
/// resident's entry is removed, a non-resident's entry is kept, and
/// the ported rule keeps no streak at all.
#[test]
fn streak_book_under_fewest_tokens() {
    // D is seeded with placements on both cards (its second load is a
    // resident no-op), then idle-unloaded so the segment starts empty.
    let segment = vec![
        ev(1, "load", "D", "0", "-", "2026-12-20T00:00:00Z"),
        ev(2, "load", "D", "1", "-", "2026-12-20T00:00:05Z"),
        ev(3, "unload", "D", "0", "-", "2026-12-20T00:00:06Z"),
        ev(4, "load", "A", "0", "-", "2026-12-20T00:00:10Z"),
        ev(5, "load", "X", "0", "-", "2026-12-20T00:00:20Z"),
        ev(6, "load", "A", "0", "-", "2026-12-20T00:00:30Z"),
        ev(7, "load", "B", "1", "-", "2026-12-20T00:01:40Z"),
        ev(8, "load", "D", "0", "-", "2026-12-20T00:01:50Z"),
    ];
    let fewest = simulate_segment(&segment, SwapPolicy::FewestTokens { fairness: 3 });
    assert_eq!(fewest.swaps, 3);
    assert_eq!(fewest.residents, vec!["A", "D"], "fewest-tokens ends the younger B");
    // B ended once; A survived D's choice, so its entry is gone; X was
    // ended earlier and stayed non-resident, so its entry is kept.
    assert_eq!(
        fewest.streak,
        BTreeMap::from([("B".to_owned(), 1_u32), ("X".to_owned(), 1_u32)])
    );
    let ported = simulate_segment(&segment, SwapPolicy::Ported);
    assert!(ported.streak.is_empty(), "the ported rule writes no streaks");
    assert_eq!(
        ported.residents,
        vec!["B", "D"],
        "ported ends the first placement's victim, A"
    );
}

/// Two candidates ending the same resident set give no choice, even
/// when they are different card sets.
#[test]
fn same_victim_set_is_not_a_decision_with_a_choice() {
    // C's second load records the wider placement while C is resident.
    let segment = vec![
        ev(1, "load", "C", "0", "-", "2026-12-20T00:00:00Z"),
        ev(2, "load", "C", "0, 1", "-", "2026-12-20T00:00:10Z"),
        ev(3, "unload", "C", "0", "-", "2026-12-20T00:00:20Z"),
        ev(4, "load", "A", "0", "-", "2026-12-20T00:00:30Z"),
        ev(5, "load", "C", "0", "-", "2026-12-20T00:00:40Z"),
    ];
    let outcome = simulate_segment(&segment, SwapPolicy::Ported);
    assert_eq!(outcome.swaps, 1);
    assert_eq!(outcome.decisions_with_choice, 0, "both candidates end only A");
    assert_eq!(outcome.residents, vec!["C"]);
}

/// Malformed lines are counted, well-formed `end` lines are dropped
/// without counting, and valid `start` lines are kept.
#[test]
fn malformed_line_is_counted() {
    let lines = [
        r#"{"event":"start","op":1,"kind":"load","model":"A","cards":"0","for_model":"-","timestamp":"2026-12-20T00:00:00Z"}"#,
        "{not json",
        r#"{"event":"end","op":1,"kind":"load","model":"A","cards":"0","for_model":"-","timestamp":"2026-12-20T00:00:01Z"}"#,
        r#"{"event":"start","op":2,"kind":"load","model":"B","for_model":"-","timestamp":"2026-12-20T00:00:02Z"}"#,
        r#"{"event":"start","op":3,"kind":"load","model":"C","cards":"x","for_model":"-","timestamp":"2026-12-20T00:00:03Z"}"#,
        r#"{"event":"start","op":4,"kind":"load","model":"D","cards":"1","for_model":"-","timestamp":"2026-12-20T00:00:04Z"}"#,
    ];
    let (starts, malformed) = parse_lines(lines.into_iter());
    assert_eq!(malformed, 3, "bad JSON, a missing cards field, and bad cards");
    assert_eq!(starts.len(), 2);
    assert_eq!(starts.first().map(|event| event.model.as_str()), Some("A"));
    assert_eq!(starts.get(1).map(|event| event.model.as_str()), Some("D"));
}

/// A fractional-second timestamp parses, and a bad month is malformed.
#[test]
fn timestamp_fraction_and_bad_month() {
    assert_eq!(
        parse_timestamp_secs("2026-12-20T00:00:37.387255Z"),
        parse_timestamp_secs("2026-12-20T00:00:37Z")
    );
    assert_eq!(parse_timestamp_secs("2026-13-20T00:00:37Z"), None);
    assert_eq!(parse_timestamp_secs("2026-12-20T00:00:37+00:00"), None);
}
