//! The pure swap victim choice (P6.4): which placements R1.5 step 2 ranks
//! least loaded, and which residents S5 ends as the swap's olds. P6.5 adds
//! the `fewest-tokens` policy behind its switch: which placement loses the
//! fewest cached conversation tokens, with a fairness bound on repeated
//! victims (rule R1.5 step 2 only; no Python counterpart).
//!
//! A leaf module over `crate::core::types` only: it reads no `Core`, and every
//! input is a plain snapshot struct the caller builds from the core. The
//! callers keep the core reads - `choice::pick` for the busy pick and
//! `schedule::swap` for the olds - and this module keeps only the decision,
//! so a second policy can be added here without touching either caller.
//!
//! Python: `serve/router.py::_pick` (R1.5 step 2) and `serve/router.py::_swap` (S5).

use std::cmp::Ordering;

use crate::core::types::{ModelId, PlacementId};

/// Which rule picks the victims.
///
/// Rule R1.5 step 2 and rule S5, Python: `serve/router.py::_pick` and
/// `serve/router.py::_swap` (the ported rule only; `fewest-tokens` has no
/// Python counterpart, P6.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SwapPolicy {
    /// The ported rule: the least loaded placement, and the conflicting
    /// non-hold residents in residents order.
    #[default]
    Ported,
    /// P6.5 `fewest-tokens`: end the residents that lose the fewest cached
    /// conversation tokens (rule R1.5 step 2 only; a free placement still
    /// always wins in step 1). A model that has been a victim of `fairness`
    /// swaps in a row is protected only when some candidate spares it:
    /// when every candidate is barred the ported answer stands, the barred
    /// model may be ended again and its streak keeps growing until it
    /// survives a swap while resident.
    FewestTokens { fairness: u32 },
}

impl SwapPolicy {
    /// The policy `Config` asks for (P6.5): `fewest-tokens` when
    /// `swap_fewest_tokens` is on, else the ported rule.
    #[must_use]
    pub fn from_config(fewest_tokens: bool, fairness: u32) -> SwapPolicy {
        if fewest_tokens {
            SwapPolicy::FewestTokens { fairness }
        } else {
            SwapPolicy::Ported
        }
    }
}

/// One resident as the choice sees it, in residents order.
///
/// Rule R1.5 step 2 and rule S5, Python: `serve/router.py::_pick` and
/// `serve/router.py::_swap` (the ported rule only; `cached_tokens` and
/// `streak` are P6.5 `fewest-tokens`, which has no Python counterpart).
/// The ported `busy_pick` reads only `model`, `running` and `queued`;
/// `victims` reads only `model`, `conflicts_head` and `hold`; the
/// `fewest-tokens` `busy_pick` additionally reads `cached_tokens` and
/// `streak`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidentFacts {
    /// The resident's model.
    pub model: ModelId,
    /// The turns running for it (rule R1.5, `serve/router.py::_load_of`).
    pub running: u64,
    /// The turns queued for it (rule R1.5, `serve/router.py::_load_of`).
    pub queued: u64,
    /// Whether it conflicts with the head (rule S5).
    pub conflicts_head: bool,
    /// Whether it is a hold's stand-in (rule S5: a hold is not an old).
    pub hold: bool,
    /// Its cached conversation tokens (P6.5 `fewest-tokens`, rule R1.5
    /// step 2): the cost of ending it. 0 under the ported rule.
    pub cached_tokens: u64,
    /// Swaps in a row it was a victim of (P6.5 `fewest-tokens` fairness
    /// bound, rule R1.5 step 2). 0 under the ported rule.
    pub streak: u32,
}

/// One placement of the head that is NOT held (R1.1), in group order then
/// placement order.
///
/// Rule R1.5 step 2, Python: `serve/router.py::_pick`.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// The placement.
    pub placement: PlacementId,
    /// Index into the head's groups.
    pub group: usize,
    /// Free VRAM in steps (`choice::step_of`, rule R1.3).
    pub step: f64,
    /// The residents whose cards clash with it, in residents order.
    pub victims: Vec<ModelId>,
}

/// What the busy pick decided: the winning group's index and the placements
/// of that group that tie as best, in the group's placement order (the
/// round-robin `turned` then chooses among them).
///
/// Rule R1.5 step 2, Python: `serve/router.py::_pick`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BusyPick {
    /// Index into the head's groups.
    pub group: usize,
    /// The tied placements of the winning group, in placement order.
    pub tied: Vec<PlacementId>,
}

/// The least loaded placement's group and tied placements (rule R1.5 step 2,
/// Python: `serve/router.py::_pick`, load by `serve/router.py::_load_of`):
/// every candidate ranked by `(load, group, -step)`, the first candidate
/// winning a full tie, and in the winning group the placements whose
/// `(load as f64, -step)` equals the winner's. `None` when there are no
/// candidates.
///
/// Under `fewest-tokens` a barred model (streak at `fairness`) is
/// protected only when some candidate spares it: when every candidate is
/// barred the ported answer stands, the barred model may be ended again
/// and its streak keeps growing until it survives a swap while resident.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::float_cmp)]
pub fn busy_pick(policy: SwapPolicy, candidates: &[Candidate], residents: &[ResidentFacts]) -> Option<BusyPick> {
    // P6.5 `fewest-tokens` (rule R1.5 step 2 only): among the not-barred
    // candidates rank by (cost, load, group, -step), first winning a full
    // tie. When every candidate is barred (or there are none) fall through
    // to exactly the ported answer over all candidates.
    if let SwapPolicy::FewestTokens { fairness } = policy {
        let mut best: Option<usize> = None;
        let mut best_key: Option<(u64, u64, usize, f64)> = None;
        for (index, candidate) in candidates.iter().enumerate() {
            if barred(candidate, residents, fairness) {
                continue;
            }
            let key = (
                cost_of_candidate(candidate, residents),
                load_of_candidate(candidate, residents),
                candidate.group,
                -candidate.step,
            );
            if best_key.is_none_or(|now| fewest_order(&key, &now) == Ordering::Less) {
                best = Some(index);
                best_key = Some(key);
            }
        }
        if let (Some(winner_index), Some(winner_key)) = (best, best_key) {
            let winner = &candidates[winner_index];
            let winner_rank = (winner_key.0, winner_key.1, winner_key.3);
            let tied: Vec<PlacementId> = candidates
                .iter()
                .filter(|candidate| !barred(candidate, residents, fairness))
                .filter(|candidate| candidate.group == winner.group)
                .filter(|candidate| {
                    (
                        cost_of_candidate(candidate, residents),
                        load_of_candidate(candidate, residents),
                        -candidate.step,
                    ) == winner_rank
                })
                .map(|candidate| candidate.placement)
                .collect();
            return Some(BusyPick {
                group: winner.group,
                tied,
            });
        }
    }
    let mut best: Option<usize> = None;
    let mut best_key: Option<(u64, usize, f64)> = None;
    for (index, candidate) in candidates.iter().enumerate() {
        let key = (
            load_of_candidate(candidate, residents),
            candidate.group,
            -candidate.step,
        );
        if best_key.is_none_or(|now| rank_order(&key, &now) == Ordering::Less) {
            best = Some(index);
            best_key = Some(key);
        }
    }
    let winner_index = best?;
    let winner = &candidates[winner_index];
    let winner_key = best_key?;
    let top = (winner_key.0 as f64, winner_key.2);
    let tied: Vec<PlacementId> = candidates
        .iter()
        .filter(|candidate| candidate.group == winner.group)
        .filter(|candidate| (load_of_candidate(candidate, residents) as f64, -candidate.step) == top)
        .map(|candidate| candidate.placement)
        .collect();
    Some(BusyPick {
        group: winner.group,
        tied,
    })
}

/// The swap's olds (rule S5, Python: `serve/router.py::_swap`): with
/// co-resident off, `current` alone unless it is the head or there is none;
/// with co-resident on, the residents that conflict with the head and are
/// not holds, in the given order, without the head.
///
/// P6.5 `fewest-tokens` returns the same list and order as the ported rule:
/// every conflicting old must end anyway (the policy chooses the placement,
/// hence which residents conflict), so the order does not change what is
/// lost.
#[must_use]
pub fn victims(
    policy: SwapPolicy,
    head: ModelId,
    co_resident: bool,
    current: Option<ModelId>,
    residents: &[ResidentFacts],
) -> Vec<ModelId> {
    match policy {
        SwapPolicy::Ported | SwapPolicy::FewestTokens { .. } => {
            if !co_resident {
                return match current {
                    Some(current) if current != head => vec![current],
                    Some(_) | None => Vec::new(),
                };
            }
            residents
                .iter()
                .filter(|resident| resident.model != head && resident.conflicts_head && !resident.hold)
                .map(|resident| resident.model)
                .collect()
        }
    }
}

/// A candidate's load: the sum over its victims of `running + queued`
/// (rule R1.5, Python: `serve/router.py::_load_of`). A victim with no
/// resident fact counts as 0 running and 0 queued.
fn load_of_candidate(candidate: &Candidate, residents: &[ResidentFacts]) -> u64 {
    candidate
        .victims
        .iter()
        .map(|victim| {
            residents
                .iter()
                .find(|resident| resident.model == *victim)
                .map_or(0, |resident| resident.running.saturating_add(resident.queued))
        })
        .sum()
}

/// A candidate's cost under P6.5 `fewest-tokens` (rule R1.5 step 2): the
/// saturating sum of `cached_tokens` over its victims. A victim with no
/// resident fact counts 0.
fn cost_of_candidate(candidate: &Candidate, residents: &[ResidentFacts]) -> u64 {
    candidate
        .victims
        .iter()
        .map(|victim| {
            residents
                .iter()
                .find(|resident| resident.model == *victim)
                .map_or(0, |resident| resident.cached_tokens)
        })
        .fold(0_u64, u64::saturating_add)
}

/// Whether a candidate is barred under P6.5 `fewest-tokens`: any victim's
/// `streak` has reached `fairness`. A victim with no resident fact has
/// no streak and does not bar.
fn barred(candidate: &Candidate, residents: &[ResidentFacts], fairness: u32) -> bool {
    candidate.victims.iter().any(|victim| {
        residents
            .iter()
            .find(|resident| resident.model == *victim)
            .is_some_and(|resident| resident.streak >= fairness)
    })
}

/// How two `fewest-tokens` ranked candidates order: cost, then load, then
/// the group's order, then the free VRAM (P6.5, rule R1.5 step 2).
fn fewest_order(a: &(u64, u64, usize, f64), b: &(u64, u64, usize, f64)) -> Ordering {
    a.0.cmp(&b.0)
        .then(a.1.cmp(&b.1))
        .then(a.2.cmp(&b.2))
        .then(a.3.total_cmp(&b.3))
}

/// How two ranked candidates order: load, then the group's order, then the
/// free VRAM (rule R1.5 step 2).
fn rank_order(a: &(u64, usize, f64), b: &(u64, usize, f64)) -> Ordering {
    a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.total_cmp(&b.2))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A resident fact with no conflict and no hold.
    fn facts(model: u64, running: u64, queued: u64) -> ResidentFacts {
        ResidentFacts {
            model: ModelId(model),
            running,
            queued,
            conflicts_head: false,
            hold: false,
            cached_tokens: 0,
            streak: 0,
        }
    }

    /// A resident fact with the given P6.5 `fewest-tokens` figures.
    fn token_facts(model: u64, running: u64, queued: u64, cached_tokens: u64, streak: u32) -> ResidentFacts {
        ResidentFacts {
            model: ModelId(model),
            running,
            queued,
            conflicts_head: false,
            hold: false,
            cached_tokens,
            streak,
        }
    }

    /// A candidate with the given victims by model number.
    fn candidate(placement: u64, group: usize, step: f64, victims: &[u64]) -> Candidate {
        Candidate {
            placement: PlacementId(placement),
            group,
            step,
            victims: victims.iter().copied().map(ModelId).collect(),
        }
    }

    /// A resident fact for the victims tests.
    fn victim_fact(model: u64, conflicts_head: bool, hold: bool) -> ResidentFacts {
        ResidentFacts {
            model: ModelId(model),
            running: 0,
            queued: 0,
            conflicts_head,
            hold,
            cached_tokens: 0,
            streak: 0,
        }
    }

    /// `busy_pick`: no candidates -> None.
    #[test]
    fn busy_pick_no_candidates_is_none() {
        assert_eq!(busy_pick(SwapPolicy::default(), &[], &[]), None);
    }

    /// `busy_pick`: lower load wins across groups.
    #[test]
    fn busy_pick_lower_load_wins_across_groups() {
        let residents = [facts(1, 1, 0), facts(2, 5, 0)];
        let candidates = [candidate(10, 0, 1.0, &[2]), candidate(20, 1, 1.0, &[1])];
        let pick = busy_pick(SwapPolicy::default(), &candidates, &residents);
        assert_eq!(
            pick,
            Some(BusyPick {
                group: 1,
                tied: vec![PlacementId(20)],
            })
        );
    }

    /// `busy_pick`: equal load -> lower group index wins, ahead of a larger step in the later group.
    #[test]
    fn busy_pick_equal_load_lower_group_wins() {
        let residents = [facts(1, 2, 0)];
        let candidates = [candidate(10, 1, 9.0, &[1]), candidate(20, 0, 1.0, &[1])];
        let pick = busy_pick(SwapPolicy::default(), &candidates, &residents);
        assert_eq!(
            pick,
            Some(BusyPick {
                group: 0,
                tied: vec![PlacementId(20)],
            })
        );
    }

    /// `busy_pick`: equal load and group -> more free VRAM (larger step) wins.
    #[test]
    fn busy_pick_equal_load_and_group_larger_step_wins() {
        let residents = [facts(1, 2, 0)];
        let candidates = [candidate(10, 0, 1.0, &[1]), candidate(20, 0, 3.0, &[1])];
        let pick = busy_pick(SwapPolicy::default(), &candidates, &residents);
        assert_eq!(
            pick,
            Some(BusyPick {
                group: 0,
                tied: vec![PlacementId(20)],
            })
        );
    }

    /// `busy_pick`: two placements of the winning group tie -> both in `tied`, in order.
    #[test]
    fn busy_pick_two_placements_of_winning_group_tie_in_order() {
        let residents = [facts(1, 2, 0)];
        let candidates = [
            candidate(10, 0, 2.0, &[1]),
            candidate(20, 0, 2.0, &[1]),
            candidate(30, 0, 1.0, &[1]),
            candidate(40, 1, 2.0, &[1]),
        ];
        let pick = busy_pick(SwapPolicy::default(), &candidates, &residents);
        assert_eq!(
            pick,
            Some(BusyPick {
                group: 0,
                tied: vec![PlacementId(10), PlacementId(20)],
            })
        );
    }

    /// `busy_pick`: a full tie across groups -> the first group (lower group index), listed first or not.
    #[test]
    fn busy_pick_full_tie_across_groups_first_group_wins() {
        let residents = [facts(1, 2, 0)];
        let candidates = [candidate(10, 1, 2.0, &[1]), candidate(20, 0, 2.0, &[1])];
        let pick = busy_pick(SwapPolicy::default(), &candidates, &residents);
        assert_eq!(
            pick,
            Some(BusyPick {
                group: 0,
                tied: vec![PlacementId(20)],
            })
        );
    }

    /// `busy_pick`: load counts running + queued of every victim.
    #[test]
    fn busy_pick_load_counts_running_and_queued_of_every_victim() {
        // First candidate: victim 1 running only (1) plus victim 2 queued only (10) = 11.
        // Second candidate: victim 3 running + queued (5 + 5) = 10, so it wins.
        let residents = [facts(1, 1, 0), facts(2, 0, 10), facts(3, 5, 5)];
        let candidates = [candidate(10, 0, 1.0, &[1, 2]), candidate(20, 0, 1.0, &[3])];
        let pick = busy_pick(SwapPolicy::default(), &candidates, &residents);
        assert_eq!(
            pick,
            Some(BusyPick {
                group: 0,
                tied: vec![PlacementId(20)],
            })
        );
    }

    /// victims: co-resident off with current = other.
    #[test]
    fn victims_co_resident_off_current_other() {
        assert_eq!(
            victims(SwapPolicy::default(), ModelId(1), false, Some(ModelId(2)), &[]),
            vec![ModelId(2)]
        );
    }

    /// victims: co-resident off with current = head.
    #[test]
    fn victims_co_resident_off_current_is_head() {
        assert_eq!(
            victims(SwapPolicy::default(), ModelId(1), false, Some(ModelId(1)), &[]),
            Vec::<ModelId>::new()
        );
    }

    /// victims: co-resident off with current = None.
    #[test]
    fn victims_co_resident_off_current_none() {
        assert_eq!(
            victims(SwapPolicy::default(), ModelId(1), false, None, &[]),
            Vec::<ModelId>::new()
        );
    }

    /// victims: co-resident on keeps order.
    #[test]
    fn victims_co_resident_on_keeps_order() {
        let residents = [
            victim_fact(3, true, false),
            victim_fact(2, true, false),
            victim_fact(4, true, false),
        ];
        assert_eq!(
            victims(SwapPolicy::default(), ModelId(1), true, Some(ModelId(3)), &residents),
            vec![ModelId(3), ModelId(2), ModelId(4)]
        );
    }

    /// victims: co-resident on drops non-conflicting residents.
    #[test]
    fn victims_co_resident_on_drops_non_conflicting() {
        let residents = [
            victim_fact(2, false, false),
            victim_fact(3, true, false),
            victim_fact(4, false, false),
        ];
        assert_eq!(
            victims(SwapPolicy::default(), ModelId(1), true, None, &residents),
            vec![ModelId(3)]
        );
    }

    /// victims: co-resident on drops holds.
    #[test]
    fn victims_co_resident_on_drops_holds() {
        let residents = [
            victim_fact(2, true, true),
            victim_fact(3, true, false),
            victim_fact(4, true, true),
        ];
        assert_eq!(
            victims(SwapPolicy::default(), ModelId(1), true, None, &residents),
            vec![ModelId(3)]
        );
    }

    /// victims: co-resident on drops the head.
    #[test]
    fn victims_co_resident_on_drops_head() {
        let residents = [victim_fact(1, true, false), victim_fact(2, true, false)];
        assert_eq!(
            victims(SwapPolicy::default(), ModelId(1), true, None, &residents),
            vec![ModelId(2)]
        );
    }

    /// `FewestTokens`: fewer tokens wins against a lower load.
    #[test]
    fn fewest_tokens_fewer_tokens_wins_against_lower_load() {
        // Victim 1 is busier (load 5) but holds 10 tokens; victim 2 is idle
        // (load 0) but holds 100 tokens. Ported would take victim 2; the
        // fewest-tokens policy takes victim 1.
        let residents = [token_facts(1, 5, 0, 10, 0), token_facts(2, 0, 0, 100, 0)];
        let candidates = [candidate(10, 0, 1.0, &[1]), candidate(20, 0, 1.0, &[2])];
        let pick = busy_pick(SwapPolicy::FewestTokens { fairness: 3 }, &candidates, &residents);
        assert_eq!(
            pick,
            Some(BusyPick {
                group: 0,
                tied: vec![PlacementId(10)],
            })
        );
    }

    /// `FewestTokens`: equal tokens fall back to (load, group, -step).
    #[test]
    fn fewest_tokens_equal_tokens_fall_back_to_load_then_group_then_step() {
        // Same cost (10) for both. The first candidate has the lower group
        // but the higher load (5 vs 1), so load decides first and the
        // second candidate wins despite its later group and smaller step.
        let residents = [token_facts(1, 5, 0, 10, 0), token_facts(2, 1, 0, 10, 0)];
        let candidates = [candidate(10, 0, 9.0, &[1]), candidate(20, 1, 1.0, &[2])];
        let pick = busy_pick(SwapPolicy::FewestTokens { fairness: 3 }, &candidates, &residents);
        assert_eq!(
            pick,
            Some(BusyPick {
                group: 1,
                tied: vec![PlacementId(20)],
            })
        );
        // Same cost and load: the lower group wins ahead of a larger step.
        let residents = [token_facts(1, 1, 0, 10, 0), token_facts(2, 1, 0, 10, 0)];
        let candidates = [candidate(10, 1, 9.0, &[1]), candidate(20, 0, 1.0, &[2])];
        let pick = busy_pick(SwapPolicy::FewestTokens { fairness: 3 }, &candidates, &residents);
        assert_eq!(
            pick,
            Some(BusyPick {
                group: 0,
                tied: vec![PlacementId(20)],
            })
        );
        // Same cost, load and group: the larger step wins.
        let candidates = [candidate(10, 0, 1.0, &[1]), candidate(20, 0, 3.0, &[2])];
        let pick = busy_pick(SwapPolicy::FewestTokens { fairness: 3 }, &candidates, &residents);
        assert_eq!(
            pick,
            Some(BusyPick {
                group: 0,
                tied: vec![PlacementId(20)],
            })
        );
    }

    /// `FewestTokens`: a candidate whose victim reached the streak bound is
    /// skipped even though cheaper.
    #[test]
    fn fewest_tokens_barred_candidate_is_skipped_even_though_cheaper() {
        let residents = [token_facts(1, 0, 0, 10, 3), token_facts(2, 0, 0, 100, 0)];
        let candidates = [candidate(10, 0, 1.0, &[1]), candidate(20, 0, 1.0, &[2])];
        let pick = busy_pick(SwapPolicy::FewestTokens { fairness: 3 }, &candidates, &residents);
        assert_eq!(
            pick,
            Some(BusyPick {
                group: 0,
                tied: vec![PlacementId(20)],
            })
        );
    }

    /// `FewestTokens`: every candidate barred -> the ported answer.
    #[test]
    fn fewest_tokens_every_candidate_barred_uses_the_ported_answer() {
        // Both victims barred; victim 1 is cheaper in tokens but busier
        // (load 5 vs 1), so the ported answer takes victim 2.
        let residents = [token_facts(1, 5, 0, 10, 3), token_facts(2, 1, 0, 100, 4)];
        let candidates = [candidate(10, 0, 1.0, &[1]), candidate(20, 0, 1.0, &[2])];
        let pick = busy_pick(SwapPolicy::FewestTokens { fairness: 3 }, &candidates, &residents);
        assert_eq!(
            pick,
            Some(BusyPick {
                group: 0,
                tied: vec![PlacementId(20)],
            })
        );
        assert_eq!(
            pick,
            busy_pick(SwapPolicy::Ported, &candidates, &residents),
            "the all-barred answer is exactly the ported answer"
        );
    }

    /// `FewestTokens`: fairness boundary (streak == fairness - 1 is NOT
    /// barred, == fairness IS).
    #[test]
    fn fewest_tokens_fairness_boundary() {
        let candidates = [candidate(10, 0, 1.0, &[1]), candidate(20, 0, 1.0, &[2])];
        // streak 1 < fairness 2: victim 1 (cheaper) is not barred.
        let residents = [token_facts(1, 0, 0, 10, 1), token_facts(2, 0, 0, 100, 0)];
        assert_eq!(
            busy_pick(SwapPolicy::FewestTokens { fairness: 2 }, &candidates, &residents),
            Some(BusyPick {
                group: 0,
                tied: vec![PlacementId(10)],
            })
        );
        // streak 2 == fairness 2: victim 1 is barred, victim 2 wins.
        let residents = [token_facts(1, 0, 0, 10, 2), token_facts(2, 0, 0, 100, 0)];
        assert_eq!(
            busy_pick(SwapPolicy::FewestTokens { fairness: 2 }, &candidates, &residents),
            Some(BusyPick {
                group: 0,
                tied: vec![PlacementId(20)],
            })
        );
    }

    /// `FewestTokens`: no candidates -> None.
    #[test]
    fn fewest_tokens_no_candidates_is_none() {
        assert_eq!(busy_pick(SwapPolicy::FewestTokens { fairness: 3 }, &[], &[]), None);
    }

    /// `FewestTokens`: a victim with no fact counts 0 cost and does not bar.
    #[test]
    fn fewest_tokens_victim_with_no_fact_counts_zero() {
        // Victim 99 has no fact: cost 0, not barred, so it beats the
        // 10-token victim.
        let residents = [token_facts(1, 0, 0, 10, 0)];
        let candidates = [candidate(10, 0, 1.0, &[1]), candidate(20, 0, 1.0, &[99])];
        assert_eq!(
            busy_pick(SwapPolicy::FewestTokens { fairness: 3 }, &candidates, &residents),
            Some(BusyPick {
                group: 0,
                tied: vec![PlacementId(20)],
            })
        );
        // With a fact, the cheaper candidate (0 tokens) wins despite a
        // higher load (5 vs 0): tokens beat load.
        let residents = [token_facts(1, 0, 0, 10, 0), token_facts(99, 5, 0, 0, 0)];
        assert_eq!(
            busy_pick(SwapPolicy::FewestTokens { fairness: 3 }, &candidates, &residents),
            Some(BusyPick {
                group: 0,
                tied: vec![PlacementId(20)],
            })
        );
    }

    /// `FewestTokens`: two placements of the winning group tie in `tied`.
    #[test]
    fn fewest_tokens_two_placements_of_winning_group_tie_in_order() {
        let residents = [token_facts(1, 1, 0, 10, 0)];
        let candidates = [
            candidate(10, 0, 2.0, &[1]),
            candidate(20, 0, 2.0, &[1]),
            candidate(30, 0, 1.0, &[1]),
            candidate(40, 1, 2.0, &[1]),
        ];
        assert_eq!(
            busy_pick(SwapPolicy::FewestTokens { fairness: 3 }, &candidates, &residents),
            Some(BusyPick {
                group: 0,
                tied: vec![PlacementId(10), PlacementId(20)],
            })
        );
    }

    /// `from_config`: false -> `Ported`, true -> `FewestTokens` with the fairness.
    #[test]
    fn from_config_selects_the_policy() {
        assert_eq!(SwapPolicy::from_config(false, 3), SwapPolicy::Ported);
        assert_eq!(SwapPolicy::from_config(false, 0), SwapPolicy::Ported);
        assert_eq!(
            SwapPolicy::from_config(true, 3),
            SwapPolicy::FewestTokens { fairness: 3 }
        );
        assert_eq!(
            SwapPolicy::from_config(true, 2),
            SwapPolicy::FewestTokens { fairness: 2 }
        );
    }

    /// `FewestTokens`: `victims` is the same list and order as Ported.
    #[test]
    fn fewest_tokens_victims_same_as_ported() {
        let residents = [
            victim_fact(3, true, false),
            victim_fact(2, true, false),
            victim_fact(4, true, false),
        ];
        let fewest = SwapPolicy::FewestTokens { fairness: 3 };
        assert_eq!(
            victims(fewest, ModelId(1), true, Some(ModelId(3)), &residents),
            victims(SwapPolicy::Ported, ModelId(1), true, Some(ModelId(3)), &residents)
        );
        assert_eq!(
            victims(fewest, ModelId(1), true, Some(ModelId(3)), &residents),
            vec![ModelId(3), ModelId(2), ModelId(4)]
        );
        assert_eq!(
            victims(fewest, ModelId(1), false, Some(ModelId(2)), &[]),
            vec![ModelId(2)]
        );
        assert_eq!(
            victims(fewest, ModelId(1), false, Some(ModelId(1)), &[]),
            Vec::<ModelId>::new()
        );
        assert_eq!(victims(fewest, ModelId(1), false, None, &[]), Vec::<ModelId>::new());
    }
}
