//! The pure swap victim choice (P6.4): which placements R1.5 step 2 ranks
//! least loaded, and which residents S5 ends as the swap's olds.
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

/// Which rule picks the victims. Only the ported rule for now.
///
/// Rule R1.5 step 2 and rule S5, Python: `serve/router.py::_pick` and
/// `serve/router.py::_swap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SwapPolicy {
    /// The ported rule: the least loaded placement, and the conflicting
    /// non-hold residents in residents order.
    #[default]
    Ported,
}

/// One resident as the choice sees it, in residents order.
///
/// Rule R1.5 step 2 and rule S5, Python: `serve/router.py::_pick` and
/// `serve/router.py::_swap`. `busy_pick` reads only `model`, `running` and
/// `queued`; `victims` reads only `model`, `conflicts_head` and `hold`.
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
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::float_cmp)]
pub fn busy_pick(policy: SwapPolicy, candidates: &[Candidate], residents: &[ResidentFacts]) -> Option<BusyPick> {
    match policy {
        SwapPolicy::Ported => {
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
    }
}

/// The swap's olds (rule S5, Python: `serve/router.py::_swap`): with
/// co-resident off, `current` alone unless it is the head or there is none;
/// with co-resident on, the residents that conflict with the head and are
/// not holds, in the given order, without the head.
#[must_use]
pub fn victims(
    policy: SwapPolicy,
    head: ModelId,
    co_resident: bool,
    current: Option<ModelId>,
    residents: &[ResidentFacts],
) -> Vec<ModelId> {
    match policy {
        SwapPolicy::Ported => {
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
}
