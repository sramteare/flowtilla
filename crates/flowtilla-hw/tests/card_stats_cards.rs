//! The card side of the telemetry readings: the `Hardware::card_stats` round
//! trip through the fake, the procfs reader's `Unsupported`, the card list's
//! dedupe / drop / keep contract, the throttle words and the NVML unit figures:
//! everything behind the sampler's card figures that needs no driver (basalt @
//! 0db0a4faa serve/util/telemetry.py 113-121, 158-199, 202-203, 258-259,
//! 279-281).

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::cell::Cell;
use std::fs;
use std::path::Path;

use flowtilla_hw::card_stats::{
    card_list, choose_id, cpu_count_cores, dedupe_indices, kb_per_s_to_mb_per_s, milliwatts_to_watts, sample_cards,
    throttle_names, CardId, CardStats, GpuStatic, KeptCards, StaticInfo,
};
use flowtilla_hw::fake::FakeHardware;
use flowtilla_hw::hardware::{Hardware, HwError};
use flowtilla_hw::procfs::ProcFs;

/// A card with every `GPU_KEYS` figure read, to round-trip through the fake.
/// `CardStats` holds the index and the `GPU_KEYS` only (basalt @ 0db0a4faa
/// serve/util/telemetry.py 258-259); the name and the bus live in the static
/// block's `GpuStatic` (telemetry.py 288-290), not here.
fn full_card(index: u32) -> CardStats {
    CardStats {
        index: Some(index),
        util: Some(42),
        mem_used: Some(1024),
        mem_total: Some(8192),
        temp: Some(55),
        power: Some(150.0),
        power_limit: Some(250.0),
        pcie_gen: Some(4),
        pcie_gen_max: Some(4),
        pcie_width: Some(16),
        pcie_rx_mb: Some(1.5),
        pcie_tx_mb: Some(2.5),
        sm_clock: Some(1500),
        mem_clock: Some(5000),
        throttle: Some("power cap".to_owned()),
    }
}

/// The fake is the integrator's hook (`FakeHardware::set_card_stats`): what it
/// scripts is what `Hardware::card_stats` answers, and `None` answers
/// `Unsupported`.
///
/// adapted: Basalt's `Telemetry.sample` reads each card alone and keeps the
/// keys of `GPU_KEYS` (telemetry.py 258-259, 329-331); the fake stands in for
/// the card reader in the round trip.
#[test]
fn the_fake_round_trips_card_stats() {
    let hw = FakeHardware::new();
    hw.set_card_stats(Some(vec![full_card(0), full_card(1)]));
    assert_eq!(
        hw.card_stats(&[0, 1]).expect("the fake answers"),
        vec![full_card(0), full_card(1)]
    );
    hw.set_card_stats(None);
    let err = hw.card_stats(&[0]).expect_err("None answers Unsupported");
    assert!(matches!(err, HwError::Unsupported), "got {err:?}");
}

/// The procfs reader has no cards: the trait's default answers `Unsupported`
/// without touching the filesystem and without panicking - Basalt has no
/// procfs card path either (cards are NVML's, vram.py).
///
/// adapted: `Hardware::card_stats`'s default (hardware.rs) against Basalt's
/// NVML-only `gpu_reader` (telemetry.py 206-208).
#[test]
fn procfs_answers_unsupported() {
    let hw = ProcFs::new();
    let err = hw.card_stats(&[0]).expect_err("procfs has no cards");
    assert!(matches!(err, HwError::Unsupported), "got {err:?}");
}

/// The card list dedupes the indices keeping the first occurrence and reads
/// each unique index once: `[0, 0, 1]` reads cards 0 and 1, not three cards
/// (basalt @ 0db0a4faa serve/util/telemetry.py 279's `dict.fromkeys`).
#[test]
fn card_list_dedupes_indices_keeping_the_first() {
    let calls = Cell::new(0u32);
    let cards = card_list(&[0, 0, 1], |index| {
        calls.set(calls.get() + 1);
        Some(CardStats {
            util: Some(index * 10),
            ..CardStats::default()
        })
    });
    assert_eq!(cards.len(), 2, "[0, 0, 1] is the two cards 0 and 1");
    assert_eq!(cards[0].index, Some(0));
    assert_eq!(cards[0].util, Some(0));
    assert_eq!(cards[1].index, Some(1));
    assert_eq!(cards[1].util, Some(10));
    assert_eq!(calls.get(), 2, "each unique index is read once");
}

/// An empty index list means `[0]`: Basalt's `gpu_indices or [0]`
/// (basalt @ 0db0a4faa serve/util/telemetry.py 279).
#[test]
fn card_list_empty_reads_card_zero() {
    let cards = card_list(&[], |_| {
        Some(CardStats {
            util: Some(7),
            ..CardStats::default()
        })
    });
    assert_eq!(cards.len(), 1, "an empty list reads card 0");
    assert_eq!(cards[0].index, Some(0));
    assert_eq!(cards[0].util, Some(7));
}

/// A card whose handle cannot be opened is dropped: `read` answering `None`
/// (NVML's `device_by_index` failing) removes the card from the list, as
/// Basalt's `if g.ok()` does (basalt @ 0db0a4faa serve/util/telemetry.py 279).
#[test]
fn card_list_drops_a_card_that_cannot_be_opened() {
    let cards = card_list(&[0, 1, 2], |index| {
        if index == 1 {
            None
        } else {
            Some(CardStats {
                util: Some(index),
                ..CardStats::default()
            })
        }
    });
    assert_eq!(cards.len(), 2, "the unopenable card 1 is dropped");
    assert_eq!(cards[0].index, Some(0));
    assert_eq!(cards[1].index, Some(2));
}

/// A card that opened but whose read fails keeps its index with every field
/// `None`: `read` answering `Some` with the figures unset (NVML opened the
/// device but every call failed) keeps the card, as Basalt's sampler keeps a
/// card whose `read` raised with its `GPU_KEYS` all `None` (basalt @ 0db0a4faa
/// serve/util/telemetry.py 329-331).
#[test]
fn card_list_keeps_a_failed_read_with_nones() {
    let cards = card_list(&[0, 1], |index| {
        if index == 1 {
            Some(CardStats::default())
        } else {
            Some(CardStats {
                util: Some(5),
                ..CardStats::default()
            })
        }
    });
    assert_eq!(cards.len(), 2, "the failed card is kept, not dropped");
    assert_eq!(cards[1].index, Some(1), "it keeps its index");
    assert_eq!(cards[1].util, None);
    assert_eq!(cards[1].mem_used, None);
    assert_eq!(cards[1].throttle, None);
}

/// The dedupe Basalt does once at start-up (`dict.fromkeys(gpu_indices or
/// [0])`, basalt @ 0db0a4faa serve/util/telemetry.py 279) keeps the input
/// order - `[1, 0, 1]` gives `[1, 0]`, not a sorted `[0, 1]` - and an empty
/// list means `[0]`. One function serves both [`card_list`] and
/// `read_nvml_static`.
#[test]
fn dedupe_keeps_the_input_order_not_a_sort() {
    assert_eq!(dedupe_indices(&[1, 0, 1]), vec![1, 0], "order kept, not sorted");
    assert_eq!(dedupe_indices(&[0, 1, 0, 1, 0]), vec![0, 1]);
    assert_eq!(dedupe_indices(&[]), vec![0], "an empty list means [0]");
}

/// A card that opened when the list was built and fails on a later sample
/// stays in every sample with its index and every other key `None`: Basalt
/// builds `self.gpus` once at start-up (telemetry.py 279) and its `sample`
/// reads each kept card alone, a read that raised giving `r = {}` so the card
/// keeps its index with all `GPU_KEYS` `None` (telemetry.py 326-331). The
/// closure stands in for the card reader: it opens and reads, and answers
/// `None` once the card has died.
#[test]
fn a_card_that_died_after_the_list_was_built_is_kept_with_none_keys() {
    let dead = Cell::new(false);
    let open_and_read = |index: u32| {
        if dead.get() && index == 1 {
            None
        } else {
            Some(full_card(index))
        }
    };
    // Start-up: both cards open, the list keeps them in order.
    let list = card_list(&[1, 0], open_and_read);
    assert_eq!(
        list.iter().map(|card| card.index).collect::<Vec<_>>(),
        vec![Some(1), Some(0)]
    );
    // The card dies after start-up: every later read of it fails.
    dead.set(true);
    let sample = sample_cards(&list, open_and_read);
    assert_eq!(sample.len(), 2, "the dead card stays in every sample");
    assert_eq!(
        sample[0],
        CardStats {
            index: Some(1),
            ..CardStats::default()
        },
        "it keeps its index, every other key None"
    );
    assert_eq!(sample[1], full_card(0), "the healthy card reads as usual");
}

/// A card that could not be opened when the list was built never appears in a
/// sample: Basalt's `if g.ok()` filters it out of `self.gpus` at start-up
/// (telemetry.py 279), and `sample` iterates only that list (telemetry.py
/// 326) - a card that would open later is not added back.
#[test]
fn a_card_that_failed_at_start_never_appears_in_a_sample() {
    let open_and_read = |index: u32| {
        if index == 2 {
            None
        } else {
            Some(full_card(index))
        }
    };
    let list = card_list(&[0, 1, 2], open_and_read);
    assert_eq!(
        list.iter().map(|card| card.index).collect::<Vec<_>>(),
        vec![Some(0), Some(1)],
        "the unopenable card 2 is dropped at start-up"
    );
    let sample = sample_cards(&list, open_and_read);
    assert_eq!(
        sample.iter().map(|card| card.index).collect::<Vec<_>>(),
        vec![Some(0), Some(1)],
        "the dropped card is never read, even though it would open now"
    );
}

/// The [`CardId`] a scripted `identify` gives card `n`: its NVML UUID, named
/// `GPU-<n>` in these tests - `identify` answers `Some(gpu_id(n))` for a card
/// whose UUID reads.
fn gpu_id(index: u32) -> CardId {
    CardId::Uuid(format!("GPU-{index}"))
}

/// The scripted `read` of the kept-card tests: answers `full_card(n)` for the
/// id string `GPU-<n>`.
fn read_gpu(id: &str) -> Option<CardStats> {
    let digits = id.strip_prefix("GPU-")?;
    digits.parse::<u32>().ok().map(full_card)
}

/// The scripted `read` of the kept-card tests, in the shape
/// [`KeptCards::sample`] takes: answers by the kept id's string where the card
/// has one, and by the index for `CardId::Index`, as `read_nvml` looks a card
/// with neither identity up by its index.
fn read_kept(index: u32, id: &CardId) -> Option<CardStats> {
    match id {
        CardId::Uuid(id) | CardId::Bus(id) => read_gpu(id),
        CardId::Index => Some(full_card(index)),
    }
}

/// The kept list through [`KeptCards`]: a card that was identified when the
/// list was built and fails its read on a later sample stays in every sample
/// with its index and every other key `None`. Basalt keeps `self.gpus` between
/// samples (telemetry.py 279) and its `sample` reads each kept card alone, a
/// read that raised giving `r = {}` (telemetry.py 326-331) - so the read
/// failure that would have dropped the card at build time only empties its
/// figures once the card is kept. The sample number is what the scripted
/// `read` reads to fail one card later on.
#[test]
fn kept_cards_keep_a_card_that_dies_later_with_none_keys() {
    let kept = KeptCards::default();
    let sample_number = Cell::new(1u32);
    let identify = |index: u32| Some(gpu_id(index));
    let read = |index: u32, id: &CardId| {
        if *id == gpu_id(1) && sample_number.get() >= 2 {
            None
        } else {
            read_kept(index, id)
        }
    };
    // The first call builds the list: all three cards identify.
    let first = kept.sample(&[0, 1, 2], identify, read);
    assert_eq!(
        first,
        vec![full_card(0), full_card(1), full_card(2)],
        "the first sample is the list just built"
    );
    // Card 1's reads start failing: the kept list keeps it, None keys.
    sample_number.set(2);
    let second = kept.sample(&[0, 1, 2], identify, read);
    assert_eq!(second.len(), 3, "the card that died stays in the sample");
    assert_eq!(
        second[1],
        CardStats {
            index: Some(1),
            ..CardStats::default()
        },
        "it keeps its index with every other key None"
    );
    assert_eq!(second[0], full_card(0), "the healthy cards read as usual");
    assert_eq!(second[2], full_card(2), "the healthy cards read as usual");
}

/// A card that could not be identified when the list was first built is not in
/// it, so it never appears in a later sample either: Basalt's `if g.ok()`
/// filters it out at start-up (telemetry.py 279) and `sample` iterates only the
/// kept list (telemetry.py 326) - a card that would open later is not added
/// back. Through [`KeptCards`] the same holds across the `sample` calls, later
/// ones taking the stored list and never rebuilding it.
#[test]
fn kept_cards_leave_out_a_card_that_failed_at_the_first_build() {
    let kept = KeptCards::default();
    let sample_number = Cell::new(1u32);
    let identify = |index: u32| {
        if index == 1 && sample_number.get() == 1 {
            None
        } else {
            Some(gpu_id(index))
        }
    };
    let first = kept.sample(&[0, 1], identify, read_kept);
    sample_number.set(2);
    let second = kept.sample(&[0, 1], identify, read_kept);
    assert_eq!(
        first.iter().map(|card| card.index).collect::<Vec<_>>(),
        vec![Some(0)],
        "the card that failed at the first build is not in the first sample"
    );
    assert_eq!(
        second.iter().map(|card| card.index).collect::<Vec<_>>(),
        vec![Some(0)],
        "the card that identifies later is not added to the kept list"
    );
    assert_eq!(first, vec![full_card(0)]);
    assert_eq!(second, vec![full_card(0)], "the kept card reads as usual");
}

/// The kept list is built once and never rebuilt (telemetry.py 279's
/// `self.gpus`, sampled only at 324-331): a call listing the indices in another
/// order must neither reorder the kept list nor bring back a card the first
/// build dropped, and a card whose reads fail now keeps its index with every
/// figure `None` (telemetry.py 329-331's `r = {}` over the kept pair). Basalt
/// samples `self.gpus` in build order whatever a later call would have listed,
/// so the kept order survives here too.
#[test]
fn kept_cards_never_rebuild_on_a_different_order() {
    let kept = KeptCards::default();
    let gpu1_dead = Cell::new(false);
    let identify = |index: u32| Some(gpu_id(index));
    let read = |index: u32, id: &CardId| {
        if *id == gpu_id(1) && gpu1_dead.get() {
            None
        } else {
            read_kept(index, id)
        }
    };
    let first = kept.sample(&[0, 1, 2], identify, read);
    assert_eq!(
        first,
        vec![full_card(0), full_card(1), full_card(2)],
        "the first sample is the list just built"
    );
    gpu1_dead.set(true);
    let second = kept.sample(&[2, 1, 0], identify, read);
    assert_eq!(
        second.iter().map(|card| card.index).collect::<Vec<_>>(),
        vec![Some(0), Some(1), Some(2)],
        "the kept order survives a call listing another order"
    );
    assert_eq!(second[0], full_card(0), "the healthy cards read as usual");
    assert_eq!(
        second[1],
        CardStats {
            index: Some(1),
            ..CardStats::default()
        },
        "the dead card keeps its index with every figure None"
    );
    assert_eq!(second[2], full_card(2), "the healthy cards read as usual");
}

/// A later call may list a subset of the indices: the sample is the kept cards
/// whose index is listed, in kept order, and nothing else - the kept list is
/// not rebuilt from the subset (telemetry.py 279 builds `self.gpus` once,
/// telemetry.py 324-331 only reads the kept pairs), so the call still answers
/// the dead card with its index and every figure `None`, exactly once.
#[test]
fn kept_cards_never_rebuild_on_a_subset() {
    let kept = KeptCards::default();
    let gpu1_dead = Cell::new(false);
    let identify = |index: u32| Some(gpu_id(index));
    let read = |index: u32, id: &CardId| {
        if *id == gpu_id(1) && gpu1_dead.get() {
            None
        } else {
            read_kept(index, id)
        }
    };
    let first = kept.sample(&[0, 1, 2], identify, read);
    assert_eq!(first.len(), 3, "the first sample is the list just built");
    gpu1_dead.set(true);
    let second = kept.sample(&[1], identify, read);
    assert_eq!(
        second,
        vec![CardStats {
            index: Some(1),
            ..CardStats::default()
        }],
        "a subset call samples its kept card alone, with every figure None"
    );
}

/// An empty index list still samples card 0 on every call: `dedupe_indices`
/// turns `[]` into `[0]` - Basalt's `gpu_indices or [0]` (telemetry.py 279) -
/// so the kept list holds card 0, and the sample's "the caller lists it"
/// filter must run against that deduped list, not the raw call list: filtering
/// on the empty raw list would keep the kept card 0 out of every sample, even
/// though it is exactly the card the empty list names.
#[test]
fn kept_cards_with_no_indices_sample_card_zero() {
    let kept = KeptCards::default();
    let identify = |index: u32| Some(gpu_id(index));
    let first = kept.sample(&[], identify, read_kept);
    assert_eq!(
        first,
        vec![full_card(0)],
        "an empty index list samples card 0, the dedupe's implicit one"
    );
    let second = kept.sample(&[], identify, read_kept);
    assert_eq!(
        second,
        vec![full_card(0)],
        "a later empty call samples the kept card 0 too"
    );
}

/// A card that could not be identified at the first build is dropped forever
/// (telemetry.py 279's `if g.ok()` filter, applied once when `self.gpus` is
/// built): a later call listing it - alone or together with the kept card -
/// must not add it back, even though it would identify now. A rebuild would.
#[test]
fn a_card_dropped_at_the_first_build_never_returns() {
    let kept = KeptCards::default();
    let sample_number = Cell::new(1u32);
    let identify = |index: u32| {
        if index == 1 && sample_number.get() == 1 {
            None
        } else {
            Some(gpu_id(index))
        }
    };
    let first = kept.sample(&[0, 1], identify, read_kept);
    sample_number.set(2);
    let second = kept.sample(&[1, 0], identify, read_kept);
    let third = kept.sample(&[1], identify, read_kept);
    assert_eq!(first, vec![full_card(0)], "the drop happens at the build");
    assert_eq!(
        second,
        vec![full_card(0)],
        "the card that dropped at the build does not return when it identifies now"
    );
    assert_eq!(third, Vec::new(), "nor when it is the only one listed");
}

/// The kept pair's identity, not its index, is what a sample reads: if NVML
/// renumbers its devices after a GPU is lost, the index NVML now answers is a
/// different card's, while Basalt's kept `(index, handle)` pair (telemetry.py
/// 279) still names the dead card, whose read raises - and `sample` then shows
/// the dead card's index with every figure `None` (telemetry.py 329-331). So
/// the renumbered device must not take the dead card's place in the answer, and
/// the id the dead card kept must not be swapped for the index's new one.
#[test]
fn a_renumbered_device_does_not_take_a_dead_cards_place() {
    let kept = KeptCards::default();
    let sample_number = Cell::new(1u32);
    let read_gpu2 = Cell::new(false);
    let identify = |index: u32| {
        match index {
            // After the first sample GPU-1 is gone and NVML answers index 1
            // with the device that kept its UUID as GPU-2.
            1 if sample_number.get() >= 2 => Some(gpu_id(2)),
            _ => Some(gpu_id(index)),
        }
    };
    let read = |index: u32, id: &CardId| {
        if *id == gpu_id(2) {
            read_gpu2.set(true);
        }
        if *id == gpu_id(1) && sample_number.get() >= 2 {
            None
        } else {
            read_kept(index, id)
        }
    };
    let first = kept.sample(&[0, 1], identify, read);
    assert_eq!(first, vec![full_card(0), full_card(1)], "both cards live at the build");
    sample_number.set(2);
    let second = kept.sample(&[0, 1], identify, read);
    assert_eq!(second[0], full_card(0), "the live card reads as usual");
    assert_eq!(
        second[1],
        CardStats {
            index: Some(1),
            ..CardStats::default()
        },
        "index 1 still names the dead card, with every figure None"
    );
    assert!(
        !read_gpu2.get(),
        "the sample reads kept identities, never the index's new one"
    );
}

/// A card whose handle opens at the build but whose identity cannot be read -
/// a vGPU, a MIG instance, a restricted container: the UUID read fails while
/// `g.ok()` holds - is kept like every other opened card (basalt @ 0db0a4faa
/// serve/util/telemetry.py 80-83, 92-93, 279 keep every card whose handle
/// opened, without asking NVML for a UUID) and sampled by its index from then
/// on: `identify` answers `Some(CardId::Index)` for it, the build keeps it,
/// and every sample reads it as `read(index, &CardId::Index)`. When that read
/// starts failing the
/// card stays, with index 1 and every figure `None` (telemetry.py 329-331's
/// `r = {}` over the kept pair), like a kept card with an identity whose read
/// fails. Dropping it at the build - keeping only `Some(Some(_))` - is what
/// the Python never does and this test does not allow.
#[test]
fn a_card_without_a_readable_uuid_is_kept_and_sampled_by_index() {
    let kept = KeptCards::default();
    let gpu1_dead = Cell::new(false);
    let identify = |index: u32| {
        if index == 1 {
            Some(CardId::Index)
        } else {
            Some(gpu_id(index))
        }
    };
    let read = |index: u32, id: &CardId| {
        if index == 1 && *id == CardId::Index && gpu1_dead.get() {
            None
        } else {
            read_kept(index, id)
        }
    };
    let first = kept.sample(&[0, 1], identify, read);
    assert_eq!(
        first,
        vec![full_card(0), full_card(1)],
        "the card without a readable identity is kept at the build and read through read(1, &CardId::Index)"
    );
    gpu1_dead.set(true);
    let second = kept.sample(&[0, 1], identify, read);
    assert_eq!(second.len(), 2, "the card without an identity stays in the sample");
    assert_eq!(second[0], full_card(0), "the card with an identity reads as usual");
    assert_eq!(
        second[1],
        CardStats {
            index: Some(1),
            ..CardStats::default()
        },
        "the card that stopped answering keeps index 1 with every figure None"
    );
}

/// [`choose_id`] picks the identity in the order NVML gave it: a UUID that
/// read wins over a bus id that read too and over no bus id at all, the bus
/// id is the identity when only it read, and only a card with neither falls
/// to `CardId::Index` - the one identity that can name another card after
/// NVML renumbers.
#[test]
fn choose_id_prefers_uuid_then_bus_then_index() {
    let uuid = "GPU-1".to_owned();
    let bus = "0000:02:00.0".to_owned();
    assert_eq!(
        choose_id(Some(uuid.clone()), Some(bus.clone())),
        CardId::Uuid(uuid.clone()),
        "a UUID that read wins even when the bus id read too"
    );
    assert_eq!(
        choose_id(Some(uuid.clone()), None),
        CardId::Uuid(uuid),
        "a UUID that read wins when the bus id did not read"
    );
    assert_eq!(
        choose_id(None, Some(bus.clone())),
        CardId::Bus(bus),
        "the bus id is the identity when the UUID did not read"
    );
    assert_eq!(
        choose_id(None, None),
        CardId::Index,
        "a card with neither identity is found by its index"
    );
}

/// A card whose UUID cannot be read but whose PCI bus id can - a vGPU, a MIG
/// instance, a restricted container: the UUID read fails while the handle
/// opened and `pci_info` still answers - identifies as `CardId::Bus` at the
/// build (basalt @ 0db0a4faa serve/util/telemetry.py 80-83, 92-93, 279 keep
/// every card whose handle opened) and is found again by that bus id on every
/// sample: the bus id survives an NVML renumbering just like the UUID, so the
/// renumbered device NVML now answers under index 1 - a different card here -
/// must not take card 1's place, and `read` must never be called with
/// `CardId::Index` for card 1. Storing `CardId::Index` for a card that has a
/// bus id - or reading the kept bus-id card by index - is what this test does
/// not allow.
#[test]
fn a_card_without_a_uuid_is_found_again_by_its_bus_id() {
    let kept = KeptCards::default();
    let bus = "0000:02:00.0";
    let asked_by_index = Cell::new(false);
    let identify = |index: u32| match index {
        1 => Some(CardId::Bus(bus.to_owned())),
        _ => Some(gpu_id(index)),
    };
    let read = |_index: u32, id: &CardId| match id {
        CardId::Uuid(uuid) => read_gpu(uuid),
        CardId::Bus(b) => {
            assert_eq!(b, bus, "the only kept bus id is card 1's");
            Some(full_card(1))
        }
        CardId::Index => {
            // NVML renumbered: index 1 now answers a different card - one
            // with a figure no other card here has. `sample` overwrites the
            // index with the kept one, so a card differing from full_card(1)
            // only by its index (the old full_card(9)) would equal
            // full_card(1) and the equality below could not tell the two
            // cards apart; the distinct mem_used can.
            asked_by_index.set(true);
            Some(CardStats {
                mem_used: Some(999_999),
                ..full_card(1)
            })
        }
    };
    let first = kept.sample(&[0, 1], identify, read);
    assert_eq!(
        first,
        vec![full_card(0), full_card(1)],
        "the card without a UUID is kept under its bus id"
    );
    let second = kept.sample(&[0, 1], identify, read);
    assert_eq!(
        second,
        vec![full_card(0), full_card(1)],
        "card 1 answers its own figures again through its bus id, not the renumbered index's card"
    );
    assert!(
        !asked_by_index.get(),
        "read is never called with CardId::Index for a card kept under its bus id"
    );
}

/// A card with neither identity - the UUID read fails and `pci_info` fails
/// too - falls back to the last identity, `CardId::Index`: `identify` answers
/// `Some(CardId::Index)` (the handle opened, so the card is kept like every
/// other, telemetry.py 80-83, 92-93, 279), the build stores the index, and
/// every sample reads it as `read(index, &CardId::Index)`, whose answer gets
/// the kept index. This is the one identity that can name another card after
/// NVML renumbers - accepted only because no better identity exists for this
/// card, where Basalt's kept handle could not renumber.
#[test]
fn a_card_with_neither_identity_falls_back_to_its_index() {
    let kept = KeptCards::default();
    let identify = |index: u32| {
        if index == 1 {
            Some(CardId::Index)
        } else {
            Some(gpu_id(index))
        }
    };
    let first = kept.sample(&[0, 1], identify, read_kept);
    assert_eq!(
        first,
        vec![full_card(0), full_card(1)],
        "read(1, &CardId::Index) answers card 1's figures and they get the kept index"
    );
    let second = kept.sample(&[0, 1], identify, read_kept);
    assert_eq!(
        second,
        vec![full_card(0), full_card(1)],
        "a later sample finds the index card by its index again"
    );
}

/// The throttle words: the bits Basalt lists (`THROTTLE_REASONS`, telemetry.py
/// 202-203), joined with ", " in that table's order; no reason set is the empty
/// string, while NVML being unable to say is the `None` the caller keeps
/// (`read_card`'s `Option`, telemetry.py 113-121). The idle and
/// applications-clocks bits are not throttling reasons (telemetry.py 201).
///
/// Python: `_Nvml.throttle` and `THROTTLE_REASONS` (telemetry.py 113-121,
/// 201-203).
#[test]
fn throttle_names_follow_the_table_and_skip_idle() {
    assert_eq!(throttle_names(0), "", "no reason set is the empty string");
    assert_eq!(
        throttle_names(0x1 | 0x2),
        "",
        "idle and application clocks are not reasons"
    );
    assert_eq!(throttle_names(0x4 | 0x40), "power cap, hardware thermal");
    assert_eq!(
        throttle_names(0x80 | 0x4),
        "power cap, power brake",
        "the table's order"
    );
    assert_eq!(
        throttle_names(0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80),
        "power cap, hardware slowdown, sync boost, thermal, hardware thermal, power brake"
    );
}

/// The NVML unit figures, each divided as Basalt divides them: milliwatts to
/// watts (telemetry.py 184-187) and the `PCIe` throughput's KB/s by 1024 into
/// the `pcie_rx_mb`/`pcie_tx_mb` figures (telemetry.py 191-194). A field that
/// failed to read stays `None` at the card, never 0 - the conversion sees a
/// number only once NVML has answered one.
///
/// Python: `_Nvml.read` (telemetry.py 184-187, 191-194).
#[test]
fn power_and_pcie_figures_are_divided_as_nvml_reports_them() {
    assert_eq!(Some(milliwatts_to_watts(150_000)), Some(150.0));
    assert_eq!(Some(milliwatts_to_watts(0)), Some(0.0));
    assert_eq!(Some(kb_per_s_to_mb_per_s(1024)), Some(1.0));
    assert_eq!(Some(kb_per_s_to_mb_per_s(2048)), Some(2.0));
}

/// The fake is the integrator's hook for the static block too
/// (`FakeHardware::set_card_static`): what it scripts is what
/// `Hardware::card_static` answers, and `None` answers `Unsupported`.
///
/// adapted: Basalt builds the static block once in `Telemetry.__init__`
/// (telemetry.py 287-296); the fake stands in for the reader in the round trip.
#[test]
fn the_fake_round_trips_card_static() {
    let hw = FakeHardware::new();
    let info = StaticInfo {
        gpus: vec![GpuStatic {
            index: 3,
            name: Some("Tesla T4".to_owned()),
            bus: Some("0000:3b:00.0".to_owned()),
        }],
        cpu_name: Some("Intel(R) Xeon(R) CPU E5-2620 v4 @ 2.10GHz".to_owned()),
        cores: Some(8),
        threads: Some(16),
        driver: Some("535.129.03".to_owned()),
        cuda: Some("12.2".to_owned()),
    };
    hw.set_card_static(Some(info.clone()));
    assert_eq!(hw.card_static(&[0, 1]).expect("the fake answers"), info);
    hw.set_card_static(None);
    let err = hw.card_static(&[0]).expect_err("None answers Unsupported");
    assert!(matches!(err, HwError::Unsupported), "got {err:?}");
}

/// The procfs reader has no static card block either: the trait's default
/// answers `Unsupported` without touching the filesystem and without
/// panicking - Basalt's static block reads the cards only through the NVML
/// reader (telemetry.py 286-295, 206-208).
///
/// adapted: `Hardware::card_static`'s default (hardware.rs) against Basalt's
/// NVML-only card side of the static block.
#[test]
fn procfs_answers_unsupported_card_static() {
    let hw = ProcFs::new();
    let err = hw.card_static(&[0]).expect_err("procfs has no static block");
    assert!(matches!(err, HwError::Unsupported), "got {err:?}");
}

/// `StaticInfo` and `GpuStatic` carry exactly Basalt's static-block keys, and
/// the destructurings below (no `..`) are the assertion: a field added,
/// renamed or removed makes this test file fail to compile.
///
/// Python: `Telemetry.__init__`'s `self.static` (basalt @ 0db0a4faa
/// serve/util/telemetry.py 288-296) is the dict
/// `{"gpus": [{"index": i, "name": ..., "bus": ...}, ...], "cpu_name": ...,
/// "cores": ..., "threads": ..., "driver": ..., "cuda": ...}` - the card list
/// with its `index`/`name`/`bus` per card (telemetry.py 288-290), then
/// `cpu_name`, `cores`, `threads`, `driver` and `cuda`.
#[test]
fn static_info_has_basalts_keys() {
    let StaticInfo {
        gpus,
        cpu_name,
        cores,
        threads,
        driver,
        cuda,
    } = StaticInfo::default();
    assert!(gpus.is_empty(), "\"gpus\" is Basalt's list of index/name/bus");
    assert_eq!(cpu_name, None, "\"cpu_name\" is Basalt's _cpu_name()");
    assert_eq!(cores, None, "\"cores\" is psutil's cpu_count(logical=False)");
    assert_eq!(threads, None, "\"threads\" is os.cpu_count()");
    assert_eq!(driver, None, "\"driver\" is the NVML driver version");
    assert_eq!(cuda, None, "\"cuda\" is the driver's newest CUDA");
    let GpuStatic { index, name, bus } = GpuStatic::default();
    assert_eq!(index, 0, "\"index\" is the NVML index (telemetry.py 289)");
    assert_eq!(name, None, "\"name\" is g.name() (telemetry.py 289)");
    assert_eq!(bus, None, "\"bus\" is g.bus_id() (telemetry.py 289)");
}

/// A corrupt cpuinfo whose `cpu cores` sum passes `u32::MAX` must not overflow:
/// two `physical id` blocks each claim 4294967295 cores, and psutil's method #2
/// sums them per `physical id` (psutil 7.2.2 psutil/_pslinux.py 594-602) - in
/// Python a sum cannot overflow, so the only question for the u32 answer is that
/// the sampler survives; a figure that does not fit a u32 is the `None` the
/// caller keeps, never a panic that takes the sampler down (the figure is
/// `Option` here: unreadable is `None`, never a crash). The fixture root has no
/// `cpu[0-9]*/topology` files, so the topology method finds nothing and the sum
/// method is the one taken.
///
/// Python: `psutil.cpu_count(logical=False)` (psutil 7.2.2 psutil/_pslinux.py
/// 564-602) behind Basalt's `cores` (basalt @ 0db0a4faa serve/util/telemetry.py
/// 292).
#[test]
fn cpu_count_cores_does_not_overflow_on_a_corrupt_cpuinfo() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("card_stats-cores_overflow");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("proc")).expect("the scratch dir");
    fs::write(
        dir.join("proc").join("cpuinfo"),
        "processor\t: 0\nphysical id\t: 0\ncpu cores\t: 4294967295\n\n\
         processor\t: 1\nphysical id\t: 1\ncpu cores\t: 4294967295\n\n",
    )
    .expect("the fixture");
    assert_eq!(
        cpu_count_cores(&dir),
        None,
        "a sum past u32::MAX is no answer, never a panic"
    );
}
