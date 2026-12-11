//! Per-card and host statistics for telemetry (lane F, TM1): the readings
//! behind `Hardware::card_stats` and the host sampler, at parity with
//! Basalt's `serve/util/telemetry.py` at 0db0a4faa. The card figures are
//! `_Nvml.read`'s (telemetry.py 158-199) under `GPU_KEYS` (telemetry.py
//! 258-259). The host figures follow the psutil path Basalt's live server
//! takes - its venv has psutil 7.2.2, so `Telemetry.sample` always reads
//! psutil, never the `_CpuRamFallback`: `psutil.cpu_percent` (psutil 7.2.2
//! psutil/__init__.py 1789-1860), `psutil.virtual_memory` (psutil 7.2.2
//! psutil/_pslinux.py 306-380) and `psutil.disk_io_counters` (psutil 7.2.2
//! psutil/_pslinux.py 1028-1130), under `Telemetry.sample`'s field order and
//! error paths (telemetry.py 332-346). The static block is `Telemetry.__init__`'s
//! (telemetry.py 287-296), its `cores` being psutil's `cpu_count_cores`.
//!
//! Every figure is `Option`: unreadable is `None`, never 0 - a 0 power figure
//! and an unreadable power figure mean different things to whoever reads the
//! telemetry. Each NVML field is read alone, so one field that fails does not
//! take the others with it, and a card that cannot be read at all keeps its
//! place in the list with its index set and its failed fields `None`
//! ([`KeptCards::sample`]).
//!
//! The NVML entry points live in the crate's private `nvml_read` module, not
//! here: they reach the cards through the crate's own handle, and keeping them
//! apart is what lets this module name no NVML type at all. No NVML type
//! appears in a `pub` signature here either, so the handle stays inside the
//! crate. The procfs side ([`HostReader`], [`static_host`], [`cpu_count_cores`])
//! reads a root, so the tests reach fixture trees.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// One card's statistics, as the telemetry sampler shows them: the NVML index
/// and every `GPU_KEYS` figure in the order Basalt lists them (basalt @
/// 0db0a4faa serve/util/telemetry.py 258-259). The card's name and PCI address
/// are not here: they are read once into the static block's [`GpuStatic`]
/// (telemetry.py 288-290), not per sample.
///
/// A figure that could not be read is `None`, never 0: Basalt's `_Nvml.read`
/// leaves a key out when its call fails and the sampler's `r.get(k)` answers
/// `None` for it (telemetry.py 158-199, 331).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CardStats {
    /// The index NVML knows the card by.
    pub index: Option<u32>,
    /// GPU utilization, percent of the past sample period (telemetry.py 163).
    pub util: Option<u32>,
    /// Device memory allocated, in bytes (telemetry.py 172).
    pub mem_used: Option<u64>,
    /// Device memory total, in bytes (telemetry.py 172).
    pub mem_total: Option<u64>,
    /// The GPU die's temperature, in Celsius (telemetry.py 183).
    pub temp: Option<u32>,
    /// Power draw, in watts - NVML's milliwatts over 1000 (telemetry.py
    /// 184-185).
    pub power: Option<f64>,
    /// The enforced power limit, in watts - NVML's milliwatts over 1000
    /// (telemetry.py 186-187).
    pub power_limit: Option<f64>,
    /// The `PCIe` link generation the card runs now; it drops at idle
    /// (telemetry.py 189).
    pub pcie_gen: Option<u32>,
    /// The `PCIe` link generation the card supports (telemetry.py 190).
    pub pcie_gen_max: Option<u32>,
    /// The `PCIe` link width the card runs now (telemetry.py 191).
    pub pcie_width: Option<u32>,
    /// `PCIe` bytes received per second, as MB/s - NVML's KB/s over 1024
    /// (telemetry.py 192-193).
    pub pcie_rx_mb: Option<f64>,
    /// `PCIe` bytes sent per second, as MB/s - NVML's KB/s over 1024
    /// (telemetry.py 192-194).
    pub pcie_tx_mb: Option<f64>,
    /// The SM clock, in MHz (telemetry.py 195).
    pub sm_clock: Option<u32>,
    /// The memory clock, in MHz (telemetry.py 196).
    pub mem_clock: Option<u32>,
    /// Why the clocks are held down, in words: the reason names joined with
    /// ", " in `THROTTLE_REASONS`' order, `""` when no reason holds, and `None`
    /// when NVML cannot say (telemetry.py 113-121). An idle card's low clocks
    /// and a set application clock are not reasons (telemetry.py 201).
    pub throttle: Option<String>,
}

/// One host sample: the CPU load and the RAM, from two `/proc/stat` and one
/// `/proc/meminfo` read, and the disk read rate since the previous sample
/// (basalt @ 0db0a4faa serve/util/telemetry.py 332-346). Every figure is
/// `Option`: unreadable is `None`, never 0.
#[derive(Debug, Clone, PartialEq)]
pub struct HostStats {
    /// The whole machine's CPU load, percent, by psutil's `cpu_percent`
    /// (psutil 7.2.2 psutil/__init__.py 1789-1860): the busy time - the total
    /// delta minus `idle` minus `iowait` - over the total delta - the sum of the
    /// field deltas minus `guest` and `guest_nice` - times 100, rounded to one
    /// decimal. A zero total is `0.0`, never `None`; the first read is psutil's
    /// zero delta, also `0.0`.
    pub cpu: Option<f64>,
    /// The CPU load of every logical CPU, in the file's order, by the same
    /// formula as `cpu`, one entry per `cpuN` pair matched like psutil's `zip`
    /// (psutil 7.2.2 psutil/__init__.py 1858-1860); the first read is one `0.0`
    /// per core.
    pub cpu_cores: Option<Vec<f64>>,
    /// RAM in use, in bytes: `MemTotal` - the available memory, `MemAvailable`
    /// or [`calculate_avail_vmem`]'s estimate (psutil 7.2.2
    /// psutil/_pslinux.py 385-408).
    pub ram_used: Option<u64>,
    /// The total RAM, in bytes: `MemTotal` (psutil 7.2.2
    /// psutil/_pslinux.py 324).
    pub ram_total: Option<u64>,
    /// The page cache, in bytes: `Cached` + `SReclaimable` (`SReclaimable` 0
    /// when absent), as psutil's `virtual_memory` sums them (psutil 7.2.2
    /// psutil/_pslinux.py 332-343).
    pub ram_cached: Option<u64>,
    /// The disk read rate, in MB/s: the storage devices' sectors read (x512
    /// bytes, nowrap-corrected) over the seconds between the two samples, over
    /// 2^20, floored at 0 - and `None` on the first read and when time did not
    /// advance (basalt @ 0db0a4faa serve/util/telemetry.py 308-322).
    pub disk_read_mb: Option<f64>,
}

/// One card in the static block: its NVML index and the two identity figures
/// (basalt @ 0db0a4faa serve/util/telemetry.py 288-290).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuStatic {
    /// The index NVML knows the card by.
    pub index: u32,
    /// The card's name, or `None` where it could not be read.
    pub name: Option<String>,
    /// The card's PCI address, or `None` where it could not be read.
    pub bus: Option<String>,
}

/// The static machine block, read once: the cards, the CPU and the driver
/// versions (basalt @ 0db0a4faa serve/util/telemetry.py 287-296).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StaticInfo {
    /// The cards that could be opened, in the order they were listed - a card
    /// NVML does not know is not listed (telemetry.py 281, 288-290).
    pub gpus: Vec<GpuStatic>,
    /// The CPU's model name, from `/proc/cpuinfo`'s first "model name" line
    /// (telemetry.py 212-221).
    pub cpu_name: Option<String>,
    /// The physical core count, by [`cpu_count_cores`] - psutil's
    /// `cpu_count(logical=False)` (telemetry.py 292).
    pub cores: Option<u32>,
    /// The logical CPU count, as `os.cpu_count()` (telemetry.py 293).
    pub threads: Option<u32>,
    /// The NVIDIA driver version (telemetry.py 141-145, 294).
    pub driver: Option<String>,
    /// The newest CUDA the driver supports, as "major.minor" (telemetry.py
    /// 147-156, 295).
    pub cuda: Option<String>,
}

/// The listed indices deduped keeping the first occurrence, an empty list
/// meaning `[0]` - Basalt's `dict.fromkeys(gpu_indices or [0])` (basalt @
/// 0db0a4faa serve/util/telemetry.py 279), done once at start-up. One function
/// serves [`card_list`] and `read_nvml_static`, as Basalt dedupes the list
/// once.
#[must_use]
pub fn dedupe_indices(indices: &[u32]) -> Vec<u32> {
    let mut seen = std::collections::BTreeSet::new();
    let mut order: Vec<u32> = Vec::new();
    for &index in indices {
        if seen.insert(index) {
            order.push(index);
        }
    }
    if order.is_empty() {
        vec![0]
    } else {
        order
    }
}

/// The card list for telemetry, built once at start-up: Basalt's
/// `Telemetry.__init__` card list (basalt @ 0db0a4faa serve/util/telemetry.py
/// 279) - the indices deduped by [`dedupe_indices`], an empty list meaning
/// `[0]`. `read` opens one card and answers its figures: `None` - the handle
/// could not be opened, NVML's `device_by_index` refusing the index - drops
/// the card from the list, as Basalt's `if g.ok()` does; `Some` keeps it, the
/// listed index filling `index`, even when every figure inside is `None`
/// because the card's reads failed (telemetry.py 329-331). So one bad card
/// never fails the list, and a card that cannot be opened is not listed at
/// all. The list Basalt then keeps and samples is [`KeptCards::sample`]'s;
/// this function is the build half on its own.
#[must_use]
pub fn card_list(indices: &[u32], read: impl Fn(u32) -> Option<CardStats>) -> Vec<CardStats> {
    dedupe_indices(indices)
        .into_iter()
        .filter_map(|index| {
            let mut stats = read(index)?;
            stats.index = Some(index);
            Some(stats)
        })
        .collect()
}

/// One sample over the kept cards (basalt @ 0db0a4faa serve/util/telemetry.py
/// 324-331): `sample` iterates the list built at start-up and reads each card
/// alone - a card whose `read` raised gives `r = {}`, so the card keeps its
/// index with every `GPU_KEYS` figure `None` (telemetry.py 329-331's `r.get`
/// over the empty dict). `read` answers one index's figures; `None` - the card
/// cannot be opened or read now - gives `{index, every figure None}`, and the
/// card stays in the sample. The kept cards stand in for [`KeptCards`]' kept
/// pairs; [`card_list`] sets the indices. A card without one reads as index 0,
/// as `gpu_indices or [0]` does (telemetry.py 279).
#[must_use]
pub fn sample_cards(kept: &[CardStats], read: impl Fn(u32) -> Option<CardStats>) -> Vec<CardStats> {
    kept.iter()
        .map(|card| {
            let index = card.index.unwrap_or_default();
            match read(index) {
                Some(mut stats) => {
                    stats.index = Some(index);
                    stats
                }
                None => CardStats {
                    index: Some(index),
                    ..CardStats::default()
                },
            }
        })
        .collect()
}

/// How a kept card is found again each sample: by its NVML UUID, else by its
/// PCI bus id, else by its index (the last can name another card after NVML
/// renumbers; it is used only for a card with neither identity).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CardId {
    Uuid(String),
    Bus(String),
    Index,
}

/// The identity a kept card is found by: its UUID when one was read, else its PCI bus id, else its index (the last can name another card after NVML renumbers).
#[must_use]
pub fn choose_id(uuid: Option<String>, bus: Option<String>) -> CardId {
    match (uuid, bus) {
        (Some(uuid), _) => CardId::Uuid(uuid),
        (None, Some(bus)) => CardId::Bus(bus),
        (None, None) => CardId::Index,
    }
}

/// The card list Basalt builds once when its sampler starts and then keeps:
/// `Telemetry.__init__`'s `self.gpus` (basalt @ 0db0a4faa
/// serve/util/telemetry.py 279) is built there once, as `(index, device
/// handle)` pairs - every card whose handle opened is kept, the `g.ok()`
/// (telemetry.py 80-83, 92-93, 279) asks only that the handle opened, never
/// whether NVML will give a UUID for it - and never rebuilt; every later
/// `sample` reads that kept list alone (telemetry.py 324-331), so a card kept
/// at the build whose read fails now stays in the sample with its index and
/// every figure `None` (telemetry.py 329-331's `r = {}` over the kept pair)
/// instead of dropping out, and a card the build dropped never joins it.
/// `nvml_wrapper::Device` borrows the `Nvml` handle, so a handle cannot be
/// stored; a kept pair is `(index, identity)`, and the identity is a
/// [`CardId`] read at the build: the card's NVML UUID where one read, else its
/// PCI bus id where `pci_info` answered (vGPU, MIG, restricted containers fail
/// the UUID read while the handle opened, and the bus id usually still does),
/// else its index - the last, for a card with neither. A card kept by UUID or
/// bus id is found again by that identity, so a device NVML renumbered after a
/// GPU was lost cannot take a dead card's place; only a `CardId::Index` card
/// is found again by its index, and that lookup can name another card after a
/// renumbering. It is the best available for such a card without the handle:
/// Basalt reads the handle it kept, and a handle cannot renumber.
/// The kept pair: the index the card was built under and its [`CardId`], the
/// identity `identify` answered at the build. One alias for the tuple keeps
/// the kept list a readable type.
type KeptPair = (u32, CardId);

#[allow(clippy::disallowed_types)] // the reason is the lint-allows.toml entry for this file
#[derive(Debug, Default)]
pub struct KeptCards(std::sync::Mutex<Option<Vec<KeptPair>>>);

impl KeptCards {
    /// One sample. The first call builds the list and the list is never built
    /// again: it asks `identify` for every index of [`dedupe_indices`], and
    /// `identify` answers `None` when the card's handle does not open - that
    /// card is dropped forever, as Basalt's `if g.ok()` drops it when
    /// `self.gpus` is built (telemetry.py 279) - `Some(id)` otherwise, `id`
    /// the card's [`CardId`]: its NVML UUID, else its PCI bus id, else its
    /// index. The build keeps every `Some(..)` as `(index, CardId)`: Basalt
    /// keeps every card whose handle opened without asking whether NVML will
    /// give a UUID for it (telemetry.py 80-83, 92-93, 279), so a card with no
    /// readable UUID is kept here too and never rebuilt away. Every call, the
    /// first included, then takes the kept pairs whose index the caller lists
    /// (in kept order) and reads each kept card with `read(index, &id)` alone,
    /// by the identity in the order it was read: a `CardId::Uuid` card is
    /// found again by its UUID and a `CardId::Bus` card by its bus id, so a
    /// device NVML renumbered after a GPU was lost cannot take a dead card's
    /// place; a `CardId::Index` card - neither of those - is found by its
    /// index, the one lookup that can name another card after a renumbering,
    /// accepted because Basalt reads the handle it kept, a handle cannot
    /// renumber, and neither stable identity exists for this card.
    /// `Some(stats)` from `read` gets the kept index; `None` - the card cannot
    /// be read now - gives the card its index with every figure `None`
    /// (telemetry.py 324-331). `identify` is called once per deduped index at
    /// the build, `read` once per included kept card and never for a dropped
    /// one.
    #[must_use]
    pub fn sample(
        &self,
        indices: &[u32],
        identify: impl Fn(u32) -> Option<CardId>,
        read: impl Fn(u32, &CardId) -> Option<CardStats>,
    ) -> Vec<CardStats> {
        let mut kept = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let list = kept.get_or_insert_with(|| {
            dedupe_indices(indices)
                .into_iter()
                .filter_map(|index| identify(index).map(|id| (index, id)))
                .collect()
        });
        let wanted = dedupe_indices(indices);
        list.iter()
            .filter(|(index, _)| wanted.contains(index))
            .map(|(index, id)| match read(*index, id) {
                Some(mut stats) => {
                    stats.index = Some(*index);
                    stats
                }
                None => CardStats {
                    index: Some(*index),
                    ..CardStats::default()
                },
            })
            .collect()
    }
}

/// The clock event reasons that hold the clocks down, with the words Basalt
/// names them (basalt @ 0db0a4faa serve/util/telemetry.py 202-203): an idle
/// card's low clocks (0x1) and a set application clock (0x2) are not among
/// them (telemetry.py 201). The bits are NVML's
/// `nvmlClocksThrottleReason*` values, as `nvml-wrapper`'s `ThrottleReasons`
/// carries them.
const THROTTLE_REASONS: &[(u64, &str)] = &[
    (0x4, "power cap"),
    (0x8, "hardware slowdown"),
    (0x10, "sync boost"),
    (0x20, "thermal"),
    (0x40, "hardware thermal"),
    (0x80, "power brake"),
];

/// The reason names a throttle bitmask sets, joined with ", " in
/// `THROTTLE_REASONS`' order - not the bits' order (basalt @ 0db0a4faa
/// serve/util/telemetry.py 120, 202-203). No bit set is the empty string;
/// whether NVML could say at all is the caller's `Option` (telemetry.py
/// 113-121).
#[must_use]
pub fn throttle_names(bits: u64) -> String {
    THROTTLE_REASONS
        .iter()
        .filter(|(bit, _)| bits & bit != 0)
        .map(|(_, name)| *name)
        .collect::<Vec<_>>()
        .join(", ")
}

/// NVML's power figures are milliwatts; Basalt reports watts
/// (basalt @ 0db0a4faa serve/util/telemetry.py 184-187).
#[must_use]
pub fn milliwatts_to_watts(milliwatts: u32) -> f64 {
    f64::from(milliwatts) / 1000.0
}

/// NVML's `PCIe` throughput is KB/s; Basalt's `pcie_rx_mb`/`pcie_tx_mb` divide
/// it by 1024 (basalt @ 0db0a4faa serve/util/telemetry.py 192-194).
#[must_use]
pub fn kb_per_s_to_mb_per_s(kilobytes_per_second: u32) -> f64 {
    f64::from(kilobytes_per_second) / 1024.0
}

/// One `/proc/stat` line's counters: every field as the kernel reports it, in
/// the line's order. psutil's `cpu_percent` differences the fields, trims each
/// negative delta to zero, and works on the sums (psutil 7.2.2
/// psutil/__init__.py 1766-1786), so the whole line is kept, not a pre-digested
/// pair. The kernel's counters are `u64` and cumulative.
#[derive(Debug, Clone, PartialEq)]
struct CpuTimes {
    fields: Vec<u64>,
}

/// The counter values as `f64`: `u64` has no `From` for `f64` - the mantissa
/// is 52 bits - and the cast that would do it is the one clippy's
/// `cast_precision_loss` guards, so the value goes through its two `u32`
/// halves: the same rounding the machine's cast would do, without the cast.
/// Both `try_from`s cannot fail - `value >> 32` and the masked low half are
/// at most `u32::MAX` - so the fallbacks are unreachable.
fn u64_to_f64(value: u64) -> f64 {
    let high = u32::try_from(value >> 32).unwrap_or(u32::MAX);
    let low = u32::try_from(value & u64::from(u32::MAX)).unwrap_or(u32::MAX);
    f64::from(high) * 4_294_967_296.0 + f64::from(low)
}

/// Round to one decimal as Python's `round(x, 1)` does (psutil 7.2.2
/// psutil/__init__.py 1840): the exact double rounded to one decimal, ties
/// half-even. `{:.1}` formats the exact decimal expansion of the double and
/// rounds it correctly, a tie going to the even digit - Python's rule - and
/// parses back; `(v * 10.0).round() / 10.0` rounds half away from zero and
/// fails a tie that really is one (0.25 -> 0.3 where Python answers 0.2).
fn round1(value: f64) -> f64 {
    match format!("{value:.1}").parse::<f64>() {
        Ok(rounded) => rounded,
        Err(_) => value,
    }
}

/// One `/proc/stat` line's fields; `None` when the line has no label or fewer
/// than five fields (the idle and iowait the formula needs), as psutil's parse
/// would fail on. Only the first ten numeric fields are kept, as psutil's
/// `cpu_times` slices them (psutil 7.2.2 psutil/_pslinux.py 501-514:
/// `values[1 : len(ntp.scputimes._fields) + 1]`, `scputimes` having ten), so
/// a newer kernel's eleventh field cannot enter the sum; the formula reads the
/// ones it names and ignores the rest.
fn cpu_times(line: &str) -> Option<CpuTimes> {
    let fields: Vec<u64> = line
        .split_whitespace()
        .skip(1)
        .map(|field| field.parse().ok())
        .take(10)
        .collect::<Option<Vec<u64>>>()?;
    if fields.len() < 5 {
        return None;
    }
    Some(CpuTimes { fields })
}

/// The whole machine's aggregate line and every `cpuN` line of a
/// `/proc/stat`, in the file's order. The cores are a `Vec`, empty when the
/// file has no `cpuN` line: psutil's `cpu_percent(percpu=True)` answers a list
/// (possibly empty), never `None`, so the per-core figures stay a list
/// (psutil 7.2.2 psutil/__init__.py 1851-1860).
fn parse_stat(text: &str) -> (Option<CpuTimes>, Vec<CpuTimes>) {
    let mut total = None;
    let mut cores: Vec<CpuTimes> = Vec::new();
    for line in text.lines() {
        let Some(label) = line.split_whitespace().next() else {
            continue;
        };
        if label == "cpu" {
            total = cpu_times(line);
        } else if let Some(suffix) = label.strip_prefix("cpu") {
            if !suffix.is_empty() && suffix.bytes().all(|byte| byte.is_ascii_digit()) {
                if let Some(times) = cpu_times(line) {
                    cores.push(times);
                }
            }
        }
    }
    (total, cores)
}

/// psutil's `CLOCK_TICKS`: `os.sysconf("SC_CLK_TCK")` (psutil 7.2.2
/// psutil/_pslinux.py 75), which is 100 on Linux; the golden generator
/// (`gen.py`) asserts psutil's own value is 100, so both sides divide by it.
const CLOCK_TICKS: f64 = 100.0;

/// The CPU load between two samples, by psutil's formula in psutil's own
/// arithmetic: every counter is first converted to seconds, `float(x) /
/// CLOCK_TICKS` (psutil 7.2.2 psutil/_pslinux.py 509-512), and the delta, the
/// total, the busy time and the percent are then computed on those floats
/// (psutil 7.2.2 psutil/__init__.py 1790-1840 `calculate`, via
/// `_cpu_times_deltas`, `_cpu_tot_time` and `_cpu_busy_time`): each field's
/// delta trimmed to zero when it moved backwards, the total the sum of the
/// deltas minus `guest` and `guest_nice`, the busy time the total minus `idle`
/// minus `iowait`, and the percent `busy / total * 100` rounded to one decimal.
/// Converting before the difference matters at large counters: `98765430 / 100`
/// is not exact, its delta is not the exact tick delta, and `round(x, 1)` can
/// land on the other side of a tie than integer ticks would - the
/// `cpu_percent_matches_psutil_on_the_big_base_cases` goldens pin that. A zero
/// total is a `ZeroDivisionError`, which `calculate` answers `0.0` - never
/// `None`. There is no clamp on the figure: psutil has none, and the per-field
/// trim keeps the percent inside 0..100 anyway.
fn cpu_percent(prev: &CpuTimes, cur: &CpuTimes) -> f64 {
    // Field indices in the line: idle 3, iowait 4, guest 8, guest_nice 9.
    let len = prev.fields.len().max(cur.fields.len());
    let mut sum = 0f64;
    let mut idle = 0f64;
    let mut iowait = 0f64;
    let mut guest = 0f64;
    let mut guest_nice = 0f64;
    for index in 0..len {
        let before = prev.fields.get(index).copied().unwrap_or(0);
        let after = cur.fields.get(index).copied().unwrap_or(0);
        // psutil's `cpu_times` converts each field BEFORE the two samples are
        // differed, so the delta is taken between the rounded doubles
        // (`_pslinux.py 512`), not between the ticks.
        let delta = u64_to_f64(after) / CLOCK_TICKS - u64_to_f64(before) / CLOCK_TICKS;
        // psutil trims a negative field delta to zero (psutil 7.2.2
        // psutil/__init__.py 1785 `field_delta = max(0, field_delta)`).
        let delta = delta.max(0.0);
        sum += delta;
        match index {
            3 => idle = delta,
            4 => iowait = delta,
            8 => guest = delta,
            9 => guest_nice = delta,
            _ => {}
        }
    }
    // `_cpu_tot_time` (psutil 7.2.2 psutil/__init__.py 1733-1751): `sum` in
    // field order, then minus `guest`, then minus `guest_nice`.
    let total = sum - guest - guest_nice;
    if total == 0.0 {
        return 0.0;
    }
    // `_cpu_busy_time` (psutil 7.2.2 psutil/__init__.py 1754-1773): minus
    // `idle`, then minus `iowait`.
    let busy = total - idle - iowait;
    round1(busy / total * 100.0)
}

/// The per-core CPU loads, paired by position like psutil's
/// `zip(tot1, _last_per_cpu_times[tid])` (psutil 7.2.2 psutil/__init__.py
/// 1858-1860): a core present in one sample and not the other drops out, and
/// the list stays a list - the same formula as the aggregate for each pair.
fn cpu_percents(prev: &[CpuTimes], cur: &[CpuTimes]) -> Vec<f64> {
    prev.iter().zip(cur).map(|(p, c)| cpu_percent(p, c)).collect()
}

/// psutil's disk sector size: `/proc/diskstats` counts sectors, and psutil
/// multiplies the bytes read by `DISK_SECTOR_SIZE` (psutil 7.2.2
/// psutil/_pslinux.py 91, 1124).
const DISK_SECTOR_SIZE: u64 = 512;

/// Whether a `/proc/diskstats` device is a storage device, by psutil's
/// `is_storage_device` (psutil 7.2.2 psutil/_pslinux.py 182-198): `<root>/sys/
/// block/<name>` exists, with a "/" in the name replaced by "!" (the `cciss/
/// c0d0` case). Whatever the name - a whole disk, a loop or an optical device
/// counts when it is listed, and a partition does not, because `/sys/block`
/// lists whole devices and not their partitions. Basalt's `_disk` sums psutil's
/// `disk_io_counters()` over exactly these devices (basalt @ 0db0a4faa
/// serve/util/telemetry.py 312-313).
fn is_storage_device(root: &Path, name: &str) -> bool {
    let sanitized = name.replace('/', "!");
    root.join("sys").join("block").join(sanitized).exists()
}

/// Every `/proc/diskstats` line's `(name, sectors read)`, in the file's order;
/// a line whose sectors field is missing or not a number makes the whole
/// reading `None`, as a failed counters read does for Basalt's `_disk`
/// (telemetry.py 312-315). The storage-device filter is applied by the caller,
/// which has the root to check `sys/block` against.
fn parse_diskstats(text: &str) -> Option<Vec<(String, u64)>> {
    let mut disks = Vec::new();
    for line in text.lines() {
        let mut words = line.split_whitespace();
        let (Some(_major), Some(_minor), Some(name)) = (words.next(), words.next(), words.next()) else {
            continue;
        };
        // The line is major, minor, name, reads completed, reads merged,
        // sectors read, ...; the sectors read are the third value field, as
        // psutil takes `rbytes` (psutil 7.2.2 psutil/_pslinux.py 1057-1060).
        let sectors: u64 = words.nth(2)?.parse().ok()?;
        disks.push((name.to_owned(), sectors));
    }
    Some(disks)
}

/// The memory page size, for psutil's `calculate_avail_vmem` watermark
/// (psutil 7.2.2 psutil/_pslinux.py 76, 296 `watermark_low *= PAGESIZE`, where
/// psutil reads it from `cext.getpagesize()`). Stable Rust has no page-size
/// query and this crate takes no dependencies, so the x86-64 Linux figure is
/// used; the goldens in `tests/data/card_stats/gen.py` patch psutil's own
/// `PAGESIZE` to the same 4096, so the fixtures do exercise this path.
const PAGE_SIZE: u64 = 4096;

/// A `/proc/meminfo` as psutil's `virtual_memory` builds it
/// (psutil 7.2.2 psutil/_pslinux.py 316-319): each line's first token (the key,
/// colon included) mapped to its second token in bytes (`kB * 1024`). `None`
/// when a value is not a number, as psutil's `int(...)` would raise.
fn parse_meminfo(text: &str) -> Option<std::collections::HashMap<String, u64>> {
    let mut mems = std::collections::HashMap::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let (Some(key), Some(value)) = (fields.next(), fields.next()) else {
            continue;
        };
        let bytes: u64 = value.parse().ok()?;
        mems.insert(key.to_owned(), bytes.saturating_mul(1024));
    }
    Some(mems)
}

/// psutil's `calculate_avail_vmem` (psutil 7.2.2 psutil/_pslinux.py 243-303),
/// the estimate for a kernel whose `/proc/meminfo` has no `MemAvailable`. Its
/// own fallbacks come first: `MemFree + Cached` when `Active(file)`,
/// `Inactive(file)` or `SReclaimable` is missing (psutil 7.2.2
/// psutil/_pslinux.py 273-283), or when `/proc/zoneinfo` cannot be read (psutil
/// 7.2.2 psutil/_pslinux.py 284-287). Otherwise the watermark-adjusted estimate
/// (psutil 7.2.2 psutil/_pslinux.py 289-303): `avail = free - watermark_low`
/// stays SIGNED until the end - psutil lets it go negative and clamps to 0 only
/// in `virtual_memory` (psutil 7.2.2 psutil/_pslinux.py 397-398) - then
/// `pagecache -= min(pagecache / 2, watermark_low)` and the same for slab, and
/// `int(avail)` truncates toward zero. The result is `i128` for the same
/// reason: it may be negative. `PAGE_SIZE` matches the `PAGESIZE` the goldens
/// patch psutil to (4096 on both sides).
fn calculate_avail_vmem(mems: &std::collections::HashMap<String, u64>, root: &Path) -> i128 {
    let free = i128::from(mems.get("MemFree:").copied().unwrap_or(0));
    let fallback = free + i128::from(mems.get("Cached:").copied().unwrap_or(0));
    let (active_file, inactive_file, slab_reclaimable) = match (
        mems.get("Active(file):"),
        mems.get("Inactive(file):"),
        mems.get("SReclaimable:"),
    ) {
        (Some(active), Some(inactive), Some(slab)) => (i128::from(*active), i128::from(*inactive), i128::from(*slab)),
        _ => return fallback,
    };
    let Ok(zoneinfo) = fs::read_to_string(root.join("proc").join("zoneinfo")) else {
        return fallback;
    };
    let mut watermark_pages: u64 = 0;
    for line in zoneinfo.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("low") {
            if let Some(pages) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) {
                watermark_pages = watermark_pages.saturating_add(pages);
            }
        }
    }
    let watermark_low = i128::from(watermark_pages.saturating_mul(PAGE_SIZE));
    // psutil's float path (psutil 7.2.2 psutil/_pslinux.py 297-303) in exact
    // doubled integers: every figure below 2^53 is an exact `f64` there, so
    // `min(pagecache / 2, watermark_low)` doubled is `min(pagecache, 2 *
    // watermark_low)`, both `.5` fractions survive to the one truncation, and
    // Rust's integer division - which truncates toward zero - is psutil's
    // `int(avail)`.
    let twice_watermark = watermark_low * 2;
    let pagecache = active_file + inactive_file;
    let mut avail = (free - watermark_low) * 2;
    avail += pagecache * 2 - pagecache.min(twice_watermark);
    avail += slab_reclaimable * 2 - slab_reclaimable.min(twice_watermark);
    avail / 2
}

/// `(ram_used, ram_total, ram_cached)` in bytes from a `/proc/meminfo`, by
/// psutil's `virtual_memory` (psutil 7.2.2 psutil/_pslinux.py 306-380) under
/// Basalt's sampler (basalt @ 0db0a4faa serve/util/telemetry.py 338-340):
/// `ram_total` is `MemTotal`; `available` is `MemAvailable`, or
/// [`calculate_avail_vmem`]'s estimate when it is missing or zero (psutil 7.2.2
/// psutil/_pslinux.py 385-395), clamped to 0 when the estimate goes negative
/// (psutil 7.2.2 psutil/_pslinux.py 397-399) and to `MemFree` when it exceeds
/// `MemTotal` (psutil 7.2.2 psutil/_pslinux.py 400-403); `ram_used` is their difference;
/// `ram_cached` is `Cached` + `SReclaimable` (`SReclaimable` 0 when absent,
/// psutil 7.2.2 psutil/_pslinux.py 332-343). Only a missing `MemTotal` - or a
/// `/proc/meminfo` that will not parse - gives `None`.
fn parse_ram(text: &str, root: &Path) -> (Option<u64>, Option<u64>, Option<u64>) {
    let Some(mems) = parse_meminfo(text) else {
        return (None, None, None);
    };
    let Some(total) = mems.get("MemTotal:").copied() else {
        return (None, None, None);
    };
    let mut avail = match mems.get("MemAvailable:") {
        Some(avail) if *avail != 0 => *avail,
        _ => {
            let est = calculate_avail_vmem(&mems, root);
            // The estimate may go negative (psutil 7.2.2 psutil/_pslinux.py
            // 297-302); psutil clamps it to 0 in `virtual_memory`, not in the
            // estimate (psutil 7.2.2 psutil/_pslinux.py 397-398). Above u64
            // the figure exceeds any MemTotal, and the branch below takes
            // MemFree there anyway.
            if est < 0 {
                0
            } else {
                u64::try_from(est).unwrap_or(u64::MAX)
            }
        }
    };
    if avail > total {
        avail = mems.get("MemFree:").copied().unwrap_or(0);
    }
    let ram_used = total.saturating_sub(avail);
    let ram_cached = mems.get("Cached:").map_or(0, |cached| {
        cached.saturating_add(mems.get("SReclaimable:").copied().unwrap_or(0))
    });
    (Some(ram_used), Some(total), Some(ram_cached))
}

/// A file under the reader's root: `<root>/proc/<name>`, the real `/proc`
/// under `/` and a fixture tree's under its directory.
fn root_file(root: &Path, name: &str) -> Option<String> {
    fs::read_to_string(root.join("proc").join(name)).ok()
}

/// The disk readings' state, kept between samples: per disk the previous raw
/// sectors read and the nowrap offset, and the previous adjusted sum with its
/// instant. psutil keeps the same two pieces of state - the `_WrapNumbers`
/// cache of raw counters and reminders (psutil 7.2.2 psutil/_common.py 594-627)
/// and Basalt's `_disk_prev` of `(instant, read_bytes)` (basalt @ 0db0a4faa
/// serve/util/telemetry.py 306, 319).
#[derive(Debug)]
struct DiskState {
    /// Per disk: `(the previous raw sectors read, the nowrap offset in
    /// sectors)`. A disk that vanishes is dropped, its reminder with it, as
    /// `_remove_dead_reminders` does (psutil 7.2.2 psutil/_common.py 600-608).
    disks: std::collections::HashMap<String, (u64, u64)>,
    /// The previous adjusted sum, in bytes, and the instant it was taken.
    prev: (Instant, u64),
}

/// The host readings: the CPU load and the RAM from `/proc/stat` and
/// `/proc/meminfo`, and the disk read rate from two `/proc/diskstats`
/// samples, with the previous samples and their instants kept so `read` can
/// differ against them. [`HostReader::new`] reads the real `/proc` (root
/// `/`); [`HostReader::with_root`] reads a private tree, which is how the
/// tests reach two snapshots of one machine, as `ProcFs::with_root` does for
/// the pid readings.
///
/// Basalt keeps the same state in the sampler: psutil's per-thread last CPU
/// times (psutil 7.2.2 psutil/__init__.py 1719) and `Telemetry._disk_prev`
/// (basalt @ 0db0a4faa serve/util/telemetry.py 306), read per sample, never
/// re-read within one.
#[derive(Debug)]
pub struct HostReader {
    root: PathBuf,
    prev_cpu: Option<CpuTimes>,
    prev_cores: Option<Vec<CpuTimes>>,
    prev_disk: Option<DiskState>,
}

impl HostReader {
    /// The reader over the real `/proc`.
    #[must_use]
    pub fn new() -> Self {
        Self::with_root("/")
    }

    /// The reader over a private tree at `root`: its files are
    /// `<root>/proc/stat`, `<root>/proc/meminfo` and `<root>/proc/diskstats`.
    #[must_use]
    pub fn with_root(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            prev_cpu: None,
            prev_cores: None,
            prev_disk: None,
        }
    }

    /// One host sample at `now`. Basalt's `sample` sets the fields in one
    /// order and a read that fails leaves that field and every later one `None`
    /// while the earlier ones keep their values (basalt @ 0db0a4faa
    /// serve/util/telemetry.py 332-340): the CPU and the RAM are one section -
    /// `/proc/stat` first, then `/proc/meminfo` - and the disk is read
    /// separately (`_disk`, telemetry.py 346).
    ///
    /// The CPU needs the previous read's sample: the first read is psutil's
    /// zero delta, `Some(0.0)` for the CPU and one `0.0` per core (psutil 7.2.2
    /// psutil/__init__.py 1719, 1844-1850), and a zero delta after that is also
    /// `0.0` (telemetry.py 336-337's `cpu_percent`). The disk rate is `None` on
    /// the first read and when time did not advance (telemetry.py 318-322). The
    /// RAM is read from one snapshot and answers on every read; a missing
    /// `/proc/meminfo` leaves the three RAM fields `None` while the CPU keeps
    /// its figures.
    pub fn read(&mut self, now: Instant) -> HostStats {
        // The fields start `None`, as Basalt's `sample` sets them before the
        // psutil branch (telemetry.py 332-333).
        let mut cpu = None;
        let mut cpu_cores = None;
        let mut ram_used = None;
        let mut ram_total = None;
        let mut ram_cached = None;

        // The CPU and the RAM are one section in Basalt's `sample` (the psutil
        // branch, telemetry.py 334-340): a read that fails leaves that field
        // and every later one `None`.
        if let Some(stat) = root_file(&self.root, "stat") {
            let (cur_cpu, cur_cores) = parse_stat(&stat);
            if let Some(cur) = cur_cpu {
                cpu = Some(match self.prev_cpu.as_ref() {
                    Some(prev) => cpu_percent(prev, &cur),
                    None => 0.0,
                });
                cpu_cores = Some(match self.prev_cores.as_ref() {
                    Some(prev) => cpu_percents(prev, &cur_cores),
                    None => vec![0.0; cur_cores.len()],
                });
                self.prev_cpu = Some(cur);
                self.prev_cores = Some(cur_cores);
                if let Some(meminfo) = root_file(&self.root, "meminfo") {
                    let (u, t, c) = parse_ram(&meminfo, &self.root);
                    ram_used = u;
                    ram_total = t;
                    ram_cached = c;
                }
            }
        }

        // The disk is read separately (`_disk`, telemetry.py 346), with its own
        // error path: a missing or empty `/proc/diskstats` answers `None` and
        // leaves the state untouched (telemetry.py 311-317).
        let disk_read_mb = match root_file(&self.root, "diskstats").as_deref().and_then(parse_diskstats) {
            Some(disks) => {
                let storage: Vec<(String, u64)> = disks
                    .into_iter()
                    .filter(|(name, _)| is_storage_device(&self.root, name))
                    .collect();
                if storage.is_empty() {
                    None
                } else {
                    self.disk_read_mb(&storage, now)
                }
            }
            None => None,
        };

        HostStats {
            cpu,
            cpu_cores,
            ram_used,
            ram_total,
            ram_cached,
            disk_read_mb,
        }
    }

    /// The disk read rate in MB/s between this and the previous sample of the
    /// storage disks' `(name, sectors read)`, by psutil's nowrap rule and
    /// Basalt's `_disk` (basalt @ 0db0a4faa serve/util/telemetry.py 308-322):
    /// each disk's sectors read x 512, a counter that went down adding its old
    /// value to that disk's offset (psutil 7.2.2 psutil/_common.py 610-616),
    /// the sum less the previous sum over the seconds between the samples over
    /// 2^20, floored at 0.0. `None` on the first sample and when `now` is not
    /// after the previous sample's instant (telemetry.py 318-322); the state is
    /// updated either way, as `_disk_prev` is (telemetry.py 319).
    fn disk_read_mb(&mut self, cur: &[(String, u64)], now: Instant) -> Option<f64> {
        let mut adjusted_sum: u64 = 0;
        let mut disks = std::collections::HashMap::new();
        for (name, sectors) in cur {
            let Some(&(prev_raw, prev_offset)) = self.prev_disk.as_ref().and_then(|state| state.disks.get(name)) else {
                // A disk the previous sample did not have: no old value, so
                // no wrap correction (psutil 7.2.2 psutil/_common.py 604-608).
                adjusted_sum += sectors.saturating_mul(DISK_SECTOR_SIZE);
                disks.insert(name.clone(), (*sectors, 0));
                continue;
            };
            let mut offset = prev_offset;
            if sectors < &prev_raw {
                // The counter wrapped: the old value joins this disk's offset
                // (psutil 7.2.2 psutil/_common.py 610-613).
                offset = offset.saturating_add(prev_raw);
            }
            adjusted_sum += sectors.saturating_add(offset).saturating_mul(DISK_SECTOR_SIZE);
            disks.insert(name.clone(), (*sectors, offset));
        }
        let rate = match self.prev_disk.as_ref() {
            Some(prev) if now > prev.prev.0 => {
                let dt = now.duration_since(prev.prev.0).as_secs_f64();
                let delta = adjusted_sum.saturating_sub(prev.prev.1);
                Some((u64_to_f64(delta) / dt / 1_048_576.0).max(0.0))
            }
            _ => None,
        };
        self.prev_disk = Some(DiskState {
            disks,
            prev: (now, adjusted_sum),
        });
        rate
    }
}

impl Default for HostReader {
    fn default() -> Self {
        Self::new()
    }
}

/// The static block's CPU part: `(cpu_name, cores, threads)` from a root. The
/// name is the first "model name" line's text after the first ':', trimmed, as
/// Basalt's `_cpu_name` takes it (basalt @ 0db0a4faa serve/util/telemetry.py
/// 212-221); `threads` is the count of the `processor` lines, as `os.cpu_count()`
/// answers (telemetry.py 293); `cores` is [`cpu_count_cores`], psutil's
/// `cpu_count(logical=False)` (telemetry.py 292). Each is `None` where its
/// source cannot be read or holds no such figure.
#[must_use]
pub fn static_host(root: impl AsRef<Path>) -> (Option<String>, Option<u32>, Option<u32>) {
    let root = root.as_ref();
    let cpuinfo = root_file(root, "cpuinfo");
    let cpu_name = cpuinfo.as_deref().and_then(parse_cpu_name);
    let threads = cpuinfo.as_deref().and_then(|text| {
        u32::try_from(
            text.lines()
                .filter(|line| line.split_whitespace().next() == Some("processor"))
                .count(),
        )
        .ok()
    });
    let cores = cpu_count_cores(root);
    (cpu_name, cores, threads)
}

/// psutil's `cpu_count_cores` (psutil 7.2.2 psutil/_pslinux.py 564-602), the
/// physical core count Basalt's `cores` reports (basalt @ 0db0a4faa
/// serve/util/telemetry.py 292). Method #1 reads the CPU topology - every
/// `cpu[0-9]*` directory's `topology/core_cpus_list`, falling back to
/// `topology/thread_siblings_list` - and counts the distinct stripped contents;
/// a non-zero count is the answer. Method #2, when the topology is absent, sums
/// the `cpu cores` of each `physical id` in `/proc/cpuinfo`. `None` where
/// neither source yields a count.
#[must_use]
pub fn cpu_count_cores(root: impl AsRef<Path>) -> Option<u32> {
    let root = root.as_ref();
    // Method #1: the topology files, core_cpus_list first (psutil 7.2.2
    // psutil/_pslinux.py 569-573 `glob.glob(p1) or glob.glob(p2)`).
    let mut paths = topology_files(root, "core_cpus_list");
    if paths.is_empty() {
        paths = topology_files(root, "thread_siblings_list");
    }
    let mut distinct = std::collections::BTreeSet::new();
    for path in paths {
        if let Ok(content) = fs::read_to_string(&path) {
            distinct.insert(content.trim().to_owned());
        }
    }
    if !distinct.is_empty() {
        return u32::try_from(distinct.len()).ok();
    }
    // Method #2: sum the `cpu cores` per `physical id` in /proc/cpuinfo.
    let cpuinfo = root_file(root, "cpuinfo")?;
    let mut mapping: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();
    let mut physical_id: Option<u32> = None;
    let mut cpu_cores: Option<u32> = None;
    for line in cpuinfo.lines() {
        let line = line.trim().to_lowercase();
        if line.is_empty() {
            if let (Some(id), Some(cores)) = (physical_id, cpu_cores) {
                mapping.insert(id, cores);
            }
            physical_id = None;
            cpu_cores = None;
        } else if line.starts_with("physical id") || line.starts_with("cpu cores") {
            // psutil splits on the tab before the colon (psutil 7.2.2
            // psutil/_pslinux.py 597 `line.split(b'\t:', 1)`).
            if let Some((key, value)) = line.split_once('\t') {
                let value = value.trim_start_matches(':').trim();
                if let Ok(value) = value.parse::<u32>() {
                    if key == "physical id" {
                        physical_id = Some(value);
                    } else {
                        cpu_cores = Some(value);
                    }
                }
            }
        }
    }
    // A corrupt cpuinfo can claim a near-`u32::MAX` `cpu cores` for several
    // `physical id`s, and Python's sum is unbounded because Python ints cannot
    // overflow (psutil 7.2.2 psutil/_pslinux.py 600-602): sum in u64 here, and
    // a figure that does not fit the u32 answer is `None`, never a wrap or a
    // panic that takes the sampler down.
    let total: u64 = mapping.values().copied().map(u64::from).sum();
    u32::try_from(total).ok().filter(|total| *total != 0)
}

/// The existing `<root>/sys/devices/system/cpu/cpu<digits>/topology/<file>`
/// paths, sorted: the `cpu[0-9]*` glob of psutil's method #1 (psutil 7.2.2
/// psutil/_pslinux.py 569-570), matched by hand - a `cpu` prefix followed by an
/// ASCII digit, so `cpufreq` and `cpuidle` are not CPUs.
fn topology_files(root: &Path, file: &str) -> Vec<PathBuf> {
    let cpu_dir = root.join("sys").join("devices").join("system").join("cpu");
    let mut paths = Vec::new();
    if let Ok(entries) = fs::read_dir(&cpu_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            let Some(suffix) = name.strip_prefix("cpu") else {
                continue;
            };
            if suffix.is_empty() || !suffix.as_bytes()[0].is_ascii_digit() {
                continue;
            }
            let candidate = path.join("topology").join(file);
            if candidate.exists() {
                paths.push(candidate);
            }
        }
    }
    paths.sort();
    paths
}

/// The first "model name" line's value, trimmed (basalt @ 0db0a4faa
/// serve/util/telemetry.py 212-221): the line's prefix is matched, then the
/// text after the first ':' is taken; a line with no ':' is passed over,
/// where Basalt's `split(":", 1)[1]` would raise.
fn parse_cpu_name(text: &str) -> Option<String> {
    for line in text.lines() {
        if line.starts_with("model name") {
            if let Some((_key, value)) = line.split_once(':') {
                return Some(value.trim().to_owned());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::round1;

    /// `round1` is Python's `round(x, 1)` (psutil 7.2.2 psutil/__init__.py
    /// 1840 `round(busy_perc, 1)`): the exact double rounded to one decimal,
    /// a tie that really is a tie going half-even. The goldens are recorded by
    /// `gen.py` from the reference venv's Python (`host/round_golden.tsv`,
    /// paths relative to `tests/data/card_stats`). Round 2's
    /// `(v * 10.0).round() / 10.0` rounds half away from zero and fails the
    /// tie: 0.25 is exactly representable, Python answers 0.2 where Rust's
    /// `.round()` answered 0.3; and `0.35 * 10.0` is exactly 3.5, which
    /// Python's `round` still calls 0.3 because the double 0.35 is really
    /// 0.34999...
    #[test]
    fn round1_is_python_round_half_even() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/card_stats/host/round_golden.tsv"
        );
        let golden = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(err) => panic!("the round golden at {path}: {err}"),
        };
        let mut cases = 0;
        for line in golden.lines() {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            let [target, rounded] = fields.as_slice() else {
                panic!("two columns per case: {line}");
            };
            let target: f64 = match target.parse() {
                Ok(value) => value,
                Err(err) => panic!("the golden's target {target}: {err}"),
            };
            let rounded: f64 = match rounded.parse() {
                Ok(value) => value,
                Err(err) => panic!("the golden's rounded {rounded}: {err}"),
            };
            assert_eq!(
                round1(target),
                rounded,
                "round1({target}) is Python's round({target}, 1)"
            );
            cases += 1;
        }
        assert!(cases >= 4, "the golden must cover every case, found {cases}");
    }
}
