//! The NVML side of the card statistics: the readers behind
//! `Hardware::card_stats` and `Hardware::card_static` when the `nvml` feature
//! is on (basalt @ 0db0a4faa serve/util/telemetry.py 74-88, 206-208, 279,
//! 287-296, 324-331): `_Nvml.read` (telemetry.py 158-199) under `GPU_KEYS`
//! (telemetry.py 258-259), the kept card list of `Telemetry.__init__` and
//! `Telemetry.sample` (telemetry.py 279, 324-331), and the static block
//! (telemetry.py 287-296).
//!
//! These readers are kept apart from [`crate::card_stats`] on purpose: they
//! are the only place the crate names an NVML type, so `card_stats` itself
//! names no NVML type and the module graph stays acyclic. The figures, the
//! card-list contract and the host side live in [`crate::card_stats`].

/// One card's statistics from NVML: every field read alone, an error giving
/// `None` and never 0 (basalt @ 0db0a4faa serve/util/telemetry.py 158-199).
/// The `index` is left `None`: [`crate::card_stats::card_list`] fills it from
/// the listed index. The name and the bus are not read here - they belong to
/// the static block's [`crate::card_stats::GpuStatic`] (telemetry.py 288-290).
///
/// The throttle reasons come from `current_throttle_reasons`
/// (`nvmlDeviceGetCurrentClocksThrottleReasons`), the fallback Basalt's
/// `throttle()` uses (telemetry.py 113-121); its first choice,
/// `nvmlDeviceGetCurrentClocksEventReasons`, has no safe wrapper in
/// `nvml-wrapper` 0.13.
#[cfg(feature = "nvml")]
#[must_use]
pub(crate) fn read_card(device: &nvml_wrapper::Device<'_>) -> crate::card_stats::CardStats {
    use nvml_wrapper::enum_wrappers::device::{Clock, PcieUtilCounter, TemperatureSensor};

    let memory = device.memory_info().ok();
    crate::card_stats::CardStats {
        index: None,
        util: device.utilization_rates().ok().map(|util| util.gpu),
        mem_used: memory.as_ref().map(|memory| memory.used),
        mem_total: memory.as_ref().map(|memory| memory.total),
        temp: device.temperature(TemperatureSensor::Gpu).ok(),
        power: device.power_usage().ok().map(crate::card_stats::milliwatts_to_watts),
        power_limit: device
            .enforced_power_limit()
            .ok()
            .map(crate::card_stats::milliwatts_to_watts),
        pcie_gen: device.current_pcie_link_gen().ok(),
        pcie_gen_max: device.max_pcie_link_gen().ok(),
        pcie_width: device.current_pcie_link_width().ok(),
        pcie_rx_mb: device
            .pcie_throughput(PcieUtilCounter::Receive)
            .ok()
            .map(crate::card_stats::kb_per_s_to_mb_per_s),
        pcie_tx_mb: device
            .pcie_throughput(PcieUtilCounter::Send)
            .ok()
            .map(crate::card_stats::kb_per_s_to_mb_per_s),
        sm_clock: device.clock_info(Clock::SM).ok(),
        mem_clock: device.clock_info(Clock::Memory).ok(),
        throttle: device
            .current_throttle_reasons()
            .ok()
            .map(|reasons| crate::card_stats::throttle_names(reasons.bits())),
    }
}

/// The `Hardware::card_stats` body for NVML: [`crate::card_stats::KeptCards::sample`]
/// over [`read_card`]. The crate's `Nvml` hardware type - this reader's only
/// caller - hands over its NVML handle and its kept-cards state, so this module
/// names no type of the `nvml` module (plain text on purpose: naming it here
/// would make `nvml` and `nvml_read` reference each other). The build of the
/// first call opens each listed index with `device_by_index` and keeps every
/// card that opened - as Basalt keeps every handle that passed `g.ok()`
/// (telemetry.py 80-83, 92-93, 279); only a card whose handle will not open is
/// dropped - with its [`crate::card_stats::CardId`]: the card's NVML UUID
/// where `uuid` reads one, else its PCI bus id where `pci_info` answers (a
/// vGPU, a MIG instance, a restricted container fail the UUID read while the
/// bus id still reads), else its index where neither does. Every sample then
/// looks each kept card up again by that identity: `device_by_uuid` for a
/// UUID, `device_by_pci_bus_id` for a bus id - so a device NVML renumbered
/// after a GPU was lost cannot take a dead card's place - and, for the one
/// card with neither identity, `device_by_index`, the lookup that can name
/// another card after a renumbering. The kept pairs live in
/// the [`crate::card_stats::KeptCards`], as Basalt keeps `self.gpus` from
/// `Telemetry.__init__` and samples only it (telemetry.py 279, 324-331): a
/// kept card that cannot be read now keeps its index with every figure `None`.
///
/// This reader cannot fail: no index list makes it fail, because Basalt's
/// sampler catches every reading failure per card and keeps the card, and its
/// card list drops a card whose handle will not open (telemetry.py 74-88,
/// 206-208, 279, 329-331), which is what [`crate::card_stats::KeptCards::sample`]
/// and [`read_card`] do here. The `Result` is `Hardware::card_stats`'s own, and
/// the `Nvml` hardware type's hook wraps this answer in `Ok`, as its
/// `card_static` hook wraps [`read_nvml_static`]'s.
#[cfg(feature = "nvml")]
#[must_use]
pub fn read_nvml(
    lib: &nvml_wrapper::Nvml,
    kept: &crate::card_stats::KeptCards,
    indices: &[u32],
) -> Vec<crate::card_stats::CardStats> {
    use crate::card_stats::CardId;
    kept.sample(
        indices,
        |index| {
            lib.device_by_index(index).ok().map(|device| match device.uuid() {
                Ok(uuid) => CardId::Uuid(uuid),
                Err(_) => device.pci_info().map_or(CardId::Index, |pci| CardId::Bus(pci.bus_id)),
            })
        },
        |index, id| {
            match id {
                CardId::Uuid(uuid) => lib.device_by_uuid(uuid.as_str()).ok(),
                CardId::Bus(bus) => lib.device_by_pci_bus_id(bus.as_str()).ok(),
                CardId::Index => lib.device_by_index(index).ok(),
            }
            .map(|device| read_card(&device))
        },
    )
}

/// The static block for NVML, read once (basalt @ 0db0a4faa
/// serve/util/telemetry.py 287-296): the cards that could be opened, each with
/// its index, name and bus - a card whose handle cannot be opened is not listed,
/// as Basalt's `self.gpus` filters on `ok()` (telemetry.py 279, 281); the CPU's
/// name, core count and thread count from [`crate::card_stats::static_host`]
/// ("/"); and the driver and CUDA versions from the NVML handle, the CUDA figure
/// formatted "major.minor" by `nvml_wrapper::cuda_driver_version_major`/`_minor`,
/// exactly as Basalt's `f"{v // 1000}.{v % 1000 // 10}"` (telemetry.py 147-156).
/// The versions are read only when a card could be opened, as Basalt reads them
/// from its first card (telemetry.py 286, 294-295). No NVML type appears in this
/// signature: the handle stays inside the crate.
#[cfg(feature = "nvml")]
#[must_use]
pub fn read_nvml_static(lib: &nvml_wrapper::Nvml, indices: &[u32]) -> crate::card_stats::StaticInfo {
    // The indices deduped keeping the first occurrence, an empty list meaning
    // [0] (telemetry.py 279), as [`crate::card_stats::card_list`] does - the
    // one dedupe function.
    let order = crate::card_stats::dedupe_indices(indices);

    // The cards that could be opened, with their name and bus (telemetry.py
    // 95-104, 131-139, 288-290).
    let mut gpus = Vec::new();
    for index in order {
        let Ok(device) = lib.device_by_index(index) else {
            continue;
        };
        gpus.push(crate::card_stats::GpuStatic {
            index,
            name: device.name().ok(),
            bus: device
                .pci_info()
                .ok()
                .map(|pci| format!("{:04x}:{:02x}:{:02x}.0", pci.domain, pci.bus, pci.device)),
        });
    }

    let (cpu_name, cores, threads) = crate::card_stats::static_host("/");
    let driver = if gpus.is_empty() {
        None
    } else {
        lib.sys_driver_version().ok()
    };
    let cuda = if gpus.is_empty() {
        None
    } else {
        lib.sys_cuda_driver_version().ok().map(|version| {
            format!(
                "{}.{}",
                nvml_wrapper::cuda_driver_version_major(version),
                nvml_wrapper::cuda_driver_version_minor(version)
            )
        })
    };

    crate::card_stats::StaticInfo {
        gpus,
        cpu_name,
        cores,
        threads,
        driver,
        cuda,
    }
}
