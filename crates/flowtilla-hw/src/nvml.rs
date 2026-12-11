//! The NVML `Hardware` implementation behind the `nvml` feature: cards, total
//! and free VRAM and the NVML-to-CUDA index map via NVML/libnvidia-ml FFI
//! (`docs/plan.md` §3, task 3).
//!
//! Each card is read alone, as Basalt reads it: a card whose readings fail is
//! still listed, with the failed figures as `None`, and only the card list
//! itself failing is an error (vram.py:76-87, router.py:335-340). The CUDA
//! index map is by PCI bus id, as `CUDA_DEVICE_ORDER=PCI_BUS_ID` does: the pure
//! ordering half is [`cuda_indices`], tested with `--features nvml`. The RAM and
//! pid readings are procfs's, so they answer [`HwError::Unsupported`] here.

use nvml_wrapper::enums::device::UsedGpuMemory;
use nvml_wrapper::error::NvmlError;
use nvml_wrapper::struct_wrappers::device::PciInfo;
use nvml_wrapper::Nvml as NvmlLib;

use crate::hardware::{CardReading, GpuProcess, Hardware, HwError, PidIdentity};

/// A card's PCI address: the `(domain, bus, device, function)` CUDA orders
/// cards by (`CUDA_DEVICE_ORDER=PCI_BUS_ID`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct PciAddress {
    /// The PCI domain.
    pub domain: u32,
    /// The bus on which the device resides.
    pub bus: u32,
    /// The device's ID on the bus.
    pub device: u32,
    /// The function within the device (0 for a GPU on its own slot).
    pub function: u32,
}

/// The CUDA index of every card, by PCI address: `CUDA_DEVICE_ORDER=PCI_BUS_ID`
/// numbers the cards by PCI bus id, so a card's CUDA index is its rank when the
/// addresses are sorted - the domain first, then the bus, then the device, then
/// the function, and identical addresses keep their input order. The result is
/// indexed by position in `addresses`, lining up with the cards the caller
/// listed them in.
#[must_use]
pub fn cuda_indices(addresses: &[PciAddress]) -> Vec<u32> {
    let mut order: Vec<(PciAddress, usize)> = addresses.iter().copied().zip(0usize..).collect();
    order.sort();
    let mut cuda_of = vec![0u32; addresses.len()];
    for (cuda_index, (_, original)) in (0_u32..).zip(order) {
        cuda_of[original] = cuda_index;
    }
    cuda_of
}

/// The CUDA index of every card, by possibly-unknown PCI address: if any card's
/// address is unknown, every card's index is `None`; only when every address is
/// known are the cards ranked by [`cuda_indices`]. Ranking the known subset
/// among itself would be wrong for every card after an unknown one: the subset's
/// ranks ignore the missing cards, so a card whose true rank is shifted by an
/// unknown neighbour before it would be published too low. A partial ranking is
/// therefore never published (fix round 1, A8-1).
#[must_use]
pub fn cuda_indices_of(addresses: &[Option<PciAddress>]) -> Vec<Option<u32>> {
    if addresses.iter().any(Option::is_none) {
        return vec![None; addresses.len()];
    }
    let known: Vec<PciAddress> = addresses.iter().copied().flatten().collect();
    cuda_indices(&known).into_iter().map(Some).collect()
}

/// The NVML reader: cards, their VRAM and the processes holding them.
pub struct Nvml {
    nvml: NvmlLib,
    /// The cards `card_stats` keeps between samples (TM1): built on its first call, then sampled.
    kept: crate::card_stats::KeptCards,
}

impl Nvml {
    /// Initialise NVML (loads libnvidia-ml) and wrap it.
    ///
    /// # Errors
    ///
    /// [`HwError::Failed`] when NVML cannot be initialised - no driver, or no
    /// permission to talk to it.
    pub fn new() -> Result<Self, HwError> {
        let nvml = NvmlLib::init().map_err(|e| Self::fail("init", &e))?;
        Ok(Self {
            nvml,
            kept: crate::card_stats::KeptCards::default(),
        })
    }

    /// The NVML handle, for the crate's own readers. Crate-visible only: a second
    /// `NvmlLib::init()` is not an option, because its `Drop` calls `nvmlShutdown`
    /// for every user of the library.
    pub(crate) fn lib(&self) -> &NvmlLib {
        &self.nvml
    }

    /// The kept card list, for `nvml_read::read_nvml` only.
    pub(crate) fn kept(&self) -> &crate::card_stats::KeptCards {
        &self.kept
    }

    fn fail(what: &str, e: &NvmlError) -> HwError {
        HwError::Failed(format!("nvml {what}: {e}"))
    }
}

/// The PCI address of an NVML device: the bus id is "dddd:bb:dd.f"; the
/// function is the part after the last dot.
fn pci_address(pci: &PciInfo) -> PciAddress {
    let function = pci
        .bus_id
        .rsplit('.')
        .next()
        .and_then(|f| f.parse::<u32>().ok())
        .unwrap_or(0);
    PciAddress {
        domain: pci.domain,
        bus: pci.bus,
        device: pci.device,
        function,
    }
}

impl Hardware for Nvml {
    fn card_count(&self) -> Result<u32, HwError> {
        self.nvml.device_count().map_err(|e| Self::fail("device_count", &e))
    }

    fn cards(&self) -> Result<Vec<CardReading>, HwError> {
        let count = self.nvml.device_count().map_err(|e| Self::fail("device_count", &e))?;
        let mut addresses: Vec<Option<PciAddress>> = Vec::new();
        let mut readings = Vec::new();
        for nvml_index in 0..count {
            // The card list itself: a card that cannot be opened at all means
            // the list cannot be read, and `cards` fails - Python probes the
            // indices (vram.py `gpu_count`) and a card it cannot open is
            // simply not counted.
            let device = self
                .nvml
                .device_by_index(nvml_index)
                .map_err(|e| Self::fail("device_by_index", &e))?;
            // Everything below is per card: a reading that fails leaves its
            // figures None and the card is still listed, ranked as the most
            // free by the router (router.py:335-340).
            let memory = device.memory_info().ok();
            let processes = device.running_compute_processes().ok().map(|infos| {
                infos
                    .into_iter()
                    .map(|info| GpuProcess {
                        pid: info.pid,
                        // An amount NVML cannot read (Windows, containers)
                        // stays listed as unknown, never zero: Basalt's
                        // process_by_gpu and holders keep the pid (vram.py:55-67,
                        // vram.py:90-99).
                        used_mib: match info.used_gpu_memory {
                            UsedGpuMemory::Used(bytes) => Some(bytes >> 20),
                            UsedGpuMemory::Unavailable => None,
                        },
                    })
                    .collect()
            });
            addresses.push(device.pci_info().ok().map(|pci| pci_address(&pci)));
            readings.push(CardReading {
                nvml_index,
                cuda_index: None, // filled in below, once every PCI address is known
                total_mib: memory.as_ref().map(|m| m.total >> 20),
                free_mib: memory.as_ref().map(|m| m.free >> 20),
                processes,
            });
        }
        // If any card's PCI address is unknown, no card gets a CUDA index -
        // ranking the known subset would be wrong for every card after the
        // unknown one ([`cuda_indices_of`]).
        for (reading, cuda_index) in readings.iter_mut().zip(cuda_indices_of(&addresses)) {
            reading.cuda_index = cuda_index;
        }
        Ok(readings)
    }

    fn available_ram_mib(&self) -> Result<u64, HwError> {
        Err(HwError::Unsupported)
    }

    fn pid_memory_mib(&self, _pid: u32) -> Result<Option<u64>, HwError> {
        Err(HwError::Unsupported)
    }

    fn pid_identity(&self, _pid: u32) -> Result<Option<PidIdentity>, HwError> {
        Err(HwError::Unsupported)
    }

    fn card_stats(&self, indices: &[u32]) -> Result<Vec<crate::card_stats::CardStats>, HwError> {
        Ok(crate::nvml_read::read_nvml(self.lib(), self.kept(), indices))
    }

    fn card_static(&self, indices: &[u32]) -> Result<crate::card_stats::StaticInfo, HwError> {
        Ok(crate::nvml_read::read_nvml_static(self.lib(), indices))
    }
}
