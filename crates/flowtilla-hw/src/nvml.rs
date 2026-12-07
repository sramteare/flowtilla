//! The NVML `Hardware` implementation behind the `nvml` feature: cards, total
//! and free VRAM and the NVML-to-CUDA index map via NVML/libnvidia-ml FFI
//! (`docs/plan.md` §3, task 3).
//!
//! The CUDA index map is by PCI bus id, as `CUDA_DEVICE_ORDER=PCI_BUS_ID` does:
//! a card's CUDA index is its rank when every card is sorted by PCI address
//! (domain, bus, device, function), which is how CUDA numbers them - not the
//! order NVML happens to enumerate. The RAM and pid readings are procfs's, so
//! they answer [`HwError::Unsupported`] here.

use nvml_wrapper::enums::device::UsedGpuMemory;
use nvml_wrapper::error::NvmlError;
use nvml_wrapper::struct_wrappers::device::PciInfo;
use nvml_wrapper::Nvml as NvmlLib;

use crate::hardware::{CardReading, GpuProcess, Hardware, HwError, PidIdentity};

/// The NVML reader: cards, their VRAM and the processes holding them.
pub struct Nvml {
    nvml: NvmlLib,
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
        Ok(Self { nvml })
    }

    fn fail(what: &str, e: &NvmlError) -> HwError {
        HwError::Failed(format!("nvml {what}: {e}"))
    }
}

/// The PCI address CUDA orders cards by: `(domain, bus, device, function)`.
#[must_use]
pub fn pci_address(pci: &PciInfo) -> (u32, u32, u32, u32) {
    // The bus id is "dddd:bb:dd.f"; the function is the part after the last dot.
    let function = pci
        .bus_id
        .rsplit('.')
        .next()
        .and_then(|f| f.parse::<u32>().ok())
        .unwrap_or(0);
    (pci.domain, pci.bus, pci.device, function)
}

impl Hardware for Nvml {
    fn card_count(&self) -> Result<u32, HwError> {
        self.nvml.device_count().map_err(|e| Self::fail("device_count", &e))
    }

    fn cards(&self) -> Result<Vec<CardReading>, HwError> {
        let count = self.nvml.device_count().map_err(|e| Self::fail("device_count", &e))?;
        let mut addresses = Vec::new();
        let mut readings = Vec::new();
        for nvml_index in 0..count {
            let device = self
                .nvml
                .device_by_index(nvml_index)
                .map_err(|e| Self::fail("device_by_index", &e))?;
            let pci = device.pci_info().map_err(|e| Self::fail("pci_info", &e))?;
            let memory = device.memory_info().map_err(|e| Self::fail("memory_info", &e))?;
            let processes = device
                .running_compute_processes()
                .map_err(|e| Self::fail("running_compute_processes", &e))?;
            addresses.push(pci_address(&pci));
            let mut gpu_processes = Vec::new();
            for info in processes {
                // A process whose memory NVML cannot read (Windows, containers)
                // is left out: Basalt counts it as nothing, so a card it cannot
                // read is never taken (vram.py `_NOT_AVAILABLE`, router.py
                // `_outside_of`). `GpuProcess.used_mib` is a concrete MiB, so
                // there is no way to carry an unreadable amount.
                if let UsedGpuMemory::Used(bytes) = info.used_gpu_memory {
                    gpu_processes.push(GpuProcess {
                        pid: info.pid,
                        used_mib: bytes >> 20,
                    });
                }
            }
            readings.push(CardReading {
                nvml_index,
                cuda_index: None, // filled in below, once every PCI address is known
                total_mib: memory.total >> 20,
                free_mib: memory.free >> 20,
                processes: gpu_processes,
            });
        }
        // CUDA_DEVICE_ORDER=PCI_BUS_ID numbers the cards by PCI bus id: a card's
        // CUDA index is its rank when every card is sorted by PCI address.
        let mut order: Vec<usize> = (0..readings.len()).collect();
        order.sort_by_key(|&index| addresses[index]);
        for (cuda_index, &index) in (0_u32..).zip(order.iter()) {
            if let Some(reading) = readings.get_mut(index) {
                reading.cuda_index = Some(cuda_index);
            }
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
}
