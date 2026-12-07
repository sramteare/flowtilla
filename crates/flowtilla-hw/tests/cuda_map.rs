//! The pure half of the NVML-to-CUDA index map: cards are ranked by PCI
//! address, as `CUDA_DEVICE_ORDER=PCI_BUS_ID` does. The map lives behind the
//! `nvml` feature, so this file runs with
//! `cargo nextest run -p flowtilla-hw --features nvml` (the default-feature
//! run compiles it to nothing; there is no GPU in tests either way).

#![cfg(feature = "nvml")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_hw::nvml::{cuda_indices, PciAddress};

fn address(domain: u32, bus: u32, device: u32, function: u32) -> PciAddress {
    PciAddress {
        domain,
        bus,
        device,
        function,
    }
}

/// adapted: `CUDA_DEVICE_ORDER=PCI_BUS_ID` numbers cards by PCI bus id, not by
/// the order NVML enumerates them; no Python twin computes the map, so the
/// pure ordering function is pinned here (fix round 1, item 6).
#[test]
fn cards_are_ranked_by_pci_address_not_by_nvml_order() {
    // NVML enumerates bus 0x3e first; CUDA puts the lower bus first.
    let addresses = vec![address(0, 0x3E, 0, 0), address(0, 0x1A, 0, 0)];
    assert_eq!(cuda_indices(&addresses), vec![1, 0]);
}

/// adapted: as for `cards_are_ranked_by_pci_address_not_by_nvml_order` - the
/// addresses sort ascending, so the lower domain comes first, then the bus,
/// then the device, then the function.
#[test]
fn domain_bus_device_function_each_outrank_the_next() {
    let addresses = vec![
        address(0, 0xFF, 0x1F, 0x1), // largest bus, device and function in domain 0
        address(1, 0x00, 0x00, 0x0), // the highest domain, so it ranks last
        address(0, 0x10, 0x02, 0x0),
        address(0, 0x10, 0x02, 0x1), // same device, higher function
    ];
    // sorted order: (0,0x10,0x02,0), (0,0x10,0x02,1), (0,0xFF,0x1F,1), (1,0,0,0)
    // - so the ranks read back by NVML index are [2, 3, 0, 1].
    assert_eq!(cuda_indices(&addresses), vec![2, 3, 0, 1]);
}

/// adapted: identical addresses cannot happen on real hardware; a tie keeps
/// the input order so the map is deterministic (fix round 1, item 6).
#[test]
fn identical_addresses_keep_input_order() {
    let addresses = vec![address(0, 0x1A, 0, 0), address(0, 0x1A, 0, 0)];
    assert_eq!(cuda_indices(&addresses), vec![0, 1]);
}

/// adapted: no cards, no ranks; one card, rank zero (fix round 1, item 6).
#[test]
fn empty_and_single_lists() {
    assert_eq!(cuda_indices(&[]), Vec::new());
    assert_eq!(cuda_indices(&[address(0, 0x1A, 0, 0)]), vec![0]);
}
