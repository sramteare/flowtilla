//! Per-card and host statistics for telemetry (lane F, TM1): the readings behind `Hardware::card_stats`.

/// One card's statistics; filled in by TM1.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CardStats {}

/// Filled in by TM1.
#[cfg(feature = "nvml")]
pub(crate) fn read_nvml(nvml: &crate::nvml::Nvml, indices: &[u32]) -> Result<Vec<CardStats>, crate::hardware::HwError> {
    let _ = (nvml, indices);
    Err(crate::hardware::HwError::Unsupported)
}
