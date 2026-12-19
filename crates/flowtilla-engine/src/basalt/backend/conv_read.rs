//! The read seam of the CONV figures (R5a, the no-cycle rule split): the
//! public accessors [`BasaltBackend`] hands the conversation cache's numbers
//! through. The model and the cell live in [`conv`](super::conv); only the
//! `BasaltBackend` reading lives here, so `conv` stays a pure port with no
//! edge back to [`life`](super::life).

use super::conv::{ConvTotals, ConvValue};
use super::life::BasaltBackend;

impl BasaltBackend {
    /// The live process's conversation-cache figures (Python's
    /// `self.conversation`): the merged facts of its `CONV ` lines in the
    /// order the keys first appeared. A clone: the borrow is gone before
    /// this call returns (the cell is a `watch` - the workspace bans
    /// locks, and `SuspendBook`'s figures share this pattern).
    #[must_use]
    pub fn conversation(&self) -> Vec<(String, ConvValue)> {
        self.conv_figures.borrow().conversation.clone()
    }

    /// The live process's restore totals (Python's
    /// `self.conversation_totals`): `None` until its first `restored` line.
    /// A clone: the borrow is gone before this call returns.
    #[must_use]
    pub fn conversation_totals(&self) -> Option<ConvTotals> {
        self.conv_figures.borrow().totals
    }
}

/// The two JSON maps of [`BasaltBackend::engine_view`] (TM10b-1, G1a): the
/// conversation figures in the order the keys first appeared (Python's merged
/// dict, basalt @ 0db0a4faa serve/engine/process.py P532-535, served at
/// service.py 1250), and the restore totals in their fixed key order
/// (`restores`, `restored_tokens`, `restored_ms`, P536-541, service.py
/// 1257-1262). JSON holds no NaN and no infinity: a float that is neither is
/// `null` in its place (the /metrics layer carries such floats separately;
/// this is the only mapping the view owes).
#[must_use]
pub(super) fn engine_view_figures(
    conversation: &[(String, ConvValue)],
    totals: Option<ConvTotals>,
) -> (
    serde_json::Map<String, serde_json::Value>,
    Option<serde_json::Map<String, serde_json::Value>>,
) {
    let mut figures = serde_json::Map::new();
    for (key, value) in conversation {
        let json = match value {
            ConvValue::Int(int) => serde_json::Value::from(*int),
            ConvValue::Float(float) if float.is_finite() => serde_json::Value::from(*float),
            ConvValue::Float(_) => serde_json::Value::Null,
        };
        figures.insert(key.clone(), json);
    }
    let totals_map = totals.map(|totals| {
        let mut map = serde_json::Map::new();
        map.insert("restores".to_string(), serde_json::Value::from(totals.restores));
        map.insert(
            "restored_tokens".to_string(),
            serde_json::Value::from(totals.restored_tokens),
        );
        map.insert(
            "restored_ms".to_string(),
            if totals.restored_ms.is_finite() {
                serde_json::Value::from(totals.restored_ms)
            } else {
                serde_json::Value::Null
            },
        );
        map
    });
    (figures, totals_map)
}
