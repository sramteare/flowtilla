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
