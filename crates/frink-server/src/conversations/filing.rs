//! Where a conversation is kept: pinned, archived, or in a group.
//!
//! A group is its name and nothing more: it is there while a conversation
//! is in it, so there is no list of groups to fall out of step.

use serde::{Deserialize, Serialize};

use super::{StoreError, StoreResult};

const MAX_GROUP_CHARS: usize = 60;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Filing {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) pinned: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) archived: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) group: Option<String>,
}

/// Absent means "leave it alone"; an empty `group` takes it out of one.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct FilingRequest {
    #[serde(default)]
    pub(super) pinned: Option<bool>,
    #[serde(default)]
    pub(super) archived: Option<bool>,
    #[serde(default)]
    pub(super) group: Option<String>,
}

impl FilingRequest {
    /// Whether it changed anything.
    pub(super) fn apply(self, filing: &mut Filing) -> StoreResult<bool> {
        let before = filing.clone();
        if let Some(pinned) = self.pinned {
            filing.pinned = pinned;
        }
        if let Some(archived) = self.archived {
            filing.archived = archived;
        }
        if let Some(group) = self.group {
            let name = group.trim();
            if name.chars().count() > MAX_GROUP_CHARS {
                return Err(StoreError::too_large(
                    "group_too_long",
                    format!("a group's name is at most {MAX_GROUP_CHARS} characters"),
                ));
            }
            filing.group = (!name.is_empty()).then(|| name.to_string());
        }
        Ok(*filing != before)
    }
}
