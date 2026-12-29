//! The messages of a conversation: adding some, taking a branch out, which
//! one is selected, and the title the first one gives.

use std::collections::HashSet;

use super::{
    Conversation, MessageNode, NewMessage, StoreError, StoreResult, DERIVED_TITLE_CHARS,
    MAX_APPEND, MAX_CONTENT_BYTES, MAX_MESSAGES, MAX_MESSAGE_ID_LEN, ROLES,
};

/// Append a batch, checking every rule before any of it is committed.
///
/// Operates on a clone of the conversation, so a batch whose fourth
/// message is bad leaves the first three unstored as well. Half a batch
/// is worse than none: the client would have to diff to find out what
/// landed.
pub(super) fn append_messages(
    conversation: &mut Conversation,
    messages: Vec<NewMessage>,
    now: u64,
) -> StoreResult<()> {
    if messages.len() > MAX_APPEND {
        return Err(StoreError::too_large(
            "too_many_messages",
            format!("at most {MAX_APPEND} messages may be appended in one request"),
        ));
    }
    if conversation.messages.len() + messages.len() > MAX_MESSAGES {
        return Err(StoreError::too_large(
            "conversation_full",
            format!(
                "a conversation holds at most {MAX_MESSAGES} messages (branches included); \
                 start a new conversation rather than losing the old one"
            ),
        ));
    }

    let existing: HashSet<String> = conversation.messages.iter().map(|m| m.id.clone()).collect();
    let mut staged: Vec<MessageNode> = Vec::with_capacity(messages.len());
    // Ids of the nodes staged so far, so a batch can carry a parent and
    // its child in one request -- which is exactly what a turn is.
    let mut staged_ids: HashSet<String> = HashSet::new();

    for message in messages {
        if message.id.is_empty() || message.id.len() > MAX_MESSAGE_ID_LEN {
            return Err(StoreError::invalid(
                "invalid_message_id",
                format!("a message id must be 1..={MAX_MESSAGE_ID_LEN} bytes"),
            ));
        }
        if existing.contains(&message.id) || staged_ids.contains(&message.id) {
            return Err(StoreError::invalid(
                "duplicate_message_id",
                format!(
                    "message {:?} is already in this conversation; appending is not an update",
                    message.id
                ),
            ));
        }
        if !ROLES.contains(&message.role.as_str()) {
            return Err(StoreError::invalid(
                "unsupported_role",
                format!(
                    "role {:?} is not one of {}; a message this server cannot replay to \
                     /v1/chat/completions is refused rather than stored",
                    message.role,
                    ROLES.join(", ")
                ),
            ));
        }
        if message.content.len() > MAX_CONTENT_BYTES {
            return Err(StoreError::too_large(
                "message_too_large",
                format!("a message holds at most {MAX_CONTENT_BYTES} bytes of content"),
            ));
        }
        // The same ceiling, applied to the thought on its own rather
        // than to the sum: a long thought must not make a short answer
        // unstorable, and vice versa. The conversation-wide byte
        // ceiling still bounds the two together.
        let reasoning_content = message.reasoning_content.filter(|r| !r.is_empty());
        // The clock goes with the thought. A duration on a turn with
        // no reasoning is a number about nothing, and storing it would
        // make a reload show "Thought for 15 seconds" over no thought.
        let reasoning_ms = message.reasoning_ms.filter(|_| reasoning_content.is_some());
        if reasoning_content
            .as_ref()
            .is_some_and(|r| r.len() > MAX_CONTENT_BYTES)
        {
            return Err(StoreError::too_large(
                "message_too_large",
                format!("a message holds at most {MAX_CONTENT_BYTES} bytes of reasoning_content"),
            ));
        }
        if let Some(parent) = message.parent_id.as_deref() {
            if !existing.contains(parent) && !staged_ids.contains(parent) {
                return Err(StoreError::invalid(
                    "unknown_parent",
                    format!(
                        "message {:?} names parent {parent:?}, which is not in this \
                         conversation; a transcript that cannot be walked back to a root \
                         cannot be replayed",
                        message.id
                    ),
                ));
            }
        }
        staged_ids.insert(message.id.clone());
        staged.push(MessageNode {
            id: message.id,
            parent_id: message.parent_id,
            role: message.role,
            content: message.content,
            reasoning_content,
            reasoning_ms,
            created_at: now,
            metadata: message.metadata,
        });
    }

    conversation.messages.extend(staged);
    Ok(())
}

pub(super) fn set_head(
    conversation: &mut Conversation,
    head_id: Option<String>,
) -> StoreResult<()> {
    let Some(head) = head_id else { return Ok(()) };
    // An empty string clears the selection, which is what a client with
    // nothing selected has to be able to say.
    if head.is_empty() {
        conversation.head_id = None;
        return Ok(());
    }
    if !conversation.has(&head) {
        return Err(StoreError::invalid(
            "unknown_head",
            format!("head_id {head:?} names no message in this conversation"),
        ));
    }
    conversation.head_id = Some(head);
    Ok(())
}

/// Give an untitled conversation the first line of its first user
/// message.
///
/// Server-side rather than client-side so that a transcript stored by
/// something other than Studio still lists with a readable name.
/// Returns whether anything changed.
pub(super) fn derive_title(conversation: &mut Conversation) -> bool {
    if conversation.title.is_some() {
        return false;
    }
    let Some(first) = conversation
        .messages
        .iter()
        .find(|m| m.role == "user" && !m.content.trim().is_empty())
    else {
        return false;
    };
    let line: String = first
        .content
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    conversation.title = Some(truncate_chars(&line, DERIVED_TITLE_CHARS));
    true
}

/// Cut on a character boundary, with an ellipsis when anything was cut.
/// Byte slicing would panic on the first multi-byte character, and a
/// title is the field most likely to hold one.
pub(super) fn truncate_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max).collect();
    out.push('…');
    out
}

/// Take a message out, and every message below it.
///
/// All of them, because a node whose parent is gone cannot be walked back
/// to a root. A head that went with them moves to the newest leaf beside
/// the removed branch, or to its parent when there is none.
pub(super) fn remove_branch(conversation: &mut Conversation, id: &str) -> StoreResult<()> {
    let Some(removed) = conversation.messages.iter().find(|m| m.id == id) else {
        return Err(StoreError::NoMessage);
    };
    let parent = removed.parent_id.clone();
    // A parent is always stored before its children, so one pass is enough.
    let mut gone = HashSet::from([id.to_string()]);
    for node in &conversation.messages {
        if node.parent_id.as_ref().is_some_and(|p| gone.contains(p)) {
            gone.insert(node.id.clone());
        }
    }
    conversation.messages.retain(|m| !gone.contains(&m.id));
    if conversation
        .head_id
        .as_ref()
        .is_some_and(|h| gone.contains(h))
    {
        let mut head = parent;
        while let Some(child) = conversation
            .messages
            .iter()
            .rev()
            .find(|m| m.parent_id == head)
        {
            head = Some(child.id.clone());
        }
        conversation.head_id = head;
    }
    Ok(())
}
