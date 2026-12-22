use serde::{Deserialize, Serialize};

use super::tool::ToolCall;

/// Who authored a turn in the conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// Instructions that frame the whole exchange.
    System,
    /// The caller's prompt.
    User,
    /// A previous model reply, replayed as context.
    Assistant,
    /// The output of a tool the model called.
    Tool,
}

impl Role {
    /// Wire spelling, identical across the Chat Completions and Responses APIs
    /// except for [`Role::Tool`]: the Responses API has no such role and marks a
    /// tool's output by item type instead.
    pub fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

/// One conversation turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// Tools the model called in this turn. Only for [`Role::Assistant`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// The call this turn answers. Only for [`Role::Tool`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(Role::Assistant, content)
    }

    /// The model's own turn asking for `calls`. Replay it before the matching
    /// [`Self::tool_result`] turns: servers reject a result whose call is not in
    /// the conversation.
    pub fn assistant_tool_calls(calls: Vec<ToolCall>) -> Self {
        Self {
            tool_calls: calls,
            ..Self::new(Role::Assistant, "")
        }
    }

    /// What running `call` produced. Report a failure here too, as text: the
    /// model can often recover from it.
    pub fn tool_result(call: &ToolCall, output: impl Into<String>) -> Self {
        Self {
            tool_call_id: call.id.clone(),
            ..Self::new(Role::Tool, output)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roles_use_the_wire_spelling() {
        assert_eq!(Role::System.as_str(), "system");
        assert_eq!(Role::User.as_str(), "user");
        assert_eq!(Role::Assistant.as_str(), "assistant");
        assert_eq!(Role::Tool.as_str(), "tool");
    }

    #[test]
    fn constructors_set_the_matching_role() {
        assert_eq!(Message::system("s").role, Role::System);
        assert_eq!(Message::user("u").role, Role::User);
        assert_eq!(Message::assistant("a").role, Role::Assistant);
    }

    #[test]
    fn a_tool_result_points_at_its_call() {
        let call = ToolCall::new("f", "{}").with_id("call_1");
        let result = Message::tool_result(&call, "done");
        assert_eq!(result.role, Role::Tool);
        assert_eq!(result.tool_call_id.as_deref(), Some("call_1"));

        let asked = Message::assistant_tool_calls(vec![call.clone()]);
        assert_eq!(asked.role, Role::Assistant);
        assert_eq!(asked.tool_calls, [call]);
    }

    #[test]
    fn a_plain_message_serialises_as_before() {
        // Conversations stored before tool results existed must still load.
        let stored = r#"{"role":"user","content":"hi"}"#;
        let message: Message = serde_json::from_str(stored).unwrap();
        assert_eq!(message, Message::user("hi"));
        assert_eq!(serde_json::to_string(&message).unwrap(), stored);
    }
}
