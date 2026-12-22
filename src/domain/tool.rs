//! Tool calling, described uniformly across both APIs.
//!
//! The two protocols disagree about shape — Chat Completions nests a tool under
//! `function` and reports calls in `choices[].message.tool_calls[]`; the
//! Responses API declares tools flat and reports calls as `output[]` items typed
//! `function_call`. Neither shape appears here: a caller declares a [`Tool`] and
//! receives a [`ToolCall`], and the protocol modules translate at the wire.

use serde::{Deserialize, Serialize};

/// A tool the model may call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tool {
    /// Name the model uses to call it, and the name that comes back in a
    /// [`ToolCall`].
    pub name: String,
    /// What the tool does. Models rely on this to decide when to call it, so an
    /// empty description usually means a tool that never gets used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON Schema for the arguments object.
    pub parameters: serde_json::Value,
}

impl Tool {
    /// A tool with no description. Prefer [`Self::describe`] — the description
    /// is what tells the model when to reach for it.
    pub fn new(name: impl Into<String>, parameters: serde_json::Value) -> Self {
        Self {
            name: name.into(),
            description: None,
            parameters,
        }
    }

    pub fn describe(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }
}

/// A call the model made.
///
/// `arguments` stays the raw JSON-encoded string the wire carries rather than a
/// parsed value: models emit arguments that are *almost* JSON often enough that
/// parsing here would force this crate to decide what to do about it, which is
/// the caller's decision. Use [`Self::parse_arguments`] when the strict reading
/// is what you want.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Provider-assigned id, when one was supplied. It lets the model match a
    /// result to its call; [`Message::tool_result`](super::Message::tool_result)
    /// echoes it back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub name: String,
    pub arguments: String,
}

impl ToolCall {
    pub fn new(name: impl Into<String>, arguments: impl Into<String>) -> Self {
        Self {
            id: None,
            name: name.into(),
            arguments: arguments.into(),
        }
    }

    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// The arguments as JSON, or an error when the model did not produce valid
    /// JSON.
    pub fn parse_arguments(&self) -> Result<serde_json::Value, serde_json::Error> {
        serde_json::from_str(&self.arguments)
    }
}

/// What the model produced.
///
/// A turn is either an answer or a request to run tools — never both in a way
/// callers act on — so this is an enum rather than a struct with optional
/// fields that callers would have to check in the right order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reply {
    Text(String),
    ToolCalls(Vec<ToolCall>),
}

impl Reply {
    /// The text, when the model answered rather than calling a tool.
    pub fn text(&self) -> Option<&str> {
        match self {
            Reply::Text(text) => Some(text),
            Reply::ToolCalls(_) => None,
        }
    }

    /// The calls, when the model asked for tools.
    pub fn tool_calls(&self) -> &[ToolCall] {
        match self {
            Reply::Text(_) => &[],
            Reply::ToolCalls(calls) => calls,
        }
    }

    /// Consume into the text, discarding any tool calls.
    ///
    /// For callers on the text path that treat a tool call as "no answer" —
    /// notably the plain [`chat`](crate::ChatClient::chat), whose contract
    /// predates tool calling and returns a `String`.
    pub fn into_text(self) -> Option<String> {
        match self {
            Reply::Text(text) => Some(text),
            Reply::ToolCalls(_) => None,
        }
    }

    pub fn is_tool_calls(&self) -> bool {
        matches!(self, Reply::ToolCalls(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn arguments_stay_raw_until_asked_for() {
        // Keeping the string means a caller can repair almost-JSON itself
        // rather than having this crate fail the call on its behalf.
        let call = ToolCall::new("Edit", r#"{"filePath":"/tmp/a"}"#);
        assert_eq!(call.parse_arguments().unwrap()["filePath"], "/tmp/a");

        let broken = ToolCall::new("Edit", "{'filePath': '/tmp/a'}");
        assert!(broken.parse_arguments().is_err());
        assert_eq!(broken.arguments, "{'filePath': '/tmp/a'}");
    }

    #[test]
    fn a_reply_answers_only_for_the_variant_it_is() {
        let text = Reply::Text("hello".into());
        assert_eq!(text.text(), Some("hello"));
        assert!(text.tool_calls().is_empty());
        assert!(!text.is_tool_calls());

        let calls = Reply::ToolCalls(vec![ToolCall::new("f", "{}")]);
        assert_eq!(calls.text(), None);
        assert_eq!(calls.tool_calls().len(), 1);
        assert!(calls.is_tool_calls());
        assert_eq!(calls.into_text(), None);
    }

    #[test]
    fn a_tool_serialises_without_an_absent_description() {
        let tool = Tool::new("Edit", json!({"type": "object"}));
        let value = serde_json::to_value(&tool).unwrap();
        assert!(value.get("description").is_none());

        let described = Tool::new("Edit", json!({"type": "object"})).describe("Edit a file");
        assert_eq!(
            serde_json::to_value(&described).unwrap()["description"],
            "Edit a file"
        );
    }

    #[test]
    fn a_call_id_round_trips_when_present_and_is_absent_otherwise() {
        // The id is what lets a model match a result to its request, so it must
        // survive; minting one when the provider sent none would be a lie.
        let with_id = ToolCall::new("f", "{}").with_id("call_1");
        assert_eq!(serde_json::to_value(&with_id).unwrap()["id"], "call_1");
        assert!(serde_json::to_value(ToolCall::new("f", "{}"))
            .unwrap()
            .get("id")
            .is_none());
    }
}
