//! The Responses API (`/responses`) — this crate's primary protocol.
//!
//! Newer model families are reachable only here and reject Chat Completions
//! outright, so Responses is tried first and
//! [`chat_completions`](super::chat_completions) is the fallback for models
//! that went the other way.
//!
//! The request and response shapes differ from Chat Completions, so the subset
//! we need is modelled here and translated to and from the same
//! [`ChatRequest`] → text contract both protocols honor.

use std::time::Duration;

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tracing::debug;

use super::protocol::{
    is_endpoint_absent, is_schema_rejection, is_wrong_api, ProtocolError, TokenSink,
};
use super::sse::SseDecoder;
use super::transport::{read_body, Transport};
use crate::domain::{ChatRequest, Message, OpenAiError, Reply, Role, Tool, ToolCall};

/// Retries for the intermittently-gated Responses endpoint. Some providers
/// (GitHub Copilot) answer `403` on a fraction of requests regardless of
/// credentials — a rollout gate, not an auth failure — and the next attempt
/// succeeds.
const GATED_403_RETRIES: usize = 4;

/// Pause between those retries.
const GATED_403_BACKOFF: Duration = Duration::from_millis(400);

/// Event type carrying incremental assistant text on the SSE stream.
const TEXT_DELTA_EVENT: &str = "response.output_text.delta";

/// Event announcing a new output item, including a tool call.
const ITEM_ADDED_EVENT: &str = "response.output_item.added";
/// Event carrying a slice of a tool call's arguments.
const ARGS_DELTA_EVENT: &str = "response.function_call_arguments.delta";
/// Event carrying a tool call's complete arguments.
const ARGS_DONE_EVENT: &str = "response.function_call_arguments.done";

/// Output item type carrying user-facing text; `reasoning` and tool items do not.
const MESSAGE_ITEM: &str = "message";

/// Item type carrying a tool call, both in the output and replayed as input.
const FUNCTION_CALL_ITEM: &str = "function_call";

/// Input item type carrying a tool's result.
const FUNCTION_OUTPUT_ITEM: &str = "function_call_output";

/// Content part type holding assistant text.
const OUTPUT_TEXT_PART: &str = "output_text";

#[derive(Serialize)]
struct ResponsesRequest<'a> {
    model: &'a str,
    /// Structured input turns. The API also accepts a bare string, but the turn
    /// form carries the system prompt cleanly.
    input: Vec<InputItem<'a>>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
    /// Structured-output constraint. The Responses API nests it under `text`,
    /// unlike Chat Completions' top-level `response_format`.
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<TextConfig>,
    /// The Responses API declares a tool flat, unlike Chat Completions' nesting
    /// under `function`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool>,
}

/// `{"type":"function","name":…,"description":…,"parameters":…}`.
#[derive(Serialize)]
struct WireTool {
    #[serde(rename = "type")]
    kind: &'static str,
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    parameters: serde_json::Value,
}

impl From<&Tool> for WireTool {
    fn from(tool: &Tool) -> Self {
        Self {
            kind: "function",
            name: tool.name.clone(),
            description: tool.description.clone(),
            parameters: tool.parameters.clone(),
        }
    }
}

/// One entry of `input`. Tool calls and their results are items of their own
/// here, not parts of a message as in Chat Completions.
#[derive(Serialize)]
#[serde(untagged)]
enum InputItem<'a> {
    Turn {
        role: &'a str,
        content: &'a str,
    },
    /// Sent without the output item's own `id`: a server that sees one expects
    /// the reasoning item that came with it, which callers never receive.
    Call {
        #[serde(rename = "type")]
        kind: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        call_id: Option<&'a str>,
        name: &'a str,
        arguments: &'a str,
    },
    Output {
        #[serde(rename = "type")]
        kind: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        call_id: Option<&'a str>,
        output: &'a str,
    },
}

impl<'a> InputItem<'a> {
    /// The items for one message: its text, then each call it made.
    fn from_message(message: &'a Message) -> Vec<Self> {
        if message.role == Role::Tool {
            return vec![Self::Output {
                kind: FUNCTION_OUTPUT_ITEM,
                call_id: message.tool_call_id.as_deref(),
                output: &message.content,
            }];
        }
        let mut items = Vec::with_capacity(1 + message.tool_calls.len());
        if !message.content.is_empty() || message.tool_calls.is_empty() {
            items.push(Self::Turn {
                role: message.role.as_str(),
                content: &message.content,
            });
        }
        items.extend(message.tool_calls.iter().map(|call| Self::Call {
            kind: FUNCTION_CALL_ITEM,
            call_id: call.id.as_deref(),
            name: &call.name,
            arguments: &call.arguments,
        }));
        items
    }
}

#[derive(Serialize)]
struct TextConfig {
    format: TextFormat,
}

#[derive(Serialize)]
struct TextFormat {
    #[serde(rename = "type")]
    kind: &'static str,
    name: String,
    strict: bool,
    schema: serde_json::Value,
}

/// Non-streaming body: `output` is a list of items; assistant text lives in
/// `message` items' `content[]` as `output_text` parts.
#[derive(Deserialize)]
struct ResponsesBody {
    #[serde(default)]
    output: Vec<OutputItem>,
}

#[derive(Deserialize)]
struct OutputItem {
    #[serde(default, rename = "type")]
    kind: String,
    #[serde(default)]
    content: Vec<ContentPart>,
    /// `call_id` is what a later turn references when reporting the result;
    /// `id` identifies the output item itself, so the former is preferred.
    #[serde(default)]
    call_id: Option<String>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

impl OutputItem {
    fn into_call(self) -> Option<ToolCall> {
        Some(ToolCall {
            id: self.call_id.or(self.id),
            name: self.name?,
            arguments: self.arguments.unwrap_or_else(|| "{}".to_string()),
        })
    }
}

#[derive(Deserialize)]
struct ContentPart {
    #[serde(default, rename = "type")]
    kind: String,
    #[serde(default)]
    text: String,
}

impl ResponsesBody {
    /// A tool call when the model made one, otherwise the assistant text.
    fn into_reply(self) -> Option<Reply> {
        let (calls, rest): (Vec<OutputItem>, Vec<OutputItem>) = self
            .output
            .into_iter()
            .partition(|item| item.kind == FUNCTION_CALL_ITEM);

        let calls: Vec<ToolCall> = calls
            .into_iter()
            .filter_map(OutputItem::into_call)
            .collect();
        if !calls.is_empty() {
            return Some(Reply::ToolCalls(calls));
        }
        Self { output: rest }.into_text().map(Reply::Text)
    }

    /// Concatenate the `output_text` parts of every message item, skipping
    /// reasoning and tool items.
    fn into_text(self) -> Option<String> {
        let text: String = self
            .output
            .into_iter()
            // An item with no declared type is assumed to be a message: the
            // alternative is silently discarding the only answer we got.
            .filter(|item| item.kind == MESSAGE_ITEM || item.kind.is_empty())
            .flat_map(|item| item.content)
            .filter(|part| part.kind == OUTPUT_TEXT_PART)
            .map(|part| part.text)
            .collect();
        (!text.trim().is_empty()).then_some(text)
    }
}

/// One SSE event. Only incremental text deltas matter; created, reasoning,
/// completed, and the rest are ignored.
#[derive(Deserialize)]
struct StreamEvent {
    #[serde(default, rename = "type")]
    kind: String,
    #[serde(default)]
    delta: Option<String>,
    /// Which output slot this event concerns, when several are in flight.
    #[serde(default)]
    output_index: usize,
    /// Present on `response.output_item.added`.
    #[serde(default)]
    item: Option<OutputItem>,
    /// Present on `response.function_call_arguments.done`, carrying the whole
    /// argument string.
    #[serde(default)]
    arguments: Option<String>,
}

/// Run `request` against the Responses API, streaming to `sink` when present.
pub(crate) async fn execute(
    transport: &Transport,
    model: &str,
    request: &ChatRequest,
    sink: TokenSink<'_>,
) -> Result<Reply, ProtocolError> {
    let body = ResponsesRequest {
        model,
        input: request
            .messages
            .iter()
            .flat_map(InputItem::from_message)
            .collect(),
        stream: sink.is_some(),
        temperature: request.temperature,
        max_output_tokens: request.max_output_tokens,
        text: request.schema.as_ref().map(|schema| TextConfig {
            format: TextFormat {
                kind: "json_schema",
                name: schema.name.clone(),
                strict: schema.strict,
                schema: schema.schema.clone(),
            },
        }),
        tools: request.tools.iter().map(WireTool::from).collect(),
    };

    let path = &transport.routes().responses;
    let response = send_with_gate_retry(transport, path, &body).await?;

    let status = response.status();
    if !status.is_success() {
        let text = read_body(response).await;
        let error = OpenAiError::api(status.as_u16(), text.clone());

        // The model lives on the other API, or this server has no Responses
        // endpoint at all. Either way, the fallback is the answer.
        if is_wrong_api(&text) || is_endpoint_absent(status.as_u16()) {
            return Err(ProtocolError::WrongApi(error));
        }
        // A request-body rejection on a constrained call means the server
        // could not honor the schema; an unconstrained retry should work.
        if request.schema.is_some() && is_schema_rejection(status.as_u16()) {
            return Err(ProtocolError::SchemaUnsupported);
        }
        return Err(ProtocolError::fatal(error));
    }

    match sink {
        Some(tokens) => read_stream(response, tokens)
            .await
            .map_err(ProtocolError::fatal),
        None => {
            let text = response.text().await.map_err(|e| {
                ProtocolError::fatal(OpenAiError::transport(format!(
                    "failed to read Responses body: {e}"
                )))
            })?;
            let parsed: ResponsesBody = serde_json::from_str(&text).map_err(|e| {
                ProtocolError::fatal(OpenAiError::decode(format!(
                    "failed to parse Responses body: {e}"
                )))
            })?;
            parsed
                .into_reply()
                .ok_or(ProtocolError::fatal(OpenAiError::EmptyResponse))
        }
    }
}

/// POST the body, retrying the intermittent gating `403` before giving up.
async fn send_with_gate_retry<B: Serialize>(
    transport: &Transport,
    path: &str,
    body: &B,
) -> Result<reqwest::Response, ProtocolError> {
    // A `loop` rather than a bounded `for`: the exit is the `return` below, so
    // there is no fall-through path needing an unreachable panic to satisfy the
    // compiler — and no way for a later edit to the bound to make one reachable.
    let mut attempt = 0;
    loop {
        let response = transport
            .post(path, body)
            .await
            .map_err(ProtocolError::fatal)?;

        let gated = response.status() == reqwest::StatusCode::FORBIDDEN;
        if !gated || attempt >= GATED_403_RETRIES {
            return Ok(response);
        }

        attempt += 1;
        debug!("Responses API returned 403 (attempt {attempt}), retrying");
        tokio::time::sleep(GATED_403_BACKOFF).await;
    }
}

/// Consume the SSE stream, forwarding text deltas as they arrive.
async fn read_stream(
    response: reqwest::Response,
    tokens: &tokio::sync::mpsc::UnboundedSender<String>,
) -> Result<Reply, OpenAiError> {
    let mut bytes = response.bytes_stream();
    let mut decoder = SseDecoder::new();
    let mut full_text = String::new();
    let mut slots: Vec<CallSlot> = Vec::new();

    while let Some(chunk) = bytes.next().await {
        let chunk = chunk
            .map_err(|e| OpenAiError::transport(format!("Responses stream read error: {e}")))?;
        decoder.push(&chunk);

        for payload in decoder.drain() {
            // Unparseable events are skipped: the stream carries event types we
            // deliberately do not model, and new ones appear over time.
            let Ok(event) = serde_json::from_str::<StreamEvent>(&payload) else {
                continue;
            };

            match event.kind.as_str() {
                TEXT_DELTA_EVENT => {
                    if let Some(text) = event.delta {
                        full_text.push_str(&text);
                        // A dropped receiver just means nobody is watching the
                        // tokens; the full text is still assembled and returned.
                        let _ = tokens.send(text);
                    }
                }

                // A tool call arrives across three events. It is accumulated
                // rather than forwarded: half an argument string is not
                // something a caller can act on.
                ITEM_ADDED_EVENT => {
                    let Some(item) = event.item else { continue };
                    if item.kind != FUNCTION_CALL_ITEM {
                        continue;
                    }
                    let slot = slot_at(&mut slots, event.output_index);
                    slot.id = item.call_id.or(item.id);
                    slot.name = item.name;
                    if let Some(arguments) = item.arguments {
                        slot.arguments.push_str(&arguments);
                    }
                }

                ARGS_DELTA_EVENT => {
                    if let Some(delta) = event.delta {
                        slot_at(&mut slots, event.output_index)
                            .arguments
                            .push_str(&delta);
                    }
                }

                ARGS_DONE_EVENT => {
                    // Authoritative: a dropped delta would leave the
                    // accumulated string holed, and this carries the whole one.
                    if let Some(arguments) = event.arguments {
                        slot_at(&mut slots, event.output_index).arguments = arguments;
                    }
                }

                _ => {}
            }
        }
    }

    let calls: Vec<ToolCall> = slots.into_iter().filter_map(CallSlot::into_call).collect();
    if !calls.is_empty() {
        return Ok(Reply::ToolCalls(calls));
    }
    Ok(Reply::Text(full_text))
}

/// One tool call being accumulated across stream events.
#[derive(Default)]
struct CallSlot {
    id: Option<String>,
    name: Option<String>,
    arguments: String,
}

impl CallSlot {
    fn into_call(self) -> Option<ToolCall> {
        Some(ToolCall {
            id: self.id,
            name: self.name?,
            arguments: if self.arguments.is_empty() {
                "{}".to_string()
            } else {
                self.arguments
            },
        })
    }
}

/// The slot for `index`, growing the vector as needed.
fn slot_at(slots: &mut Vec<CallSlot>, index: usize) -> &mut CallSlot {
    if slots.len() <= index {
        slots.resize_with(index + 1, CallSlot::default);
    }
    &mut slots[index]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concatenates_output_text_parts_of_message_items() {
        let json = r#"{
            "output": [
                {"type":"reasoning","content":[{"type":"reasoning_text","text":"thinking..."}]},
                {"type":"message","content":[
                    {"type":"output_text","text":"Hello"},
                    {"type":"refusal","text":"ignored"},
                    {"type":"output_text","text":", world"}
                ]}
            ]
        }"#;
        let parsed: ResponsesBody = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.into_text().as_deref(), Some("Hello, world"));
    }

    #[test]
    fn empty_or_whitespace_output_is_none() {
        let empty: ResponsesBody = serde_json::from_str(r#"{"output":[]}"#).unwrap();
        assert_eq!(empty.into_text(), None);

        let blank: ResponsesBody = serde_json::from_str(
            r#"{"output":[{"type":"message","content":[{"type":"output_text","text":"   "}]}]}"#,
        )
        .unwrap();
        assert_eq!(blank.into_text(), None);
    }

    #[test]
    fn reasoning_only_output_yields_no_text() {
        // A reply that is nothing but a reasoning trace has no answer in it.
        let parsed: ResponsesBody = serde_json::from_str(
            r#"{"output":[{"type":"reasoning","content":[{"type":"reasoning_text","text":"hmm"}]}]}"#,
        )
        .unwrap();
        assert_eq!(parsed.into_text(), None);
    }

    #[test]
    fn untyped_items_are_treated_as_messages() {
        // Servers that omit the item type would otherwise have their only
        // answer discarded.
        let parsed: ResponsesBody = serde_json::from_str(
            r#"{"output":[{"content":[{"type":"output_text","text":"hi"}]}]}"#,
        )
        .unwrap();
        assert_eq!(parsed.into_text().as_deref(), Some("hi"));
    }

    #[test]
    fn serializes_the_schema_under_text_format() {
        // The Responses API nests structured output under `text.format`, not
        // the top-level `response_format` Chat Completions uses.
        let body = ResponsesRequest {
            model: "m",
            input: vec![InputItem::Turn {
                role: "user",
                content: "hi",
            }],
            stream: false,
            temperature: None,
            max_output_tokens: None,
            text: Some(TextConfig {
                format: TextFormat {
                    kind: "json_schema",
                    name: "out".to_string(),
                    strict: true,
                    schema: serde_json::json!({"type": "object"}),
                },
            }),
            tools: Vec::new(),
        };
        let json = serde_json::to_value(&body).unwrap();
        assert_eq!(json["text"]["format"]["type"], "json_schema");
        assert_eq!(json["text"]["format"]["name"], "out");
        assert_eq!(json["text"]["format"]["strict"], true);
        // Unset sampling knobs stay off the wire entirely.
        assert!(json.get("temperature").is_none());
        assert!(json.get("max_output_tokens").is_none());
    }

    #[test]
    fn omits_text_config_when_unconstrained() {
        let body = ResponsesRequest {
            model: "m",
            input: vec![],
            stream: true,
            temperature: Some(0.0),
            max_output_tokens: Some(256),
            text: None,
            tools: Vec::new(),
        };
        let json = serde_json::to_value(&body).unwrap();
        assert!(json.get("text").is_none());
        assert_eq!(json["stream"], true);
        assert_eq!(json["temperature"], 0.0);
        assert_eq!(json["max_output_tokens"], 256);
    }

    #[test]
    fn parses_text_delta_events_and_ignores_others() {
        let delta: StreamEvent =
            serde_json::from_str(r#"{"type":"response.output_text.delta","delta":"tok"}"#).unwrap();
        assert_eq!(delta.kind, TEXT_DELTA_EVENT);
        assert_eq!(delta.delta.as_deref(), Some("tok"));

        let created: StreamEvent = serde_json::from_str(r#"{"type":"response.created"}"#).unwrap();
        assert_ne!(created.kind, TEXT_DELTA_EVENT);
        assert_eq!(created.delta, None);
    }
}
