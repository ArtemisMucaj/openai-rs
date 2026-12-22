//! The Chat Completions API (`/chat/completions`) — the fallback protocol.
//!
//! Tried when [`responses`](super::responses) reports that a model is served by
//! the other API, or that the server has no Responses endpoint at all. Older
//! self-hosted servers only ever speak this protocol, so the fallback is the
//! whole story for them; the client caches that outcome after the first call.

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};

use super::protocol::{
    is_endpoint_absent, is_schema_rejection, is_wrong_api, ProtocolError, TokenSink,
};
use super::sse::{SseDecoder, DONE_SENTINEL};
use super::transport::{read_body, Transport};
use crate::domain::{ChatRequest, Message, OpenAiError, Reply, Tool, ToolCall};

#[derive(Serialize)]
struct ChatCompletionsRequest<'a> {
    model: &'a str,
    messages: Vec<WireMessage<'a>>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<ResponseFormat>,
    /// Chat Completions nests a tool under `function`, unlike the Responses API.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool>,
}

/// `{"type":"function","function":{name, description, parameters}}`.
#[derive(Serialize)]
struct WireTool {
    #[serde(rename = "type")]
    kind: &'static str,
    function: WireFunction,
}

#[derive(Serialize)]
struct WireFunction {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    parameters: serde_json::Value,
}

impl From<&Tool> for WireTool {
    fn from(tool: &Tool) -> Self {
        Self {
            kind: "function",
            function: WireFunction {
                name: tool.name.clone(),
                description: tool.description.clone(),
                parameters: tool.parameters.clone(),
            },
        }
    }
}

#[derive(Serialize)]
struct WireMessage<'a> {
    role: &'a str,
    /// `null` for a turn that only calls tools: some servers reject an empty
    /// string there.
    content: Option<&'a str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<ReplayedCall<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<&'a str>,
}

/// A call the model made earlier, sent back as context.
#[derive(Serialize)]
struct ReplayedCall<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<&'a str>,
    #[serde(rename = "type")]
    kind: &'static str,
    function: ReplayedFunction<'a>,
}

#[derive(Serialize)]
struct ReplayedFunction<'a> {
    name: &'a str,
    arguments: &'a str,
}

impl<'a> From<&'a Message> for WireMessage<'a> {
    fn from(message: &'a Message) -> Self {
        let only_calls = message.content.is_empty() && !message.tool_calls.is_empty();
        Self {
            role: message.role.as_str(),
            content: (!only_calls).then_some(message.content.as_str()),
            tool_calls: message
                .tool_calls
                .iter()
                .map(|call| ReplayedCall {
                    id: call.id.as_deref(),
                    kind: "function",
                    function: ReplayedFunction {
                        name: &call.name,
                        arguments: &call.arguments,
                    },
                })
                .collect(),
            tool_call_id: message.tool_call_id.as_deref(),
        }
    }
}

/// `response_format: { type: "json_schema", json_schema: { … } }` — asks the
/// server to grammar-constrain output to the schema.
#[derive(Serialize)]
struct ResponseFormat {
    #[serde(rename = "type")]
    kind: &'static str,
    json_schema: JsonSchemaSpec,
}

#[derive(Serialize)]
struct JsonSchemaSpec {
    name: String,
    strict: bool,
    schema: serde_json::Value,
}

#[derive(Deserialize)]
struct ChatCompletionsBody {
    #[serde(default)]
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: ResponseMessage,
}

#[derive(Deserialize)]
struct ResponseMessage {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<WireToolCall>,
    /// Some reasoning models route the whole answer into a separate reasoning
    /// channel and leave `content` empty. Falling back to it keeps the response
    /// from being lost.
    #[serde(default)]
    reasoning_content: Option<String>,
}

/// `{"id":…,"type":"function","function":{"name":…,"arguments":"…"}}`.
#[derive(Deserialize)]
struct WireToolCall {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: WireCallFunction,
}

#[derive(Default, Deserialize)]
struct WireCallFunction {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

impl WireToolCall {
    fn into_call(self) -> Option<ToolCall> {
        Some(ToolCall {
            id: self.id,
            name: self.function.name?,
            // An argument-less call is legitimate for a no-parameter tool, and
            // some servers omit the field entirely rather than sending "{}".
            arguments: self.function.arguments.unwrap_or_else(|| "{}".to_string()),
        })
    }
}

impl ResponseMessage {
    fn into_reply(self) -> Option<Reply> {
        let calls: Vec<ToolCall> = self
            .tool_calls
            .into_iter()
            .filter_map(WireToolCall::into_call)
            .collect();
        if !calls.is_empty() {
            return Some(Reply::ToolCalls(calls));
        }
        Self {
            content: self.content,
            reasoning_content: self.reasoning_content,
            tool_calls: Vec::new(),
        }
        .into_text()
        .map(Reply::Text)
    }

    fn into_text(self) -> Option<String> {
        self.content
            .filter(|text| !text.trim().is_empty())
            .or_else(|| {
                self.reasoning_content
                    .filter(|text| !text.trim().is_empty())
            })
    }
}

/// One chunk of a streaming response.
#[derive(Deserialize)]
struct StreamChunk {
    #[serde(default)]
    choices: Vec<StreamChoice>,
}

#[derive(Deserialize)]
struct StreamChoice {
    delta: StreamDelta,
}

#[derive(Deserialize)]
struct StreamDelta {
    #[serde(default)]
    content: Option<String>,
    /// Tool calls arrive in pieces, each tagged with the index it belongs to.
    #[serde(default)]
    tool_calls: Vec<StreamToolCall>,
}

#[derive(Deserialize)]
struct StreamToolCall {
    #[serde(default)]
    index: usize,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: WireCallFunction,
}

/// Run `request` against Chat Completions, streaming to `sink` when present.
pub(crate) async fn execute(
    transport: &Transport,
    model: &str,
    request: &ChatRequest,
    sink: TokenSink<'_>,
) -> Result<Reply, ProtocolError> {
    let body = ChatCompletionsRequest {
        model,
        messages: request.messages.iter().map(WireMessage::from).collect(),
        stream: sink.is_some(),
        temperature: request.temperature,
        max_tokens: request.max_output_tokens,
        response_format: request.schema.as_ref().map(|schema| ResponseFormat {
            kind: "json_schema",
            json_schema: JsonSchemaSpec {
                name: schema.name.clone(),
                strict: schema.strict,
                schema: schema.schema.clone(),
            },
        }),
        tools: request.tools.iter().map(WireTool::from).collect(),
    };

    let path = &transport.routes().chat_completions;
    let response = transport
        .post(path, &body)
        .await
        .map_err(ProtocolError::fatal)?;

    let status = response.status();
    if !status.is_success() {
        let text = read_body(response).await;
        let error = OpenAiError::api(status.as_u16(), text.clone());

        if is_wrong_api(&text) || is_endpoint_absent(status.as_u16()) {
            return Err(ProtocolError::WrongApi(error));
        }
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
                    "failed to read chat body: {e}"
                )))
            })?;
            let parsed: ChatCompletionsBody = serde_json::from_str(&text).map_err(|e| {
                ProtocolError::fatal(OpenAiError::decode(format!(
                    "failed to parse chat body: {e}"
                )))
            })?;
            parsed
                .choices
                .into_iter()
                .next()
                .and_then(|choice| choice.message.into_reply())
                .ok_or(ProtocolError::fatal(OpenAiError::EmptyResponse))
        }
    }
}

/// Consume the SSE stream, forwarding content deltas until `[DONE]`.
///
/// Text is sent to `tokens` as it arrives. Tool-call deltas are accumulated
/// instead: a call is only meaningful once complete, and half its arguments are
/// not something a caller can act on.
async fn read_stream(
    response: reqwest::Response,
    tokens: &tokio::sync::mpsc::UnboundedSender<String>,
) -> Result<Reply, OpenAiError> {
    let mut bytes = response.bytes_stream();
    let mut decoder = SseDecoder::new();
    let mut full_text = String::new();
    let mut slots: Vec<CallSlot> = Vec::new();

    'outer: while let Some(chunk) = bytes.next().await {
        let chunk =
            chunk.map_err(|e| OpenAiError::transport(format!("chat stream read error: {e}")))?;
        decoder.push(&chunk);

        for payload in decoder.drain() {
            if payload == DONE_SENTINEL {
                break 'outer;
            }
            // Keep-alives and chunks we do not model are skipped rather than
            // failing a stream that is otherwise fine.
            let Ok(chunk) = serde_json::from_str::<StreamChunk>(&payload) else {
                continue;
            };
            let Some(choice) = chunk.choices.into_iter().next() else {
                continue;
            };

            for delta in choice.delta.tool_calls {
                if slots.len() <= delta.index {
                    slots.resize_with(delta.index + 1, CallSlot::default);
                }
                let slot = &mut slots[delta.index];
                if let Some(id) = delta.id {
                    slot.id = Some(id);
                }
                if let Some(name) = delta.function.name {
                    slot.name = Some(name);
                }
                if let Some(arguments) = delta.function.arguments {
                    slot.arguments.push_str(&arguments);
                }
            }

            if let Some(text) = choice.delta.content {
                full_text.push_str(&text);
                let _ = tokens.send(text);
            }
        }
    }

    let calls: Vec<ToolCall> = slots.into_iter().filter_map(CallSlot::into_call).collect();
    if !calls.is_empty() {
        return Ok(Reply::ToolCalls(calls));
    }
    Ok(Reply::Text(full_text))
}

/// One tool call being accumulated across stream deltas.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_content_over_the_reasoning_channel() {
        let message: ResponseMessage =
            serde_json::from_str(r#"{"content":"answer","reasoning_content":"thoughts"}"#).unwrap();
        assert_eq!(message.into_text().as_deref(), Some("answer"));
    }

    #[test]
    fn falls_back_to_the_reasoning_channel_when_content_is_blank() {
        // Reasoning models routinely leave `content` empty; treating that as an
        // empty response would discard the only answer.
        let message: ResponseMessage =
            serde_json::from_str(r#"{"content":"   ","reasoning_content":"answer"}"#).unwrap();
        assert_eq!(message.into_text().as_deref(), Some("answer"));

        let missing: ResponseMessage =
            serde_json::from_str(r#"{"reasoning_content":"answer"}"#).unwrap();
        assert_eq!(missing.into_text().as_deref(), Some("answer"));
    }

    #[test]
    fn both_channels_blank_yields_nothing() {
        let message: ResponseMessage =
            serde_json::from_str(r#"{"content":"","reasoning_content":null}"#).unwrap();
        assert_eq!(message.into_text(), None);
    }

    #[test]
    fn serializes_the_schema_as_response_format() {
        let message = Message::system("s");
        let body = ChatCompletionsRequest {
            model: "m",
            messages: vec![WireMessage::from(&message)],
            stream: false,
            temperature: Some(0.0),
            max_tokens: Some(128),
            response_format: Some(ResponseFormat {
                kind: "json_schema",
                json_schema: JsonSchemaSpec {
                    name: "out".to_string(),
                    strict: true,
                    schema: serde_json::json!({"type": "object"}),
                },
            }),
            tools: Vec::new(),
        };
        let json = serde_json::to_value(&body).unwrap();
        assert_eq!(json["response_format"]["type"], "json_schema");
        assert_eq!(json["response_format"]["json_schema"]["name"], "out");
        // Chat Completions spells the output cap `max_tokens`.
        assert_eq!(json["max_tokens"], 128);
        assert_eq!(json["messages"][0]["role"], "system");
    }

    #[test]
    fn omits_unset_fields() {
        let body = ChatCompletionsRequest {
            model: "m",
            messages: vec![],
            stream: false,
            temperature: None,
            max_tokens: None,
            response_format: None,
            tools: Vec::new(),
        };
        let json = serde_json::to_value(&body).unwrap();
        assert!(json.get("temperature").is_none());
        assert!(json.get("max_tokens").is_none());
        assert!(json.get("response_format").is_none());
    }

    #[test]
    fn parses_stream_deltas() {
        let chunk: StreamChunk =
            serde_json::from_str(r#"{"choices":[{"delta":{"content":"tok"}}]}"#).unwrap();
        assert_eq!(
            chunk.choices.into_iter().next().unwrap().delta.content,
            Some("tok".to_string())
        );

        // The final chunk carries a role-only or empty delta.
        let closing: StreamChunk = serde_json::from_str(r#"{"choices":[{"delta":{}}]}"#).unwrap();
        assert_eq!(
            closing.choices.into_iter().next().unwrap().delta.content,
            None
        );
    }
}
