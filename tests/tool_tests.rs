//! Tool calling across both protocols, buffered and streamed.
//!
//! The shapes differ — Chat Completions nests a tool under `function` and
//! reports calls in `choices[].message.tool_calls[]`; the Responses API declares
//! tools flat and reports calls as `output[]` items typed `function_call` — so
//! what these assert is that one `Tool` in, and one `ToolCall` out, works
//! whichever protocol answered.

use openai_rs::{
    ApiFlavor, ChatClient, ChatRequest, Endpoint, Message, OpenAiChatClient, Reply, Tool, ToolCall,
};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const RESPONSES_PATH: &str = "/v1/responses";
const CHAT_PATH: &str = "/v1/chat/completions";

fn edit_tool() -> Tool {
    Tool::new(
        "Edit",
        serde_json::json!({
            "type": "object",
            "properties": {"filePath": {"type": "string"}},
            "required": ["filePath"],
        }),
    )
    .describe("Edit a file")
}

fn client_for(server: &MockServer) -> OpenAiChatClient {
    OpenAiChatClient::new(&Endpoint::new(server.uri()), "test-model").unwrap()
}

fn chat_client_for(server: &MockServer) -> OpenAiChatClient {
    client_for(server).prefer(ApiFlavor::ChatCompletions)
}

fn request() -> ChatRequest {
    ChatRequest::from_prompt("You are terse.", "edit the file").with_tool(edit_tool())
}

/// A Responses body reporting one `function_call` output item.
fn responses_tool_body() -> serde_json::Value {
    serde_json::json!({
        "output": [
            {"type": "reasoning", "content": []},
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_abc",
                "name": "Edit",
                "arguments": "{\"filePath\":\"/tmp/a.txt\"}"
            }
        ]
    })
}

/// A Chat Completions body reporting one `tool_calls` entry.
fn chat_tool_body() -> serde_json::Value {
    serde_json::json!({
        "choices": [{
            "message": {
                "content": null,
                "tool_calls": [{
                    "id": "call_abc",
                    "type": "function",
                    "function": {
                        "name": "Edit",
                        "arguments": "{\"filePath\":\"/tmp/a.txt\"}"
                    }
                }]
            }
        }]
    })
}

async fn mount(server: &MockServer, at: &str, body: serde_json::Value) {
    Mock::given(method("POST"))
        .and(path(at))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .mount(server)
        .await;
}

async fn mount_sse(server: &MockServer, at: &str, sse: &str) {
    Mock::given(method("POST"))
        .and(path(at))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse.to_string(), "text/event-stream"))
        .mount(server)
        .await;
}

/// The first request body the server received.
async fn sent_body(server: &MockServer) -> serde_json::Value {
    let requests = server.received_requests().await.unwrap();
    requests[0].body_json::<serde_json::Value>().unwrap()
}

fn assert_edit_call(reply: &Reply) {
    let calls = reply.tool_calls();
    assert_eq!(calls.len(), 1, "expected one call, got {reply:?}");
    assert_eq!(calls[0].name, "Edit");
    assert_eq!(calls[0].id.as_deref(), Some("call_abc"));
    assert_eq!(
        calls[0].parse_arguments().unwrap()["filePath"],
        "/tmp/a.txt"
    );
}

// ── Buffered ────────────────────────────────────────────────────────────────

#[tokio::test]
async fn a_responses_function_call_becomes_a_tool_call() {
    let server = MockServer::start().await;
    mount(&server, RESPONSES_PATH, responses_tool_body()).await;

    let reply = client_for(&server)
        .chat_with_tools(&request())
        .await
        .unwrap();
    assert_edit_call(&reply);
}

#[tokio::test]
async fn a_chat_completions_tool_call_becomes_the_same_tool_call() {
    // Same `Tool` in, same `ToolCall` out — the point of the neutral types.
    let server = MockServer::start().await;
    mount(&server, CHAT_PATH, chat_tool_body()).await;

    let reply = chat_client_for(&server)
        .chat_with_tools(&request())
        .await
        .unwrap();
    assert_edit_call(&reply);
}

#[tokio::test]
async fn a_tool_is_declared_flat_on_responses_and_nested_on_chat() {
    // The wire shapes genuinely differ; getting either wrong means the model
    // never sees the tool.
    let responses = MockServer::start().await;
    mount(&responses, RESPONSES_PATH, responses_tool_body()).await;
    client_for(&responses)
        .chat_with_tools(&request())
        .await
        .unwrap();

    let body = sent_body(&responses).await;
    let tool = &body["tools"][0];
    assert_eq!(tool["type"], "function");
    assert_eq!(tool["name"], "Edit", "Responses declares the name flat");
    assert_eq!(tool["description"], "Edit a file");
    assert!(tool["parameters"]["required"][0] == "filePath");
    assert!(tool.get("function").is_none());

    let chat = MockServer::start().await;
    mount(&chat, CHAT_PATH, chat_tool_body()).await;
    chat_client_for(&chat)
        .chat_with_tools(&request())
        .await
        .unwrap();

    let body = sent_body(&chat).await;
    let tool = &body["tools"][0];
    assert_eq!(tool["type"], "function");
    assert_eq!(
        tool["function"]["name"], "Edit",
        "Chat Completions nests under `function`"
    );
    assert_eq!(tool["function"]["description"], "Edit a file");
    assert!(tool.get("name").is_none());
}

#[tokio::test]
async fn no_tools_field_is_sent_when_none_are_offered() {
    // Some servers reject an empty `tools` array, and every caller predating
    // tool support sends no tools at all.
    let server = MockServer::start().await;
    mount(
        &server,
        RESPONSES_PATH,
        serde_json::json!({"output": [{"type": "message", "content": [
            {"type": "output_text", "text": "hi"}
        ]}]}),
    )
    .await;

    client_for(&server)
        .chat(&ChatRequest::from_prompt("s", "u"))
        .await
        .unwrap();

    assert!(
        sent_body(&server).await.get("tools").is_none(),
        "an empty tool list must be omitted, not sent as []"
    );
}

#[tokio::test]
async fn text_still_comes_back_as_text_when_no_tool_is_called() {
    let server = MockServer::start().await;
    mount(
        &server,
        RESPONSES_PATH,
        serde_json::json!({"output": [{"type": "message", "content": [
            {"type": "output_text", "text": "no tool needed"}
        ]}]}),
    )
    .await;

    let reply = client_for(&server)
        .chat_with_tools(&request())
        .await
        .unwrap();
    assert_eq!(reply.text(), Some("no tool needed"));
    assert!(reply.tool_calls().is_empty());
}

#[tokio::test]
async fn the_text_only_contract_reports_a_tool_call_as_an_empty_response() {
    // `chat` returns String and predates tool calling. A model that calls a
    // tool has produced no answer for that caller, and silently returning ""
    // would look like a successful empty completion.
    let server = MockServer::start().await;
    mount(&server, RESPONSES_PATH, responses_tool_body()).await;

    let error = client_for(&server).chat(&request()).await.unwrap_err();
    assert!(
        matches!(error, openai_rs::OpenAiError::EmptyResponse),
        "got: {error:?}"
    );
}

// ── Streaming ───────────────────────────────────────────────────────────────

#[tokio::test]
async fn a_streamed_responses_call_is_assembled_across_events() {
    let server = MockServer::start().await;
    mount_sse(
        &server,
        RESPONSES_PATH,
        concat!(
            r#"data: {"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","call_id":"call_abc","name":"Edit"}}"#, "\n\n",
            r#"data: {"type":"response.function_call_arguments.delta","output_index":0,"delta":"{\"filePath\":"}"#, "\n\n",
            r#"data: {"type":"response.function_call_arguments.delta","output_index":0,"delta":"\"/tmp/a.txt\"}"}"#, "\n\n",
        ),
    )
    .await;

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let reply = client_for(&server)
        .chat_stream_with_tools(&request(), tx)
        .await
        .unwrap();

    assert_edit_call(&reply);
    assert!(
        rx.try_recv().is_err(),
        "a partial tool call must not be streamed as text"
    );
}

#[tokio::test]
async fn a_streamed_chat_call_is_assembled_across_deltas() {
    let server = MockServer::start().await;
    mount_sse(
        &server,
        CHAT_PATH,
        concat!(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_abc","function":{"name":"Edit","arguments":"{\"filePath\":"}}]}}]}"#, "\n\n",
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"/tmp/a.txt\"}"}}]}}]}"#, "\n\n",
            "data: [DONE]\n\n",
        ),
    )
    .await;

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let reply = chat_client_for(&server)
        .chat_stream_with_tools(&request(), tx)
        .await
        .unwrap();

    assert_edit_call(&reply);
    assert!(rx.try_recv().is_err());
}

#[tokio::test]
async fn streamed_text_still_reaches_the_caller_token_by_token() {
    // Adding tool support must not turn streaming into buffering.
    let server = MockServer::start().await;
    mount_sse(
        &server,
        RESPONSES_PATH,
        concat!(
            r#"data: {"type":"response.output_text.delta","delta":"Hel"}"#,
            "\n\n",
            r#"data: {"type":"response.output_text.delta","delta":"lo"}"#,
            "\n\n",
        ),
    )
    .await;

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let reply = client_for(&server)
        .chat_stream_with_tools(&request(), tx)
        .await
        .unwrap();

    assert_eq!(reply.text(), Some("Hello"));
    assert_eq!(rx.try_recv().unwrap(), "Hel");
    assert_eq!(rx.try_recv().unwrap(), "lo");
}

#[tokio::test]
async fn several_streamed_calls_are_kept_apart_by_index() {
    let server = MockServer::start().await;
    mount_sse(
        &server,
        CHAT_PATH,
        concat!(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"name":"first","arguments":"{\"a\":1}"}}]}}]}"#, "\n\n",
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c1","function":{"name":"second","arguments":"{\"b\":2}"}}]}}]}"#, "\n\n",
            "data: [DONE]\n\n",
        ),
    )
    .await;

    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    let reply = chat_client_for(&server)
        .chat_stream_with_tools(&request(), tx)
        .await
        .unwrap();

    let calls = reply.tool_calls();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].name, "first");
    assert_eq!(calls[0].parse_arguments().unwrap()["a"], 1);
    assert_eq!(calls[1].name, "second");
    assert_eq!(calls[1].parse_arguments().unwrap()["b"], 2);
}

#[tokio::test]
async fn the_done_event_wins_over_accumulated_argument_deltas() {
    // A dropped delta would leave the accumulated string holed; `done` carries
    // the whole thing, so it is authoritative.
    let server = MockServer::start().await;
    mount_sse(
        &server,
        RESPONSES_PATH,
        concat!(
            r#"data: {"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","call_id":"c","name":"Edit"}}"#, "\n\n",
            r#"data: {"type":"response.function_call_arguments.delta","output_index":0,"delta":"{\"filePath\":"}"#, "\n\n",
            r#"data: {"type":"response.function_call_arguments.done","output_index":0,"arguments":"{\"filePath\":\"/tmp/whole.txt\"}"}"#, "\n\n",
        ),
    )
    .await;

    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    let reply = client_for(&server)
        .chat_stream_with_tools(&request(), tx)
        .await
        .unwrap();

    assert_eq!(
        reply.tool_calls()[0].parse_arguments().unwrap()["filePath"],
        "/tmp/whole.txt"
    );
}

#[tokio::test]
async fn a_call_with_no_arguments_is_still_a_call() {
    // A no-parameter tool is legitimate, and some servers omit the field
    // entirely rather than sending "{}".
    let server = MockServer::start().await;
    mount(
        &server,
        RESPONSES_PATH,
        serde_json::json!({"output": [{
            "type": "function_call", "call_id": "c", "name": "Ping"
        }]}),
    )
    .await;

    let reply = client_for(&server)
        .chat_with_tools(&request())
        .await
        .unwrap();
    let calls = reply.tool_calls();
    assert_eq!(calls[0].name, "Ping");
    assert_eq!(calls[0].arguments, "{}");
}

// ── Sending results back ────────────────────────────────────────────────────

/// `request` after the model called two tools and both ran.
fn request_with_results() -> ChatRequest {
    let calls = vec![
        ToolCall::new("Edit", r#"{"filePath":"/a"}"#).with_id("call_1"),
        ToolCall::new("Edit", r#"{"filePath":"/b"}"#).with_id("call_2"),
    ];
    let mut request = request();
    request
        .messages
        .push(Message::assistant_tool_calls(calls.clone()));
    for (call, output) in calls.iter().zip(["edited", "no such file"]) {
        request.messages.push(Message::tool_result(call, output));
    }
    request
}

#[tokio::test]
async fn responses_takes_calls_and_results_as_separate_items() {
    let server = MockServer::start().await;
    let answer = serde_json::json!({"output": [{
        "type": "message",
        "content": [{"type": "output_text", "text": "Done."}],
    }]});
    mount(&server, RESPONSES_PATH, answer).await;

    let reply = client_for(&server)
        .chat_with_tools(&request_with_results())
        .await
        .unwrap();
    assert_eq!(reply.text(), Some("Done."));

    let input = &sent_body(&server).await["input"];
    assert_eq!(
        input.as_array().unwrap()[2..],
        [
            serde_json::json!({
                "type": "function_call", "call_id": "call_1",
                "name": "Edit", "arguments": r#"{"filePath":"/a"}"#,
            }),
            serde_json::json!({
                "type": "function_call", "call_id": "call_2",
                "name": "Edit", "arguments": r#"{"filePath":"/b"}"#,
            }),
            serde_json::json!({
                "type": "function_call_output", "call_id": "call_1", "output": "edited",
            }),
            serde_json::json!({
                "type": "function_call_output", "call_id": "call_2", "output": "no such file",
            }),
        ]
    );
}

#[tokio::test]
async fn chat_completions_takes_results_as_tool_messages() {
    let server = MockServer::start().await;
    let answer = serde_json::json!({"choices": [{"message": {"content": "Done."}}]});
    mount(&server, CHAT_PATH, answer).await;

    let reply = chat_client_for(&server)
        .chat_with_tools(&request_with_results())
        .await
        .unwrap();
    assert_eq!(reply.text(), Some("Done."));

    let messages = &sent_body(&server).await["messages"];
    assert_eq!(
        messages.as_array().unwrap()[2..],
        [
            serde_json::json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {
                        "id": "call_1", "type": "function",
                        "function": {"name": "Edit", "arguments": r#"{"filePath":"/a"}"#},
                    },
                    {
                        "id": "call_2", "type": "function",
                        "function": {"name": "Edit", "arguments": r#"{"filePath":"/b"}"#},
                    },
                ],
            }),
            serde_json::json!({
                "role": "tool", "tool_call_id": "call_1", "content": "edited",
            }),
            serde_json::json!({
                "role": "tool", "tool_call_id": "call_2", "content": "no such file",
            }),
        ]
    );
    // Turns without tools keep exactly their old shape.
    assert_eq!(
        messages[1],
        serde_json::json!({"role": "user", "content": "edit the file"})
    );
}

#[tokio::test]
async fn text_beside_a_call_is_kept() {
    let server = MockServer::start().await;
    mount(&server, RESPONSES_PATH, responses_tool_body()).await;
    let mut request = request();
    let mut turn = Message::assistant("Let me edit it.");
    turn.tool_calls = vec![ToolCall::new("Edit", "{}").with_id("call_1")];
    request.messages.push(turn);
    client_for(&server).chat_with_tools(&request).await.unwrap();

    let input = &sent_body(&server).await["input"];
    assert_eq!(input[2]["content"], "Let me edit it.");
    assert_eq!(input[3]["type"], "function_call");
}
