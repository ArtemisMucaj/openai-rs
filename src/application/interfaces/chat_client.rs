use async_trait::async_trait;
use tokio::sync::mpsc::UnboundedSender;

use crate::domain::{ChatRequest, JsonSchema, OpenAiError, Reply};

/// Port for sending a conversation to a model and receiving text back.
///
/// Implementors encapsulate transport, serialization, and provider-specific API
/// details, so consumers stay decoupled from any particular vendor or HTTP
/// client. [`Self::chat`] is the only required method; everything else has a
/// default built on top of it, so a minimal provider satisfies the whole
/// contract by implementing one function.
#[async_trait]
pub trait ChatClient: Send + Sync {
    /// Run `request` and return the assistant's text.
    async fn chat(&self, request: &ChatRequest) -> Result<String, OpenAiError>;

    /// Run `request`, forwarding each token to `tokens` as it arrives, and
    /// return the full concatenated text once the stream is exhausted.
    ///
    /// The default implementation calls [`Self::chat`] and delivers the whole
    /// response as one chunk, so providers without streaming still satisfy the
    /// contract.
    async fn chat_stream(
        &self,
        request: &ChatRequest,
        tokens: UnboundedSender<String>,
    ) -> Result<String, OpenAiError> {
        let text = self.chat(request).await?;
        // A dropped receiver is not an error: the caller stopped listening but
        // still wants the return value.
        let _ = tokens.send(text.clone());
        Ok(text)
    }

    /// Run `request`, returning either the assistant's text or the tools the
    /// model asked to call.
    ///
    /// The counterpart to [`Self::chat`] for callers that offered tools. The
    /// default implementation reports text only, so a provider without tool
    /// support still satisfies the contract.
    async fn chat_with_tools(&self, request: &ChatRequest) -> Result<Reply, OpenAiError> {
        self.chat(request).await.map(Reply::Text)
    }

    /// Run `request`, forwarding assistant text to `tokens` as it arrives, and
    /// return either the full text or the tools the model asked to call.
    ///
    /// Only text is streamed. A tool call is accumulated and delivered whole:
    /// half an argument string is not something a caller can act on, and a
    /// partial call is indistinguishable from a complete one until the stream
    /// ends.
    async fn chat_stream_with_tools(
        &self,
        request: &ChatRequest,
        tokens: UnboundedSender<String>,
    ) -> Result<Reply, OpenAiError> {
        self.chat_stream(request, tokens).await.map(Reply::Text)
    }

    /// Send a `system` context message followed by a `user` prompt.
    async fn complete(&self, system: &str, user: &str) -> Result<String, OpenAiError> {
        self.chat(&ChatRequest::from_prompt(system, user)).await
    }

    /// Like [`Self::complete`], but constrains the response to `schema`.
    ///
    /// `schema_name` is a short identifier for the schema; `schema` is the JSON
    /// Schema object. Providers that cannot constrain decoding fall back to
    /// free-form output, so the caller must still tolerate imperfect JSON.
    async fn complete_json(
        &self,
        system: &str,
        user: &str,
        schema_name: &str,
        schema: &serde_json::Value,
    ) -> Result<String, OpenAiError> {
        let request = ChatRequest::from_prompt(system, user)
            .with_schema(JsonSchema::new(schema_name, schema.clone()));
        self.chat(&request).await
    }

    /// Streaming counterpart of [`Self::complete`].
    async fn complete_stream(
        &self,
        system: &str,
        user: &str,
        tokens: UnboundedSender<String>,
    ) -> Result<String, OpenAiError> {
        self.chat_stream(&ChatRequest::from_prompt(system, user), tokens)
            .await
    }
}
