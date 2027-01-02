# API

Base URL: `http://localhost:8080`. The server accepts JSON and does not enforce bearer authentication. It implements a subset of OpenAI-compatible APIs, not the entire OpenAI contract.

## OpenAI-compatible routes

| Method | Path | Behavior |
| --- | --- | --- |
| GET | `/v1/models` | Discovered model IDs with a nonstandard `capability` hint |
| GET | `/v1/models/{id}` | Model metadata; 404 for unknown IDs |
| POST | `/v1/chat/completions` | Text chat; optional SSE transport |
| POST | `/v1/responses` | Text input and optional SSE transport |
| GET | `/v1/responses/{id}` | In-memory response lookup; 404 if missing |
| POST | `/v1/embeddings` | Local embedding output when available |
| POST | `/v1/rerank` | Local Cohere/Jina-style document reranking when available |
| POST | `/v1/images/generations` | Experimental Metal image output |

Realtime, tools/function calling, audio, file uploads, image edits, and complete multimodal chat support are not implemented.

## Chat Completions

```bash
curl -fsS http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":128,"temperature":0}'
```

Messages require string `content` and at least one nonblank user turn. The runtime uses the first system message and user/assistant history. Use plain text, not OpenAI multimodal content arrays.

The response contains `id`, `object`, `created`, `model`, `choices`, and `usage`. The implementation emits one choice. `finish_reason` is `"length"` when the local backend reaches the effective output budget, and `"stop"` otherwise. Replies from backends that report no token counts, including echo and cloud, always report `"stop"`.

- `max_tokens` takes precedence over `max_completion_tokens`. When both are omitted, libllama models with an optional `MAX_TOKENS` input use the remaining sequence context. Other models use the existing default of 96.
- `usage.completion_tokens` is the backend's generated-token count, including any thinking section. Without backend counts it is a character estimate. Either way it stays within the effective output budget.
- Temperature defaults to 0.2 for local generation.
- For local ChatML models such as LFM3, pass `"chat_template_kwargs":{"enable_thinking":false}` to start generation after an empty thinking block.
- `top_p`, `n`, `stop`, `user`, and message `name` are accepted fields but do not implement their full OpenAI semantics.
- Cloud calls currently use a fixed temperature of 0.2 and do not forward API token limits.
- Local requests use the named model from the local repository, verified cache, or configured model store. The reserved `echo` model selects the echo backend. Cloud requests use the configured provider model.

For SSE, add `"stream":true` and use `curl -N`. Chat events use `data: <JSON>` blocks and end with `data: [DONE]`. The role chunk can arrive before inference; content chunks are sent after the full reply is generated. This is not token-level streaming.

## Responses

```bash
curl -fsS http://localhost:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"input":"Say hello.","instructions":"Be concise.","max_output_tokens":128}'
```

`input` accepts a text string or supported message-style JSON. `instructions` supplies a system message. `previous_response_id` adds only that stored response's assistant text, not a reconstructed complete conversation.

Responses are kept in process memory and disappear on restart. Streaming emits `response.created`, `response.output_text.delta`, and `response.completed` only after generation completes. `max_output_tokens` defaults to 96.

## Embeddings

```bash
curl -fsS http://localhost:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input":["Hello","World"],"encoding_format":"float"}'
```

Requires a loaded local service and a compatible `EMBEDDING` output. Returns float arrays. `dimensions` and `encoding_format` do not change output shape/encoding; base64 embedding output is not implemented. Token arrays are coerced to text, not treated as pretokenized input.

The request's `model` selects a local embedding model, including a versioned model from the configured model store. When omitted, the API prefers a discovered embedding model, then the configured default. Unavailable or failed local embeddings return 501.

## Rerank

```bash
curl -fsS http://localhost:8080/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-reranker-4b","query":"What is the capital of China?","documents":["Gravity attracts two bodies towards each other.","The capital of China is Beijing."],"top_n":1,"return_documents":true}'
```

Requires a local model configured with `task=rerank` and an FP32 `SCORE` output. The request takes a nonblank `query` and a nonempty `documents` array of strings. The response has `id`, `results`, `model`, and `usage`. Each result has the document's original `index` and a `relevance_score` between 0 and 1, sorted from most to least relevant. Ties keep input order.

- `top_n` limits the number of returned results. It must be positive; larger values than the document count return every result.
- `return_documents: true` adds `"document":{"text":"..."}` to each result.
- `instruct` replaces the default Qwen3 instruction, `Given a web search query, retrieve relevant passages that answer the query`.

k-infer wraps each query/document pair in the official Qwen3-Reranker prompt and scores the probability of `yes` over `no`. Documents are scored one at a time. When a pair exceeds the model's context, only the end of the document is truncated. An oversized pair that contains a second `\n<Document>: ` line is rejected because the document boundary is ambiguous. `usage` is a character estimate of the formatted prompts. The TEI `texts` request shape is not supported.

When `model` is omitted, the API prefers a discovered rerank model, then the configured default. Unavailable or failed reranking returns 501 with code `rerank_unavailable`.

## Images

```bash
curl -fsS http://localhost:8080/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"image-model","prompt":"A mountain at sunrise","size":"512x512"}'
```

Use a local or model-store image model ID. Without a model ID, the API prefers a discovered image model, then the configured default.

Returns one base64-encoded PNG in `data[0].b64_json`. `n`, `quality`, `style`, and `response_format` do not alter the current implementation. Width/height are clamped to 64–1024; malformed sizes fall back to 512×512. Generation uses four steps and a prompt-derived seed.

The Metal path is an experimental procedural implementation, not validated full FLUX checkpoint inference. CUDA image generation requires a model repository using the `sdcpp` backend (FLUX.2 through stable-diffusion.cpp); without one, missing/failed image inference returns 501.

## App and management routes

| Method | Path | Contract |
| --- | --- | --- |
| GET | `/health` | Backend mode, model/load state, settings hints, latest metrics |
| GET | `/model/load/stream` | JSON-line model-load progress, not SSE |
| POST | `/model/load/cancel` | Cancel local load |
| POST | `/settings` | Process-wide settings update; accepts optional `modelVersion` for model-store artifacts; see [configuration](configuration.md) |
| POST | `/chat` | `{"sessionId":"demo","message":"Hello"}` → reply/metrics/mode |
| POST | `/chat/stream` | Same request; JSON-line status/token/metrics/done/error events |
| DELETE | `/sessions/{id}` | Clear in-memory session history |
| POST | `/sessions/{id}/stop` | Request generation stop for a session |

When `/health` reports `supportsChatParameters: true`, both chat routes accept an optional `parameters` object. For example, send the following JSON to `/chat/stream`.

```json
{
  "sessionId": "demo",
  "message": "Tell me about Saturn.",
  "parameters": {
    "maxTokens": 512,
    "temperature": 0.4,
    "systemPrompt": "Explain in plain language.",
    "enableThinking": false
  }
}
```

Each field is optional. The token limit must be a positive integer and temperature must be between 0 and 2. Thinking applies to supported local model templates. These options affect only this request.

The app chat routes retain at most 12 history entries per session. Chat Completions are stateless; callers provide history. JSON-line streams use `application/json` in the current server.

`/v1` errors generally use `{"error":{"message":"...","type":"invalid_request_error"}}`, with optional `param`/`code`. Request failures commonly return 400; model/response lookups return 404; unavailable embedding/rerank/image operations return 501. Errors after streaming headers are sent need not behave like ordinary JSON errors.

Source of truth: [routes](../server/src/Application.kt), [wire models](../core/src/OpenAiCompatModels.kt), and [API adapter](../runtime/src/openai/OpenAiCompatService.kt). Read [security](../SECURITY.md) before exposing management routes.
