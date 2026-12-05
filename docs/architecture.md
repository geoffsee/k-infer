# Architecture

k-infer embeds Triton in the JVM server through JavaCPP/JNI. Custom first-party backends run the supported engines on Metal or CUDA. No separate Triton server process or Docker container is required for this inference path.

## Runtime flow

```text
Desktop client / WebAssembly client / HTTP caller
                    |
              Ktor server
                    |
              KInferRuntime
          ChatService + API adapter
             /             \
     JavaCPP / JNI       Cloud HTTP client
           |             OpenAI / Groq
     Triton C API
           |
   Metal or CUDA backend
           |
      Local checkpoint
```

The desktop app can launch the Ktor server as a separate JVM child. Triton is embedded inside that server process, not inside the desktop UI.

## Modules

| Module/path | Owns |
| --- | --- |
| `core` | Shared request/response contracts and connection hints |
| `runtime` | Inference lifecycle, backend selection, sessions, clients, metering, model configuration |
| `server` | Ktor HTTP routing, JSON serialization, and SSE/JSON-line transport |
| `app/shared` | Compose UI, HTTP chat client, and model-load UI state |
| `app/desktopApp` | Desktop entry point and server bootstrap |
| `app/webApp` | WebAssembly entry point |
| `kernels/triton-metal-backend` | Metal LLM engine, experimental image engine, shared tokenizer |
| `kernels/triton-cuda-backend` | LFM2 MoE CUDA engine and Triton CUDA adapter |
| `plugins/native-distribution` | Separate build/package tasks and generated-resource assembly |
| `native/dependencies.lock.json` | Pinned native inputs, ABI baselines, license evidence, release gates |
| `tools/native-tools` | Offline build, recursive closure packaging, relocation, audit, acquisition gates |
| `tools/dev-tools` | Developer CLI: native pipeline, Kover coverage gate, model-store e2e, API checks |

## Runtime domains

`runtime/src/` groups files into `chat`, `clients`, `config`, `lifecycle`, `metrics`, `models`, `openai`, and `triton`. These are source directories, not separate modules or Kotlin packages. Runtime types retain `org.gsio.kkt.runtime`.

- `KInferRuntime.start()` creates the process-scoped service and typed client; `close()` releases it.
- `ChatService` owns backend fallback, local-load progress, mutable settings, and bounded per-session chat history.
- `Client<Req, Res>` is the typed inference port. `Clients` provides remote/custom factories without requiring a runtime. Anthropic is a placeholder, not an implemented backend.
- `OpenAiCompatService` maps supported `/v1` shapes to runtime operations and stores response objects in memory.
- `NativeProvisioner` selects the host bundle, validates GPU/ABI and overrides, and verifies a locked, atomically promoted cache. `NativeRuntime` disables JavaCPP discovery and loads verified absolute paths before JNI callbacks.
- `TritonMetalService` owns native server handles and tensor requests. Despite its name, it uses the selected Metal or CUDA bundle.
- `Meter` observes completed inference. It does not authorize or reroute requests.

Local loading runs asynchronously through resolve, JNI loading, server/model initialization, and warmup stages. The HTTP server can respond while the model is loading. Check model readiness separately.
See [native distributions](native-distributions.md) for build-graph assembly, cache behavior, and blocked production-input gates.

## Boundaries and limitations

`config.pbtxt` selects `backend: "metal"` or `"cuda"` for each model. The runtime's legacy `triton-metal` preference and labels do not mean CUDA needs a separate service.

Chat Completions and Responses generation use the selected runtime backend/model. The request's `model` field does not switch the loaded chat checkpoint. Image requests pass an explicit inference model name. See [API limitations](api.md).

Current streaming transports split completed text into chunks; they are not native token-by-token inference streams.

`ModelStoreConfig` selects S3-compatible model storage and an explicit credential mode. On an explicit model load, `ModelProvisioner` materializes a verified, cached artifact from the store and Triton loads the materialized local files; there is no startup download or background sync.

Native code shares the server process. Failures, memory use, and access permissions are not isolated from the JVM. See [security](../SECURITY.md).
