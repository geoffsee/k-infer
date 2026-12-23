# Configuration

The server starts with `KInferConfig.fromEnv()`. Embedded callers can pass `KInferConfig` directly to `KInferRuntime.start()`. HTTP `/settings` changes selected runtime values in memory, not the environment or a persisted config file.

## Desktop connection

Set `K_INFER_SERVER_URL` to an existing server URL such as `https://inference.example.org` in the environment or the checkout’s ignored `.env.secrets` file. The desktop app connects directly and never starts a local server in this mode. Settings changes and model selection affect the connected server. The environment takes precedence. Use `K_INFER_SERVER_URL= make run` to restore local startup for one run.

`make health` checks localhost independently of the desktop connection. Use `make health HEALTH=https://inference.example.org/health` to check a remote server.

## Request parameters

Use **Parameters** in the chat toolbar to show or hide the right sidebar. Changes apply to the next message and stay in effect until **Reset to defaults** or **New chat**. Closing the panel keeps the values. They do not change server settings.

The local chat defaults are 96 output tokens and temperature 0. Set a positive token limit for longer replies, choose a temperature from 0 to 2, or enter system instructions. The thinking switch affects local models that support the thinking template.

Older Triton servers accept custom options through Chat Completions. After the first customized request, the client uses that endpoint for the rest of the chat and includes up to six previous exchanges. These replies arrive as a single message without per-reply speed metrics. **Stop** stops waiting for the reply on the client. The server can keep generating and delay your next message. Start a new chat to return to the standard stream.

For older servers running other backends, only default settings are available. If the client cannot confirm parameter support, use **Check again** or **Reset to defaults** in the panel. Your draft stays in place.

## Client theme

Open **Theme** beside **Settings** in the chat toolbar to preview color swatches and select a palette. Changes apply immediately and stay local to the desktop user or browser. Choose **Studio** to restore the default. If local preferences are unavailable, the selection lasts for the current session.

## Environment variables

| Variable | Default / meaning |
| --- | --- |
| `K_INFER_BACKEND` | `auto`; selects backend preference |
| `TRITON_MODEL_REPOSITORY` | Unset; normal server loading uses absolute `models` relative to the process working directory |
| `TRITON_MODEL_NAME` | Empty; native loader selects the alphabetically first directory containing `config.pbtxt` |
| `TRITON_MODEL_VERSION` | Empty; selects a version of a model-store artifact for on-demand provisioning |
| `K_INFER_MODEL_CACHE` | Absolute model cache root override; see [model store](model-store.md) |
| `K_INFER_MODEL_IDLE_SECONDS` | Seconds before Triton unloads an idle model. Defaults to `300`. Set to `0` to disable idle unloading. |
| `TRITON_RUNTIME_DIR` | Explicit complete native bundle with `manifest.json`; overrides the runtime selected by `TRITON_HOME` |
| `TRITON_HOME` | Unset; explicit manifest-backed runtime and default `backends/`; CMake requires an explicit SDK input |
| `TRITON_BACKEND_DIR` | Explicit parent of `metal/` or `cuda/`; requires `TRITON_RUNTIME_DIR` or `TRITON_HOME` |
| `XDG_CACHE_HOME` | Linux native cache root; defaults to `~/.cache` |
| `OPENAI_API_KEY` | Unset; enables OpenAI when selected/available |
| `GROQ_API_KEY` | Unset; enables Groq when selected/available |
| `K_INFER_MODEL_STORE_CONFIG` | Optional explicit properties file; see [model store](model-store.md) |
| `XDG_CONFIG_HOME` | `$HOME/.config`; used to locate the default model-store file |
| `K_INFER_HOME` | Optional checkout location for desktop server bootstrap |

The HTTP host (`0.0.0.0`) and port (`8080`) are hardcoded in `server/src/Application.kt`; there is no server host/port environment setting.

## Backend preference

| Accepted values | Behavior |
| --- | --- |
| `auto`, empty, unset | Loaded local service, else OpenAI key, else Groq key, else echo |
| `local`, `metal`, `triton-metal` | Local Triton only; echo if unavailable |
| `openai` | OpenAI if a key is set; otherwise echo |
| `groq` | Groq if a key is set; otherwise echo |
| `echo` | Echo only |

Parsing trims whitespace and ignores case. Unknown values, including `cuda`, become `auto`. Use `local` for either GPU backend. The Triton model's `backend` field selects Metal versus CUDA. Current status labels may still say `triton-metal` on CUDA.

Auto selection is availability-based, not an automatic retry of a failed provider request. While a requested local model is loading, generation can fail with a loading message rather than falling back.

The runtime cloud models are currently fixed to `gpt-4o-mini` (OpenAI) and `llama-3.1-8b-instant` (Groq). Standalone `Clients.openAi()`/`Clients.groq()` factories accept a model argument.

## Native selection and model paths

Native runtime selection is `TRITON_RUNTIME_DIR`, then explicit `TRITON_HOME`, then the embedded platform bundle. Explicit paths fail closed; no system SDK or preset-build directories are searched. Runtime overrides must contain a verified manifest, JNI stack, core, dependencies, probe, and backend. A backend-only override requires an explicitly selected runtime. See [native distributions](native-distributions.md) for precedence, cache locations, integrity checks, and build variables.

The standalone native loader tries an explicit model repository, `models`, and `../models`. The normal chat service passes its configured/normalized model root. Set an absolute repository path to avoid working-directory ambiguity.

## Live settings and precedence

In chat **Settings**, change the server URL and choose **Connect** to check the new server without sending the previous server’s settings. Reopen **Settings** to choose an inference provider. **Server model (Triton)** runs on the connected server. Select its model from the chat toolbar. The server manages local repositories and [S3-compatible storage](model-store.md).

**API Token** supplies an OpenAI or Groq key to the connected server. Automatic recognizes `sk-` and `gsk_` prefixes. For other formats, choose the provider explicitly. Leave the field blank to preserve stored keys.

```bash
curl -fsS http://localhost:8080/settings \
  -H 'Content-Type: application/json' \
  -d '{"preferredBackend":"local","modelRepositoryPath":"/absolute/path/to/models","modelName":"chat-model"}'
```

Replace the path and model name before running. Changes affect the whole server process and can trigger local unload/reload.

- Environment values initialize the server; explicit `KInferConfig` values initialize embedded use.
- Later `/settings` values override the existing in-memory state.
- Omitted/null fields retain existing state. Blank model names and paths do not clear them.
- `modelVersion` selects a versioned model-store artifact (see [model store](model-store.md)); changing it reloads the local model from the materialized cache.
- Nonblank keys replace existing keys after trimming. `clearOpenAiKey`/`clearGroqKey` take precedence over replacement keys.
- Settings are lost on restart. `/health` reports key-presence booleans rather than key values.

## Generation defaults

Chat Completions use `max_tokens` or `max_completion_tokens`, in that order. Without either, libllama models that declare optional `MAX_TOKENS` use the space left in the sequence after tokenizing the prompt. The fallback for other models is 96. Responses use `max_output_tokens` with a default of 96. Both endpoints default to temperature 0.2.

The native adapters also accept `max_new_tokens`, `temperature`, `model_dir`, and `max_seq_len` parameters in `config.pbtxt`. Request tensors override native generation defaults. These parameters are not environment variables, and backend defaults do not override values the API already supplies.

See [models](models.md) for the tensor contract and [security](../SECURITY.md) for credential/deployment boundaries.
