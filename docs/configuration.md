# Configuration

The server starts with `KInferConfig.fromEnv()`. Embedded callers can pass `KInferConfig` directly to `KInferRuntime.start()`. HTTP `/settings` changes selected runtime values in memory, not the environment or a persisted config file.

## Environment variables

| Variable | Default / meaning |
| --- | --- |
| `K_INFER_BACKEND` | `auto`; selects backend preference |
| `TRITON_MODEL_REPOSITORY` | Unset; normal server loading uses absolute `models` relative to the process working directory |
| `TRITON_MODEL_NAME` | Empty; native loader selects the alphabetically first directory containing `config.pbtxt` |
| `TRITON_HOME` | `$HOME/tritonserver` for runtime discovery and Metal build; CUDA CMake defaults to `/opt/tritonserver` |
| `TRITON_BACKEND_DIR` | Optional first candidate for native backend discovery; points to the parent of `metal/` or `cuda/` |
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

## Path discovery

Native backend directory candidates, in order:

1. `TRITON_BACKEND_DIR`, if set.
2. `$TRITON_HOME/backends` (or `$HOME/tritonserver/backends`).
3. `/opt/tritonserver/backends`.
4. Legacy JavaCPP-preset macOS build directories under `vendor/javacpp-presets/`.

The first candidate containing either `metal/libtriton_metal.so` or `cuda/libtriton_cuda.so` wins. An explicit path is a discovery candidate, not a fail-fast override; invalid candidates can fall through.

The standalone native loader tries an explicit model repository, `models`, and `../models`. The normal chat service passes its configured/normalized model root. Set an absolute repository path to avoid working-directory ambiguity.

## Live settings and precedence

```bash
curl -fsS http://localhost:8080/settings \
  -H 'Content-Type: application/json' \
  -d '{"preferredBackend":"local","modelRepositoryPath":"/absolute/path/to/models","modelName":"chat-model"}'
```

Replace the path and model name before running. Changes affect the whole server process and can trigger local unload/reload.

- Environment values initialize the server; explicit `KInferConfig` values initialize embedded use.
- Later `/settings` values override the existing in-memory state.
- Omitted/null fields retain existing state. Blank model names and paths do not clear them.
- Nonblank keys replace existing keys after trimming. `clearOpenAiKey`/`clearGroqKey` take precedence over replacement keys.
- Settings are lost on restart. `/health` reports key-presence booleans rather than key values.

## Generation defaults

Chat Completions use `max_tokens`, then `max_completion_tokens`, then 96. Responses use `max_output_tokens`, then 96. Both default to temperature 0.2.

The native adapters also accept `max_new_tokens`, `temperature`, `model_dir`, and `max_seq_len` parameters in `config.pbtxt`. Request tensors override native generation defaults. These parameters are not environment variables, and backend defaults do not override values the API already supplies.

See [models](models.md) for the tensor contract and [security](../SECURITY.md) for credential/deployment boundaries.
