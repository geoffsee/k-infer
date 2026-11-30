# k-infer

Kotlin Multiplatform chat demo with **local Apple Silicon inference** via a custom NVIDIA Triton Metal
backend, plus OpenAI/Groq cloud fallbacks and a plain echo mode.

Targets: Desktop (JVM), Web (Kotlin/Wasm), and a Ktor server.

## First 5 minutes

**Apple Silicon (local Metal)** — models live outside this repo:

```bash
export TRITON_MODEL_REPOSITORY=/path/to/your/triton-model-repo
export TRITON_MODEL_NAME=qwen3-1.7b   # subdir under that repo
./kotlin run -m desktopApp            # boots the server as a child process, then opens chat
```

What you should see:

| Mode                    | When                                        | What replies look like              |
| ----------------------- | ------------------------------------------- | ----------------------------------- |
| `triton-metal (<name>)` | Metal backend + Triton repo configured      | On-device model answers + tok/s HUD |
| `openai` / `groq`       | API key set, Metal unavailable or preferred | Cloud model answers                 |
| `echo`                  | Nothing configured                          | `(echo) You said: …`                |

Confirm health anytime:

```bash
curl -s http://localhost:8080/health | python3 -m json.tool
```

**Web client**

```bash
./scripts/dev-web.sh               # starts server (if needed) then the Wasm app
```

**Server only**

```bash
./kotlin run -m server
```

### OpenAI-compatible API (`/v1`)

Base URL: `http://localhost:8080/v1` (no auth). Supported:

| Endpoint                      | Notes                                                                      |
| ----------------------------- | -------------------------------------------------------------------------- |
| `GET /v1/models`              | Local Triton models + capability (`chat` / `embed` / `image`)              |
| `POST /v1/chat/completions`   | JSON or SSE (`stream: true`)                                               |
| `POST /v1/responses`          | Non-stream + SSE; `GET /v1/responses/{id}` for chaining                    |
| `POST /v1/embeddings`         | Mean-pooled Metal hidden states (needs `EMBEDDING` output or `task=embed`) |
| `POST /v1/images/generations` | `b64_json` PNG from Metal diffusion (`task=image`)                         |

Realtime WebSocket is **not** supported.

```bash
curl -s http://localhost:8080/v1/models | python3 -m json.tool

curl -s http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"echo","messages":[{"role":"user","content":"hi"}]}'

curl -s http://localhost:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-1.7b","input":"hello"}'

curl -s http://localhost:8080/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a red cube","size":"256x256"}'
```

For embeddings on an existing chat checkpoint, add an `EMBEDDING` FP32 output to `config.pbtxt` (or `parameters { key: "task" value: { string_value: "embed" } }`). Image models need `parameters.task = "image"` and use the FLUX.2-klein Metal diffusion path.

### Requirements

- Apple Silicon + `~/tritonserver/backends/metal/libtriton_metal.so` for local Metal
- Optional: `OPENAI_API_KEY` / `GROQ_API_KEY` (env or `.env.secrets`) for cloud replies
- MLX safetensors models (e.g. from LM Studio) for on-device chat — not GGUF

### Pointing at models

Set a Triton model repository (parent of model dirs with `config.pbtxt`):

```bash
export TRITON_MODEL_REPOSITORY=/path/to/your/model-repo
export TRITON_MODEL_NAME=qwen3-1.7b
```

Or set **Model repository path** / **Model name** in the app Settings dialog (reloads Metal in-process).

### If something fails

| Symptom                          | Likely fix                                                               |
| -------------------------------- | ------------------------------------------------------------------------ |
| “Couldn't reach the chat server” | Run desktop app (auto-boots server) or `./kotlin run -m server`          |
| Echo replies only                | Configure a Triton repo + Metal `.so`, or set an API key in **Settings** |
| Slow first message               | Normal — Metal model load / first Triton init can take a bit             |
| Wrong process on :8080           | Stop the other listener; k-infer expects its own server                  |

## Product features

- **Status strip** — live backend mode, key presence, setup hints from `/health`
- **Streaming replies** — NDJSON `/chat/stream` with progressive tokens in the UI
- **Stop / New chat** — cancel in-flight generation; clear session memory
- **Perf HUD** — TTFT, tok/s, generated token count (Metal metrics)
- **Model switcher** — pick among models in the configured repository
- **Settings** — server URL, model repository path, preferred backend, API keys
- **Desktop bootstrap** — startup progress UI; spawns `./kotlin run -m server` if needed
- **Packaging** — `./scripts/package-desktop.sh` → `build/dist/desktop/k-infer`

## Layout

- [`app/desktopApp`](./app/desktopApp) — desktop chat client (bootstraps server)
- [`app/shared`](./app/shared) — Compose UI + HTTP client shared by desktop/web
- [`app/webApp`](./app/webApp) — Kotlin/Wasm chat client
- [`core`](./core) — shared API models and connection hints
- [`runtime`](./runtime) — `KInferRuntime` / `Client` / `Meter` library (Metal → OpenAI → Groq → echo)
- [`server`](./server) — thin Ktor app that boots [KInferRuntime](./runtime) and mounts `/v1`
- [`vendor/triton-metal-backend`](./vendor/triton-metal-backend) — Metal Triton backend (`libtriton_metal.so`)
- [`scripts/`](./scripts) — web dev bootstrap, desktop packaging

The `kotlin` / `kotlin.bat` wrappers self-bootstrap the [Kotlin Toolchain](https://kotlin-toolchain.org/dev/). Build with `./kotlin build`.

## Testing

```bash
./kotlin test
# or
./kotlin test -m server
```

Metal integration tests run only when `TRITON_MODEL_REPOSITORY` points at a ready model repo.

## Learn more

[Kotlin Multiplatform](https://www.jetbrains.com/help/kotlin-multiplatform-dev/get-started.html) ·
[Kotlin Toolchain](https://kotlin-toolchain.org/dev/) ·
[Compose Multiplatform](https://kotlinlang.org/compose-multiplatform/) ·
[Kotlin/Wasm](https://kotl.in/wasm/) ·
[Ktor](https://ktor.io/)
