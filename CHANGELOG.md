# Changelog

This history records project milestones, not Kotlin Toolchain versions. No application version tags are asserted here.

## Unreleased

- Add the `gateway-join` module, a Kotlin port of the `edge-inference` join client. The server starts it when `JOIN_TOKEN` is set in the environment or a gitignored `.env.join`, and also serves its OpenAI routes under `/ai/v1`.

- Discover models from paginated S3 bucket listings in the model picker and models API. Published artifacts support version selection, and raw snapshots appear for discovery.

### Added

- Tensor-unit attention for Metal prompt rows (`attn_flash_q8k32`): 8 query rows per threadgroup over 32-key matrix blocks, about twice as fast as the scalar path at long context with unchanged numerics. A native `triton_metal_attention_test` target compares both Metal attention kernels against a double-precision CPU reference across head dims 64/128/256 and contexts up to 8192 tokens. See [Metal backend](docs/backends/metal.md#attention-kernels).
- CUDA `KAttentionStream`: streaming online-softmax attention with no sequence-length scratch, 3.5-3.9x faster than the shared-memory `KAttention` past a few hundred tokens and able to run contexts where the old kernel could not launch. `attention_test` gates both kernels against a double-precision host reference at contexts up to 32768 and reports per-context timings. See [CUDA backend](docs/backends/cuda.md#attention-and-context-length).
- `sdcpp` backend: FLUX.2 image generation on CUDA through stable-diffusion.cpp, with `task=image` model repositories, a PNG `IMAGE` output and a `METRICS` JSON output. On GB10, FLUX.2-klein-4B at 1024×1024 in four steps takes 7.5 s. `sdcpp_check` runs the engine without a Triton server. See [image generation](docs/backends/cuda.md#image-generation-flux2-via-sdcpp).
- Qwen3-Reranker support through `POST /v1/rerank`, with a `task=rerank` `SCORE` output on the Metal (safetensors) and libllama (GGUF) backends. See [rerank](docs/api.md#rerank).
- Desktop menu bar / tray control plane: live server, model and gateway-join status, notifications, server start/stop/restart, gateway pause/resume/reconnect, close-to-tray and a single-instance lock.
- `GET /gateway/status` and a same-machine-only `POST /gateway/control` for the co-hosted gateway join client.
- Local `jpackage` Toolchain plugin and `./scripts/package-desktop.sh --app|--dmg` for a standalone macOS `k-infer.app` that bundles the server. When the server exits during startup, the app shows the reason from its output.

- Automatically unload idle Triton models after five minutes by default. Configure the interval with `K_INFER_MODEL_IDLE_SECONDS`.

- Chat Completions accepts `chat_template_kwargs.enable_thinking` for local ChatML models.
- Experimental in-process Triton libllama benchmark for LFM3-1.7B BF16 on GX10. See the [benchmark runner](kernels/triton-libllama-backend/bench/README.md).
- Continuous batching for the libllama backend: overlapping requests for the same GGUF model decode together, with configurable active sequences, a bounded FIFO queue, and a shared KV token budget. Defaults keep 4096 tokens per request. Non-batching backends still serialize generation. See [concurrent libllama requests](docs/backends/cuda.md#concurrent-libllama-requests).

- Local `code-quality` Toolchain plugin: pinned, checksum-verified ktlint and detekt wired into `./kotlin check`, plus `./kotlin do format`. The Python runner handles Kover with a 70% aggregate JVM line-coverage gate. No baseline or CI integration. See [code quality](docs/code-quality.md).
- Explicit model-store credential modes (`profile-file`, `environment`, `anonymous`) with no implicit `~/.aws`, provider-chain, or IMDS fallback.
- On-demand model provisioning from S3-compatible stores: explicit index and versioned manifests, streamed hash-verified downloads, atomic concurrency-safe caching, and offline reuse; remote models are served from the materialized local repository without startup downloads.
- Locked native build, recursive dependency packaging, relocation/signing, license/hash manifests, and Toolchain distribution assembly.
- Verified platform-specific runtime provisioning, driver-only GPU probes, private atomic caches, explicit JNI loading, and fresh-process integration checks.
- Server/desktop distribution selection with macOS, Linux GB10/sm_121, universal, and echo/cloud-only modes.

- Linux Arm64 JavaCPP runtime dependencies and local CUDA backend discovery.
- First-party CUDA engine for LFM2 MoE ModelOpt NVFP4 checkpoints.
- S3-compatible model-store configuration.
- Installation, architecture, configuration, API, model, backend, benchmark, and troubleshooting guides.
- Apache-2.0 license, contribution guidance, and security policy.

### Changed

- Metal attention no longer keeps a fixed 4096-entry threadgroup score buffer: a streaming online-softmax kernel replaces it, so `max_seq_len` is bounded by the checkpoint rather than a 4096-token ceiling. The previous kernel also had an unsynchronized score-buffer read that could shift outputs at long context; both current kernels match the CPU reference to about 1e-6 relative. An 8192-token context now loads (Qwen3-0.6B: 1.75 GiB of KV cache) and a 4317-token prompt prefills end to end on real weights.
- `triton_metal_bench` accepts `--long-prompt-tokens` to benchmark a context length of choice.
- The CUDA engine's `max_seq_len` follows the checkpoint instead of a fixed 8192-token cap. On GB10 with LFM2.5 NVFP4/BF16 the engine reproduces the reference tokenization and top-1 tokens, with greedy prefixes of 32/32 and 23/32 reference tokens, 42 tok/s decode and 239 ms TTFT.
- Replaced all repository Python tooling with Kotlin: `tools/native-tools` implements the native pipeline, which the `native-distribution` plugin now calls in-process, and the `tools/dev-tools` CLI (`./kotlin run -m dev-tools -- …`) provides the native commands, the Kover coverage gate, the model-store end-to-end check, and integration-test JSON checks. Python is no longer required.
- Refactored the chat runtime, server routes, desktop app, and shared Compose UI into smaller units for the quality checks without changing APIs used by the server. `ModelLoadGateScreen` now takes `GateActions`; the platform classes are `PlatformJvm`/`PlatformWasmJs`. The OpenAI model properties are camelCase, and their JSON field names are unchanged.
- Desktop registers one server shutdown hook per composition instead of adding one on every recomposition.

### Fixed

- The shared Metal/CUDA BPE tokenizer now keeps a leading punctuation character with the following word, such as `<Document`, for tokenizers that use the Qwen/Llama-3 pre-tokenizer pattern.
- Gateway join: retry WebSocket handshake timeouts, refuse redirect following outside `LOCAL_BASE`, normalize a `/join`-suffixed `GATEWAY_URL`, reject malformed upstream timeouts, avoid echoing CLI secrets, strip hop-by-hop headers, and isolate embedded join tests from `.env.join`.

- Route named local chat, embedding, and image requests to the requested model and version. Serve additional models from the local repository and verified model-store cache on demand through the same in-process Triton server.

- libllama chat completions use the remaining sequence context when the caller omits an output limit.
- Serving contract fixes found while validating GX10 models. All five predate the continuous-batching work. A request naming the reserved `echo` model now answers from the echo backend instead of the loaded local model. `finish_reason` reports `length` when a local backend stops at the requested token limit. Reported `completion_tokens` uses the backend's nested `inference.generated_tokens` counter and never exceeds the requested limit. `GET /v1/models` no longer lists model-store ids that loading refuses. A snapshot containing an unapplied adapter is refused with an actionable error instead of being served as its base model.
- CodeRabbit follow-up: preserve service and caller timeout identities, reuse generation leases across model switches, validate the leased model version, and retain native teardown ownership through interruption. Harden scheduler allocation failure handling and benchmark/test synchronization. Second review round: non-allocating cancellation and shutdown completion, a Run-scoped worker marker instead of a reusable thread ID, overflow-safe admission, post-sampling first-token timestamps, and inline close when retirement races loader shutdown.
- More than ten overlapping native requests no longer abort the JVM. Triton completions share one callback pair instead of allocating JavaCPP callbacks per request, and timeouts and cancellations now cancel the native request.
- `.env.secrets` values consisting of a single quote character no longer crash the desktop launcher.
- The native integration check appends the complete backend library path instead of its path components.

- Removed native Maven classifier dependencies and implicit system/preset Triton discovery. `TRITON_RUNTIME_DIR` and explicit manifest-backed home/backend overrides fail closed.
- Production native bundle gates remain blocked pending immutable inputs, compatible ABI baselines, redistribution review, and clean-host acceptance.
- Fixed the stale shared greeting call so desktop/web compilation can be validated.

- Native backend sources live under `kernels/`.
- Runtime sources are grouped into domain subdirectories without changing package names.
- Server model tests preload Triton before creating the test application.

## 2026-11-30

- Extracted inference into a reusable runtime library with typed clients and metering.

## 2026-11-29

- Added OpenAI-compatible models, chat completions, responses, embeddings, and image endpoints.
- Routed image generation to the requested image model.
- Added model-load progress to desktop and web clients.
- Improved chat UX and support for keeping models outside the checkout.
- Added desktop inference-server bootstrap.

## 2026-11-28

- Initial public project release.

Dates and milestone descriptions above come from repository commit history. Unreleased entries describe the current working tree.
