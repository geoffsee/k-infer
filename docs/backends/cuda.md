# CUDA backend

The CUDA backend is a first-party LFM2 MoE engine loaded by embedded Triton. It is not a wrapper around TensorRT-LLM, vLLM, or a separate Triton server.

## Development target and prerequisites

The development target is Linux Arm64 on GB10 (`sm_121`), using CUDA 13.0 and Triton core 2.71.0.

- NVIDIA GPU/driver and a CUDA toolkit supporting the target architecture.
- CMake 3.25+, C/C++ toolchain, and nlohmann-json CMake package.
- Native Triton headers and `lib/libtritonserver.so`, normally under `/opt/tritonserver`.
- Matching JavaCPP Linux Arm64 JNI and JVM artifacts; see [installation](../installation.md). Native classifiers are packaging inputs, not runtime dependencies.

Check the local GPU/toolkit:

```bash
nvidia-smi
nvcc --version
```

These checks do not prove model or backend compatibility.

## Build

After provisioning dependencies:

```bash
export TRITON_HOME=/opt/tritonserver
cmake -S kernels/triton-cuda-backend -B kernels/triton-cuda-backend/build \
  -DTRITON_HOME="$TRITON_HOME" \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/native/cuda-stage" \
  -DCMAKE_CUDA_ARCHITECTURES=121
cmake --build kernels/triton-cuda-backend/build --parallel
cmake --install kernels/triton-cuda-backend/build
```

Installation writes only into the local staging prefix, not the SDK. No administrator install is needed.

The stage contains `backends/cuda/libtriton_cuda.so` and the driver-only `bin/k-infer-probe`. Use the [locked pipeline](../native-distributions.md) to add JNI, the dependency closure, and licenses; this stage alone is not a runtime bundle. The build also produces `lfm2_check`, a reference-comparison diagnostic, and `attention_test`, which builds from `src/attention_kernels.cuh` alone and needs neither the Triton SDK nor model weights. CUDA shares the BPE tokenizer source from the neighboring Metal backend directory; keep both source trees.

## Attention and context length

Prompt and decode rows both run `KAttentionStream`, a streaming online-softmax kernel: four warps split the key range and merge their (max, sum, output) partials, so no scratch buffer scales with the sequence. The previous `KAttention` kept one float per key in dynamic shared memory, which capped the context at the 32 KiB shared-memory budget and cannot launch near 32768 tokens; it stays in `attention_kernels.cuh` for A/B comparison only.

`max_seq_len` therefore follows the checkpoint's position limit. KV memory grows linearly at `2 * num_hidden_layers * max_seq_len * num_key_value_heads * head_dim * 4` bytes, and the engine still runs one request at a time.

Check the kernels against a double-precision host reference:

```bash
cmake --build kernels/triton-cuda-backend/build --target attention_test
kernels/triton-cuda-backend/build/attention_test
```

It reports per-context timings for both kernels and exits non-zero on a parity failure.

CMake accepts only architecture 121 for this variant. Runtime probes reject missing/incompatible drivers and non-sm_121 devices before full extraction.

## Image generation (FLUX.2 via sdcpp)

The `sdcpp` backend serves `task=image` through [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (MIT, ggml). It is a separate backend from `cuda` and does not use the LFM2 engine.

Build it next to the CUDA backend. stable-diffusion.cpp has to be built with position-independent code, because its archives are linked into a shared library:

```bash
cmake -S /path/to/stable-diffusion.cpp -B /path/to/stable-diffusion.cpp/build \
  -DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON
cmake --build /path/to/stable-diffusion.cpp/build --parallel

cmake -S kernels/triton-cuda-backend -B build/native/cuda \
  -DTRITON_HOME=<verified SDK> \
  -DK_INFER_SDCPP=ON -DSD_CPP_ROOT=/path/to/stable-diffusion.cpp
```

Without `-DCMAKE_POSITION_INDEPENDENT_CODE=ON` the link fails with `relocation R_AARCH64_ADR_PREL_PG_HI21 ... can not be used when making a shared object`. If the PIC build lives somewhere other than `$SD_CPP_ROOT/build`, pass `-DSD_CPP_BUILD_DIR=<that directory>`.

`SD_CPP_ROOT` alone also builds `sdcpp_check`, the engine-level check binary, on hosts without a Triton SDK:

```bash
cmake -S kernels/triton-sdcpp-backend -B build/sdcpp -DSD_CPP_ROOT=/path/to/stable-diffusion.cpp
cmake --build build/sdcpp --parallel
build/sdcpp/sdcpp_check flux-2-klein-4b-Q8_0.gguf flux2-vae.safetensors Qwen3-4B-Q8_0.gguf "a lovely cat" 1024 1024 4 0 out.png
```

The model repository declares the three components, or omits them and lets the backend match `diffusion`/`vae`/`llm`-named files in the version directory. See [the example config](../kernels/triton-sdcpp-backend/examples/flux2-klein-4b/config.pbtxt).

Triton contract: `PROMPT`, optional `NEGATIVE_PROMPT`, `WIDTH`, `HEIGHT`, `STEPS`, `SEED` (INT64), optional `CFG_SCALE`; outputs `IMAGE` (PNG bytes) and `METRICS` (JSON). Only one instance is supported — the engine holds a single context and serialises generation.

Measured on GB10 (sm_121) with FLUX.2-klein-4B Q8_0, Qwen3-4B Q8_0 and the FLUX.2 VAE: 1024×1024 in four steps takes 7.5–7.7 s end to end, about 1.3 steps/s, with 8.4 GiB of weights resident.

Two traps worth knowing: `ggml-cuda.cu` includes `<nvml.h>` unconditionally, so a host needs `libnvidia-ml-dev` even though only the NVML runtime ships with the driver; and image tensors come back as U8 `[C,W,H]` with the *first* axis contiguous, so treating them as planar channels produces a rainbow stripe pattern rather than an obvious error.

### Running it under a Triton server

With `libtriton_sdcpp.so` in `<backend-directory>/sdcpp/` and a model repository that has `flux2-klein-4b/config.pbtxt` plus a `1/` version directory, the server logs `Initialized custom Triton backend: sdcpp` and `sdcpp backend loaded model 'flux2-klein-4b' v1 (Flux.2 klein) on GPU: CUDA0`. A verified round trip on GB10 with Triton 2.76 took 7.6 s for 1024×1024 at four steps — the same 2,284,130-byte PNG the engine produces directly.

The upstream arm64 release tarballs need two host packages that Ubuntu 24.04 does not have at the required versions:

- `libdcgm.so.4` — install `datacenter-gpu-manager-4-cuda13`; the default `datacenter-gpu-manager` package ships soname 3 and the server fails with `libdcgm.so.4: cannot open shared object file`.
- `OPENSSL_3.4.0` — `libtritonserver.so` from the newer releases is built against OpenSSL 3.4 while the distro provides 3.0.13, so it fails with `version 'OPENSSL_3.4.0' not found`. Build OpenSSL 3.4 into a private prefix and put it first on `LD_LIBRARY_PATH` rather than replacing the system library.

HTTP clients should send `PROMPT` as a plain JSON string: Triton hands BYTES input to the backend verbatim, so a base64-encoded prompt reaches the model encoded and FLUX renders the base64 text as glyphs. `IMAGE` comes back as a JSON-escaped string rather than base64, using octal escapes that strict JSON parsers reject; the in-process C API client is unaffected because it reads the tensor bytes directly.

## Models and startup

Only compatible `model_type: "lfm2_moe"` BF16 or ModelOpt NVFP4 checkpoints are supported. See [models](../models.md) for layout and geometry restrictions.

Use the shared chat tensor contract with `backend: "cuda"` in `config.pbtxt`:
Embed a complete Linux bundle or select one with `TRITON_RUNTIME_DIR`; `/opt/tritonserver` is not searched implicitly.

```bash
TRITON_MODEL_REPOSITORY="$HOME/k-infer-models" \
TRITON_MODEL_NAME=chat-model \
K_INFER_BACKEND=local \
./kotlin run -m server
```

Use the actual model ID. `K_INFER_BACKEND=cuda` is not an accepted preference; `local` selects the embedded path and `config.pbtxt` selects CUDA.

No Kotlin/JNI transport change is needed when switching between installed Metal and CUDA models. Legacy class names and health labels may still say Metal on Linux.

The first-party CUDA engine supports LFM2 MoE chat and embeddings. GGUF chat, embedding, and rerank tasks use the separately configured `libllama` backend. Image tasks return unsupported. For reasoning checkpoints, allow enough output tokens to reach the visible answer.

See [benchmarks](../benchmarks.md) and [troubleshooting](../troubleshooting.md).

## LFM3 GGUF chat

A Linux CUDA bundle can include the in-process `libllama` backend alongside `cuda`. Add the llama and ggml headers and `lib/libllama.so.1` to the verified SDK and pin the runtime libraries in the native dependency lock. A lock containing `lib/libllama.so.1` enables the backend during compilation and packaging. The packager verifies and relocates the shared libraries with the rest of the dependency closure.

Publish a k-infer model artifact with `backend: "libllama"` in its Triton configuration and a GGUF at `1/model.gguf`. A chat completion naming the published model resolves and caches the artifact through the model store. The GX10 has been tested with LFM3-1.7B BF16.

## Qwen3-Embedding-0.6B GGUF

The in-process `libllama` backend also supports last-token embeddings from GGUF models. Convert the public `Qwen/Qwen3-Embedding-0.6B` checkpoint to F16 with the pinned llama.cpp `convert_hf_to_gguf.py`, then place `model.gguf` in `qwen3-embedding-0.6b/1/`. The sample Triton config is [`kernels/triton-libllama-backend/examples/qwen3-embedding-0.6b/config.pbtxt`](../../kernels/triton-libllama-backend/examples/qwen3-embedding-0.6b/config.pbtxt); adjust the model name and context limits to match the files and deployment.

Put the model in the configured Triton repository or publish it to the model store. Send `"model":"qwen3-embedding-0.6b"` to `POST /v1/embeddings`. The request loads the named model as needed and returns 1024-dimensional, L2-normalized vectors.

Inputs are tokenized as provided. For retrieval queries, prepend the Qwen3 query instruction exactly, followed by a newline and `Query:`; documents use no prefix:

```text
Instruct: Given a web search query, retrieve relevant passages that answer the query
Query:
```

Pass the text after this prefix as part of the same input string. The backend uses the GGUF tokenizer's special-token settings, including its configured EOS token; do not add BOS/EOS tokens or wrap the text in a chat template. See the sample config for the `PROMPT`/`EMBEDDING` tensor contract and `task=embed` setting. Inputs longer than the configured context are rejected by Triton as invalid arguments; the current HTTP adapter wraps native inference failures in HTTP 501 (`embeddings_unavailable`).

A model can declare both chat and embedding outputs, but each Triton request must select one path: `EMBEDDING`, or `REPLY` and/or `METRICS`. Selecting `EMBEDDING` together with either chat output returns `INVALID_ARG`, not a partial successful response. On dual-output models, explicitly select outputs; omitting the output selection requests all declared outputs and is therefore rejected.

To run the native output-contract regression, configure the backend build with `-DLIBLLAMA_BUILD_OUTPUT_TEST=ON`, build it, and run `libllama_output_test MODEL_REPO BACKEND_DIR DUAL_MODEL_NAME`. Supply a GGUF chat-capable model whose config declares `REPLY`, `METRICS`, and `EMBEDDING`, a `PROMPT` input, and an optional `MAX_TOKENS` input. The test uses embedded Triton (no listening port), checks mixed-output rejection and separate inference paths, and verifies one final response and request release per case.

## Qwen3-Reranker-4B GGUF

The first-party CUDA engine does not run Qwen3, so Qwen3-Reranker on Linux uses the `libllama` backend. Convert `Qwen/Qwen3-Reranker-4B` with the pinned llama.cpp `convert_hf_to_gguf.py`. The converter recognizes the reranker from its `README.md` or a directory name containing `qwen3-reranker`, so keep one of those. It writes `cls.output.weight` from the `yes` and `no` rows of the output head, sets `pooling_type=RANK`, and labels the classes `["yes", "no"]`.

```bash
python convert_hf_to_gguf.py Qwen3-Reranker-4B --outtype f16 --outfile qwen3-reranker-4b/1/model.gguf
```

Use the sample config [`kernels/triton-libllama-backend/examples/qwen3-reranker-4b/config.pbtxt`](../../kernels/triton-libllama-backend/examples/qwen3-reranker-4b/config.pbtxt), which declares `task=rerank`, a `PROMPT` input, and an FP32 `SCORE` output. Loading fails when the GGUF is not Qwen3 or lacks the RANK pooling type, the `cls.output.weight` head, or the `yes`/`no` labels. Community GGUFs converted as plain chat models fail this check.

The backend creates a separate context with embeddings enabled and `LLAMA_POOLING_TYPE_RANK`. llama.cpp softmaxes the two-class Qwen3 head, and `SCORE` is the first class, `p(yes)`, without normalization. `max_sequence_tokens` sets the rerank context, and `batch_tokens` sets the prefill chunk size. Requests for one rerank model run one at a time.

k-infer formats the prompt itself, so custom `instruct` values work; the template stored in the GGUF is not used. Prompts longer than `max_sequence_tokens` lose only the end of the document. `SCORE` cannot be combined with `EMBEDDING`, `REPLY`, or `METRICS`. Embedding models keep their last-token pooling and L2 normalization.

The shared [rerank tests](metal.md#qwen3-reranker) also run against the libllama backend.

## Concurrent libllama requests

The libllama backend schedules overlapping chat requests itself. A single worker thread owns the llama context and decodes every active request together, one token per request per step (continuous batching). Each request has its own sequence ID, sampler, and positions. A request that arrives while others are decoding joins at the next step if a slot and enough tokens are free. Batching applies only to `backend: "libllama"`. The first-party `cuda` engine and other backends still run one request at a time.

Set these optional parameters in the model's `config.pbtxt`, as `string_value` integers:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `max_active_sequences` | `8` | Requests decoded together (`n_seq_max`), 1 to 256 |
| `max_queued_requests` | `32` | Requests waiting for admission; `0` disables the queue |
| `max_queued_mib` | `64` | Cap on memory held by queued, tokenized prompts |
| `max_sequence_tokens` | `4096` | Positive per-request limit on prompt plus `MAX_TOKENS`, no larger than `context_tokens` |
| `context_tokens` | `max_sequence_tokens × max_active_sequences` | Total tokens in the shared KV pool (`n_ctx`) |
| `batch_tokens` | `512` | Tokens per decode step, shared by decode and chunked prefill; at least `max_active_sequences` |

```protobuf
parameters { key: "max_active_sequences" value: { string_value: "8" } }
```

The backend rejects impossible settings at load time. It also checks that the llama context it gets reports the configured `n_ctx`, per-sequence context, `n_seq_max`, and batch size, and fails the load if any value is smaller.

### Admission and reservation

All active requests share one KV pool (`kv_unified`). Admission reserves the tokenized prompt plus the output budget. An explicit `MAX_TOKENS` supplies that budget. When the optional tensor is omitted, the budget is the configured sequence capacity minus the prompt length, so the request reserves a full sequence. Chat Completions forwards omitted limits for libllama models with this optional input. The Responses API and `TritonMetalService.generate` retain their existing defaults.

A request is admitted when a sequence slot is free and the unreserved pool covers its reservation. Admission is strictly FIFO. A request waiting for free tokens is never passed by later, smaller ones. Tokens return to the pool when a request finishes, fails, or is cancelled.

At the defaults the pool is exactly 8 × 4096 = 32768 tokens, and no request can reserve more than 4096. The pool therefore behaves like eight fixed 4096-token slots, and every single request keeps the 4096-token capacity it had before batching. Setting `context_tokens` below `max_sequence_tokens × max_active_sequences` lets more short requests run at once than the pool could hold at full length. Long requests then wait for tokens instead of slots.

Requests over `max_sequence_tokens` fail with the existing invalid-argument error. When the queue is full, a new request fails immediately with Triton `UNAVAILABLE` ("Server is at capacity"). Queue time counts against the runtime's existing 180-second generation timeout. A timed-out or cancelled caller cancels its Triton request, which frees its slot or queue entry.

### Leases, switching, and shutdown

The runtime gives libllama models shared generation leases, so several HTTP requests for the same model run at the same time. For other backends, a request selecting a model from the local store holds the selection lock until generation finishes, so those requests run one at a time. Requests that name no model skip that lock. Model selection and loading stay serialized. Switching models or backends does not stop requests already generating: the old service closes on the loader thread only after its leases are released, without blocking the settings caller. Generation reuses its existing lease even when closing has begun. Responses and usage metering name the model that generated them, and an explicitly requested version is checked against that same service. If the native model unloads with work outstanding, every queued and active request receives exactly one `UNAVAILABLE` response ("The model is unloading").

### Metrics

`METRICS` reports `ttft_ms` from enqueue to the first sampled token, preserving its original meaning. `decode_ttft_ms` runs from admission to the first sampled token, and `queue_ms` runs from enqueue to admission, so `ttft_ms = queue_ms + decode_ttft_ms`. The `scheduler` object includes `reserved_tokens`, `peak_active_sequences`, `admission_order`, and the effective capacity settings. Its `enqueue_at_ms`, `admission_at_ms`, `first_token_at_ms`, and `completion_at_ms` are native steady-clock timestamps, comparable within a process only, not wall-clock dates. `prefill_gpu_ms` runs from the first prompt batch to the first sampled token and includes decode steps shared with other requests. `total_ms` runs from enqueue to the final token. Responses are not streamed, so a client sees its first content only when the whole reply arrives, after `total_ms`.

### GX10 capacity sweep

Fresh JVM processes on GX10 (GB10, LFM3-1.7B BF16, pinned llama.cpp `a105b19`), 64 requests per case, `MAX_TOKENS=128`, queue capacity 64, and a 4096-token per-sequence limit. The shared pool was `4096 × max_active_sequences`; the prefill budget was 512. These are aggregate generated tokens per wall-clock second, including queueing and prefill, not isolated decode throughput.

| Active capacity | Short tok/s | Near-limit tok/s | Short internal TTFT p50 | Near-limit internal TTFT p50 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 68.5 | 59.0 | 4.7 ms | 261 ms |
| 2 | 122.6 | 95.0 | 21 ms | 543 ms |
| 4 | 233.5 | 132.9 | 23 ms | 1.3 s |
| 8 | 424.8 | 175.2 | 52 ms | 2.6 s |
| 16 | 703.8 | 189.4 | 136 ms | 6.2 s |
| 32 | 1090.0 | 213.2 | 182 ms | 11.6 s |

All sweep requests completed without failures. Capacity 8 is the default compromise: near-limit throughput gains diminish beyond it while internal TTFT continues to rise. Short prompts can benefit from higher capacities. Internal TTFT excludes queue wait and is not client-visible first-response latency; these non-streaming endpoints return content only at completion.
