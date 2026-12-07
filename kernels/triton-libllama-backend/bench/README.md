# GX10 LFM3 linking experiment

This benchmark runs LFM3-1.7B BF16 in the k-infer JVM through embedded Triton, libllama, and ggml CUDA. It exercises `TritonMetalService.generateWithMetrics` with a preconverted GGUF. The benchmark explicitly stages the model and selects the experimental backend. AIStor model selection and release bundle packaging are separate work.

## Run on a GX10

Use a CUDA toolkit with sm_121 support and its NVML development headers, CMake 3.25+, the nlohmann-json development package, and a JDK compatible with the k-infer server JAR. Put the JDK tools and nvcc on PATH or set CUDACXX for CMake. Supply a Triton SDK and the corresponding verified k-infer runtime directory containing manifest.json.

From the repository root, build the server JAR and run the benchmark with the paths for your installation.

```bash
bash scripts/package-server.sh
kernels/triton-libllama-backend/bench/run-jvm-bench.sh \
  "$TRITON_SDK" "$TRITON_RUNTIME_DIR" \
  build/dist/server/k-infer-server.jar "$LFM3_BF16_GGUF"
```

Use LiquidAI/LFM3-1.7B revision `1da06bec6a819da10b54c67e5c90972b46d81871`, converted with llama.cpp commit `a105b192467c08611c1a00aec4f322bb947275ee` and `convert_hf_to_gguf.py --outtype bf16`. The runner verifies the source archive and GGUF with SHA-256, builds the pinned shared library for the GX10, and compiles the Triton backend and Java harness. Set `BENCH_CACHE` to choose a persistent llama.cpp build directory and `BUILD_JOBS` to adjust build parallelism. The model repository and backend directory are private to each invocation.

## What the run checks

The harness submits a zero-token request and a request exceeding the context window, checks the Triton error code, then uses the same model instance for multi-turn recall. The chat history includes a literal ChatML marker and a prompt longer than one prefill batch. k-infer's chat renderer formats the conversation, and the benchmark caller appends the LFM3 non-thinking prefix.

For timing, each prompt length gets one warmup and five sequential greedy requests with a 128-token limit. Each request's sequence state is removed when it finishes. Prefill includes synchronized prompt evaluation. Decode throughput covers the steps after sampling the first token. `ttft_ms` starts at enqueue; `decode_ttft_ms` starts at admission. JNI round-trip time covers the completed reply. See [GX10 measurements](gx10-results.txt).

## Concurrency sweep

Set `BENCH_CAPACITIES="1 2 4 8 16 32"` to run `LibLlamaConcurrencyBench` once per capacity in a fresh JVM. Capacity 1 must run first to supply full-text baselines. Each run sets `max_active_sequences` and a sufficient bounded queue in a private model config, and submits `BENCH_REQUESTS` (default 64) overlapping greedy requests with a 128-token limit. It runs once with short prompts and once with near-limit prompts (385 filler sentences). Requests cycle through 16 secret words. A run fails if any reply lacks its own word or contains a foreign word.

Each run saves **complete** prompts, replies, and metrics under `BENCH_RESULTS` (default `./bench-results`, outside the temporary model repository). Higher capacities compare every entire reply against capacity 1 and report the first differing character and both lengths. Textual differences are reported separately from recall failures, since GPU batching can change greedy tie-breaking.

Set `BENCH_EXTRA_CHECKS=1` with the capacity list above for two additional checks:

- **Late join:** 12 arrivals spaced 200 ms apart, with output limits cycling from 16 to 512 tokens, at capacities 1 and 4. Native steady-clock admission, first-token, and completion timestamps prove overlap with mid-decode requests.
- **Soak:** 500 requests at capacity 8, up to 32 client calls outstanding, deterministic random client cancellations (seed `20261206`) and seven 100 ms client timeouts. Its queue holds all 500 requests, independently of the sweep's `BENCH_REQUESTS` queue limit. A cancelled client call stops waiting before Triton releases its native request, so more than 32 native requests can be outstanding; a smaller queue would turn those into queue-full rejections. A dedicated 16-prompt capacity-1 baseline covers all secret words even when `BENCH_REQUESTS` is smaller than 16. Native dispatcher counters check one final response and release per submission, no duplicate finals, and zero pending requests after a bounded drain. Successful replies compare in full against that baseline. An outer 180-second watchdog is always a failure, never an expected client timeout.

Runs report queue wait, enqueue-to-first-token TTFT, admission-to-first-token `decode_ttft_ms`, total and JNI latency (including p95 and worst case), aggregate throughput, and observed active sequences. Memory snapshots include process RSS/HWM and host `MemAvailable` before load, after warmup, after the run, and after service close. GB10 shares memory between CPU and GPU; host availability also reflects other processes. A single before/after memory delta cannot by itself rule out a small leak.

The GPU regression test starts its own production server module on loopback to preserve its in-process metering assertions. Set `GPU_CONCURRENCY_TEST_PORT=18080` (default 8080), plus the isolated `TRITON_MODEL_REPOSITORY`, `TRITON_MODEL_NAME`, `TRITON_BACKEND_DIR`, and `TRITON_RUNTIME_DIR`, then run `./kotlin test -m server --include-classes=org.gsio.kkt.server.GpuConcurrencyRegressionTest`. Do not run a separate instance on that port at the same time.

Native-free harness checks: run `bash kernels/triton-libllama-backend/bench/test-run-jvm-bench.sh` to exercise the real runner with mocked build/inference commands at sweep sizes 1, 12, 16, and 24. After extracting a server JAR's `BOOT-INF/lib`, compile both classes with `javac -cp 'BOOT-INF/lib/*' -d . kernels/triton-libllama-backend/bench/LibLlamaConcurrencyBench.java kernels/triton-libllama-backend/bench/LibLlamaConcurrencyBenchTest.java` from the repository root, then run `java -cp '.:BOOT-INF/lib/*' LibLlamaConcurrencyBenchTest`. These check orchestration and deadline accounting, not GPU inference.
