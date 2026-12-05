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

For timing, each prompt length gets one warmup and five sequential greedy requests with a 128-token limit. The backend clears context between requests. Prefill includes synchronized prompt evaluation. Decode throughput covers the steps after sampling the first token. First-token time is measured inside the backend, and JNI round-trip time covers the completed reply. See [GX10 measurements](gx10-results.txt).
