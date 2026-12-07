# Benchmarks

Separate model loading, native inference, JNI round-trip time, and HTTP latency. They measure different call paths and should not be reported interchangeably.

## Metrics

| Metric | Meaning |
| --- | --- |
| `promptTokens`, `generatedTokens` | Backend token counts when available |
| `ttftMs` | Backend enqueue-to-first-token time, including queue wait, not first HTTP content chunk |
| `decode_ttft_ms` (raw libllama `METRICS`) | Admission-to-first-token time, excluding queue wait |
| `queue_ms` (raw libllama `METRICS`) | Time a request waited for a sequence slot and KV tokens |
| `totalMs` | Backend generation time |
| `inputTokensPerSec`, `outputTokensPerSec` | Backend throughput metrics |
| `jniRoundTripMs` | Runtime request/response round trip through JNI |
| `lastModelLoadMs` | Runtime local-load timing |

Raw backend metrics are available in the app chat response and `/health`'s latest metrics. `/v1` usage can use estimates when native token counts are unavailable. The text-chunking stream does not expose true native token arrival times.

## Measure the HTTP path

Start the server with explicit repository/model settings. Wait for model readiness, then run:

```bash
curl -fsS -o /dev/null \
  -w 'HTTP total seconds: %{time_total}\n' \
  http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France? Answer in one short sentence."}],"max_tokens":128,"temperature":0}'
curl -fsS http://localhost:8080/health
```

The curl duration includes HTTP and runtime work, not server startup. Record the actual reply in a separate correctness check; discarding it for timing is not accuracy validation.

## GX10 libllama harness

Run staged BF16 GGUF inference through the embedded JVM runtime and measure load time, prefill, decode, and JNI latency with the [GX10 benchmark runner](../kernels/triton-libllama-backend/bench/README.md). Its optional concurrency sweep measures overlapping requests at several `max_active_sequences` settings; see [concurrent libllama requests](backends/cuda.md#concurrent-libllama-requests) for the scheduler and its metrics.

## Native Metal harness

Build the target using the [Metal guide](backends/metal.md), then run:

```bash
./kernels/triton-metal-backend/build/triton_metal_bench \
  --repo "$HOME/k-infer-models" \
  --model-name chat-model \
  --backend-dir "$TRITON_HOME/backends" \
  --runs 3 \
  --decode-tokens 128
```

Use your actual model ID and initialize `TRITON_HOME`. The harness calls the Triton C API directly, bypassing Kotlin/JNI and HTTP. It covers short, medium, and long prompt cases, with a sanity/warmup call first.

The sanity call currently hardcodes a 32-token limit; `--decode-tokens` controls benchmark cases, not that sanity call. Reasoning checkpoints can exhaust the sanity budget.

`--model-dir` creates a temporary Metal model config for external weights. Do not use that generated Metal config for CUDA. The harness defaults to three runs; use more samples for a meaningful distribution.

CUDA's `lfm2_check` target compares logits and generated token IDs with a supplied reference JSON. It is a correctness diagnostic, not an end-to-end benchmark.

## Reporting methodology

Record the revision/working-tree state, host CPU/GPU/RAM, OS, CUDA/Metal stack, Triton and JavaCPP versions, checkpoint identity and quantization, prompt, output limit, temperature, actual token counts, and concurrency.

1. Measure fresh-process startup separately from warm generation, including dependency/build time if that is part of the claimed limit.
2. Record first-call behavior before warmup and repeated steady-state calls after warmup.
3. Test the longest expected prompts and output budgets, not only a short average case.
4. Report sample count and latency distribution, not only the best run.
5. Validate answers against an independent reference before making speed claims.

No reproducible cross-backend performance table is published here. Hardware/checkpoint-specific observations are not universal throughput guarantees.
