# Kernel sourcing: upstream code we can extend with

A survey of public kernel implementations that fill the gaps in our first-party
engines (`kernels/triton-metal-backend`, `kernels/triton-cuda-backend`).

Every repository, path and line count below was verified against the live
repositories with the `gh` API on 2027-01-02; nothing here is from memory.

## Where we are

Metal engine (`kernels/triton-metal-backend/src/metal_llm_engine.mm`, 2114 lines,
16 kernels in one `R"MSL(...)MSL"` string compiled by `newLibraryWithSource`):

| Capability | Current state | Limit it creates |
| --- | --- | --- |
| Attention | `gqa_attention` (line 568), one threadgroup per (head, query), scores in `threadgroup float scores[4096]` | Context capped at 4096 (2048 default); dense S/P loop; no KV quantization |
| Prefill GEMM | `matmul_*_tm8`, tile M=8 | Prompt processing is matvec-shaped, `kPrefillChunkMax = 64` |
| Decode | `matvec_dense/q4/q8`, MLX group-64 4/8-bit only | No NVFP4/MXFP4/FP8 weights |
| Sampling | `argmax_f32` on GPU, everything else on the host: `sample_next` copies the whole vocab to the host every token (151,936 floats for Qwen3), hard-codes k=40 and a `1.1` repetition divisor | No top-p/min-p, no seed control, ~0.6 MB host copy per decode step |
| Sequence handling | One sequence per engine instance, dense KV, `max_seq_len` | No paged KV, no continuous batching (libllama has it, Metal does not) |
| MoE | none | No Qwen3-MoE / gpt-oss class models on Metal |

CUDA engine (`kernels/triton-cuda-backend/src/lfm2_moe_engine.cu`, 1113 lines,
LFM2 MoE only): `KFp4Gemv`, `KFp4GemvMoe`, `KBf16Gemv`, `KAttention`, `KRoute`,
`KSwiGlu`, `KShortConv` — all GEMV/row kernels, no MMA, no tensor-core GEMM,
no batched attention. Prefill runs at decode shape.

## 1. lithos-ai/lithos-metal — closest match, Apache-2.0

367 stars, pushed 2026-10-21, Apache-2.0, per-chip Metal kernels for M3/M4/M5
(`kernels/m3_pro`, `m4_max`, `m5_max_40c`, ...). Same problem shape as ours:
dense + hybrid-MoE decode/prefill with BF16 and NVFP4 weights, GPU-resident
sampling, speculative decoding. Kernels use `MetalPerformancePrimitives`
`matmul2d` for the MMA variants (macOS 26+).

| File | Size | What it buys us |
| --- | --- | --- |
| `kernels/common/sample.metal` | 348 lines | Histogram-based top-k / top-p / min-p with BF16-exact thresholds, counter-based Gumbel-max keyed by (seed, step, token, index) for bit-reproducible runs. Replaces our host `sample_next`. |
| `kernels/common/gqa_prefill.metal` | 118 lines | Tiled prefill attention with online softmax; no fixed 4096 threadgroup buffer. |
| `kernels/common/gqa_decode_mma.metal` | 240 lines | MPP-tensor-core decode attention with partial-merge partials (BF16, 16-query tile, KV-chunk partitioned). |
| `kernels/common/moe_route.metal`, `moe_gemm.metal`, `moe_combine.metal` | 66 / 133 / — | Full Metal MoE path: routing, grouped NVFP4 expert projection, combine. |
| `kernels/common/gemv_nvfp4_rows.metal` | 159 lines | E2M1 + E4M3 block-scale NVFP4 GEMV, matching the format our CUDA engine already consumes. |
| `kernels/common/spec_ops.metal` | 195 lines | Draft/verify bookkeeping for speculative decoding. |

Read first: `kernels/common/sample.metal` (self-contained, no runtime
dependencies) and `docs/design/apple-gpu.md`.

## 2. ml-explore/mlx — MIT (Apple), 29.7k stars

| Path | Size | Use |
| --- | --- | --- |
| `mlx/backend/metal/kernels/steel/attn/mma.h` + `steel/attn/kernels/steel_attention.metal` (+ `_nax`) | 756 + 61 lines | Tiled attention, shaped instantiations bq32/bk16-32/bd64-256, masks, `bfloat16_t`. `_nax` variants target the M5 neural accelerators. Portable `simdgroup` code, no MPP requirement. |
| `steel/gemm/kernels/steel_gemm_fused.metal`, `steel_gemm_masked.metal`, `steel_gemm_segmented.metal`, `steel_gemm_gather.metal` | 34-76 lines each, over `steel/gemm/gemm.h` | Prefill/decode GEMM instantiations with fused epilogues, masked tails, and grouped (MoE) gathers — replaces `matmul_*_tm8`. |
| `mlx/backend/metal/kernels/quantized.metal` | 261 lines | Affine 2/3/4/6/8-bit group quantization (superset of our Q4/Q8 group-64). |
| `mlx/backend/metal/kernels/fp_quantized.metal` | 273 lines | FP4/FP8 (`fp_gather_qmv`, `fp_gather_qvm`) with MXFP/NVFP scaling modes — the NVFP4/MXFP4 path for Metal weights. |
| `sort.metal`, `random.metal`, `logsumexp.metal` | — | Building blocks if we keep host-side sampling instead of porting lithos' sampler. |

## 3. ggml-org/llama.cpp — MIT, 141.6k stars

Kernels now live in `ggml/src/ggml-metal/kernels/`.

| Path | Size | Use |
| --- | --- | --- |
| `fa_f16.metal`, `fa_f32.metal`, `fa_f8_e4m3.metal`, `fa_q4_0.metal`, `fa_q5_*.metal`, `fa_q8_0.metal`, `fa_vec_*.metal`, `fa_common.metal` (704 lines), `fa_aux.metal` | 28 lines for a type wrapper, hundreds for `fa_common.metal` | `kernel_flash_attn_ext` templated over KV type + dequantizer, instantiated per head_dim (32..256). This is the direct source for **quantized KV cache** attention. |
| `dequantize.h` | — | Per-type dequantizers the FA variants call. |
| `mul_mv.metal` (3802 lines), `mul_mv_mma.metal` (776) | — | Matvec/matmul for every ggml type incl. k-quants (Q4_K/Q6_K), plus an MMA variant. Lets a Metal model read GGUF directly instead of going through libllama. |
| `softmax.metal` (293), `argsort.metal` (594) | — | Reference GPU softmax / top-k sort if we want llama.cpp-style sampling. |

## 4. flashinfer-ai/flashinfer — Apache-2.0, 7.2k stars

| Path | Use |
| --- | --- |
| `csrc/sampling.cu`, `include/flashinfer/sampling.cuh` | GPU top-k/top-p/min-p + renorm; the CUDA counterpart to `sample.metal`. |
| `csrc/batch_decode.cu`, `csrc/batch_attention.cu`, `csrc/batch_mla_*.cu` | Paged-KV batched decode/prefill — semantics reference for paged KV on our CUDA engine. |
| `csrc/alphamoe_nvfp4_sm100.cu`, `csrc/alphamoe_router/*` | NVFP4 MoE experts + fused router for Blackwell. |
| `benchmarks/bench_sm120_*.py` (many) | Confirms active sm120 tuning — GB10 (`sm_121`) runs in that family. Note `LICENSE.sm120-fp8-prefill.txt`: some sm120 files carry separate third-party terms. |

## 5. NVIDIA/cutlass — BSD-3, 10.9k stars

`include/cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp`,
`.../builders/sm120_blockscaled_mma_builder.inl`, `include/cute/arch/mma_sm120.hpp`.
Tensor-core NVFP4/FP8 GEMM for GB10. There is no `sm_121` path in CUTLASS; the
sm120 family covers our target. This is how the CUDA engine stops being
GEMV-only for prefill.

## 6. Lower priority / do not vendor

- `vllm-project/vllm` (Apache-2.0, 100k★) — `csrc/sampler.cu`, `csrc/cpu/sampling/*`
  (NEON/SVE top-k/top-p samplers, useful for the GB10 Grace CPU), plus
  `csrc/attention/`: best reference for paged-attention semantics and scheduling.
- `Dao-AILab/flash-attention` (BSD-3, 25.5k★) — FA2/FA3 tiling reference; CUDA/HIP only.
- `nunchux-ai/nunchaku` (Apache-2.0, 3.98k★) — `src/kernels/zgemm/*`, W4A4 SVDQuant
  for Blackwell; only relevant if we add that weight format.
- `philipturner/metal-flash-attention` (MIT, 618★, last push 2024-09) — superseded by MLX steel.
- `AnishKamatam/tiny-inference-engine` (0★, **no license**) — advertises paged
  attention + prefix-aware batching on Metal; unvetted and not licensable. Ideas only.
- `HazyResearch/ThunderKittens`, `tile-ai/tilelang` — DSLs, not MSL/CUDA C++ we can lift.

## Integration seams in our tree

1. `metal_llm_engine.mm` compiles one shader string at init. Upstream kernels are
   template/macro-heavy and depend on headers (`utils.h`, `mma.h`, `gemm.h`,
   `fa_common.metal`). Porting them into the raw string means flattening
   templates by hand. First step should be a CMake step that builds a `.metallib`
   from vendored `.metal` + headers and loads it with `newLibraryWithFile:`; the
   existing `LoadMetrics.metal_init_shader_ms` already measures that cost.
2. `kPrefillChunkMax = 64` and the `tm8` tiles are the prefill ceiling; `steel_gemm`
   tiles (32/64 rows) or `moe_gemm` replace them.
3. `sample_next` (line ~1695) is the whole host sampler; `sample.metal` drops in
   behind it with a `SampleParams` struct and removes the per-token logits copy.
4. `gqa_attention`'s `scores[4096]` must go before any context raise; the `fa_*`
   and `gqa_prefill` kernels are written against a logical KV length, not a
   threadgroup buffer.
5. Rerank/embedding parity tests already exist (`kernels/rerank/rerank_test.cc`,
   `rerank_live_test.cc`) — reuse them as the numerical gate for any attention swap.

## Suggested order

| Order | Port | Source | Why first |
| --- | --- | --- | --- |
| 1 | GPU sampler | lithos `sample.metal` | Smallest blast radius, no model changes, immediately fixes top-p/min-p and seeding, removes host logits copy |
| 2 | Tiled attention with KV quant | llama.cpp `fa_f16`/`fa_q8_0` + `dequantize.h` (MLX steel as fallback for M5 NAX) | Lifts the 4096 cap and halves KV traffic; unlocks 8k rerank prompts |
| 3 | Prefill GEMM | MLX `steel_gemm_fused` | Prompt-processing throughput for the Metal path |
| 4 | Metal MoE | lithos `moe_route`/`moe_gemm`/`moe_combine` or MLX `steel_gemm_gather` | New model families on Apple Silicon |
| 5 | CUDA prefill + paged KV | CUTLASS sm120 blockscaled + flashinfer `batch_decode` | The CUDA engine currently has no batched prefill at all |
| 6 | Continuous batching on Metal | ours (`kernels/triton-libllama-backend/scheduler.cc`), informed by vLLM | No drop-in OSS source; the scheduler is ours to port |

## What landed, and what was dropped

Both backends now use streaming online-softmax attention, and both gate on a
double-precision CPU reference rather than on eyeballing model output.

Metal (`kernels/triton-metal-backend`, gate: `triton_metal_attention_test`,
630 checks across head dims 64/128/256 and contexts 1-8192):

- `gqa_attention_tiled` — streaming online softmax, no sequence-length scratch.
  Replaced the fixed `scores[4096]` kernel, which also read its score buffer
  without a barrier and drifted from the reference by up to 2% at 4096 keys.
- `attn_flash_q8k32` — `simdgroup_float8x8` tensor-unit attention for prompt
  rows: 8 query rows per threadgroup, 32-key blocks per SIMD-group.
- `max_seq_len` is bounded by the checkpoint, not 4096. Verified end to end on
  Qwen3-0.6B-4bit: an 8192-token context loads (1.75 GiB KV cache) and a
  4317-token prompt prefills through Triton in 7.3 s on an M3 Max.

CUDA (`kernels/triton-cuda-backend`, gate: `attention_test`, 468 checks at
contexts up to 32768):

- `KAttentionStream` — same design, and it removes the dynamic shared-memory
  score buffer that capped the old `KAttention` at the 32 KiB shared-memory
  budget. The old kernel cannot even launch at 32768 tokens.
- `max_seq_len` is bounded by the checkpoint, not the former 8192 hard cap.
- End to end on GB10 with LFM2.5 NVFP4/BF16 (45.7 GiB, 260-405 s load):
  reference tokenization and matching top-1 tokens on both reference prompts,
  greedy prefixes of 32/32 and 23/32 tokens, 42 tok/s decode, 235-239 ms TTFT.
- A/B against the legacy kernel through `lfm2_check` with the same reference:
  identical prefixes (32/32, 23/32), identical top-10 overlap (8, 10), top-1
  match, and logit deltas equal to within 2e-6 (1.1146927 vs 1.1146908, and
  0.5480079650878906 on both runs). The swap is numerically neutral; the gains
  are long-context speed and the removed shared-memory ceiling, not short
  prompts, where decode is weighted-GEMV bound at the same 42 tok/s.

Measured, then dropped:

- GPU sampler port: the host sampler costs **0.125 ms/token** at a 151,936-token
  vocab, so it is not on the critical path. Sampling quality (fixed k=40, no
  top-p/min-p) is a separate, cheaper fix.
- 32-query-row tiling of the Metal tensor-unit kernel: within 1% of the 8-row
  version, which shows the long-context limit was dependency latency, not KV
  bandwidth.
- A separate 8-key tensor-unit kernel: superseded by the 32-key block version.

Metal, one attention pass, 32 heads, head_dim 128, M3 Max:

| context | streaming | tensor-unit | speedup |
| --- | --- | --- | --- |
| 512 | 6.3 ms | 3.7 ms | 1.7x |
| 2048 | 104 ms | 48.7 ms | 2.1x |
| 4096 | 405 ms | 194 ms | 2.1x |
| 8192 | 1637 ms | 783 ms | 2.1x |

Same test on an M4 Max (40-core, 128 GB), where the gap is wider:

| context | streaming | tensor-unit | speedup |
| --- | --- | --- | --- |
| 512 | 9.0 ms | 4.3 ms | 2.1x |
| 2048 | 144 ms | 51.6 ms | 2.8x |
| 4096 | 577 ms | 202 ms | 2.9x |
| 8192 | 2328 ms | 814 ms | 2.9x |

CUDA, one attention pass, 32 heads, GB10 (sm_121):

| context | streaming | legacy | speedup |
| --- | --- | --- | --- |
| 512 | 0.75 ms | 2.69 ms | 3.6x |
| 2048 | 12.5 ms | 43.2 ms | 3.5x |
| 8192 | 205 ms | 807 ms | 3.9x |
| 32768 | 3355 ms | launch fails (shared-memory cap) | - |

Still open, in order: prefill GEMM (the Metal tensor-unit kernel is at
~700 GFLOP/s of a ~13 TFLOP/s fp32 matrix ceiling, held back by per-block
softmax serialization), Metal MoE, CUDA tensor cores, and continuous batching.

Image generation did not need new kernels. FLUX.2 runs through
stable-diffusion.cpp (MIT, ggml) behind the new `sdcpp` backend, which supplies
the convs, group norms and VAE decode we do not have. That is the same pattern as
the libllama backend: adopt a maintained ggml engine rather than reimplement one.
On GB10, FLUX.2-klein-4B generates 1024x1024 in four steps in 7.5 s.

## Machine notes

- The M4 Max box's CommandLineTools ship SDK 27.0 whose `.tbd` stubs the bundled
  linker cannot parse (`unknown architecture arm64e.x1-macos`); builds there need
  `-isysroot /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk`. It also
  has no `xcrun metal`, which only affects offline Metal builds; the engine
  compiles its MSL at runtime.
- The GX10 loads the 45 GiB LFM2.5 checkpoint in about 7 minutes, so budget for
  that before running end-to-end checks there.

## Constraints and risks

- MPP `matmul2d` (lithos MMA variants, MLX `_nax`) needs macOS 26+; keep the
  `simdgroup`/`simd_sum` path for the 14.0 deployment target gate.
- Licenses to carry into `build/native` notices: Apache-2.0 (lithos, flashinfer,
  vllm, nunchaku), MIT (MLX, llama.cpp, metal-flash-attention), BSD-3 (CUTLASS,
  flash-attention). flashinfer's `LICENSE.sm120-fp8-prefill.txt` scopes a subset.
- Kernel swaps change numerics: gate on rerank `SCORE` parity against the current
  engine and embedding cosine ≥ 0.9999 before benchmarking.
