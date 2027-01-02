# Models

Checkpoint compatibility depends on architecture, tensor layout, and quantization format, not just a model name or `.safetensors` extension.

## Compatibility

| Backend | Implemented path | Checkpoint constraints |
| --- | --- | --- |
| Metal | Llama-style dense decoder, dense Qwen3 | Expected Hugging Face-style tensors; BF16/F16 or MLX packed 4/8-bit weights, group size 64 |
| Metal | Local hidden-state embeddings | Requires the supported LLM engine and an `EMBEDDING` output |
| Metal | Qwen3-Reranker scoring | Original dense Qwen3-Reranker safetensors with `task=rerank` and a `SCORE` output |
| libllama | Qwen3-Reranker scoring | GGUF converted by the pinned llama.cpp converter with its `yes`/`no` classifier head |
| Metal | Experimental image task | Procedural Metal image path with FLUX.2-klein labeling; not full validated checkpoint execution |
| CUDA | `lfm2_moe` chat and embeddings | BF16 or ModelOpt NVFP4 layout; supported hybrid short-convolution/GQA/MoE geometry |
| sdcpp | FLUX.2 image generation | stable-diffusion.cpp conversion of FLUX.2-klein/klein-base (GGUF or safetensors), its Qwen3-4B/8B text encoder, and the FLUX.2 VAE |

CUDA currently requires head dimension 64, convolution kernel size 3, and no convolution bias. The code is not a general CUDA engine for arbitrary Llama, Qwen, GGUF, AWQ, GPTQ, or every FP4 layout.

Metal's dense Qwen3 path does not imply Qwen3 MoE support. A compatible code path is not evidence that every checkpoint variant has been tested. No blanket “tested with” model-size claim is made here.

## Repository layout

Keep weights outside the checkout:

```text
~/k-infer-models/
└── chat-model/
    ├── config.pbtxt
    └── 1/
        ├── config.json
        ├── tokenizer.json
        ├── model.safetensors
        └── tokenizer_config.json      (when required by the checkpoint)
```

Sharded checkpoints use their original `.safetensors` shards and index instead of a single file. Preserve the checkpoint's configuration and tokenizer files. The Triton directory name, configured `name`, and `TRITON_MODEL_NAME` should agree.

The adapters support a `model_dir` parameter to load weights from another directory. Runtime inventory and weight-presence checks still scan the repository's `1/` directory, so progress/availability hints may not reflect external weights.

## Chat config

Save this as `chat-model/config.pbtxt` after preparing the checkpoint:

```protobuf
name: "chat-model"
backend: "metal"
max_batch_size: 0
input [
  { name: "PROMPT", data_type: TYPE_STRING, dims: [ 1 ] },
  { name: "MAX_TOKENS", data_type: TYPE_INT32, dims: [ 1 ], optional: true },
  { name: "TEMPERATURE", data_type: TYPE_FP32, dims: [ 1 ], optional: true }
]
output [
  { name: "REPLY", data_type: TYPE_STRING, dims: [ 1 ] },
  { name: "METRICS", data_type: TYPE_STRING, dims: [ 1 ] }
]
instance_group [ { count: 1, kind: KIND_CPU } ]
parameters { key: "task" value: { string_value: "chat" } }
parameters { key: "max_new_tokens" value: { string_value: "128" } }
parameters { key: "temperature" value: { string_value: "0.0" } }
```

For CUDA, change `backend` to `"cuda"` and supply a compatible LFM2 MoE checkpoint. GGUF models use `backend: "libllama"`, which accepts [concurrency parameters](backends/cuda.md#concurrent-libllama-requests). `KIND_CPU` refers to Triton's custom-backend instance scheduling; the engine manages GPU execution internally.

Triton `TYPE_STRING` maps to the runtime's BYTES tensor encoding. Scalar control tensors have shape `[1]`. Backend metrics are returned as a JSON string in `METRICS`.

## Other tasks

The `task` parameter controls capability discovery: `embed`/`embedding`/`embeddings` map to `embed`; `rerank`/`reranker`/`reranking` map to `rerank`; `image`/`images`/`diffusion` map to `image`; other or missing values default to chat.

Embedding configs must declare FP32 `EMBEDDING` output compatible with the engine's hidden size and input batch shape. Use the actual checkpoint dimension, not an assumed universal dimension. Image tasks require the Metal image tensor contract; CUDA rejects `task=image`.

## Rerank config

Qwen3-Reranker checkpoints are causal language models. k-infer formats the official judge prompt for each query/document pair, prefills it, and returns `p(yes) = softmax([logit(no), logit(yes)])[yes]`. A rerank model declares only a `PROMPT` input and an FP32 `SCORE` output with dims `[1]`. The backends reject a config that combines `SCORE` with `EMBEDDING`, `REPLY`, or `IMAGE`, and `SCORE` requires `task=rerank`.

```protobuf
name: "qwen3-reranker-4b"
backend: "metal"
max_batch_size: 0
input [
  { name: "PROMPT" data_type: TYPE_STRING dims: [ 1 ] }
]
output [
  { name: "SCORE" data_type: TYPE_FP32 dims: [ 1 ] }
]
instance_group [ { count: 1 kind: KIND_CPU } ]
parameters { key: "task" value: { string_value: "rerank" } }
parameters { key: "max_seq_len" value: { string_value: "4096" } }
```

`PROMPT` carries the already formatted pair; the HTTP adapter builds it from `query`, `documents`, and `instruct`. See the [Metal rerank notes](backends/metal.md#qwen3-reranker) and the [libllama GGUF setup](backends/cuda.md#qwen3-reranker-4b-gguf).

## Reasoning budgets

Some checkpoints generate reasoning before the visible answer. Small limits such as 32 tokens can end inside a reasoning block. For a simple sanity prompt, start with 128 tokens and temperature 0, then verify the visible answer. Increasing the budget is not proof of model correctness; compare outputs with a trusted reference.

## Load

```bash
TRITON_MODEL_REPOSITORY="$HOME/k-infer-models" \
TRITON_MODEL_NAME=chat-model \
K_INFER_BACKEND=local \
./kotlin run -m server
```

Watch `/model/load/stream` and inspect `/health`. Use [troubleshooting](troubleshooting.md) if the service falls back to echo or fails warmup.

Weights and tokenizer assets retain their own licenses. See [model-store access](model-store.md) for automatic provisioning of compatible remote LFM snapshots.
