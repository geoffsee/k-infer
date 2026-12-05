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

The stage contains `backends/cuda/libtriton_cuda.so` and the driver-only `bin/k-infer-probe`. Use the [locked pipeline](../native-distributions.md) to add JNI, the dependency closure, and licenses; this stage alone is not a runtime bundle. The build also produces `lfm2_check`, a reference-comparison diagnostic. CUDA shares the BPE tokenizer source from the neighboring Metal backend directory; keep both source trees.

CMake accepts only architecture 121 for this variant. Runtime probes reject missing/incompatible drivers and non-sm_121 devices before full extraction.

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

Chat and embeddings use the LFM2 MoE engine. Image tasks return unsupported. For reasoning checkpoints, allow enough output tokens to reach the visible answer.

See [benchmarks](../benchmarks.md) and [troubleshooting](../troubleshooting.md).

## LFM3 GGUF chat

A Linux CUDA bundle can include the in-process `libllama` backend alongside `cuda`. Add the llama and ggml headers and `lib/libllama.so.1` to the verified SDK and pin the runtime libraries in the native dependency lock. A lock containing `lib/libllama.so.1` enables the backend during compilation and packaging. The packager verifies and relocates the shared libraries with the rest of the dependency closure.

Publish a k-infer model artifact with `backend: "libllama"` in its Triton configuration and a GGUF at `1/model.gguf`. A chat completion naming the published model resolves and caches the artifact through the model store. The GX10 has been tested with LFM3-1.7B BF16.
