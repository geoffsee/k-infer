# CUDA backend

The CUDA backend is a first-party LFM2 MoE engine loaded by embedded Triton. It is not a wrapper around TensorRT-LLM, vLLM, or a separate Triton server.

## Development target and prerequisites

The development target is Linux Arm64 on GB10 (`sm_121`), using CUDA 13.0 and Triton core 2.71.0.

- NVIDIA GPU/driver and a CUDA toolkit supporting the target architecture.
- CMake 3.25+, C/C++ toolchain, and nlohmann-json CMake package.
- Native Triton headers and `lib/libtritonserver.so`, normally under `/opt/tritonserver`.
- Matching JavaCPP Linux Arm64 artifacts and the other classifiers referenced by the module; see [installation](../installation.md).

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
  -DCMAKE_CUDA_ARCHITECTURES=121
cmake --build kernels/triton-cuda-backend/build --parallel
cmake --install kernels/triton-cuda-backend/build
```

Install requires write access to `$TRITON_HOME/backends/cuda`. Use an authorized administrator workflow or a writable Triton prefix if `/opt/tritonserver` is protected.

The output is `$TRITON_HOME/backends/cuda/libtriton_cuda.so`. The build also produces `lfm2_check`, a reference-comparison diagnostic. CUDA shares the BPE tokenizer source from the neighboring Metal backend directory; keep both source trees.

CMake defaults to architecture 121. Selecting another architecture is a build setting, not proof that the engine works on that GPU.

## Models and startup

Only compatible `model_type: "lfm2_moe"` ModelOpt NVFP4 checkpoints are supported. See [models](../models.md) for layout and geometry restrictions.

Use the shared chat tensor contract with `backend: "cuda"` in `config.pbtxt`:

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
