# Metal backend

The Metal backend runs inside embedded Triton on Apple Silicon. Sources live in [kernels/triton-metal-backend](../../kernels/triton-metal-backend).

## Prerequisites

- Apple Silicon macOS with Xcode command-line tools.
- CMake 3.25+ and nlohmann-json CMake package.
- A compatible native Triton installation under `$TRITON_HOME`, with `include/triton/core` and `lib/libtritonserver.dylib`.
- Matching JavaCPP artifacts, as described in [installation](../installation.md).

For a Homebrew development environment:

```bash
xcode-select --install
brew install cmake nlohmann-json
```

Skip Xcode installation if the tools are already installed. These commands do not install or build Triton.

## Build into a local stage

After provisioning native Triton:

```bash
export TRITON_HOME="$HOME/tritonserver"
cmake -S kernels/triton-metal-backend -B kernels/triton-metal-backend/build \
  -DTRITON_HOME="$TRITON_HOME" \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/native/metal-stage" \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0
cmake --build kernels/triton-metal-backend/build --parallel
cmake --install kernels/triton-metal-backend/build
```

Installation writes `build/native/metal-stage/backends/metal/libtriton_metal.so` and `bin/k-infer-probe`, not into the SDK. The `.so` suffix is intentional. CMake also builds `triton_metal_bench`. This stage is not a complete runtime: use the [locked pipeline](../native-distributions.md) to package the dependency closure, JNI, licenses, and manifest. The audited development core requires macOS 27.2 and cannot pass a 14.0 release gate.

The backend links Metal, Foundation, CoreGraphics, ImageIO, and UniformTypeIdentifiers. It compiles its Metal shader programs during engine initialization.

## Configure and run

Use `backend: "metal"` in the model's `config.pbtxt`; see the [model config](../models.md).
Embed a complete bundle or set `TRITON_RUNTIME_DIR` to one before running; a raw `TRITON_HOME` SDK is no longer discovered at runtime.

```bash
TRITON_MODEL_REPOSITORY="$HOME/k-infer-models" \
TRITON_MODEL_NAME=chat-model \
K_INFER_BACKEND=local \
./kotlin run -m server
```

The engine implements dense Llama-style/Qwen3 paths and compatible hidden-state embeddings. Check tensor/quantization requirements before choosing weights.

## Image status

The image path is experimental. It initializes procedural Metal diffusion/decode kernels and checks for checkpoint-file markers, but that does not establish full FLUX.2-klein transformer execution. Do not use its model label or a generated PNG as proof of checkpoint fidelity.

See [benchmarks](../benchmarks.md) for the native harness and [troubleshooting](../troubleshooting.md) for load diagnostics.
