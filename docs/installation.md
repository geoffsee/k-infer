# Installation

Run commands from the repository root. k-infer uses the checked-in Kotlin Toolchain 0.14.0 wrapper, which provisions its CLI and JRE on first use.

## Prerequisites

| Path | Requirements |
| --- | --- |
| Echo or cloud server | Network access for toolchain/dependency resolution; provisioned JVM |
| Desktop client | Desktop environment and the JVM toolchain |
| Web client | Browser with WebAssembly support |
| Metal inference | Apple Silicon macOS, Xcode command-line tools, CMake 3.25+, nlohmann-json, native Triton installation |
| CUDA inference | Linux Arm64, supported NVIDIA GPU and driver, CUDA toolkit, CMake 3.25+, nlohmann-json, native Triton installation |

The validated CUDA development target is GB10 (`sm_121`) with CUDA 13.0 and Triton core 2.71.0. Other GPU/platform combinations are not established by that result.

## Dependency provisioning limitation

[runtime/module.yaml](../runtime/module.yaml) references `org.bytedeco:tritonserver:2.71.0-1.5.15-LOCAL`, including macOS Arm64 and Linux Arm64 native/redist classifiers. These are locally built JavaCPP artifacts, not a promised public release.

Before running even echo-mode builds, provision the main jar and all referenced classifier jars in your local Maven repository (`~/.m2/repository`). Obtain matching artifacts from a trusted build or build them from the corresponding JavaCPP presets and Triton sources. The project does not currently provide a one-command bootstrap for this step. A fresh checkout without these artifacts can fail dependency resolution.

Keep the native Triton core, backend headers/libraries, and JavaCPP bindings compatible. Installing only `libtriton_metal.so` or `libtriton_cuda.so` is not sufficient.

## Start without a model

```bash
K_INFER_BACKEND=echo ./kotlin run -m server
```

In another terminal:

```bash
curl -fsS http://localhost:8080/health
curl -fsS http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"echo","messages":[{"role":"user","content":"Hello"}]}'
```

The server binds to all interfaces. Apply the [security guidance](../SECURITY.md) before running on an untrusted network.

## Enable local inference

1. Build and install the [Metal](backends/metal.md) or [CUDA](backends/cuda.md) backend.
2. Prepare a [compatible model repository](models.md).
3. Set the repository and model name explicitly:

```bash
export TRITON_MODEL_REPOSITORY="$HOME/k-infer-models"
export TRITON_MODEL_NAME=chat-model
K_INFER_BACKEND=local ./kotlin run -m server
```

Use your actual model directory name instead of `chat-model`. Watch `/model/load/stream` and wait for `modelLoad.state` to become `ready`. HTTP health being reachable does not mean the GPU model is ready.

## Run clients

```bash
./kotlin run -m desktopApp
```

The desktop client reuses a healthy server at localhost:8080 or launches the server wrapper as a child process. Start from the checkout so it can find `project.yaml` and `kotlin`; `K_INFER_HOME` can point to the checkout.

For web development:

```bash
./scripts/dev-web.sh
```

The script starts or reuses the server and runs `webApp`. Alternatively, with the server already running, use `./kotlin run -m webApp`.

Package the desktop app:

```bash
./scripts/package-desktop.sh
```

The script writes a jar and launcher under `build/dist/desktop/`. This is not a standalone distribution of Triton, backend libraries, and model weights.

Next: [configuration](configuration.md), [API](api.md), or [troubleshooting](troubleshooting.md).
