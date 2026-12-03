# Installation

Run commands from the repository root. k-infer uses the checked-in Kotlin Toolchain 0.14.0 wrapper, which provisions its CLI and JRE on first use.

## Prerequisites

| Path | Requirements |
| --- | --- |
| Echo or cloud server | Network access for toolchain/dependency resolution; provisioned JVM |
| Desktop client | Desktop environment and the JVM toolchain |
| Web client | Browser with WebAssembly support |
| Metal inference | Apple Silicon macOS, Metal device, compatible complete native bundle |
| CUDA inference | Linux Arm64 GB10/sm_121, compatible NVIDIA driver, complete native bundle |

The validated CUDA development target is GB10 (`sm_121`) with CUDA 13.0 and Triton core 2.71.0. Other GPU/platform combinations are not established by that result.

## Dependency provisioning limitation

[runtime/module.yaml](../runtime/module.yaml) references the JVM bindings `org.bytedeco:tritonserver:2.71.0-1.5.15-LOCAL` and JavaCPP `1.5.15-SNAPSHOT`. Native classifier jars are no longer runtime dependencies. These JVM inputs still require local provisioning and are not promised public releases.

Before source builds, provision the matching JVM jars in your local Maven repository (`~/.m2/repository`). A fresh checkout without them can fail dependency resolution. Running an already packaged echo/cloud server does not require native tools or Triton installed.

Use the locked [native distribution pipeline](native-distributions.md) for native inputs, build, packaging, and embedding. Release native bundles are currently blocked by unresolved immutable inputs, ABI and redistribution evidence. Installing only a backend `.so` is insufficient.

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

1. Package a complete [Metal](backends/metal.md) or [CUDA](backends/cuda.md) development bundle and embed it through `K_INFER_NATIVE_MODE`, or select it explicitly with `TRITON_RUNTIME_DIR`.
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

The script writes desktop/server jars and a launcher under `build/dist/desktop/`. Set `K_INFER_NATIVE_MODE` and `K_INFER_NATIVE_BUNDLES` to include verified native bundles; the default `none` includes no native files. The server jar embeds selected bundles through the runtime build graph. The desktop launcher selects a relocated native sidecar for its child server. The checkout-based desktop bootstrap is unchanged, and model weights remain external.

Next: [configuration](configuration.md), [API](api.md), or [troubleshooting](troubleshooting.md).
