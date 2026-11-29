This is a Kotlin Multiplatform project targeting Desktop (JVM), Web, Server, built with
the [Kotlin Toolchain](https://kotlin-toolchain.org/dev/).

- [/app/desktopApp](./app/desktopApp) contains the desktop (JVM) application.
- [/app/shared](./app/shared) holds the code shared across your applications — Compose UI, business logic, and
  platform-specific implementations. [src](./app/shared/src) is for common code; the sibling `src@<platform>` folders
  (for example `src@android`) hold code compiled only for the platform named in the folder.
- [/app/webApp](./app/webApp) contains the web application, compiled to WebAssembly with Kotlin/Wasm.
- [/core](./core) holds the code shared across the project, including the greeting helper the apps and the server both
  use.
- [/server](./server) contains the Ktor chat server. It runs local models in-process via NVIDIA Triton Inference Server's C API (`JavaCPP` JNI bindings) + our custom Metal GPU backend (`libtriton_metal.so`) when `./models` is present, falls back to a Koog OpenAI agent when `OPENAI_API_KEY` is set, and echoes otherwise.
- [/vendor/triton-metal-backend](./vendor/triton-metal-backend) implements the custom Triton Backend C API (`TRITONBACKEND_*`) directly against Apple Metal (`MTLDevice`, MSL compute kernels for BF16 matvec, RMSNorm, RoPE, GQA causal attention, and SwiGLU) and loads HuggingFace `safetensors` models onto Apple Silicon unified memory.
- [/models/smollm2](./models/smollm2) is the local Triton model repository (`backend: "metal"`), configured for `HuggingFaceTB/SmolLM2-135M-Instruct`.

The `kotlin` (macOS/Linux) and `kotlin.bat` (Windows) scripts in the project root are self-bootstrapping wrappers for
the Kotlin Toolchain: they download the pinned toolchain version on first use, so no separate installation is required.
Build the whole project with `./kotlin build`.

### Running

Use the run configurations provided by the run widget in your IDE's toolbar. You can also run each module from the
command line:

- Desktop app: `./kotlin run -m desktopApp` (boots the chat server as a child process if nothing is already on port 8080)
- Web app: `./kotlin run -m webApp` (start the server first — see below)
- Server alone: `./kotlin run -m server`

The desktop and web apps are chat clients. The desktop app starts `./kotlin run -m server` for you when
`http://localhost:8080/health` is unreachable, and stops that child when you quit. The web app still expects you to
start the server yourself. Set `OPENAI_API_KEY` (or put it in `.env.secrets`) to get real model replies; without it the
server echoes what you sent when Triton Metal is unavailable.

### Testing

Run the project's tests with `./kotlin test`, or `./kotlin test -m <module>` for a single module.

---

Learn more
about [Kotlin Multiplatform](https://www.jetbrains.com/help/kotlin-multiplatform-dev/get-started.html), [Kotlin Toolchain](https://kotlin-toolchain.org/dev/), [Compose Multiplatform](https://kotlinlang.org/compose-multiplatform/), [Kotlin/Wasm](https://kotl.in/wasm/), [Ktor](https://ktor.io/).
