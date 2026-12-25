# k-infer

k-infer is an experimental Kotlin Multiplatform inference runtime and chat app that runs supported models locally with GPU acceleration through embedded Triton (Metal on Apple Silicon, CUDA on Linux Arm64), serves OpenAI-compatible streaming chat and embeddings APIs, can route inference to OpenAI or Groq (or fall back to echo mode), and includes Desktop and WebAssembly clients, model selection and configuration, performance metrics, and S3-compatible model downloads with offline caching.

## Features

- Native Metal inference on Apple Silicon.
- Native CUDA inference on Linux Arm64.
- OpenAI-compatible REST API.
- Desktop and WebAssembly chat clients.
- Streaming generation and inference performance metrics.
- Local model selection and configuration.
- Cloud inference and zero-configuration echo fallback.
- S3-compatible model store with explicit credentials, verified on-demand model downloads, and offline cache reuse.

## Quick start

Run the server without configuring a model or API credentials:

```bash
./kotlin run -m server
```

Verify that the server is running:

```bash
curl -s http://localhost:8080/health
```

Start the desktop application:

```bash
./kotlin run -m desktopApp
```

The app stays in the menu bar or system tray when its window is closed; quit it from the tray menu. On macOS, `./scripts/package-desktop.sh --app` (or `--dmg`) builds a standalone `k-infer.app` into `build/dist/desktop/`. The packaged app reads `.env.secrets`, `.env.join` and `models/` from `~/.config/k-infer` (or `K_INFER_HOME`). The build is ad-hoc signed, not notarized, and includes local inference only when you set `K_INFER_NATIVE_MODE` and have the matching native bundle.

With no inference backend or cloud credentials configured, k-infer operates in echo mode.

### Gateway join (optional)

The server can serve requests tunneled from an Edge Gateway over an outbound WebSocket, replacing the `edge-inference` daemon and its join client. Copy `.env.join.example` to `.env.join` (gitignored), set `GATEWAY_URL` and `JOIN_TOKEN`, and start the server as usual:

```bash
./kotlin run -m server
```

The join client starts once the server is listening and uses it as `LOCAL_BASE`. Set `GATEWAY_JOIN=off` to skip it. To proxy the gateway to a different OpenAI-compatible server instead, run the client alone and set `LOCAL_BASE`:

```bash
./kotlin run -m gateway-join
```

The instance identity is stored in `.edge-instance-id` (`INSTANCE_ID_FILE`). To keep an existing gateway registration, point it at the old file and stop the old join client first.

To enable GPU-accelerated inference, follow the platform-specific installation instructions.

The server binds to all interfaces on port 8080 and has no built-in authentication. Keep it on a trusted network. Read the [security policy](SECURITY.md) before deployment.

## Documentation

| Guide | Covers |
| --- | --- |
| [Installation](docs/installation.md) | Toolchain, platform prerequisites, and startup |
| [Architecture](docs/architecture.md) | Modules, runtime lifecycle, and component boundaries |
| [Configuration](docs/configuration.md) | Environment variables, defaults, and precedence |
| [API](docs/api.md) | OpenAI-compatible endpoints and current limitations |
| [Models](docs/models.md) | Checkpoint compatibility and Triton repository layout |
| [Model store](docs/model-store.md) | S3-compatible and AIStor access |
| [Benchmarks](docs/benchmarks.md) | Measurement tools and methodology |
| [Code quality](docs/code-quality.md) | Toolchain ktlint/detekt plugin and Kover coverage checks |
| [Troubleshooting](docs/troubleshooting.md) | Startup, model loading, and inference diagnostics |
| [Metal backend](docs/backends/metal.md) | Apple Silicon build and installation |
| [CUDA backend](docs/backends/cuda.md) | Linux Arm64 build and installation |

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow and [CHANGELOG.md](CHANGELOG.md) for version history.

## License

k-infer is licensed under [Apache-2.0](LICENSE). Model weights and third-party dependencies retain their own licenses.
