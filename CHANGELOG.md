# Changelog

This history records project milestones, not Kotlin Toolchain versions. No application version tags are asserted here.

## Unreleased

### Added

- Linux Arm64 JavaCPP runtime dependencies and local CUDA backend discovery.
- First-party CUDA engine for LFM2 MoE ModelOpt NVFP4 checkpoints.
- S3-compatible model-store configuration and named-profile client creation.
- Installation, architecture, configuration, API, model, backend, benchmark, and troubleshooting guides.
- Apache-2.0 license, contribution guidance, and security policy.

### Changed

- Native backend sources live under `kernels/`.
- Runtime sources are grouped into domain subdirectories without changing package names.
- Server model tests preload Triton before creating the test application.

## 2026-11-30

- Extracted inference into a reusable runtime library with typed clients and metering.

## 2026-11-29

- Added OpenAI-compatible models, chat completions, responses, embeddings, and image endpoints.
- Routed image generation to the requested image model.
- Added model-load progress to desktop and web clients.
- Improved chat UX and support for keeping models outside the checkout.
- Added desktop inference-server bootstrap.

## 2026-11-28

- Initial public project release.

Dates and milestone descriptions above come from repository commit history. Unreleased entries describe the current working tree.
