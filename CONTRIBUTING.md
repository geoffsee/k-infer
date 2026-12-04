# Contributing

## Set up

Follow [installation](docs/installation.md). Use the checked-in `./kotlin` wrapper from the repository root. This project uses Kotlin Toolchain YAML configuration, not Gradle.

Start with echo mode to work without model weights or cloud credentials:

```bash
K_INFER_BACKEND=echo ./kotlin run -m server
```

Keep model weights outside the repository. Keep credentials in per-machine configuration, not code, examples, screenshots, or test fixtures.

## Make a change

1. Keep the change focused and describe the behavior it changes.
2. Add or update tests for the affected entry points.
3. Update the relevant guide when changing configuration, model compatibility, API behavior, or setup.
4. Add an entry under `Unreleased` in [CHANGELOG.md](CHANGELOG.md).

The [architecture guide](docs/architecture.md) describes module ownership. Runtime source directories group domains while retaining the `org.gsio.kkt.runtime` package. Native backend code lives in `kernels/`; both backends are first-party code.

Preserve the in-process Kotlin → JavaCPP/JNI → Triton architecture. Do not replace it with a separate Triton service as part of an unrelated change.

## Validate

```bash
./kotlin test -m runtime
./kotlin test -m server
python3 -m unittest discover -s scripts -p 'test_native_*.py'
python3 -m unittest discover -s scripts -p 'test_code_quality.py'
python3 scripts/code_quality.py check
./kotlin check
```

`./kotlin check` runs tests and the local plugin's ktlint/detekt checks. Use `./kotlin do format` to fix formatting. `code_quality.py check` runs the Toolchain checks and the 70% JVM line-coverage gate. Coverage alone is `python3 scripts/code_quality.py coverage`. The [code quality guide](docs/code-quality.md) covers tool pins, configuration, coverage scope, and reports.

The server's model-dependent tests return early when `TRITON_MODEL_REPOSITORY` is absent. A green echo-only run does not validate GPU inference.

For a backend change, run tests on the relevant GPU host with a compatible checkpoint:

```bash
TRITON_MODEL_REPOSITORY="$HOME/k-infer-models" \
TRITON_MODEL_NAME=chat-model \
./kotlin test -m server
```

Replace `chat-model` with the actual repository directory name. Some tests require embedding or image capability and may skip when the selected model lacks it. Report executed cases and skipped cases separately.
Native changes also require [relocated fresh-process acceptance](docs/native-distributions.md) with cold/warm/parallel caches and OS-mapped library verification. Keep release input pins and redistribution evidence in `native/dependencies.lock.json`; audited local inputs are development-only. Do not download, publish, or install globally without authorization.

Measure performance changes using the [benchmark methodology](docs/benchmarks.md). For UI changes, run the affected desktop or web client and exercise the behavior.

## Submit

Include the motivation, scope, validation commands and results, and known limitations in the pull request. Do not include private model-store endpoints, keys, prompts, or user data.

Contributions intentionally submitted for inclusion are under [Apache-2.0](LICENSE), unless explicitly stated otherwise, as described in the license. Third-party code and model weights require their own license review.

Report vulnerabilities privately according to [SECURITY.md](SECURITY.md), not in a public issue.
