# Code-quality Toolchain plugin

Local `jvm/amper-plugin` for Kotlin Toolchain 0.14.0. It runs pinned standalone ktlint 1.8.0 and detekt 1.23.8, without Gradle plugins or global installs.

Registered in `project.yaml` and enabled in every Kotlin module:

```yaml
plugins:
  code-quality: enabled
```

From the repository root:

```bash
./kotlin show checks              # tests, lint, detekt
./kotlin check lint detekt        # Check successful
./kotlin do format                # format successful
./kotlin check -m code-quality    # plugin's own tests and static checks
```

Checks include all first-party production and test source platforms, including Wasm. A finding or nonzero tool exit fails the check. Tool jars are SHA-256 verified on each invocation and downloaded only on a cache miss. Download tasks own separate Toolchain output directories; detekt writes per-module reports to its declared output directory. Source-root inputs disable task-dependency inference so formatting is never implicitly run before lint.

The plugin has no settings or environment-variable overrides. Shared rules come from the root `.editorconfig` and `config/detekt/detekt.yml`. Kover runs from the separate `tools/dev-tools` CLI because it launches fresh instrumented Toolchain test JVMs and merges module coverage.

See the [code quality guide](../../docs/code-quality.md) for report paths, coverage scope, and compatibility shortcuts.
