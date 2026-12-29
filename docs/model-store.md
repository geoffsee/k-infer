# Model store

`ModelStoreConfig` configures an AWS SDK for Kotlin S3 client for S3-compatible storage, including AIStor, and selects how that client authenticates. The runtime can discover and materialize versioned model artifacts from the store into a verified local cache; Triton then loads the materialized local files and never sees the store, credentials, or remote origin.

There is no background synchronization or download at startup. Selecting a model in the app, posting to `/settings`, or naming it in a local chat, embedding, or image request fetches missing weights on demand. Use `id@version` to select an exact artifact version.

The first local request can start the in-process Triton server. Later requests load their models into that server using the local repository or their verified cached artifact repositories. Concurrent requests share the load, and inference is routed by model.

Triton unloads models after five minutes without active requests by default. The next request reloads the model from its local repository or cache. Set `K_INFER_MODEL_IDLE_SECONDS` to change the interval, or set it to `0` to keep models resident. If a load exceeds available resources, that request returns an error.

## Configure

Copy the example into per-machine configuration:

```bash
mkdir -p "$HOME/.config/k-infer"
cp runtime/model-store.example.properties "$HOME/.config/k-infer/model-store.properties"
```

Edit the copied file with your endpoint, region, bucket, and credential selection:

```properties
endpoint = https://s3.example.com
region = us-east-1
bucket = models
prefix = models
credential-mode = profile-file
credential-path = model-store-credentials
credential-profile = model-reader
```

These are examples, not live infrastructure values. The code accepts HTTP endpoints for local/trusted setups; use HTTPS for remote access.

`endpoint`, `region`, and `bucket` are always required. `prefix` (default `models`) limits discovery to that key prefix. Set `prefix =` to list the entire bucket. Unknown keys are rejected, and values are trimmed.

## Credential modes

`credential-mode` selects the credential provider. There is never a fallback between modes, and no implicit `~/.aws` file, default provider chain, or IMDS access.

| Mode | Keys | Behavior |
| --- | --- | --- |
| `profile-file` | `credential-path` (required), `credential-profile` (optional, default `default`) | Named profile inside an explicit AWS shared-credentials-format file. Relative paths resolve against the properties file's directory; `~/` and `$HOME/` are expanded. The same file is used as both the shared-config and credentials source, so no other file is consulted. The file must exist; the client fails fast otherwise. |
| `environment` | none | `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` (plus optional `AWS_SESSION_TOKEN`) from the server process environment. Missing variables fail with a clear error. |
| `anonymous` | none | Unsigned requests for public buckets. |

`credential-path` and `credential-profile` are rejected in modes that do not use them. Files written for the previous single-profile format (a `profile =` key) are rejected with a migration message instead of silently reading `~/.aws/credentials`.

Use a read-only profile scoped to the required bucket/prefix. Endpoint configuration is not authorization; the runtime does not itself impose prefix restrictions. Never put access keys in the properties file or in any shipped artifact.

## Remote artifact layout

Remote discovery uses paginated S3 ListObjectsV2 requests. The client needs bucket listing permission. A published version has these keys:

```text
<prefix>/<modelId>/<version>/artifact.json      # manifest: file list, sizes, SHA-256 hashes
<prefix>/<modelId>/<version>/files/...          # the actual model files
```

A model ID is a single safe path segment; a version is an opaque safe string (no traversal, separators, or leading dot). `artifact.json` must include `config.pbtxt`, is capped at 1 MiB, and each listed file is capped at 128 GiB. File paths must stay under the model root and be unique. An uncached unversioned load selects the sole published version. When several versions exist, select one explicitly.

## Direct LFM snapshots on CUDA

Place the original Hugging Face checkpoint under `<prefix>/<modelId>/` or `<prefix>/<modelId>/<revision>/`. Use its ID from `GET /v1/models` in a chat request:

```json
{"model":"my-lfm@my-revision","messages":[{"role":"user","content":"Hello"}]}
```

The first request waits for download and GPU warmup. k-infer reads the config, tokenizer, and weights named by the safetensors index (or a single `model.safetensors`). It creates the Triton configuration inside the local cache. The CUDA engine supports BF16 and ModelOpt NVFP4 LFM2 MoE checkpoints with its supported geometry. Adapter subdirectories are ignored; supply merged weights for fine-tunes. Give updated snapshots a new revision to distinguish them from cached weights.

## Cache and provisioning

Remote artifacts materialize into a verified, immutable cache:

- Root: `K_INFER_MODEL_CACHE` if absolute, else `$XDG_CACHE_HOME/k-infer/models`, else `~/.cache/k-infer/models`.
- Layout: `<root>/<modelId>/<version>-<manifest-sha256>/repo/<modelId>/...` — `repo/` is a self-contained Triton model repository.
- Entries are private (`0700` directories, `0600` files), materialized under a cross-process file lock, verified (size and SHA-256 per file), and promoted with an atomic move. Concurrent loaders download once; a concurrent process observes either no entry or a complete one.
- An existing entry is verified and reused, never overwritten. Integrity failures are reported and leave the active entry untouched; remove a corrupt entry manually or use a new cache root.
- Warm loads re-verify from the cache with no network access.

Precedence when loading: an unversioned model already in the explicit local repository wins without contacting S3; then a verified cache entry; then a download (only when the load was explicitly requested, never at startup). An explicit `TRITON_MODEL_REPOSITORY` is never replaced.

## File precedence

1. Nonblank `K_INFER_MODEL_STORE_CONFIG` names an explicit properties file. Missing or invalid explicit files fail configuration loading.
2. Otherwise use `$XDG_CONFIG_HOME/k-infer/model-store.properties`.
3. If `XDG_CONFIG_HOME` is unset/blank, use `$HOME/.config/k-infer/model-store.properties`.
4. If the default file is absent, model-store configuration is null and only local models are available.

An existing but malformed default file is an error, not silently ignored. This can stop server startup even when using echo mode because `fromEnv()` reads model-store configuration at initialization.

## API surface

- `POST /settings` accepts an optional `modelVersion`. Omitting it retains the version when the model name stays the same; a version change reloads the model.
- `/model/load/stream` reports download progress (`bytesLoaded`, `totalBytes`, `etaMs`) during the `resolve` stage.
- `GET /v1/models` and the model picker list bucket contents on demand alongside local and cached models. Uncached artifacts appear as `modelId@version`. Compatible raw CUDA LFM2 MoE checkpoints appear as chat models; other raw checkpoints appear as snapshots. Keys whose model id or version is not a single safe path segment, such as a namespaced `org/model/revision` prefix, are not listed, because loading refuses those ids. If remote discovery fails, the server logs a warning and returns local and cached models with the usual echo fallback. Health checks use only local and cached information.
- A snapshot that still carries adapter files beside its base weights is refused at load with an actionable error instead of being served as the base model. Publish the merged, re-quantized weights instead.
- Remote model capability (chat/embed/rerank/image) comes from the materialized `config.pbtxt`.

## Client behavior

`createClient()` sets the endpoint URL, region, `forcePathStyle = true`, and exactly one credential provider for the configured mode. The caller owns and must close the S3 client; client construction does not validate network access or bucket permissions.

## End-to-end check

`./kotlin run -m dev-tools -- model-store-e2e` packages the server, serves a seeded store from a local HTTP server, and starts the server on port 8080 with an isolated cache. It verifies the materialized cache entry, the remote version in `/v1/models`, and offline reuse after the store stops. Port 8080 must be free. Stub weights mean the native load itself is expected to fail.

Source: [ModelStoreConfig](../runtime/src/models/ModelStoreConfig.kt), [ModelProvisioner](../runtime/src/models/ModelProvisioner.kt), and [example properties](../runtime/model-store.example.properties).
