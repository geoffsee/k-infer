# Model store

`ModelStoreConfig` creates an AWS SDK for Kotlin S3 client for S3-compatible storage, including AIStor. Triton still loads local backend-specific files. There is no automatic model download, prefix selection, cache synchronization, or load-from-S3 path wired into `KInferRuntime`.

## Configure

Copy the example into per-machine configuration:

```bash
mkdir -p "$HOME/.config/k-infer"
cp runtime/model-store.example.properties "$HOME/.config/k-infer/model-store.properties"
```

Edit the copied file with your endpoint, region, bucket, and profile name:

```properties
endpoint = https://s3.example.com
region = us-east-1
bucket = models
profile = model-reader
```

These are examples, not live infrastructure values. The code accepts HTTP endpoints for local/trusted setups; use HTTPS for remote access.

All four fields are required and must be nonblank. Values are trimmed.

## File precedence

1. Nonblank `K_INFER_MODEL_STORE_CONFIG` names an explicit properties file. Missing or invalid explicit files fail configuration loading.
2. Otherwise use `$XDG_CONFIG_HOME/k-infer/model-store.properties`.
3. If `XDG_CONFIG_HOME` is unset/blank, use `$HOME/.config/k-infer/model-store.properties`.
4. If the default file is absent, model-store configuration is null.

An existing but malformed default file is an error, not silently ignored. This can stop server startup even when using echo mode because `fromEnv()` reads model-store configuration at initialization.

## Credentials

Credentials are resolved through `ProfileCredentialsProvider` using the named profile, not an unrelated environment credential chain or IMDS fallback. Store profile credentials outside the checkout, normally in `~/.aws/credentials`. Never put access keys in the model-store properties file.

Use a read-only profile scoped to the required bucket/prefixes. Endpoint configuration is not authorization. The runtime configuration does not itself impose prefix restrictions.

## Client behavior

`createClient()` sets the endpoint URL, region, and `forcePathStyle = true`. The caller owns and must close the S3 client. Client construction alone does not validate network access or bucket permissions.

The configuration is retained in `KInferConfig.modelStore`, but is not passed into a downloader by the current lifecycle implementation. To serve a checkpoint, transfer it using an authorized storage workflow, preserve the model/tokenizer files, and prepare the local [Triton repository](models.md).

Source: [ModelStoreConfig](../runtime/src/models/ModelStoreConfig.kt) and [example properties](../runtime/model-store.example.properties).
