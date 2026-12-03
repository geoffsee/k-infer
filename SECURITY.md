# Security policy

## Deployment boundary

The current server is intended for trusted local development or a protected network. It is not a hardened multi-tenant inference service.

- Netty listens on `0.0.0.0:8080`.
- There is no built-in authentication, authorization, or TLS.
- CORS allows any host.
- `/settings` can change process-wide credentials, backend preference, and local model paths.
- Session IDs and response IDs are not access-control boundaries.
- There are no application-level quotas or per-user isolation.

Do not expose port 8080 directly to the internet. Restrict access with host/network controls. For remote access, put an authenticated TLS proxy in front of the server and restrict management endpoints. A proxy does not add isolation inside the runtime.

## Data and credentials

Cloud mode sends prompts and conversation history to OpenAI or Groq. In `auto` mode, cloud credentials can enable cloud fallback when no local service is available. Set `K_INFER_BACKEND=local` or `echo` when cloud fallback is unacceptable.

Model-store credentials live outside the checkout and are selected explicitly by `credential-mode` in the model-store properties file: an explicit credentials file (`profile-file`), the server process environment (`environment`), or unsigned `anonymous` access for public buckets. There is no fallback between modes and no implicit `~/.aws`, provider-chain, or IMDS access. Use HTTPS for remote model-store endpoints and grant only the bucket/prefix permissions required. Never commit credentials or real private infrastructure values. Model weights are downloaded only on an explicit load request, hash-verified, and cached outside the checkout.

Treat health responses and errors as operational data: they can reveal model names, paths, and backend details. Session history and Responses API objects are held in memory; restart clears them, but the server does not offer a durable retention policy.

## Native code and models

Triton and both backends execute native code inside the JVM process. A native failure can terminate the server. Only install trusted backend libraries and checkpoints. Limit filesystem access with the operating-system account running the service.

Model licenses are independent of the project license. Do not assume that a downloadable checkpoint can be redistributed.

## Reporting a vulnerability

Do not post exploit details, credentials, or private logs in public issues.

Use the repository hosting platform's private vulnerability-reporting feature if enabled. Otherwise, arrange a private channel with a maintainer before sharing sensitive details. No dedicated security email or response-time commitment is currently documented.

Include the affected revision, platform, reproduction steps, impact, and a redacted minimal example. Do not test against systems you do not own or have permission to assess.

## Supported revisions

There is no published security-support matrix or LTS policy. Report issues against the current development revision and identify any older affected revisions you can verify.
