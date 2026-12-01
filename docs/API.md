# AXIOM Local API

The local daemon publishes its OpenAPI contract at `/api/openapi.json`, with
interactive documentation at `/api/docs` and `/api/redoc`. `GET /api/meta`
reports the API contract version separately from the AXIOM application version.
Clients should send a unique `X-Request-ID` header; the server validates and
echoes it on success and failure responses. If the value is missing or malformed,
the server generates a safe identifier. The browser client includes that ID in
visible request errors, and the CLI daemon readiness probe sends one as well.

## Compatibility policy

- The current contract is `v1`; existing resource paths remain under `/api`.
- Additive, backward-compatible fields and endpoints may be added within v1.
- Existing field meanings, validation guarantees, and side-effect boundaries do
  not change within v1.
- Breaking changes require a parallel `/api/v2` contract. The v1 contract remains
  available during a documented migration window; removal requires a later major
  application release and a release note.
- Clients should ignore unknown response fields and must not assume that an
  optional field is present unless the OpenAPI schema marks it required.
- API version does not replace per-resource `schema_version` fields used for
  persisted workspace data.
- Persisted resource ID and workspace schema migration rules are defined in
  [Storage schemas and migrations](Storage-Schemas-and-Migrations.md).

## Supported SDKs

AXIOM provides independently installable Python and TypeScript SDK packages.
Both target API contract v1 and use the same operation registry:

- Python: `axiom-ai-sdk`, installed with `python -m pip install axiom-ai-sdk`.
- TypeScript: `@axiom-ai/sdk`, installed with `npm install @axiom-ai/sdk`.

The SDKs add request IDs, workspace selection, optional bearer tokens,
timeouts, structured API errors, no-redirect credential protection, and typed
methods for workspace/model/dataset inventory, local runtime, engine telemetry,
persistent telemetry history, knowledge bases, plugins, and workspace backup
and restore. They do not add hidden retries, cloud calls, background
sampling, or model execution.

The shared contract manifest is
`sdk/openapi/axiom-v1-operations.json`. Verify it against the live FastAPI
OpenAPI schema and both SDK public method surfaces with:

```bash
python scripts/verify_sdk_contract.py --json
python -m pytest -q tests/test_sdk_contract.py tests/test_sdk_python.py
npm install --prefix sdk/typescript
npm test --prefix sdk/typescript
```

See [SDK install, authentication and streaming guide](SDKs.md) for examples,
large-backup streaming APIs, package metadata and compatibility details.

## API permission scopes

API scope enforcement is opt-in so existing loopback-only Control Center and CLI
workflows remain compatible. To enable it for API clients, configure **both**
environment variables with distinct, high-entropy values:

- `AXIOM_API_READ_TOKEN`: permits `GET`/`HEAD` requests and the explicitly
  allowlisted validation/planning `POST` endpoints.
- `AXIOM_API_WRITE_TOKEN`: permits read access and all write, job, execution,
  cancellation, model-load, and other side-effecting operations.

Generate each value independently, for example with
`python -c "import secrets; print(secrets.token_urlsafe(32))"`. Tokens must be
32–256 ASCII characters, and the read and write values must differ. AXIOM rejects
a partial, weak, or duplicate configuration at startup rather than silently
running with incomplete scope enforcement.

Read-only `POST` operations are deliberately allowlisted: workflow validation
and dry-run, model optimization/policy inspection, optimizer planning, workspace
training-plan and dataset previews, model inspection, and engine compatibility
or quantization estimates. Every other `POST`, plus `PUT`, `PATCH`, and
`DELETE`, requires the write token. New mutation routes therefore fail closed
until explicitly classified. A read token cannot create or update a saved
workflow, start/cancel a job, pull or unload a model, generate inference, or
invoke a remote provider.

Send credentials as `Authorization: Bearer <token>`. Missing/invalid credentials
return HTTP 401; a valid read token used for a write operation returns HTTP 403.
Both use the standard AXIOM error envelope and preserve `X-Request-ID`. Health,
metadata, and OpenAPI documentation endpoints remain public. The OpenAI-compatible
`/v1/models` endpoint requires read scope, and `/v1/chat/completions` requires
write scope. The bundled same-origin Control Center remains usable; cross-origin
API clients must provide a token. When both variables are unset, token enforcement is disabled for
backwards compatibility. Keep the daemon on loopback for ordinary local use;
tokens do not replace TLS, network isolation, or host security.

## Structured local inference

- `POST /api/inference/generate/structured` runs one local Ollama generation with a bounded JSON Schema request and validates the returned JSON again before accepting it.
- The request inherits the normal local inference model/prompt/sampling fields, adds a required `json_schema` object, and limits structured output to 512 requested tokens.
- The safe Draft 2020-12 subset rejects `$ref`/remote resolution, unknown keywords, executable extensions, and unbounded object properties. Object schemas deny undeclared fields.
- Schema size is limited to 32 KiB / 8 levels / 128 schema nodes; parsed output is limited to 65,536 characters, duplicate keys and non-finite numbers are rejected.
- Success adds `structured_output` and `structured_output_validated: true`. Invalid schemas/requests return 422, schema-invalid model output returns 502, and unavailable local runtime returns 503.
- This endpoint invokes a model and requires the write API scope when bearer-token scopes are enabled. It never calls a cloud provider or stores prompt/output content in runtime traces.

See [Structured local inference](wiki/Structured-Output.md) for the supported schema keywords, CLI usage, and limits.

## AXIOM Engine and training

- `GET /api/engine/status` reports direct local inference readiness.
- `POST /api/engine/generate` runs inference from an existing local Transformers model directory and optionally a local PEFT adapter.
- `GET /api/fine-tuning/runtime` reports compatible local LoRA training dependencies.
- `POST /api/fine-tuning/jobs` starts one bounded local LoRA training job.
- `GET /api/fine-tuning/jobs/{job_id}` returns one persisted job with its explicit lifecycle and cancellation contract.
- `POST /api/fine-tuning/jobs/{job_id}/cancel` requests cooperative cancellation before finalization; it returns the updated job and does not claim the worker has already stopped.

Engine and fine-tuning model loads are local-only; they do not download weights or execute remote model code. See [AXIOM Engine](Local-Engine.md) and [Local fine-tuning](Local-Fine-Tuning.md) for limits and supported inputs.

The API binds to loopback by default through `axiom gui`. Network binding is an
explicit operator choice; see the local-daemon security guidance before exposing
it beyond the machine.


## Unified LLM client and mobile bridge

- `GET /api/llm/providers` lists local/cloud adapters without requiring credentials or contacting a provider.
- `POST /api/llm/models` lists models for the selected provider. Cloud provider requests require a key and can perform a network request.
- `POST /api/llm/chat` runs one bounded text completion. Cloud requests require `consent: true`; otherwise the API rejects the request before the provider call.

The `ollama-local` provider uses the existing local inference adapter, which talks only to `127.0.0.1:11434` and uses Ollama's structured chat API. It does not require cloud consent or credentials. Use `axiom-local` for AXIOM's native safetensors engine; these local runtimes have distinct model-format support.
- `GET /v1/models` and `POST /v1/chat/completions` expose AXIOM Native Engine models using the OpenAI-compatible schema.

The shared LLM API uses request-scoped credentials. It does not persist provider keys, prompts, or generated answers to the AXIOM workspace. Cloud requests are sent over HTTPS to fixed provider hosts including OpenAI, Anthropic, Gemini, DeepSeek, Moonshot/Kimi, and OpenRouter; custom OpenAI-compatible base URLs must pass the public-HTTPS validator. Request sizes and output tokens are bounded.

Run `axiom mobile-bridge` to start a separate app that mounts only the two `/v1` endpoints for AXIOM-native models and locally installed Ollama models. Ollama model IDs are namespaced as `ollama/<model-name>` in `/v1/models` to avoid collisions with native model IDs. The bridge routes them only to `127.0.0.1:11434`, never to a remote inference provider. It generates a random bearer token for the process. Use `--listen-lan` only on a trusted private network: the bridge uses plain HTTP rather than TLS, and its token does not protect against a network observer able to read traffic. Never port-forward it to the public internet; use a VPN or encrypted tunnel when crossing an untrusted network. The general `axiom gui` Control Center remains bound to loopback.

See [Unified LLM client and mobile bridge](Unified-LLM-Client.md) for examples and the supported-provider limits.


## Collection pagination

`GET /api/workflows` uses a bounded cursor page (`limit` 1–50, optional `q` search, and `after_workflow_id` from the previous page's `next_cursor`). The cursor is tied to the same search filter; restart the listing to include newer saved designs.


Workspace collection endpoints use bounded `limit` and `offset` parameters and return `total`, `limit`, `offset`, and `has_more` where paging applies.

- `GET /api/agent-profiles`: bounded profile pages (`limit` 1–100, default 100; `offset` 0–100), retaining the capability catalog and authorization note on every page.
- `GET /api/fine-tuning/jobs`: newest-first pages (`limit` 1–100, default 20; `offset` 0–5,000). Discovery scans at most 5,000 newest job records and returns `truncated` and `scan_limit` when the inventory exceeds that cap.
- `GET /api/models/studio/jobs`: bounded, searchable newest-first pages (`limit` 1–100, `offset` 0–5,000, optional `search`), with explicit truncation metadata.

- `GET /api/workspace/models`: bounded model registry pages; search, exact format/tag filters, favorites, and stable sorting are applied before pagination.
- `GET /api/workspace/experiments`: bounded experiment pages; query and tag filters are applied before pagination.
- `GET /api/workspace/datasets`: `limit` 1–500 (default 500), `offset` 0–5000, optional `path` and case-insensitive `search`. Discovery is capped at 5,000 JSONL entries; `truncated: true` explicitly indicates that the inventory exceeded the scan cap. Results are sorted by workspace-relative path before paging.
- `GET /api/workspace/events`: `limit` 1–100 (default 100), `offset` 0–100, optional case-insensitive `search` across action and detail. Results remain newest-first and reflect the bounded in-memory event buffer.

The frontend typed client keeps the existing array-returning `datasets()` and `events()` methods for compatibility and adds `datasetsPage()` and `eventsPage()` for callers that need pagination metadata.

## Environment configuration

AXIOM reads configuration from the current process environment. The Control
Center remains bound to IPv4 loopback; this is deliberate and cannot be loosened
by setting an environment variable.

| Variable | Purpose | Default / behavior |
| --- | --- | --- |
| `AXIOM_GUI_PORT` | Default port for `axiom gui` / `axiom ui` | `40507`; an explicit `--port` wins; `0` selects an ephemeral port |
| `AXIOM_CORS_ORIGINS` | Comma-separated exact browser origins allowed by FastAPI CORS | Local Vite origins on ports `4173` and `5173` |
| `AXIOM_WORKSPACE` | Workspace-root override used by workspace resolution | If unset, nearest-config/current-directory resolution applies |
| `AXIOM_MODEL_ROOT` | Default local model root for daemon/model inspection compatibility | Workspace-local `models` directory where the daemon sets it |
| `AXIOM_MODEL_ROOTS` | Additional trusted roots for native local model and adapter discovery | No additional roots |
| `AXIOM_PYTHON` | Python executable selected by the JavaScript GUI launcher | `python` on Windows; `python3` elsewhere |

Do not add a public origin to `AXIOM_CORS_ORIGINS` unless you understand the
browser trust implications. CORS is not authentication. Keep the service on
loopback for ordinary local use; network exposure requires a separately
reviewed deployment and access-control design.


## Model Studio job cancellation and timeout

`POST /api/models/studio/jobs/{job_id}/cancel` requests cooperative cancellation of
an active Model Studio job. The response returns the updated job with status
`cancelling`; the worker reports terminal status `cancelled` after it reaches a
safe boundary. Completed, failed, cancelled, and timed-out jobs are returned
unchanged. Missing IDs return HTTP 404 and malformed IDs return HTTP 422.

Downloads check cancellation between 1 MiB chunks and remove partial temporary
files before returning. Ollama/llama.cpp subprocesses are terminated and then
killed if they do not exit within the cleanup grace period. Model Studio jobs
have a four-hour hard deadline, individual remote reads have bounded network
timeouts, and subprocesses have operation-specific timeouts. Deadline expiry
returns the distinct terminal status `timed_out`. Cancellation cannot undo an
external side effect that has already committed (for example, a completed model
registration); such work is reported as completed rather than falsely marked
cancelled. If cancellation is requested during Ollama registration after the GGUF
file is downloaded, that complete file remains in its selected local destination;
AXIOM does not delete a successful download while cancelling a later registration
step.


## Reproducible saved plan snapshots

- `GET /api/workspace/experiments/{experiment_id}/reproducible`: return the deterministic canonical JSON document for a saved plan. The response includes the captured inputs, hardware snapshot, exact saved estimate, planner provenance, execution-not-started marker, and SHA-256 fingerprint.
- `GET /api/workspace/experiments/{left_id}/diff/{right_id}`: compare two saved snapshots and return a sorted field-level diff, categorized as inputs, hardware, planner provenance, estimate, or format. Missing experiments return HTTP 404; incomplete or invalid saved snapshots return HTTP 422.
- New experiment records store `planner_algorithm_version` and `axiom_version`. Existing snapshots without those fields remain readable, but the reproducible document reports unknown provenance rather than guessing.

The fingerprint intentionally excludes display names, notes, tags, record IDs, and timestamps. It covers the model/dataset labels, parameter count, requested method, captured hardware, planner provenance, and exact plan estimate. Snapshot printing and diffing are read-only: neither reruns the planner nor creates a job or artifact. A matching fingerprint is not a guarantee of identical runtime behavior or training results.

## Local native serving profiles (R132)

`GET /api/engine/serving-profiles` lists bounded workspace-local model configurations. `POST /api/engine/serving-profiles` creates or updates a profile by name after trusted local model path and checkpoint-context validation. Profiles set device, memory mode, precision, context, maximum prompt/output size, request timeout, one active request, and zero queued requests. `POST /api/engine/serving-profiles/{profile_id}/readiness` checks native dependencies, selected-device availability, checkpoint context and optional adapter compatibility without loading weights. `POST /api/engine/serving-profiles/{profile_id}/generate` performs local inference under that profile's caps and cooperative timeout/disconnect cancellation. A concurrent request receives 429; a profile that fails readiness receives 409. `DELETE /api/engine/serving-profiles/{profile_id}` deletes profile metadata only, never model or adapter files. The readiness route does not start a separate HTTP listener. See [Local Serving Profiles](Local-Serving-Profiles.md) for the full request and lifecycle contract.

## Aggregate-only evaluation slices (R142)

`POST /api/evaluation/runs` accepts two optional fields:
`slice_field` selects a categorical JSONL field, and `max_slices` bounds
the number of groups retained (default 20, allowed range 1–100). Supported
values are strings up to 256 characters, integers, and booleans. Reports return
aggregate counts and metrics for each selected group, but never return or store
the original category values. Group identifiers are type-tagged SHA-256
digests; the lowest digest identifiers are retained so group selection is
deterministic and independent of JSONL row order. Rows with absent or
unsupported categories are still included in overall metrics and counted in
`slice_unavailable_rows`; categories beyond the cap are counted in
`slice_overflow_rows`.

These digests are pseudonymous, not encrypted. Predictable categories can be
recovered by guessing candidate values and comparing hashes. Do not use this
as a control for sharing sensitive category labels.

## Repeated offline evaluation by saved experiment (R131)

`POST /api/evaluation/runs` accepts an optional `experiment_id` containing the
32-character ID of an existing saved training-plan snapshot. The association
is metadata only; it does not assert that the plan was executed.

`POST /api/evaluation/experiment-comparisons` accepts:

```json
{
  "baseline_experiment_id": "<32-character-experiment-id>",
  "candidate_experiment_id": "<32-character-experiment-id>",
  "metric": "token_f1_micro"
}
```

The response is a deterministic-schema report containing the two plan
fingerprints, linked complete evaluation run IDs, replicate count, mean,
sample standard deviation, minimum, maximum, and candidate-minus-baseline
mean. All included runs must share the exact fully hashed comparison-corpus
fingerprint, reference field, split configuration, and sample count. Partial
or incomplete runs are excluded and counted; mismatched corpora are rejected.

A two-sided Welch unequal-variance t-test is returned only when each group
has at least two complete replicates. Otherwise `statistical_test.status` is
`insufficient_replicates` and `p_value` is `null`. The test assumes independent
replicates and is exploratory, not proof of causality or semantic quality.
The endpoint is read-only: it does not execute training or inference, modify
saved experiments, or return prediction/reference text.
## Workspace metadata transfer

- `GET /api/workspace/metadata/export`: returns a versioned ZIP archive with media type `application/vnd.axiom.workspace-metadata+zip`. The archive contains the model registry, workflow designs, experiment plans, evaluation reports, and agent task profiles.
- `POST /api/workspace/metadata/import`: accepts the raw ZIP bytes with `Content-Type: application/vnd.axiom.workspace-metadata+zip` (also accepts `application/zip` or `application/octet-stream`). It validates the archive manifest, member allowlist, size limits, SHA-256 checksums, schemas, and record conflicts before applying changes.
- The default import mode merges records and rejects duplicate IDs, model names/sources, or agent-profile IDs/names. `?replace=true` replaces only collections included in the archive; omitted collections remain unchanged.
- The response reports per-collection imported counts, mode, and excluded categories. Invalid archives return HTTP 422; uploads over 24 MiB return HTTP 413 and unsupported media types return HTTP 415.

The archive is not a complete workspace backup. It excludes `axiom.yaml`, credentials, MCP permission grants, external integration commands and URLs, prediction-job history, runtime traces, datasets, model weights, checkpoints, generated artifacts, and temporary files. Some included metadata can still contain local filesystem paths; review archives before sharing. Imports never extract arbitrary ZIP paths and use staged, restrictive-permission writes with rollback on commit failure.


## Security event journal

The workspace-local security journal records only allowlisted MCP permission
and profile changes. It does not store token values, prompts, commands, profile
contents, or user-supplied event summaries. The event list is bounded to 2,000
records (including review acknowledgements) and a 5 MiB JSON file.

- `GET /api/security/events?limit=50&offset=0`: lists up to 100 recent action events, newest first, with their review state and chain-integrity summary. Review acknowledgements are attached to their target action and are not counted as separate actions in the list.
- `GET /api/security/events/verify`: verifies the complete retained hash chain.
- `GET /api/security/events/export`: returns the complete redacted JSON journal and its head hash for external retention.
- `POST /api/security/events/{event_id}/review`: appends one review acknowledgement. The JSON body is `{"reviewer_label":"Security Admin"}`; labels are restricted to 2–48 safe characters and a given event can be reviewed only once.

The event-list, verification, and export endpoints use the API read scope. Review
is a mutation and therefore requires the API write scope under the normal
request-scope middleware. In the bundled Control Center, the same-origin
administrator session follows the existing local API policy.

Reviewer labels are **self-attested**, not verified account identities. The
journal's SHA-256 chain detects partial edits, deletion, and accidental
reordering, but it is not a digital signature: a fully privileged local user
who can rewrite the entire journal can recompute the chain. For independent
tamper resistance, export the journal to storage controlled separately from
the AXIOM workspace. At capacity, AXIOM refuses further entries instead of
silently rotating or deleting history; export and archive the journal before
restarting event capture.


## Generated typed API examples (R110)

The supported OpenAPI schema is the source of truth for generated request and response examples.

- `GET /api/contract/examples` returns a bounded, deterministic catalogue of operations, path/query parameters, request and response JSON Schema projections, synthetic JSON payloads, TypeScript request/response aliases, and cURL templates.
- `axiom api` prints a Markdown reference; `axiom api --format json` emits the complete machine-readable catalogue. Add `--output path` to create a new file without overwriting an existing one.
- The API Playground displays these generated examples beside its original allowlisted GET-only inspection workflow. It never executes generated POST, PUT, PATCH, or DELETE operations.

The generator resolves local schema references, bounds operation count, recursion and response size, and produces examples from field types and constraints rather than copying OpenAPI defaults or example values. Credential/password fields are redacted in request templates and omitted from response samples. Environment-reference fields such as `api_key_env` remain typed as variable names and never include the environment's value. Local paths, prompts, IDs and other operator-specific inputs are explicitly marked as templates. Generated cURL commands are illustrative only; normal consent and API-scope protections apply if an operator runs a request separately.

Examples are synthetic contract fixtures, not captured workspace responses, not verified execution plans, and not permission to execute a mutating operation.


## Hardware snapshot history (R111)

Hardware history is disabled by default and stores only explicit point-in-time captures in the active workspace's `.axiom/hardware-snapshots.json`.

- `GET /api/workspace/hardware-snapshots` lists records and the current opt-in/retention settings. It does not probe hardware.
- `PUT /api/workspace/hardware-snapshots/settings` configures `enabled`, `max_snapshots` (1–100), and `max_age_days` (1–3650).
- `POST /api/workspace/hardware-snapshots` captures one snapshot and returns HTTP 409 until opt-in is enabled.
- `DELETE /api/workspace/hardware-snapshots` clears retained records while preserving the selected enable/retention settings.

CLI equivalents are `axiom system snapshots enable|disable|capture|list|clear`; use `--yes` for destructive CLI clear. The Dashboard exposes the same controls. No background or periodic sampler is started. The allowlisted record contains OS, architecture, CPU cores, system RAM, GPU/VRAM and CUDA availability only. It excludes hostname, usernames, machine IDs, network identifiers, filesystem paths, environment values, credentials, model/dataset content and arbitrary detector fields.

The store rejects symlinks, future/malformed schemas, unknown fields and oversized documents; updates are serialized with a file lock and atomic replacement. A newly created POSIX metadata directory uses mode `0700`; the snapshot file uses mode `0600`. An existing shared `.axiom` directory is not chmodded as a side effect. Snapshot fingerprints are SHA-256 content identifiers, not signed attestations or proof of hardware performance.


## Point-in-time engine telemetry (R112)

`GET /api/engine/telemetry` returns the current local system/process resource snapshot, available accelerator memory/allocator counters, loaded-engine state and free/total capacity for trusted model-storage roots. Root labels are returned; absolute paths are not. The response contains no prompt text, generated output, model paths, environment values or credentials.

The Runtime panel exposes this snapshot and the resource monitor. Sampling is off until the user explicitly starts it and ends when stopped or when the page is left. With persistent workspace history disabled (the default), the browser keeps at most 120 samples in tab memory. An operator may opt in to workspace persistence; allowlisted history is then retained in `.axiom/resource-telemetry.json`, bounded by a configurable sample count (1–500) and age (1–3,650 days). The store excludes process IDs, device/model names, model paths, generation details, prompts, outputs, environment values, credentials and network identifiers. JSON/CSV export and clear remain explicit user actions.

The CLI `axiom engine telemetry --json` returns a point-in-time JSON sample. `--watch` explicitly opts into a bounded sample run (`--interval-seconds 0.5..60`, `--samples 1..300`) and may write JSONL to a new `--output` path; existing files are never overwritten. Output files must only be created in operator-controlled locations.


## Benchmark-linked resource trends (R113)

After each successful native AXIOM Engine benchmark, the Runtime page requests one point-in-time resource sample immediately before and after the measured run. The last 20 benchmark-linked records are kept in browser memory only and shown as four trend charts: system CPU after the run, process RSS change, system RAM used change, and device allocator change. The chart labels each benchmark with its model/device/time context.

A missing value remains null and is displayed as `Not reported`; the UI does not interpolate or invent metrics. Before/after deltas are host-wide measurements, not exclusive attribution to the benchmark, because other processes may use resources concurrently. Warm-up and failed/cancelled benchmark attempts do not generate history entries. No prompts or generated responses are recorded by the resource-history component.
 
## Telemetry export, clear and privacy controls (R114)

The Resource Monitoring panel offers browser-memory-only JSON and CSV exports, an explicit clear-history action, and export privacy switches for CPU, system RAM, process RSS/thread and device/allocator fields. The selected categories are projected into the export rather than mutating the live API response. Process IDs are never exported; disabled categories are omitted (JSON uses null for the category and CSV omits its columns). Prompt/response content, model paths, environment values and credentials are always excluded. Exports are created locally by the browser and are not uploaded to AXIOM or a cloud provider.


## Persistent resource telemetry history (R139)

Persistent resource sampling is **disabled by default**. The Runtime page offers a separate opt-in for the current workspace, with an explicit sample-count limit (1–500; default 120) and age limit (1–3,650 days; default 30). Sampling still begins only after the operator selects Start and stops when monitoring is stopped or the page is left.

- `GET /api/engine/telemetry-history` reads retained history and settings without probing hardware or creating the store.
- `PUT /api/engine/telemetry-history/settings` enables/disables persistence and applies count/age retention.
- `POST /api/engine/telemetry-history` captures one current resource sample only when persistence is enabled.
- `DELETE /api/engine/telemetry-history` clears sample records but preserves the explicit opt-in and retention settings.

The workspace store is `.axiom/resource-telemetry.json` with a versioned schema, a 4 MiB file limit, atomic replacement and a lock. Unknown/future schemas, malformed records, unsupported fields, invalid fingerprints and symlinked paths fail closed; POSIX files use owner-only permissions. The store persists only CPU, RAM, process RSS/thread counts, device memory availability, and limited loaded-runtime/device allocator state. It deliberately excludes process IDs, model/device identity strings, model paths, disk roots, architecture labels, generation metadata, prompts, generated content, environment values, credentials and network identifiers.

Disabling persistence stops new writes but does not silently delete previous samples. Use Clear history to remove retained records; this preserves the configured opt-in state. Exports are explicitly created by the browser and are not uploaded by AXIOM. A JSON export identifies the source as `browser-memory-only` or `workspace-persistent` in its retention metadata. This is local resource history, not a remote monitoring or alerting service.
