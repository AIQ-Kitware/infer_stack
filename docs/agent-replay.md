# Private agent replay experiments

The existing `benchmark run` measures synthetic performance and cache reuse.
`experiment replay` instead measures generation behavior on a captured, real
Chat Completions or Anthropic Messages request. In particular, a long-context agent can repeatedly
announce an intended action without issuing its tool call. A replay corpus
makes that behavior investigable without reproducing the entire agent run.

This is a separately invoked experimental subsystem, not an autonomous agent,
serving policy, loop-abort mechanism, or weight editor. It uses an explicitly selected running chat or Messages endpoint; acquire the desired endpoint first. Prefer an explicitly leased
experimental endpoint or a dedicated GPU for replay sweeps: replay is serial,
but can still contend with production traffic when you choose a shared endpoint.
It does not acquire, release, restart, or reconfigure deployments. There are no changes to the
normal benchmark ledger, model defaults, or the Pi/GLLA configuration.

## 1. Capture the actual inference requests

On the host where Pi runs (the agent VM in particular), start a loopback-only
recorder. Set `UPSTREAM` to the actual existing inference base URL, including
`/v1`. Use the existing gateway URL if that is how Pi normally calls the model.

```sh
infer-stack experiment replay record --upstream "$UPSTREAM" --port 14043
```

Point Pi's OpenAI-compatible provider at `http://127.0.0.1:14043/v1` while
keeping the same model alias, API key and other request settings. The recorder
forwards the client's Authorization or x-api-key header by default. If the upstream key
must differ, set an environment variable and pass its name with `--api-key-env`.
Never put keys in command arguments or base URLs.

For Claude Code, set the Anthropic base URL to the recorder's root,
`http://127.0.0.1:14043` (without `/v1`), keeping its existing model and
authentication. The recorder must be reachable on the client's loopback
interface: run it on the client machine/VM or use a trusted local tunnel.
A managed launcher that hardcodes its URL must be configured separately.
Starting the recorder does not modify any harness configuration.

The endpoint URL is required explicitly: no fallback to the normal gateway.
The recorder supports GET `/v1/models` and JSON POST `/v1/chat/completions`,
`/v1/messages`, and `/v1/messages/count_tokens` (Messages also accepts
`?beta=true`). Messages requests preserve the native path and the
`anthropic-version` and `anthropic-beta` headers. No protocol translation is
performed. Model-list and token-count probes pass through without being
recorded. With `--keep all`, nonstreaming generation requests are retained as
`request_only` cases: their bodies can be inspected, but their response and
replay metrics are not retained. Otherwise nonstreaming requests pass through.
Responses, embeddings, administrative routes, arbitrary query strings and
other custom gateway headers are not supported. The recorder is for a
trusted single-user host/VM; it is not an authentication boundary or a public
reverse proxy. It binds only to IPv4 loopback, rejects browser-originated
requests and foreign Host headers, and does not follow upstream redirects.

By default it retains cases with flagged repetition in an exposed reasoning
stream, an output-length finish, or a failed/incomplete upstream stream. This
also captures loops that eventually produce a valid tool call. Add `--keep all`
for a short control collection containing successful non-looping generations.
All streamed requests are written while in progress; noninteresting cases are
removed after their stream ends. A killed recorder can leave an unfinalized
case; its request is still useful for replay. JSON requests larger than 64 MiB
are rejected. Graceful recorder shutdown drains in-flight requests before
closing the store; this can take as long as the remaining inference request.

Each capture or replay root has a default 2048 MiB retained **payload** budget
(`request.json` + `response.sse`, including previously retained files and
partial traces). Manifests, reports and filesystem overhead are additional.
Use `--max-storage-mib` to change it. At startup the experimental store scans
its retained payload sizes; a root has one writer process and thread-safe
reservations. Do not edit or delete captures while its writer is running.
A root already over its limit can still be inspected, but cannot admit new
payloads. No retained evidence is automatically evicted to create space.
If storage fills or fails during capture, the recorder warns and continues
forwarding the upstream response without further recording. Partial traces
carry `capture_status` when a manifest can be written, otherwise appear
unfinalized. The replay runner stops on failed capture and exits nonzero.
These limits govern research artifacts, not model output length.

**Privacy:** The private capture directory contains full prompts, messages,
tool schemas, tool results and model-generated reasoning/text, which may
include proprietary code or secrets. HTTP authentication headers are not saved; only the Messages protocol-version
and beta headers are retained,
but the recorder cannot redact secrets embedded in request or SSE content
without changing the experiment. Keep it outside repositories, shared storage,
public logs and normal `benchmark export` ZIPs. New case directories are mode
0700 and their files are mode 0600 on POSIX. The default is
`~/.local/share/infer_stack_experiments/replay/captures` (or the corresponding
`XDG_DATA_HOME` path). `INFER_STACK_EXPERIMENT_DIR` changes the experimental
base only; captures and runs are beneath its `replay/` directory. Neither
`INFER_STACK_DATA_DIR`, `INFER_STACK_CONFIG_DIR`, nor ordinary path overrides
are consulted. `--output` selects a private capture or run root explicitly;
preexisting roots must belong to the current user and be inaccessible to group
and other users (e.g. `mkdir -m 700 /path/to/private-root`). Use a local Linux
filesystem, not a shared repository or network filesystem. Only replay traces against an endpoint trusted with all their contents.

## 2. Find candidate loops

```sh
infer-stack experiment replay inspect
infer-stack experiment replay inspect --json
infer-stack experiment replay inspect /path/to/case-directory
```

Each retained case has `request.json` (the exact received JSON body),
`request_protocol.json` (noncredential route metadata, including for unfinished
captures), `response.sse` (the decoded upstream SSE bytes, if the upstream returned SSE),
and `manifest.json` (final status, request SHA-256, optional run label and
observations). Unfinalized cases can be inspected from the available bytes.
The inspect command prints metrics, not raw prompts or outputs. An HTTP error
body is passed to the original caller but not retained in the capture.

Metrics distinguish the exposed `reasoning_content` / `reasoning` fields
from ordinary output. Repeated case-folded word trigrams are measured in
sliding 64- and 256-word windows with stride 16. The maximum duplicate fraction
and first window exceeding 0.45 are heuristics, not a model-aware proof of
looping, and the window start is not an exact onset token. Long productive
mathematical proofs can contain repetition too. Judge the actual trace and
include non-looping controls; do not equate less repetition with better
mathematics. If the server hides reasoning or emits it as ordinary content,
there is no reliable separate reasoning measurement.

Only report token counts when the upstream reports them; word/character
counts are not model-token estimates. TTFT and time to the first tool delta
are measured at SSE receipt, not necessarily at the server's generation
boundary. Tool arguments fragmented across events are reconstructed. A
well-formed offered tool call means the function name was among the provided
tools and the arguments parse as a JSON object; it does not certify schema
conformance, semantic correctness, or successful execution. A stream ending
with `finish_reason=length` is a completed observation, not an HTTP failure.

## 3. Inspect and compare prompts

Use the actual captured request JSON rather than asking a model to describe
its instructions. The inspection commands work offline on a case directory,
a raw JSON request (including engine-side packet captures), or a capture root
(the newest request by file modification time). The default `prompt` source
is the private capture root.

```sh
infer-stack experiment replay prompt
infer-stack experiment replay prompt "$CASE" --summary
infer-stack experiment replay prompt "$CASE" --all-messages --tools | less
infer-stack experiment replay compare "$PI_REQUEST" "$CLAUDE_REQUEST"
infer-stack experiment replay compare "$PI_REQUEST" "$CLAUDE_REQUEST" --diff --all-messages --tools | less
```

By default `prompt` shows top-level Messages system content and Chat
Completions system/developer messages, preserving text and structured block
metadata. `--all-messages` also reveals user/assistant messages, tool history,
and injected environment reminders that may not be in the system role.
`--tools` includes schemas. Comparison reports request hashes, byte/character
sizes, role counts, tool names and requested parameters; `--diff` explicitly
prints a unified diff of the selected private content. These are request-level
observations, **not** a count of rendered model tokens. Treat all such outputs
as private. Use `umask 077` before redirecting to files.

The loopback recorder captures traffic at the client-to-upstream boundary
that you explicitly configure. If upstream is LiteLLM, it records what the
client sent, not the translated engine request. For a controlled engine-side
comparison, use already captured engine-side request JSON (e.g. the decoded
HTTP bodies from a private packet capture) or a recorder explicitly placed at
that boundary. There is no privileged passive traffic capture, automatic
production routing change, or chat-template rendering in this feature.

## 4. Replay and compare

Start with a single capture and an unchanged baseline to check that the
workload fits and the backend accepts the original request:

```sh
CASE=/path/to/private/case-directory
infer-stack experiment replay run "$CASE" --base-url "$UPSTREAM"
```

For a gateway needing a key, add `--api-key-env LITELLM_MASTER_KEY` (or the
name of the actual key environment variable); that variable must be exported.
The native protocol and noncredential Messages headers are restored from a
capture's metadata. When using raw Messages JSON without capture metadata,
select `--protocol messages` explicitly (API version `2023-06-01`, no beta
headers assumed). Raw Chat Completions JSON uses `--protocol chat` or the
default. There is no cross-protocol request conversion. Only streaming
requests are replayable. `--model` explicitly selects a
different served model. `--label` can record the checkpoint revision, quantization,
KV cache precision, backend build and experimental conditions. The actual
request is saved for each trial. A label is not backend attestation.

Then run a paired experiment over identical cases and requested seeds:

```sh
infer-stack experiment replay run "$CASE" \
    --base-url "$UPSTREAM" \
    --matrix examples/experiments/qwen4-replay-samplers.yaml \
    --seeds 17,19,23 \
    --expect-tool ctx_read
```

Supply multiple case directories or chat request JSON paths as positionals to
use a corpus. Each matrix is a mapping of names to experimental request
fields. The runner keeps messages, tools, stops, and output budget unchanged
unless an allowed experimental field explicitly selects a change. Messages
supports a narrower field set (temperature, top-p, top-k, thinking,
output_config and prompt edits); `--seeds` is intentionally rejected for native
Messages because the protocol does not expose a portable seed field. Use
engine-side Chat Completions captures for paired seed experiments; repeating
native requests is not a matched-seed experiment. If necessary,
`--max-tokens` overrides the cap identically for every trial; the default is
no change. Without `--seeds`, the recorded seed (or omission) is preserved.
Requested seeds need not guarantee reproducible results. An unchanged baseline without any overrides sends the original request bytes. `--expect-tool` is an optional
name-only check; inspect actual arguments when correctness matters.

Trials run serially, in case/seed/variant order. The CLI prints content-free
aggregate metrics and a clickable private report path. Each trial directory
contains the exact request, SSE and manifest, including the source request
hash, variant and seed override. A transport/HTTP/incomplete stream failure
is recorded and yields a nonzero exit status at the end. A capture failure
stops the remaining experiment so it does not consume inference resources
without recording evidence. Looping and length finishes are measured outcomes, not runner errors. `replay inspect` can also
inspect the run directory.

To test whether instruction wording or tool selection contributes to looping,
use the same original request with an unchanged control and one explicit edit:

```sh
infer-stack experiment replay run "$PI_REQUEST" "$CLAUDE_REQUEST" \
    --matrix examples/experiments/qwen4-replay-prompts.yaml \
    --seeds 17,19,23 --plan-only

infer-stack experiment replay run "$PI_REQUEST" "$CLAUDE_REQUEST" \
    --base-url "$UPSTREAM" \
    --api-key-env LITELLM_MASTER_KEY \
    --matrix examples/experiments/qwen4-replay-prompts.yaml \
    --seeds 17,19,23
```

The paired example assumes both files contain engine-side Chat Completions
requests. `--plan-only` validates the matrix offline, prints per-trial request
hashes and sizes, and makes no network requests or writes. `system_append`
adds text to the last editable system/developer text slot (or adds a new
system instruction if none exists). `system_replacements` takes a list of
literal `find`/`replace` pairs; each must match exactly once in instruction
text, never in user or assistant history. `tools_keep` retains a named subset
of offered schemas, in original order (an empty list removes the offered
tools). It rejects unknown/duplicate names, forced tool choice and requests
with prior tool calls/results. Tool descriptions elsewhere in the prompt are
not rewritten. These are targeted edits, not general message rewriting.

`report.json` contains both pooled variant metrics and `per_source` results
keyed by original request SHA-256 and native route. Use `per_source` when
comparing Pi versus Claude; pooling unlike prompts is not a matched
comparison. For a fair test, collect fresh requests in the same repository
with the same task, model, inference parameters and output cap. A captured
conversation is not necessarily matched just because the last user message
is the same. Use independent task correctness checks alongside loop metrics.

The example sampler matrix changes one field at a time. It deliberately does
not cut the reasoning budget. For additional backend-specific experiments,
use `examples/experiments/qwen4-replay-native.yaml` only if the target build
supports those request fields. A gateway may reject, strip or reinterpret
nonstandard fields. HTTP success is not evidence of effective sampling
settings. For llama.cpp-specific tests, use the actual direct engine endpoint
when accessible and check its version and effective configuration. The replay
manifest records requested settings, not hidden backend state. Confirm the
model weights separately from KV cache precision. Cache reuse, request order,
GPU load and nondeterministic decoding can confound timing and quality; compare
multiple seeds and held-out cases, and keep those conditions controlled.

For each variant compare the fraction of exposed reasoning traces flagged,
completion lengths, tool-call outcomes, and median reasoning characters
before a tool call. The latter is conditional on a tool call occurring, so
compare it alongside tool-call rate. Check that a valid action actually
solves the intended task. For math, add independent Lean proof consumers;
this tool does not execute any generated tool calls.

## 5. Implementation boundary

The only production-side integration is the `experiment` command descriptor in
`infer_stack.cli`. Its leaf commands import implementation modules inside
`main`. The existing `benchmark` commands, ledger, deployment/lease code,
server processes, model catalog and serving defaults are unchanged.

The replay implementation uses small concrete modules, with no generic research
framework:

| Module | Responsibility |
| --- | --- |
| `stream.py` | Decode SSE framing and observe native Chat Completions and Messages fields |
| `protocol.py` | Fixed native paths and noncredential Messages metadata |
| `prompts.py` | Offline inspection, comparisons and explicit instruction/tool edits |
| `metrics.py` | Pure repetition measurements and aggregate outcome summaries |
| `store.py` | Private artifact format, writer ownership, bounded payload storage and read-only inspection |
| `transport.py` | Explicit already-running HTTP endpoint and shared stream recording |
| `runner.py` | Deterministic paired request planning and serial trial execution |
| `recorder.py` | Small local HTTP adapter over the same transport/store |

These are concrete reusable seams, not base classes or a plugin registry.
Both the live recorder and serial runner use the same `ChatEndpoint`,
`TraceStore`, `Observation` and request-format checks. The runner can be used
from Python without invoking the CLI. Framing and metric tests do not need a
live model or the serving stack. Only promote a helper to a shared package
when a second concrete consumer requires it. Do not move experimental
algorithms into production sampling or inference middleware.

Future experiments may consume existing explicit lease/endpoint interfaces;
never implement a second GPU resource manager. Keep training, steering-vector
discovery and weight editing in separate research programs with optional
dependencies. Infer-stack can launch the resulting separately named/pinned
model variants using its normal catalog interfaces. Do not require those
research libraries for `pip install infer-stack`.

## 6. What comes next

This first version is request-level replay, not a snapshot of the exact
rendered tokenizer sequence or engine KV/RNG state. It does not guarantee
that a captured prompt enters the same loop. In particular it does not append
historical thinking as a new assistant message and misrepresent that as a
byte-identical continuation. A future backend-specific extension should
record rendered prompt token IDs, generated token IDs, tokenizer/template
identity, sampler state and backend revision. It can then prefill the actual
prompt plus a selected looping prefix to measure escape probability and
remaining tokens until a verified action. Preserve token boundaries and the
original output budget; compare paired continuations with positive controls.

The same corpus should be used for adaptive anti-repetition samplers,
reversible activation interventions, low-rank weight edits and preference
adapters, evaluated against held-out productive reasoning and ordinary tool
use. Keep weight and runtime variants separately addressable, pin their
provenance, and require evidence of effectiveness before changing production
settings. No activation or weight-edit mechanism is implemented here.

Local tests: `pytest -q tests/test_experimental_replay.py` (mock HTTP streams,
not a Qwen or llama.cpp experiment).
