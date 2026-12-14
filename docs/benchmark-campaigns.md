# Portable benchmark campaigns

Use the native benchmark commands instead of writing shell pipelines to clone
catalogs, acquire deployments, gather GPU/RAM information, or zip reports.
This guide is the entry point for operators and coding agents doing model
characterization on multiple inference hosts. The [benchmark guide](benchmark.md)
describes the underlying measurement protocol and its limitations.

## Quick start: experiment with one serving parameter

On a configured Compose host with LiteLLM, this is the complete command for
the experimental Qwen4 196608-token F16 vision configuration. It uses the
bundled 128K vision profile if no local definition exists.

```bash
infer-stack benchmark run \
    qwen4-35b-a3b-unsloth-iq4-xs-128k-f16-eager-vision \
    --set runtime.max_model_len=196608 \
    --compare-vision --suite long-context --backend compose --allowed-gpus 1
```

The `long-context` preset targets 8192, 32768, 114688, 163840 and 188416
prompt tokens, up to 256 output tokens, one repeat, 7200 seconds readiness
and 3600 seconds per request. Explicit workload flags override the preset.
With both modalities there are up to 30 inference trials (plus calibration
and readiness probes). Add `--plan-only` to inspect the resolved plan and
static hardware compatibility without acquiring or launching a deployment.

The derived alias (`bench-` followed by a configuration hash) uses dedicated
sharing and normal catalog validation and lease admission. No user catalog
file is edited. The benchmark owns its lease, never releases another
client's lease, and releases/evicts its own deployment on completion. The
controller publishes the temporary definition in its recovery snapshot, then
prunes eligible derived aliases at normal campaign completion. It cannot
prune definitions with live users. A cancelled/hard-killed run or a failed
publication may leave an unused route; inspect `infer-stack routes` and use
normal route/lease cleanup. Do not manually edit the recovery snapshot.
Ordinary publication can affect the shared gateway; there is no claim of
exclusive hardware or isolation from other services.

The base endpoint keeps its existing GPU pins for ad-hoc overrides. A portable
suite drops inherited physical GPU indices (not its VRAM/other constraints).
Use `--allowed-gpus` for local selection. For ad-hoc overrides, an explicit
`--set placement.gpu_indices='[1]'` can change a base profile's local pin.
Placement preview tests an otherwise empty host; resident leases, RAM pressure,
weight admission checks and server readiness are decided at execution time.

If placement fails, the benchmark logs the ordinary controller admission
reasons locally, including conflicting GPU holders when available. Inspect
`infer-stack leases --backend compose` before releasing any existing lease;
use `infer-stack doctor` for runtime failures. The command logs at ERROR
severity through infer-stack's shared stderr logger and exits nonzero.
On a terminal the ERROR level is red; redirected stderr and `NO_COLOR`
use plain text. `INFER_STACK_LOG_LEVEL` controls operational verbosity.
Successful trial summaries, report/ZIP paths and JSON output remain on stdout.
On a compatible interactive terminal the artifact paths (including the report
directory) are clickable Rich file hyperlinks. Ctrl+click the `Live report`
when it appears or `Archive` when the run finishes; ordinary redirected output
contains only the absolute paths, with no escape sequences. Links target the
host running infer-stack, not an automatically mounted SSH filesystem.
Failure-only runs keep their diagnostic records
in the ledger, not in an automatically generated empty performance report or
ZIP. The ledger (and any explicit export) retains the failure classification
but not arbitrary admission error text, which may include private runtime
configuration. A static `--plan-only` preview is not proof that the GPU is free.

Use `--set KEY=VALUE OTHER=VALUE` or repeat `--set` for distinct fields.
For compatibility with older infer-stack versions, prefer a single `--set`
followed by all assignments: old versions silently kept only the final
occurrence. Always check the resolved options in `--plan-only`, the INFO
log, or `plan.json` when characterizing a new serving recipe. In particular,
check the configured context and both K/V cache types; the alias does not
prove that the requested recipe was applied. Repeated benchmark keys are
rejected rather than silently overwritten.

`--set` accepts one or more dotted `KEY=VALUE` assignments (YAML scalar/list/
mapping values). Supported paths include `runtime.*`, `placement.*`,
`model.source`, `model.revision`, `model.dtype`, `model.quantization`,
`supports_vision`, `reasoning_efforts`, `max_output_tokens`, and
`vision.projector` (URL/path or null to disable), with optional `vision.cpu`.
Quote shell metacharacters. A metadata-only model quantization change does not
change a custom GGUF launcher's actual artifact URL; change the launch recipe
as appropriate. Overrides always pass through regular catalog validation.

## Distribute a suite instead of a script

The runnable [Qwen4 example](../examples/benchmarks/qwen4-vision-context.yaml)
compares two context capacities and two K/V precisions, with paired text and
image workloads. Some variants are experimental, not measured recommendations.
Distribute the YAML to participants on the same infer-stack version. On each
configured host they run:

```bash
infer-stack benchmark run --suite qwen4-vision-context.yaml --backend compose
```

For the checked-in example, use
`--suite examples/benchmarks/qwen4-vision-context.yaml`. Participants may choose
local GPU indices with `--allowed-gpus`. They return the ZIP printed on the
`Archive:` line. No manual collection or import step is required for bundled
recipes. `--plan-only` prints local compatibility and can help plan long runs.

Suite v1 is plain YAML with `schema: infer-stack-benchmark-suite/1`, `name`,
`endpoints` (one or more profile names or mappings), optional `catalog`,
`workload` and `execution`:

- `profile` selects a local or bundled endpoint, glob, or local bundle.
  `set` supplies fixed overrides; `matrix` supplies nonempty axes. A
  `{match: other.dotted.field}` axis copies the value of another axis/fixed
  field (cycles and duplicate assignments are rejected). Matrices are Cartesian
  products, with a maximum of 256 distinct cases per invocation. Local aliases
  take precedence over bundled definitions. Resolved IDs preserve differences
  in actual recipes; distribute a pinned inline catalog for exact recipe control.
- `catalog` may contain an ordinary complete catalog mapping (`models`,
  `endpoints`, optional runtime hosts/bundles) for a model not bundled yet.
  The exact same catalog validation and launch machinery applies. This is
  a **trusted executable serving recipe**, not an untrusted data file: inspect
  catalog commands, images, mounts and sources before running. Pin weight
  revisions and runtime image digests where possible. The suite need not be
  imported into a persistent catalog.
- `workload` supports `type: synthetic-code-review-v1` (default), `contexts`,
  `generation_tokens`, `repeats`, `effort`, `modalities: [text]`, `[image]`,
  or `[text, image]`, `image_size`, and optional `image` file path (relative to
  the suite). `prefix_reuse` must be true for v1. All three phases run in order.
  For an image file, distribute the same image alongside the suite; its digest,
  not its payload, enters the results. The default synthetic image is blue.
- `execution` supports `timeout`, `request_timeout`, and
  `incompatible_hardware: skip` (default) or `fail`. Static incompatibility
  can be skipped; unexpected busy-host/failed-acquisition cases do not silently
  count as success. Contexts beyond the configured capacity are explicit skips.
  A case needs every non-skipped phase of every applicable target/repetition,
  a successful target for each requested modality, and successful lease release
  to count as complete. Run exit is nonzero for unsuccessful attempted cases
  or a run with zero successful trials (including an entirely skipped suite).
  A suite with successful cases and only expected static hardware skips may
  succeed; its skipped cases remain visible in the coverage.

The YAML is the workload authority; use only local execution and output flags
with a file suite, rather than mixing in ad-hoc endpoint/workload overrides.
Keep the original suite and associated inputs with the organizer.

## Results: automatic portable archives

`benchmark run` prints its run ID and durable ledger path at startup. It
creates and announces the live performance report after the first successful
trial. A measured run writes `results.zip` in the report directory by default.
`--archive ./qwen4-results.zip` specifies a predictable path,
`--no-export-archive` opts out. Existing `--results` (durable ledger),
`--output` (live report directory) and `--final-report-only` still work.
The append-only ledger remains the source of truth. The archive is generated
from it, not from arbitrary files in the report directory.

- A successful run with measurements prints `Report:` and `Archive:`
  (unless archive export is disabled) and exits zero.
- A failed/interrupted run with successful measurements retains them in a
  `Partial report:` and `Partial archive:` and exits nonzero.
- A run with no successful measurements logs an error and the diagnostic
  ledger/run ID, exits nonzero, and creates or overwrites neither performance
  report nor ZIP. An explicitly requested diagnostic export remains available
  via `benchmark export --run-id RUN_ID`, including failed and skipped cases.
  This is also how participants can return evidence of wholly incompatible
  hardware. `--plan-only` is a separate non-executing preview.

The ZIP contains `manifest.json` (schema, run IDs, completeness/state, counts,
SHA256/size for each member), `observations.jsonl`, public `plan.json`,
`coverage.json`, `configurations.json`, `summary.csv`, `report.md`, `report.html`
and `vision-comparison.csv` when applicable. It excludes raw catalog/env/lease
credentials, full launch commands, server logs, prompt and image payloads.
The public plan includes requested profile/overrides, resolved IDs, provenance,
known safe serving knobs and public pinned Hugging Face artifact URLs. Arbitrary
runtime settings are hashed, not included in full; the trusted original suite
is needed to reproduce private/custom recipes. Review before sharing: hostnames,
GPU UUIDs, hardware identifiers, public model names, image tags and user-chosen
labels are intentionally retained. This is a projection, not generic secret
redaction of arbitrary user strings. Do not embed secrets in names/URLs.

After an interrupted or earlier run, export the durable ledger:

```bash
infer-stack benchmark export --output ./benchmark-results.zip
```

Use `--run-id` to export only a particular run, or supply JSONL/ZIP paths to
export their union. Graceful interruption writes partial results automatically
if any successful trials exist; otherwise the ledger is retained for explicit
export. A hard kill may also require this explicit export. ZIP ingestion verifies the
member allowlist, sizes, checksums and observation counts; no members are
extracted or executed. Checksums detect corruption, not sender authenticity.

## Resume and aggregate

```bash
# First run (writes a predictable archive path):
infer-stack benchmark run --suite examples/benchmarks/qwen4-vision-context.yaml \
    --backend compose --archive ./qwen4-results.zip
# Resume on the same machine and same GPU selection:
infer-stack benchmark run --suite examples/benchmarks/qwen4-vision-context.yaml \
    --backend compose --resume ./qwen4-results.zip --archive ./qwen4-resumed.zip
```

Resume reuses only complete attempts with matching campaign intent, resolved
endpoint identity, infer-stack version, and identified machine/GPU pool. Missing
machine/GPU identity disables reuse. It does not reuse another host's result,
or partial successes; retries append new observations. Reused evidence is
included in the new archive. The placement pool is a scope, not a promise to
exercise every GPU in that pool. Specify one GPU if measuring each separately.

On the organizer's machine, with the returned bundles in `results/`:

```bash
infer-stack benchmark report results/*.zip --output ./campaign-report
infer-stack benchmark campaign status results/*.zip
infer-stack benchmark campaign status results/*.zip --json
```

These commands work offline (no GPU or running inference backend required).
`report` accepts mixed ZIP/JSONL inputs. Observation IDs deduplicate overlapping
bundles and conflicting IDs are rejected. Reports keep configuration identity,
hardware, workload and measurements separate, rather than averaging incompatible
observations. Coverage is grouped by intended case, machine and GPU scope;
statuses include outstanding, running-or-interrupted, skipped, failed, ok,
interrupted and reused. Attempt counts and resolved IDs make retries/recipe
drift visible. Hosts that have never sent a plan are not inferred; there is
no centralized worker or expected host roster in v1. `--campaign-id` filters
by unique prefix. Campaign coverage is also in the live HTML/Markdown report.

## Observability and limits

Existing hardware inventory, PCIe topology/link samples, GPU utilization,
power/clocks/temperature, VRAM, host memory snapshots, serving identity and
runtime image provenance are retained. Request sampling also records host-wide
CPU ticks, available memory, swap-in/out pages and major faults from `/proc`.
Summary tables show maximum per-request CPU busy percentage (excluding idle
and iowait), minimum sampled available RAM, and maximum per-request swap-page
deltas. These are system-wide, not attributable to one model. Sampling is
best effort; unknown values remain missing. No external `nvidia-smi`, `vmstat`,
`ps`, or `tar` wrapper is necessary.

The workload remains a synthetic serving performance test. It does not test
reasoning quality, visual accuracy, fully cold image encoding, or multi-user
concurrency. The text sweep precedes the image sweep. Engine-native layer
allocation, KV-cache bytes, startup substage times, per-process interference,
and integrated energy are not yet measured; use those diagnostics as a
follow-up if results need explanation, not as invented measurements. No live
remote orchestration, arbitrary executable workload plugin, or persistent
campaign database is introduced.
