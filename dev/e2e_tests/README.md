# Leasing e2e harness (developer tests)

## Remote external access through real LiteLLM

```bash
PYTHONPATH=. python dev/remote_external_e2e.py
```

This CPU-only test uses an isolated Compose project, a real pinned LiteLLM
image and a local mock upstream. It checks external access without a lease or
an upstream readiness generation, actual gateway inference with the configured
upstream credential, inference during controller loss, restart idempotency and
remote `run` preserving exit status 7. It removes only its own Docker resources
and prints the temporary artifact directory containing `result.json`. Credential
values remain in private files and are excluded from the report.

## Remote service against real K3s/KubeAI

`dev/kubernetes_service_e2e.py` exercises an isolated, initially quiescent
namespace in an already prepared cluster. It starts/stops its own remote
control service with temporary configuration/data and removes only its managed
test Models/leases. It never installs K3s or deletes a namespace. Do not use a
namespace shared with an existing infer-stack authority.

For a CPU simulator, build the minimal image context:

```bash
bash dev/e2e_tests/kubeai-mock/build.sh
```

Make that image available to every participating node's container runtime
(for example, save/import it into a disposable K3s node's `k8s.io` image
namespace). Install the KubeAI chart in the dedicated namespace using
`dev/e2e_tests/kubeai-service-values.yaml`, plus your chosen reachable service
configuration. The mock supplies the module entrypoint KubeAI expects and
request latency for its proxy-load autoscaler; it does not perform inference.

```bash
PYTHONPATH=. python dev/kubernetes_service_e2e.py \
  --kubeconfig /absolute/path/test-kubeconfig \
  --namespace infer-stack-service-test \
  --base-url http://127.0.0.1:8000/openai/v1 \
  --check-scaling --timeout 180
```

The run checks node inventory, audit recovery, bundle generation, two ready replicas under concurrent load,
inference during service loss, restart idempotency, reclaim, return to zero,
GC preservation of an on-demand Model, wake and explicit eviction. Preserve
the printed artifact directory's `result.json` and `server.log`. A timeout can
leave cleanup incomplete; inspect the dedicated namespace before repeating.

Add `--postgres-dsn-file /absolute/path/private-test.dsn` to exercise a disposable
PostgreSQL database. The harness creates/drops only a uniquely named test schema
and retains restart state within the run. It needs `infer-stack[postgres]` and
schema-creation privileges; use a dedicated test database because service locks
are database-wide. The token and per-run DSN artifacts are private. CPU/mock
results prove control/lifecycle wiring, not GPU, model quality or energy.

The short autoscaler interval/window in this fixture make scale-down acceptance
bounded. A Model's scale-down delay alone does not override KubeAI's default
ten-minute averaging window.

**This is a developer harness, not a unit suite.** It lives in `dev/` (not
`tests/`) on purpose: it stands up real docker/GPU/LiteLLM and is meant to be run
by hand on a serving host (yardrat), produce a report, and let us see what
breaks — efficiently and ergonomically. The polished, always-run, no-side-effect
checks stay in `tests/`.

It is the executable companion to `dev/leasing-test-plan.md` (the copy-paste
runbook). Same scenarios, but here the harness runs them, asserts the wiring, and
writes one self-contained report you can `rsync` back.

## Run it

```bash
# on yardrat, with the infer-stack venv active:
cd submodules/infer-stack/dev/e2e_tests

./run.sh                 # non-serving tiers (no GPU, no image pulls)
./run.sh --gpu           # + real serving on GPU 0 (vLLM + Ollama)
```

Then rsync the printed results dir back; I review `report.md`.

### Before `--gpu` (one-time, so timeouts reflect logic not 10GB pulls)

```bash
docker pull vllm/vllm-openai:v0.30.0-cu129
docker pull ghcr.io/berriai/litellm:v1.82.3-stable
docker pull ollama/ollama:latest
```

Model weights download lazily on first `acquire` (not pre-pulled): SmolLM2 135M
/ 360M, plus Qwen2.5-0.5B for the `noblip` swap tier (~1 GB, a 3rd distinct
model). The `noblip` group also needs **2 GPUs** (it skips otherwise).

GPU tiers assume **GPU 0 free**. Placement now uses **every** GPU by default —
including yardrat's display-attached **GPU 1** — so the both-GPUs / GPU-1-pin
tiers need no special flag (set `config set skip_display_gpus true` to exclude
the display GPU; `60_dedicated_f5` probes placement on a busy box).

## What runs

| tier | `--gpu`? | what it proves |
| --- | --- | --- |
| `01_environment` | always | infer-stack imports, docker compose v2, (gpu) nvidia runtime |
| `10_dryrun` | no | acquire→leases→env-file→release on the null backend; bundles |
| `20_ergonomics` | no | `paths`, `config paths leasing`, `status`, `secrets`, day-2 fallback |
| `30_negative` | no | unknown endpoint / kubeai / missing catalog fail *friendly* (no traceback) |
| `40_single_vllm` | yes | acquire a vLLM model, real chat completion, day-2 `ps`, release |
| `45_both_gpus` | yes | `--include-display-gpus` spreads two models across GPU 0 + GPU 1 |
| `50_coalescing` | yes | two leases on one model → one group (demand 2), one container |
| `60_dedicated_f5` | yes | a dedicated group needs its own GPU; placement on a busy box |
| `70_ttl_reclaim` | yes | short TTL expires; reclaim:stop group reclaimed |
| `80_run_wrapper` | yes | `run -- <cmd>` injects env, releases on exit, propagates exit code |
| `85_ollama` | yes | ollama daemon lazy pull/warmup + chat through the gateway; Open WebUI gets both the gateway (OpenAI) and the daemon (native Ollama) connections |
| `86_ollama_lean` | yes | `--no-litellm`: no gateway, Open WebUI wired straight at the daemon's native API, tag still pulled, chat hits the daemon directly, `status` shows the UI URL |
| `88_gpu_pinning` | yes | pin an ollama daemon to **GPU 1** (`--include-display-gpus`): device-reservation `device_ids=[1]`, no host-index `CUDA_VISIBLE_DEVICES`, and it runs ON the GPU (not a CPU fallback) |
| `90_concurrency` | yes | two racing acquires; file lock keeps the compose file valid |
| `91_queue` | yes | `acquire --queue`: a second dedicated group queues behind a busy GPU and lands when it frees; a no-free-GPU queue times out and rolls back (no phantom lease). Pins to GPU 0 via `--allowed-gpus 0` for deterministic contention |
| `92_gc` | yes | `infer-stack gc`: a leaked (TTL-expired, never-released) lease is a no-op before TTL, reclaimed + its stop-policy group torn down after; plain `gc` leaves an idle keep-warm model, `gc --evict` tears it down |
| `93_noblip_swap` | yes (2 GPUs) | LiteLLM no-blip across a model swap: two models on two GPUs, a process hammers one continuously while the other is released and a third model is brought up on the freed GPU — asserts **zero** failed requests and an unchanged litellm container id. Skips if `<2` GPUs |
| `99_cleanup` | always | release stragglers + `down` the project (never leak containers) |

### Running logical groups

Tiers are bucketed into groups so you can iterate on one area without running
everything (run-all is still the default — just `./run.sh --gpu`):

```bash
./run.sh --list-groups            # show the groups and their tiers
./run.sh --gpu --group vllm       # only the core vLLM serving group
./run.sh --gpu --group 'queue noblip'   # two groups at once
./run.sh --gpu --skip-group ollama      # everything EXCEPT ollama
./run.sh --gpu --only '40 50'     # ad-hoc by prefix (still supported)
```

| group | tiers | what |
| --- | --- | --- |
| `smoke` | 10 20 30 | fast, no-GPU: dry-run, ergonomics, negative cases |
| `vllm` | 40 45 50 60 70 80 90 | core vLLM serving, placement, concurrency |
| `ollama` | 85 86 88 | ollama daemon pull/warmup, lean, GPU pinning |
| `queue` | 91 92 | admission queue (`--queue`) + `gc` reclaim |
| `noblip` | 93 | LiteLLM no-blip across a model swap (needs 2 GPUs) |

`01_environment` and `99_cleanup` always run (the bookends). GPU groups need
`--gpu`; without it their tiers just record skips. Adding a tier? Put its prefix
in the right group in `expand_group()` in `run.sh`.

GPU tiers are isolated: before each serving tier the runner tears down the
`infer-stack` compose project **and wipes the ledger**, so a leftover group from
one tier can't hold the only usable GPU and starve the next. Long-running steps
(model cold-starts) print a `… still running (Ns)` heartbeat every 20s so they
don't look hung.

## Stuck run? `cleanup.sh`

If you Ctrl-C mid-run (or a box is left with leftover containers), reclaim it:

```bash
./cleanup.sh                    # down the 'infer-stack' compose project + stragglers
./cleanup.sh --wipe-ledger DIR  # + wipe the ledger under a run's results/<ts>/infer-stack-data
```

The compose project is always named `infer-stack`, so the teardown works without
needing the original run's data dir.

## The report

`run.sh` writes a timestamped dir under `results/` (gitignored):

```
results/<ts>/
  report.md            # READ THIS — summary, wiring axes, failures w/ log tails
  results.jsonl        # one machine-readable record per step
  environment.txt      # host / docker / nvidia-smi capture
  logs/<section>.<step>.log   # full combined output of every step
  infer-stack-data/    # the run's ledger + rendered compose/litellm/.env (gpu)
```

`report.md` groups results into the three axes the harness is checking:
**Correctness** (does it serve / coalesce / release), **Efficiency** (one
container per shared model, reclaim, concurrency), **Ergonomics** (`paths` /
`secrets` / `status` / env-file / day-2 wrappers). Failures are surfaced first
with their log tails so a single file tells you what broke and where.

## Knobs

| flag | effect |
| --- | --- |
| `--gpu` | enable the serving tiers |
| `--only '40 50'` | run only those numeric prefixes (+ cleanup) |
| `--group NAME` | run a logical group (e.g. `vllm`); space-separate for several |
| `--skip-group NAME` | run everything except a group (e.g. `ollama`) |
| `--list-groups` | print the groups and their tiers, then exit |
| `--keep-running` | don't `down` the compose stack at the end |
| `--keep-data` | (no-op placeholder; data dir is always kept inside results) |
| `--data-dir DIR` | use an explicit `INFER_STACK_DATA_DIR` |
| `--results DIR` | write the report somewhere other than `results/<ts>` |
| `--catalog PATH` | use a different catalog than `catalog.yaml` |

Each run uses a fresh `INFER_STACK_DATA_DIR` inside its results dir, so runs are
independent and the ledger/compose artifacts travel with the report.

## Live Breeze / dual-GPU llama.cpp workload validation

On the real local Compose host, with two pinned Breeze endpoints and three
pinned llama.cpp endpoints (first GPU, second GPU, both GPUs), run:

```bash
python -m dev.e2e_tests.workload_gpu --slot default --apply \
    --breeze BREEZE_FIRST BREEZE_SECOND \
    --qwen QWEN_FIRST QWEN_SECOND QWEN_DUAL --benchmark
```

Use the actual local aliases; the harness reads physical GPU pins and the
speech gateway URL from the configured catalog. `--apply` authorizes temporarily
replacing the selected standing workload. It rejects any other active lease or
initial slot containing unrelated endpoints before changing anything. It checks
the mixed workload, dual-GPU Qwen, and (with `--benchmark`) serial native Qwen
performance sweeps. Add `--repeat-breeze` for single/dual/single speech-pool
transitions. Omit `--benchmark` for only the live readiness and placement tests.
There are no prompts, parallel terminal commands or manual sampling steps.

The harness samples all host GPU memory and negotiated links throughout startup
and serving, checks actual Docker reservations and container continuity, and
associates CUDA process memory with the corresponding container. When available,
numeric llama.cpp model-buffer diagnostics add evidence about actual model
placement; CUDA memory alone is not proof of the layer distribution. It records
sampled minimum free VRAM rather than declaring an unmeasured desktop headroom
requirement. The benchmark uses the existing durable ledger and report archive.

A test attempts to restore the original endpoint set (not the original warm
containers or jobs) on success or failure. A failed restoration is reported;
Ctrl-C/host failure cannot guarantee recovery. Do not run this against a slot
serving important traffic. The printed hyperlink opens the results directory. `workload-results.zip` contains the
structured test results, sampled telemetry, and any benchmark archive or partial
ledger. It does not contain environment files, raw Docker logs or a catalog
copy. Raw operational diagnostics remain on the local terminal.

### Speed/context frontier

After the placement smoke test has passed, use `--performance-sweep` instead
of `--benchmark` to skip the smoke tests and run a transient Qwen speed/context
matrix. The generated native suite checks single-card context capacities of
32, 64, 128, 192 and 256 Ki tokens, dual-card layer splits, selected F16 cache
variants, two asymmetric splits, and an experimental matched 64 Ki F16 tensor
split. `--fit off` is required for that last case. Unsupported cases may fail;
the native runner retains its partial observations. The selected standing
workload is restored in the same cleanup path. The local suite is not copied
into the shareable archive; resolved public options identify its variants.
The default performance sweep has one repetition with three prefix phases,
512 generated tokens, and six prompt lengths (cases that cannot fit a target
skip it). Use `--repeats` or `--contexts` to refine later measurements. No
persistent endpoint definitions are added. This measures serving performance,
not answer quality or guaranteed desktop headroom.

### Short screening study

Prefer `--performance-screen` for exploration after obtaining a first-GPU
128 Ki Q8 baseline. It samples six variants, beginning with the other single
GPU and dual-GPU layer split, then the larger allocation, matched F16
layer/tensor pair, and one asymmetric split favoring the second single-GPU
profile. It defaults to 8,192 and 28,672 input tokens, 512 generated tokens,
one repeat, and the native three prefix phases. The screen probes configured
capacity, not near-full-context usability.

`--screen-budget` (default 900 seconds) limits native benchmark wall time.
The screen also caps per-case acquisition at 180 seconds and request timeout
at 90 seconds. The parent signals the child once at the budget or Ctrl-C,
waits for cooperative lease cleanup and partial export, and then restores
the original slot. Cleanup/restoration can extend past the budget; there is
no forced kill. Partial coverage is reported explicitly in `result.json`.
No need to watch GPU state or run commands during the test.

To stop a pre-budget harness already running a native benchmark, run
`python -m dev.e2e_tests.stop_workload_benchmark REPORT_DIR`. The Linux helper
identifies the benchmark by its exact results/archive arguments and workload
parent, signals only that child, and waits for the wrapper to finish cleanup
and restoration. It does not release arbitrary leases or interrupt a new
campaign. The old harness may report failure on intentional cancellation.

After the initial screen, use `--performance-screen --screen-stage refine`
for five matched layer-split configurations: asymmetric 128 Ki F16 and Q8,
automatic 128 Ki F16, the second GPU's 128 Ki Q8 control, and asymmetric
192 Ki F16. The default input lengths are 8,192, 28,672 and 57,344 tokens.
It uses the same time budget and evidence/restoration path. This samples
configured capacity; a separate near-full-context test is still needed for
finalists. The summary counts completed native case IDs, not just profiles.


### Near-full-context screen for long interactive sessions

Use `--performance-screen --screen-stage long-session` when sustained decode
and incremental prefill at high context occupancy matter more than short-prompt
peak throughput. The three cases are automatic dual-GPU layer splitting at
196,608 context with Q8 and F16 KV caches (matched precision comparison), then
single second GPU at 131,072 with Q8 (mixed-workload alternative). Neither
precision is a requirement. The dual source must not have a forced split ratio.

The default targets are 147,456 and 98,304 prompt tokens, in that order, with
512 generated tokens and one repeat. These approximate 75% of the larger and
smaller capacities; the larger cases also share the smaller target for a
matched-input comparison. The single-GPU case skips the larger target. Fresh,
identical and extended-prefix requests distinguish full prefill from cached
and incremental serving. This is a synthetic proxy for long sessions, not a
multi-turn agent or compaction benchmark; reported token counts and cache hits
are the evidence of actual occupancy and reuse. The per-request deadline is
240 seconds to accommodate long fresh prefill. Acquisition stays capped at
180 seconds and the independent 900-second screening budget still applies.
Partial coverage is preserved and the original standing workload is restored
through the existing cleanup path. No catalog entries are created.
