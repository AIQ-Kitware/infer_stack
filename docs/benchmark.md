# Benchmarking managed inference endpoints

For transient endpoint overrides, named workloads, portable suite matrices, automatic
result ZIPs, resume and multi-host aggregation, start with
[Portable benchmark campaigns](benchmark-campaigns.md).

For multimodal requests and image workload comparisons, see [Vision-enabled endpoints](vision.md#image-aware-performance-sweep).

On a Compose host with the normal LiteLLM gateway and catalog:

```bash
infer-stack benchmark run qwen3.8-27b inkling-2-mini-maya-long
# Or select endpoint patterns (quote to prevent shell expansion):
infer-stack benchmark run 'qwen3.8-*' 'inkling-2-mini-maya*'
```

Run `infer-stack catalog endpoint list` to discover available endpoint names.
Use local or bundled endpoint names. No GPU selection or special Docker
commands are necessary. The runner acquires each endpoint using normal placement,
waits for readiness, measures it, then releases its own lease and evicts only the
newly idled deployment (even if normally keep-warm). Existing active leases are
not released; an already-shared deployment is skipped to avoid interfering with
another workload. This is not an exclusive GPU reservation: other workloads may
arrive later or run on the other GPU, which can affect shared hardware resources.
If release fails the sweep stops rather than proceeding to the next endpoint.
Ctrl-C and SIGTERM unwind through the lease cleanup; a bounded TTL is the hard
kill/host crash backstop.

The default approximate prompt targets are 1K, 8K, 32K, 64K, 128K and 160 Ki
(163,840 tokens), with up to 512 output tokens and one repeat. Each trial makes
three requests: a unique synthetic code review prompt, the identical prompt,
then the same prompt extended with additional code. The latter two measure
attempted prefix reuse, not guaranteed cache hits. Two small calibration requests
estimate tokenization costs. API usage gives the actual counts; if unavailable,
no fake token count or token throughput is emitted. Targets without configured
context headroom are recorded as skipped. Fresh means a fresh user prefix, not a
cold process or a globally flushed cache. Startup time includes image/model
preparation, lease realization, and the existing readiness generation probe.

```bash
# Short smoke benchmark
infer-stack benchmark run inkling-2-mini-maya-long --contexts 1024,8192 --generation-tokens 128
# Focus on long-context performance, optionally select one physical GPU by index
infer-stack benchmark run 'qwen3.8-*' --contexts 131072,163840 --repeats 3 --allowed-gpus 1
# Explicit effort; otherwise the endpoint's configured default is used
infer-stack benchmark run inkling-2-mini-maya-long --effort high
```

Generation uses streaming Chat Completions (or Completions for endpoints that
declare it), through LiteLLM, with temperature 0 and `stream_options.include_usage`.
Observed first/last output times include reasoning chunks when exposed by the
server. Streaming token rate is an estimate, not native-engine decode counters;
prompt tokens / TTFT is an effective ingestion metric, not pure prefill. Different
model tokenizers, stopping behavior and speculative acceptance rates affect the
comparison. This synthetic workload tests serving performance, not coding quality.
Unsupported streaming/usage and request failures are observable in the ledger.

## Long-context comparison on one RTX 3090

A serial Compose sweep on one 24 GiB RTX 3090 at PCIe Gen3 ×16 compared
Qwen4 UD-IQ4_XS with an 8-bit KV cache, Inkling 2 Mini Maya with DSpark, and
HyperQwen Huge with DFlash2. All three completed 24 requests each using
the synthetic code-review workload, with two repetitions per target and phase
and 256 output tokens per request.

Each cell shows median end-to-end tokens/s for a fresh prompt and an
appended follow-up, in that order.

| Target | Qwen4 IQ4_XS 256K | Inkling 2 Mini Maya Long | HyperQwen Huge |
|---|---:|---:|---:|
| 8K | 16.8 / 33.3 | 42.3 / 43.4 | 27.9 / 78.8 |
| 32K | 11.6 / 42.7 | 14.9 / 14.5 | 7.7 / 44.3 |
| 112K | 3.8 / 29.3 | 3.9 / 3.9 | 1.8 / 25.4 |
| 216K | 2.1 / 26.1 | 1.7 / 1.7 | 0.7 / 14.2 |

At the 216K target, fresh time to first output was 109.7 seconds for Qwen4,
149.6 seconds for Inkling, and 332.9 seconds for HyperQwen Huge. Appended
follow-ups reached first output in 0.84, 150.9, and 3.03 seconds respectively.
Qwen4 and HyperQwen reported over 221,000 cached tokens on those follow-ups.
Inkling reported zero and showed similar first-output times across all three
phases. Sampled peak device memory across the sweep was 22.7–23.0 GiB.

The base Qwen4 endpoint booted with a saved 4K context and skipped its eight
trials. The follow-up sweep below measured it with the configured 128K window.

Repeat the sweep with the three imported endpoint aliases and the selected GPU.

```bash
gpu=0
infer-stack benchmark run qwen4-35b-a3b-unsloth-iq4-xs-256k \
    inkling-2-mini-maya-long qwen3.8-27b-dbirks-hyperqwen-huge \
    --backend compose --allowed_gpus "$gpu" \
    --contexts 8192,32768,114688,221184 --generation_tokens 256 --repeats 2 \
    --timeout 7200 --request_timeout 3600
```

### Generation rate after first output

A follow-up sweep on the same GPU tested Qwen4 with a 128K F16 KV cache and
HyperQwen Long with MTP and a 150,000-token window. Both completed all 18
requests with the same output budget and number of repetitions. The table
combines the two sweeps. Each cell shows median stream tokens/s for a fresh
prompt and an appended follow-up, in that order.

| Target | Qwen4 128K F16 | Qwen4 256K Q8 | Inkling Maya Long | HyperQwen Long | HyperQwen Huge |
|---|---:|---:|---:|---:|---:|
| 8K | 34.0 / 44.9 | 28.5 / 36.3 | 119.2 / 135.7 | 60.2 / 61.6 | 100.6 / 108.5 |
| 32K | 47.4 / 39.1 | 44.4 / 47.3 | 133.7 / 120.0 | 65.7 / 66.6 | 63.2 / 67.2 |
| 112K | 41.2 / 49.2 | 25.3 / 32.0 | 95.1 / 93.8 | 62.9 / 59.8 | 30.4 / 31.5 |
| 216K | — | 25.7 / 28.6 | 78.9 / 83.0 | — | 20.8 / 17.0 |

At 112K, HyperQwen Long generated about twice as fast as Huge after first
output. Its fresh time to first output was 144.6 seconds versus 132.7 for Huge.
Inkling Maya had the highest stream rates at every target in these sweeps.
Near 216K, Qwen4 256K started an appended response in 0.84 seconds, compared
with 150.9 seconds for Inkling Maya. The stream rates use 256-token samples.
Use a representative output budget, such as `--generation_tokens 4096`, to
measure throughput over longer generations.

## Qwen4 host memory residency

On December 5, 2026, the same pinned llama.cpp and Unsloth UD-IQ4_XS
checkpoint were tested on two RTX 3090 workstations. The eager profiles use
`--load-mode mmap --lazy-mode off`, `q8_0` for both K/V and one slot. All rows
below are one repeat of the synthetic workload, 256 output tokens, rounded
streaming throughput (tokens/s). Available RAM is measured before acquisition.

| Host / Q8 context / condition | PCIe | Available RAM | Target | Fresh | Exact | Extended | Fresh TTFT |
|---|---|---:|---:|---:|---:|---:|---:|
| Toothbrush 128K, eager, pressured | Gen3 x2 | 14 GiB | 8K | 5.47 | 99.74 | 12.07 | 21.68 s |
| Toothbrush 128K, eager, ample | Gen3 x2 | 92 GiB | 8K | 104.58 | 104.31 | 100.98 | 3.08 s |
| Namek 256K, eager, pressure changing | Gen3 x16 | 24 GiB | 8K | 27.91 | 94.84 | 44.44 | 8.45 s |
| Namek 256K, eager, ample | Gen3 x16 | 133 GiB | 8K | 97.84 | 97.98 | 97.72 | 3.12 s |
| Namek 256K, eager, ample | Gen3 x16 | 133 GiB | 216K | 39.85 | 39.79 | 39.65 | 104.53 s |

Namek's final appended 222,188-token prompt reused 221,341 tokens, reached
first output in 0.83 s and generated at 34.93 tok/s end to end. Sampled peak
VRAM was 23,196 MiB (22.65 GiB), versus 21,258 MiB for Toothbrush's 128K
profile. Namek's earlier eager run released a VM mid-benchmark, so its
216K numbers cannot be treated as a constant-pressure control. Toothbrush's
low-pressure run does not establish performance with its resized VM active.

The same-machine evidence supports host memory residency as the dominant
observed bottleneck, not sustained PCIe bandwidth saturation. The machines
and configured context sizes differ, so this is not a controlled PCIe-width
comparison. Neither the minimum host RAM requirement nor the independent
benefit of eager over lazy mode at low pressure is established. Eager loading
was not enough at high pressure. The long-context drop remains an attention/
runtime investigation, not proof of one particular kernel bottleneck.

Future ledger records include `host_memory_before_acquire`,
`host_memory_after_acquire`, `host_memory_before_trial`, and
`host_memory_after_trial` snapshots (KiB) with available RAM, total RAM,
shared/cache memory and swap counters when supported. Older records may not
have these fields. They describe changing host conditions, not serving
configuration identity; compare observations with similar memory conditions
rather than blindly aggregating them. See the
[developer journal](../dev/journals/gpt-6.2-qwen4-memory.md) for run details.

## Qwen4 196k F16 eager on Namek

On December 7, 2026, a 196608-token F16 K/V eager configuration completed all
15 trials on Namek's RTX 3090 (observed PCIe Gen3 x16). The same pinned
UD-IQ4_XS weights and llama.cpp image were used as for the earlier eager Q8
experiments. Acquisition took 40.8 s; peak sampled GPU memory was 23,170 MiB
(22.63 GiB). The synthetic-code-review-v1 workload used one repeat per phase,
256 completion tokens, temperature 0 and no explicit reasoning effort.
Each throughput/TTFT cell is fresh / exact-prefix / extended-prefix.

| Target tokens | Stream tok/s | TTFT (s) |
|---:|---:|---:|
| 8192 | 84.25 / 83.95 / 85.23 | 5.33 / 0.13 / 0.75 |
| 32768 | 80.66 / 80.62 / 81.89 | 21.77 / 0.15 / 0.79 |
| 114688 | 74.58 / 73.27 / 74.44 | 79.03 / 0.22 / 0.91 |
| 163840 | 69.26 / 69.00 / 69.45 | 116.36 / 0.28 / 0.95 |
| 188416 | 67.79 / 69.18 / 70.37 | 135.37 / 0.32 / 1.07 |

The largest extended-prefix request had 189,340 input tokens, of which
188,496 were reported cached. At 8K, the earlier 256K Q8 eager run on Namek
streamed 97.84 tok/s fresh with a 3.12 s TTFT, versus 84.25 tok/s and 5.33 s
for this F16 run. Peak sampled VRAM was similar (22.65 versus 22.63 GiB).
This is a comparison of complete configurations, not a controlled precision
experiment: context allocation differs, and the F16 export does not contain
contemporaneous available-RAM or swap measurements. Neither reasoning quality
nor long-generation reliability was tested. The
[developer journal](../dev/journals/gpt-6.2-qwen4-memory.md) records the
report identity, measurements and reproduction command.

## Qwen4 128K F16 vision on Toothbrush

On December 7, 2026, `qwen4-35b-a3b-unsloth-iq4-xs-128k-f16-eager-vision`
completed all 18 measured trials under one acquisition (37.5 s) on Toothbrush
GPU 1, an RTX 3090 at observed PCIe Gen3 x2. The server used the pinned
UD-IQ4_XS model and F16 projector, 131072-token allocation, F16 K/V and eager
mmap. The paired benchmark ran text first, then image+text with a fixed
512x512 PNG, matched approximate total input tokens, one repeat per phase,
256 output tokens, temperature 0 and no explicit reasoning effort.

Each cell is text / image, from the same vision-enabled deployment.

| Target | Phase | TTFT (s) | Stream tok/s | End-to-end tok/s |
|---:|---|---:|---:|---:|
| 8192 | fresh | 3.183 / 3.258 | 93.58 / 98.45 | 43.22 / 43.66 |
| 8192 | exact-prefix | 0.130 / 0.140 | 102.16 / 97.43 | 96.90 / 92.81 |
| 8192 | extended-prefix | 0.504 / 0.535 | 101.33 / 101.63 | 84.34 / 83.72 |
| 32768 | fresh | 13.001 / 13.200 | 97.97 / 95.94 | 16.39 / 16.13 |
| 32768 | exact-prefix | 0.138 / 0.140 | 93.38 / 96.96 | 88.80 / 91.93 |
| 32768 | extended-prefix | 0.547 / 0.541 | 89.91 / 94.70 | 75.24 / 78.80 |
| 114688 | fresh | 49.134 / 49.305 | 85.06 / 84.94 | 4.91 / 4.89 |
| 114688 | exact-prefix | 0.161 / 0.162 | 86.08 / 86.99 | 81.50 / 82.39 |
| 114688 | extended-prefix | 0.647 / 0.639 | 85.20 / 84.62 | 70.07 / 69.79 |

All nine matched pairs succeeded. Median paired streaming throughput change
was +0.29%; changes with one repetition do not establish a reliable speedup
or slowdown. Peak sampled GPU memory was 23,170 MiB for text and 23,200 MiB
for image (22.63 and 22.66 GiB). Largest image prompt: 115,535 input tokens,
114,686 reported cached, 0.639 s TTFT. The two recognition checks separately
returned `red` and `blue` correctly in 0.47 and 0.34 s, respectively.

The earlier 128K F16 text-only run on the same GPU (see the journal) peaked
at 22,484 MiB and streamed 110.88 / 105.53 / 93.73 tok/s fresh at the three
targets. The vision-enabled server's text-only fresh throughput was
93.58 / 97.97 / 85.06 tok/s. The 716 MiB increase in sampled peak and the
throughput differences are comparisons across runs, not controlled estimates
of projector allocation or overhead. Available host RAM, swap activity and
layer/projector residency logs are absent from the exported report. The
paired benchmark reuses an image through calibration and all trials; it does
not measure cold image-encoding latency or multi-image/large-image cost.
The synthetic workload and color checks do not establish visual reasoning
quality. See the [developer journal](../dev/journals/gpt-6.2-qwen4-memory.md)
for the exact report identity and observations.

### Toothbrush vision context allocation sweep (December 7)

With the encoder loaded, a contemporary 128K F16 control and the 136K,
144K and 160K F16 allocations all passed 12 short paired trials under
normal workstation load. Each cell is text / image; the output budget
was 512 tokens, not the earlier sweep's 256.

| Allocated context | K / V | 8K TTFT (s) | 32K TTFT (s) | 8K stream tok/s | 32K stream tok/s |
|---:|---|---:|---:|---:|---:|
| 131072 | f16 / f16 | 3.149 / 3.234 | 13.023 / 13.063 | 102.35 / 100.13 | 96.29 / 95.40 |
| 139264 | f16 / f16 | 9.633 / 9.776 | 39.167 / 39.824 | 95.86 / 91.33 | 91.69 / 82.63 |
| 147456 | f16 / f16 | 9.591 / 9.816 | 39.210 / 39.495 | 96.36 / 95.79 | 89.99 / 90.99 |
| 163840 | f16 / f16 | 15.933 / 16.262 | 64.914 / 65.358 | 92.23 / 92.75 | 88.33 / 89.07 |
| 131072 | f16 / q8_0 | 3.097 / 3.149 | 12.635 / 12.775 | 101.56 / 104.13 | 81.70 / 82.80 |

A separate 196608 F16 vision run showed 29.06 s fresh TTFT at 8K and
702.05 s at 188416 input tokens in the supplied console. No completed
archive was supplied for that run. CPU tensor overrides were reported at
startup. Keep the fast 131072 F16 vision variant for daily use on this host.
The apparent 196608 Q8 run was actually 131072 with F16 K and Q8 V because
repeated `--set` occurrences discarded earlier assignments. The mixed-cache
row above is labeled by the resolved plan and is not evidence for 196k Q8.
The subsequent corrected Q8/Q8 benchmark is reported below.
The operator's anecdotal Q8 looping concern requires a separate behavioral
benchmark. See the [journal](../dev/journals/gpt-6.2-qwen4-memory.md) for
all measured requests, archive provenance and host pressure observations.

## Qwen4 196k Q8 vision on Toothbrush

The corrected December 7 long-context benchmark resolved 196608 tokens,
`q8_0` for both K and V, and the same pinned F16 projector. The acquisition
record agrees with the context in the plan. All 30 text/image trials and
the release succeeded on Toothbrush GPU 1 (RTX 3090, PCIe Gen3 x2). One
repeat, 256 output tokens, temperature 0, no explicit reasoning effort and
the same 512x512 synthetic image as the earlier paired test. The earlier
128K mixed-cache result is not relabeled.

Each cell is text / image from the same deployment.

| Target | Phase | TTFT (s) | Stream tok/s | End-to-end tok/s |
|---:|---|---:|---:|---:|
| 8192 | fresh | 3.223 / 3.465 | 95.34 / 93.16 | 43.28 / 41.18 |
| 8192 | exact-prefix | 0.139 / 0.136 | 96.89 / 95.72 | 91.88 / 90.89 |
| 8192 | extended-prefix | 0.514 / 0.513 | 96.53 / 93.77 | 80.74 / 78.86 |
| 32768 | fresh | 13.134 / 13.519 | 80.37 / 81.33 | 15.68 / 15.36 |
| 32768 | exact-prefix | 0.141 / 0.145 | 81.99 / 81.87 | 78.35 / 77.80 |
| 32768 | extended-prefix | 0.547 / 0.588 | 82.02 / 82.04 | 69.74 / 68.95 |
| 114688 | fresh | 50.486 / 51.829 | 56.10 / 51.44 | 4.65 / 4.51 |
| 114688 | exact-prefix | 0.178 / 0.186 | 55.71 / 53.57 | 53.65 / 51.52 |
| 114688 | extended-prefix | 0.679 / 0.704 | 55.75 / 42.30 | 48.56 / 37.93 |
| 163840 | fresh | 76.771 / 77.079 | 47.19 / 47.51 | 3.11 / 3.10 |
| 163840 | exact-prefix | 0.179 / 0.198 | 47.17 / 47.70 | 45.68 / 46.04 |
| 163840 | extended-prefix | 0.716 / 0.721 | 47.08 / 47.65 | 41.63 / 42.04 |
| 188416 | fresh | 92.475 / 91.119 | 42.86 / 43.85 | 2.60 / 2.64 |
| 188416 | exact-prefix | 0.189 / 0.190 | 42.06 / 43.73 | 40.83 / 42.40 |
| 188416 | extended-prefix | 0.756 / 0.753 | 37.61 / 43.85 | 33.87 / 38.89 |

Readiness took 20.39 s; full run elapsed 10m 44s. Maximum actual input
was 189432 tokens (image extended-prefix). Peak sampled VRAM was 23132 MiB
for text and 23162 MiB for image (22.59 / 22.62 GiB). Minimum sampled
available host RAM was 33.10 GiB; maximum per-trial CPU busy fraction
computed over its sampled interval was 84.18% (system-wide, excluding iowait).
The summed within-trial swap counter deltas were 13310 pages in and 1650 out
(~52.0 / 6.4 MiB assuming 4 KiB pages). They do not measure all startup or
between-trial activity, and are not attribution to the model.

Relative to the partial 196k F16 vision run, Q8 fresh prefill was about
7.6-9.0 times faster at matched targets, while decode at 184K was 42.86
rather than 67.8 tok/s (text). This is a comparison across runs with different
serving configurations and uncontrolled background load, not a controlled
test of the precision or projector alone. Exact and extended cache reuse
remained fast; no independent cold-image or reasoning-quality experiment
was performed. The operator prefers F16 for routine work due to anecdotal
Q8 looping. Use the measured Q8 profile when capacity is needed, not as a
claim that it is behaviorally equivalent to F16.

See [the journal](../dev/journals/gpt-6.2-qwen4-memory.md) for all
raw trial metrics and archive identities. The new profile can be benchmarked
with the native `--compare-vision --suite long-context` command; no overrides
or manual endpoint cloning are needed.

## Portable records and reports

The default append-only JSONL file is
`<infer-stack data root>/benchmark/observations.jsonl`. Use `--results PATH` to
select another file. Each record has a unique ID, run ID, schema and timestamp.
Records are appended under an advisory file lock and fsynced; files should be
local, then copied to an aggregation host rather than written by several machines
to a network filesystem. The ledger contains no prompts, completions, API keys,
container env, or raw upstream error bodies. It does contain hostnames, a hash of
the host machine ID, GPU UUIDs, and hardware/model identifiers: treat it as
infrastructure metadata when sharing. A partially written last line from a crash
is rejected explicitly; preserve a copy and repair before appending.

Each run prints its run ID and ledger path at startup. After the first
successful measured trial it announces the live report and writes `report.html`,
`report.md`, `summary.csv` and `configurations.json`, updating them after each
subsequent durable ledger observation. Open the HTML in a browser while the
sweep is running; it refreshes every ten seconds until the final report is
published. Failed acquisition or any other run with no successful trials
exits nonzero, logs at ERROR severity to stderr, and writes no automatic report or ZIP.
Its diagnostic observations remain in the ledger. Partial measurements are
retained and labeled partial, but an incomplete failed run still exits nonzero. The terminal prints the reported prompt and output
token counts, TTFT, estimated streamed and end-to-end generation rates, cached
tokens (if available), and elapsed time after each successful request. Failed
trials use ERROR logs, skipped trials use WARNING logs, and acquisition,
workload and release progress use INFO logs. These share the normal infer-stack
stderr logger (`INFER_STACK_LOG_LEVEL`, terminal color, `NO_COLOR`); successful
measurements and artifact paths remain on stdout. On interactive terminals
supporting OSC 8 hyperlinks (including Ctrl+click in compatible Linux
terminals), the live HTML report, final report, report directory, ZIP and
ledger paths are clickable local `file://` links. `benchmark report` and
`benchmark export` use the same presentation. Visible labels are absolute
paths; redirected stdout, pipes and dumb terminals receive plain text without
escape sequences. The files live on the inference host; a terminal connected
by SSH may not be able to open those files on the local desktop. No metrics
are fabricated for missing API usage.

Reports are replaced atomically per file. They are derived snapshots, not a
second source of truth. A failed live report update warns without aborting the
benchmark. If there are successful trials, the final snapshot is rebuilt from
the ledger even on graceful interruption. A hard kill can leave a stale report marked Running; use the
ledger to recover all durable observations. Use `--final-report-only` to omit
intermediate report writes for large sweeps; terminal results and the ledger
remain incremental.

You can also generate a snapshot from another terminal during a run, including
runs launched with an older infer-stack version. Use the run ID printed at
startup and a separate output directory to avoid racing the live publisher:

```bash
infer-stack benchmark report --run-id RUN_ID --output /tmp/infer-stack-live
xdg-open /tmp/infer-stack-live/report.html
```

Repeat the report command and reload the page to see newer results. To combine
historical ledgers from multiple machines, copy them to a local directory and run:

```bash
infer-stack benchmark report
infer-stack benchmark report results/*.jsonl --output ./benchmark-report
infer-stack benchmark report --run-id RUN_ID --output ./single-run
```

The HTML opens with a comparison dashboard rather than the full trial table.
Comparison groups share observed host, physical GPU identity and topology,
workload settings, and infer-stack version; configurations within a group remain
separate by serving provenance and image. It shows coverage and readiness, scorecards by prompt size, and metric-specific
leaders at the largest target. Generation charts show fresh and appended stream
rates. Request views show total elapsed time, TTFT, end-to-end throughput, and
reported prefix reuse. Earlier observations without elapsed time show a gap.
Context axes are categorical (target buckets); latency axes are logarithmic.
Hover over points or scorecard cells for actual token counts. Missing or failed
trials are gaps, not zeros, and the coverage table reports the largest successful
requested target, not the maximum supported context. A single repetition is
not evidence of a stable difference. The full table and configuration identities
remain available in expandable sections. No browser network access or external
plotting libraries are required.

The report is generated offline, without Docker, GPU access or an API key.
Identical copies of a record are deduplicated; conflicting IDs are errors. The
report groups by host, GPU UUID and PCI bus address, upstream PCI topology,
firmware/driver and power limit, configured serving provenance, resolved Docker
image ID (when observable), infer-stack version, and workload settings. The
configuration identity deliberately does not include transient PCIe downshifts.
The raw telemetry includes sampled current GPU and upstream bridge link speeds
and widths, GPU utilization, clocks, temperature, power and memory use. Compare
negotiated links during high utilization, not merely idle measurements. Host
inventory and PCI topology are best-effort (Linux sysfs, nvidia-smi); a missing
field is not evidence that two devices are equivalent. Use GPU UUIDs rather than
CUDA indices to compare individual cards across reboots. The configured
provenance digest does not attest the loaded weights of mutable custom launchers.

This first version targets local Compose with LiteLLM, not remote control,
KubeAI, external endpoints, concurrent load, or full energy accounting. Reports
are descriptive; no performance or correctness claim is made for a model based
solely on an endpoint starting successfully.
