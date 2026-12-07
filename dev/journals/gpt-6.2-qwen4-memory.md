## 2026-12-05 14:10:00 -0500

User intent: preserve the Qwen4 local-model performance investigation on
Namek and Toothbrush, and suggest the newly tested eager profiles when
hardware/resources make sense. The user also reports pi still says “Thinking
not available” for the locally cloned `-256k-eager` alias. Model: GPT-6.2
(thinking effort/config not independently exposed).

### Evidence and experiment design

All four eager diagnostic archives used the same pinned CUDA llama.cpp image
(`ghcr.io/ggml-org/llama.cpp@sha256:e401af28fa80f68225d6190cec7e7d4c2743bb14cbfa0ec201a36abf12a4a620`,
source `1579b02545274244eb159d204218d8dfab37baf0`) and Unsloth UD-IQ4_XS
split checkpoint at revision `85a51187d937d87d799be9a10fa30732ee31432c`.
The 19.1-GiB main shard and 10.7-GiB n-gram shard share the revision-pinned
cache. Runtime: one slot, mmap, automatic GPU fit, batch 512/ubatch 256,
Flash Attention and q8_0 K/V; eager variants set `--lazy-mode off` instead
of `on`. The 128K allocation is 131072 tokens; 256K is 262144 tokens.
Each row below is fresh/exact-prefix/extended-prefix synthetic generation
with one repeat at the 8192 target and 256 output tokens. The different run
seeds mean prompts are similar in shape, not byte-identical across runs.
No quality or confidence-interval claim is intended.

| Archive | Config | Available RAM before load | Fresh / exact / extended stream tok/s | Fresh TTFT |
|---|---|---:|---:|---:|
| `qwen4-pcie-test-toothbrush-20261205-124556.tar.gz` | 128K Q8 eager, Gen3 x2 | 14 GiB | 5.47 / 99.74 / 12.07 | 21.68 s |
| `qwen4-pcie-test-toothbrush-lowmem-20261205-134721.tar.gz` | same, Gen3 x2 | 92 GiB | 104.58 / 104.31 / 100.98 | 3.08 s |
| `qwen4-eager-256k-namek-20261205-135234.tar.gz` | 256K Q8 eager, Gen3 x16 | 24 GiB | 27.91 / 94.84 / 44.44 | 8.45 s |
| `qwen4-eager-256k-namek-20261205-140515.tar.gz` | same, Gen3 x16 | 133 GiB | 97.84 / 97.98 / 97.72 | 3.12 s |

The final Namek archive (run `f40b0bfe55554e48b541ff6566cb2318`) contains all
six successful trials. At 221184 target, actual fresh/extended prompts were
221601/222188 tokens. Fresh/exact/extended stream rates: 39.85/39.79/39.65
tok/s, TTFT 104.53/0.28/0.83 s, and end-to-end rates 2.31/37.85/34.93 tok/s.
Extended reused 221341 tokens. Peak sampled GPU allocation was 23196 MiB;
Toothbrush's 128K eager peak was 21258 MiB. At 8K, final Namek and Toothbrush
were both around 100 tok/s despite the large difference in negotiated PCIe
width and different host generations (older 2017-era Namek, 2020-era
Toothbrush, both mixed hardware). Use the source archives' `report/summary.csv`,
`observations.jsonl`, `endpoint.yaml`, memory and telemetry text to reproduce
these summaries; the raw archives are not checked into the repository.

Earlier lazy 128K Q8 reports: `845ecadb4e9348c4a8bf4d0facfa2c78.zip`
(Namek, summary only) and `fds.zip`, run
`62ac5633b8f0459f8bb5bd9234324993` (Toothbrush, ledger and report).
Each cell is fresh / exact / extended stream tok/s:

| Target | Namek, Gen3 x16 | Toothbrush, Gen3 x2 |
|---|---:|---:|
| 8192 | 27.98 / 106.07 / 29.44 | 6.06 / 102.55 / 13.68 |
| 32768 | 32.29 / 90.62 / 41.29 | 12.54 / 88.77 / 11.82 |
| 114688 | 34.98 / 59.70 / 34.16 | 9.92 / 58.59 / 15.79 |

Eager alone did
not fix Toothbrush (5.47 fresh tok/s with 14 GiB available). Under pressure,
mean generation GPU utilization was about 5%, with sampled receive traffic
far below Gen3 x2's sustained bandwidth. With ample RAM utilization rose to
about 92%; process telemetry recorded zero major faults during steady decode.
The OS can still evict file-backed mappings in eager mode. Memory pressure,
possibly page residency/faults, is the leading explanation supported by the
intervention; neither system-wide disk traffic nor link width by itself
establishes a per-process causal mechanism. Exact repeat was the useful
control: the same model already ran fast once the relevant data were warm.

Namek's first eager 256K run was confounded: the user killed a VM while it
ran (24 GiB available before, 133 GiB after; shared memory fell from 110 to
3.5 GiB). The final rerun started with 133 GiB available, and no mid-run VM
termination. Toothbrush's low-pressure run began with only 2 GiB shared
memory, so it does not establish performance under the intended 44 GiB VM
allocation. Swapping, disk/page residency, NUMA and PCIe latency may still
matter; the experiment refutes the claim that the x2 link necessarily limits
this workload to single-digit tokens/s. We cannot isolate remaining hardware
costs across hosts or the independent eager/lazy effect with ample RAM.
The 216K drop is now a separate question. A future sparse Q8 attention kernel
could help; it is not part of these results and no speedup is claimed.

### Decisions

Keep the old lazy F16 128K and Q8 256K aliases unchanged, add the tested lazy
128K Q8 for comparisons, and suggest `-128k-q8-eager` and `-256k-eager` with
one 23.9+ GiB Ampere-or-newer GPU and >=40 GiB available host RAM. This last
number is conservative, not an empirically established minimum: failures at
14/24 GiB and successes at 92/133 GiB bound our evidence, not a full sweep.
The pure suggestion compiler sees a host memory snapshot, does not acquire
memory, and permits explicit browse/import even if the snapshot is unknown
or too low. Preserve GPU filtering and existing catalog entries, so this
cannot silently retune a running model. Add small KiB snapshots before/after
acquisition and before/after trials to future ledger rows without changing
configuration hashes. Stable hardware and changing memory pressure are
separate variables. Future live admission/reservation needs its own design
for competing workloads and cgroups; do not conflate it with suggestion fit.

The final archive's existing endpoint YAML lacks `reasoning_efforts`. This
is compatible with the profile having been cloned from an older catalog:
updating bundled profiles does not overwrite local definitions. The older
reasoning discovery overlay should learn the levels from `/props` if installed
on the actual serving host; lack of live probe/gateway output means we do not
know which stage failed. New variants inherit the pinned Qwen4 declaration
`[none, low, high, xhigh]`. Make live probe failures visible without breaking
acquisition, and document `infer-stack apply`, gateway `/v1/model/info`, and
pi `/litellm-refresh` as the diagnostic sequence. An existing alias can be
repaired explicitly after releasing its leases. Do not infer capabilities
from arbitrary alias names or silently rewrite catalog settings.

Reusable takeaways: compare fresh and exact-prefix generation to detect
residency-dependent bottlenecks; record MemAvailable before and during trials
instead of using installed RAM or PCIe topology as a performance proxy; keep
advisory profile suggestions distinct from placement and runtime admission.


### Validation and handoff

Reconstructed `3fd77c7cca9c` and applied the previously delivered rebased
reasoning-discovery patch as the baseline. Focused tests cover available-RAM
parsing, missing/low/sufficient RAM recommendations, explicit browsing,
unchanged lazy profiles, eager command equivalence, reasoning metadata
publication and benchmark snapshots. 91 tests passed with a temporary
`ubelt.Path.appdir` test-only shim and `-o addopts=''` (xdoctest unavailable);
four CLI-dependent tests were deselected because kwconf is missing. The
Textual path and real Docker/GPU/HTTP/pi integration are not live-tested.

## 2026-12-06 18:35:20 -0500

User intent: record the successful Toothbrush 128K F16 KV-cache experiment
alongside the Qwen4 PCIe/memory-pressure investigation above, for future
profile selection and benchmarking. Model: GPT-6.2 (thinking effort/config
not independently exposed). Documentation only; no catalog or runtime edits.

### Measured result: Toothbrush GPU 1, 128K F16 eager

Source: `cd73d7cae77a4706b61293b17e8779b1.zip`, run
`cd73d7cae77a4706b61293b17e8779b1`, configuration `34e7fbd0ae68c98a`;
SHA-256 `53742d5e442ec0568222d0ffc96a39ff7d438d7d849db3f6f3427e934b0afb8f`.
Read `summary.csv`, `configurations.json` and `report.md` from the archive.
Infer-stack 0.7.4, endpoint `qwen4-35b-a3b-unsloth-iq4-xs-128k-f16-eager`;
RTX 3090 at `00000000:03:00.0` (GPU 1), driver 595.112.07, i9-11900K,
125 GiB installed RAM. Every trial observed Gen3 x2, and the upstream
bridge reports a maximum of Gen3 x2 despite the GPU's x16 capability.
The configured image digest and checkpoint revision match the earlier
Qwen4 eager experiments above. Intended profile: 131072-token allocation,
UD-IQ4_XS model weights, eager loading, F16 K/V rather than Q8_0 K/V.
The report records the endpoint identity and runtime digest, but does not
include the full endpoint YAML or layer-offload logs; the intended launch
settings come from the experiment setup, not independent runtime attestation.

One repeat per target/phase, synthetic-code-review-v1, 256 completion tokens,
OpenAI SSE, temperature 0 and no explicit reasoning effort. All nine trials
succeeded; no failures, skips or endpoint/release issues; acquisition 48.9 s.
Each cell is **fresh / exact-prefix / extended-prefix**, as in the earlier
journal entries.

| Target tokens | Stream tok/s | TTFT (s) | End-to-end tok/s |
|---:|---:|---:|---:|
| 8192 | 110.88 / 111.87 / 111.91 | 3.084 / 0.132 / 0.494 | 47.44 / 105.64 / 91.92 |
| 32768 | 105.53 / 107.42 / 106.97 | 12.611 / 0.135 / 0.529 | 17.02 / 101.57 / 87.51 |
| 114688 | 93.73 / 93.92 / 93.84 | 47.672 / 0.154 / 0.604 | 5.08 / 88.81 / 76.78 |

Actual fresh prompts: 8193, 32839 and 114985 tokens; at the largest target,
extended prompt 115574 tokens with 114725 cached, exact prompt 114985 with
114981 cached. Fresh prompt/TTFT was 2656, 2604 and 2412 tok/s (includes
network/queueing, not pure prefill). Fresh generation declined 15.5% from
8K to 112K, but the fresh and cached stream rates remained close. Peak
sampled GPU memory was 22484 MiB (21.96 GiB), leaving about
2.04 GiB of nominal 24 GiB capacity; this is not an allocator high-water
mark or proof of full GPU residency.

### Interpretation and decisions

The earlier 128K Q8 eager Toothbrush run with 92 GiB available host RAM
achieved 104.58 / 104.31 / 100.98 stream tok/s at 8K, versus
5.47 / 99.74 / 12.07 with 14 GiB available. The new F16 run shows that
fast fresh and extended generation is also achievable with F16 on the
same restricted PCIe topology. It does not demonstrate that PCIe has no
performance cost, that F16 itself fixes the slowdown, or that F16 is
intrinsically faster or higher quality than Q8. The immediately preceding
interactive preflight reported 19 GiB available, 43 GiB shared and nearly
full swap, but the benchmark export does not contain contemporaneous host
memory/swap telemetry. Do not assign that preflight snapshot to the run or
infer that memory pressure was relieved. Keep the memory-pressure/page
residency explanation from the prior investigation as a hypothesis supported
by those earlier interventions, not a newly isolated cause here.

128K F16 eager is a measured feasible candidate for this 3090. Retain the
128K Q8 and 256K Q8 profiles for controlled comparisons and long contexts.
A 192K F16 trial is reasonable to investigate, but neither it nor 256K F16
is validated; extra KV allocation, workspace and automatic fitting/offload
could change residency. No default profile or RAM-admission threshold is
changed by this report. To compare cache formats fairly, use the same image,
weights, context, loading mode, GPU and workload; record host memory/swap
before and during acquisition and trials, plus offload logs. Repeat with
longer generation and explicit reasoning effort before extrapolating to
long-running Pi agent reliability or reasoning quality.

Reproduction (existing local endpoint, Compose backend):

```sh
infer-stack benchmark run qwen4-35b-a3b-unsloth-iq4-xs-128k-f16-eager \
    --backend compose --allowed_gpus 1 \
    --contexts 8192,32768,114688 --generation_tokens 256 \
    --repeats 1 --timeout 7200 --request_timeout 3600
```

Validation: independently parsed all nine CSV rows, cross-checked the report
and configuration, recomputed peak GiB and stream-rate change, and verified
an append-only journal patch against source snapshot `e11147222318`.
The raw report remains external, as with earlier experiments. No live GPU
benchmark was rerun; no code tests are needed for this documentation change.

## 2026-12-07 11:51:29 -0500

User intent: promote the measured Namek 196k F16 KV-cache endpoint to a
bundled default-suggested profile and record the experiment alongside the
previous Qwen4 memory-residency results. Model: GPT-6.2 (thinking effort/config
not independently exposed).

### Measured result: Namek GPU 0, 196k F16 eager

Source: `913934dc6c4d4f1386f1a16df682e26f.zip`, run
`913934dc6c4d4f1386f1a16df682e26f`, configuration `831e205acbfae6aa`;
SHA-256 `2d7fc6ca8e8ca63c6f9b04588d5671c77bc5d9472da708fef6eb7c836d3e412e`.
Read `summary.csv`, `configurations.json` and `report.md` from the archive.
Infer-stack 0.7.4, endpoint `qwen4-35b-a3b-unsloth-iq4-xs-196k-f16-eager`;
RTX 3090 at `00000000:03:00.0`, driver 615.71.10, Xeon E5-2620 v4,
32 logical CPUs, 148431036 KiB installed RAM. Every trial observed PCIe
Gen3 x16. Configured image digest and model revision match the earlier
Qwen4 eager runs. The user supplied the saved endpoint YAML: 196608 tokens,
UD-IQ4_XS weights, F16 K/V, Flash Attention, eager mmap, automatic fitting,
one slot and batch/ubatch 512/256. The report's runtime digest is
`sha256:994c313031000eef97bef213471d219dc0c5e85aafe97925153dcd54286862e3`.
This identifies configured provenance, not independently attested weights,
KV allocation or GPU layer residency.

One repeat per target/phase, synthetic-code-review-v1, 256 completion tokens,
OpenAI SSE, temperature 0 and no explicit reasoning effort. All 15 trials
succeeded; no failures, skips or endpoint/release issues; acquisition 40.8 s.
Each cell is **fresh / exact-prefix / extended-prefix**.

| Target tokens | Stream tok/s | TTFT (s) | End-to-end tok/s |
|---:|---:|---:|---:|
| 8192 | 84.25 / 83.95 / 85.23 | 5.33 / 0.13 / 0.75 | 30.42 / 79.41 / 67.30 |
| 32768 | 80.66 / 80.62 / 81.89 | 21.77 / 0.15 / 0.79 | 10.27 / 77.15 / 64.58 |
| 114688 | 74.58 / 73.27 / 74.44 | 79.03 / 0.22 / 0.91 | 3.10 / 68.16 / 58.19 |
| 163840 | 69.26 / 69.00 / 69.45 | 116.36 / 0.28 / 0.95 | 2.13 / 63.44 / 54.70 |
| 188416 | 67.79 / 69.18 / 70.37 | 135.37 / 0.32 / 1.07 | 1.84 / 62.89 / 53.80 |

Actual fresh prompts: 8198, 32828, 114905, 164214 and 188756 tokens.
At the largest target, the exact request reused 188752 tokens and the
extended request reused 188496 of 189340 input tokens. Fresh throughput
declined about 19.5% from 8K to 184K. Peak sampled VRAM was 23170 MiB
(22.63 GiB); this is not an allocator high-water mark. The earlier Namek
256K Q8 ample-RAM run peaked at 23196 MiB (22.65 GiB) and streamed 97.84
fresh tok/s at 8K with 3.12 s TTFT, versus 84.25 tok/s and 5.33 s here.
The F16 8K rate is about 13.9% lower, but differing context allocations,
unknown contemporaneous MemAvailable/swap in this F16 export and unrecorded
layer offload prevent attribution to KV precision alone. Compare identical
context sizes with recorded memory pressure to isolate precision. The
short completion budget and synthetic workload establish feasibility and
throughput, not reasoning quality or long-running Pi reliability.

### Profile promotion and validation

Add the existing alias `qwen4-35b-a3b-unsloth-iq4-xs-196k-f16-eager` as a
variant of the pinned IQ4_XS model. Reuse the eager command anchor and
change only the Q8 variant's context and K/V types. Preserve the model
cache directory, image, 23.9 GiB per-GPU floor, `weight_floor: false` and
native reasoning metadata. The user's local GPU-0 placement is not a
portable constraint: let the normal hardware selection choose the GPU.
Keep the existing 40 GiB MemAvailable recommendation gate, as a heuristic
rather than a measured minimum or runtime reservation. Interpret "default
profile" as normal hardware-aware suggestions, not replacing the current
Q8 aliases, overwriting local catalog entries or changing the Pi default.
The 196608 allocation is the exact window; the weights remain IQ4_XS.

The result supports promoting the configuration without assuming that F16
is intrinsically better. Prefer a separate alias so the serving compatibility
key distinguishes the configurations and users can repeat controlled tests.
Reuse the existing runtime metadata path rather than adding special-case
launcher code. Update the Qwen4 guide, benchmark comparison and changelog;
keep the raw report external with its archive hash and run ID recorded here.

Reproduction on Namek (Compose):

```sh
infer-stack catalog import qwen4-35b-a3b-unsloth-iq4-xs-196k-f16-eager --backend compose
infer-stack benchmark run qwen4-35b-a3b-unsloth-iq4-xs-196k-f16-eager \
    --backend compose --allowed_gpus 0 \
    --contexts 8192,32768,114688,163840,188416 --generation_tokens 256 \
    --repeats 1 --timeout 7200 --request_timeout 3600
```

Validation against source snapshot `a7b98a607dd2`: independently parsed all
15 CSV rows and cross-checked the configuration and report. 61 focused
profile, suggestion and discovery tests passed; 3 CLI-dependent tests were
deselected (kwconf absent). A temporary external ubelt.Path.appdir shim and
`-o addopts=''` were needed because ubelt and xdoctest are unavailable.
The broader suggestion/discovery/Compose/profile run had 169 passes, 4 skips
and 7 failures: 5 missing-kwconf imports and 2 Compose convergence assertions
that also failed with the original unmodified registry in the same test
environment. No live GPU or gateway invocation was repeated. The regression
checks confirm the generated context, eager command, cache type, placement,
compatibility identity and gateway metadata.

## 2026-12-07 13:01:08 -0500

User intent: promote the measured 128K F16 vision endpoint to a first-class
infer-stack profile, without a hand-written cloning script, and preserve its
benchmark measurements. Model: GPT-6.2 (thinking effort/config not independently
exposed). The new profile should participate in discovery and ordinary
hardware-aware suggestions, not replace the text-only aliases.

### Evidence: paired vision benchmark on Toothbrush GPU 1

Source: `info.zip` (SHA-256 `4ac0cb35a6fad8a786ead28e12893de3881386bb3a1bf5f9d7f703d661be1cd9`),
run `06a492cbdfdd4bda803bdc0dcae55079`, comparison
`9563d53d0995448e9195ddce46005217`, text configuration `db4c6df82565241a`,
image configuration `76c9d2bc841ba484`. Read `summary.csv`,
`vision-comparison.csv`, `configurations.json` and `report.md`.
Infer-stack 0.7.4, RTX 3090 at `00000000:03:00.0` (GPU 1), driver 595.112.07,
i9-11900K, 125 GiB installed RAM; every trial observed Gen3 x2. Actual image
ID `sha256:612cb22b23690341a28551b1c3d3401e7dd27d30cc66ec02b002e1a75c002081`.
The configured model revision and image digest match the prior eager runs.
The operator verified the revision-pinned `mmproj-F16.gguf` URL (HTTP 200,
899283200 bytes), registered the vision alias with `projector_edit` and F16
K/V, and passed the two color probes (red 0.47 s, blue 0.34 s). The report
records a runtime digest, not the complete endpoint YAML or offload logs;
launch settings are reconstructed from the operator's commands, not independently
attested. The configured runtime digest is
`sha256:9d3867b8d4581c2f3ffafa778fd26c822fe5dacd4e80a5de2ac34f39fd1533d0`.

One acquisition (37.5 s), all 18 trials successful, zero skipped, zero
endpoint/release issues. One repeat per target/phase; 256 output tokens,
OpenAI SSE, temperature 0, no explicit reasoning effort, 16 appended lines.
Text workload `synthetic-code-review-v1` then
`synthetic-code-review-with-image-v1`. The same 512x512 PNG (2003 bytes,
SHA-256 `787346c995f49c4ef8106925334d9db57832e74983dbda186d063f9e0783ddc4`)
is reused across image calibration and trials. The 18 rows below are the
reported single-repetition measurements; peak VRAM is sampled, not allocator
high water. Cached tokens are server-reported.

| Mode | Target | Phase | Prompt | Cached | TTFT (s) | Stream tok/s | E2E tok/s | Peak MiB |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| text | 8192 | fresh | 8193 | 13 | 3.183 | 93.58 | 43.22 | 23140 |
| image | 8192 | fresh | 8197 | 13 | 3.258 | 98.45 | 43.66 | 23200 |
| text | 8192 | exact-prefix | 8193 | 8189 | 0.130 | 102.16 | 96.90 | 23140 |
| image | 8192 | exact-prefix | 8197 | 8193 | 0.140 | 97.43 | 92.81 | 23200 |
| text | 8192 | extended-prefix | 8782 | 7933 | 0.504 | 101.33 | 84.34 | 23170 |
| image | 8192 | extended-prefix | 8787 | 7937 | 0.535 | 101.63 | 83.72 | 23200 |
| text | 32768 | fresh | 32851 | 13 | 13.001 | 97.97 | 16.39 | 23170 |
| image | 32768 | fresh | 32814 | 13 | 13.200 | 95.94 | 16.13 | 23200 |
| text | 32768 | exact-prefix | 32851 | 32847 | 0.138 | 93.38 | 88.80 | 23170 |
| image | 32768 | exact-prefix | 32814 | 32810 | 0.140 | 96.96 | 91.93 | 23200 |
| text | 32768 | extended-prefix | 33436 | 32591 | 0.547 | 89.91 | 75.24 | 23170 |
| image | 32768 | extended-prefix | 33398 | 32554 | 0.541 | 94.70 | 78.80 | 23200 |
| text | 114688 | fresh | 114929 | 13 | 49.134 | 85.06 | 4.91 | 23170 |
| image | 114688 | fresh | 114946 | 13 | 49.305 | 84.94 | 4.89 | 23200 |
| text | 114688 | exact-prefix | 114929 | 114925 | 0.161 | 86.08 | 81.50 | 23170 |
| image | 114688 | exact-prefix | 114946 | 114942 | 0.162 | 86.99 | 82.39 | 23200 |
| text | 114688 | extended-prefix | 115521 | 114669 | 0.647 | 85.20 | 70.07 | 23170 |
| image | 114688 | extended-prefix | 115535 | 114686 | 0.639 | 84.62 | 69.79 | 23200 |

Median paired image/text streaming rate change: +0.29%. All nine pairs
have measurements on both sides. Fresh image TTFT at the largest target
was 49.305 s, versus 0.639 s extended; the latter reused 114686 of 115535
prompt tokens. Peak sampled VRAM was 23170 MiB for text and 23200 MiB for
image. Relative to the separate earlier Toothbrush 128K F16 text-only run
(22484 MiB, 110.88/105.53/93.73 fresh tok/s), the vision run's peak is 716 MiB
higher and vision-enabled text fresh rates are 93.58/97.97/85.06 tok/s.
The separate runs do not isolate the projector's cost: the export has no
contemporaneous host-memory/swap or layer/projector offload telemetry. The
preceding interactive memory check is not a substitute for run telemetry.
The image/text pairs do not isolate cold image encoding or order effects;
there is one repetition per condition, and no visual reasoning evaluation.
Do not infer a performance gain from the median ratio or generalize this to
multiple images, larger images, or 196k/256K vision profiles.

### Promotion decision

The new alias uses the same model identity and revision-specific cache,
23.9 GiB floor, `weight_floor: false`, automatic fit and reasoning efforts
as the eager profiles. Keep the explicit tested command, replacing only the
no-projector flag with the pinned projector URL at the end, and use F16 K/V
with Flash Attention. No explicit CPU-projector flag is added. Keep the 40 GiB
available-RAM suggestion heuristic; this is advisory and not a measured
minimum. Do not encode Toothbrush's index in the portable profile. Preserve
all sibling aliases and existing local catalog entries. The 128K F16 text-only
alias from the older run was a local experimental alias, not a new bundled
profile in this change.

The registry previously stored modalities at model scope. Since text and
vision share weights, pass optional variant-level `supports_vision` through
the normal catalog compiler; discovery derives the displayed image modality
from that declaration while preserving legacy descriptions when unspecified.
This avoids wrongly advertising vision on no-projector variants and avoids
adding a model-specific branch or another model identity. Existing gateway
capability paths and launcher compatibility identity need no special cases.
The command-equivalence regression compares the generated profile to the
existing projector editor applied to the eager text baseline with F16 K/V.

Reproduction on Toothbrush, with any existing endpoint lease released:

```sh
infer-stack catalog import qwen4-35b-a3b-unsloth-iq4-xs-128k-f16-eager-vision --backend compose
infer-stack benchmark run qwen4-35b-a3b-unsloth-iq4-xs-128k-f16-eager-vision \
    --compare-vision --backend compose --allowed-gpus 1 \
    --contexts 8192,32768,114688 --generation-tokens 256 \
    --repeats 1 --timeout 7200 --request-timeout 3600
```

### Validation

Against source snapshot `a7b98a607dd2` with the earlier 196k F16 and
paired-vision benchmark overlays applied, 84 focused tests passed; three
CLI-dependent tests were deselected because kwconf is unavailable. Offline
tests used a temporary external ubelt.Path.appdir stand-in and disabled the
default xdoctest option. The generated endpoint matches the tested projector
editor recipe, renders Compose and gateway metadata, obeys the RAM and GPU
suggestion gates, and remains explicitly importable outside those gates.
Import is additive/idempotent and refuses a conflicting local GPU pin.
Ten simulated discovery cases comparing the old and new registry found no
changes to preexisting endpoint definitions. No live GPU or Pi invocation
was repeated in the overlay environment.


## 2026-12-07 16:28 -0500: Toothbrush vision context sweep and override correction

User intent: choose a responsive daily-use vision endpoint with F16 KV
preferred because the operator has an anecdotal concern about loops with Q8.
Record measurements without conflating throughput with reasoning reliability.
Model: GPT-6.2.

### Evidence and configuration integrity

Five complete campaign archives (60 successful inference trials) were read
from their manifest, plan, observations, coverage and summaries. All manifest
member byte lengths and SHA-256 digests were verified; the endpoint acquisition
records agree with the configured context in the plans. The actual resolved
settings, not the intended CLI or the derived alias, determine the labels below.
Every run uses infer-stack 0.7.4, Toothbrush GPU 1 (RTX 3090 24 GiB, PCI
00000000:03:00.0, driver 595.112.07, Gen3 x2), i9-11900K, 16 logical CPUs,
131727448 KiB installed RAM, the same pinned UD-IQ4_XS model revision and
F16 projector as the original 128K vision profile. The operator states
that normal system load was maintained; host utilization was not fixed.
All five runs used the paired text/image workload, targets 8192 and 32768,
512 output tokens, one repeat per phase, no explicit effort, 512x512 synthetic
PNG SHA-256 787346c995f49c4ef8106925334d9db57832e74983dbda186d063f9e0783ddc4.
All 12 trials per run succeeded and the release record is successful.
The plans expose resolved configuration options and runtime digests; these
are not engine-native attestation of individual tensor placement or KV bytes.

**Correction:** run d5e2996b431f46e49764cff71e8cb6f3 (`results(2).zip`)
was requested with three separate `--set` occurrences for 196608, K=q8_0
and V=q8_0. Only V=q8_0 survived argument parsing. `plan.json` explicitly
records 131072, K=f16, V=q8_0, and `observations.jsonl` confirms configured
context 131072. The 12 successful trials are therefore a 128K asymmetric
F16/Q8 measurement, not a 196k Q8/Q8 measurement. Do not use this run as
proof of fit, speed or quality for 196k Q8. The preceding four one-override
or no-override F16 experiments are correctly configured.

Archive provenance (external originals, not checked into this repository):

- 131072 f16/f16: `results(1).zip`, run `b3e5fa2c3ab6422dbb072b91bb5e7f26`;
  archive SHA-256 `55f610e386ba277e54150044e805f222efb3f8c879ab9d20e11346196dbf2562`;
  resolved ID `9836767d3d9c2f22cf73d9b58329c56971821ddcf8fa6b06d7add8a13feb865c`;
  configured runtime `sha256:9d3867b8d4581c2f3ffafa778fd26c822fe5dacd4e80a5de2ac34f39fd1533d0`.

- 139264 f16/f16: `results (1)(1).zip`, run `905c945e3e9f4ca29c217e42ccb20c4a`;
  archive SHA-256 `847e6ffedc2ddf8726e0e608abc29353617b3d1261d77ca8ec0a1d21d7d4cbad`;
  resolved ID `058df2736e1791e8f9f1ccb1c3b4e917885478b8a6a6da66611e4926026c3154`;
  configured runtime `sha256:c9ddb80358c7a159e8db2bac0f2591580f0a44b89b17547da74723cb0b11b555`.

- 147456 f16/f16: `results (1).zip`, run `f979d528b08d47aaa0c539a5891138fb`;
  archive SHA-256 `e805ec864d4ce564abf343ffdf2d47a699234975257b1f2c8d699a7354d60e3c`;
  resolved ID `9c6fdea2bf723ef040008692ca4ec1839a5e12ca7626616ace56348bf17118c9`;
  configured runtime `sha256:85d74422234887baa430af76ba9df2ed5b47351fa26264416aea4c97bb267999`.

- 163840 f16/f16: `results.zip`, run `c71e7dd11fff4656aa785ec92e6f7ad3`;
  archive SHA-256 `328584a8d13229e5fba24660df31dd173b4aa6ac128820af2b085e9a1fdda79f`;
  resolved ID `937791f6e64bcb572d0e67f1ad995c3cb5cf09ab5a613ecf549422f7af9ed670`;
  configured runtime `sha256:6b0c016843bf6a3c7ffdad8e078cec6371fea6e28ba193edc2df09a5aac9b50c`.

- 131072 f16/q8_0: `results(2).zip`, run `d5e2996b431f46e49764cff71e8cb6f3`;
  archive SHA-256 `b8dbcd0cca0822f9fde8be1b1fa598cdbe669ea90e7951121a1938e3f87c33c4`;
  resolved ID `61becb8f19271dad2c4f63be1062c4dd2be008e7f348efcd7acba51f3b133e13`;
  configured runtime `sha256:6f9604ebe4461269dbc760921696552adc01f7b0c42f0781518c122d71bd68f0`.

### Fresh workload comparison

Each cell is **text / image**. Values are client-observed TTFT and streaming
throughput, not isolated engine prefill time.

| Allocated context | K / V | 8K TTFT (s) | 32K TTFT (s) | 8K stream tok/s | 32K stream tok/s |
|---:|---|---:|---:|---:|---:|
| 131072 | f16 / f16 | 3.149 / 3.234 | 13.023 / 13.063 | 102.35 / 100.13 | 96.29 / 95.40 |
| 139264 | f16 / f16 | 9.633 / 9.776 | 39.167 / 39.824 | 95.86 / 91.33 | 91.69 / 82.63 |
| 147456 | f16 / f16 | 9.591 / 9.816 | 39.210 / 39.495 | 96.36 / 95.79 | 89.99 / 90.99 |
| 163840 | f16 / f16 | 15.933 / 16.262 | 64.914 / 65.358 | 92.23 / 92.75 | 88.33 / 89.07 |
| 131072 | f16 / q8_0 | 3.097 / 3.149 | 12.635 / 12.775 | 101.56 / 104.13 | 81.70 / 82.80 |

### Host pressure and VRAM

Memory minima and CPU peaks are sampled during trials. Swap values are sums
of per-trial counter increases in pages, excluding gaps between trials and
startup (not cumulative host swap occupancy). GPU memory is sampled total
usage on GPU 1, not a model allocator high-water mark.

| Context | K / V | Acquire (s) | RAM before/after acquire (GiB) | Min available (GiB) | Peak CPU % | Swap-in/out pages | Peak GPU MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 131072 | f16 / f16 | 28.51 | 38.28 / 39.14 | 34.84 | 62.2 | 10 / 0 | 23200 |
| 139264 | f16 / f16 | 19.73 | 39.83 / 39.35 | 34.88 | 84.4 | 60 / 109 | 23030 |
| 147456 | f16 / f16 | 21.31 | 41.67 / 40.59 | 35.98 | 63.9 | 624 / 621 | 23232 |
| 163840 | f16 / f16 | 43.40 | 38.18 / 40.80 | 37.26 | 63.9 | 192 / 84897 | 23216 |
| 131072 | f16 / q8_0 | 21.40 | 40.32 / 37.47 | 34.94 | 51.2 | 25 / 0 | 23156 |

### All 60 measured requests

Actual prompt and cached tokens, client TTFT, stream and end-to-end tok/s.
`vision` is the fixed image plus text workload on the same loaded server.

#### 131072 tokens, f16/f16

| Mode | Target | Phase | Prompt | Cached | TTFT (s) | Stream tok/s | E2E tok/s |
|---|---:|---|---:|---:|---:|---:|---:|
| text | 8192 | fresh | 8178 | 13 | 3.149 | 102.35 | 62.68 |
| text | 8192 | exact-prefix | 8178 | 8174 | 0.161 | 101.11 | 97.73 |
| text | 8192 | extended-prefix | 8768 | 7918 | 0.506 | 102.12 | 92.51 |
| text | 32768 | fresh | 32855 | 13 | 13.023 | 96.29 | 27.90 |
| text | 32768 | exact-prefix | 32855 | 32851 | 0.169 | 95.38 | 92.18 |
| text | 32768 | extended-prefix | 33439 | 32595 | 0.542 | 96.55 | 87.38 |
| vision | 8192 | fresh | 8212 | 13 | 3.234 | 100.13 | 61.23 |
| vision | 8192 | exact-prefix | 8212 | 8208 | 0.136 | 101.31 | 98.40 |
| vision | 8192 | extended-prefix | 8797 | 7952 | 0.548 | 102.15 | 91.84 |
| vision | 32768 | fresh | 32845 | 13 | 13.063 | 95.40 | 27.76 |
| vision | 32768 | exact-prefix | 32845 | 32841 | 0.141 | 95.22 | 92.53 |
| vision | 32768 | extended-prefix | 33432 | 32585 | 0.581 | 95.60 | 86.00 |

#### 139264 tokens, f16/f16

| Mode | Target | Phase | Prompt | Cached | TTFT (s) | Stream tok/s | E2E tok/s |
|---|---:|---|---:|---:|---:|---:|---:|
| text | 8192 | fresh | 8188 | 13 | 9.633 | 95.86 | 34.16 |
| text | 8192 | exact-prefix | 8188 | 8184 | 0.154 | 96.10 | 93.16 |
| text | 8192 | extended-prefix | 8775 | 7928 | 1.273 | 96.10 | 77.44 |
| text | 32768 | fresh | 32823 | 13 | 39.167 | 91.69 | 11.44 |
| text | 32768 | exact-prefix | 32823 | 32819 | 0.139 | 91.30 | 88.86 |
| text | 32768 | extended-prefix | 33409 | 32563 | 1.317 | 88.74 | 72.06 |
| vision | 8192 | fresh | 8200 | 13 | 9.776 | 91.33 | 33.26 |
| vision | 8192 | exact-prefix | 8200 | 8196 | 0.141 | 94.64 | 92.01 |
| vision | 8192 | extended-prefix | 8784 | 7940 | 1.281 | 94.73 | 76.42 |
| vision | 32768 | fresh | 32808 | 13 | 39.824 | 82.63 | 11.12 |
| vision | 32768 | exact-prefix | 32808 | 32804 | 0.169 | 85.87 | 83.25 |
| vision | 32768 | extended-prefix | 33391 | 32548 | 1.328 | 78.65 | 65.07 |

#### 147456 tokens, f16/f16

| Mode | Target | Phase | Prompt | Cached | TTFT (s) | Stream tok/s | E2E tok/s |
|---|---:|---|---:|---:|---:|---:|---:|
| text | 8192 | fresh | 8195 | 13 | 9.591 | 96.36 | 34.32 |
| text | 8192 | exact-prefix | 8195 | 8191 | 0.134 | 96.47 | 93.84 |
| text | 8192 | extended-prefix | 8784 | 7935 | 1.296 | 96.60 | 77.46 |
| text | 32768 | fresh | 32845 | 13 | 39.210 | 89.99 | 11.40 |
| text | 32768 | exact-prefix | 32845 | 32841 | 0.142 | 90.41 | 87.99 |
| text | 32768 | extended-prefix | 33429 | 32585 | 1.296 | 90.18 | 73.28 |
| vision | 8192 | fresh | 8194 | 13 | 9.816 | 95.79 | 33.74 |
| vision | 8192 | exact-prefix | 8194 | 8190 | 0.133 | 94.98 | 92.43 |
| vision | 8192 | extended-prefix | 8780 | 7934 | 1.278 | 95.34 | 76.83 |
| vision | 32768 | fresh | 32816 | 13 | 39.495 | 90.99 | 11.34 |
| vision | 32768 | exact-prefix | 32816 | 32812 | 0.140 | 91.50 | 89.06 |
| vision | 32768 | extended-prefix | 33402 | 32556 | 1.367 | 87.91 | 70.82 |

#### 163840 tokens, f16/f16

| Mode | Target | Phase | Prompt | Cached | TTFT (s) | Stream tok/s | E2E tok/s |
|---|---:|---|---:|---:|---:|---:|---:|
| text | 8192 | fresh | 8191 | 13 | 15.933 | 92.23 | 23.81 |
| text | 8192 | exact-prefix | 8191 | 8187 | 0.161 | 88.17 | 85.58 |
| text | 8192 | extended-prefix | 8777 | 7931 | 2.024 | 92.51 | 67.60 |
| text | 32768 | fresh | 32843 | 13 | 64.914 | 88.33 | 7.24 |
| text | 32768 | exact-prefix | 32843 | 32839 | 0.144 | 88.68 | 86.32 |
| text | 32768 | extended-prefix | 33428 | 32583 | 2.053 | 88.63 | 65.29 |
| vision | 8192 | fresh | 8198 | 13 | 16.262 | 92.75 | 23.49 |
| vision | 8192 | exact-prefix | 8198 | 8194 | 0.137 | 92.69 | 90.19 |
| vision | 8192 | extended-prefix | 8789 | 7938 | 2.048 | 92.98 | 67.64 |
| vision | 32768 | fresh | 32807 | 13 | 65.358 | 89.07 | 7.20 |
| vision | 32768 | exact-prefix | 32807 | 32803 | 0.159 | 89.59 | 86.94 |
| vision | 32768 | extended-prefix | 33393 | 32547 | 2.070 | 89.25 | 65.38 |

#### 131072 tokens, f16/q8_0

| Mode | Target | Phase | Prompt | Cached | TTFT (s) | Stream tok/s | E2E tok/s |
|---|---:|---|---:|---:|---:|---:|---:|
| text | 8192 | fresh | 8177 | 13 | 3.097 | 101.56 | 62.79 |
| text | 8192 | exact-prefix | 8177 | 8173 | 0.135 | 101.21 | 98.75 |
| text | 8192 | extended-prefix | 8762 | 7917 | 0.503 | 101.15 | 91.69 |
| text | 32768 | fresh | 32814 | 13 | 12.635 | 81.70 | 27.06 |
| text | 32768 | exact-prefix | 32814 | 32810 | 0.140 | 81.38 | 79.44 |
| text | 32768 | extended-prefix | 33399 | 32554 | 0.548 | 82.33 | 75.54 |
| vision | 8192 | fresh | 8203 | 13 | 3.149 | 104.13 | 63.35 |
| vision | 8192 | exact-prefix | 8203 | 8199 | 0.130 | 104.01 | 101.02 |
| vision | 8192 | extended-prefix | 8787 | 7943 | 0.500 | 103.49 | 93.73 |
| vision | 32768 | fresh | 32797 | 13 | 12.775 | 82.80 | 26.99 |
| vision | 32768 | exact-prefix | 32797 | 32793 | 0.139 | 82.78 | 80.75 |
| vision | 32768 | extended-prefix | 33389 | 32537 | 0.539 | 81.83 | 75.19 |

### 196608 F16 vision: partial console and engine evidence

Earlier run `f34fcb10949e47c6892c39ef30778705`, derived endpoint
`bench-ea1a0157fe5dcb1e81f29a71`, used the long-context preset (256 output
tokens), 196608 context and F16 inherited from the base vision profile.
The supplied console shows all 15 text trials and six vision trials through
32K completed; the later supplied engine log also contains the completed
112K vision engine timings. No final result archive for this run was supplied;
record the following client text-workload observations from the console only,
not a complete successful campaign or full image sweep.

| Target | Fresh TTFT (s) | Fresh stream tok/s | Exact TTFT (s) | Extended TTFT (s) |
|---:|---:|---:|---:|---:|
| 8192 | 29.06 | 82.9 | 0.15 | 3.53 |
| 32768 | 118.17 | 81.0 | 0.18 | 3.55 |
| 114688 | 420.29 | 73.0 | 0.16 | 3.78 |
| 163840 | 608.33 | 67.9 | 0.19 | 3.79 |
| 188416 | 702.05 | 67.8 | 0.19 | 3.93 |

The supplied engine startup log reports CPU tensor overrides with mmap and
`n_ctx_slot = 196608`. For example, engine prompt evaluation was 282.47 tok/s
at 8176 evaluated tokens and 270.33 tok/s at 188818 evaluated tokens.
It does not give exact tensor placement or quantify the independent costs of
vision, PCIe, context allocation, CPU load, and host memory pressure.

### Interpretation, workflow and decisions

Keep 131072 F16/F16 vision as the measured daily-use recommendation on this
24 GiB host; the contemporary control recovers the original fast prefill.
Increasing allocated context to 139264 or 147456 roughly triples the 8K
TTFT, and 163840 increases it about fivefold, while generation is much less
sensitive. The 196608 run has severe prefill slowdown even for short input.
This supports an automatic-fit residency threshold hypothesis, not a
controlled attribution to CPU placement or quantization alone. Sampled
RAM and CPU loads varied. Do not promote a longer-context vision profile
based on this evidence. No bundled registry or suggestion gates are changed.

The operator reports anecdotal increased looping with Q8 KV. These short
synthetic throughput measurements do not test task quality, repetitive
reasoning, or supervisor interventions. Retain F16 for routine work unless
longer context is needed; evaluate a true longer-context Q8 variant separately.
An appropriate subsequent reliability experiment holds model revision,
workload, sampling, context, and supervisor policy fixed while varying KV
precision; measure termination, repeated sequences/tool calls and completed
work. Asymmetric KV precision is a separate experimental factor.

Use one multi-value `--set` occurrence (works even before the repeatable
option fix). Inspect `--plan-only` and require 196608 with both cache types
q8_0 before executing. No lease is taken by the preview.

```sh
infer-stack benchmark run qwen4-35b-a3b-unsloth-iq4-xs-128k-f16-eager-vision \
    --set runtime.max_model_len=196608 \
          runtime.env.LLAMA_ARG_CACHE_TYPE_K=q8_0 \
          runtime.env.LLAMA_ARG_CACHE_TYPE_V=q8_0 \
    --compare-vision --suite long-context --backend compose --allowed-gpus 1
```

This is a proposed next experiment, not a measured result. Review the actual
resolved options and archive before labeling the observations. The CLI fix
uses an opt-in accumulating argparse action for repeatable list options on
both the benchmark and catalog editor, preserves kwconf explicit provenance,
and logs the allowlisted resolved serving options at INFO before acquisition.
Duplicate benchmark keys remain invalid. No new benchmark was executed here.

### Validation and handoff

Reconstructed source a7b98a607dd2 with the preceding seven local overlays.
All five complete archives passed member-checksum validation and contained
12 successful trials and a successful release. The scoped offline benchmark
regression run passed 40 tests (one CLI module skipped; kwconf unavailable).
A temporary external ubelt.Path.appdir shim supplied the missing path helper.
The new accumulating argparse action was also exercised with standard
argparse for grouped and repeated arguments, mixed aliases, equals spelling,
subparsers, explicit-key marking and nonempty-default replacement, with a
stand-in for kwconf's explicit-marker callback. Actual kwconf CLI integration
and live GPU execution were not run here; the patch adds direct and modal
CLI regressions, including the resolved configuration rather than only the
parsed flag list. No claim of a measured true 196k Q8 vision result is made.

## 2026-12-07 16:53:06 -0500: Corrected 196k Q8 vision sweep and artifact links

Model: GPT-6.2. The operator wants a directly usable long-context vision
profile, a durable record of the corrected run, and Ctrl+click access to
benchmark artifacts without manual file browsing.

### Measured evidence

- Source `results(3).zip`, SHA-256 `9864db091cad6e6e1263a9c161dfa29321ed1eac506404000399e297a612baa2`.
- Run `ec14df704bd44cd79aedd9de2ba241f6`; campaign `34bdc690b7a605a76e1a1bc7d90d4b3f3bc94a853338ec8e8efb426d67d23b44`.
- Derived alias `bench-ec30429c0b8c038fcb4d6c78`; case `ac301274636dd3450f1fb5622ac7ce27593ec4946f33e922a749002a50584f59`;
  resolved ID `4a112168daab0c121f0e709460049b334b7dfe89062f2fb098171541a7eb04eb`.
- Serving digest `sha256:e9cbeafb024ef2c5f98b8060253e3f260edbaa157290fa8d36bf30367d9dad35`;
  runtime digest `sha256:9fd90d313f02ca81e90d1811c3631c125dbc19b18e002766a215b73d79b2191d`.
- Runtime container image ID `sha256:612cb22b23690341a28551b1c3d3401e7dd27d30cc66ec02b002e1a75c002081`;
  pinned image `ghcr.io/ggml-org/llama.cpp@sha256:e401af28fa80f68225d6190cec7e7d4c2743bb14cbfa0ec201a36abf12a4a620`.
- Model revision `85a51187d937d87d799be9a10fa30732ee31432c`, UD-IQ4_XS weights;
  same revision-pinned `mmproj-F16.gguf`, GPU projector, eager mmap.
- Synthetic image SHA-256 `787346c995f49c4ef8106925334d9db57832e74983dbda186d063f9e0783ddc4`;
  512x512 PNG; text then image; one repeat; 256 completion tokens;
  temperature 0, no explicit effort. All 30 responses reached the output limit.
- Toothbrush GPU 1 RTX 3090 24 GiB, observed Gen3 x2; driver 595.112.07;
  i9-11900K, 16 logical CPUs, 131727448 KiB RAM, infer-stack 0.7.4.
- All eight manifest member sizes/checksums verified, 37 durable rows:
  planned, running, ready endpoint, two calibration records, 30 successful
  trials, successful release, successful terminal case. The plan explicitly
  contains both q8_0 cache types and 196608 context, the endpoint ready event
  confirms 196608, and all trials belong to this configuration. This is
  distinct from the earlier accidentally mixed 128K run.

Run from 16:42:23 to 16:53:06 local time (643.96 s), readiness 20.39 s.
Peak sampled VRAM text/image 23132/23162 MiB, max temperature 63 C.
Minimum sampled available RAM 33.1045 GiB; pre/post-acquisition available
RAM 38517000/38096272 KiB. Maximum within-trial aggregate busy fraction
(excluding iowait, as computed by report._host_summary) 84.18%. Largest
single-trial swap in/out deltas 4665/1024 pages; summed trial deltas
13310/1650 pages (~52.0/6.45 MiB assuming 4 KiB pages). These counters are
host-wide, and samples do not cover every gap or startup. Normal workstation
load was not controlled. The report does not expose native layer/tensor
placement or KV bytes; the serving provenance projection still marks custom
commands/mounts as not fully immutable, despite the pinned URLs/image.

| Input mode | Target | Phase | Prompt | Cached | TTFT (s) | Stream tok/s | E2E tok/s |
|---|---:|---|---:|---:|---:|---:|---:|
| text | 8192 | fresh | 8201 | 13 | 3.223 | 95.34 | 43.28 |
| text | 8192 | exact-prefix | 8201 | 8197 | 0.139 | 96.89 | 91.88 |
| text | 8192 | extended-prefix | 8790 | 7941 | 0.514 | 96.53 | 80.74 |
| text | 32768 | fresh | 32859 | 13 | 13.134 | 80.37 | 15.68 |
| text | 32768 | exact-prefix | 32859 | 32855 | 0.141 | 81.99 | 78.35 |
| text | 32768 | extended-prefix | 33442 | 32599 | 0.547 | 82.02 | 69.74 |
| text | 114688 | fresh | 114933 | 13 | 50.486 | 56.10 | 4.65 |
| text | 114688 | exact-prefix | 114933 | 114929 | 0.178 | 55.71 | 53.65 |
| text | 114688 | extended-prefix | 115522 | 114673 | 0.679 | 55.75 | 48.56 |
| text | 163840 | fresh | 164226 | 13 | 76.771 | 47.19 | 3.11 |
| text | 163840 | exact-prefix | 164226 | 164222 | 0.179 | 47.17 | 45.68 |
| text | 163840 | extended-prefix | 164810 | 163966 | 0.716 | 47.08 | 41.63 |
| text | 188416 | fresh | 188819 | 13 | 92.475 | 42.86 | 2.60 |
| text | 188416 | exact-prefix | 188819 | 188815 | 0.189 | 42.06 | 40.83 |
| text | 188416 | extended-prefix | 189405 | 188559 | 0.756 | 37.61 | 33.87 |
| vision | 8192 | fresh | 8201 | 13 | 3.465 | 93.16 | 41.18 |
| vision | 8192 | exact-prefix | 8201 | 8197 | 0.136 | 95.72 | 90.89 |
| vision | 8192 | extended-prefix | 8784 | 7941 | 0.513 | 93.77 | 78.86 |
| vision | 32768 | fresh | 32821 | 13 | 13.519 | 81.33 | 15.36 |
| vision | 32768 | exact-prefix | 32821 | 32817 | 0.145 | 81.87 | 77.80 |
| vision | 32768 | extended-prefix | 33406 | 32561 | 0.588 | 82.04 | 68.95 |
| vision | 114688 | fresh | 114943 | 13 | 51.829 | 51.44 | 4.51 |
| vision | 114688 | exact-prefix | 114943 | 114939 | 0.186 | 53.57 | 51.52 |
| vision | 114688 | extended-prefix | 115531 | 114683 | 0.704 | 42.30 | 37.93 |
| vision | 163840 | fresh | 164162 | 13 | 77.079 | 47.51 | 3.10 |
| vision | 163840 | exact-prefix | 164162 | 164158 | 0.198 | 47.70 | 46.04 |
| vision | 163840 | extended-prefix | 164744 | 163902 | 0.721 | 47.65 | 42.04 |
| vision | 188416 | fresh | 188847 | 13 | 91.119 | 43.85 | 2.64 |
| vision | 188416 | exact-prefix | 188847 | 188843 | 0.190 | 43.73 | 42.40 |
| vision | 188416 | extended-prefix | 189432 | 188587 | 0.753 | 43.85 | 38.89 |

### Decision and native workflow

Bundle `qwen4-35b-a3b-unsloth-iq4-xs-196k-q8-eager-vision` by sharing
the measured 128K vision command and existing Q8 environment, setting
196608 context. Preserve both existing text-only and 128K vision recipes;
no hardcoded GPU index or new launcher. Apply the same 23.9 GiB VRAM,
Ampere-or-newer and advisory 40 GiB available-RAM suggestion gate. The
successful run at ~33 GiB minimum available RAM is not a new universal
minimum. Keep 128K F16 as the operator's daily preference; Q8 offers
65536 more context tokens, near-baseline short-context prefill, and
slower long-context generation. Do not claim Q8 looping or quality
equivalence from 256-token synthetic samples. Keep F16/Q8 reliability
and CPU-projector placement as distinct future experiments.

```sh
infer-stack catalog import qwen4-35b-a3b-unsloth-iq4-xs-196k-q8-eager-vision --backend compose
infer-stack acquire qwen4-35b-a3b-unsloth-iq4-xs-196k-q8-eager-vision \
    --backend compose --allowed-gpus 1 --timeout 7200
```

For benchmarking, release that lease first (never forcibly evict another
client), then use the same alias with `benchmark run --compare-vision
--suite long-context --backend compose --allowed-gpus 1`. Existing local
aliases must not be overwritten by import; inspect locally edited definitions.

### Artifact presentation invariant

Use one `infer_stack._terminal.print_artifact_path` helper. Rich adds OSC 8
links with escaped absolute file URIs to the ledger, live report, final
HTML, final report directory and ZIP. Offline `report` and `export` use
the same helper. Do not place terminal markup in stored artifacts or JSON;
redirected stdout stays plain even under FORCE_COLOR. Keep failures and
progress in the shared stderr logger. Do not announce a report/ZIP on a
failure-only run. Rich file links address the executing host; they do not
create an SSH file transport or guarantee terminal/file-manager support.

Validation: 139 offline tests passed, including terminal escape/fallback tests,
a complete mocked campaign with clickable artifacts, profile rendering,
placement gates, and offline benchmark regressions. The 36 simulated
discovery/suggestion catalogs retained all prior definitions. Three CLI
dependent cases were deselected and one CLI module skipped because kwconf
is unavailable; an external temporary ubelt.Path.appdir shim supplied the
missing path dependency. Actual terminal Ctrl+click, CLI integration, and
live GPU execution were not exercised in the patch environment.
