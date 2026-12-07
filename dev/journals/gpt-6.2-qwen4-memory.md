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
