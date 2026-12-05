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
