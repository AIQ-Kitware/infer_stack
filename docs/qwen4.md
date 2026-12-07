# Qwen4-35B-A3B

For vision-enabled profiles and recognition checks, see [Vision-enabled endpoints](vision.md).

The profiles are available in **Browse models** and through exact
registry import. They use immutable model revisions and container image digests.
The native BF16 profile served requests through infer-stack on one RTX PRO
6000. The UD-IQ4_XS profile completed a short benchmark on one RTX 3090.

| Endpoint | Runtime | Starting hardware | Context |
|---|---|---|---:|
| `qwen4-35b-a3b` | Official BF16 checkpoint, native vLLM | One 96-GiB NVIDIA GPU, SM90 through SM120 | 131072 |
| `qwen4-35b-a3b-unsloth-q4` | Unsloth UD-Q4_K_M, llama.cpp CUDA | One 32-GiB or larger NVIDIA GPU, Ampere or newer | 8192 |
| `qwen4-35b-a3b-unsloth-iq4-xs` | Unsloth UD-IQ4_XS, llama.cpp CUDA | One 24-GiB or larger NVIDIA GPU, Ampere or newer | 131072 |
| `qwen4-35b-a3b-unsloth-iq4-xs-128k-q8` | UD-IQ4_XS, lazy, Q8 K/V cache | One 24-GiB NVIDIA GPU, Ampere or newer | 131072 |
| `qwen4-35b-a3b-unsloth-iq4-xs-256k` | UD-IQ4_XS, lazy, Q8 K/V cache | One 24-GiB NVIDIA GPU, Ampere or newer | 262144 |
| `qwen4-35b-a3b-unsloth-iq4-xs-128k-q8-eager` | UD-IQ4_XS, eager, Q8 K/V cache | One 24-GiB NVIDIA GPU, Ampere or newer; 40 GiB available host RAM recommended | 131072 |
| `qwen4-35b-a3b-unsloth-iq4-xs-196k-f16-eager` | UD-IQ4_XS, eager, F16 K/V cache | One 24-GiB NVIDIA GPU, Ampere or newer; 40 GiB available host RAM recommended | 196608 |
| `qwen4-35b-a3b-unsloth-iq4-xs-256k-eager` | UD-IQ4_XS, eager, Q8 K/V cache | One 24-GiB NVIDIA GPU, Ampere or newer; 40 GiB available host RAM recommended | 262144 |
| `qwen4-35b-a3b-unsloth-iq4-xs-128k-f16-eager-vision` | UD-IQ4_XS, eager, F16 K/V, F16 vision projector | One 24-GiB NVIDIA GPU, Ampere or newer; 40 GiB available host RAM recommended | 131072 |
| `qwen4-35b-a3b-unsloth-iq4-xs-196k-q8-eager-vision` | UD-IQ4_XS, eager, Q8 K/V, F16 vision projector | One 24-GiB NVIDIA GPU, Ampere or newer; 40 GiB available host RAM recommended | 196608 |

These are provisional GPU requirements, not measured capacity guarantees.
The profiles currently require Compose: the native profile needs a per-endpoint
vLLM image override and the GGUF profiles use custom container commands.
The current KubeAI backend cannot apply these runtime overrides.

## Use a profile

On the serving host, from an environment with this infer-stack checkout installed:

```bash
infer-stack catalog import qwen4-35b-a3b
infer-stack acquire qwen4-35b-a3b --timeout 7200 --env-file qwen4.env
infer-stack test qwen4-35b-a3b --max-tokens 1024 --timeout 180
```

For the smaller GGUF download:

```bash
infer-stack catalog import qwen4-35b-a3b-unsloth-q4
infer-stack acquire qwen4-35b-a3b-unsloth-q4 --timeout 7200 --env-file qwen4-gguf.env
infer-stack test qwen4-35b-a3b-unsloth-q4 --max-tokens 1024 --timeout 180
```

Run the first acquisition inside tmux; downloading weights and compiling runtime
kernels can take time. Acquisition uses the usual GPU placement and generation
readiness path. Release its printed lease ID when finished, or use `infer-stack
run --endpoint NAME --timeout 7200 --ttl 8h -- COMMAND` for a command-scoped lease.

Native BF16 and the three eager IQ4_XS variants appear in normal suggestions
on matching hardware. The eager variants require a snapshot of at least 40 GiB
of available host RAM for automatic recommendation. This is conservative
headroom, not a measured minimum, allocation, or acquisition guarantee. The
lazy IQ4_XS profiles and Q4_K_M profile remain opt-in. On unmatched hardware
(including unknown or insufficient host RAM), explicit import retains the
proposed settings and warns;
it does not lower the placement requirement. Browse/import and edit deliberately
for different contexts, quantizations or CPU offload settings.

An offline preview requires no serving runtime, model download or GPU:

```bash
infer-stack catalog import qwen4-35b-a3b --simulate-hardware 4x96@12.0 --dry-run
infer-stack catalog import qwen4-35b-a3b-unsloth-q4 --simulate-hardware 1x32@8.6 --dry-run
infer-stack catalog import qwen4-35b-a3b-unsloth-iq4-xs --simulate-hardware 1x24@8.6 --dry-run
```

## Native vLLM

The [official checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B) has 35B
language-model parameters plus a 20B n-gram table and 2B MTP module. The
[vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) reports approximately
72.7 GB of GPU-resident BF16 weights and 41 GB of host-resident n-gram weights,
before runtime headroom. The full BF16 download is about 114 GB.

The profile pins model revision `849378c8db0d4537b7c6731738147378729d8920`
and the December 4 resolution of `vllm/vllm-openai:qwen4`:
`sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`.
It retains the upstream Rust frontend, trusted reference tokenizer, prefix
caching, native NVFP4 KV, FP8 indexer cache and `qwen4` tool/reasoning parsers.
It uses TP1, four sequences and a fixed 128K context. Vision and optional MTP
speculation are disabled in this starting profile. SM121 is excluded because
the upstream recipe uses a different KV-cache format there.

The endpoint advertises the vLLM API's `none`, `low`, `high` and `xhigh`
reasoning levels; `none` disables thinking. The model card also describes
`off`, but the vLLM recipe uses `none` on the OpenAI-compatible API. Thinking
defaults to high. Sampling defaults come from the checkpoint generation config;
the publisher recommends temperature 1.0, top-p 0.95 and top-k 20 for thinking.

## Unsloth GGUF

The [Unsloth repository](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
is pinned to `85a51187d937d87d799be9a10fa30732ee31432c`. The profile selects
these exact files, totaling approximately 35.18 GB:

```text
UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf  23,664,328,800 bytes
UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf  11,520,258,240 bytes
```

The first shard's revision-pinned `--model-url` makes llama.cpp resolve both
parts from that same revision. The second shard contains
`per_layer_token_embd.weight`, the n-gram table, which the pinned runtime
can load lazily or eagerly. Allow host memory/page-cache headroom beyond that
table; neither mode promises acceptable performance under RAM pressure. The
persisted `/models` cache is isolated by model revision.

The image is llama.cpp v1.1.1, source revision
`1579b02545274244eb159d204218d8dfab37baf0`, resolved from `server-cuda` to
`sha256:e401af28fa80f68225d6190cec7e7d4c2743bb14cbfa0ec201a36abf12a4a620`.
The command uses the embedded Jinja chat template, one slot, an 8K context,
GPU layers, no image projector and the publisher's thinking sampling settings.
The pinned llama.cpp source supports the OpenAI-compatible `reasoning_effort`
field. The registry declares `none`, `low`, `high`, and `xhigh` for all Qwen4
GGUF profiles, including eager variants. See [reasoning effort](reasoning-effort.md)
for discovery and upgrading existing aliases; end-to-end forwarding on a live
server should still be tested. The GGUF profiles declare
`engine: llama.cpp` and run through Compose. Catalogs using the older
`engine: vllm` spelling with the official llama.cpp image resolve as
llama.cpp. Re-importing an original profile saves the current spelling.
Release any lease from the older launcher before reacquiring.

### Test UD-IQ4_XS on a 24 GB GPU

This profile uses the same pinned image and model revision. The main shard
is 19.1 GiB and llama.cpp memory-maps the separate 10.7 GiB n-gram table
from host storage. The profile starts with a fixed 128K context and one slot.
llama.cpp fits GPU offload to available memory. [Unsloth's split files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS)

From an initialized local Compose setup, select an idle GPU index and run
in tmux. The benchmark acquires the endpoint, generates replies at two
prompt lengths, and releases the lease. Allow space for about 32 GB of
weights plus the container image in the configured data directory.

```bash
ep=qwen4-35b-a3b-unsloth-iq4-xs
gpu=0
infer-stack catalog import "$ep" --backend compose
infer-stack benchmark run "$ep" --backend compose --allowed_gpus "$gpu" \
    --contexts 512,2048 --generation_tokens 128 --repeats 2 --timeout 7200
```

The command prints the path to the report, which includes startup time,
first-token latency and generation speed.

For an existing import, use `infer-stack catalog edit` and set
`runtime.max_model_len: 131072` for this endpoint. Release the old lease
before acquiring the revised endpoint. Set the client context window to
131072 and budget generation within that window.

An independent llama.cpp run with the same quantization and an F16 KV cache
on a 3090 reported 22,582 MiB allocated at a 133,120-token window. GPU memory
use can vary with the build, launch settings, and other processes.
[RTX 3090 memory measurements](https://ai.satyajit.si/articles/qwen4-35b-a3b#what-it-did-on-my-rtx-3090)

To exercise the longer window on a local GPU, run the same benchmark at
larger prompt targets with room for the benchmark’s appended suffix:

```bash
infer-stack benchmark run "$ep" --backend compose --allowed_gpus "$gpu" \
    --contexts 32768,114688 --generation_tokens 256 --repeats 1 \
    --timeout 7200 --request_timeout 1800
```

The earlier 4K configuration completed all 12 trials on one RTX 3090 with
512- and 2,048-token targets and a 128-token generation budget. Fresh requests
took 7.9–11.9 seconds to first streamed output and generated 4.6–4.8 tokens/s
end to end across the two target medians. A later 128K run completed all 18
requests up to about 115,000 input tokens. The sampled peak was 21.9 GiB.
[Same-GPU comparison](benchmark.md#long-context-comparison-on-one-rtx-3090)

### Try a 256K context on a 24 GB GPU

The opt-in variant uses the same weights and cache directory with one serving
slot, Flash Attention, and an 8-bit K/V cache. On one RTX 3090 at PCIe Gen3
×16, all six synthetic benchmark trials completed. A fresh 221,697-token
prompt took 108 seconds to first output and streamed 256 output tokens at
an estimated 30.8 tokens/s. Appending to the preceding prompt reached first
output in 0.86 seconds at 222,280 input tokens. The sweep used one repeat
per prompt target and measured serving performance. Long-context task
quality and offload distribution remain open. A repeat sweep completed all
24 Qwen4 requests with a sampled peak of 22.7 GiB and compared the profile
with two other long-context endpoints. [Same-GPU comparison](benchmark.md#long-context-comparison-on-one-rtx-3090)

```bash
ep=qwen4-35b-a3b-unsloth-iq4-xs-256k
infer-stack catalog import "$ep" --backend compose
infer-stack benchmark run "$ep" --backend compose --allowed_gpus "$gpu" \
    --contexts 114688,221184 --generation_tokens 256 --repeats 1 \
    --timeout 7200 --request_timeout 3600
```

Once the long prompt succeeds, set the client to model ID
`qwen4-35b-a3b-unsloth-iq4-xs-256k` and a total context window of 262144.

For all Qwen4 profiles, the registry carries `weight_floor: false`, which becomes
`placement.weight_floor: false` in the catalog. Otherwise a cached full-weight
download would turn the host-resident n-gram table into an incorrect GPU-memory
floor on later acquisitions. The explicit per-GPU VRAM requirement still applies.

## Prefer eager profiles with adequate host RAM

The December 5 experiments established that host RAM pressure can dominate
Qwen4 inference even when all generation succeeds and GPU VRAM is sufficient.
On a 3090 connected at PCIe Gen3 x2 (Toothbrush), changing only the declared
loading mode from lazy to eager while RAM was scarce did not improve throughput.
With the same eager 128K recipe and much more available RAM, 8K fresh generation
rose from 5.47 to 104.58 tok/s. The link remained Gen3 x2. On a second 3090 at
Gen3 x16 (Namek), an eager 256K recipe produced 97.84 tok/s at 8K and 39.85 tok/s
at a 216K target with ample RAM. The appended 222,188-token request started in
0.83 s and streamed at 39.65 tok/s (34.93 tok/s end to end).

Check available memory (not free memory or total installed memory) before
acquisition, and leave room for VMs and other services:

```bash
free -h
ep=qwen4-35b-a3b-unsloth-iq4-xs-256k-eager
infer-stack catalog import "$ep"
infer-stack benchmark run "$ep" --backend compose --allowed_gpus 0 \
    --contexts 8192,221184 --generation_tokens 256 --repeats 1 \
    --timeout 7200 --request_timeout 3600
```

The 128K eager variant uses `--load-mode mmap --lazy-mode off`, one slot,
Flash Attention and Q8 K/V just like the 256K eager variant; it reserves less
KV memory. Prefer it when 128K is sufficient. Eager mode is not memory locking:
Linux can still evict mapped pages. The 40 GiB available-memory suggestion gate
is a starting heuristic, not a tested lower bound. No aggregate host-RAM
reservation is made, and memory availability can change after import.

These profiles have not been tested for long-context task quality, for every
GPU class, or with all memory pressure levels. The exact reproducibility
conditions, earlier confounded runs and unresolved issues are recorded in
[the benchmark journal](../dev/journals/gpt-6.2-qwen4-memory.md) and
[the benchmark comparison](benchmark.md#qwen4-host-memory-residency).

## 196k F16 eager on a 24 GB GPU

The December 7 Namek run validated a 196,608-token (192 Ki-token) allocation
with F16 K/V, Flash Attention, and the same eager mmap command, pinned
UD-IQ4_XS weights, image and automatic fitting as the 256K Q8 eager profile.
All 15 trials succeeded on one RTX 3090 at PCIe Gen3 x16, reaching 189,340
input tokens. Sampled peak VRAM was 23,170 MiB (22.63 GiB). The 8K fresh
request streamed at 84.25 tok/s, versus 67.79 tok/s at the 184K target;
the largest extended-prefix request started in 1.07 s and streamed at
70.37 tok/s. See [the benchmark comparison](benchmark.md#qwen4-196k-f16-eager-on-namek).

This variant is included in normal hardware-aware suggestions, under the
same advisory 40 GiB available-host-RAM gate as the eager Q8 profiles. The
196k alias denotes the exact 196608-token window, not F16 model weights.
Choose it when F16 KV is desired and the smaller window is sufficient;
retain Q8 for its larger context or lower KV allocation. No quality
advantage from F16 has been established, and the export lacks contemporaneous
host-memory and GPU layer-offload measurements.

```bash
ep=qwen4-35b-a3b-unsloth-iq4-xs-196k-f16-eager
infer-stack catalog import "$ep" --backend compose
infer-stack benchmark run "$ep" --backend compose --allowed_gpus 0 \
    --contexts 8192,32768,114688,163840,188416 --generation_tokens 256 \
    --repeats 1 --timeout 7200 --request_timeout 3600
```

If the endpoint was already registered locally, inspect its saved definition;
normal suggestions do not overwrite existing endpoint settings. Set clients
to the exact 196608-token context and budget completions within that window.

## 128K F16 eager with vision on a 24 GiB GPU

The measured vision-enabled variant uses the same pinned UD-IQ4_XS model
and CUDA llama.cpp image as the eager text-only variants, with a 131072-token
window, F16 K/V, one slot, eager mmap and Flash Attention. It adds the matching
revision's `mmproj-F16.gguf` via `--mmproj-url` instead of `--no-mmproj`.
Normal GPU projector offload is enabled; the declared vision capability is
specific to this endpoint. The projector adds about 899 MB of download data
to the revision-specific cache. The existing 23.9 GiB per-GPU floor and
advisory 40 GiB available-host-RAM suggestion gate remain in effect.

Import and run the public paired benchmark on an eligible GPU (GPU 1 in the
Toothbrush experiment):

```bash
infer-stack catalog import qwen4-35b-a3b-unsloth-iq4-xs-128k-f16-eager-vision --backend compose
infer-stack benchmark run qwen4-35b-a3b-unsloth-iq4-xs-128k-f16-eager-vision \
    --compare-vision --backend compose --allowed-gpus 1 \
    --contexts 8192,32768,114688 --generation-tokens 256 \
    --repeats 1 --timeout 7200 --request-timeout 3600
```

Release any existing lease on that endpoint before benchmarking. Already
registered aliases retain their saved definitions; inspect them instead of
re-importing over local edits. Use the appropriate GPU index on other hosts.
After acquisition, `infer-stack test` with `--vision --effort none` checks
recognition. The gateway advertises vision, context and reasoning effort
metadata for compatible clients; refresh Pi discovery after acquisition.

Toothbrush completed 18/18 trials and both color tests with the projector
loaded. Fresh image generation was 98.45, 95.94 and 84.94 tok/s at the 8K,
32K and 112K targets. Sampled peak VRAM was 23,200 MiB (22.66 GiB), versus
22,484 MiB (21.96 GiB) in a separate historical 128K F16 text-only run.
The paired sweep measures the cost of supplying a reused image to an already
vision-enabled server, not the isolated cost of loading or executing the
projector. It does not establish larger-image/multiple-image performance,
visual reasoning quality or the performance of other context allocations.
See [benchmark details](benchmark.md#qwen4-128k-f16-vision-on-toothbrush)
and [vision usage](vision.md).

### Daily-use context selection on Toothbrush

The follow-up context sweep reproduced fast 128K F16 vision performance
under normal workstation load (3.15 s fresh TTFT and 102.35 tok/s at 8K).
At 139264 and 147456 allocated tokens, fresh 8K TTFT rose to about 9.6 s;
at 163840 it reached 15.93 s; the partial 196608 F16 vision run reached
29.06 s. Retain the bundled 128K F16 vision profile for responsiveness.
Larger F16 allocations work at the tested sizes but trade prefill speed
for capacity. The attempted 196k Q8 benchmark accidentally measured
128K F16 K / Q8 V. The corrected 196k Q8/Q8 vision run below is
the evidence for the longer-context profile. No KV-quality difference has
been established. See the
[context sweep](benchmark.md#toothbrush-vision-context-allocation-sweep-december-7)
and the journal for measured data and limitations.

## 196k Q8 eager with vision on a 24 GiB GPU

The measured `qwen4-35b-a3b-unsloth-iq4-xs-196k-q8-eager-vision` alias is
bundled for operators who need more context than the 128K F16 daily-use
profile. It changes only the allocated context to 196608 and both KV types
to `q8_0`. The pinned model revision, eager mmap, single slot, Flash
Attention, GPU F16 projector and other launch options are unchanged. It uses
the same advisory host RAM and GPU suggestion gates; neither profile pins
a local GPU index. On Toothbrush, use GPU 1:

```bash
infer-stack catalog import qwen4-35b-a3b-unsloth-iq4-xs-196k-q8-eager-vision --backend compose
infer-stack acquire qwen4-35b-a3b-unsloth-iq4-xs-196k-q8-eager-vision \
    --backend compose --allowed-gpus 1 --timeout 7200
```

If the alias is already registered locally, inspect it with `catalog endpoint
show` rather than overwriting it. Release its lease before benchmarking the
same GPU. A clean benchmark can resolve the bundled profile without manually
cloning or importing a recipe:

```bash
infer-stack benchmark run qwen4-35b-a3b-unsloth-iq4-xs-196k-q8-eager-vision \
    --compare-vision --suite long-context --backend compose --allowed-gpus 1
```

The corrected Toothbrush run passed all 30 paired trials through the 188416
prompt target (189432 maximum actual input tokens), with a 22.62 GiB sampled
peak VRAM. Text-only fresh TTFT was 3.22 s at 8K and 92.47 s at 184K, with
95.34 and 42.86 tok/s fresh generation respectively. Compared with the partial
196k F16 vision run on this host, prefill is much faster while long-context
decode is slower. This is not an isolated precision experiment: placement,
workstation load and runtime behavior can differ. Do not infer quality or
looping propensity from the throughput results. Retain 128K F16 vision for
routine work when quality is the priority; Q8 is the measured capacity
alternative. The [benchmark guide](benchmark.md#qwen4-196k-q8-vision-on-toothbrush)
contains the paired results and provenance caveats.

## Validation scope

Offline tests cover hardware selection, backend compatibility, model/image
identity, native parser/tokenizer flags, GGUF split URLs, rendered Compose
ports/aliases/cache mounts, and placement after weights are cached. They do
not establish GPU fit, tool-call quality, throughput, or working generation
on a particular workstation.
