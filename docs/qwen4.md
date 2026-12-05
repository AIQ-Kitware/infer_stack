# Qwen4-35B-A3B

Two text-only profiles are available in **Browse models** and through exact
registry import. Both use immutable model revisions and container image digests.
The native BF16 profile served requests through infer-stack on one RTX PRO
6000. The registered GGUF profile has offline validation.

| Endpoint | Runtime | Starting hardware | Context |
|---|---|---|---:|
| `qwen4-35b-a3b` | Official BF16 checkpoint, native vLLM | One 96-GiB NVIDIA GPU, SM90 through SM120 | 131072 |
| `qwen4-35b-a3b-unsloth-q4` | Unsloth UD-Q4_K_M, llama.cpp CUDA | One 32-GiB or larger NVIDIA GPU, Ampere or newer | 8192 |

These are provisional GPU requirements, not measured capacity guarantees.
Both profiles currently require Compose: the native profile needs a per-endpoint
vLLM image override, while the GGUF profile uses a custom container command.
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

Native BF16 is included in normal suggestions on matching hardware. GGUF remains
opt-in through import, `catalog suggest --include qwen4-35b-a3b-unsloth-q4`, or
`--all`. On unmatched hardware, import retains the proposed settings and warns;
it does not lower the placement requirement. Browse/import and edit deliberately
for different contexts, quantizations or CPU offload settings.

An offline preview requires no serving runtime, model download or GPU:

```bash
infer-stack catalog import qwen4-35b-a3b --simulate-hardware 4x96@12.0 --dry-run
infer-stack catalog import qwen4-35b-a3b-unsloth-q4 --simulate-hardware 1x32@8.6 --dry-run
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
loads lazily. Allow host memory/page-cache headroom beyond that table; the
profile does not promise acceptable performance under RAM pressure. The
persisted `/models` cache is isolated by model revision.

The registered GGUF profile requires at least 31.5 GiB of VRAM. On a 24 GB
RTX 3090, [Unsloth's UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS)
is a candidate for a separate short-context profile. Its main shard is
19.1 GiB and its 10.7 GiB n-gram shard can be mapped from host storage by
llama.cpp. Fit and generation on this GPU remain unverified.

The image is llama.cpp v1.1.1, source revision
`1579b02545274244eb159d204218d8dfab37baf0`, resolved from `server-cuda` to
`sha256:e401af28fa80f68225d6190cec7e7d4c2743bb14cbfa0ec201a36abf12a4a620`.
The command uses the embedded Jinja chat template, one slot, an 8K context,
GPU layers, no image projector and the publisher's thinking sampling settings.
No reasoning-effort capability is advertised until llama.cpp's effort mapping
has been checked with actual requests. This is a llama.cpp server routed through
the existing custom-launcher interface, not a native vLLM GGUF load.

For both profiles, the registry carries `weight_floor: false`, which becomes
`placement.weight_floor: false` in the catalog. Otherwise a cached full-weight
download would turn the host-resident n-gram table into an incorrect GPU-memory
floor on later acquisitions. The explicit per-GPU VRAM requirement still applies.

## Validation scope

Offline tests cover hardware selection, backend compatibility, model/image
identity, native parser/tokenizer flags, GGUF split URLs, rendered Compose
ports/aliases/cache mounts, and placement after weights are cached. They do
not establish GPU fit, tool-call quality, throughput, or working generation
on a particular workstation.
