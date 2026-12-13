# Breeze TTS 2 and standing workload bundles

## Goal and local Compose scope

Use the same GPU lease authority for language models and Breeze TTS 2. The
first migration retains the Local AI worker, long-form synthesis, asynchronous
speech jobs and least-outstanding gateway. The GPU reservation belongs to each
worker, not the CPU-only gateway. A Breeze endpoint alias represents one
claimable replica; the speech client always uses `breeze-tts2` at
`http://127.0.0.1:11441/v1`. LiteLLM remains the text-model front door. No chat
route is generated for a speech worker. Clients can continue to use their
existing Breeze URL and voice names.

## One-time migration

1. Install the revised Inferstack package (the bundled recipe is included in
   its wheel). Use Local AI's `breeze.sh setup` if its pinned model bundle and
   authorized reference voices have not been provisioned yet. Do not run both
   systems' Breeze deployments concurrently. In Local AI run `./breeze.sh stop`
   before handing the port and GPUs to Inferstack. The model directory is
   typically `/data/services/hf-repos/BreezeBlue/Breeze-TTS-2`; use the actual
   configured path. Use the existing `services/tts/voice-references` directory
   and its Ryan WAV/transcript. Weights and voice data are never copied into
   source control. Both directories are mounted read-only.
2. Identify the existing Qwen endpoint (not the model key) with
   `infer-stack catalog endpoint list`. The selected Qwen must fit on one GPU.
   Release any preexisting standing lease that should be managed by the slot;
   the workload command deliberately does not adopt or cancel other leases.
   Select the local Compose backend as usual.
3. Register the aliases and bundles. The GPU order specifies the Breeze worker
   retained in mixed mode and the GPU used by Qwen. Use `--pin-qwen` only if
   authorizing a change to an unpinned existing vLLM/llama.cpp endpoint; do not
   redefine that endpoint while it is leased. An already-pinned Qwen on GPU 0
   can instead use `--gpus 1,0`. Ollama's host pin must already match.

```sh
infer-stack catalog breeze \
    --model-dir /data/services/hf-repos/BreezeBlue/Breeze-TTS-2 \
    --voices-dir "$HOME/code/local-ai/services/tts/voice-references" \
    --qwen YOUR_EXISTING_QWEN_ENDPOINT --gpus 0,1 --pin-qwen --dry-run
# Review; repeat without --dry-run. Omit --pin-qwen if already correctly pinned.
infer-stack image build breeze-tts2
```

The image is also built automatically when first acquired. The pin preserves
Qwen's placement even when starting from chat-only. A second registration with
identical values is a no-op; differing existing Breeze or bundle definitions
are rejected rather than overwritten. Use `catalog edit` to manage changes.
Without `--qwen`, registration creates `tts-dual` and `tts-single` only.

## Daily use

```sh
infer-stack workload switch tts-dual --yes
infer-stack workload switch tts-chat --yes
infer-stack workload switch chat-only --yes
infer-stack workload status
infer-stack workload switch tts-chat --dry-run
infer-stack workload clear --yes
```

The default slot is `default`; `--slot NAME` manages an independent standing
set. `acquire`, `release`, `run`, TTLs and independent leases continue to work.
For example, `infer-stack acquire breeze-gpu0 --ttl 2h --env-file speech.env`
protects that specific replica. `infer-stack test breeze-gpu0` generates a
short WAV via the shared pool; per-replica readiness requires the named worker
itself to have synthesized startup audio and appear healthy in the gateway.

A switch resolves a catalog bundle, checks assets and previews capacity with
other active leases protected. It preserves compatible single-endpoint leases,
releases only obsolete leases in its owner namespace and evicts newly idle
deployments, then admits and waits for additions using the ordinary controller.
Each operation has the existing admission and publication checks; a separate
local SQLite workload lock serializes switches, not other lease operations.
A switch is **not atomic**. Concurrent lease acquisitions, image build failures,
startup failure or interruption can leave the slot partially switched; inspect
`workload status` and `leases`, resolve the blocker, then repeat the switch.
A dry run is a preview, not a reservation. Other active leases can prevent a
worker from being removed or a requested engine from fitting. No automatic
`release --all`, GPU migration, or force-kill of another owner's jobs occurs.
The namespace is an operator convention on the local trusted ledger, not an
authorization boundary. Remote control and Kubernetes are not supported here.

The existing gateway's routing database remains in Inferstack's runtime
storage across restarts. Membership changes recreate only the gateway and
removed workers, not an unchanged worker. There may be a brief gateway outage;
in-flight synchronous requests and unfinished jobs on removed workers can
fail. Jobs on retained workers remain addressable after gateway restart; jobs
are not transferred, and job execution state is not durable across worker
restart. `tts-dual` load balances across ready workers, not by alias.

Descriptors include `BREEZE_BASE_URL`, `BREEZE_MODEL`, and per-speech-alias
base URLs. A speech-only acquisition sets the OpenAI base URL to Breeze; mixed
acquisitions retain the text front door in `OPENAI_BASE_URL`. The speech pool
is keyless on loopback; do not expose it to untrusted networks. Speech aliases
are GPU/lease handles, not an API model selector or isolated per-caller queue.

## Remaining work / acceptance

- Live dual-GPU smoke test for image build, model startup, synchronous audio,
  async jobs, and all six directed transitions between the three profiles.
  Check exact GPU residency, unchanged container IDs and retained-job lookup.
- Verify installed-wheel packaging and CLI tests on a development environment
  with declared dependencies. Measure startup latency and VRAM on target GPUs;
  no measured VRAM threshold is claimed by this migration.
- Native pinned artifact/voice provisioning to eliminate the Local AI setup
  prerequisite. Generalize speech/model service capabilities rather than copy
  the gateway for every modality. Consider live membership reload and graceful
  job drain; do not assume seamless switching until tested.
- Add TUI workload selection and modality-aware endpoint presentation, remote
  access/auth, cluster support, and speech benchmarking separately. Keep Local
  AI's other engines untouched until each is deliberately migrated.
