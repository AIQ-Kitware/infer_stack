# Breeze TTS 2 and standing workload bundles

## Goal and local Compose scope

Use the same GPU lease authority for language models and Breeze TTS 2. The
first migration retains the Local AI worker, long-form synthesis, asynchronous
speech jobs and least-outstanding gateway. The GPU reservation belongs to each
worker, not the CPU-only gateway. A Breeze endpoint alias represents one
claimable replica; the speech client uses the catalog runtime model alias and
loopback URL (defaults: `breeze-tts2`, `http://127.0.0.1:11441/v1`).
LiteLLM remains the text-model front door. No chat
route is generated for a speech worker. Clients can continue to use their
existing Breeze URL and voice names.

## Independent migration (keep existing Qwen leases)

From an Inferstack checkout, use the development-only importer:

```sh
uv run --with python-dotenv python -m dev.import_local_ai --local-ai /path/to/local-ai --dry-run
uv run --with python-dotenv python -m dev.import_local_ai --local-ai /path/to/local-ai --apply
# Stop the old Local AI Breeze service only, if running, before acquisition.
uv run infer-stack acquire breeze-tts2 --timeout 1800 --env-file speech.env
uv run infer-stack test breeze-tts2 --timeout 1800
# Later, release only this lease:
uv run infer-stack release --env-file speech.env
```

The importer reads the persisted root and service `.env` files and the TTS
service TOML; only the selected Breeze settings enter the local catalog.
It resolves model and voice directories, dtype, fast mode, long-form limit,
`TTS_BIND_ADDRESS` (falling back to `LOCAL_AI_BIND_ADDRESS`), `TTS_BREEZE_PORT`,
`TTS_BREEZE_MODEL_ALIAS`, `TTS_BREEZE_GATEWAY_TIMEOUT`, and
`TTS_BREEZE_START_TIMEOUT`. They are not compiled into the package. The
catalog runtime keys are `bind_address`, `port`, `model_alias`,
`gateway_timeout`, and `start_timeout` (Docker healthcheck startup grace;
`acquire --timeout` still controls the CLI readiness wait). The packaged
source/model revisions and Torch/CUDA build recipe are independently pinned;
the importer rejects a mismatch instead of substituting a different build.
The speech API is unauthenticated and accepts IPv4 loopback binds only.

The voice directory is mounted read-only. Discovery and startup synthesis
use actual readable, nonempty WAV/transcript pairs. An incomplete reference
is not advertised as a ready voice; an explicit request may supply `ref_text`.
The previous default is preferred only if its pair is complete. The startup
probe and `test` do not require any particular speaker. No voice recordings
or transcripts enter the catalog. Model and source assets remain external.

The imported endpoint has automatic GPU placement by default. The old
`TTS_BREEZE_GPUS` pool topology is intentionally not imported for a single
worker; `--gpu` is available for an explicit pin. The importer never acquires,
releases, or changes an existing catalog entry. The normal acquire default is
an infinite lease. Use `BREEZE_BASE_URL` and `BREEZE_MODEL` from the emitted
lease env file instead of a fixed address or API model name. A live Qwen
lease should remain untouched; if it occupies all eligible GPUs, admission
must fail rather than displace it. This does not require workload switching.

## Optional standing workload bundles

1. Install the revised Inferstack package (the bundled recipe is included in
   its wheel). Use Local AI's `breeze.sh setup` if its pinned model bundle and
   authorized reference voices have not been provisioned yet. Do not run both
   systems' Breeze deployments concurrently. In Local AI run `./breeze.sh stop`
   before handing the port and GPUs to Inferstack. Use the actual configured
   model directory and the existing `services/tts/voice-references` directory
   with at least one complete WAV/transcript pair. Weights and voice data are never copied into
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
    --model-dir /path/to/Breeze-TTS-2 \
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
The bundle generator uses portable defaults; set the same runtime connection
settings on every Breeze replica if you need a different speech URL or alias.

## Derive pinned profiles from an imported endpoint

Use the existing imported Breeze configuration as the source, rather than
recreating it from the portable defaults. These commands only edit the catalog:

```sh
infer-stack catalog endpoint clone breeze-tts2 breeze-gpu0 --gpu 0
infer-stack catalog endpoint clone breeze-tts2 breeze-gpu1 --gpu 1
infer-stack catalog bundle add breeze-dual breeze-gpu0 breeze-gpu1
```

The source endpoint and existing leases are unchanged. Release any independent
Breeze lease that would conflict with the new pinned aliases before activating
them. Other owners' Qwen leases stay protected. To select a named endpoint or
bundle in the default standing slot, open the TUI's **Workloads** dialog,
preview its keep/release/acquire plan, then confirm. **Clear standing workload**
releases only that slot. The ordinary **Acquire** button continues to create an
independent lease instead of changing the standing slot.

For a llama.cpp profile using its custom command and automatic layer fitting,
clone the endpoint and declare `runtime.pipeline_parallel_size: 2` together
with `placement.gpu_indices: [0, 1]`. This reserves both cards for the custom
launcher, without injecting vLLM parallelism flags. Preserve the pinned command,
cache, and context configuration; check the actual launcher supports layer
splitting and that both GPUs are eligible. Benchmark against one GPU before
assuming a speedup. This is not a tested dual-GPU serving recipe.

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
- Validate TUI workload switching on a live Compose deployment. Further
  modality-aware presentation, remote access/auth, cluster support, and speech
  benchmarking remain separate. Keep Local
  AI's other engines untouched until each is deliberately migrated.
