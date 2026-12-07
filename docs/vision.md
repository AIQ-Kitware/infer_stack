# Vision-enabled endpoints

An endpoint's `supports_vision` is an optional boolean capability advertised
through LiteLLM's model metadata. It is not a health check and it does not
load a vision encoder. Omit it to retain the gateway's normal discovery
behavior. Explicit `false` disables the advertised capability. Existing
text-only endpoints need no changes. Images use the OpenAI chat surface,
not `/completions`.

## Enable a llama.cpp projector

Use a projector matching the exact model revision. The editor removes old
projector/disable flags and sets both the launch arguments and the capability.
All unrelated launch, placement and output-budget settings are preserved.

```bash
infer-stack catalog endpoint edit "$MODEL" \
    --vision-projector "$PROJECTOR" --dry-run
```

Remove `--dry-run` to apply. `$PROJECTOR` is a public HTTP(S) URL or a file
path **inside the container**; configure a mount if using a host file.
Use `--vision-cpu` with the projector option to keep the vision encoder on
CPU (`--no-mmproj-offload`), or `--disable-vision` to remove the projector
and set `--no-mmproj`. Launch edits follow the existing lease guards and
require a new model deployment. Check the flags against your pinned server
image; not every llama.cpp build implements the same options.

For already vision-enabled servers (including external OpenAI-compatible
chat endpoints), `catalog endpoint add/edit ... --supports-vision true`
sets metadata only. Use `false` to explicitly advertise text-only support,
or `catalog endpoint edit ... --set supports_vision=null` to remove the
override. A llama.cpp endpoint explicitly disabling the projector cannot
advertise `true`. No projector is automatically downloaded based solely on
metadata. KubeAI receives the capability metadata, not a new llama.cpp
launcher. The interactive TUI remains text-only in this change.

## Measured Qwen4 profiles on a 24 GiB GPU

The bundled `qwen4-35b-a3b-unsloth-iq4-xs-128k-f16-eager-vision`
profile uses the same UD-IQ4_XS weights, pinned llama.cpp CUDA image and
revision-specific cache as the text-only Qwen4 eager variants. It loads the
revision-pinned F16 projector (`--mmproj-url`), leaves normal GPU projector
offload enabled, sets F16 K/V with Flash Attention, and uses one slot at
131072 tokens. Import it directly; no cloning or local projector edit is needed.

```bash
MODEL=qwen4-35b-a3b-unsloth-iq4-xs-128k-f16-eager-vision
infer-stack catalog import "$MODEL" --backend compose
infer-stack catalog endpoint show "$MODEL"
```

The profile appears in normal hardware-aware suggestions for eligible
Ampere-or-newer GPUs with at least 23.9 GiB VRAM and 40 GiB available host RAM.
The host RAM threshold is advisory, not a measured minimum or a reservation.
Explicit import remains available outside those suggestion conditions. The
profile does not hardcode Toothbrush's GPU index; use `--allowed-gpus 1` for
that experiment. Existing local endpoint entries are not overwritten; if you
already registered this alias, inspect its saved definition instead of importing
it over local edits. The text-only siblings remain unchanged.

On December 7, 2026, Toothbrush GPU 1 (RTX 3090, PCIe Gen3 x2) passed both
color recognition checks and all 18 paired text/image performance trials at
8K, 32K and 112K target input lengths. Peak sampled VRAM was 22.66 GiB;
median paired image/text streaming throughput changed by +0.29%. See the
[benchmark results](benchmark.md#qwen4-128k-f16-vision-on-toothbrush) and
[Qwen4 guide](qwen4.md#128k-f16-eager-with-vision-on-a-24-gib-gpu).
Check free host RAM, active swapping and llama.cpp logs before interpreting
performance. If GPU fitting becomes a problem, use a distinct CPU-projector
alias or release the current lease before editing. The larger 196k F16 vision configuration had much slower prefill on this
host; 256K vision remains unmeasured. The corrected 196k Q8/Q8 run passed
all 30 paired trials, so the longer-context profile is available as a separate
bundled alias. Use the 128K F16 variant for routine work when preserving KV
precision matters; the throughput tests do not establish Q8 reasoning
reliability or visual quality.

```bash
infer-stack catalog import qwen4-35b-a3b-unsloth-iq4-xs-196k-q8-eager-vision --backend compose
infer-stack acquire qwen4-35b-a3b-unsloth-iq4-xs-196k-q8-eager-vision \
    --backend compose --allowed-gpus 1 --timeout 7200
```

Use an available local GPU; GPU 1 is the Toothbrush example. See the
[196k Q8 benchmark](benchmark.md#qwen4-196k-q8-vision-on-toothbrush).

## Recognition smoke test

Acquire the endpoint first. The smoke test sends two deterministic PNGs,
one red and one blue, using the same prompt. It requires both correct final
answers, so an endpoint merely accepting image-shaped messages or returning
one constant answer does not pass. This is a basic recognition check, not a
vision quality benchmark. If the model spends the budget thinking, use a
supported low/no-thinking effort or increase `--max-tokens`.

```bash
umask 077
infer-stack acquire "$MODEL" --timeout 7200 --env-file qwen-vision.env
infer-stack test "$MODEL" --vision --effort none --max-tokens 512 --timeout 180
infer-stack test "$MODEL" --image ./diagram.png --prompt 'Describe this image.'
infer-stack routes list --json
```

`test --image PATH --prompt TEXT --expect ANSWER` additionally checks the
final response against a case-insensitive exact answer (ignoring trailing
period/exclamation mark). `--json` emits structured results; recognition
failures give a nonzero exit status. PNG, JPEG and WebP files up to 20 MiB
are accepted, with final decoding performed by the backend. The file is
sent as a base64 data URL, not as a local path. Only send images you are
willing to disclose to the configured server. The smoke test does not store
images in benchmark ledgers; server logging is outside its control.

Refresh Pi's model discovery after the route is published. Check that
`pi --list-models qwen4` reports image support, then test an actual image
in Pi as well. The metadata is a declaration, not proof of live capability.

## Image-aware performance sweep

Release the smoke-test lease before the benchmark, which owns its own lease:

```bash
infer-stack release --env-file qwen-vision.env --evict
infer-stack benchmark run "$MODEL" --backend compose --allowed_gpus 1 \
    --vision --vision-size 512 --contexts 8192,32768,114688 \
    --generation_tokens 256 --repeats 1 --timeout 7200 --request_timeout 3600
```

Or use `--image ./diagram.png` instead of `--vision`. This includes one
fixed image in every request, including calibration. The requested contexts
approximate total prompt tokens, not text alone. Targets below the measured
image/template overhead are skipped. The existing fresh/exact/extended
**text-prefix** conditions, TTFT, prompt/generation throughput, memory and
PCIe observations remain available. Image caching is not controlled by the
fresh-prefix condition. Compare with the same endpoint and contexts without
`--vision` to separate loading the projector from supplying images, and with
the original text-only endpoint to measure the full overhead. A successful
performance sweep does not establish correct image recognition.

Ledger/report workload identities include image SHA-256, MIME type, byte
size and PNG dimensions, not image data or local paths. Keep image identity,
resolution, GPU placement, precision, effort, and context settings fixed
when comparing repeated runs. No image-encoding-only latency is claimed.

### Paired text and image comparison

For a vision-enabled endpoint, run the native paired benchmark:

```bash
infer-stack benchmark run qwen4-35b-a3b-unsloth-iq4-xs-128k-f16-eager-vision \
    --compare-vision --backend compose --allowed-gpus 1 \
    --contexts 8192,32768,114688 --generation-tokens 256 \
    --repeats 1 --timeout 7200 --request-timeout 3600
```

This acquires one benchmark-owned lease, calibrates and measures text-only
requests, then calibrates and measures requests with a fixed 512×512 blue
PNG, and releases/evicts the deployment through the normal benchmark cleanup.
With three eligible context targets, this is 18 measured requests plus four
calibration requests. Use `--vision-size` to change the synthetic resolution
or `--compare-vision --image ./diagram.png` to use a local image. Do not add
`--vision` to `--compare-vision`: the latter already includes that workload.
The original `--vision` or `--image` mode still runs only the image sweep.

If you already acquired a smoke-test lease, explicitly release it before
benchmarking, e.g. `infer-stack release --env-file qwen-vision.env --evict`.
The comparison refuses an active lease for the endpoint, rather than taking
ownership of or releasing another client's work. The ordinary post-acquire
sharing guard is retained. The benchmark does not claim exclusive access to
an otherwise idle gateway; do not send unrelated requests while measuring.

Open the printed report directory for the live and final HTML report,
Markdown report, normal CSV/configuration files and `vision-comparison.csv`.
The paired comparison shows planned and successful pairs per target and
prefix phase, reported prompt/completion token counts, TTFT and generation
and end-to-end throughput changes. Percent change is the median of paired
image/text ratios minus one, expressed as a percentage. It is calculated
only from successful matched repetitions with both metrics reported, not
from unrelated historical configurations. A failed or skipped phase stays
missing; a zero baseline cannot supply a percentage. The append-only
benchmark ledger retains individual observations, memory and PCIe telemetry.
`infer-stack benchmark report` reconstructs the comparison from that ledger.

Both workloads use the **same vision-enabled runtime** and approximate total
input-token targets, not identical text lengths. Text and image prompts use
distinct synthetic seeds to avoid accidental text-prefix reuse across modes.
This measures the added cost of sending images to a loaded projector; compare
with a separate text-only endpoint under matched hardware/memory conditions
to measure the cost of enabling the projector itself. The text sweep runs
first and the image is reused during calibration and trials, so order effects
and cold-image encoding latency are not isolated. Inspect actual token counts,
cache observations and host memory conditions before interpreting deltas.

For portable context/precision matrices and automatic result archives, see
[benchmark campaigns](benchmark-campaigns.md). Use transient `benchmark run
--set runtime.max_model_len=196608 --suite long-context --compare-vision`
with the desired vision profile rather than cloning the catalog manually.
