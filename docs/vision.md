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

## Toothbrush Qwen4 example: keep the text baseline

Clone the measured 128K FP16 eager endpoint under a separate alias. Check
the pinned projector URL before registering it (the exact revision and
server flags need verification on the host). If it is absent, locate the
matching projector at the same revision rather than silently using a
projector from main.

```bash
SRC=qwen4-35b-a3b-unsloth-iq4-xs-128k-f16-eager
MODEL="${SRC}-vision"
PROJECTOR=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/mmproj-F16.gguf
curl -fIL "$PROJECTOR"  # stop if unavailable

python - "$SRC" "$MODEL" "$PROJECTOR" <<'PY'
import sys
import subprocess
import yaml
from infer_stack.vision import projector_edit
src, dst, projector = sys.argv[1:]
raw = subprocess.check_output(['infer-stack', 'catalog', 'endpoint', 'show', src], text=True)
entry = projector_edit(yaml.safe_load(raw)[src], projector)
entry['served_name'] = dst
entry.setdefault('placement', {})['gpu_indices'] = [1]
subprocess.run(['infer-stack', 'catalog', 'endpoint', 'add', dst, '--yaml', '-'],
               input=yaml.safe_dump(entry, sort_keys=False), text=True, check=True)
PY
```

The FP16 eager text endpoint used 21.96 GiB sampled peak VRAM in the
previous benchmark. A projector plus image buffers adds memory; startup
success alone does not establish GPU residency. Check free host RAM, active
swapping, GPU residency and llama.cpp logs. If projector offload is needed,
use a distinct CPU-projector alias or release the current lease before
editing. Do not disturb unrelated GPU 0 workloads. Do not infer the fit of
256K vision from a text-only run. Use the existing Q8 128K alias as the
source only if you explicitly want a Q8 comparison.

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
