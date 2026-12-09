# HyperQwen reasoning effort through LiteLLM and pi

Qwen3.8's chat template distinguishes **`low`**, **`medium`**, and **`xhigh`**.
`xhigh` is the model template's default if no effort is sent. `medium` inserts
no extra effort instruction, while `low` and `xhigh` insert different
instructions. These settings shape reasoning from the beginning; they are
**not** token-budget cutoffs. `minimal`, `high`, and `max` are *not* native
values in the stock Qwen3.8 template. Direct clients should send native values; cross-protocol requests through a
compatible gateway can use the explicit capability-based normalization below.

## Catalog and gateway

An endpoint opts in by declaring the template's actually supported levels:

```yaml
endpoints:
  qwen3.8-27b-dbirks-hyperqwen:
    engine: vllm
    model: qwen3.8-27b-dbirks-hyperqwen
    reasoning_efforts: [low, medium, xhigh]
    # ...your existing runtime/placement settings...
```

`infer-stack catalog suggest` supplies this declaration for the standard
HyperQwen endpoint and its hardware-specific variants. **Existing catalogs
are not silently rewritten**; add the line to each existing HyperQwen endpoint
if its declaration predates this feature.

The metadata follows the endpoint alias rather than the GPU deployment: it
survives static route rendering, dynamic LiteLLM route publication, and
coalesced deployments. LiteLLM receives:

```yaml
litellm_params:
  allowed_openai_params: [reasoning_effort]
model_info:
  supports_reasoning: true
  reasoning_effort_levels: [low, medium, xhigh]
```

This lets LiteLLM forward the field for a custom model name absent from its
built-in model map, and lets pi's LiteLLM provider discover supported levels.
The actual per-request parameter is OpenAI-compatible, so no
`chat_template_kwargs` conversion or server default is necessary:

```json
{"model":"qwen3.8-27b-dbirks-hyperqwen","messages":[{"role":"user","content":"Hello"}],"reasoning_effort":"medium"}
```

Changes to reasoning effort between client turns **do not restart the engine**.
The per-endpoint capability declaration is not a new vLLM launcher argument,
so no extra vLLM compile-cache variant is created.

## Gateway normalization for mixed client protocols

The bundled LiteLLM image is `ghcr.io/berriai/litellm:v1.112.3`. The same
`model_info.reasoning_effort_levels` list opts into LiteLLM's deployment-specific
reasoning-effort normalization, using its default upward rounding policy. The
list describes **native** engine capabilities, not every client spelling. For
example, Qwen4 accepts `low`, `high`, and `xhigh` (plus its server-side `none`
switch). An explicit positive `medium` request should round to `high`, and
`max` should clamp to `xhigh`. This is an effort translation, not an exact
reasoning-token budget. Explicit `none` is not promoted to a positive effort;
no effort is invented for a route with unknown capabilities. Native values
remain native. Infer-stack does not rewrite inference requests itself.

This is useful for Claude Code and other Anthropic-compatible clients: the
Messages API can translate a 2048-token thinking budget to `medium`, which
an unadapted Qwen4 chat template rejects. The older `v1.108.26` gateway
restored streamed thinking in the operator's test, but rejected that budget;
the newer release contains the per-deployment rounding mechanism. See
[LiteLLM reasoning effort](https://docs.litellm.ai/docs/completion/reasoning_content).

To adopt the bundled image on an existing stack, clear any explicit override
and apply the gateway-only change (pause in-flight requests first):

```bash
infer-stack config set litellm_image null
infer-stack config status
infer-stack config apply --force
```

The image change can restart LiteLLM without unloading resident models. For
Postgres-backed dynamic routing, back up the gateway database before upgrading;
image rollback does not undo database migrations. If using an older gateway
image intentionally, native effort discovery still works, but do not assume
that unsupported levels will be normalized. If an active route's metadata is
missing, `infer-stack apply` can rediscover and publish its llama.cpp capabilities.

For Anthropic Messages requests, the CLI now defaults to the Chat Completions
translation path. A single-turn response can succeed through llama.cpp's
Responses endpoint while a second request containing its reasoning history
fails with `item['content'] is not an array`. On the tested Qwen4 host, the
LiteLLM environment override forcing Chat Completions allowed a previously
failing Claude Code session to proceed. Persist that setting with
`infer-stack config set litellm_anthropic_transport chat-completions` and
`infer-stack config apply --force`; use `auto` to opt out. Older snapshots keep
`auto` until the configured change is applied. See [operations](operations.md#anthropic-messages-transport).

Run the opt-in smoke test against a ready reasoning-capable alias:

```bash
python scripts/check_reasoning_gateway.py qwen4-35b-a3b-unsloth-iq4-xs-196k-f16-eager
python scripts/check_reasoning_gateway.py qwen4-35b-a3b-unsloth-iq4-xs-196k-f16-eager --nonstream
```

It checks Chat Completions and Messages, defaults and explicit effort/budget,
reasoning and answer presence, normal termination, and single message start/stop
for Messages streams. It also replays the returned thinking blocks (including
signatures), checks an arithmetic follow-up, and performs a synthetic tool
call/result round trip with that history. It never executes generated tool
commands. Use `--single-turn-only` to skip the multi-turn/tool checks for a
model that does not support tools. `--show-thinking` prints the entire received reasoning
and answer. The diagnostic makes real inference requests, but neither changes
configuration nor manages leases. It exits nonzero on failure and reports the
HTTP error body with the master key redacted. It observes client-visible output;
check engine/gateway logs to establish the exact forwarded effort. Actual
behavior with a new image or transport must be verified on the serving host.

## llama.cpp: automatic capability discovery

For managed Compose `llama.cpp` chat endpoints, an undeclared effort list is
learned from the running server's `GET /props` response after a waited acquire
(or during `infer-stack apply` for an already-running leased deployment).
The server reports `chat_template_caps.reasoning_effort_levels` and rejected
levels. Infer-stack advertises only recognized, distinct reported levels and
adds `none` as the server's disable-thinking switch when selectable effort
is established. Older servers without this metadata, inaccessible or malformed
responses, and unavailable probes do not prevent acquisition. A failed probe
retains the last successful observation.

Explicit catalog `reasoning_efforts` declarations take precedence. The bundled
Qwen4 GGUF profiles (including their context variants) declare `[none, low,
high, xhigh]`; existing catalogs do not need to be rewritten to discover their
live capabilities. In particular, after upgrading infer-stack while a Qwen4
endpoint is running, run `infer-stack apply` and `/litellm-refresh` in pi.
If a server does not report usable levels, set the catalog field manually
according to the template's documentation.

Discovery uses the LiteLLM container's network to reach the specific managed
engine's `/props`, with a bounded timeout and no new exposed port or generation
request. Observations are cached in `llama_cpp_efforts.json` beside the rendered
Compose project, keyed by serving compatibility (including the model, revision,
image and structural launch configuration), not just an alias. They do not
change the catalog, model identity, or GPU placement. Acquisition probes again
so changed templates at an unchanged local path or image tag can be noticed.
A successful observation with no distinct supported levels clears previous
inferred levels; older/malformed responses do not. The cache is advisory:
manual declarations are authoritative, and this feature does not infer effort
from model names or discover arbitrary model metadata.

A newly learned or changed capability is published using the normal locked
reconciliation. Static routing may recreate LiteLLM once to publish the new
metadata (briefly interrupting gateway requests); the model container stays
running, and a waited acquire rechecks readiness. Dynamic routing updates the
managed route through the admin API. No unchanged observation causes a
republication. Pending operator-approved/staged publications are not promoted
by capability discovery. If publication is declined or fails, retry with
`infer-stack apply`. Without LiteLLM, clients can inspect the engine's `/props`
directly. Automatic probing is still specific to Compose llama.cpp. KubeAI
now preserves explicitly declared levels across its static and dynamic routes
and remembered upstream aliases; it does not automatically probe templates.

### Existing Qwen4 aliases still reporting no thinking

Registry updates are additive and do not edit local catalog entries, even if
an alias has the same name as a new bundled profile. A profile cloned before
reasoning support was declared may still be missing that field. After updating
the serving host, `infer-stack apply` should probe an active undeclared
llama.cpp endpoint and report discovered levels (or explain why the probe
could not read usable metadata). Check the gateway before blaming the client:

```bash
alias=qwen4-35b-a3b-unsloth-iq4-xs-256k-eager
url=$(infer-stack env OPENAI_BASE_URL)
curl -fsS "${url%/}/model/info" \
  -H "Authorization: Bearer $(infer-stack env LITELLM_MASTER_KEY)" |
  python -c 'import json,sys; print([(r.get("model_name"), (r.get("model_info") or {}).get("supports_reasoning"), (r.get("model_info") or {}).get("reasoning_effort_levels")) for r in json.load(sys.stdin).get("data", []) if r.get("model_name") == sys.argv[1]])' "$alias"
```

The expected result has `supports_reasoning=True` and the Qwen4 effort list
for an explicitly declared endpoint. A working gateway with a stale pi model
list needs `/litellm-refresh` and reselecting the model. If discovery cannot
establish levels, release the endpoint's own leases, then make the declaration
explicit and reacquire normally:

```bash
infer-stack catalog endpoint edit "$alias" \
    --set 'reasoning_efforts=[none, low, high, xhigh]'
```

Do not override template-specific levels for an arbitrary GGUF based on its
name. The above explicit list is for the pinned Qwen4 recipe, not a fallback
for unknown models. Live `/props`, LiteLLM and pi behavior require testing on
the serving host; inspecting the registry alone is not proof of discovery.

## pi

Install both pi packages in the client environment:

```bash
pi install npm:pi-provider-litellm
pi install npm:pi-effort
```

The current `pi-provider-litellm` requires Pi >=0.99.2 (older installations
may use `pi-provider-litellm@3.4.0`, but this route-level reasoning metadata
has not been checked with the older provider). Configure LiteLLM credentials
as normal (`/login litellm`, or your existing infer-stack/pi bridge). Then:

```
/litellm-refresh
/model
/effort
/effort medium
/effort xhigh
/effort low
```

The bare `/effort` opens a picker. These commands affect **subsequent
requests**, not the currently running request. `pi-effort` also has `/effort
default`; on HyperQwen that should leave the effort unspecified, letting the
chat template pick `xhigh`. These commands should continue to advertise native levels. Gateway
normalization of other client spellings is not a change to the chat template;
do not claim an unsupported value works directly at the engine.

## End-to-end smoke test on a running stack

Use the host's actual LiteLLM URL and an acquired HyperQwen endpoint:

```bash
export OPENAI_API_KEY="$(infer-stack env LITELLM_MASTER_KEY)"
export OPENAI_BASE_URL="$(infer-stack env OPENAI_BASE_URL)"
curl -fsS "$OPENAI_BASE_URL/chat/completions" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b-dbirks-hyperqwen","messages":[{"role":"user","content":"Reply with OK"}],"reasoning_effort":"medium","max_tokens":128}'
```

Repeat with `low` and `xhigh`, and check LiteLLM `/model/info` for the
capability metadata. A successful completion establishes forwarding; it does
not, by itself, quantify model quality or reasoning-token usage.

Sources: [HyperQwen gotchas](https://github.com/syv-ai/HyperQwen/blob/main/docs/gotchas.md),
[Qwen3.8 effort discussion](https://github.com/QwenLM/Qwen3.8/issues/217),
[pi-provider-litellm](https://pi.dev/packages/pi-provider-litellm),
[pi-effort](https://pi.dev/packages/pi-effort),
[vLLM reasoning outputs](https://docs.vllm.ai/en/stable/features/reasoning_outputs/).
