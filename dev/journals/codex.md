## 2026-04-18 20:48:54 +0000
Summary of user intent: refactor `submodules/vllm_service` so named serving profiles become the first-class product abstraction for HELM-audit local serving, while keeping the compose and KubeAI paths usable and adding an explicit export seam for machine-usable HELM bundles.

Model and configuration: Codex (GPT-5-based coding agent), default in-session configuration.

I started by reading the existing catalogs, resolver, CLI, compose renderer, and KubeAI renderer before touching structure. The repo already had most of the ingredients: separate model and profile YAML catalogs, multiple backends, and HELM-oriented built-in profiles. The real problem is semantic drift. The code resolves a profile, but the resolved plan is still organized mostly around "services", model defaults, and incidental alias maps. That makes it harder to explain what the public identity is and harder to export a precise contract for helm_audit. My goal for this pass is to make the public serving-profile name intentional in the code, then keep the rest of the stack as a small compiler from that profile into backend-specific artifacts.

The main tradeoff I expect is between cleanliness and compatibility. A full rewrite into dataclasses or a brand-new manifest format would probably look tidy in isolation, but it would widen the change surface and make review harder. I’m choosing a modest refactor: keep YAML-driven catalogs and explicit Python dictionaries, add a normalization/schema layer for base models and serving profiles, and thread richer profile metadata through the resolver and exporters. That should make later documentation much easier while still preserving the narrow seam into helm_audit. The risk is that some older assumptions in templates or commands may still leak "service" terminology; I’ll try to preserve runtime compatibility while making the new naming story obvious in the resolved structures and new CLI paths.

Reusable design takeaways:
1. When a repo already has the right ingredients, prefer turning the intended abstraction into an explicit schema over inventing a new orchestration layer.
2. For reproducibility-sensitive work, transport shape and public identity belong in profile metadata, not as incidental router aliases.
3. Export seams are easiest to trust when generated artifacts are explicit, path handling is predictable, and machine-local values stay overridable instead of being baked into source templates.

Implementation outcome: I introduced a schema/normalization layer that separates base model metadata from serving-profile metadata, then pushed richer resolved profile identity into the plan, backend renderers, and a new HELM bundle exporter. I kept the compose and KubeAI backends intact, but made them consume explicit `serving_profile` and per-service identity fields rather than inferring everything from loose service names. I also added built-in audit-oriented named profiles for the active Qwen, GPT-OSS, Vicuna, and Pythia cases, plus compatibility handling for older `helm-*` names so the public CLI surface can emphasize the new names without hard-breaking prior references.

What surprised me: one unrelated legacy built-in profile referenced a missing model, and the first normalization pass caused that to poison every resolve attempt. That was a good reminder that catalog normalization should preserve inspectability rather than eagerly fail the entire repo. I changed the loader to keep invalid profiles marked as invalid and only fail when someone actually selects them. That feels like the right operational tradeoff here because it keeps the repo debuggable while still making profile-specific errors explicit.

Testing and confidence: I added focused tests for profile resolution, canonical-vs-legacy profile naming, KubeAI rendering, compose rendering, and HELM bundle export with a specific check that `gpt-oss-20b-chat` and `gpt-oss-20b-completions` export different client classes. I also ran a temp-workdir CLI sanity check for `verify-profile` and `export-helm-bundle`. I’m confident in the new named-profile flow and export seam. The main remaining risk is broader legacy-catalog cleanup: the built-in catalogs still contain older mixed/legacy profiles that were not fully redesigned in this pass, and they will deserve a later documentation and deprecation pass once the team agrees on the preferred public catalog surface.

Follow-up compatibility pass: this pass stayed narrow and corrected export contract mismatches rather than reworking the structure again. The big issue was that export behavior had drifted toward “backend implies client shape,” which produced the wrong result for KubeAI and also flattened away some useful audit-side distinctions. I changed the export path to use an explicit transport contract: GPT-OSS profiles now export the same LiteLLM/OpenAI-shaped `model_deployments.yaml` fields that the existing audit bundle expects; Qwen profiles can still export the direct-vLLM convention that the current audit-side Qwen bundle uses; and KubeAI-resolved profiles override those transport hints and always export OpenAI-compatible settings with `/openai/v1` and the public serving-profile name as the request model.

I also made the GPT-OSS migration alias more conservative. The old `helm-gpt-oss-20b` compatibility name now resolves to `gpt-oss-20b-completions`, not the chat variant, because the current audit runbook is effectively completions-first and explicitly treats chat as an opt-in secondary deployment. That change is less elegant than collapsing everything toward chat, but it matches the operational reality better and reduces surprise for existing users. I added exact-shape tests for the exported `model_deployments.yaml` files, plus checks for repo-relative versus machine-local `model_deployments_fpath` handling so the generated bundle examples align with the current `helm_audit` materialization seam instead of assuming a particular cwd.

Cross-repo ownership refactor: this follow-up moved the center of gravity back where it belongs. I added a benchmark-agnostic `describe-profile` surface in `vllm_service` that exports a generic serving-profile contract: profile identity, model identity, protocol/runtime details, backend-default access expectations, and optional additional access hints. The goal was to make the submodule explainable without mentioning CRFM HELM at all. Benchmark client classes, benchmark deployment naming, benchmark manifests, and machine-local bundle layout do not belong in the core serving-profile manager, so I did not add them to the generic contract. Instead, I left the benchmark bundle exporter in place only as a transitional compatibility path and made it print an explicit notice that the preferred owner is now the `helm_audit` integration layer.

The most delicate part was deciding what to do with the old `benchmark_transport` information. I did not want to blindly delete it, because some of those hints are still genuinely useful to external consumers. The compromise was to treat them as optional compatibility access hints rather than as the main contract. The generic contract now has a backend-default access surface plus optional additional accesses, which let the downstream benchmark adapter deliberately choose between routed OpenAI-compatible access and direct-vLLM access without forcing benchmark jargon into the core profile schema. That feels like a better long-term shape: serving profiles stay general, while integrations can still express sharp downstream choices.

I’m happier with the submodule after this change because its story is simpler: define named serving profiles, resolve them, render them, and describe them. The remaining benchmark exporter code is now clearly transitional debt rather than the repo’s identity. That is an acceptable temporary state because it preserves near-term operator usability while making the intended ownership boundary visible in both code and tests.

## 2026-04-18 22:06:28 +0000

Summary of user intent: keep the current ownership boundary intact, but harden the seam by giving `helm_audit` one small public contract-loading API to call and by preserving only serving-side access/auth hints in the generic contract.

Model and configuration: Codex (GPT-5-based coding agent), default in-session configuration.

This was a good reminder that “generic contract” does not mean “leave every consumer to reconstruct setup details.” The first contract work already moved benchmark translation out of the submodule, but the audit adapter still had to know too much about how to load config, force builtin catalogs on, simulate hardware, and resolve a profile. That meant the public seam was conceptually right but mechanically too wide. I added `vllm_service.contracts.load_profile_contract(...)` as a thin canonical entrypoint that loads config from the repo root, enables the builtin catalogs, applies optional backend and hardware overrides, resolves the selected profile, and returns the benchmark-agnostic contract. The important part is not the amount of code; it is that the policy now lives in one obvious place inside the serving repo rather than being reconstructed elsewhere.

I also tightened the access metadata slightly by making auth expectations explicit with `auth_required`. That still feels like serving-side information to me, because it answers a generic question external consumers need to know: is this access surface expected to require a credential, and if so which env-var convention goes with it? What I explicitly did not move back in are benchmark-only concepts like HELM client classes, benchmark deployment naming, or manifest logic. The generic contract remains useful for any future consumer that wants to inspect how to talk to a resolved service without inheriting benchmark assumptions.

The main tradeoff here is that `load_profile_contract` now imports config/resolution internals inside the submodule’s public contracts layer. I’m comfortable with that because the direction of dependency is still correct: public API over internals within one repo is fine, while cross-repo integration over several internals was the real smell. The tests now cover the new loader directly for the active Qwen and GPT-OSS variants so future refactors in config or resolution have a better chance of preserving the external contract shape.

Design takeaways:
1. A public contract is easier to keep stable when the same module also owns the canonical way to construct it.
2. Auth expectations are part of an access surface; benchmark client mapping is not.
3. When a lower-level repo exports a machine-readable contract, the highest-value public API is often a single “load and resolve this profile for me” function rather than a larger façade.

## 2026-04-18 22:26:38 +0000

Summary of user intent: do a narrow UX pass so a new user can follow the README and get either the Compose or KubeAI backend running without manually editing `config.yaml` or `models.yaml`, favoring one first-class setup command with flags and environment fallbacks.

Model and configuration: Codex (GPT-5-based coding agent), default in-session configuration.

This pass was mostly about making the CLI tell a more honest story. The repo had already outgrown the old “`init`, then edit YAML” posture, but the main branch UX still forced people back into it because the first real command that needed config would stop with “No config.yaml found.” The cleanest fix was not to make every command invent config on the fly, but to add a single `setup` command that writes or updates `config.yaml` from explicit flags or environment variables, then keep the common commands capable of taking a few important overrides without making users open files. That gives us one clear first-run habit while still keeping the config file as an inspectable artifact instead of hidden process state.

I chose to keep the override surface deliberately narrow and practical. `setup` accepts backend, active profile, compose command, ports, state/runtime paths, namespace, and ingress settings, with matching environment-variable fallbacks. Then `render`, `deploy`, `up`, `status`, `switch`, `smoke-test`, and the profile-inspection commands accept the most useful transient overrides such as backend, profile, namespace, ingress host, and compose command. The main tradeoff here is that not every config field became a flag, but that felt right for this stage of the repo. The goal was not to build a universal config editor; it was to make the common path copy/paste-safe and easy to explain later.

The subtle bug I had to guard against was stale renders under overrides. Once `deploy --backend kubeai --profile ...` becomes supported, a previously rendered Compose plan can look “fresh” even though it is for the wrong backend and profile. I fixed that by treating runtime overrides as a reason to re-render before `up` or `deploy`. That keeps the new override path trustworthy without changing the underlying plan/render structure. I also rewrote the README flows around `setup` and smaller chat-oriented examples for Compose so the built-in smoke test and direct curl commands align with the default request path instead of dropping users into a chat-vs-completions nuance immediately.

I’m confident in the new setup story because the added tests exercise it as a real CLI flow from an empty temp directory: `setup`, `render`, and backend-specific artifact generation, plus environment-variable fallback and transient backend/profile override behavior without persisting those overrides into the saved config. Remaining debt is mostly polish: `init` still exists as a compatibility command, and there are still many lower-signal config fields that are only file-driven. That is acceptable for now because the README no longer needs them for the happy path.

Design takeaways:
1. A copy/paste-safe setup flow is usually better served by one explicit config-writing command than by trying to make every command silently bootstrap state.
2. Allowing transient overrides is only safe if apply-style commands treat those overrides as invalidating prior renders.
3. README examples become much more trustworthy when they use profiles that naturally match the default smoke-test path instead of forcing special cases into the first-run experience.

## 2026-04-18 22:31:21 +0000

Summary of user intent: do a small follow-up UX correctness pass by making `switch` persist only the active profile while keeping one-off overrides transient, and make the KubeAI README path more honest by using a safer first-run example plus cleanup of small setup-first inconsistencies.

Model and configuration: Codex (GPT-5-based coding agent), default in-session configuration.

This pass was narrower than the prior setup work, but it fixed the most important remaining surprise in the new UX. The first setup-first design deliberately allowed transient overrides on common commands, but `switch` was still saving the fully override-expanded runtime config back to disk. That blurred the boundary between “use this override right now” and “persist this setting for future commands,” which is exactly the kind of silent mutation that makes operators distrust a CLI. I changed `switch` so it now loads the saved config, updates only `active_profile`, writes that back, and only then applies runtime overrides in-memory for the immediate build/render/apply step. That keeps `setup` as the general config-writing command and `switch` as the profile-switching command.

The interesting tradeoff was not technical difficulty, but deciding how much behavior to encode into tests. I chose one focused unit-style test around `cmd_switch` rather than more subprocess integration because the point here is semantic correctness: the saved file should keep its original backend, compose command, and namespace, while the invocation can still temporarily render/deploy with an override backend and namespace. That test gives us much better protection against accidental future regressions than another end-to-end happy path would have.

For the README, I took the safer option and changed the KubeAI getting-started flow to a smaller built-in profile, `qwen2-5-7b-instruct-turbo-default`, instead of the much heavier 72B example. That makes the first-run story more honest without turning the KubeAI section into a hardware tutorial. I also aligned a couple of small drifts introduced by the previous pass: the top-level example now shows `setup ...` followed by `render` instead of `render --profile`, the top-level `describe-profile` example uses the same smaller default profile, and the missing-config guidance points to the same Compose-first profile the README uses. That keeps the onboarding story consistent from error messages through the main command list and backend sections.

Design takeaways:
1. A command that persists state should save only the state it conceptually owns, even if it accepts extra runtime overrides for convenience.
2. When a README happy path is hardware-sensitive, a smaller built-in example is often better than a disclaimer about the larger one.
3. Small message drift matters in setup-oriented tools because users notice inconsistency before they understand the underlying model.

## 2026-04-18 23:53:31 +0000

Summary of user intent: do a focused KubeAI bugfix pass so local validation/render/deploy use the same resource-profile source as the Helm install flow, without requiring users to duplicate resource profiles manually in `config.yaml`.

Model and configuration: Codex (GPT-5-based coding agent), default in-session configuration.

This pass clarified a mismatch that had been hiding in plain sight: the repo was conceptually treating KubeAI Helm values as the thing we install, but still validating against `config.yaml.resource_profiles` unless that section happened to be present. The cleanest small fix was to introduce an explicit canonical local file, `generated/kubeai/kubeai-values.yaml`, and make the KubeAI path prefer that file as the resource-profile source of truth whenever it exists. I added a `kubeai-sync-resource-profiles --from-file ...` command, plus a `setup --resource-profiles-file ...` convenience hook, so the user can generate or handwrite one values file and then sync it into the repo-local location that `validate`, `render`, and the Helm install step all agree on.

I intentionally kept a compatibility fallback to `config.yaml.resource_profiles` when no synced KubeAI values file exists. The tests made it obvious that making the synced file mandatory would have turned this into a larger behavior change than the prompt asked for. The resulting model is: synced KubeAI values file first, config fallback second. That still solves the real bug because the new local file now overrides the stale or missing config case, which was the operational pain point. It also keeps the current setup/render path from breaking for users who have not yet adopted the sync step.

The other important detail was invalidation. Because `generated/kubeai/kubeai-values.yaml` is both the synced local source and the rendered Helm values artifact, syncing new resource profiles must invalidate any old plan so `deploy` cannot quietly reuse stale KubeAI artifacts. I handled that by removing `generated/plan.yaml` in the sync path. On the usability side, I tightened namespace messaging in `status` and `deploy` so a namespace mismatch now points users back to the configured `setup --backend kubeai --namespace ...` value instead of surfacing only raw command failure text.

The README changes stay focused on this plumbing fix. I replaced the old “HACK” section with the actual built-in profile names the repo expects, routed the generated file through `python manage.py kubeai-sync-resource-profiles --from-file values-kubeai-local-gpu.yaml`, updated the Helm install example to use `generated/kubeai/kubeai-values.yaml`, and added the preflight `helm list -n kubeai` / `kubectl -n kubeai get pods` check before the KubeAI backend flow. That makes the docs match the code path again, which is the real win here.

Design takeaways:
1. A local generated artifact can safely be the source of truth if there is an explicit sync step and render invalidates stale plans after that sync.
2. Compatibility fallbacks are worth keeping when they preserve an existing happy path without weakening the new preferred source of truth.
3. Namespace-sensitive Kubernetes errors are much more actionable when the CLI points back to the exact namespace-setting command users actually ran.

## 2026-04-19 00:03:50 +0000

Summary of user intent: revise the KubeAI resource-profile patch so the synced canonical input is no longer the same path as the generated render output, while preserving the original bugfix intent and keeping config fallback behavior intact unless the user explicitly adopts the sync flow.

Model and configuration: Codex (GPT-5-based coding agent), default in-session configuration.

This revision fixed the design seam the prior patch had introduced. Treating `generated/kubeai/kubeai-values.yaml` as both durable input and render output made `render` a hidden state transition, which is exactly the opposite of what a generated directory should mean. The new model is cleaner: `kubeai-values.local.yaml` is the explicit synced local input file, and `generated/kubeai/kubeai-values.yaml` is the rendered output artifact copied from the chosen input source for the current plan. That means a normal render no longer changes future source selection, and the old `config.yaml.resource_profiles` fallback keeps working until the user explicitly adopts the sync flow.

The important compatibility nuance was to preserve fallback semantics after render, not just before it. I changed KubeAI resolution so it prefers the synced local file only when that file exists; otherwise it continues using `config.yaml.resource_profiles`. Because the rendered artifact is now always derived from `deployment["resource_profiles_values"]`, changing config and re-rendering still updates the generated Helm values file when no synced local file has been adopted. Once a synced file exists, it wins intentionally, and that win is now explicit and inspectable rather than an accidental side effect of having rendered once in the past.

I also tightened the non-lossy requirement by preserving raw `resourceProfiles` entries from the synced values document instead of normalizing them down to only the currently understood fields. Validation still only cares about profile names, but rendering now writes the synced values document back out verbatim enough to keep extra supported or unknown keys like `extraField` intact. That felt like the right compromise: preserve structure when the user intentionally synced a Helm values file, but keep the internal config fallback simpler for the legacy path.

Design takeaways:
1. Generated output should be derivable from canonical state, not reused as canonical state itself.
2. A compatibility fallback is only real if normal output generation cannot silently disable it.
3. When syncing user-supplied Helm values, preserving unknown keys is often safer than inventing a lossy normalization layer.

## 2026-04-19 00:07:41 +0000

Summary of user intent: apply the smallest clean fix for the remaining KubeAI regression by making `deploy`/staleness detection notice changes to `kubeai-values.local.yaml`, while preserving the new source-of-truth split and the config fallback behavior.

Model and configuration: Codex (GPT-5-based coding agent), default in-session configuration.

This was a narrow but important follow-up. Once `kubeai-values.local.yaml` became the explicit canonical synced source, it also became a real input to the rendered plan, which means staleness detection had to treat it the same way it already treats `config.yaml`. Without that, `deploy` could keep reusing an older rendered plan after the canonical local file changed, which would undercut the whole point of having a synced source in the first place. The fix was intentionally small: when the backend is `kubeai`, `render_is_stale()` now compares the modification time of `kubeai-values.local.yaml` against the current rendered outputs and forces a rerender if the local file is newer.

The tests here matter more than the code size. I added one direct stale-check test and one deploy-rerender test because they pin two different promises: first, that the CLI recognizes the canonical local file as an input to render freshness, and second, that `deploy` actually consumes the updated canonical file rather than merely reporting “stale” in theory. I kept the existing config-fallback test in place so the repo still proves the legacy path is unaffected when no synced local file exists.

Design takeaways:
1. Once a file becomes canonical input, stale detection must treat it as input everywhere apply-style commands rely on freshness checks.
2. A clean source-of-truth split is only complete when freshness logic follows the same split.
3. Focused tests around stale detection are worth adding because timestamp-based bugs are easy to reintroduce during unrelated CLI cleanup.

## 2026-10-01 19:28:25 -0400

User intent: make Kubernetes inventory, detailed readiness, K3s bootstrap and
KubeAI installation first-class kwconf commands, then fix the real-machine
Compose-to-KubeAI migration failures (stack down left the old recovery identity,
gc threw ProfileMismatch, status hid the active backend, sudo diagnostics implied
an all-clear, and the vLLM pod received served-model-name twice). Validation is
on this VM with fake runtimes; the maintainer will exercise the GPU machine.

Model/configuration: GPT-6 (Codex), Default collaboration mode, standard session
configuration; the exact reasoning-effort setting is not exposed to this agent.
No sub-agents used. No real-host bootstrap/install mutations performed.

I extended the existing kube ModalCLI and KubeManager rather than introducing
another shell implementation. Independent probes retain their own errors; node
GPU facts cannot depend on installed chart configuration because they determine
that configuration. Inventory describes facts; readiness applies dependency
policy. Bootstrap is a provider adapter with a read-only default and explicit
apply; working clusters/kubeconfigs win over installation convenience. The local
K3s restart gate verifies cluster identity, and unknown runtime state never means
quiescent. NVIDIA driver/toolkit installation remains host-distribution work.
Helm 0.17.1 NVIDIA plugin/GFD behavior is retained. KubeAI upgrades share
kubeai_ops and protect tokens in temporary 0600 values files.

The migration failure clarified that runtime teardown and recovery epoch
ownership are separate operations. The chosen ledger rotate command previews
and rechecks quiescence under the publication lock, archives SQLite using its
backup API (including WAL), then atomically clears archived rows and publishes
the new configured backend snapshot in the same database. Keeping the database
inode avoids stranding already-open processes on a renamed old ledger. Archive
publication precedes reset; interruption before reset retains old state and
interruption after commit is a no-op on retry. Active leases and strict runtime
objects block rotation. Catalog/settings files remain authority and untouched.
GC reports a mismatch before mutation; status names both backend identities and
reads old rows with their frozen backend. KubeAI's engine_vllm.go injects the CR
served name before spec.args; an optional flag in the shared arg builder removes
only infer-stack's own served-name emission for KubeAI, preserving Compose and
arbitrary extra arguments.

I am confident in the node/config separation and archive transaction design;
remaining risk is integration behavior on a real K3s host, particularly runtime
PATH discovery, chart rollout timing and configured API routing. Final combined
focused validation passed 213 tests. The full suite passed 1098 tests with 7 skips
and 8 existing cleanup/ResourceWarnings. `ty check ./infer_stack`, the CI flake8
E9/F63/F7/F82 gate, scoped Ruff checks of changed implementation/new tests, and
`git diff --check` passed. Actual entrypoint help tree, all five kube leaves,
ledger rotate, status, gc and both GPU/sudo doctor forms were inspected. A
standalone simulated integration using real Controllers/SQLite and fake runtime
commands exercised acquire/refusal, clean GC refusal, preview/rotation/retry,
archive inspection and subsequent KubeAI acquire successfully. Read-only probes
on the VM's existing CPU K3s cluster retained both node facts and diagnosed the
missing plugin, unready node and unavailable configured API. No setup mutation
was performed. Remaining acceptance is the maintainer's GPU host: inventory and
doctor, bootstrap/install preview then explicit apply where needed, followed by
both detailed and operational doctor checks with the intended namespace/API URL.

Reusable takeaways: prerequisite inventory must precede configuration that
consumes it; teardown does not erase persistence ownership; SQLite history
rotation should preserve live connections and change epochs transactionally.

## 2026-10-01 20:12:00 -0400

User intent: extend the TUI with efficient Kubernetes node/cluster reporting and
controls, then prioritize the real-host review of the previous setup work before
resuming that UI task. Model/configuration: GPT-6 (Codex), Default collaboration
mode; reasoning effort not exposed. Commit attribution requested by the user is
GPT-6.1-Sol. No sub-agents. TUI work was paused and stashed during this review.

The review exposed three product boundary mistakes: admin credential access was
made too broad, provider=k3s reused whatever admin context was selected, and an
optional NVIDIA DaemonSet with no targets counted as unhealthy. Root K3s config
now remains 0600; the invoking user gets a private, atomically refreshed 0600
copy. This accepts certificate refresh maintenance in exchange for preserving
other users' privileges and unrelated kubeconfigs. Explicit K3s provisioning
always scopes reconciliation to that local copy. A worker's local membership is
reported independently from its admin context, and an active agent must match
requested server/name/version before join may return idempotently.

RuntimeClass existence is a cluster fact, not evidence of node handlers. The
inventory now reports observed nvidia-runtime pod startup separately per node;
unknown handlers block detailed readiness rather than implying success. Explicit
bootstrap/install can run tiny node-specific runtime canaries without reserving
a GPU, retaining completed pods as diagnostic evidence. This avoids taking busy
GPU capacity merely to test a handler. Successful startup proves the observed
runtime invocation, not future driver health. Kube setup is deprecated and routes
to the native install leaf so the shell-visible workflows share policy. Readiness
waits report changed states and final generation verification; KubeAI includes
node/image/replica detail with one pod list for nonfatal diagnosis.

Review validation: 207 focused tests passed; the full suite before restoring
the TUI passed 1194 tests with 3 skips and 8 cleanup/ResourceWarnings. An
additional startup-detail regression passed in the review module (15 tests).
Type checks, CI flake8, scoped Ruff, shell syntax and actual entrypoint help
checks passed. Remaining real-host checks include private credential access/
refresh, stale-EKS context isolation, active-worker config inspection, and runtime
canaries on aiq-gpu/namek. No real cluster mutation is part of this work.

## 2026-10-01 20:29:02 -0400

User intent: resume the Kubernetes TUI work after the bootstrap review and
make logical commits. Model/configuration: GPT-6 (Codex), Default collaboration
mode; reasoning effort not exposed. User-requested commit attribution:
GPT-6.1-Sol. No sub-agents.

I separated the review corrections from the TUI changes. The dashboard needs
live scheduling facts cheaply; running full inventory/Helm/API diagnosis every
ledger tick would create avoidable latency and subprocess load. kube.monitor
instead gathers three batched lists, retains independent errors, and computes
scheduled GPU requests across namespaces. It explicitly does not call those
requests utilization. Runtime evidence remains observed pod startup, never a
claim inferred from a cluster RuntimeClass. The cached Cluster tab samples at
least 15 seconds apart only while visible; ledger/instance observation has its
own cadence, and non-overlap guards prevent canceled Textual workers from
leaving duplicate subprocesses behind. Existing node GPU parsing and residency
parsing supply tables and cached Instances data. Doctor is deliberate/on-demand. Log followers pause while their tab is hidden;
returning retains backend action output captured in the meantime. Textual
Expanded/Collapsed messages need their own handlers for immediate gating;
relying on the base Toggled message delayed the update until a timer tick.

Control reuses the existing lifecycle manager: node actions preview affected
workloads, warn about emptyDir loss or Compose ownership handback, confirm, then
recheck before mutation. Apply stays with the controller; Down works for Model
renders without a local gateway file, confirms Model/gateway teardown, retains
leases, and holds the publication lock. Mutations invalidate caches. The endpoint
editor exposes resource_profile rather than physical GPU indices on KubeAI.
Compose behavior and host metrics remain available; local metrics are explicitly
labeled as local on the cluster backend. The tradeoff is bounded polling rather
than persistent Kubernetes watches: this avoids adding a second client/session
lifecycle, and count-based tests pin the request budget. Small retained runtime
canaries prove an observed invocation, not permanent future handler health.

Validation: 79 existing TUI tests and 11 new Kubernetes TUI tests passed (90 total),
including hidden log streams and captured action output. The
final combined full suite passed 1206 tests with 3 skips and 8 cleanup/ResourceWarnings.
A final N/A representation check passed 49 review/readiness tests. Type checks,
CI flake8, scoped Ruff and diff whitespace checks passed. A read-only headless
TUI run against this VM's actual K3s cluster showed two node rows and four pod
rows with no probe errors; screenshot /tmp/infer-stack-kubernetes-tui.svg.
No real Apply/Down/node/bootstrap/install action was invoked. Maintainer
validation remains the GPU hosts' credential refresh, actual agent membership,
canary startup, and confirmed node handoff with real workloads.

## 2026-10-01 20:55:21 -0400

User intent: correct the reviewed KubeAI 40-character Model-name blocker,
refresh runtime canaries on explicit apply, and make GPU-worker join verification
explicit. Keep the long e2e identity and logical commits. Model/configuration:
GPT-6 (Codex), Default collaboration mode, reasoning effort not exposed;
user-requested attribution GPT-6.1-Sol. No sub-agents.

The name budget belonged in model_name_for, shared by rendered Models and gateway
routes. Kubernetes DNS validity alone did not imply CRD validity. Short names
retain their existing identities; overlong names reserve an eight-character
SHA-256 digest of the full served identity and the existing deployment tail.
Simple truncation would merge distinct models sharing a prefix. This changes
only names which the existing KubeAI CRD could not accept. The regression keeps
HuggingFaceTB/SmolLM2-135M-Instruct and checks the two dedicated Model/route
identities together. A first test unnecessarily invoked gateway apply with a
fake HTTP implementation that never completed dynamic registration; interrupted
after 73 preceding passes and restricted this rendering regression to its actual
contract. No real workload was created by that test.

Naming validation: tests/test_leasing_kubeai.py passed all 74 tests, including
short/boundary names, static/dynamic long-prefix collisions, dedicated
separation, and the exact long e2e Model with matching gateway routes. Type
checks, scoped Ruff and whitespace checks passed. The script's long alias is
unchanged. Read-only probes found an existing CPU KubeAI chart and no managed
Models on this VM; its API needs a temporary port-forward before e2e.

The second correction separates historical observation from explicit verification.
Every bootstrap/install apply replaces infer-stack-owned canaries on all GPU
nodes, even when old pods or currently running workloads supplied evidence.
Bootstrap tracks nodes checked during that invocation to avoid recreating
canaries on every readiness poll. Unrelated same-name pods remain protected;
failed fresh waits abort installation. Inventory retains historical startup
facts with evidence state/timestamp and explicit wording. A successful old
container start is valuable diagnosis, but cannot establish today's handler.

Worker join now detects local GPU products best-effort after membership is
established and warns that drivers/toolkit and control-plane readiness are
separate. It directs the operator to check the specific worker's allocatable
GPUs, GFD product/memory and fresh runtime canary, so aiq-gpu's four GPUs cannot
mask namek exposing zero. This is an explicit warning, not automated driver
installation or a claim that worker-side admin credentials exist.

Focused runtime/CLI tests: 72 passed. This includes repeated bootstrap/install
canaries, historical timestamps, later runtime breakage, unrelated pod refusal,
dry-run nonmutation and RTX 3090 join output. Type checks, CI flake8, scoped
Ruff, compileall, shell syntax and diff whitespace checks passed. Actual kwconf
join help and read-only inventory were inspected. Real e2e runs from a frozen
source snapshot with the unchanged script, E2E_MODEL=HuggingFaceTB/SmolLM2-135M-Instruct,
E2E_RESOURCE_PROFILE=cpu, E2E_BASE_URL=http://127.0.0.1:18000/openai/v1,
and all default dynamic/replica/gateway phases enabled. The optional sized,
make-room and remote-node phases remain disabled by their normal defaults;
this VM has no GPU and its old container worker is NotReady. A temporary local
port-forward supplies the installed chart's API. Initial real generation
already passed; the full result is pending.

Full unit validation: pytest -q passed 1218 tests, 3 skipped, 8 existing cleanup/
ResourceWarnings (133.24s). Extended Ruff on tests/test_leasing_kubeai.py reports
three import-order findings; checking the parent commit via stdin reproduces
the identical three findings. They predate this correction and are left alone.
CI flake8/type checks and scoped Ruff on changed production/readiness files
remain green. The real CRD has accepted the shortened dynamic long-name Model,
and the gateway has registered its route; generation is still in progress.

Real e2e completed with exit zero and PASS: kubeai backend end-to-end lifecycle.
The unchanged long identity passed static generation, two keep-warm replicas,
two dynamic dedicated deployments and independent route teardown, dynamic key
rotation, in-cluster NodePort generation/doctor, Secret rotation and gateway
teardown. Log: /tmp/infer-stack-review-e2e.log. Post-run probes confirm zero
managed Models, no infer-stack-gateway Deployment, and no gateway Docker
containers. The temporary port-forward was stopped. The script's cleanup left
root/container-owned temporary PostgreSQL data with a permission warning;
no running database/workload remains. GPU canary freshness and a real RTX 3090
worker's join/placement/generation still require aiq-gpu/namek validation.

## 2026-10-01 22:29:42 -0400

User intent: correct the TUI/status review on top of the already committed name
and canary fixes; secondary review also asks for CLI replica counts and truthful
historical-runtime doctor warnings. Keep efficient monitoring, kwconf and Compose
semantics, and make logical commits. Model/configuration: GPT-6 (Codex), Default
collaboration mode; reasoning effort not exposed. Requested commit attribution:
GPT-6.1-Sol. No sub-agents.

I kept Model declaration as observation rather than changing the backend's
ownership contract. A shared replica helper understands the actual nested
KubeAI CR status and older flat counters, retaining unknown counts. Model/pod
samples derive declared/scheduled/container-running/replica-ready stages. The
API picker requires positive ready-replica evidence and labels generation as
unverified until an explicit successful request. Last-generation proof belongs
to an endpoint/pool; it does not prove every dedicated deployment or replica
served a request. Proof is scoped to observed Model/pod incarnations and removed
when replacement/restarts, readiness loss or failures invalidate it. No passive
generation probes are introduced.

The global observation still costs one Model list at the existing cadence; it
previously spent that request on observe() and threw the status away. Fresh
Cluster samples are reused, and its three list reads remain visible-only. Tests
that injected slow observe() now inject the actual Model query seam, with count
budgets for the independent global and Cluster workers. Historical runtime
startup becomes WARN/evidence rather than an ok claim of fresh verification;
unknown/failing handlers still fail and explicit apply still creates new canaries.

The KubeAI editor hides image/command and retains environment. Existing custom
launches are refused during edit instead of silently erased, and rendering now
rejects image overrides as well as command/mounts. vLLM data parallelism is
explicitly distinguished from independent KubeAI pod replicas. Compose keeps
its image/command controls. I prefer rejection to inventing unsupported CR fields
or pretending an ignored image override changed the realization.

Combined correction validation: 149 backend/CLI/readiness focused tests passed;
97 existing/new TUI tests passed before the three extra editor-refusal cases,
and those four editor cases passed separately. The final full suite passed
1231 tests, 3 skipped, 8 existing cleanup/ResourceWarnings (137.18s). Type check,
CI flake8, scoped Ruff, compileall, shell syntax and whitespace checks passed.
The previously confirmed three import-order Ruff findings in the pre-existing
KubeAI test module remain untouched. Actual kwconf inventory/doctor help and a
read-only headless TUI against the VM cluster passed (two nodes, four pods, no
probe errors). No workload or host mutations occurred in this correction.
The earlier unchanged long-model CPU e2e passed; GPU placement/generation and
fresh worker/runtime tests still need aiq-gpu/namek. Readiness and editor changes
are committed separately so operator-evidence policy is reviewable on its own.

## 2026-10-01 23:13:37 -0400

The user wants easier worker onboarding and GPU acceptance for namek (one
3090), then yardrat (two heterogeneous GPUs) and aiq-gpu2 (four smaller GPUs),
while correcting three focused TUI review findings. Model/configuration: GPT-6
Codex, Default collaboration mode; reasoning effort is not exposed. Commits
retain the requested GPT-6.1-Sol co-author attribution.

I separated evidence identity from sampling detail: a Model-only observation
retains known pod incarnation only when Model UID/generation agrees, while
fresh pod observations and readiness loss remain authoritative contradictions.
Old asynchronous failures now invalidate only their own incarnation's proof;
late success likewise cannot alter a replacement. The editor and renderer now
share the stock KubeAI launch capability policy, including mounts and legacy
recipes. This protects evidence from UI tab changes without pretending stale
pod observations are current pod facts. Focused TUI/backend validation: 97
passed; scoped Ruff passed. A temporary missing local render variable during
refactoring was caught by focused tests and corrected before commit.

The onboarding design should separate local agent membership from explicit
administrative access and test the named worker rather than total cluster
capacity. Mixed-product nodes need actual device observations: a product label
on a node cannot promise which physical GPU Kubernetes will allocate. I am
building a package-native, reviewed plan/apply path with isolated test resources,
exact placement checks, real generation and ownership-limited cleanup. Driver
installation remains an explicit host prerequisite rather than an implicit OS
migration. Real GPU acceptance will be run by the maintainer, not on this VM.

The worker path is now `kube k3s export` on the server (private join bundle),
`kube k3s onboard NAME` on the worker (plan/apply), and `kube node test NAME`
for repeat acceptance from any admin host. Export writes 0700/0600 artifacts,
rewrites only the copied server URL, identifies ownership by cluster CA, and
writes its manifest first so interrupted export can resume. Onboard requires
explicit matching admin access and existing host driver/toolkit, infers server
version, reuses membership validation and the existing plugin/chart installers,
then waits for this worker's exact expected resources. Stale EKS context does
not define its target. I intentionally did not add an OS package/driver upgrade
policy to a cluster join command.

Acceptance reserves all expected GPUs briefly for a fresh NVML device query,
then one GPU for a Model rendered through the existing backend. It asserts the
actual node, request/limit/runtime, replica readiness, serving GPU identity and
real generation response. The temporary Model is outside the lease managed
selector, so no second ledger authority can prune production Models. Stable
node profiles are added through the shared Helm helper with existing version
and values preserved; profiles remain for reuse, while exact owned run resources
are cleaned on failure/success. Interrupted runs have explicit ownership-checked
cleanup, not namespace-wide deletion. Heterogeneous nodes report every UUID,
product and memory; they do not claim generation on every product or GPU-index
selection. Pod startup polling replaces a long opaque wait and emits changes.

Focused CLI/backend/readiness/TUI validation initially passed 228 cases; worker
acceptance/export tests now cover additional cases. The first full-suite run
passed 1251 with 3 skips and 8 existing ResourceWarnings; final validation follows
after the last export and preservation regressions. Manual root CLI simulations
for namek, yardrat and aiq-gpu2 all passed, with real kwconf parsing/rendering and
fake command/HTTP seams (`/tmp/infer-stack-worker-simulated.log`). A real VM
loopback service forward returned /models HTTP 200 and was stopped on exit;
no worker join, GPU workload, chart upgrade or credential export ran on the VM.

Final validation: focused suites 233 passed; final full `pytest -q` 1256 passed,
3 skipped, 8 pre-existing cleanup/ResourceWarnings (140.19 seconds), using
`/tmp/infer-stack-venv/bin` (CPython 3.14.6). `ty check infer_stack`, CI flake8
(E9/F63/F7/F82), scoped Ruff for all changed Python/new worker/TUI tests,
compileall, shell syntax and diff whitespace checks passed. Real help tree and
kube/node/test/k3s/onboard/export help were inspected. Export --plan created no
files. A real read-only VM node-test JSON plan returned exit 1 and correctly
reported Ready but zero allocatable GPUs/missing GFD, rather than using another
node as evidence. The full worker hardware/generation acceptance remains for
namek/aiq-gpu, with heterogeneous generation limited to one allocated GPU per
run. No maintainer design decision is needed to try that documented workflow.

The documentation is committed separately from implementation: README links the
worker recipe, cluster setup gives the exact private export -> secure transfer
-> onboard plan/apply sequence plus repeat node tests and interrupted cleanup,
and the broader dev e2e comments distinguish worker acceptance from its
namespace-wide lifecycle assumptions. This preserves one Python installer
implementation while making the operator's path concrete for all three planned
worker shapes.

## 2026-10-06 18:40:02 -0400

Model: GPT-6 (Codex; weights/config variant unknown).

The user asked whether treating scheduler cancellation as failure had broken
lease cleanup. The command wrapper owns acquisition and release in one process;
there is no scheduler release dependency. Real SIGTERM exposed an older defect:
Python's default termination exits without unwinding the release finally block.
SIGINT already unwound correctly. I kept release with its owner rather than
adding a second lifecycle authority in the scheduler.

The new signal context covers acquisition through release, converts SIGTERM
to exit 143, preserves Ctrl-C behavior and restores previous handlers afterward.
Repeated termination signals are ignored during cleanup. A Popen wait forwards
cancellation to the child and permits ten seconds of graceful shutdown before
killing it. This matters for Docker clients that must forward to an initialized
worker. Descriptor construction now shares the release guard. Non-main-thread
embedded calls retain their existing signal behavior. SIGKILL, host crashes and
cleanup backend failures remain recovery cases; this is not durable finalization.

Five subprocess regressions cover parent-only and whole-group SIGTERM/SIGINT
and cancellation while waiting for readiness, using isolated real ledgers. A
downstream real CPU Slurm/Docker integration also confirmed failed cancellation,
skipped dependencies, stopped container, released lease and cached-node skip.
Slurm can publish CANCELLED before termination cleanup finishes; checking resource
state immediately after that report gave a false negative, so the integration
waits briefly for release. Scheduler status is not a resource-cleanup barrier.

Focused leasing/controller checks: 86 passed. Full suite: 1296 passed, 3 skipped
and one unrelated rich-colour assertion failed under TERM=dumb/NO_COLOR=1. With
TERM=xterm and NO_COLOR unset, all 11 CLI-meta tests passed. Scoped Ruff and ty
checks passed. No production GPU or scheduler resources were mutated.

## 2026-10-06 19:13:53 -0400

Model: GPT-6 (Codex; weights/config variant unknown).
The user reported a child launch TypeError after successful endpoint readiness.
Reproduced kwconf 0.11.0 smartcasting numeric child tokens into integers despite
the positional command's type=str. Casting them back would still corrupt 001
and boolean-looking strings, so run now splits literal child argv at -- before
configuration parsing. Existing data-based commands remain on their prior path.
List arguments, True and None system-argv modes are covered by real subprocess
tests preserving numeric/decimal/boolean/empty tokens and child options.
Readiness still releases on errors; the reported failure occurred before the
child started, not in the service. Focused leasing and signal checks: 74 passed.
Scoped fatal/unused checks and ty validation are recorded with this repair.

## 2026-10-08 20:50:38 -0400

Model: GPT-6 (Codex; weights/config variant unknown).
The user requested completing an interrupted update and a plan for efficient
GPU use when concurrent scheduler clients share engines, prioritizing Compose
and covering Kubernetes. The pending merge joins two local wrapper fixes with
six upstream commits on dev/0.7.2 (through 3ba2d6f). Only CHANGELOG conflicted;
both sides add valid entries, so retain all entries. Automatic source merges
preserve cancellation cleanup and literal child argv across the incoming
control-plane authority refactor. No runtime restart or live mutation is needed.

The capacity plan separates resource ownership from throughput policy. Sharing
can avoid duplicate model loads while still duplicating external GPU reservations;
per-call allowed_gpus only constrains new placement, not an existing engine's
ownership lifetime. First benchmark explicit dedicated deployments against shared
engines, then prove a serving allocation that CPU clients borrow. Compose replica
groups require unique units, readiness-gated routes, draining and device ownership
fences. KubeAI should retain native pod placement and autoscaling ownership instead
of having two controllers change the same replica field. Lease count alone is not
load. These are design proposals; no new replica API is promised by the document.

Link the plan to the existing remote/HA design without making that larger project
a prerequisite. Correct the Slurm runbook's claim that matching device slices
reconciles accounting: compatible deployment reuse can still leave reserved GPUs
idle, or leave a borrowing client dependent on an allocation that ends first.
Existing modes remain available; performance and lifetime guarantees need real
hardware checks before changing defaults. Generic documentation carries no
downstream workload identity or private model-selection intent.

Validation: tests/ has 1268 passed, 2 skipped; package doctests have 44 passed,
1 skipped. Fatal syntax/name checks and ty pass. This validates the merged code
and preserved wrappers, not a new replication implementation or GPU throughput.
## 2026-10-07 23:21:08 -0400

User intent: review the north star and Kubernetes/remote-controller roadmaps,
revise them where needed, then implement both roadmaps in a coherent order.
The latest steering ends the broad goal: finish the current catalog feature,
stop at a coherent checkpoint, and make logical, attributed commits.
Model/runtime identification: GPT-6-based Codex. The exact runtime model ID and
weights/configuration variant are not exposed and cannot be determined. No
delegated agents are authorized or used in this session.

The plans agree on authority and scheduler boundaries, but their seams need
executable contracts. I tightened constrained routing, warm versus on-demand
residency, single-server SQLite eligibility, authenticated remote access, and
destination-side fencing. My main concern is that a successful pod render can
hide a broken user contract: a shared alias can defeat placement, a zero-replica
Model can deadlock readiness, and a post-write database check cannot fence an
external mutation. I favor conservative compatibility and fail-closed admission
over opportunistic sharing until policy merging is defined.

Implementation starts with the roadmap's locally testable onboarding, placement,
replica-policy, and accounting foundations, then the service boundary. Physical
K3s migration/GPU proofs need explicit handover rather than simulated claims.
Existing untracked benchmark results and setup notes belong to the user and are
left alone. Reusable takeaways: enforce user constraints through routing as well
as scheduling; distinguish durable logical presence from warm process residency;
and prove concurrency protection at the side-effect destination.

The service slice now uses durable typed operations over the existing controller,
with stable lease IDs for recovery between demand commit and result publication.
Shared-token access is supplemented by reloadable named identities, ownership,
endpoint scopes, finite TTL limits and transactional pending/active lease quotas.
The remote CLI and a separate small Textual dashboard use HTTP only; separating
that dashboard avoids fabricating a local controller or leaking local commands
through an adapter. External-endpoint access and the richer local dashboard
capabilities still need a deliberate remote contract.

I extracted relational ledger operations while preserving the public SQLite
store. PostgreSQL serializes short writes with an advisory transaction lock and
whole publications with a separate session lock. This intentionally favors a
small-fleet, understandable serialization point over speculative fine-grained
locking. Real PostgreSQL 17 tests passed for contention, rollback on interruption,
operation idempotency, precision and service exclusion. These locks coordinate
healthy sessions; they are not destination-side fencing after partitions. HA
must remain unavailable until that distinction is addressed.

An isolated Docker K3s v1.36.4 / KubeAI v0.23.2 cluster passed the new
`dev/kubernetes_service_e2e.py` contract with a CPU mock serving image: bundle
generation, serving during controller loss, restart idempotency, stop-policy
pruning, return to zero, logical Model retention through GC, wake from zero and
explicit eviction. This exposed two useful seams: probes must use expanded
bundle aliases, and pod-only warm residency otherwise prunes an on-demand Model
at zero replicas. The latter now preserves only an already-existing Model,
never starts a missing idle workload. A full checkpoint passed 1366 tests with
9 skips and two existing resource warnings; later changes receive focused and
final validation. Hardware GPU/TP/energy proof and actual K3s migration remain
separate from this synthetic-runtime evidence.

The PostgreSQL-backed real K3s/KubeAI service contract also passed, including
scale-up to two ready replicas under eight concurrent generation loops. A
first return-to-zero attempt exceeded its timeout even with a one-second
Model delay: the operator's default ten-minute moving average had sampled a
request and still calculated one desired replica. Shortening the disposable
cluster's averaging window to twenty seconds made that test bounded. The
fixture now records both timing controls; production tuning should preserve
that distinction. This is a confirmed lesson, not a change to product defaults.

Read-only remote node inventory and cursor-paginated audit history now complement
the mutation API. Node capacity survives pod-list failure while allocation stays
unknown. The dashboard preserves selected lease identity across reordered
refreshes, and accepted HTTP requests finish before service authority is
released at shutdown. Slow TLS handshakes no longer block the listener, and
connection/rate limits have bounded state. I am confident in those isolated
boundaries; destination fencing, authority migration/restore and live power
collection still deserve their own protocols and failure injection rather than
being inferred from these tests. The plans and operator guides now expose those
remaining requirements. The latest SQLite cluster run additionally passed node
inventory and audit recovery; artifacts remain in
`/tmp/infer-stack-service-e2e-4_gudm8k`, with PostgreSQL scaling evidence in
`/tmp/infer-stack-service-e2e-smll_w_q`. Disposable containers are removed after
validation; no physical user cluster was changed.

Final checkpoint validation passed 1383 tests with four skips and two existing
resource warnings while real PostgreSQL contract cases were enabled. `ty check
infer_stack`, scoped Ruff checks, shell syntax and `git diff --check` also passed.
The broader goal remains active: the next software gaps are external remote
access, durable catalog administration, authority migration/restore, startup
history, collectors and destination fencing/agents. Physical K3s HA/GPU proof
needs the target access, stable address and server-host choices requested from
the user; that does not prevent independent software work.

The following tranche closes remote external and mixed access. Accepted
operations now retain their full approved catalog sources, not just a digest
and resolved managed requests. Restart can use those original inputs without
silently changing an external upstream or duplicating a committed dedicated
lease. External-only access publishes routes without a lease or test generation
upstream; mixed access applies ordinary generation readiness to managed members
and gateway readiness to external routes. Converging access notices an external
alias replaced by a newer publication rather than reporting the old contract
ready. The remote run wrapper clears inherited lease identity, releases only its
own managed demand, and preserves the child's exit status. The dashboard now
uses access for approved endpoints, exposes finite TTL selection and respects
observer/operator capabilities.

Real Docker/LiteLLM acceptance passed twice, including inference with the actual
upstream credential, controller-loss inference, same-operation restart recovery,
and a no-lease remote child exiting 7. Latest private artifacts are in
`/tmp/infer-stack-remote-external-qdcq2wgl`; the harness removes only its unique
Compose project. The preceding full suite passed 1392 tests with four skips,
with PostgreSQL contract cases enabled. This validates the data-plane boundary
without pretending the mock upstream is GPU inference.

I then implemented immutable approved catalog revisions because accepted
snapshots alone do not establish who may change future intent. Files seed a new
remote authority once; explicit catalog-admin approval advances a content hash
in the database. A required base hash prevents concurrent editors from silently
overwriting each other. Activation and terminal success/audit commit together,
so interruption cannot leave an approved revision whose retried operation
misreports failure. Existing leases retain their specifications; approval is
not deployment replacement, and resident alias compatibility still governs
publication. Operators can maintain demand but cannot inspect full catalog
sources or approve launches. Local file editing stays unchanged.

The accepted tradeoff is a reviewed whole-catalog publication rather than a
field-by-field remote editor or Git integration. It is smaller, reviewable and
preserves a clear launch-trust boundary. Strict JSON/catalog validation keeps
malformed sources and credentials embedded in external URLs out of remote
revisions; errors do not reflect private launch data. Tests exercise concurrent
SQLite/PostgreSQL approvals, restart with changed bootstrap files, rollback
before commit, original lease preservation, explicit first publication, HTTP
role enforcement and CLI retry identity. Reusable takeaways: snapshot accepted
intent independently from current approval; commit authority changes with their
durable success record; treat catalog approval and backend realization as
separate operations.

The user cleared the broad goal and requested a stopping point and logical
commits. I will finish verification and commit this checkpoint, without starting
authority migration, agents or HA. Destination fencing, live telemetry/startup
history, native backup/restore and physical K3s HA/GPU acceptance remain explicit
roadmap work. Benchmark archives/results and the user's setup notes remain
untracked and untouched. Commit attribution names the exposed GPT-6-based
Codex identity and explicitly records that exact runtime/config identification
is unavailable, rather than copying a previous agent's model attribution.

Stopping-point validation: the full suite passed 1405 tests with four skips and
the same two existing resource warnings, with real PostgreSQL enabled. The
final focused catalog suite passed all 14 cases, including real PostgreSQL
approval/conflict cases and the additional malformed-source check. Type checking, scoped Ruff,
fixture shell syntax and diff whitespace checks passed. The real LiteLLM rerun
passed after catalog persistence was introduced. Test containers are cleaned up
after validation, while private temporary evidence is retained.

## 2026-11-17 12:47:32 -0500

The user removed HyperQwen entries to regenerate their reasoning metadata but
the TUI's GPU suggestion did not restore them. I am GPT-6-based Codex; exact
weights and runtime configuration are unavailable. Investigation confirmed that
the TUI always excluded display-active GPUs, unlike the CLI's opt-in policy.
I reused the CLI resolver, honoring an explicit backend choice before persisted
settings, and retained the existing additive catalog merge. A headless test
checks all four combinations of backend override and stored policy on a
display-active 24-GiB Ampere GPU, including restored long-endpoint effort
metadata and preservation of a custom endpoint. These tests establish the bug,
but do not prove Namek has this exact hardware/display state. GPU eligibility
and optional variant filtering remain intentional. No host catalog, running
model, or user archives were changed. Reusable takeaway: UI actions must reuse
configuration precedence rather than supply a historical convenience default.

## 2026-11-17 12:52:36 -0500

The user explicitly wants the HyperQwen huge endpoint restored by ordinary
GPU suggestions, alongside fast and long. I am GPT-6-based Codex; exact weights
and runtime configuration are unavailable. I removed only huge's opt-in flag
from the shared suggestion pool, preserving its Ampere+ and approximately
24-32 GiB eligibility constraints and all launcher settings. The same pool
drives both CLI and TUI, so a UI-specific special case would have created a new
policy discrepancy. Tests now require all three ordinary choices, exercise
the memory/capability boundaries, and verify huge's reasoning metadata is
restored by the headless TUI while an unrelated endpoint remains unchanged.
This changes suggestion visibility, not which models are acquired or run.

## 2026-11-18 21:57:31 -0500

Model: GPT-6-based Codex; exact runtime model/configuration is not exposed.

The user wants client latency preserved for all providers and local serving
evidence that can be queried later and joined to client observations. I
inspected the gateway renderer, accounting store/CLI/controller and upstream
observability interfaces. The useful boundary is between request observations
and physical resource attribution. The existing usage API reads imported
deployment intervals; it is not an automatic collector. Reusing its overlap
prohibition for request records would incorrectly reject concurrent requests.

Recorded the proposed request-observation feature under docs/planning and
linked it from the northstar. It uses gateway/engine observability seams,
explicit request/attempt identities and durable lookup/export, with resource
attribution separate. Response headers are a small independently useful seam;
they do not prove trace propagation, durable logging or exclusive GPU time.
The current mixed-image environment makes enabling a latest-documentation
flag globally unjustified. Detailed tracing also changes the workload being
measured, so bounded overhead/provenance checks are part of acceptance.

This is a documentation-only change here. Source review confirmed no live
request collector or per-request lookup path exists; no service, catalog or
serving configuration was changed. The separate client implementation tests
header/body evidence with a real SDK over deterministic HTTP responses and
reads/exports its saved request table through the evaluation system. Live
gateway/engine propagation and physical resource measurements remain unproven.

## 2026-11-19 16:32:59 -0500

Model: GPT-6 (Codex); exact serving variant/configuration unavailable.

The user wants DeepSeek V4 Flash discoverable on a four-card, 96-GiB SM120
workstation. Added the dated official 0731 checkpoint and revision to the
frontier pool. The candidate profile uses TP4, 128K context, FP8 indexer/KV
caches, automatic MoE selection and eager execution. Upstream documents an
eight-card workstation deployment; four-card loading and throughput are still
unmeasured. Restricting the profile to known SM120 hardware avoids carrying
SM100-specific kernels onto workstation Blackwell.

Discovery was dropping source revisions and several standard runtime defaults.
Preserving those fields makes this profile reach the actual rendered command.
Unknown capability previously passed newer lower bounds via an Ampere-era
name fallback; that fallback now only establishes its historical boundary.
Tests exercise discovery through catalog resolution and command rendering,
plus insufficient, heterogeneous and display-reserved GPU inventories.

Validation: 114 suggestion, catalog CLI and leasing-catalog tests passed.
The real offline CLI also renders the profile for `4x96@12.0`. No GPU service
was started here. The hardware gate and rendered flags are checked; native
kernel compatibility remains a host-generation result.

## 2026-11-20 16:12:05 -0500

Model: GPT-6 (Codex); exact serving variant/configuration unavailable.

The user reported a workstation test that reached generation readiness and
then failed when `run` launched its child. The four-card DeepSeek profile
did load and answer through the gateway; this is now recorded in its runbook.
The reported engine initialization took 215 seconds, with additional kernel
JIT on the first request. Model-default sampling is temperature 1, top-p 1.

Reproduced the later TypeError through the public CLI without GPUs. Existing
tests called RunCLI directly and preserved raw argv, but the enclosing modal
parser had already converted child positional strings into numbers before
invoking that leaf in actual CLI use. Converting back to strings cannot
recover values such as `001`, so `run` now dispatches from the public entry
before the first modal parse. Other commands retain the normal modal route.
Added regressions for both explicit argv and the process argv, including
numeric, boolean-looking and empty strings. All 71 leasing CLI tests pass.
Another 35 signal-cleanup, CLI metadata and CLI-equivalence tests pass.
The fix does not change lease cancellation or teardown semantics.

## 2026-11-20 19:10:31 -0500

The user asked for a pre-registered Inkling 2 Mini option, particularly for a 3090, and suggested Unsloth's GGUF. Model: GPT-6 (Codex); exact weights and reasoning configuration are not exposed by the runtime.

I chose an opt-in Compose profile using the existing custom container launcher and llama.cpp's CUDA server, with the explicit Unsloth Q4_K_M file, an 8K context and a persistent download cache. The official vLLM launch targets newer GPU generations, while Ollama's published Inkling release targets Apple silicon; neither establishes a 3090 GGUF path. The upstream llama.cpp support is very recent, and the mutable server-cuda image, looped architecture, GPU memory consumption and actual generation remain unverified on a 3090 here. I therefore avoided suggesting it automatically or claiming image support; the profile disables the multimodal projector. The launch adapter is labeled vLLM by the existing catalog, so this is documented as Compose-only rather than presented as a native vLLM or KubeAI integration.

The design takeaway is to distinguish a model file that fits from an engine and hardware combination proven to serve it; keep provisional profiles opt-in and make the exact file and cache behavior explicit. A future GPU acceptance run should check startup, generation, context capacity, and image/tool behavior before expanding the profile or promoting it to the default frontier.

## 2026-11-20 19:36:33 -0500

The user requested fixes for six CI failures involving warm residency, displacement, frozen definitions, gateway key rotation, rollback, and fatal startup handling. Model: gpt-6.1-sol (Codex); reasoning effort and weights configuration are not exposed.

All six reproduced together and shared an outdated assumption: omitted reclaim policy meant a released model stayed warm. The catalog and controller now default to stop, so the tests removed the very residents they meant to exercise. I kept production semantics intact and made keep-warm explicit in the affected catalog/request fixtures. Admission's existing default fixture remains stop; a separate warm catalog and an optional catalog argument to its acquire helper keep the two lifecycle contracts distinct. The rollback test reuses the same explicitly warm request on both acquisitions so it still verifies coalescing. I am confident in the diagnosis because the original failures occurred immediately after release, and all 142 tests in the six affected modules pass with explicit policies. The remaining risk is fixture coupling in other modules, which the broader leasing run checks.

Reusable takeaway: a lifecycle regression test must declare the retention policy needed to reach its asserted state; relying on a default can silently turn a startup, rollback, or gateway test into a test of ordinary release cleanup.

Validation completed: all 676 tests in `python -m pytest -q tests/test_leasing_*.py` passed; `git diff --check` passed.

## 2026-11-21 11:43:00 -0500

Model: GPT-6 (Codex); exact serving variant/configuration unavailable.

The user requested the latest development registrations while preserving the
working branch's serving fixes. Integrated origin/dev/0.7.3 through f0b888a
into the current feature branch. Both branches appended independent journal
entries; retained both histories in chronological order when resolving that
conflict. The model pool and implementation changes merged automatically.
The distinction between a clean merge and working serving behavior matters:
342 focused discovery, Compose, CLI and lifecycle tests pass, but this merge
does not establish native GPU acceptance for the newly registered launcher.
Further serving changes are a separate reviewable step.

## 2026-11-21 12:25:57 -0500

Model: GPT-6 (Codex); exact serving variant/configuration unavailable.

The user approved a native vLLM registration for Inkling 2 Mini. Added the
official NVFP4/MXFP8 source at a pinned revision and an immutable manifest
for the dedicated upstream image. The hardware-gated TP1/128K candidate uses
native reasoning/tool parsers and retains the independent GGUF option.
Discovery was discarding explicit shared-memory defaults for TP1; preserving
that generic field makes the declared profile reach Compose correctly.

The profile renders through the ordinary catalog/launch path with no custom
command. 130 discovery/Compose tests pass, including pinned identity, parsers,
TP1 and hardware eligibility. Model startup, kernels and throughput on SM120
remain host acceptance work. Keeping a declared candidate distinct from a
measured hardware recipe avoids treating command rendering as generation
proof; no model-specific renderer or launcher was introduced.

## 2026-11-21 15:33:38 -0500

Model: GPT-6 (Codex); exact serving variant/configuration unavailable.

The user supplied a failed downstream execution log while pursuing the approved
native serving integration. Its scheduler expected an endpoint provenance CLI
and a public lease descriptor that did not exist. Earlier compilation and
request tests bypassed this boundary, so they gave insufficient integration
coverage. Implemented the missing contract in infer-stack: catalog projection
and assigned-deployment projection share one function, and command-scoped
children receive a temporary, credential-free descriptor. Runtime options are
hashed without exposing custom environment values. Mutable artifacts remain
explicit uncertainty rather than an immutable identity assertion.

The projection describes configured launch facts, not loaded-weight attestation.
It hashes runtime options conservatively; a coalesced deployment with a different
context capacity is distinguishable. Placement and reclaim policy stay outside
model identity. The descriptor is removed when the child exits; existing
signal forwarding and lease release remain in the original run lifecycle.

124 focused provenance/CLI/signal tests and 679 existing leasing tests pass.
A downstream test also executes native Inspect through the real null-backend
lease CLI, reuses its result without another lease, and rejects drift at both
the catalog and lease boundaries. No GPU acceptance was attempted. The reusable
lesson is to test the installed producer/consumer command contract, not only a
consumer fixture that assumes the producer exists.

## 2026-11-21 18:55:30 -0500

Model: GPT-6 (Codex); exact serving variant/configuration unavailable.

The user's host log now records generation verification through the native
Inkling 2 Mini endpoint on a 96-GiB SM120 GPU. Updated the README's provisional
startup status to reflect that observed generation. This establishes startup
and a successful request for the pinned image/checkpoint configuration;
throughput tuning remains unmeasured. A downstream queue failure occurred after
readiness and was traced to differing Python source imports, not the serving
recipe. The important distinction is between observed generation and broader
performance claims; only the former is established by this log.

## 2026-11-22 00:09:14 -0500

Model: GPT-6 (Codex); exact serving variant/configuration unavailable.

The user asked to inspect a downstream run that reached generation readiness
but failed its actual inference requests. A derived endpoint had been created
through the catalog CLI without its source endpoint's reasoning capability.
The schema, suggestion path and gateway already supported reasoning_efforts;
endpoint add did not expose that field. LiteLLM consequently rejected an
explicit reasoning_effort on the custom model name. Readiness's ordinary
request did not exercise that optional parameter.

Exposed the existing declaration through --reasoning-efforts. Catalog
validation remains authoritative, and external endpoints reject this managed
capability flag. The declaration reaches both served metadata and the existing
gateway's allowed_openai_params projection; no parameters are silently dropped.
Use parser=str rather than type=str: the CLI otherwise casts the literal
supported level "none" to Python None before catalog validation.

52 CLI and reasoning/gateway tests pass. Coverage upgrades an existing endpoint
through the CLI, checks both the full level set and a subset, verifies gateway
passthrough metadata, and confirms malformed declarations leave the file
unchanged. The general lesson is that deriving a serving alias must retain its
request capabilities as well as its launch settings. A plain readiness request
is evidence of basic generation, not every advertised request option.


## 2026-11-23 10:09:33 -0500

Model: GPT-6 (Codex); exact serving variant/configuration unavailable.

The user authorized an experimental exploration of local embedding endpoints,
without implementing a server or changing existing serving behavior. Added
planning/embedding-endpoints.md and linked it as an exploratory option from
the north-star document. The plan reuses catalog, lease, placement and gateway
ownership, identifies the generation-only readiness/protocol assumption, and
asks for measurements against in-process batch encoding before expanding scope.

My main uncertainty is whether sharing warm encoders pays for the server and
GPU residency cost on the intended workloads. Existing vLLM embedding support
makes that a narrower first experiment than adding a new engine immediately.
Vector preparation/caching remains client work, and hosted APIs need no local
GPU lease. No code, endpoint registration, GPU workload or runtime configuration
was changed. Reviewed the existing lifecycle/probe/catalog boundaries and
upstream serving documentation; no tests were needed for these planning notes.

## 2026-11-24 16:34:58 -0500

GPT-6.2-sol. Add Nanbeige4.3-33B to GPU discovery with the publisher's native
vLLM parser pair and TP4. The checkpoint has about 62 GiB of BF16 weights.
The 128K serving profile leaves room for KV cache on four 48 GiB or larger
BF16-capable GPUs. It preserves reasoning history and selects XML tool calls in
the chat template. Both model revision and image manifest are pinned so a
successful host run identifies a repeatable recipe.

The simulated 4x96 GiB inventory rendered the complete Compose command,
including the parser and template arguments. The test also excludes inventories
with too few GPUs, insufficient memory or a pre-Ampere compute capability.
The suggestion and Compose suites passed 131 tests. Live GPU acceptance is pending.

## 2026-11-24 22:20:51 -0500

GPT-6.2-sol. Consolidate the serving changes on `dev/0.7.3` for review alongside
the packaged Maya runtime. Both branches added Inkling documentation, so the
README keeps the native vLLM, Maya and llama.cpp profiles documented. Comparing
rendered Compose services on a simulated four-GPU SM120 host confirmed that the
merge preserves the existing Inkling vLLM, DeepSeek and Nanbeige launch specs.
The pinned Nanbeige profile has also completed live generation and tool calls
on four SM120 GPUs.

## 2026-12-01 13:45:05 -0500

GPT-6 (Codex, runtime variant unavailable). Prepare the current development line
for release and recover the lease creation display from 0d3fc34. The original
patch targeted a retired local TUI. The remote dashboard now gets the same
ledger timestamp through status and tolerates authorities on older releases.
Renewal updates heartbeat while creation remains the ordering and display value.

The request observation branch is still a design proposal. The lease change
uses fields already stored by the ledger and requires no data migration.
The targeted CLI and control suite passed 97 tests. The Python 3.14 suite
passed 1,539 tests with 13 skips and one terminal color assertion failure.
That assertion passed with a color-capable terminal environment.

## 2026-12-03 14:28:30 -0500

OpenAI GPT-6 (runtime variant undetermined). Add a single Make command for
the infer-stack presentations. The existing npm PDF target already handles
both slide builders and LibreOffice export, so the Makefile delegates to it.
The install stamp depends on the manifest and lockfile, which keeps repeat
builds offline and refreshes dependencies when either input changes.

A clean build produced all six PowerPoints and PDFs. A repeat build worked
offline, and Git ignored the generated output in both formats.

## 2026-12-03 14:57:54 -0500

OpenAI GPT-6 (runtime variant undetermined). Fix the current ty errors and
set up a local Pyrefly check. kwconf infers Value types from their defaults,
so a required string field should have a string annotation and omit the
None default. Join and export still reject missing fields with kwconf 0.11
and 0.12. The narrow Pyrefly overrides on namespace and values preserve
intentional CLI names that shadow Config accessors.

ty 1.1.0 and Pyrefly 1.5.2 with the existing mypy-compatible settings both
report zero errors. Pyrefly's broader default preset reports 93 errors.
Of 229 targeted tests, 228 passed and one TUI refresh test failed at
teardown. The refresh test passed in isolated reruns before and after
the change.

## 2026-12-04 11:52:01 -0500

GPT-6 (Codex); exact serving model/configuration unavailable. The user wants
the official Qwen4-35B-A3B and Unsloth GGUF usable through the existing model
discovery and acquisition paths. I updated the clean checkout to the current
development branch and kept this model knowledge in registry data: a pinned
Qwen4-enabled vLLM image with the new tokenizer and parser pair, and a pinned
llama.cpp CUDA image using the exact split UD-Q4_K_M download. A revision-pinned
model URL avoids implying that a catalog revision pins a mutable HF download.
The inspected second-shard GGUF header confirms its n-gram table tensor.

The main integration issue was memory accounting. These downloads contain a
large host-resident table, so counting all cached weight bytes as GPU memory
would make an initially fitting profile fail placement after download. The
registry now passes through the catalog's existing weight-floor switch, while
absent settings preserve every older profile's behavior. A variant can opt back
into the heuristic. Explicit GPU floors still apply. This is a generic registry
capability, not a model-name exception in placement or the controller.

I chose conservative text-only profiles, fixed 128K/8K contexts and no MTP
speculation. Native BF16 targets a 96-GiB SM90–SM120 GPU; GGUF remains opt-in
at 32 GiB or larger. Host memory, first-download disk consumption and actual
generation are unmeasured here. Both currently need Compose because KubeAI
does not accept these runtime overrides. The GGUF endpoint does not advertise
reasoning-effort levels before its API mapping is tested. The native endpoint
uses the vLLM-documented `none`, rather than the model card's `off` spelling.

The focused discovery, Compose, placement, VRAM and reasoning suites passed
248 tests. Both exact imports passed offline CLI previews with simulated
hardware. Tests demonstrate placement with an artificial full-download floor
without obtaining weights or starting a model. The serving guide records
upstream requirements, immutable artifacts and the pending GPU acceptance.

## 2026-12-04 19:08:23 -0500

Codex (GPT-6, exact weights and configuration unavailable). The user asked
whether Qwen4-35B-A3B can run on one RTX 3090. Both official vLLM checkpoints
exceed 24 GB in GPU weights alone. Hugging Face's file listing reports a
19.1 GiB main shard for Unsloth UD-IQ4_XS. A short context and a host-mapped
n-gram table make it a candidate for this card. The 31.5 GiB placement
floor still applies to the registered UD-Q4_K_M profile. I recorded the
successful BF16 generation on one RTX PRO 6000 and kept 3090 fit pending
an actual load and generation test.

## 2026-12-04 20:12:48 -0500

Codex (GPT-6, exact weights and configuration unavailable). The user wants
to test Qwen4 GGUF on a local 24 GB RTX 3090. Added an opt-in UD-IQ4_XS
profile at 4K context with one slot. At the pinned llama.cpp revision,
Qwen4 marks the n-gram tensor for lazy reads, and explicit mmap keeps
those reads enabled. Automatic fitting can adjust offload to available
VRAM. Explicit GPU layer counts and tensor overrides would constrain
that fallback. The registry keeps the existing UD-Q4_K_M floor and
uses 23.9 GiB total VRAM for the new profile's placement eligibility.

The exact import and rendered Compose command passed with simulated
Ampere hardware. The existing Qwen4 profile suite passed all five tests.
Actual GPU memory use and latency remain to be measured on the workstation.

## 2026-12-04 20:35:51 -0500

Codex (GPT-6, exact runtime variant undetermined). The user wants the
Qwen4 profiles on dev/0.7.4 for ongoing development. The feature branch
also carries the native and larger GGUF profiles it builds on. The merge
keeps both branches' journal entries in timestamp order. The CLI import
preview on simulated 24 GiB Ampere hardware resolved the pinned IQ4_XS
command and 4K context. The focused registry, placement, Compose and
benchmark suites passed 213 tests with four skips.

A user-run benchmark on an RTX 3090 completed all 12 short generation
trials. The serving guide now records that result and the fresh-prompt
rates. Exact repeats show much lower latency on this workload. The short
sweep leaves throughput for long generation and output quality open.

## 2026-12-04 21:00:28 -0500

Codex (GPT-6, exact runtime variant undetermined). The user wants
endpoint configuration and benchmark reports to name the engine that
actually runs the model. The existing llama.cpp profiles used the
vLLM engine key to enter Compose's custom-launcher path. Giving
llama.cpp its own engine value keeps the selected model artifact, engine
and deployment backend distinct while sharing the local OpenAI-compatible
server and routing code.

Older catalogs with the official llama.cpp image and a custom command
resolve to the explicit engine. Saving or re-importing those entries
writes the new spelling. Old deployment records keep their existing
service names so they can be released normally. Native vLLM keeps its
existing identity. KubeAI continues to serve native vLLM profiles.

The simulated 24 GiB import, catalog migration, static and dynamic
routing, Compose rendering and benchmark report tests passed. A full
suite run passed 1,386 tests with 22 skips and one terminal-color
assertion failure. The assertion passed in the focused rerun with
TERM=xterm-256color and NO_COLOR unset, which passed 108 tests with five
skips. GPU serving was outside this offline verification.

## 2026-12-04 21:53:04 -0500

Codex (GPT-6, exact runtime variant undetermined). A coding agent sent a
roughly 23K-token request to the 4K Qwen4 IQ4_XS profile. The user needs
a practical default for an RTX 3090 and wants to test past 200K. The
4K window served the initial short benchmark. An independent run with
the same quantization measured 22,582 MiB with a 133,120-token context
and an F16 KV cache. Use 128K as the new starting window and leave
the cache format and weights available for a like-for-like model test.

The optional 256K variant keeps the pinned artifacts and cache path
and uses Flash Attention with q8_0 K and V. The pinned llama.cpp
source accepts these settings through its standard environment
variables and retains an explicit context when fitting GPU offload.
Catalog imports preserve user edits. The serving guide shows how to
update an earlier import and measure long-request behavior separately
from short decode speed.

Both profiles imported and validated together on simulated 24 GiB
Ampere hardware. The tests cover the rendered context, cache
settings and gateway limit. The focused suite passed 187 tests with
four skips. The new contexts have yet to be exercised live with the
pinned image.

## 2026-12-05 09:16:43 -0500

Codex (GPT-6, exact runtime variant undetermined). The dashboard could
not open a catalog containing `runtime.compose.init: true`. The Compose
renderer already forwards that block. The allowlist change in f99c7f7
had stayed on its feature branch, so the same catalog passed the
benchmark checkout and failed in the dashboard checkout.

Ported just the allowlist change to dev/0.7.4 and tested that the
declared setting reaches the engine service. The local serving catalog
validated, and the focused catalog, Compose, profile and dashboard
suite passed 158 tests with five skips.

## 2026-12-05 09:38:56 -0500

Codex (GPT-6, exact runtime variant undetermined). The user supplied a live
bench report for the 256K Qwen4 IQ4_XS variant. Its serving fingerprint
matches the registered 262144-token q8_0 configuration. The RTX 3090
completed all six trials at 112K and 216K prompt targets. Fresh ingestion
took about 108 seconds at the larger target. A continuation of the same
prefix reached first output in under a second. The serving guide records
the new capacity and latency evidence. Task quality, exact GPU residency,
and behavior on other hardware remain open.

## 2026-12-05 10:03:46 -0500

Codex (GPT-6, exact runtime variant undetermined). The user needs to
change an endpoint's context in one command and get actionable feedback
if it is in use. The endpoint editor merges selected fields through the
existing catalog writer. It opens the same local ledger as acquisition
and holds its transaction across the lease check and catalog write.
A blocking lease prints the corresponding release-and-evict command,
including any explicit configuration or ledger paths. A preview uses
the existing dry-run writer.

Tests cover active and expired leases, an alias on a shared deployment,
and a partial edit that preserves adjacent runtime fields. The CLI also
updated a temporary 4K catalog to 128K through the normal command path.
The catalog, leasing, profile and rendering tests passed 195 tests.

## 2026-12-05 11:19:27 -0500

Codex (GPT-6, exact runtime variant undetermined). The user supplied
the completed same-GPU long-context comparison for the serving guide.
The report has 72 successes across three profiles and eight skips from
the base Qwen4 endpoint. Its configuration fingerprint matches the
older 4K catalog entry, so those skips leave the 128K F16 profile
unmeasured. HyperQwen Huge completed all four lengths. The separate
Long profile was outside this run.

The comparison uses API-reported prompt and output counts and two
repetitions of the same synthetic workload on one RTX 3090. At the
longest target Qwen4 had the shortest first-output times on both
fresh and appended requests. Inkling's faster fresh stream rate did
not recover its prefill time. HyperQwen reused most of the appended
prefix, while fresh prefill took substantially longer at the largest
target. The guide retains the per-phase medians so these serving
measurements can inform interactive use without inferring task quality.

## 2026-12-05 11:41:46 -0500

Codex (GPT-6, exact runtime variant undetermined). The user supplied
the same-GPU follow-up with the Qwen4 128K F16 and HyperQwen Long profiles.
Both completed 18 requests. At the 112K prompt target, HyperQwen Long
streamed about twice as fast as Huge, with similar fresh latency to
first output. The guide records generation rates across both sweeps.
All requests used 256 output tokens, so extended generation remains
a separate measurement.

The dashboard now shows stream rate for both fresh and appended prompts
and displays median total request time from existing ledger observations.
Shorter targets have their own expandable scorecards. This lets a reader
compare lengthy generation, waiting for the first output, and reuse of a
conversation prefix using the same observations. No collection or ledger
format changes were needed. The benchmark suite passed 14 tests, and
both captured summaries rendered together with the revised dashboard.

## 2026-12-14 18:10:20 -0500

Codex, GPT-6, exact weights/config variant undetermined. The request was to
make a configured serving difference queryable alongside the identity digest
used by evaluation tools. I extended the existing catalog and lease projection
with the explicit vLLM KV-cache dtype. The projection is an allowlist whose
values come from the same launch arguments already hashed by runtime_digest.
Including it in the v1 identity payload would unnecessarily invalidate
existing measurements. The descriptor still describes the assigned launch
configuration. An engine observation would need a different evidence source.
The CLI provenance suite passed for the null backend, including both lease
cleanup and the distinction between two settings of the same model artifact.
