## 2026-12-08 15:53:00 -0500

Model: GPT-6.2; exact thinking-effort setting not exposed.

The operator's raw gateway test found that Chat Completions returned Qwen
reasoning but Messages dropped it, even with thinking enabled. Before changing
our bundled LiteLLM pin, the operator asked whether an installed host could
select a different LiteLLM version easily. At 4658b8ef2bad both gateway classes
already accept image maps, and their render/recovery profiles already preserve
image identity; the production factory never passed a settings-derived map.

Expose one optional durable `litellm_image` setting, consumed at the existing
CLI backend construction boundary (including the KubeAI gateway factory).
Null means use the existing pin; retain all other defaults. No automatic
registry lookups, image pulls on a config read, new restart mechanism, or
bypass of the recovery snapshot. Global settings adoption is intentionally
quiescent, including resident keep-warm deployments. Ordinary acquire merges
catalogs; explicit `config publish` replaces the catalog union and is not the
preferred upgrade path for multi-runbook hosts. A gateway image change can
interrupt gateway traffic even after local model work has completed; schedule
it deliberately. Dynamic-routing database migration/rollback compatibility
needs separate care. Keep the bundled pin unchanged until a real protocol
compatibility check on a target deployment supports changing it.

Added tests for settings/CLI wiring, null reset and profile freeze/adoption.
Local sandbox is missing kwconf and ubelt; dependency installation was not
available. The full CLI and fake-controller tests need to run on the operator's
installed environment. No live Docker image or model compatibility was tested.

## 2026-12-08 16:17:00 -0500

Model: GPT-6.2; exact thinking-effort setting not exposed.

The operator confirmed that full quiescence adopts the configured image, but
asked for better UX. Add `config status` and narrowly scoped `config apply`.
Report configured versus published effective image (not a runtime inspection),
other deferred settings, active leases, and pending publication. Reuse the
publication preview, approval, ledger transaction, and selective reconcile;
replace only the gateway image in the saved profile, preserving catalogs,
placement, leases, and other frozen settings. Active leases require explicit
force because restarting the gateway can interrupt requests. A pending apply
is normally resumed through the existing apply command; explicitly replacing
a pending publication with a different image allows rollback, with the same
render approval and pending-state recovery semantics. After a successful
change, check that the gateway accepts the managed credential unless opted
out. This is a readiness check, not a model generation check. No change to
the bundled pin or general live adoption of placement-affecting settings.

Verification: fake Docker tests cover live and idle warm model preservation,
credentials, catalog union, unrelated drift, refusal, declined approval,
interruption, and rollback; fake Kubernetes tests cover the in-cluster
LiteLLM rollout without changing Model manifests. Focused backend run: 11
passed. Broader filtered backend run: 199 passed, 4 skipped, 22 deselected.
These runs used an empty ubelt import shim and disabled the unavailable
xdoctest plugin. CLI-dependent tests could not run because kwconf is absent.
Two Compose convergence failures also reproduce on the pre-change snapshot
with the same shim and were excluded from the broader filtered run. No real
Docker or Kubernetes gateway restart was tested in this environment.
