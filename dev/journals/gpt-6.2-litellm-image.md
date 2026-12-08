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
