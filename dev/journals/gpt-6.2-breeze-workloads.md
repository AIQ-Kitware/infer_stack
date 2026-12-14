# GPT-6.2 — 2026-12-11 — Breeze workloads

Input Inferstack revision: 3578bee4ed7c459d39278055954b8c617c6fabc6.
Local AI source revision: f4310e8a72ea. Ported the pinned Breeze service
and its HTTP/job-routing tests. Chose the existing catalog bundles and ordinary
standing leases, not the retired global profiles. Kept the speech API on a
separate job-affine gateway; preserve existing client URL and model identity.
Made placement pins explicit, Qwen edits opt-in and local asset paths read-only.

Validation: 19 offline Local AI HTTP/job/long-form tests passed against the
ported runtime; Python compilation and patch whitespace checks performed.
Full Inferstack tests require missing ubelt/kwconf dependencies in this
container. Docker and GPU verification not available. See the acceptance plan
in docs/planning/breeze-workloads.md.
