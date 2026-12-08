# Native paired vision benchmark

## 2026-12-07 12:41:38 -0500

Model: ChatGPT GPT-6.2 (thinking configuration not independently exposed).
Base source snapshot: `a7b98a607dd2`; user reports Toothbrush checkout
`39f6160`, whose complete source was not supplied. The prior 196k F16 profile
patch affects different code; verify patch application on the actual checkout.

The user successfully registered and acquired
`qwen4-35b-a3b-unsloth-iq4-xs-128k-f16-eager-vision` on Toothbrush GPU 1.
The pinned projector URL returned HTTP 200, repository revision
`85a51187d937d87d799be9a10fa30732ee31432c`, 899283200 bytes. The two
`infer-stack test --vision --effort none --max-tokens 512` recognition
requests returned `red` in 0.47 s and `blue` in 0.34 s. These are recognition
smoke-test latencies, not throughput or visual reasoning measurements.
The host had 26 GiB available RAM in an earlier snapshot and subsequent
vmstat samples showed no active swap traffic; actual benchmark memory
conditions remain to be measured. GPU 0 was serving another workload.

User intent: run a public, first-class benchmark command, not a custom
shell/Python script. Add `benchmark run --compare-vision`, allowing
`--image PATH` or the existing synthetic image size option. Reuse the
existing sweep, calibration, telemetry, durable ledger, live/offline report,
lease ownership and cancellation paths. The comparison holds one lease and
calibrates separately per workload, then releases only its own lease. Refuse
existing active endpoint leases before acquisition and keep the existing
post-acquisition competing-demand guard. Do not implicitly release a user's
smoke-test lease. The previous single-workload flags remain compatible.

Attach a comparison ID and planned targets/repeats to each observation.
Compare successful text/image repetitions within one acquisition, target,
phase, run and matching deployment/hardware/settings. Record actual usage,
paired median changes and incomplete coverage; do not impute unavailable
values. One acquisition, separate calibration observations. Preserve the
ordinary report's separate workload identities and raw telemetry. Synthetic
seeds differ between modes to avoid accidental cross-mode text reuse.

This measures image-request overhead with the projector already loaded, not
projector-on versus projector-off or independently cold image encoding.
Text-first order, fixed reused image, approximate total-context targets, and
possible host-memory changes limit attribution. No new benchmark performance
claim or bundled vision recommendation until real measurements are available.

Validation: 46 targeted offline tests passed, including 11 new paired
benchmark tests. Used a minimal local `ubelt.Path.appdir` stand-in because
that dependency is unavailable in this container; it is not part of the
patch. The real CLI integration module (three cases) was skipped because
`kwconf` is unavailable. Python compilation passed. No live GPU test was
run here. The user's local CLI regression test is the next check.
