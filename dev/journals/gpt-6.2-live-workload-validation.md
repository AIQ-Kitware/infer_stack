## 2026-12-13 17:30:00 -0500

Model: GPT-6.2 (exact serving configuration not exposed).

The maintainer demonstrated that single/dual Breeze transitions and the first
mixed Breeze/Qwen workload worked on the real two-GPU host. They explicitly
rejected testing instructions that required manual concurrent monitoring.
The remaining dual-GPU Qwen test should establish actual residency, GPU use,
VRAM headroom, PCIe behavior and performance with a single invocation.

Added an opt-in developer harness on the ordinary standing workload commands,
strict `ps` view, `test` command and native benchmark runner. It deliberately
uses the existing benchmark rather than a second performance implementation.
The test may temporarily replace only an explicitly authorized slot; it
checks foreign active leases, records the original endpoint set and attempts
restoration. Sampling includes cold startup, which the trial-local benchmark
sampler does not cover. Device reservations and process-attributed CUDA memory
are separate evidence from model buffer placement. The latter is captured
only when the runtime emits recognized numeric lines. Gateway health verifies
Breeze membership; container identity verifies retained workers. The GPU test
is not a guarantee of uninterrupted traffic or desktop headroom. No local
catalog settings are embedded in the harness.

Offline checks exercise the safety guard, physical placement, continuity,
process attribution, sampler, numeric log projection, and restoration with
and without a simulated failure. The full repository fixture requires ubelt,
which is not available in the development container. The live Docker/GPU
scenario remains for the actual serving host.
