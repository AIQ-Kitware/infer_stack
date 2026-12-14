## 2026-12-13 16:55:00 -0500

Model: GPT-6.2 (thinking configuration; exact effort not exposed).

The user wants easily selectable Breeze-on-either-GPU and dual-replica
configurations, and wants to experiment with sharding Qwen across two RTX
3090s. One card drives the display and the other has reduced PCIe bandwidth.
The imported speech runtime is already configured on this host. Do not put
machine-specific paths, addresses, GPU IDs, or memory margins into recipes.

An endpoint clone is the small missing catalog operation: preserve the raw
entry and change only selected fields, avoiding the earlier portable-default
registration's loss of imported connection settings. Refuse overwrite rather
than touching a live alias. Named bundles and the existing default standing
lease slot already implement desired workloads; the new TUI chooser previews
and rechecks the plan using the same cross-process switch lock as CLI. Normal
Acquire remains independent. The user must explicitly release conflicting
manual leases; neither picker nor clone adopts/revokes them. Switching is not
atomic and a failed readiness wait can leave a partial slot.

For llama.cpp, GPU placement and actual launcher split behavior are distinct.
A custom launcher can reserve two devices using the existing pipeline size
bookkeeping, while keeping layer auto-fit in the launcher. No speedup or
specific memory margin is claimed before measuring the target machine. The
main risk in the TUI addition is unexecuted Textual behavior; pytest collection
is blocked by missing ubelt and Textual here, and Docker/GPU integration has
not been run. Regression tests cover raw clone preservation, conflicts and
picker selection. A future pass should verify live transitions and improve
bundle editing without introducing a second configuration format.
