## 2026-12-07 13:40:04 -0500

Model: ChatGPT GPT-6.2 (additional model configuration unavailable).

The operator objected to the increasing shell/Python boilerplate needed to
benchmark variations of Qwen4 on Namek and Toothbrush, and asked for native
features suitable for distributing a suite to many different machines. The
acceptance target is one benchmark invocation per participant, one artifact to
return, and no need to modify a catalog or manually observe the host. Build on
the existing leasing, discovery, benchmark and report implementations, not a
separate benchmarking service.

Implemented three separations in `infer_stack/benchmark`: `campaign.py`
compiles an intended workload and endpoint matrix to validated local cases;
`execution.py` executes cases through the existing runner; `bundle.py` exports
and imports checksummed observations and generated reports. Campaign, case,
resolved configuration, machine/GPU scope and attempt identities are distinct.
The original ledger remains append-only, and resume requires complete evidence
of all applicable trials and release, rather than a single success label.
Incomplete results remain useful. Reports aggregate only compatible serving
identities, and coverage tracks the intended work separately from observations.

A transient endpoint is content-addressed and dedicated. It is published via
the controller's existing catalog snapshot transaction, not via a persistent
user catalog edit or ad-hoc Compose file. The snapshot is scoped to admission,
not readiness; ordinary release/eviction and scoped route pruning protect
other owners. I chose this rather than bypassing admission or spawning a
second stack because those alternatives lose recovery and ownership semantics.
A hard interruption can leave an unneeded published definition; TTL and normal
route cleanup remain the recovery path. Gateway publication is not an
isolation boundary. Portable suites remove local GPU index pins; ad-hoc
variants preserve base settings unless explicitly overridden.

The exported plan deliberately projects known serving knobs and pinned public
artifact URLs instead of serializing arbitrary commands/env/mounts. It retains
host and accelerator identities and provenance hashes. A private/custom recipe
and external image input must be preserved separately by its author. The suite
itself is trusted executable configuration; a ZIP of results is data-only.
Checksums detect corruption, not authenticity. This is more useful and safer
than zipping the entire inference state directory.

Added `/proc` host CPU ticks and swap/major fault counters during requests,
reusing existing GPU and host snapshots. Summary extrema expose pressure without
implying process attribution. The next observability work should be reusable
engine-native KV/layer allocation, startup phases and energy measurements;
those are not fabricated from generic process statistics. The paired workload
continues to reuse the same image and runs text first. No claim about visual or
reasoning quality follows from performance measurements.

Offline validation: 84 tests passed across campaign, existing benchmark,
dashboard/live/vision comparison, controller and recovery profile tests. Tests
exercise actual catalog resolution and fake-Docker controller admission with a
live unrelated lease, clean-host recipes, cleanup, Cartesian matching, portable
GPU placement, resume evidence, interruption, ZIP integrity/deduplication,
privacy projection and host telemetry. One CLI test module skipped and five
existing CLI-dependent profile tests deselected because `kwconf` is unavailable;
used a temporary `ubelt.Path.appdir` stand-in (not part of the overlay). No GPU
or actual CLI execution was possible. Actual parser and hardware validation
remain important. Base is the December 7 a7b98a607dd2 snapshot with the three
previous 196k/vision comparison/vision profile overlays applied.

Discoverability: `AGENTS.md`, README, docs index, benchmark and vision guides
link to `docs/benchmark-campaigns.md`; `examples/benchmarks/qwen4-vision-context.yaml`
is a working suite definition. The immediate real workload is the 196k F16
vision override on Toothbrush GPU 1 using `--suite long-context --compare-vision`.
Do not add an unmeasured permanent 196k vision profile simply to benchmark it.


### Follow-up: failed benchmark exit and artifact semantics (December 7)

Toothbrush's 196k vision override was refused before acquisition because GPU 1
was held by a live 128K vision lease. The controller's admission check was
correct. The automatic empty report/ZIP and generic completion lines were not.
Make failure explicit on stderr and at the CLI process boundary. Only successful
trials enable automatic performance-report creation; failed-only attempts and
all-skipped plans retain durable coverage in the ledger for explicit export.
Partial measured runs retain their outputs, labeled partial, and exit nonzero.
Never evict existing leases automatically or overwrite previous result paths
on a zero-measurement run. Live reports are delayed until the first success.


## 2026-12-07 14:06:00 -0500

Model: GPT-6.2. The operator wants the existing logging system, not a
hand-written ERROR prefix. The previous failure-semantics patch correctly
changed artifact and exit behavior but bypassed the severity-aware logger.
Route benchmark progress, failed/skipped trial and endpoint diagnostics,
placement refusal details, cleanup/export failures, and report update warnings
through `infer_stack._log`. Configure that logger at benchmark CLI entry
points (including offline commands), not at library import. Leave successful
measurements, result paths, and structured output on stdout. Keep the existing
terminal formatter, `NO_COLOR`, log-level controls, and the distinction between
local placement details and the sanitized durable ledger. No changes to
placement, lease ownership, or failure artifact semantics are needed.

Regression tests assert actual Loguru record levels and stdout separation;
subprocess tests exercise the real terminal sink for red ERROR labels, plain
redirected output, and NO_COLOR. 47 focused tests passed; the CLI-dependent
module was skipped because kwconf is unavailable. Used the existing temporary
ubelt appdir shim for offline testing. Live CLI/GPU execution remains to verify.
