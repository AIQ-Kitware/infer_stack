## 2026-12-13 15:25:00 -0500

Model: GPT-6.2 (reasoning configuration not exposed).

The maintainer wants to independently acquire a single Breeze worker alongside
an active Qwen lease. The initial dev importer failed when the saved Local AI
port differed from the packaged default. The follow-up supplied the persisted
settings and voice directory listing, with an explicit instruction that local
settings must not be hardcoded. The listing also revealed an incomplete former
default voice, but multiple complete reference pairs. Do not embed those local
values or voice names in code or journal fixtures.

The port is a connection setting, not a build input. Introduced portable
runtime defaults and threaded imported loopback address, port, API model alias,
gateway timeout and startup grace through the canonical spec, Compose, lease
metadata and smoke probe. Keep the default port for old catalogs. Retain the
packaged revision and dependency pins as separate image-recipe compatibility
constraints. The importer stays in dev, reads saved settings and never mutates
leases, copies voices or imports the old multi-GPU pool pin by default.

A shared lightweight reference-pair discovery helper is used by the asset check
and the managed worker. Keep the upstream default only when its pair exists;
otherwise select an actual discovered voice. Do not alias a missing speaker to a
new speaker. The CLI smoke test discovers the actual default from the speech
API. A worker still has to generate actual WAV audio before readiness. Bumped
the image tag to avoid reusing the old candidate server. Keyless speech remains
loopback-only. Docker health startup grace is distinct from the lease readiness
wait budget. Existing compatible Qwen leases remain the responsibility of the
normal admission/selective-apply implementation.

Testing: importer configuration and offline runtime tests use portable synthetic
settings and fixtures. Full catalog/Compose/CLI regression tests are present but
cannot run in this environment (missing ubelt/kwconf; package-index DNS lookup
fails). No live CUDA/Docker smoke test or local voice audio decoding is possible
here. The runtime settings are recorded in catalog and deployment spec rather
than inferred from a machine-specific default after admission.
