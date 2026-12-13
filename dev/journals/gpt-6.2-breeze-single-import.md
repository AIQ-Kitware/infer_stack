## 2026-12-11 22:38:00 -0500

Model: GPT-6.2 (reasoning; exact effort/configuration not exposed).
The user clarified that the first live experiment must be one Breeze replica
alongside an already allocated Qwen server, with an infinite lease and no
profile switch. They want a development-only translator from their existing
Local AI configuration, not a permanent import subcommand. Added
`dev/import_local_ai.py` and its offline tests as a follow-up to the Breeze
engine patch. The importer uses the manifest model destination, saved root and
service dotenv layers, and the existing voice directory (or an override).
It checks the packaged revision and refuses unsupported recipe drift or
catalog collisions. It does not start/stop anything, choose a GPU from Local
AI's old replica list, or touch Qwen's endpoint. The normal acquisition's
admission planner handles placement; `--ttl inf` is already supported.

The design favors an additive catalog change followed by ordinary lease
acquisition. In particular, a dry-run of the importer is read-only, whereas
`acquire --no-apply` stages an actual lease and is not a harmless preview.
The existing voice discovery/synthesis requires the default ryan pair for
startup and reads all other named pairs from the same read-only mount.

Validation: seven importer config tests passed; the archived manifest and
checked-in dotenv templates resolved the expected paths. Three integration
checks (catalog write, missing assets, live-Qwen placement/render invariance)
are skipped because ubelt is unavailable here. No private env, voice assets,
Docker daemon, or GPU is available for the actual smoke test. The first live
acquire should be reviewed via its interactive diff; no global configuration
or ledger rotation is part of the procedure.
