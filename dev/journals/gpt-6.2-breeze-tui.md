## 2026-12-13 15:43:00 -0500

Model: GPT-6.2 (reasoning configuration not exposed).

The maintainer reported a Textual InvalidSelectValueError on an imported
Breeze endpoint. The endpoint editor's Select still listed only the previous
text engines. Adding one option alone is unsafe: the form writer used an
implicit Ollama fallback, which would discard the typed speech configuration.
The API tab also assumed every ready endpoint had a LiteLLM text route.

Breeze has its own typed form, portable defaults drawn from the shared runtime
schema, and one-GPU placement. Existing Breeze settings round trip; live
leases remain read-only. The form intentionally does not convert an existing
text endpoint into speech or vice versa. New Breeze endpoints can be created
on Compose from the pinned catalog model, and KubeAI cannot edit/serve Breeze.
The text-only tabs filter by served protocol and direct speech testing to the
existing CLI; dashboard acquisition/release still uses the same ledger.
Expose Breeze engine and speech protocol on the catalog endpoint-add flags so
the TUI's logged equivalent command is executable.

Added headless regression tests for form mount/save, read-only states, creation,
protocol filtering and CLI round trip. Compile/diff checks are possible in this
container; Textual/ubelt/kwconf are missing, so real UI and catalog tests cannot
be run here. No live services were modified.
