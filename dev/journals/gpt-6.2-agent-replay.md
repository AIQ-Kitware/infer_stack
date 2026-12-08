## 2026-12-08 13:53:00 -0500

Model: GPT-6.2 (thinking configuration not independently exposed).

Starting revision: `b9c6e08ccb3f`. The user observed Qwen repeatedly
announcing tool actions before eventually making one, even after changing
precision, and wants real experiments rather than a shorter output limit.

The existing performance benchmark deliberately generates synthetic prompts,
uses lease ownership, and exports a portable ledger. Real agent requests are
potentially private, so replay is a separate opt-in command under benchmark.
The first deliverable captures the exact streaming chat body and SSE response,
then replays the body with explicitly varied sampler/template settings and
paired seeds. No production sampling defaults are modified. The local recorder
binds to loopback; captures have private file modes and omit HTTP headers.
Raw messages may nevertheless contain secrets, so no normal export integration
is appropriate. Tool calls are observed, never executed.

A word-trigram duplicate fraction over two sliding window sizes is a useful
first heuristic for varied repetition. Report actual usage and useful-action
metrics separately; do not equate words with tokens or a low repetition score
with task success. The next critical extension is a backend-specific exact
token-prefix continuation; rendered chat, tokenizer, RNG and model identity
must be verified rather than approximated by another assistant message.

Validation here used a local mock HTTP server and byte-split SSE fixtures.
The real Qwen deployment, effective backend sampler options, Pi integration,
and full CLI dependencies were not available in the editing environment.

## 2026-12-08 14:39:00 -0500

Model: GPT-6.2 (thinking configuration not independently exposed).

The user has not applied the previous patch and wants to protect the main
serving use case as research grows. This replacement is against the original
`b9c6e08ccb3f` baseline, not a follow-up that requires the prior patch. Moved
replay out of `benchmark` into `experimental/replay`, with a lazy CLI group
`experiment`. No compatibility alias is necessary for the unapplied interface.
The common HTTP endpoint, SSE decoder/observer, trace store, pure metrics and
trial plan are justified by the live recorder and offline replay consumers;
there is no abstract backend registry or training framework.

An independent experimental data root and a single-writer, bounded payload
store keep long prompts from accumulating without limit. Quota exhaustion or
a trace-write error does not stop forwarding an already-running inference
request; a replay run with incomplete evidence fails instead of spending
more GPU time. The bound covers payload bytes, not every filesystem byte.
The selected endpoint must be explicit, with dedicated leases recommended
for performance isolation. The runner borrows endpoints and never owns
their lifecycle.

The implementation is tested with mock HTTP streams, independent SSE framing,
private roots, concurrent quota reservations, writer lock exclusion, quota
and simulated disk failure, and a static import-boundary guard. CLI integration
and runtime CLI import tests require kwconf/ubelt unavailable in this sandbox;
real backend performance and model behavior remain untested.
