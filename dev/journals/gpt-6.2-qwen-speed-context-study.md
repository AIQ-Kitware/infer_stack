## 2026-12-13

Model: GPT-6.2 (exact serving configuration not exposed).

The maintainer wants to maximize single-request decode speed while preserving
as much context as practical on the asymmetric two-GPU host. The first live
workload run completed; its dual-layer configuration did not demonstrate a
decode speedup at the tested short contexts. Capacity alone is not evidence of
speed, and pipeline splitting does not imply tensor-parallel decode.

Reuse the native suite/ledger and workload restoration harness. Generate the
study from the three existing matched local profiles, explicitly preserve
physical GPU pins through portable suite derivation, and compare cache
precisions, capacity and split modes. The pinned llama.cpp documentation and
argument parser support the experimental tensor mode, which requires F16 or
BF16 cache and disabled automatic fitting. Architecture/runtime support for
this actual model remains unverified. Export narrowly validated split knobs
so the result identifies the treatment without exposing arbitrary launch
configuration. Avoid permanent catalog clones and manual concurrent sampling.
One broad repetition is intended as screening, not a definitive ranking.
