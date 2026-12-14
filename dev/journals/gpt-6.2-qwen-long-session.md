## 2026-12-13 19:45:00 -0500

Model: GPT-6.2 (reasoning configuration; exact effort setting unavailable).

The user clarified that their bottleneck is persistent coding sessions near
70--80% context, including post-compaction continuation, rather than short
one-shot requests. Q8/INT8 and F16 are both legitimate candidates, not required
precisions. Prior screening supported automatic dual layer splitting and
showed no reason to keep tuning tensor splitting on this host. Model loading
also consumed a large fraction of the previous time budget.

Add a three-case long-session screen rather than another Cartesian sweep:
matched Q8/F16 at 196608 on the automatic dual profile, followed by the 128 Ki
Q8 single-card alternative. Test 147456 first and 98304 second, giving an
approximately 75%-occupied measurement for each capacity and a common input
size. Preserve native prefix phases, telemetry, lease cleanup and the folder
hyperlink. Longer fresh prefill needs a larger per-request deadline, but the
outer 15-minute budget is unchanged. The existing synthetic extended-prefix
phase is a useful proxy for incremental serving, not a faithful agent replay
or compaction model. Use actual reported tokens, cache hits and rates; do not
infer real conversation quality or sustained speed from capacity alone. If the
budget cuts the control case, the prioritized precision pair is still useful.

Reconstructed the supplied snapshot plus prior patches; no Docker/GPU available.
