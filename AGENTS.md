## Cold start

For non-trivial work, read in this order:

1. `README.md`
2. `AGENTS.md`
3. `dev/README.md`


## Benchmark campaigns

Before composing benchmark shell scripts, read `docs/benchmark-campaigns.md`
and `docs/benchmark.md`, then inspect `infer-stack benchmark run --help` and
`infer-stack help tree`. Prefer native `--set` for transient serving variants,
`--suite long-context` or a portable YAML matrix, and `--plan-only` for preview.
The runner owns its leases, samples hardware, records the durable ledger and
writes a result ZIP. Do not manually clone catalog entries or package report
folders unless repairing legacy data. Use `benchmark export`, `benchmark
report`, and `benchmark campaign status` for offline aggregation, and `--resume`
for retrying incomplete local cases. Start from
`examples/benchmarks/qwen4-vision-context.yaml`; keep pinned launch recipes and
preserve observation IDs. Distinguish measured results from untested variants.
Use the shared `infer_stack._log` logger for operational progress, warnings,
and failures (configure it at CLI entry points). Do not print pseudo-ERROR
messages to stdout or stderr. Reserve stdout for results, summaries, artifact
paths, and machine-readable output; unsuccessful runs must exit nonzero.
Use `infer_stack._terminal.print_artifact_path` for human-readable artifact
locations (Rich links on terminals, plain absolute paths when redirected).
Do not emit terminal escapes in JSON, invent artifact paths, or announce a
performance report before successful measurements exist. See `docs/qwen4.md`
for the measured 128K F16 and 196k Q8 vision profiles and their tradeoffs.


## Live integration tests

Use a single, self-contained invocation on the serving host. Any evidence
needed to judge the test (GPU memory and utilization, negotiated PCIe links,
container identity, placement, readiness or concurrent request results) must
be collected by the test while it runs, not by asking the operator to monitor
another terminal. Put assertions in the harness, save useful failure evidence,
and print a result artifact path. Use native benchmark telemetry and archives
for performance sweeps. Live tests must scope changes to explicitly authorized
leases/workload slots, refuse conflicting active leases, and attempt restoration
on failure or interruption. Never silently claim a sampled or inferred fact is
an engine measurement.

## Developer journal
Keep a running journal at `dev/journals/<agent_name>.md` (e.g.
`dev/journals/codex.md`) to capture the story of the work (decisions, progress,
challenges). This is not a changelog.  Write at a high level for future
maintainers: enough context for someone to pick up where you left off.

- Format: Each entry starts with `## YYYY-MM-DD HH:MM:SS -ZZZZ` (local time).
- Must include: summary of user intent. If still editing this entry then you can update this if the user provides a clarifying prompt. The idea is that this is a compressed form of the prompt you are responding to. You can refer to previous entries to keep this concise. The journal should give a reader an idea of what you were responding to. The diff should make sense next to it.
- Must include: your exact model name and configuration.
- Must include: what you were working on, a substantive entry about your state of mind / reflections, uncertainties/risks, tradeoffs, what might break, what you're confident about.
- May include: what happened, rationale, testing notes, next steps, open questions.
- Rules: Prefer append-only. You may edit only the most recent entry *during the same session* (use timestamp + context to judge); never modify the timestamp line; once a new session starts, create a new entry. Never modify older entries. Avoid large diffs; reference files/modules/issues instead.
- Write journal entries as design narratives: capture the user's underlying goal, the constraints that matter, the alternatives you considered, why the chosen approach won, what tradeoffs were accepted, and 1-3 reusable design takeaways that could teach a future engineer how to make a similar decision.

### Lessons Learned

Maintain `dev/lessons/lessons.md` for confirmed, reusable lessons only.

Add a lesson only when you have confirmed a generic, non-obvious behavior, or
when the lesson required a longer investigation to establish. Not every bug,
decision, or observation deserves a lesson.

Each lesson must cite solid evidence:
- an external reference, such as a file, test, issue, commit, doc, or journal
  entry; or
- an MWE created under `dev/lessons/mwe/`.

Keep entries short and scoped.

Format:

- **Lesson:** reusable takeaway.
- **Evidence / MWE:** supporting reference.
- **Applies when:** conditions where this lesson is relevant.

Rules: no speculation; prefer append-only; supersede incorrect lessons with a
new entry; keep diffs small.

If a lesson seems important, but a MWE is not possible, label the lesson as
SPECULATIVE.

## Commit attribution

Every agent-authored commit must carry a `Co-authored-by:` trailer naming the exact model (and weights/config variant, when known) that produced it, per its own runtime identification — never copied from earlier commits; if undeterminable, say so.
