# Qwen performance screen

The first 22-case sweep is too expensive for initial exploration. The first
card already has measurements at 32, 64, and 128 Ki context, so the new screen
prioritizes the other single card and dual-GPU alternatives. It uses the same
native benchmark with two prompt sizes and one repetition. It has a 900-second
measurement budget and capped case/request waits. Cooperative interruption
allows the benchmark to release its lease and export partial observations
before restoring the standing slot. The budget excludes cleanup/restoration.

For a previously launched harness, the explicit Linux stop helper signals only
the matching benchmark child by report directory, leaving the wrapper alive.
The workload result link opens the containing directory for drag-and-drop.
No catalog settings or local paths are embedded. The full sweep is retained as
an explicit option for later refinement, not as the default screening design.

The targeted harness tests were run outside the repo-wide conftest because
ubelt is unavailable in the build environment. Live GPU execution and the
terminal's file-manager behavior remain unverified.
