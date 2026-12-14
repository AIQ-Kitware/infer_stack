# Vision endpoint configuration and benchmarks

## 2026-12-06

Model: ChatGPT GPT-6.2 (thinking configuration not exposed).

The user found that Pi lists the Qwen4 deployment as not supporting images.
The existing GGUF launch command explicitly disables the projector with
`--no-mmproj`. The user wants infer-stack to manage and test vision, not
manually change generated LiteLLM files. The measured Toothbrush 128K FP16
text-only eager run peaked at 21.96 GiB; projector and image buffer memory
have not been measured. Retain a distinct text baseline and GPU 1 pin.

Added optional tri-state capability metadata (`supports_vision`), a
llama.cpp projector editor using existing launch arguments and lease guards,
recognition probes and image-aware benchmark workloads. Do not infer image
capability from a model name or equate a declaration with working vision.
A changed projector is part of the launch identity; a metadata-only change
is not. Tests use distinct synthetic images and a constant-answer negative
control. Reports separate image workloads by image digest and do not record
image bytes or source paths. Cache timings concern repeated text prefixes
with a fixed image, not independently controlled image-encoder caches.
The TUI is unchanged.

Validation: 117 targeted Python tests passed, including 21 new vision tests
and existing output/context metadata, dynamic route, registry and benchmark
regressions. In a broader run, 142 existing tests passed, while 3 failures
and 6 setup errors were caused by unavailable kwconf. The local environment
also lacks ubelt and xdoctest; targeted tests used an import-only ubelt
sentinel that fails on attribute access and disabled pytest addopts. New
CLI integration tests need execution in the normal project environment.
No live multimodal server or Pi client was exercised. Verify the matching
projector URL and pinned llama.cpp flags on the host before deployment.
