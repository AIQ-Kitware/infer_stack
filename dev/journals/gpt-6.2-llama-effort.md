## 2026-12-05 12:28:00 -0500

User wants to fix pi's "Thinking not available" on existing Qwen4 GGUF
endpoints and discover supported reasoning levels automatically, rather than
manually editing every profile. Model: GPT-6.2 (thinking effort/config not
independently exposed).

The pinned llama.cpp server exposes template-derived `reasoning_effort_levels`
and `reasoning_effort_rejected` in `/props`; its server-common.cpp handles
`none` independently of the template. Treat positive capability discovery as
advisory route metadata, distinct from explicit catalog policy and deployment
identity. Cache by the structural compatibility key, and use the existing
publication lock and route renderer so static routes stay stable across
release/reacquire and dynamic routes share existing reconciliation. A second
static publication may briefly restart LiteLLM, but should not restart an
engine; readiness is checked again. Declared levels win, failed probes never
invent metadata, and pending publications must not be promoted as a side effect
of discovery. Mutable tags and local model files remain a reason to re-probe.

Validation: parser, render precedence, fake Compose acquire/apply and cache
lifecycle regressions; run `pytest tests/test_llama_cpp_effort_discovery.py
 tests/test_leasing_effort.py tests/test_qwen4_profiles.py`. No live Docker/GPU
verification in the authoring environment.
