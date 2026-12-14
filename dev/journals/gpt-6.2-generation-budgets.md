# Generation budget configuration

## 2026-12-06 13:48:38 -0500

Model: ChatGPT GPT-6.2 (thinking configuration not exposed).

The user is running Qwen4 on namek through Pi/GLLA and observed three consecutive
truncated generations at high effort with a nearly full 256K context. Pi
initially listed 16.4K max-out. The user's controlled edit of generated LiteLLM
metadata to 32768 changed that model's advertised max-out to 32.8K while the
other models stayed at 16.4K. This establishes metadata discovery, not actual
32K generation or the cause of every truncation.

We chose a client-facing per-alias output ceiling, separate from launch
capacity and reasoning controls. The field is optional; preserve defaults on
all other endpoints. The current catalog wins over acquisition-time metadata
for published aliases, including removal, and ad-hoc aliases persist through
served/registry data. Dynamic comparison needs an ownership marker to tell a
removed override from LiteLLM's synthesized metadata. Static configuration
may still restart the gateway; lease/residency safety rules were not relaxed.
Avoid treating metadata as an enforced backend budget or automatically
changing Qwen's reasoning budget until a live test justifies that.

Validation: 90 targeted Python route, catalog, dynamic reconciliation and
effort tests passed with the absent ubelt import replaced by an import-only
sentinel that fails on attribute use (isolated test roots); xdoctest addopts
were disabled because that plugin is unavailable. CLI tests using kwconf
were added but not run here. No Docker/LiteLLM service or live generation was
run. The remaining real-host check is to publish and verify model info and
Pi's max-out, then compare truncations at high effort with headroom.
