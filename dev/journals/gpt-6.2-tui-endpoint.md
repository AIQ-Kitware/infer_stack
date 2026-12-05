## 2026-12-05 12:22:05 -0500

Model: GPT-6.2 (ChatGPT; further configuration not available).
User intent: inspect the detailed settings of an actively leased endpoint via
TUI Edit, without accidentally changing an endpoint that is in use. Reuse the
existing editor rather than adding a second settings viewer. In read-only
mode disable every Input and Select and the Save button, guard submission,
keep the release-before-editing message outside the scrollable form, and
include complete YAML so truncated command/environment fields and fields not
owned by the wizard remain inspectable. Close and reopen after release rather
than enabling mutations mid-session. External endpoints retain their existing
separate editing path. Reuse the CLI's active_endpoint_leases rule, including
shared deployments, and check again inside the ledger authority transaction
at save time to cover acquisitions while an editable form is open. Do not
hold that lock while calling the UI or evicting idle deployments. This is a
catalog inspection feature, not a live engine configuration dump.

Validation: compilation and diff checks passed; a direct smoke test using
the real ledger and catalog writer (with an import-only ubelt shim) confirmed
shared-deployment protection, release, and transaction compatibility. The
headless Textual tests for read-only mode, shared leases, reopening after
release, and save-time lease acquisition are included but not executed:
Textual, kwconf, and ubelt are missing in the container. Run the TUI tests in
the normal development environment before merging.
