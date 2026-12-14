# Terminal chat

Launch `infer-stack tui` (install the `tui` extra, including `httpx`). Acquire a
chat-capable endpoint in Dashboard, then select **Chat** (key `6` or the command
palette). The **API** tab remains the one-shot diagnostic tester, including for
legacy text-completion-only endpoints.

Choose a ready endpoint. Type a multiline message and use **Ctrl+S**, **F2**,
or **Send** to submit it; ordinary Enter inserts a newline. Ctrl+Enter also
sends if the terminal reports it distinctly. Many terminals cannot distinguish
modified Enter from plain Enter; run `textual keys` to check. The composer
remains editable during generation, but another message cannot be sent until
the current request finishes or is stopped. The output-token limit
(default 4096) is editable; it includes reasoning tokens on models that count
reasoning toward the output. Every subsequent request sends the successful text
conversation history via the usual authenticated LiteLLM gateway. Each endpoint
has its own conversation and draft; switching endpoints keeps both in memory.
Closing the TUI discards them. No history is written to disk by the chat client
(the normal inference server and gateway may have their own logging policies).

- **Reasoning:** the selector uses `reasoning_effort_levels` from the gateway's
  `/model/info`, including live-discovered llama.cpp capabilities. If metadata
  cannot be fetched, explicit catalog declarations are used. Choose Default to
  omit the parameter, or a native advertised effort. Refresh rereads metadata
  without sending a generation request. If a model emits a structured reasoning
  field, it is displayed separately in a collapsed section; raw thinking tags in
  ordinary text are not reinterpreted by the client.
- **Stop:** cancels the local HTTP stream and preserves any partial output for
  inspection. Whether the server also promptly stops computing depends on the
  backend. Failed and stopped turns are not included in subsequent requests.
- **Regenerate:** replaces the most recent turn by resending its user message
  with the current effort/output limit and the earlier successful history.
- **New chat:** clears this endpoint's conversation and draft. Copy prompt,
  Copy answer, and Copy chat use the existing clipboard support. Copy chat
  includes separately reported reasoning and partial turns.

Answers stream as plain text and are rendered as terminal Markdown when
complete. TTFT is measured from request start to the first text or reasoning
chunk; decode tokens/s is an estimate based on output-token usage and stream
timestamps, not SSE chunk counts. Context usage and cached tokens appear only
when the gateway provides them; they are not local tokenizer estimates. Scroll
up to read previous output; streaming follows the bottom only while near it.

Chat never acquires, extends, releases or evicts a lease. The endpoint must
remain available; the readiness monitor stops an in-flight chat if the alias
becomes unavailable. Only chat-completion text conversations are supported. No
tool execution, images, attachments, persistence, automatic context truncation
or agent orchestration. The entire successful conversation is sent each time;
start a new chat if the model's context limit is exceeded. The client has a
600-second per-read timeout, not a whole-conversation wall-clock limit.
