# Agent Loop

A multi-provider (OpenAI + Anthropic) agent loop with tool use, streaming,
interruption handling, and a minimal web UI.

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env   # fill in OPENAI_API_KEY and/or ANTHROPIC_API_KEY
.venv/bin/uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 in a browser. Pick a provider/model, type a
request (e.g. "create a file called notes.txt with a haiku about agents,
then read it back"), and watch the agent stream its response, call tools
against the sandboxed `workspace/` directory, and iterate.

To try **multiplayer**, open the same URL with `?session=<same-id>` in two
tabs — both will share one conversation and see each other's
messages/streaming in real time.

## Architecture

```
app/
  conversation.py     canonical (provider-agnostic) conversation model
  agent_loop.py        the loop: stream -> execute tools -> repeat
  tools/                file_read, file_edit, bash (sandboxed to workspace/)
  providers/
    base.py             Provider protocol + normalized streaming events
    openai_provider.py  OpenAI Chat Completions adapter
    anthropic_provider.py  Claude adapter (extended thinking + prompt caching)
  main.py               FastAPI app + WebSocket transport
static/                  minimal vanilla-JS chat UI
```

### Why a canonical conversation format?

OpenAI and Anthropic represent tool-calling conversations differently on the
wire (Anthropic: a list of typed content blocks per message, including
`thinking` blocks with signatures; OpenAI: string content + a separate
`tool_calls` array + standalone `tool` role messages for results). Storing
history in either provider's native shape would make "switch models
mid-conversation" a lossy translation problem on every turn.

Instead, `conversation.py` defines one internal format — a list of typed
content blocks (`TextBlock`, `ThinkingBlock`, `ToolUseBlock`,
`ToolResultBlock`, `InterruptedBlock`) per message, modeled on Anthropic's
shape since it's a strict superset of OpenAI's. Each provider adapter is
responsible for converting canonical → wire format for requests and
wire-stream → canonical blocks for responses. The agent loop and all
interruption logic only ever touch the canonical format.

### Provider abstraction

`providers/base.py` defines a single method:

```python
provider.stream_turn(conversation, tools, model, system_prompt) -> AsyncIterator[StreamEvent]
```

`StreamEvent` is a small normalized union: `TextDelta`, `ThinkingDelta`,
`BlockStart`, `BlockStop`, `TurnComplete`, `ErrorEvent`. The agent loop
assembles `BlockStop` events into a canonical `Message`. This is the
extensibility point for Gemini or any other provider — implement this one
method and a wire-format converter, and it slots into the loop and the
model-switcher dropdown unchanged.

### The agent loop (`agent_loop.py`)

```
loop (max 25 iterations):
  create new assistant Message
  stream from provider, appending each completed block
  if stop_reason != "tool_use": done
  else: execute each tool_use, append a ToolResultBlock per call
  (repeat — model now sees the tool results)
```

### Interruption handling

This was the core design problem. The loop runs inside an `asyncio.Task`.
To interrupt, the websocket handler calls `task.cancel()`, which raises
`asyncio.CancelledError` at the current `await` — either inside
`provider.stream_turn` (mid-stream) or inside `registry.execute` (mid-tool).

We catch `CancelledError` in exactly those two places and:

1. **Keep only fully-completed blocks.** Every block is only appended to the
   message after a `BlockStop` event (stream case) or after a tool call
   actually returns (tool case). Anything mid-flight is simply discarded —
   never stored half-written.
2. **Append an `InterruptedBlock`** to the assistant message as an audit
   marker (dropped during provider conversion — it's informational only).
3. **Synthesize `ToolResultBlock(is_error=True, ...)` for every `tool_use`
   block that doesn't yet have a result.** This is the critical
   provider-invariant fix: both OpenAI and Anthropic reject a request where
   a previous assistant turn contains a `tool_use`/`tool_calls` entry with
   no matching result. Without this, the *next* request — possibly to a
   *different* provider after a model switch — would 400.
4. Control returns to the websocket handler, which can immediately accept a
   new user message. If a new message arrives while a loop is still running,
   we treat it as an implicit interrupt: cancel, wait for clean finalization,
   then proceed.

Net effect: after an interruption, `conversation.messages` is always in a
state that is valid to send to **either** provider — which is what makes
"interrupt, then switch from Claude to GPT-4, then continue" work without
special-casing.

### Provider-specific optimizations (Claude)

- **Extended / interleaved thinking**: for thinking-capable models
  (`claude-opus-4*`, `claude-sonnet-4*`, `claude-3-7-sonnet*`) we send
  `thinking: {"type": "enabled", "budget_tokens": 4096}`. The streamed
  `thinking` block (with its `signature`) is preserved verbatim in
  `ThinkingBlock` and replayed on subsequent requests — required by
  Anthropic when a `tool_use` follows a thinking block, otherwise the
  signature check fails on resume.
- **Prompt caching**: `cache_control: {"type": "ephemeral"}` is set on (a)
  the system prompt, (b) the last tool definition, and (c) the last content
  block of the second-to-last message — i.e. the entire conversation prefix
  up to "now". On the next turn only the new tail is uncached, which is the
  standard incremental-caching pattern for multi-turn agent loops and
  meaningfully cuts cost/latency as sessions grow long.
- Known limitation: `redacted_thinking` blocks (rare, safety-triggered) are
  not specially handled — out of scope for the time budget.

### Tools

`file_read`, `file_edit`, `bash` are sandboxed to a `workspace/` directory
(`tools/base.py::resolve_in_workspace` blocks `..` traversal). The
assignment asks for tools that "operate on the local filesystem" but gives
an LLM `bash` + arbitrary writes — scoping to one directory keeps the demo
safe without changing the tool interface at all. Tool execution errors are
caught and returned to the model as an error `tool_result` rather than
crashing the loop, so the model can react (e.g. retry with a corrected
path).

## Multiplayer mode (design)

**What I implemented:** the WebSocket transport is already
session-id–keyed and broadcast-based (`main.py::CONNECTIONS`). Any number of
browser tabs/users can connect to `/ws/{session_id}` and share one
`AgentSession`/`Conversation`. New connections receive the full history on
join; all subsequent streaming events (text deltas, tool calls/results,
interrupts) are broadcast to every connected client. This is enough for
"multiple people watching/driving the same agent session in real time" —
the most common real use case (e.g. pair-debugging with an agent).

**What I deliberately did *not* implement, and how I'd approach it:**

- **Two users send messages at the same time.** Currently: if a loop is
  running and a new `user_message` arrives, it implicitly interrupts the
  current loop (see above) and proceeds — so the second message "wins" and
  the first user sees their request was cut off via the `interrupt_ack` and
  `interrupted` UI marker. For a real product I'd want:
  - A **single-writer turn lock** per session (already have one, implicitly,
    via `current_task`) plus a **small input queue** instead of a hard
    interrupt — e.g. "User B's message arrived; interrupt User A's
    in-flight turn? [yes, queue it, ignore]" surfaced to User A, rather than
    silently cutting them off.
  - Attribute each `Message` to a `user_id` (the canonical format already
    has room — `Message` could gain a `user_id` field) so the transcript and
    UI show who said what and who triggered which tool call.
- **Real-time presence/activity.** Trivial extension of the existing
  broadcast: a lightweight `{"type": "presence", "users": [...]}` event on
  connect/disconnect, and `{"type": "typing"}` events. Same broadcast
  mechanism, no architectural change.
- **Conflicts on shared state (e.g. two users editing the same file via
  `file_edit` concurrently, or the agent racing a human edit).** I'd treat
  the `workspace/` like a tiny version-controlled store: `file_edit` reads
  the current file's mtime/hash at tool-call time and, if it's changed since
  the assistant last read it, returns an error `tool_result` ("file changed
  since last read — re-read before editing") instead of clobbering — the
  same pattern used for optimistic-concurrency conflicts in collaborative
  editors, applied to tool calls instead of keystrokes.
- **Persistence.** Currently `SESSIONS` is in-memory (lost on restart). For
  multi-user/long-running sessions this should move to a durable store
  (Postgres/Redis) keyed by session id, with the canonical `Conversation`
  serialized as JSON (the dataclass model is already a straightforward
  `dataclasses.asdict`/`from_dict` round trip).

## Assumptions / scope decisions

- **Filesystem tools are sandboxed** to `workspace/` (see above) — a safety
  scoping decision, not a functional limitation.
- **Max 25 loop iterations** as a runaway-loop guard (`agent_loop.py`).
- **Gemini** was left out given the 2–3 hour budget and "bonus" framing —
  the provider abstraction is the extensibility point; adding it is
  implementing one `Provider` + one converter module.
- **System prompt is static** and minimal; in a real product it would
  describe the workspace contents dynamically.
- Model lists in the UI (`static/app.js::MODELS`) are hardcoded to a few
  current model IDs — update as new models ship.
