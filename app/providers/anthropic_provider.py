"""
Anthropic (Claude) provider adapter.

Two provider-specific optimizations implemented here:

1. Extended thinking (interleaved thinking)
   - For thinking-capable models we pass `thinking={"type": "enabled", ...}`.
   - Claude streams a `thinking` content block *before* any `tool_use` block
     when it reasons about which tool to call. We must preserve that
     ThinkingBlock (with its `signature`) verbatim in conversation history --
     Anthropic validates the signature when the block is replayed, and a
     missing/garbled thinking block before a tool_use is a 400 error on the
     next request. This is exactly why ThinkingBlock is a first-class part of
     our canonical format (conversation.py) instead of being collapsed into
     plain text.

2. Prompt caching (explicit cache breakpoints)
   - We mark the system prompt and the tool definitions as cacheable
     (`cache_control: {"type": "ephemeral"}`) since they're identical on
     every request in a session.
   - We also place a cache breakpoint on the last content block of the
     second-to-last message, which caches the entire conversation prefix up
     to "now". On the next turn, only the new tail of the conversation is
     uncached -- this is the standard incremental-caching pattern for
     multi-turn agent loops and significantly cuts cost/latency on long
     sessions.

Conversion notes (canonical -> Anthropic):
  - TextBlock        -> {"type": "text", "text": ...}
  - ThinkingBlock     -> {"type": "thinking", "thinking": ..., "signature": ...}
  - ToolUseBlock      -> {"type": "tool_use", "id", "name", "input"}
  - ToolResultBlock   -> {"type": "tool_result", "tool_use_id", "content", "is_error"}
                         (lives inside a `user`-role message, per Anthropic's API)
  - InterruptedBlock  -> dropped (informational only; synthetic tool_results
                         keep the request structurally valid)
"""

from __future__ import annotations

import os
from typing import AsyncIterator

from anthropic import AsyncAnthropic

from ..conversation import (
    Conversation,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from ..tools.base import ToolDefinition
from .base import (
    BlockStart,
    BlockStop,
    ErrorEvent,
    StreamEvent,
    TextDelta,
    ThinkingDelta,
    TurnComplete,
)

THINKING_BUDGET_TOKENS = 4096

# Models where extended thinking is available. Checked by substring so new
# dated snapshots (e.g. "claude-opus-4-1-20250805") still match.
_THINKING_CAPABLE_SUBSTRINGS = ("claude-opus-4", "claude-sonnet-4", "claude-3-7-sonnet")


def _tools_to_anthropic(tools: list[ToolDefinition]) -> list[dict]:
    out = []
    for i, t in enumerate(tools):
        d = {"name": t.name, "description": t.description, "input_schema": t.input_schema}
        if i == len(tools) - 1:
            d["cache_control"] = {"type": "ephemeral"}
        out.append(d)
    return out


def _conversation_to_anthropic(conversation: Conversation) -> list[dict]:
    messages: list[dict] = []

    for msg in conversation.messages:
        blocks: list[dict] = []
        for b in msg.content:
            if isinstance(b, TextBlock):
                if b.text:
                    blocks.append({"type": "text", "text": b.text})
            elif isinstance(b, ThinkingBlock):
                blocks.append(
                    {"type": "thinking", "thinking": b.thinking, "signature": b.signature}
                )
            elif isinstance(b, ToolUseBlock):
                blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
            elif isinstance(b, ToolResultBlock):
                blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": b.tool_use_id,
                        "content": b.content,
                        "is_error": b.is_error,
                    }
                )
            # InterruptedBlock: intentionally dropped, see module docstring
        if blocks:
            messages.append({"role": msg.role, "content": blocks})

    # Cache breakpoint: cache everything up through the second-to-last
    # message (i.e. the conversation "so far", not including the brand-new
    # user message that triggered this turn).
    if len(messages) >= 2:
        messages[-2]["content"][-1]["cache_control"] = {"type": "ephemeral"}

    return messages


class AnthropicProvider:
    name = "anthropic"

    def __init__(self) -> None:
        self._client = AsyncAnthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", "not-set"))

    def supports_thinking(self, model: str) -> bool:
        return any(s in model for s in _THINKING_CAPABLE_SUBSTRINGS)

    async def stream_turn(
        self,
        conversation: Conversation,
        tools: list[ToolDefinition],
        model: str,
        system_prompt: str = "",
    ) -> AsyncIterator[StreamEvent]:
        messages = _conversation_to_anthropic(conversation)
        system = [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}]

        kwargs: dict = dict(
            model=model,
            max_tokens=8192,
            system=system,
            messages=messages,
            tools=_tools_to_anthropic(tools) if tools else [],
        )
        if self.supports_thinking(model):
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": THINKING_BUDGET_TOKENS}
            # Anthropic requires temperature=1 (the default) when thinking is enabled.

        try:
            stream_cm = self._client.messages.stream(**kwargs)
        except Exception as exc:  # noqa: BLE001
            yield ErrorEvent(message=str(exc))
            return

        # Per-block accumulation, keyed by the block's index in the stream.
        block_kinds: dict[int, str] = {}
        text_bufs: dict[int, list[str]] = {}
        thinking_bufs: dict[int, list[str]] = {}
        thinking_sigs: dict[int, str] = {}
        tool_meta: dict[int, dict] = {}
        tool_json_bufs: dict[int, list[str]] = {}
        stop_reason = "end_turn"

        try:
            async with stream_cm as stream:
                async for event in stream:
                    et = event.type

                    if et == "content_block_start":
                        idx = event.index
                        cb = event.content_block
                        block_kinds[idx] = cb.type
                        if cb.type == "text":
                            text_bufs[idx] = []
                            yield BlockStart(block_type="text")
                        elif cb.type == "thinking":
                            thinking_bufs[idx] = []
                            yield BlockStart(block_type="thinking")
                        elif cb.type == "tool_use":
                            tool_meta[idx] = {"id": cb.id, "name": cb.name}
                            tool_json_bufs[idx] = []
                            yield BlockStart(block_type="tool_use", tool_name=cb.name)

                    elif et == "content_block_delta":
                        idx = event.index
                        delta = event.delta
                        if delta.type == "text_delta":
                            text_bufs[idx].append(delta.text)
                            yield TextDelta(text=delta.text)
                        elif delta.type == "thinking_delta":
                            thinking_bufs[idx].append(delta.thinking)
                            yield ThinkingDelta(thinking=delta.thinking)
                        elif delta.type == "signature_delta":
                            thinking_sigs[idx] = thinking_sigs.get(idx, "") + delta.signature
                        elif delta.type == "input_json_delta":
                            tool_json_bufs[idx].append(delta.partial_json)

                    elif et == "content_block_stop":
                        idx = event.index
                        kind = block_kinds.get(idx)
                        if kind == "text":
                            yield BlockStop(block=TextBlock(text="".join(text_bufs[idx])))
                        elif kind == "thinking":
                            yield BlockStop(
                                block=ThinkingBlock(
                                    thinking="".join(thinking_bufs[idx]),
                                    signature=thinking_sigs.get(idx),
                                )
                            )
                        elif kind == "tool_use":
                            import json as _json

                            raw = "".join(tool_json_bufs[idx])
                            try:
                                parsed = _json.loads(raw) if raw else {}
                            except _json.JSONDecodeError:
                                parsed = {"_raw_arguments": raw}
                            yield BlockStop(
                                block=ToolUseBlock(
                                    id=tool_meta[idx]["id"],
                                    name=tool_meta[idx]["name"],
                                    input=parsed,
                                )
                            )

                    elif et == "message_delta":
                        if getattr(event.delta, "stop_reason", None):
                            stop_reason = event.delta.stop_reason

        except Exception as exc:  # noqa: BLE001
            yield ErrorEvent(message=str(exc))
            return

        normalized = "tool_use" if stop_reason == "tool_use" else (
            "max_tokens" if stop_reason == "max_tokens" else "end_turn"
        )
        yield TurnComplete(stop_reason=normalized)
