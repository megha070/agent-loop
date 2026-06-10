"""
OpenAI provider adapter (Chat Completions streaming API).

Conversion notes (canonical -> OpenAI):
  - TextBlock        -> message `content` string
  - ToolUseBlock     -> assistant message `tool_calls[]`
  - ToolResultBlock  -> separate `{"role": "tool", "tool_call_id": ..., ...}`
                        message (OpenAI has no inline tool-result block)
  - ThinkingBlock    -> dropped. OpenAI's reasoning models (o-series) do their
                        reasoning server-side and don't accept reasoning
                        tokens back as input, so there's nothing to send.
  - InterruptedBlock -> dropped (it's informational; the synthetic
                        tool_result we already attach is what keeps the
                        request valid -- see agent_loop.py)
"""

from __future__ import annotations

import json
import os
from typing import AsyncIterator

from openai import AsyncOpenAI

from ..conversation import Conversation, TextBlock, ToolResultBlock, ToolUseBlock
from ..tools.base import ToolDefinition
from .base import BlockStart, BlockStop, ErrorEvent, StreamEvent, TextDelta, TurnComplete


def _tools_to_openai(tools: list[ToolDefinition]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            },
        }
        for t in tools
    ]


def _conversation_to_openai(conversation: Conversation, system_prompt: str) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": system_prompt}]

    for msg in conversation.messages:
        if msg.role == "user":
            # A user message is either plain text, or tool results (or both).
            tool_results = [b for b in msg.content if isinstance(b, ToolResultBlock)]
            text_blocks = [b for b in msg.content if isinstance(b, TextBlock)]

            for tr in tool_results:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tr.tool_use_id,
                        "content": tr.content,
                    }
                )
            if text_blocks:
                messages.append({"role": "user", "content": "\n".join(b.text for b in text_blocks)})

        else:  # assistant
            text = "\n".join(b.text for b in msg.content if isinstance(b, TextBlock))
            tool_calls = [
                {
                    "id": b.id,
                    "type": "function",
                    "function": {"name": b.name, "arguments": json.dumps(b.input)},
                }
                for b in msg.content
                if isinstance(b, ToolUseBlock)
            ]
            assistant_msg: dict = {"role": "assistant"}
            if text:
                assistant_msg["content"] = text
            else:
                assistant_msg["content"] = None
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)

    return messages


class OpenAIProvider:
    name = "openai"

    def __init__(self) -> None:
        # Fall back to a placeholder so the app can start without this key
        # configured (e.g. only testing the Anthropic path); the real error
        # surfaces as an ErrorEvent on first use instead of at startup.
        self._client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY", "not-set"))

    def supports_thinking(self, model: str) -> bool:
        return False

    async def stream_turn(
        self,
        conversation: Conversation,
        tools: list[ToolDefinition],
        model: str,
        system_prompt: str = "",
    ) -> AsyncIterator[StreamEvent]:
        messages = _conversation_to_openai(conversation, system_prompt)

        try:
            stream = await self._client.chat.completions.create(
                model=model,
                messages=messages,
                tools=_tools_to_openai(tools) if tools else None,
                stream=True,
            )
        except Exception as exc:  # noqa: BLE001
            yield ErrorEvent(message=str(exc))
            return

        text_buf: list[str] = []
        text_started = False
        # tool_calls accumulate by index since arguments stream in fragments
        tool_calls: dict[int, dict] = {}
        finish_reason = "end_turn"

        async for chunk in stream:
            choice = chunk.choices[0]
            delta = choice.delta

            if delta.content:
                if not text_started:
                    yield BlockStart(block_type="text")
                    text_started = True
                text_buf.append(delta.content)
                yield TextDelta(text=delta.content)

            if delta.tool_calls:
                for tc in delta.tool_calls:
                    entry = tool_calls.setdefault(tc.index, {"id": None, "name": None, "arguments": ""})
                    if tc.id:
                        entry["id"] = tc.id
                    if tc.function and tc.function.name:
                        if entry["name"] is None:
                            yield BlockStart(block_type="tool_use", tool_name=tc.function.name)
                        entry["name"] = tc.function.name
                    if tc.function and tc.function.arguments:
                        entry["arguments"] += tc.function.arguments

            if choice.finish_reason:
                finish_reason = choice.finish_reason

        if text_started:
            yield BlockStop(block=TextBlock(text="".join(text_buf)))

        for entry in tool_calls.values():
            try:
                parsed_input = json.loads(entry["arguments"]) if entry["arguments"] else {}
            except json.JSONDecodeError:
                parsed_input = {"_raw_arguments": entry["arguments"]}
            yield BlockStop(
                block=ToolUseBlock(id=entry["id"], name=entry["name"], input=parsed_input)
            )

        stop_reason = "tool_use" if tool_calls else ("max_tokens" if finish_reason == "length" else "end_turn")
        yield TurnComplete(stop_reason=stop_reason)
