"""
Mock provider -- a scripted "model" that needs no API key.

Why this exists:
  - Lets you run and demo the ENTIRE agent loop (streaming, the tool loop,
    interruption, model-switching mechanics, multiplayer broadcast) with zero
    cost and no network. The "intelligence" is scripted, but every other code
    path is the real one -- it implements the exact same `Provider` interface
    (providers/base.py) and emits the same normalized StreamEvents, so the
    agent loop can't tell it apart from the real OpenAI/Anthropic adapters.
  - It's also the most reliable way to demo INTERRUPTION: a real model is
    non-deterministic, but here we deliberately stream slowly (small
    asyncio.sleeps between tokens), so there's a comfortable window to hit
    "Interrupt" mid-stream or mid-tool and watch the loop finalize cleanly.

Scripted behaviour:
  Turn 1 (responding to a user message):
    - streams a short "thinking" block (so you can see the thinking UI)
    - streams a sentence of text
    - emits TWO real tool calls: file_edit (writes a file) then... it stops
      with stop_reason="tool_use", so the agent loop executes the tools for
      real against workspace/.
  Turn 2 (after it sees the tool_results the loop fed back):
    - streams a final text answer referencing what it "did", then end_turn.
"""

from __future__ import annotations

import asyncio
from typing import AsyncIterator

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
    StreamEvent,
    TextDelta,
    ThinkingDelta,
    TurnComplete,
)

# Tunable: delay between streamed tokens. Bigger = easier to interrupt by hand.
TOKEN_DELAY = 0.06


async def _stream_text(text: str) -> AsyncIterator[StreamEvent]:
    yield BlockStart(block_type="text")
    for word in text.split(" "):
        await asyncio.sleep(TOKEN_DELAY)
        yield TextDelta(text=word + " ")
    yield BlockStop(block=TextBlock(text=text))


async def _stream_thinking(text: str) -> AsyncIterator[StreamEvent]:
    yield BlockStart(block_type="thinking")
    for word in text.split(" "):
        await asyncio.sleep(TOKEN_DELAY)
        yield ThinkingDelta(thinking=word + " ")
    yield BlockStop(block=ThinkingBlock(thinking=text, signature="mock-signature"))


def _last_user_text(conversation: Conversation) -> str:
    for msg in reversed(conversation.messages):
        if msg.role == "user":
            texts = [b.text for b in msg.content if isinstance(b, TextBlock)]
            if texts:
                return " ".join(texts)
    return "your request"


class MockProvider:
    name = "mock"

    def supports_thinking(self, model: str) -> bool:
        return True

    async def stream_turn(
        self,
        conversation: Conversation,
        tools: list[ToolDefinition],
        model: str,
        system_prompt: str = "",
    ) -> AsyncIterator[StreamEvent]:
        # Has the loop already executed our tool calls? The agent loop appends
        # a fresh (empty) assistant message before calling us, so we can't just
        # look at the last message -- scan the whole conversation for any
        # tool_result, which only exists once our turn-1 tool calls have run.
        already_ran_tools = any(
            isinstance(b, ToolResultBlock)
            for msg in conversation.messages
            for b in msg.content
        )

        if not already_ran_tools:
            user_text = _last_user_text(conversation)

            async for ev in _stream_thinking(
                "The user asked: '" + user_text + "'. I'll demonstrate the tool "
                "loop by writing a file to the workspace and then reading it back."
            ):
                yield ev

            async for ev in _stream_text(
                "Sure! I'll create a file in the workspace and read it back to show "
                "the full tool loop working."
            ):
                yield ev

            # Emit two real tool calls. The agent loop executes these for real.
            yield BlockStart(block_type="tool_use", tool_name="file_edit")
            yield BlockStop(
                block=ToolUseBlock(
                    id="mock_tool_1",
                    name="file_edit",
                    input={
                        "path": "demo.txt",
                        "content": (
                            "Hello from the mock agent!\n"
                            "You asked: " + user_text + "\n"
                            "This file was written by the file_edit tool.\n"
                        ),
                    },
                )
            )
            yield BlockStart(block_type="tool_use", tool_name="file_read")
            yield BlockStop(
                block=ToolUseBlock(
                    id="mock_tool_2",
                    name="file_read",
                    input={"path": "demo.txt"},
                )
            )
            yield TurnComplete(stop_reason="tool_use")
            return

        # Second pass: tools have run, give a final answer.
        async for ev in _stream_text(
            "Done! I wrote demo.txt to the workspace and read it back -- you can see "
            "both tool calls and their results above. That's the full agent loop: "
            "stream, call tools, feed results back, then respond. Try hitting "
            "Interrupt mid-stream next time to see the interruption handling."
        ):
            yield ev
        yield TurnComplete(stop_reason="end_turn")
