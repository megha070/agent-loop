"""
The agent loop itself.

Interruption design (the core hard problem in this assignment)
----------------------------------------------------------------
The loop runs inside a single `asyncio.Task` per "turn cycle". To interrupt:

  1. The websocket handler calls `session.interrupt()`, which calls
     `task.cancel()` on whatever task is currently running.
  2. `asyncio.CancelledError` is raised at the next `await` point inside
     `run_agent_loop` -- either inside `provider.stream_turn` (mid-LLM-stream)
     or inside `registry.execute` (mid-tool-execution).
  3. We catch it in exactly two places (streaming, tool execution) and call
     `_finalize_interrupted_*`, which:
       - keeps every block that had *fully* completed (yielded via
         `BlockStop` / already-executed tool results) -- partial/in-flight
         blocks are discarded, never stored half-written
       - appends an `InterruptedBlock` marker to the assistant message for
         auditability
       - synthesizes `ToolResultBlock(is_error=True, ...)` entries for any
         `tool_use` blocks that don't yet have a result, because both OpenAI
         and Anthropic reject a request where a previous assistant turn has
         a tool call with no corresponding result -- this is the
         "provider invariant" the assignment calls out.
  4. Control returns to the websocket handler, which is now free to accept a
     new user message and start a fresh loop -- the conversation is in a
     valid state for either provider, regardless of which provider is used
     next (this is what makes "switch models mid-conversation,
     including right after an interruption" work).

"Between turns" interruption (no LLM/tool call in flight) degenerates to
case 1 above with an empty block list -- the resulting assistant message has
no real content, gets dropped entirely during conversion (see provider
adapters), and is harmless to leave in the canonical history for audit.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import AsyncIterator, Literal, Union

from .conversation import (
    Conversation,
    InterruptedBlock,
    Message,
    ToolResultBlock,
    ToolUseBlock,
)
from .providers.base import BlockStop, Provider, StreamEvent, TurnComplete
from .tools import registry

MAX_ITERATIONS = 25


@dataclass
class ToolExecutionStart:
    tool_use_id: str
    name: str
    input: dict
    type: Literal["tool_execution_start"] = "tool_execution_start"


@dataclass
class ToolExecutionResult:
    tool_use_id: str
    name: str
    result: str
    is_error: bool
    type: Literal["tool_execution_result"] = "tool_execution_result"


@dataclass
class LoopDone:
    reason: Literal["end_turn", "max_iterations"] = "end_turn"
    type: Literal["loop_done"] = "loop_done"


@dataclass
class LoopInterrupted:
    type: Literal["loop_interrupted"] = "loop_interrupted"


AgentEvent = Union[StreamEvent, ToolExecutionStart, ToolExecutionResult, LoopDone, LoopInterrupted]


class AgentSession:
    """Per-conversation mutable state: the canonical history plus a handle on
    whatever asyncio.Task is currently doing work, so it can be cancelled."""

    def __init__(self) -> None:
        self.conversation = Conversation()
        self.current_task: asyncio.Task | None = None

    def interrupt(self) -> bool:
        if self.current_task is not None and not self.current_task.done():
            self.current_task.cancel()
            return True
        return False


def _finalize_interrupted_message(conversation: Conversation, message: Message) -> None:
    """Called when CancelledError fires while the LLM was still streaming."""
    message.content.append(InterruptedBlock(reason="user_interrupted_during_streaming"))

    pending_tool_uses = [b for b in message.content if isinstance(b, ToolUseBlock)]
    if pending_tool_uses:
        result_msg = Message(
            role="user",
            content=[
                ToolResultBlock(
                    tool_use_id=b.id,
                    content="Cancelled: interrupted before this tool was executed.",
                    is_error=True,
                )
                for b in pending_tool_uses
            ],
        )
        conversation.add(result_msg)


def _finalize_interrupted_tool_execution(
    message: Message,
    result_msg: Message,
    in_flight: ToolUseBlock,
    remaining: list[ToolUseBlock],
) -> None:
    """Called when CancelledError fires while a tool was executing (or was
    queued to execute) after the LLM turn already completed normally."""
    message.content.append(InterruptedBlock(reason="user_interrupted_during_tool_execution"))
    result_msg.content.append(
        ToolResultBlock(
            tool_use_id=in_flight.id,
            content="Cancelled: interrupted while this tool was executing.",
            is_error=True,
        )
    )
    for b in remaining:
        result_msg.content.append(
            ToolResultBlock(
                tool_use_id=b.id,
                content="Cancelled: interrupted before this tool was executed.",
                is_error=True,
            )
        )


async def run_agent_loop(
    session: AgentSession,
    provider: Provider,
    model: str,
    system_prompt: str,
) -> AsyncIterator[AgentEvent]:
    """Runs the agent loop until the model stops requesting tools, the
    iteration cap is hit, or it's interrupted. Yields normalized events for
    the transport layer (websocket) to forward to the UI."""

    conversation = session.conversation
    tools = registry.all_definitions()

    for _ in range(MAX_ITERATIONS):
        message = Message(role="assistant", content=[], provider=provider.name, model=model)
        conversation.add(message)

        stop_reason = "end_turn"
        try:
            async for event in provider.stream_turn(conversation, tools, model, system_prompt):
                yield event
                if isinstance(event, BlockStop):
                    message.content.append(event.block)
                elif isinstance(event, TurnComplete):
                    stop_reason = event.stop_reason
        except asyncio.CancelledError:
            _finalize_interrupted_message(conversation, message)
            yield LoopInterrupted()
            return

        if stop_reason != "tool_use":
            yield LoopDone(reason="end_turn")
            return

        tool_use_blocks = [b for b in message.content if isinstance(b, ToolUseBlock)]
        result_msg = Message(role="user", content=[])
        conversation.add(result_msg)

        for i, tub in enumerate(tool_use_blocks):
            yield ToolExecutionStart(tool_use_id=tub.id, name=tub.name, input=tub.input)
            try:
                result = await registry.execute(tub.name, tub.input)
            except asyncio.CancelledError:
                _finalize_interrupted_tool_execution(
                    message, result_msg, tub, tool_use_blocks[i + 1 :]
                )
                yield LoopInterrupted()
                return

            is_error = result.startswith("Error:")
            result_msg.content.append(
                ToolResultBlock(tool_use_id=tub.id, content=result, is_error=is_error)
            )
            yield ToolExecutionResult(tool_use_id=tub.id, name=tub.name, result=result, is_error=is_error)

        # loop again so the model can see tool results

    yield LoopDone(reason="max_iterations")
