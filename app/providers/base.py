"""
Provider abstraction.

Design decision: each provider exposes ONE method --
`stream_turn(conversation, tools, model) -> AsyncIterator[StreamEvent]` --
that takes the canonical Conversation and yields a normalized stream of
events. The agent loop never sees OpenAI- or Anthropic-shaped objects.

Why streaming events instead of returning a final Message?
  1. The web UI needs token-by-token streaming.
  2. Interruption: the agent loop runs this generator inside an
     `asyncio.Task`. To interrupt, the loop simply cancels the task
     (`task.cancel()`), which raises `asyncio.CancelledError` inside the
     generator at its next `await`. Because we yield a `BlockStop` event
     every time a content block (text/thinking/tool_use) finishes, the loop
     always has a list of *complete* blocks it can safely keep -- whatever
     was mid-flight when cancelled is simply discarded, never half-written
     into conversation state. This is the core of "no broken state after
     interruption".

Why is "thinking" and "tool_use" handled the same as "text" (as blocks)?
  Because the canonical format (see conversation.py) is block-based, and
  each provider's job is just to translate its native stream into that block
  model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import AsyncIterator, Literal, Protocol, Union

from ..conversation import ContentBlock, Conversation
from ..tools.base import ToolDefinition


@dataclass
class TextDelta:
    text: str
    type: Literal["text_delta"] = "text_delta"


@dataclass
class ThinkingDelta:
    thinking: str
    type: Literal["thinking_delta"] = "thinking_delta"


@dataclass
class BlockStart:
    """A new content block has started streaming (e.g. model started a tool
    call). Mainly useful for the UI to render a placeholder."""

    block_type: Literal["text", "thinking", "tool_use"]
    tool_name: str | None = None
    type: Literal["block_start"] = "block_start"


@dataclass
class BlockStop:
    """A content block finished streaming and is now an immutable,
    canonical ContentBlock. The agent loop appends these to the message
    being assembled."""

    block: ContentBlock
    type: Literal["block_stop"] = "block_stop"


@dataclass
class TurnComplete:
    """The model finished its turn. `stop_reason` tells the loop whether to
    keep iterating (tool calls pending) or stop (final answer)."""

    stop_reason: Literal["tool_use", "end_turn", "max_tokens"]
    type: Literal["turn_complete"] = "turn_complete"


@dataclass
class ErrorEvent:
    message: str
    type: Literal["error"] = "error"


StreamEvent = Union[TextDelta, ThinkingDelta, BlockStart, BlockStop, TurnComplete, ErrorEvent]


class Provider(Protocol):
    name: str

    def supports_thinking(self, model: str) -> bool: ...

    def stream_turn(
        self,
        conversation: Conversation,
        tools: list[ToolDefinition],
        model: str,
    ) -> AsyncIterator[StreamEvent]: ...
