"""
Canonical, provider-agnostic conversation representation.

Why a "canonical" format at all?
---------------------------------
OpenAI and Anthropic represent multi-turn tool-calling conversations very
differently on the wire:

  - Anthropic: a message's `content` is a LIST of typed blocks
    (text, thinking, tool_use, tool_result, ...) — this is effectively a
    discriminated union per block.
  - OpenAI (Chat Completions / Responses): assistant messages have a string
    `content` plus a separate `tool_calls` array; tool results are their own
    `role: "tool"` messages.

If we stored conversation state in either provider's native format, switching
models mid-conversation (a hard requirement) would mean lossy, fragile
on-the-fly translation of *history*, not just the next request. Instead we
keep ONE internal format -- modeled on Anthropic's block list because it's a
strict superset of what OpenAI needs -- and each provider adapter converts
canonical -> wire format and wire format -> canonical at the boundary. The
agent loop and all interruption logic only ever touch the canonical format.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Literal, Union

Role = Literal["user", "assistant"]


# ---------------------------------------------------------------------------
# Content blocks (discriminated union via the `type` field)
#
# Python has no built-in sealed-interface/union type like Java's
# `sealed interface` + pattern matching, or TS's `{type: "a"} | {type: "b"}`.
# The idiomatic equivalent is: one dataclass per variant, each with a
# `Literal["..."]` `type` field, combined into a `Union[...]` alias. Code that
# needs to branch on the variant does `if block.type == "text": ...` and type
# checkers (mypy/pyright) narrow the type for you, just like a Java
# `instanceof` check on a sealed interface.
# ---------------------------------------------------------------------------


@dataclass
class TextBlock:
    text: str
    type: Literal["text"] = "text"


@dataclass
class ThinkingBlock:
    """Claude extended-thinking content. `signature` is required by Anthropic
    to verify the thinking block hasn't been tampered with when it's played
    back in a later request."""

    thinking: str
    signature: str | None = None
    type: Literal["thinking"] = "thinking"


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict
    type: Literal["tool_use"] = "tool_use"


@dataclass
class ToolResultBlock:
    tool_use_id: str
    content: str
    is_error: bool = False
    type: Literal["tool_result"] = "tool_result"


@dataclass
class InterruptedBlock:
    """Synthetic marker inserted when a turn is cut off mid-stream or
    mid-tool-execution by a user interruption. Its presence tells the agent
    loop (and, via the provider adapters, the model itself) that the previous
    assistant turn ended abnormally -- not because the model was done.

    Without this marker, resuming would either (a) silently drop a dangling
    tool_use block with no tool_result, which both OpenAI and Anthropic
    reject as an invalid request, or (b) confuse the model into thinking its
    last turn completed normally.
    """

    reason: str = "user_interrupted"
    type: Literal["interrupted"] = "interrupted"


ContentBlock = Union[TextBlock, ThinkingBlock, ToolUseBlock, ToolResultBlock, InterruptedBlock]


@dataclass
class Message:
    role: Role
    content: list[ContentBlock]
    # Which provider/model produced this message, if role == "assistant".
    # Lets the UI show "Claude said..." vs "GPT-4 said..." and lets provider
    # adapters decide whether THIS message's thinking/cache blocks are
    # meaningful to them (a different provider's thinking blocks are just
    # opaque text to the next model).
    provider: str | None = None
    model: str | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: float = field(default_factory=time.time)


@dataclass
class Conversation:
    """In-memory, append-only-ish log of canonical messages for one session.

    Append-only is the default (mirrors how both providers expect history --
    you don't rewrite past turns). The one exception is interruption, which
    appends an InterruptedBlock to the *last* message rather than mutating
    earlier ones, preserving a clean audit trail of what actually happened.
    """

    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    messages: list[Message] = field(default_factory=list)

    def add(self, message: Message) -> None:
        self.messages.append(message)

    def last_message(self) -> Message | None:
        return self.messages[-1] if self.messages else None

    def mark_last_interrupted(self, reason: str = "user_interrupted") -> None:
        last = self.last_message()
        if last is not None and last.role == "assistant":
            last.content.append(InterruptedBlock(reason=reason))
