from __future__ import annotations

from typing import Awaitable, Callable

from . import bash_tool, file_edit, file_read
from .base import ToolDefinition

RunFn = Callable[[dict], Awaitable[str]]

# Plain dict registry -- simplest thing that works for 3 fixed tools.
# (Java instinct might reach for a "ToolFactory"/DI container; with three
# statically-known tools that's premature -- a dict is the equivalent of a
# Java `Map<String, BiFunction<...>>` and is trivial to extend.)
_TOOLS: dict[str, tuple[ToolDefinition, RunFn]] = {
    file_read.definition.name: (file_read.definition, file_read.run),
    file_edit.definition.name: (file_edit.definition, file_edit.run),
    bash_tool.definition.name: (bash_tool.definition, bash_tool.run),
}


def all_definitions() -> list[ToolDefinition]:
    return [d for d, _ in _TOOLS.values()]


async def execute(name: str, tool_input: dict) -> str:
    if name not in _TOOLS:
        return f"Error: unknown tool '{name}'"
    _, run_fn = _TOOLS[name]
    try:
        return await run_fn(tool_input)
    except Exception as exc:  # noqa: BLE001 - reported back to the model, not raised
        return f"Error: {exc}"
