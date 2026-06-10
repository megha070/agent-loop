"""
Shared tool infrastructure.

Design decision: tools are sandboxed to a `workspace/` directory rather than
the whole filesystem. The assignment says tools "operate on the local
filesystem" but gives an LLM `bash` + arbitrary file write -- running that
against your real home directory is a real risk (a model can hallucinate a
destructive command). Scoping to one directory keeps the demo safe and
reproducible without changing the shape of the tools at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

WORKSPACE_ROOT = (Path(__file__).resolve().parent.parent.parent / "workspace").resolve()
WORKSPACE_ROOT.mkdir(exist_ok=True)


class PathEscapeError(Exception):
    pass


def resolve_in_workspace(relative_path: str) -> Path:
    """Resolve a user/model-supplied path against WORKSPACE_ROOT and refuse
    to leave it (blocks `../../etc/passwd`-style traversal)."""
    candidate = (WORKSPACE_ROOT / relative_path).resolve()
    if WORKSPACE_ROOT not in candidate.parents and candidate != WORKSPACE_ROOT:
        raise PathEscapeError(f"Path '{relative_path}' escapes the workspace sandbox")
    return candidate


@dataclass
class ToolDefinition:
    """Provider-agnostic tool schema. Each provider adapter converts this to
    its own wire format (OpenAI's `function` schema vs Anthropic's
    `input_schema`), which differ only cosmetically -- so we store the JSON
    Schema once here."""

    name: str
    description: str
    input_schema: dict


class Tool(Protocol):
    definition: ToolDefinition

    async def run(self, tool_input: dict) -> str:
        """Execute the tool and return a string result (or raise -- the
        agent loop catches exceptions and reports them back to the model as
        an error tool_result, so the model can react instead of the whole
        loop crashing)."""
        ...
