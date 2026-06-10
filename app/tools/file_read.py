from __future__ import annotations

from .base import ToolDefinition, resolve_in_workspace

definition = ToolDefinition(
    name="file_read",
    description=(
        "Read the contents of a file in the workspace. Path is relative to "
        "the workspace root."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the file, relative to the workspace root.",
            }
        },
        "required": ["path"],
    },
)


async def run(tool_input: dict) -> str:
    path = resolve_in_workspace(tool_input["path"])
    if not path.exists():
        return f"Error: file not found: {tool_input['path']}"
    if path.is_dir():
        entries = sorted(p.name + ("/" if p.is_dir() else "") for p in path.iterdir())
        return f"'{tool_input['path']}' is a directory. Contents:\n" + "\n".join(entries)
    return path.read_text(errors="replace")
