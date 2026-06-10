from __future__ import annotations

from .base import ToolDefinition, resolve_in_workspace

definition = ToolDefinition(
    name="file_edit",
    description=(
        "Create a new file or overwrite an existing file in the workspace "
        "with the given content. Creates parent directories if needed. "
        "Path is relative to the workspace root."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the file, relative to the workspace root.",
            },
            "content": {
                "type": "string",
                "description": "The full new content of the file.",
            },
        },
        "required": ["path", "content"],
    },
)


async def run(tool_input: dict) -> str:
    path = resolve_in_workspace(tool_input["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.exists()
    path.write_text(tool_input["content"])
    action = "Updated" if existed else "Created"
    return f"{action} {tool_input['path']} ({len(tool_input['content'])} bytes)"
