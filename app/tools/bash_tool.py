from __future__ import annotations

import asyncio

from .base import WORKSPACE_ROOT, ToolDefinition

definition = ToolDefinition(
    name="bash",
    description=(
        "Execute a shell command in the workspace directory and return its "
        "stdout and stderr. Has a 30 second timeout."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The shell command to run."}
        },
        "required": ["command"],
    },
)

TIMEOUT_SECONDS = 30
MAX_OUTPUT_CHARS = 10_000


async def run(tool_input: dict) -> str:
    command = tool_input["command"]
    proc = await asyncio.create_subprocess_shell(
        command,
        cwd=WORKSPACE_ROOT,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return f"Error: command timed out after {TIMEOUT_SECONDS}s"

    parts = []
    if stdout:
        parts.append(f"stdout:\n{stdout.decode(errors='replace')}")
    if stderr:
        parts.append(f"stderr:\n{stderr.decode(errors='replace')}")
    parts.append(f"exit code: {proc.returncode}")
    result = "\n".join(parts)
    if len(result) > MAX_OUTPUT_CHARS:
        result = result[:MAX_OUTPUT_CHARS] + "\n...[truncated]"
    return result
