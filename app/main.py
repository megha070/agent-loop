"""
FastAPI app: serves the static chat UI and exposes a WebSocket per
conversation session.

Why WebSocket (not SSE / polling)?
  - Streaming needs server -> client push (token deltas).
  - Interruption needs client -> server push *while* a response is
    streaming. SSE is one-directional; with SSE we'd need a second channel
    (e.g. a POST to /interrupt) anyway. A single WebSocket gives us both
    directions on one connection, which also makes "multiplayer" (multiple
    clients on one session, see README) simpler: every connection on a
    session is just another reader/writer of the same duplex channel.

Session model
  - `SESSIONS: dict[str, AgentSession]` -- one canonical conversation per
    session id. `/ws/{session_id}` lets multiple browser tabs/users connect
    to the same session id and see the same conversation (the basic version
    of "multiplayer mode" -- see README for the fuller design).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .agent_loop import AgentSession, run_agent_loop
from .conversation import Message, TextBlock
from .providers.anthropic_provider import AnthropicProvider
from .providers.mock_provider import MockProvider
from .providers.openai_provider import OpenAIProvider

load_dotenv()

SYSTEM_PROMPT = (
    "You are a helpful coding agent with access to a sandboxed workspace "
    "directory via three tools: file_read, file_edit, and bash. Use them to "
    "accomplish the user's request. Explain what you're doing as you go."
)

PROVIDERS = {
    "openai": OpenAIProvider(),
    "anthropic": AnthropicProvider(),
    "mock": MockProvider(),
}

SESSIONS: dict[str, AgentSession] = {}
CONNECTIONS: dict[str, set[WebSocket]] = {}

app = FastAPI()

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


def _to_jsonable(obj):
    """Recursively convert dataclass-based events/blocks into plain dicts so
    they can go over the wire as JSON."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _to_jsonable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, list):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    return obj


async def _broadcast(session_id: str, payload: dict, exclude: WebSocket | None = None) -> None:
    dead = []
    for ws in CONNECTIONS.get(session_id, set()):
        if ws is exclude:
            continue
        try:
            await ws.send_json(payload)
        except Exception:  # noqa: BLE001
            dead.append(ws)
    for ws in dead:
        CONNECTIONS[session_id].discard(ws)


@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    await websocket.accept()
    session = SESSIONS.setdefault(session_id, AgentSession())
    CONNECTIONS.setdefault(session_id, set()).add(websocket)

    # New connections get the full history so far (so a second
    # tab/user joining mid-conversation sees everything that happened).
    await websocket.send_json(
        {
            "type": "history",
            "messages": _to_jsonable(session.conversation.messages),
        }
    )

    try:
        while True:
            raw = await websocket.receive_text()
            data = json.loads(raw)

            if data["type"] == "interrupt":
                interrupted = session.interrupt()
                await _broadcast(session_id, {"type": "interrupt_ack", "interrupted": interrupted})
                continue

            if data["type"] == "user_message":
                # If a loop is still running (user typed a new message instead
                # of waiting), interruption is implicit: stop the current loop
                # cleanly first, then start the new one on the now-valid
                # conversation state. This is the "interrupt mid-turn and send
                # a new message" requirement in its most common form.
                if session.current_task is not None and not session.current_task.done():
                    session.interrupt()
                    await _broadcast(session_id, {"type": "interrupt_ack", "interrupted": True})
                    try:
                        await session.current_task
                    except asyncio.CancelledError:
                        pass

                provider_name = data.get("provider", "anthropic")
                model = data["model"]
                provider = PROVIDERS[provider_name]

                user_msg = Message(role="user", content=[TextBlock(text=data["text"])])
                session.conversation.add(user_msg)
                await _broadcast(
                    session_id,
                    {"type": "user_message", "message": _to_jsonable(user_msg)},
                )

                async def drive_loop():
                    async for event in run_agent_loop(session, provider, model, SYSTEM_PROMPT):
                        await _broadcast(session_id, {"type": "agent_event", "event": _to_jsonable(event)})

                session.current_task = asyncio.create_task(drive_loop())

    except WebSocketDisconnect:
        CONNECTIONS.get(session_id, set()).discard(websocket)
