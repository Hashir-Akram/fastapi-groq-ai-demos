"""
demo8_websocket_server.py
============================================================
WHAT THIS DEMO TEACHES
------------------------------------------------------------
How to build a real-time, bidirectional AI chat server using
native FastAPI WebSockets, and how to stream LLM tokens back
over that same persistent connection.

WEBSOCKETS VS SSE VS REST - WHEN TO USE WHAT
------------------------------------------------------------
- REST (demo1):        request -> response, then connection closes.
                        Simple, cacheable, one-shot.
- SSE (demo4):          ONE persistent connection, server -> client
                        only. Great for one-directional token streaming.
- WebSockets (this file): ONE persistent connection, FULLY
                        bidirectional (client <-> server, either side
                        can send anytime). Best for chat apps, live
                        collaboration, or anything needing the CLIENT
                        to keep sending messages on the same connection
                        without re-opening a new HTTP request each time.

CONCEPT DEMONSTRATED
------------------------------------------------------------
- A FastAPI `@app.websocket("/ws")` endpoint
- A ConnectionManager class to track multiple simultaneous clients
- Streaming Groq tokens back over the WebSocket as they're generated
- Graceful handling of client disconnects

HOW TO RUN
------------------------------------------------------------
    python demo8_websocket_server.py

Then, in a SEPARATE terminal, run the matching client:
    python ../7.3_realtime/demo9_websocket_client.py
(see demo9_websocket_client.py for full instructions)

You can also test manually with any WebSocket client (e.g. a
browser console, Postman, or `websocat`) by connecting to:
    ws://127.0.0.1:8004/ws

WHAT TO OBSERVE
------------------------------------------------------------
- On connect, the server immediately sends a welcome message.
- Sending a text message causes the server to stream the Groq
  answer back as a series of small WebSocket messages (tokens),
  followed by a final "[DONE]" marker.
- Open multiple client connections at once (run demo9 in 2+
  terminals) -> the server logs show it tracking multiple
  simultaneous connections via ConnectionManager.
============================================================
"""

import os
from typing import List

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
MODEL = "llama-3.3-70b-versatile"

app = FastAPI(
    title="Module 7 - Demo 8: WebSocket Server",
    description="Teaching demo: real-time bidirectional AI chat over native FastAPI WebSockets.",
    version="1.0.0",
)


class ConnectionManager:
    """
    Tracks every currently-open WebSocket connection so the server
    could, if needed, broadcast to all of them or manage per-client
    state. This is the standard pattern for any FastAPI app that
    needs to support MULTIPLE simultaneous WebSocket clients (e.g.
    a chat room, live dashboard, or multiplayer feature).
    """

    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        # `accept()` completes the WebSocket handshake. Nothing can
        # be sent/received on this connection until this is called.
        await websocket.accept()
        self.active_connections.append(websocket)
        print(f"[ws] client connected. total active connections: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        print(f"[ws] client disconnected. total active connections: {len(self.active_connections)}")

    async def broadcast(self, message: str):
        """Send a message to EVERY currently connected client."""
        for connection in self.active_connections:
            await connection.send_text(message)


manager = ConnectionManager()


@app.get("/health")
def health():
    return {"status": "ok", "active_connections": len(manager.active_connections)}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    The core WebSocket route. Unlike REST endpoints, this function
    runs for the ENTIRE lifetime of the connection - it only exits
    when the client disconnects or an error occurs.
    """
    await manager.connect(websocket)

    # Send a one-time welcome message right after connecting.
    await websocket.send_text("👋 Connected to Module 7 AI WebSocket server. Send me a message!")

    try:
        # This loop keeps the connection alive, waiting for the
        # NEXT message from the client each time around.
        while True:
            user_message = await websocket.receive_text()
            print(f"[ws] received: {user_message!r}")

            if not user_message.strip():
                await websocket.send_text("⚠️ Empty message ignored.")
                continue

            # Stream the Groq response back token-by-token over the
            # SAME WebSocket connection - no new connection needed
            # per message, unlike plain HTTP.
            stream = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": user_message}],
                temperature=0.7,
                max_tokens=500,
                stream=True,
            )

            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    await websocket.send_text(delta)

            # A sentinel so the client knows this particular answer
            # is complete (the connection itself stays open for more
            # messages).
            await websocket.send_text("[DONE]")
            print("[ws] finished streaming response, connection stays open")

    except WebSocketDisconnect:
        # This is the NORMAL way a WebSocket session ends (client
        # closed the tab, lost network, etc). Not an error condition.
        manager.disconnect(websocket)
    except Exception as exc:
        print(f"[ws] unexpected error: {exc}")
        manager.disconnect(websocket)


if __name__ == "__main__":
    print("Starting demo8_websocket_server on ws://127.0.0.1:8004/ws")
    print("Run demo9_websocket_client.py in another terminal to connect.")
    uvicorn.run("demo8_websocket_server:app", host="127.0.0.1", port=8004, reload=True)
