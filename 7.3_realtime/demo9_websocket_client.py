"""
demo9_websocket_client.py
============================================================
WHAT THIS DEMO TEACHES
------------------------------------------------------------
How to write a pure Python WebSocket CLIENT using the
`websockets` library, and how to consume a token stream that
arrives message-by-message over a persistent connection.

⚠️ THIS FILE REQUIRES demo8_websocket_server.py TO ALREADY BE
RUNNING. This is the ONE intentional cross-file dependency in
Module 7 (all other demos are fully standalone).

CONCEPT DEMONSTRATED
------------------------------------------------------------
- Opening a WebSocket connection with `websockets.connect(...)`
- Sending a text message with `await ws.send(...)`
- Receiving a stream of messages with `async for msg in ws`
- Detecting a custom "[DONE]" sentinel to know when one AI
  response has finished (while the connection stays open for
  the next message).

HOW TO RUN
------------------------------------------------------------
Terminal 1:
    python demo8_websocket_server.py

Terminal 2:
    python demo9_websocket_client.py

The client will connect, print the server's welcome message,
then send a couple of demo questions and print the streamed
tokens live as they arrive - then drop into an interactive
prompt so you can keep chatting.

WHAT TO OBSERVE
------------------------------------------------------------
- The welcome message appears the INSTANT the connection opens
  (before you've sent anything).
- Tokens print one at a time, left to right, as the server
  streams them - not all at once.
- The connection stays open across MULTIPLE questions - notice
  we don't reconnect between messages, unlike a plain REST call.
============================================================
"""

import asyncio

import websockets

SERVER_URL = "ws://127.0.0.1:8004/ws"

# A couple of scripted demo questions sent automatically before
# handing control to the user, so the effect is visible immediately.
DEMO_QUESTIONS = [
    "What is a WebSocket in one sentence?",
    "Now give me a haiku about real-time streaming.",
]


async def chat_loop():
    print(f"Connecting to {SERVER_URL} ...")

    try:
        async with websockets.connect(SERVER_URL) as ws:
            # The server sends a welcome message the moment we connect.
            welcome = await ws.recv()
            print(f"\n[server] {welcome}\n")

            # --- Scripted demo questions first ---
            for question in DEMO_QUESTIONS:
                await send_and_stream(ws, question)

            # --- Then hand off to an interactive prompt ---
            print("\nYou can now chat freely. Type 'quit' to exit.\n")
            while True:
                user_input = input("You: ").strip()
                if user_input.lower() in {"quit", "exit"}:
                    print("Closing connection.")
                    break
                if not user_input:
                    continue
                await send_and_stream(ws, user_input)

    except ConnectionRefusedError:
        print(
            "\n❌ Could not connect to the WebSocket server.\n"
            "   Make sure demo8_websocket_server.py is running first:\n"
            "       python demo8_websocket_server.py\n"
        )


async def send_and_stream(ws, message: str):
    """Send one message, then print streamed tokens until [DONE]."""
    print(f"\nYou: {message}")
    await ws.send(message)

    print("AI: ", end="", flush=True)
    async for chunk in ws:
        if chunk == "[DONE]":
            break
        print(chunk, end="", flush=True)
    print()  # newline after the full streamed answer


if __name__ == "__main__":
    asyncio.run(chat_loop())
