"""
demo4_streaming.py
============================================================
WHAT THIS DEMO TEACHES
------------------------------------------------------------
How to stream LLM tokens to a client in real time using
Server-Sent Events (SSE), instead of making the user wait for
the ENTIRE response to be generated before seeing anything.

WHY STREAMING MATTERS FOR UX
------------------------------------------------------------
LLMs generate text one token at a time internally. A "normal"
(non-streaming) API call waits for ALL tokens to be generated
server-side, THEN sends the complete answer back in one shot.
For a long answer that can mean 5-10+ seconds of a blank
loading spinner - which feels slow and unresponsive.

Streaming sends each token to the client THE MOMENT it's
generated. The user starts reading the answer within a few
hundred milliseconds, even though the full answer takes just as
long to finish generating. This is exactly how ChatGPT, Claude,
and Groq's own playground render responses - and it is one of
the single biggest perceived-performance wins in AI UX.

WHAT IS SSE (Server-Sent Events)?
------------------------------------------------------------
SSE is a simple, one-way (server -> client) streaming protocol
built on top of plain HTTP. The server keeps the HTTP connection
open and sends small text chunks formatted like this:

    data: hello\n\n
    data: world\n\n
    data: [DONE]\n\n

Each "event" is a line starting with `data:` followed by the
payload, terminated by a BLANK line (\n\n). The client reads
the stream chunk by chunk and reacts to each `data:` line as it
arrives. SSE is simpler than WebSockets (HTTP-only, no special
handshake) and is perfect for one-directional token streaming.

HOW TO RUN
------------------------------------------------------------
Terminal 1 - start the server:
    python demo4_streaming.py

Terminal 2 - run the included streaming client:
    python demo4_streaming.py client "Explain quantum computing simply"

WHAT TO OBSERVE
------------------------------------------------------------
- In Terminal 2, tokens print one-by-one, left to right, AS THEY
  ARRIVE from the server - not all at once at the end.
- In Terminal 1's logs, you'll see Groq chunks being received and
  immediately forwarded, one at a time.
============================================================
"""

import os
import sys

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
MODEL = "llama-3.3-70b-versatile"

app = FastAPI(
    title="Module 7 - Demo 4: Streaming via SSE",
    description="Teaching demo: real-time token streaming from Groq using Server-Sent Events.",
    version="1.0.0",
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


def sse_format(data: str) -> str:
    """
    Wrap a chunk of text in the SSE wire format: `data: <text>\\n\\n`.
    The DOUBLE newline is what tells the client "this event is complete".
    We also escape newlines inside the payload so a multi-line token
    chunk can't accidentally be interpreted as multiple SSE events.
    """
    safe_data = data.replace("\n", "\\n")
    return f"data: {safe_data}\n\n"


def groq_token_generator(question: str):
    """
    A plain (sync) generator function. Each `yield` produces one
    SSE-formatted chunk that FastAPI's StreamingResponse will send
    to the client immediately, without waiting for the generator
    to finish.
    """
    print(f"[stream] starting stream for question: {question!r}")

    # KEY LINE: stream=True tells Groq to send back a series of small
    # "chunks" (deltas) as they're generated, instead of one big blob.
    stream = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": question}],
        temperature=0.7,
        max_tokens=1000,
        stream=True,
    )

    token_count = 0
    for chunk in stream:
        # Each chunk may or may not contain new text - some chunks
        # only carry metadata (e.g. the final chunk with finish_reason).
        delta = chunk.choices[0].delta.content
        if delta:
            token_count += 1
            print(delta, end="", flush=True)  # server-side live preview too
            yield sse_format(delta)

    print(f"\n[stream] done. streamed ~{token_count} chunks.")
    # A conventional sentinel so the client knows the stream is over.
    yield sse_format("[DONE]")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/stream")
def stream_ask(question: str):
    """
    GET /stream?question=... -> text/event-stream response.

    We use a query parameter (not a POST body) here because SSE is
    most commonly consumed via a plain GET (e.g. the browser's native
    EventSource API only supports GET requests).
    """
    return StreamingResponse(
        groq_token_generator(question),
        media_type="text/event-stream",
        headers={
            # Prevent proxies/browsers from buffering the stream,
            # which would defeat the whole purpose of streaming.
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ------------------------------------------------------------
# A minimal `requests`-based SSE client, bundled in this same
# file for convenience. Run it with:
#     python demo4_streaming.py client "your question here"
# (requires the server, above, to already be running)
# ------------------------------------------------------------
def run_client(question: str, url: str = "http://127.0.0.1:8003/stream"):
    import requests

    print(f"Connecting to {url} ...")
    print(f"Question: {question}\n")
    print("Streamed answer:\n" + "-" * 60)

    # stream=True keeps the HTTP connection open and lets us read
    # the response incrementally instead of buffering it all in memory.
    with requests.get(url, params={"question": question}, stream=True) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue  # skip the blank "event separator" lines
            if raw_line.startswith("data: "):
                payload = raw_line[len("data: "):].replace("\\n", "\n")
                if payload == "[DONE]":
                    break
                print(payload, end="", flush=True)

    print("\n" + "-" * 60)
    print("Stream complete.")


if __name__ == "__main__":
    # This file plays TWO roles depending on how you invoke it:
    #   `python demo4_streaming.py`              -> runs the SSE server
    #   `python demo4_streaming.py client "..."`  -> runs the demo client
    if len(sys.argv) > 1 and sys.argv[1] == "client":
        question = " ".join(sys.argv[2:]) or "Tell me a short fun fact about space."
        run_client(question)
    else:
        print("Starting demo4_streaming on http://127.0.0.1:8003")
        print('Try the client in another terminal: python demo4_streaming.py client "your question"')
        uvicorn.run("demo4_streaming:app", host="127.0.0.1", port=8003, reload=True)
