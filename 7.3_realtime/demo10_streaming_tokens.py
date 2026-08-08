"""
demo10_streaming_tokens.py
============================================================
WHAT THIS DEMO TEACHES
------------------------------------------------------------
A standalone, no-server-needed demonstration of token streaming
straight in the terminal, with a "typewriter" visual effect, plus
a hard, side-by-side timing comparison of `stream=True` vs
`stream=False` so the perceived-speed difference is undeniable.

WHY THIS MATTERS
------------------------------------------------------------
demo4 and demo8 showed streaming over a network (SSE / WebSocket).
This demo strips away the networking layer entirely so you can
focus purely on what's happening AT THE GROQ CLIENT LEVEL: the
`stream=True` parameter changes `chat.completions.create(...)`
from returning one big object to returning an ITERATOR of small
chunks you loop over.

CONCEPT DEMONSTRATED
------------------------------------------------------------
- `stream=False` (default): one blocking call, one full answer,
  measured as a single "time to full response".
- `stream=True`: an iterator of chunks; we measure "time to FIRST
  token" (what the user perceives as latency) separately from
  "time to LAST token" (total generation time) - these are very
  different numbers, and that gap is the entire point of streaming.
- Tokens-per-second throughput calculation.

HOW TO RUN
------------------------------------------------------------
    python demo10_streaming_tokens.py

No server, no client, no browser - just run it directly.

WHAT TO OBSERVE
------------------------------------------------------------
- In the non-streaming section, NOTHING prints until the entire
  answer is ready - then it all appears at once.
- In the streaming section, text appears word-by-word/character-
  by-character with a small delay, like a typewriter.
- The final comparison table shows "time to first byte" is dramatically
  lower for streaming, even though "total time" is roughly the same
  for both. That gap IS the UX win.
============================================================
"""

import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
MODEL = "llama-3.3-70b-versatile"

QUESTION = "Explain what a neural network is, in 4-5 sentences, for a complete beginner."

# Small delay between printed characters purely for visual effect -
# real streaming doesn't need this, Groq is fast enough on its own!
TYPEWRITER_DELAY_SECONDS = 0.01


def run_non_streaming() -> dict:
    """Classic blocking call: wait for the FULL answer, then print it."""
    print("\n" + "=" * 60)
    print("1) NON-STREAMING (stream=False)")
    print("=" * 60)
    print("Waiting for the FULL response before printing anything...\n")

    start = time.perf_counter()
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": QUESTION}],
        temperature=0.7,
        max_tokens=300,
        stream=False,
    )
    total_time = time.perf_counter() - start

    answer = completion.choices[0].message.content
    print(answer)

    tokens = completion.usage.completion_tokens if completion.usage else len(answer.split())
    return {
        "mode": "non-streaming",
        "time_to_first_token": total_time,  # identical to total time - nothing arrives early
        "total_time": total_time,
        "tokens": tokens,
    }


def run_streaming() -> dict:
    """Streaming call with a typewriter effect, timing first vs last token."""
    print("\n" + "=" * 60)
    print("2) STREAMING (stream=True) - typewriter effect")
    print("=" * 60)
    print()

    start = time.perf_counter()
    time_to_first_token = None
    token_count = 0

    stream = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": QUESTION}],
        temperature=0.7,
        max_tokens=300,
        stream=True,
    )

    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            if time_to_first_token is None:
                time_to_first_token = time.perf_counter() - start
            token_count += 1
            for ch in delta:
                print(ch, end="", flush=True)
                time.sleep(TYPEWRITER_DELAY_SECONDS)  # purely cosmetic typewriter effect

    total_time = time.perf_counter() - start
    print()

    return {
        "mode": "streaming",
        "time_to_first_token": time_to_first_token or total_time,
        "total_time": total_time,
        "tokens": token_count,
    }


def print_comparison(non_stream_result: dict, stream_result: dict):
    print("\n" + "=" * 60)
    print("COMPARISON")
    print("=" * 60)
    print(f"{'Metric':<30}{'Non-streaming':<18}{'Streaming':<18}")
    print("-" * 66)
    print(
        f"{'Time to FIRST token (s)':<30}"
        f"{non_stream_result['time_to_first_token']:<18.2f}"
        f"{stream_result['time_to_first_token']:<18.2f}"
    )
    print(
        f"{'Total time (s)':<30}"
        f"{non_stream_result['total_time']:<18.2f}"
        f"{stream_result['total_time']:<18.2f}"
    )

    if stream_result["total_time"] > 0:
        tps = stream_result["tokens"] / stream_result["total_time"]
        print(f"\nStreaming throughput: ~{tps:.1f} tokens/second")

    speedup = non_stream_result["time_to_first_token"] / max(stream_result["time_to_first_token"], 0.001)
    print(
        f"\nPerceived latency improvement: the user sees the FIRST word "
        f"~{speedup:.1f}x faster with streaming, even though the total "
        f"generation time is roughly the same."
    )


if __name__ == "__main__":
    print("Module 7 - Demo 10: Streaming vs Non-Streaming Tokens")
    print(f"Question: {QUESTION}")

    non_stream_result = run_non_streaming()
    stream_result = run_streaming()
    print_comparison(non_stream_result, stream_result)
