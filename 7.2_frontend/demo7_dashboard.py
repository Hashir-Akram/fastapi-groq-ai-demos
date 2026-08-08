"""
demo7_dashboard.py
============================================================
WHAT THIS DEMO TEACHES
------------------------------------------------------------
How to build a live analytics dashboard for an AI application
using Streamlit - the kind of internal tool a team would use to
monitor usage, latency, and popular topics for an LLM feature.

CONCEPT DEMONSTRATED
------------------------------------------------------------
- Using st.session_state as a lightweight in-memory "database"
  for demo/prototyping purposes (no real DB required)
- st.bar_chart / st.line_chart for quick, zero-config charts
- A live, growing query log table (st.dataframe)
- Auto-refresh pattern using time.sleep + st.rerun

WHY NO REAL DATABASE?
------------------------------------------------------------
In production you'd persist metrics to a real database or
time-series store (Postgres, ClickHouse, Prometheus...). For
THIS teaching demo we keep everything in `st.session_state` so
you can run it with zero setup. The moment you refresh the
browser tab, the "database" resets - that's expected here.

HOW TO RUN
------------------------------------------------------------
    streamlit run demo7_dashboard.py

WHAT TO OBSERVE
------------------------------------------------------------
- Type questions into the "Simulate a query" box (or click
  "Simulate random query" a few times) and watch:
    -> the query log table grow
    -> the bar chart of "queries by topic" update
    -> the line chart of "response time per query" update
- Toggle "Auto-refresh every 30s" and watch the page automatically
  re-run itself (useful for a wall-mounted monitoring screen).
============================================================
"""

import os
import random
import time
from datetime import datetime

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = "llama-3.3-70b-versatile"

st.set_page_config(page_title="Module 7 - AI Usage Dashboard", page_icon="📊", layout="wide")


@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
    )


client = get_client()

# ------------------------------------------------------------
# In-memory "database": a list of query-log rows kept in
# session_state so it survives Streamlit's constant re-runs.
# ------------------------------------------------------------
if "query_log" not in st.session_state:
    st.session_state.query_log = []  # list[dict]: timestamp, topic, question, response_time, tokens

TOPICS = ["Coding", "Data Science", "Business", "General Knowledge", "Writing", "Math"]

SAMPLE_QUESTIONS = {
    "Coding": "How do I reverse a linked list in Python?",
    "Data Science": "What's the difference between precision and recall?",
    "Business": "How do I write a good elevator pitch?",
    "General Knowledge": "Why is the sky blue?",
    "Writing": "Give me 3 tips for writing a compelling opening paragraph.",
    "Math": "Explain the Pythagorean theorem simply.",
}


def classify_topic(question: str) -> str:
    """
    Extremely simple keyword-based "classifier" just for demo
    purposes, so we don't need an extra LLM call to categorise
    every query. A real system might use embeddings + similarity,
    or ask the LLM itself to classify.
    """
    q = question.lower()
    if any(k in q for k in ["code", "python", "function", "bug", "program"]):
        return "Coding"
    if any(k in q for k in ["data", "model", "precision", "recall", "ml"]):
        return "Data Science"
    if any(k in q for k in ["business", "pitch", "market", "strategy"]):
        return "Business"
    if any(k in q for k in ["write", "essay", "paragraph", "story"]):
        return "Writing"
    if any(k in q for k in ["math", "equation", "theorem", "calculate"]):
        return "Math"
    return "General Knowledge"


def run_query(question: str):
    """Send one question to Groq and log timing + topic metadata."""
    start = time.perf_counter()
    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": question}],
            temperature=0.7,
            max_tokens=300,
        )
        tokens = completion.usage.total_tokens if completion.usage else 0
        answer = completion.choices[0].message.content
    except Exception as exc:
        answer = f"Error: {exc}"
        tokens = 0

    elapsed = round(time.perf_counter() - start, 2)

    st.session_state.query_log.append(
        {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "topic": classify_topic(question),
            "question": question,
            "response_time_s": elapsed,
            "tokens": tokens,
        }
    )
    return answer, elapsed


# ------------------------------------------------------------
# Header + controls
# ------------------------------------------------------------
st.title("📊 AI Usage Dashboard")
st.caption("A live look at query volume, latency, and topics for our Groq-powered assistant.")

col_a, col_b, col_c = st.columns([2, 1, 1])
with col_a:
    manual_question = st.text_input("Simulate a query", placeholder="Type a question and press Enter...")
    if manual_question:
        with st.spinner("Calling Groq..."):
            run_query(manual_question)
        st.rerun()
with col_b:
    if st.button("🎲 Simulate random query"):
        topic = random.choice(TOPICS)
        with st.spinner("Calling Groq..."):
            run_query(SAMPLE_QUESTIONS[topic])
        st.rerun()
with col_c:
    auto_refresh = st.toggle("Auto-refresh every 30s", value=False)

st.divider()

# ------------------------------------------------------------
# Metrics row
# ------------------------------------------------------------
log = st.session_state.query_log
total_queries = len(log)
avg_response_time = round(sum(r["response_time_s"] for r in log) / total_queries, 2) if total_queries else 0.0
total_tokens = sum(r["tokens"] for r in log)

m1, m2, m3 = st.columns(3)
m1.metric("Total queries", total_queries)
m2.metric("Avg response time (s)", avg_response_time)
m3.metric("Total tokens used", total_tokens)

# ------------------------------------------------------------
# Charts
# ------------------------------------------------------------
if total_queries:
    df = pd.DataFrame(log)

    st.subheader("Queries by topic")
    topic_counts = df["topic"].value_counts()
    st.bar_chart(topic_counts)

    st.subheader("Response time per query (seconds)")
    st.line_chart(df["response_time_s"])

    st.subheader("Live query log")
    st.dataframe(df[::-1], use_container_width=True)  # most recent first
else:
    st.info("No queries yet. Click 'Simulate random query' above to generate some data.")

# ------------------------------------------------------------
# Auto-refresh: sleep, then force Streamlit to re-run the script.
# This is a simple (if slightly crude) way to build a
# "live monitoring screen" style dashboard with pure Streamlit.
# Use sparingly - each refresh re-executes the whole script.
# ------------------------------------------------------------
if auto_refresh:
    st.caption("⏳ Auto-refreshing in 30 seconds...")
    time.sleep(30)
    st.rerun()
