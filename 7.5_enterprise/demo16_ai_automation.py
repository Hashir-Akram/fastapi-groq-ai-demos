"""
demo16_ai_automation.py
============================================================
WHAT THIS DEMO TEACHES
------------------------------------------------------------
How to chain multiple LLM calls into a MULTI-STEP AUTOMATION
PIPELINE, where each step's output becomes the next step's
input - a pattern used constantly in real AI products (also
often called an "LLM chain" or a simple form of agentic workflow).

WHY CHAIN MULTIPLE SMALL LLM CALLS INSTEAD OF ONE BIG PROMPT?
------------------------------------------------------------
You COULD try to cram "extract topics AND analyse sentiment AND
write a report" into one giant prompt. In practice, breaking it
into separate steps is more reliable because:
  - each step has ONE clear job -> more focused, higher-quality
    output (same principle as demo15's separate tools)
  - you can INSPECT and validate intermediate results (did the
    extraction step actually find real topics?)
  - you can swap/improve one step without touching the others
  - failures are isolated: if step 2 fails, you know exactly
    which step to retry, instead of debugging one giant prompt

PIPELINE FOR THIS DEMO: "Market Research Automation"
------------------------------------------------------------
    Input: a pasted article/text
      -> Step 1 (Extract):  pull out the key topics/entities
      -> Step 2 (Analyse):  sentiment + key claims about those topics
      -> Step 3 (Generate): a structured report combining both
    Output: downloadable structured report (.txt)

CONCEPT DEMONSTRATED
------------------------------------------------------------
- Sequential LLM calls where step N's output feeds into step N+1
- st.status(...) to show live progress through each pipeline stage
- st.progress(...) as an overall completion bar across all steps
- Expanders to let the user inspect each step's raw intermediate output
- Final downloadable report

HOW TO RUN
------------------------------------------------------------
    streamlit run demo16_ai_automation.py

WHAT TO OBSERVE
------------------------------------------------------------
- Paste in a paragraph or two of text (a news snippet, product
  description, etc.) and click "Run Pipeline".
- Watch the progress bar advance step by step (33% -> 66% -> 100%)
  and the st.status block update its label as each stage completes.
- Expand "Step 1 output", "Step 2 output" to see the RAW
  intermediate results the final report was built from.
- Download the final structured report as a .txt file.
============================================================
"""

import os
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = "llama-3.3-70b-versatile"

st.set_page_config(page_title="Module 7 - AI Automation Pipeline", page_icon="⚙️", layout="wide")


@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
    )


client = get_client()


def call_groq(system_prompt: str, user_prompt: str, temperature: float = 0.3, max_tokens: int = 800) -> str:
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return completion.choices[0].message.content


# ============================================================
# The 3 pipeline steps, each a small, focused function.
# ============================================================
def step1_extract_topics(article_text: str) -> str:
    """Step 1: pull out key topics/entities mentioned in the article."""
    return call_groq(
        system_prompt=(
            "You extract key topics and named entities (people, companies, products, "
            "technologies) from text. Return a short bullet list, nothing else."
        ),
        user_prompt=f"Extract the key topics and entities from this text:\n\n{article_text}",
        temperature=0.1,
    )


def step2_analyse(article_text: str, topics: str) -> str:
    """Step 2: analyse sentiment + key claims, informed by step 1's topics."""
    return call_groq(
        system_prompt=(
            "You are a market research analyst. Given an article and a list of its key "
            "topics, analyse: (1) overall sentiment (positive/negative/neutral, with why), "
            "(2) the key claims made about each topic. Be concise and structured."
        ),
        user_prompt=(
            f"Key topics identified:\n{topics}\n\n"
            f"Original article:\n{article_text}\n\n"
            "Provide your sentiment + key-claims analysis now."
        ),
        temperature=0.3,
    )


def step3_generate_report(topics: str, analysis: str) -> str:
    """Step 3: combine everything into a final structured report."""
    return call_groq(
        system_prompt=(
            "You are a market research report writer. Combine the provided topics and "
            "analysis into a clean, structured report with these headings: "
            "'# Market Research Report', '## Key Topics', '## Sentiment Analysis', "
            "'## Key Claims', '## Summary & Recommendation'."
        ),
        user_prompt=f"Topics:\n{topics}\n\nAnalysis:\n{analysis}\n\nWrite the final report now.",
        temperature=0.4,
        max_tokens=1200,
    )


# ============================================================
# UI
# ============================================================
st.title("⚙️ AI Automation Pipeline — Market Research")
st.caption("Input → Extract → Analyse → Generate → Structured Report")

article_text = st.text_area(
    "Paste an article, product description, or any block of text to analyse",
    height=220,
    placeholder="Paste text here...",
)

if st.button("▶️ Run Pipeline", type="primary"):
    if not article_text.strip():
        st.warning("Please paste some text first.")
    else:
        progress_bar = st.progress(0, text="Starting pipeline...")

        with st.status("Running AI automation pipeline...", expanded=True) as status:
            # --- Step 1 ---
            st.write("🔎 Step 1/3: Extracting key topics...")
            try:
                topics = step1_extract_topics(article_text)
            except Exception as exc:
                status.update(label="Pipeline failed at Step 1", state="error")
                st.error(f"Step 1 failed: {exc}")
                st.stop()
            progress_bar.progress(33, text="Step 1 complete: topics extracted")
            with st.expander("📋 Step 1 output (raw)"):
                st.markdown(topics)

            # --- Step 2 ---
            st.write("📊 Step 2/3: Analysing sentiment and key claims...")
            try:
                analysis = step2_analyse(article_text, topics)
            except Exception as exc:
                status.update(label="Pipeline failed at Step 2", state="error")
                st.error(f"Step 2 failed: {exc}")
                st.stop()
            progress_bar.progress(66, text="Step 2 complete: analysis done")
            with st.expander("📋 Step 2 output (raw)"):
                st.markdown(analysis)

            # --- Step 3 ---
            st.write("📝 Step 3/3: Generating final structured report...")
            try:
                report = step3_generate_report(topics, analysis)
            except Exception as exc:
                status.update(label="Pipeline failed at Step 3", state="error")
                st.error(f"Step 3 failed: {exc}")
                st.stop()
            progress_bar.progress(100, text="Pipeline complete!")

            status.update(label="✅ Pipeline complete!", state="complete", expanded=False)

        st.divider()
        st.subheader("📄 Final Report")
        st.markdown(report)

        st.download_button(
            "⬇️ Download report as .txt",
            data=report,
            file_name=f"market_research_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
        )
