"""
demo6_gradio_app.py
============================================================
WHAT THIS DEMO TEACHES
------------------------------------------------------------
How to build a multi-tool AI UI with Gradio, an alternative to
Streamlit that's especially popular for quick ML/AI demos and
sharing models publicly (Hugging Face Spaces runs on Gradio).

GRADIO VS STREAMLIT
------------------------------------------------------------
Both let you build a web UI in pure Python. The main differences:
  - Gradio is built around "an input -> a function -> an output"
    and shines for demoing a single function/model quickly.
  - Gradio has `gr.Blocks` (used here) for custom multi-component
    layouts, and `gr.TabbedInterface` / `gr.Tab` for organizing
    multiple tools into tabs, as we do below.
  - Streamlit re-runs the whole script on every interaction;
    Gradio wires explicit event handlers (e.g. button.click(fn=...))
    to specific components instead.

CONCEPT DEMONSTRATED
------------------------------------------------------------
- gr.Blocks with gr.Tab to host 3 separate AI tools in one app
- A dropdown that changes the AI's "system prompt" persona
- Wiring Python functions to Gradio components via .click()

HOW TO RUN
------------------------------------------------------------
    python demo6_gradio_app.py

Then open the local URL Gradio prints (usually http://127.0.0.1:7860).

WHAT TO OBSERVE
------------------------------------------------------------
- Tab 1: chat with Groq, and note how switching the "Persona"
  dropdown changes the tone/style of answers.
- Tab 2: paste text, choose "summarise" / "translate" / "rewrite".
- Tab 3: paste a code snippet, get a plain-English explanation.
============================================================
"""

import os

import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
MODEL = "llama-3.3-70b-versatile"

# ------------------------------------------------------------
# Persona system prompts. Selecting a persona in the dropdown
# swaps out the `system` message sent to Groq, which is the
# standard way to control an LLM's tone/behaviour without
# changing the underlying model.
# ------------------------------------------------------------
PERSONAS = {
    "General Assistant": "You are a helpful, friendly general-purpose assistant.",
    "Sarcastic Friend": "You are a witty, sarcastic friend who still gives correct, useful answers.",
    "Formal Professor": "You are a formal university professor. Answer precisely and academically.",
    "Enthusiastic Coach": "You are an energetic, motivating life coach. Be upbeat and encouraging.",
}


def call_groq(system_prompt: str, user_prompt: str, temperature: float = 0.7, max_tokens: int = 1000) -> str:
    """Shared helper: one place that actually talks to Groq."""
    try:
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
    except Exception as exc:
        return f"⚠️ Error calling Groq API: {exc}"


# ============================================================
# TAB 1 - Chat with Groq (basic)
# ============================================================
def chat_fn(message: str, history: list, persona: str) -> str:
    """
    `history` is Gradio's running list of (user, assistant) turns
    for gr.ChatInterface. We flatten it into Groq's `messages` list
    so the conversation has memory, exactly like a real chat app.
    """
    print(f"[Tab1 Chat] persona={persona!r} message={message!r}")

    messages = [{"role": "system", "content": PERSONAS[persona]}]
    for turn in history:
        # Gradio's `history` items are [user_text, assistant_text] pairs.
        user_text, assistant_text = turn[0], turn[1]
        messages.append({"role": "user", "content": user_text})
        if assistant_text:
            messages.append({"role": "assistant", "content": assistant_text})
    messages.append({"role": "user", "content": message})

    try:
        completion = client.chat.completions.create(
            model=MODEL, messages=messages, temperature=0.7, max_tokens=1000
        )
        return completion.choices[0].message.content
    except Exception as exc:
        return f"⚠️ Error calling Groq API: {exc}"


# ============================================================
# TAB 2 - Text Transformer (summarise / translate / rewrite)
# ============================================================
def transform_text(text: str, operation: str, target_language: str) -> str:
    print(f"[Tab2 Transform] operation={operation!r}")

    if not text.strip():
        return "Please paste some text first."

    if operation == "Summarise":
        prompt = f"Summarise this text in 2-3 sentences:\n\n{text}"
    elif operation == "Translate":
        prompt = f"Translate this text into {target_language}. Only return the translation:\n\n{text}"
    else:  # Rewrite
        prompt = f"Rewrite this text to be clearer and more professional, keeping the same meaning:\n\n{text}"

    return call_groq(
        system_prompt="You are an expert writing assistant.",
        user_prompt=prompt,
        temperature=0.3,
    )


# ============================================================
# TAB 3 - Code Explainer
# ============================================================
def explain_code(code: str) -> str:
    print("[Tab3 CodeExplainer] explaining a code snippet")

    if not code.strip():
        return "Please paste some code first."

    prompt = (
        "Explain what the following code does in plain English, step by step. "
        "Mention any bugs or bad practices you notice.\n\n"
        f"```\n{code}\n```"
    )
    return call_groq(
        system_prompt="You are a senior software engineer who writes exceptionally clear explanations.",
        user_prompt=prompt,
        temperature=0.1,  # factual/code task -> low temperature
    )


# ============================================================
# Assemble the tabbed UI with gr.Blocks
# ============================================================
with gr.Blocks(title="Module 7 - Gradio Multi-Tool Demo") as demo:
    gr.Markdown("# 🧰 Module 7 — Gradio Multi-Tool AI Demo\nPowered by Groq (`llama-3.3-70b-versatile`)")

    with gr.Tab("💬 Chat"):
        persona_dropdown = gr.Dropdown(
            choices=list(PERSONAS.keys()),
            value="General Assistant",
            label="AI Persona (changes the system prompt)",
        )
        gr.ChatInterface(
            fn=chat_fn,
            additional_inputs=[persona_dropdown],
            type="tuples",
        )

    with gr.Tab("✍️ Text Transformer"):
        gr.Markdown("Paste text below, choose an operation, and click **Run**.")
        with gr.Row():
            with gr.Column():
                transform_input = gr.Textbox(lines=8, label="Input text")
                operation_radio = gr.Radio(
                    choices=["Summarise", "Translate", "Rewrite"],
                    value="Summarise",
                    label="Operation",
                )
                language_box = gr.Textbox(
                    value="French", label="Target language (only used for Translate)"
                )
                transform_btn = gr.Button("Run", variant="primary")
            with gr.Column():
                transform_output = gr.Textbox(lines=8, label="Result")

        transform_btn.click(
            fn=transform_text,
            inputs=[transform_input, operation_radio, language_box],
            outputs=transform_output,
        )

    with gr.Tab("🧑‍💻 Code Explainer"):
        gr.Markdown("Paste a code snippet and get a plain-English explanation.")
        with gr.Row():
            with gr.Column():
                code_input = gr.Code(label="Paste your code", language="python")
                explain_btn = gr.Button("Explain", variant="primary")
            with gr.Column():
                explain_output = gr.Textbox(lines=15, label="Explanation")

        explain_btn.click(fn=explain_code, inputs=code_input, outputs=explain_output)


if __name__ == "__main__":
    print("Starting Gradio app... a local URL will be printed below.")
    demo.launch()
