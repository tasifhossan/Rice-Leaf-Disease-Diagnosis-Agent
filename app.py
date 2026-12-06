"""Gradio web UI for the Rice Leaf Disease Diagnosis Agent."""

from pathlib import Path
from typing import Any, Optional

import gradio as gr

from agent import run_agent


def _format_trace_markdown(trace: list[dict[str, Any]]) -> str:
    """Format tool call trace into a readable summary with confidence and decision."""
    if not trace:
        return "_No tool calls recorded yet._"

    lines: list[str] = []
    for item in trace:
        if item.get("tool") == "classify_leaf" and isinstance(item.get("result"), dict):
            res = item["result"]
            if "confidence" in res and "decision" in res:
                conf_pct = f"{res['confidence'] * 100:.1f}%"
                lines.append(
                    f"**Classifier:** `{res.get('label', 'N/A')}` | "
                    f"**Confidence:** `{conf_pct}` | "
                    f"**Decision:** `{res['decision']}`"
                )
                lines.append("")
                break

    for idx, item in enumerate(trace, start=1):
        tool = item.get("tool", "unknown")
        args = item.get("args", {})
        elapsed = item.get("elapsed_ms", 0)
        result = item.get("result", {})

        if isinstance(result, dict):
            if "error" in result:
                summary = f"error: {result['error']}"
            elif tool == "classify_leaf":
                summary = f"label={result.get('label')}, confidence={result.get('confidence')}, decision={result.get('decision')}"
            elif tool == "get_treatment":
                summary = f"disease={result.get('disease')} (symptoms, cause, treatment, prevention)"
            elif tool == "get_weather":
                days = len(result.get("forecast_3day", []))
                summary = f"city={result.get('city')}, {days}-day forecast"
            else:
                summary = str(result)[:120]
        else:
            summary = str(result)[:120]

        lines.append(f"{idx}. **`{tool}`** (`{elapsed} ms`)")
        lines.append(f"   - Args: `{args}`")
        lines.append(f"   - Result: {summary}")

    return "\n".join(lines)


def handle_submit(
    user_text: str,
    image_path: Optional[str],
    city: str,
    chat_history: list[dict[str, str]],
    agent_history: list[Any],
    current_image: Optional[str],
    latest_trace: list[dict[str, Any]],
):
    """Handle user message/image submission with loading state and per-session state."""
    chat_history = list(chat_history or [])
    text = (user_text or "").strip()

    # Determine if a new image was uploaded (different path starts a new case).
    is_new_image = bool(image_path) and image_path != current_image
    if is_new_image:
        agent_history = []
        current_image = image_path
        pass_image = image_path
        display_user = text or f"[Uploaded leaf image: {Path(image_path).name}]"
    else:
        pass_image = None
        if not current_image:
            if not text:
                yield (
                    "",
                    chat_history,
                    agent_history,
                    current_image,
                    latest_trace,
                    _format_trace_markdown(latest_trace),
                )
                return
            chat_history.append({"role": "user", "content": text})
            chat_history.append(
                {
                    "role": "assistant",
                    "content": "Please upload a rice leaf photo first so I can examine it.",
                }
            )
            yield (
                "",
                chat_history,
                agent_history,
                current_image,
                latest_trace,
                _format_trace_markdown(latest_trace),
            )
            return
        display_user = text or "Please check this leaf again."

    # Show immediate user message + short loading indicator.
    chat_history.append({"role": "user", "content": display_user})
    loading_history = chat_history + [{"role": "assistant", "content": "Analyzing leaf and consulting tools..."}]
    yield (
        "",
        loading_history,
        agent_history,
        current_image,
        latest_trace,
        _format_trace_markdown(latest_trace),
    )

    try:
        reply, updated_history, trace = run_agent(
            history=agent_history,
            user_text=text,
            image_path=pass_image,
            city=city,
        )
    except Exception as exc:
        reply = f"Error running diagnosis agent: {exc}"
        updated_history = agent_history
        trace = []

    chat_history.append({"role": "assistant", "content": reply})
    yield (
        "",
        chat_history,
        updated_history,
        current_image,
        trace,
        _format_trace_markdown(trace),
    )


def handle_new_case():
    """Reset the conversation, uploaded image, and trace for a fresh case."""
    return None, "", "", [], [], None, [], "_No tool calls recorded yet._"


with gr.Blocks(title="Rice Leaf Disease Diagnosis Agent") as demo:
    gr.Markdown("# Rice Leaf Disease Diagnosis Agent")
    gr.Markdown("Decision-support tool only, not a replacement for an agricultural expert.")

    agent_history_state = gr.State([])
    current_image_state = gr.State(None)
    latest_trace_state = gr.State([])

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="filepath", label="Upload Rice Leaf Photo")
            gr.Markdown("Use a close-up, roughly square photo of one leaf in good light.")
            city_input = gr.Textbox(
                label="City (optional, for weather-adjusted advice)",
                placeholder="e.g., Dhaka",
            )
            new_case_btn = gr.Button("New case", variant="secondary")

        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="Diagnosis Chat", height=420)
            msg_input = gr.Textbox(
                label="Message",
                placeholder="Describe symptoms or reply to a follow-up question (or press Send after uploading an image)...",
            )
            send_btn = gr.Button("Send", variant="primary")

            with gr.Accordion("Agent trace", open=False):
                trace_display = gr.Markdown("_No tool calls recorded yet._")

    submit_inputs = [
        msg_input,
        image_input,
        city_input,
        chatbot,
        agent_history_state,
        current_image_state,
        latest_trace_state,
    ]
    submit_outputs = [
        msg_input,
        chatbot,
        agent_history_state,
        current_image_state,
        latest_trace_state,
        trace_display,
    ]

    send_btn.click(fn=handle_submit, inputs=submit_inputs, outputs=submit_outputs)
    msg_input.submit(fn=handle_submit, inputs=submit_inputs, outputs=submit_outputs)
    new_case_btn.click(
        fn=handle_new_case,
        inputs=[],
        outputs=[
            image_input,
            city_input,
            msg_input,
            chatbot,
            agent_history_state,
            current_image_state,
            latest_trace_state,
            trace_display,
        ],
    )


if __name__ == "__main__":
    demo.launch()
