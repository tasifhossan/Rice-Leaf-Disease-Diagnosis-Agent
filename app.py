"""Gradio web UI for the Rice Leaf Disease Diagnosis Agent."""

import html
import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr

from agent import LLMUnavailable, run_agent
from local_agent import run_local

load_dotenv()
DEFAULT_OFFLINE_MODE = os.getenv("OFFLINE_MODE", "0").strip().lower() in {"1", "true", "yes"}
OFFLINE_BANNER_HTML = (
    '<div class="offline-banner" role="status">'
    "Offline mode: answers use fixed rules, not the Gemini agent."
    "</div>"
)

THEME = gr.themes.Base(
    font=[gr.themes.GoogleFont("Atkinson Hyperlegible"), "system-ui", "sans-serif"],
    font_mono=["ui-monospace", "SFMono-Regular", "Consolas", "monospace"],
).set(
    body_background_fill="#E9EFE8",
    body_text_color="#17261D",
    body_text_color_subdued="#25382D",
    block_background_fill="#F5F8F4",
    block_border_color="#C5D2CB",
    block_border_width="1px",
    block_shadow="none",
    input_background_fill="#FFFFFF",
    input_border_color="#C5D2CB",
    input_shadow="none",
    button_primary_background_fill="#2F7A4B",
    button_primary_background_fill_hover="#25623C",
    button_primary_text_color="#FFFFFF",
    button_secondary_background_fill="#F5F8F4",
    button_secondary_border_color="#C5D2CB",
    button_secondary_text_color="#17261D",
)

CUSTOM_CSS = """
:root {
  --bg: #E9EFE8;
  --surface: #F5F8F4;
  --text: #17261D;
  --muted: #25382D;
  --placeholder: #3E5246;
  --border: #C5D2CB;
  --answered: #2F7A4B;
  --clarify: #C28A1E;
  --reject: #5C6B73;
}

body, .gradio-container {
  background-color: var(--bg) !important;
  color: var(--text) !important;
  font-family: "Atkinson Hyperlegible", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
}

.gradio-container {
  max-width: 1120px !important;
  margin: 0 auto !important;
  padding: 16px 20px !important;
}

.gradio-container * {
  box-shadow: none !important;
}

.gradio-container label,
.gradio-container button {
  text-transform: none !important;
  letter-spacing: normal !important;
}

.gradio-container input::placeholder,
.gradio-container textarea::placeholder {
  color: var(--placeholder) !important;
  opacity: 1 !important;
}

.gradio-container :focus-visible {
  outline: 3px solid #17261D !important;
  outline-offset: 2px !important;
}

footer, .gradio-container footer {
  display: none !important;
}

.no-pad-html,
.no-pad-html > div,
.no-pad-html .prose {
  padding: 0 !important;
  margin: 0 !important;
  width: 100% !important;
  background: transparent !important;
  border: none !important;
}

.main-columns {
  align-items: flex-start !important;
}

.app-header {
  width: 100%;
  box-sizing: border-box;
  border-bottom: 1px solid var(--border);
  padding: 0 0 10px 0;
  margin: 0 0 14px 0;
}

.app-title {
  margin: 0 0 4px 0;
  font-size: 1.55rem;
  font-weight: 700;
  color: var(--text);
}

.app-disclaimer {
  margin: 0;
  font-size: 0.95rem;
  color: var(--muted);
}

.upload-hint {
  margin: 0;
  padding: 0;
  font-size: 0.9rem;
  color: var(--muted);
}

.offline-banner {
  width: 100%;
  box-sizing: border-box;
  margin-bottom: 10px;
  padding: 8px 12px;
  background: #F5E6C4;
  border: 1px solid var(--clarify);
  border-radius: 8px;
  font-size: 0.92rem;
  font-weight: 700;
  color: var(--text);
}

.verdict-card {
  width: 100%;
  box-sizing: border-box;
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-left-width: 6px;
  border-radius: 10px;
  padding: 16px 18px;
  color: var(--text);
}

.verdict-card--empty { border-left-color: var(--border); background: var(--surface); }
.verdict-card--answer { border-left-color: var(--answered); }
.verdict-card--clarify { border-left-color: var(--clarify); }
.verdict-card--reject { border-left-color: var(--reject); }

.verdict-top {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
  flex-wrap: wrap;
}

.verdict-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.875rem;
  font-weight: 700;
}

.verdict-badge--empty { background: #E9EFE8; color: #17261D; border: 1px solid var(--border); }
.verdict-badge--answer { background: var(--answered); color: #FFFFFF; }
.verdict-badge--clarify { background: #F5E6C4; color: #17261D; border: 1px solid var(--clarify); }
.verdict-badge--reject { background: var(--reject); color: #FFFFFF; }

.verdict-headline {
  margin: 0 0 10px 0;
  font-size: 1.25rem;
  font-weight: 700;
  line-height: 1.3;
  color: var(--text);
}

.verdict-note {
  margin: 10px 0 0 0;
  font-size: 0.95rem;
  line-height: 1.45;
  color: var(--text);
}

.verdict-followup {
  margin-top: 12px;
  padding: 10px 12px;
  background: #FBF5E8;
  border: 1px solid var(--clarify);
  border-radius: 8px;
  font-size: 0.96rem;
  line-height: 1.45;
  color: var(--text);
}

.conf-wrap {
  margin-top: 8px;
}

.conf-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-size: 0.9rem;
  margin-bottom: 6px;
}

.conf-track {
  position: relative;
  height: 14px;
  background: #E9EFE8;
  border: 1px solid var(--border);
  border-radius: 999px;
  overflow: visible;
}

.conf-fill {
  height: 100%;
  border-radius: 999px;
  width: var(--target-width, 0%);
  animation: fillBar 0.45s ease-out 1;
}

.conf-fill--answer { background: var(--answered); }
.conf-fill--clarify { background: var(--clarify); }
.conf-fill--reject { background: var(--reject); }

.conf-tick {
  position: absolute;
  top: -3px;
  bottom: -3px;
  width: 2px;
  background: #17261D;
}

.conf-ticks-labels {
  position: relative;
  height: 18px;
  margin-top: 4px;
  font-size: 0.78rem;
  color: var(--text);
}

.conf-tick-label {
  position: absolute;
  transform: translateX(-50%);
  white-space: nowrap;
}

@keyframes fillBar {
  from { width: 0%; }
  to { width: var(--target-width, 0%); }
}

@media (prefers-reduced-motion: reduce) {
  .conf-fill {
    animation: none !important;
  }
}

.trace-timeline {
  position: relative;
  margin: 6px 0 4px 8px;
  padding-left: 18px;
  border-left: 2px solid var(--border);
}

.trace-step {
  position: relative;
  margin-bottom: 12px;
  padding: 8px 10px;
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-radius: 8px;
}

.trace-step:last-child {
  margin-bottom: 0;
}

.trace-dot {
  position: absolute;
  left: -25px;
  top: 12px;
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: var(--answered);
  border: 2px solid #FFFFFF;
}

.trace-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  font-size: 0.92rem;
  font-weight: 700;
}

.trace-ms {
  font-weight: 400;
  font-size: 0.85rem;
}

.trace-body {
  margin-top: 4px;
  font-size: 0.88rem;
  line-height: 1.4;
}

@media (max-width: 768px) {
  .main-columns {
    flex-direction: column !important;
  }
}
"""

ICONS = {
    "empty": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" aria-hidden="true">'
        '<path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/>'
        '<path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/></svg>'
    ),
    "answer": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2.5" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>'
    ),
    "clarify": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2.2" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/>'
        '<line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
    ),
    "reject": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2.2" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/>'
        '<line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
    ),
}


def _extract_classify_result(trace: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Return the classify_leaf result dictionary from the agent trace, if present."""
    for item in trace:
        if item.get("tool") == "classify_leaf" and isinstance(item.get("result"), dict):
            res = item["result"]
            if "decision" in res and "confidence" in res:
                return res
    return None


def _render_confidence_bar(confidence: float, decision: str) -> str:
    """Render confidence progress bar with 50% and 80% decision-threshold tick marks."""
    pct = max(0.0, min(100.0, confidence * 100.0))
    return f"""
    <div class="conf-wrap">
      <div class="conf-row">
        <span>Model confidence</span>
        <strong>{pct:.1f}%</strong>
      </div>
      <div class="conf-track" role="progressbar" aria-valuenow="{pct:.1f}" aria-valuemin="0" aria-valuemax="100" aria-label="Model confidence {pct:.1f} percent">
        <div class="conf-fill conf-fill--{decision}" style="--target-width: {pct:.1f}%;"></div>
        <div class="conf-tick" style="left: 50%;" title="50% clarify threshold"></div>
        <div class="conf-tick" style="left: 80%;" title="80% answer threshold"></div>
      </div>
      <div class="conf-ticks-labels">
        <span class="conf-tick-label" style="left: 50%;">50%</span>
        <span class="conf-tick-label" style="left: 80%;">80%</span>
      </div>
    </div>
    """


def _render_verdict_card(
    classify_res: Optional[dict[str, Any]], follow_up_question: Optional[str] = None
) -> str:
    """Build the verdict card HTML solely from classify_leaf trace output."""
    if not classify_res:
        return f"""
        <div class="verdict-card verdict-card--empty" role="region" aria-label="Diagnosis verdict">
          <div class="verdict-top">
            <span class="verdict-badge verdict-badge--empty">{ICONS['empty']} Waiting for photo</span>
          </div>
          <h2 class="verdict-headline">Upload a close-up photo of one leaf</h2>
          <p class="verdict-note">Add a rice leaf photo on the left and press Check leaf to begin.</p>
        </div>
        """

    decision = classify_res.get("decision", "reject")
    confidence = float(classify_res.get("confidence", 0.0))
    label = str(classify_res.get("label", ""))
    top3 = classify_res.get("top3") or []
    bar_html = _render_confidence_bar(confidence, decision)

    if decision == "answer":
        safe_label = html.escape(label)
        return f"""
        <div class="verdict-card verdict-card--answer" role="region" aria-label="Diagnosis verdict">
          <div class="verdict-top">
            <span class="verdict-badge verdict-badge--answer">{ICONS['answer']} Confident match</span>
          </div>
          <h2 class="verdict-headline">Likely {safe_label}</h2>
          {bar_html}
        </div>
        """

    if decision == "clarify":
        cand_a = html.escape(str(top3[0]["label"])) if len(top3) > 0 else html.escape(label)
        cand_b = html.escape(str(top3[1]["label"])) if len(top3) > 1 else "another condition"
        question_block = ""
        if follow_up_question:
            safe_q = html.escape(follow_up_question).replace("\n", "<br>")
            question_block = f'<div class="verdict-followup"><strong>Follow-up question:</strong><br>{safe_q}</div>'
        return f"""
        <div class="verdict-card verdict-card--clarify" role="region" aria-label="Diagnosis verdict">
          <div class="verdict-top">
            <span class="verdict-badge verdict-badge--clarify">{ICONS['clarify']} Needs closer look</span>
          </div>
          <h2 class="verdict-headline">Not sure yet: could be {cand_a} or {cand_b}</h2>
          {bar_html}
          {question_block}
        </div>
        """

    return f"""
    <div class="verdict-card verdict-card--reject" role="region" aria-label="Diagnosis verdict">
      <div class="verdict-top">
        <span class="verdict-badge verdict-badge--reject">{ICONS['reject']} Cannot tell</span>
      </div>
      <h2 class="verdict-headline">Can't tell from this photo</h2>
      {bar_html}
      <p class="verdict-note">Please retake a clearer, close-up photo of one rice leaf in good light.</p>
    </div>
    """


def _render_trace_timeline(trace: list[dict[str, Any]]) -> str:
    """Render tool calls as a vertical HTML timeline."""
    if not trace:
        return "<p>No tool calls recorded yet.</p>"

    steps: list[str] = []
    for item in trace:
        tool = str(item.get("tool", "unknown"))
        elapsed = item.get("elapsed_ms", 0)
        result = item.get("result", {})

        if isinstance(result, dict):
            if "error" in result:
                summary = f"Error: {result['error']}"
            elif tool == "classify_leaf":
                conf_pct = float(result.get("confidence", 0.0)) * 100.0
                summary = (
                    f"{result.get('label', 'N/A')} ({conf_pct:.1f}%), "
                    f"decision: {result.get('decision', 'N/A')}"
                )
            elif tool == "get_treatment":
                summary = f"Loaded care guide for {result.get('disease', 'disease')}"
            elif tool == "get_weather":
                days = len(result.get("forecast_3day", []))
                summary = f"{result.get('city', '')}: {days}-day forecast"
            else:
                summary = str(result)[:120]
        else:
            summary = str(result)[:120]

        steps.append(
            f"""
            <div class="trace-step">
              <span class="trace-dot" aria-hidden="true"></span>
              <div class="trace-head">
                <span>{html.escape(tool)}</span>
                <span class="trace-ms">{html.escape(str(elapsed))} ms</span>
              </div>
              <div class="trace-body">{html.escape(summary)}</div>
            </div>
            """
        )

    return f'<div class="trace-timeline">{"".join(steps)}</div>'


def handle_submit(
    user_text: str,
    image_path: Optional[str],
    city: str,
    offline_mode: bool,
    chat_history: list[dict[str, str]],
    agent_history: list[Any],
    current_image: Optional[str],
    session_trace: list[dict[str, Any]],
    latest_classify: Optional[dict[str, Any]],
):
    """Handle user message/image submission with online/offline fallback and state."""
    chat_history = list(chat_history or [])
    session_trace = list(session_trace or [])
    text = (user_text or "").strip()
    banner = OFFLINE_BANNER_HTML if offline_mode else ""

    is_new_image = bool(image_path) and image_path != current_image
    if is_new_image:
        agent_history = []
        session_trace = []
        latest_classify = None
        current_image = image_path
        pass_image = image_path
        display_user = text or f"Uploaded leaf photo: {Path(image_path).name}"
    else:
        pass_image = None
        if not current_image:
            if not text:
                yield (
                    "",
                    gr.update(value=chat_history, visible=bool(chat_history)),
                    agent_history,
                    current_image,
                    session_trace,
                    latest_classify,
                    banner,
                    _render_verdict_card(latest_classify),
                    _render_trace_timeline(session_trace),
                    gr.update(value="Check leaf"),
                )
                return
            chat_history.append({"role": "user", "content": text})
            chat_history.append(
                {
                    "role": "assistant",
                    "content": "Please upload a close-up photo of one rice leaf first.",
                }
            )
            yield (
                "",
                gr.update(value=chat_history, visible=True),
                agent_history,
                current_image,
                session_trace,
                latest_classify,
                banner,
                _render_verdict_card(latest_classify),
                _render_trace_timeline(session_trace),
                gr.update(value="Check leaf"),
            )
            return
        display_user = text or "Please check this leaf again."

    chat_history.append({"role": "user", "content": display_user})
    loading_history = chat_history + [
        {"role": "assistant", "content": "Checking the leaf photo and tools..."}
    ]
    yield (
        "",
        gr.update(value=loading_history, visible=True),
        agent_history,
        current_image,
        session_trace,
        latest_classify,
        banner,
        _render_verdict_card(latest_classify),
        _render_trace_timeline(session_trace),
        gr.update(value="Send reply"),
    )

    used_local = bool(offline_mode)
    try:
        if offline_mode:
            reply, updated_history, trace = run_local(
                history=agent_history,
                user_text=text,
                image_path=pass_image,
                city=city,
            )
        else:
            try:
                reply, updated_history, trace = run_agent(
                    history=agent_history,
                    user_text=text,
                    image_path=pass_image,
                    city=city,
                )
            except LLMUnavailable:
                used_local = True
                fallback_hist = agent_history or (
                    [{"classify_result": latest_classify}] if latest_classify is not None else []
                )
                reply, updated_history, trace = run_local(
                    history=fallback_hist,
                    user_text=text,
                    image_path=pass_image,
                    city=city,
                )
    except Exception as exc:
        reply = f"Error running diagnosis agent: {exc}"
        updated_history = agent_history
        trace = []

    banner = OFFLINE_BANNER_HTML if used_local else ""
    session_trace.extend(trace)
    new_classify = _extract_classify_result(trace)
    if new_classify is not None:
        latest_classify = new_classify

    follow_up_q = (
        reply
        if latest_classify and latest_classify.get("decision") == "clarify" and new_classify is not None
        else None
    )

    chat_history.append({"role": "assistant", "content": reply})
    yield (
        "",
        gr.update(value=chat_history, visible=True),
        updated_history,
        current_image,
        session_trace,
        latest_classify,
        banner,
        _render_verdict_card(latest_classify, follow_up_question=follow_up_q),
        _render_trace_timeline(session_trace),
        gr.update(value="Send reply"),
    )


def handle_new_case():
    """Reset the conversation, uploaded image, verdict card, and trace for a fresh case."""
    return (
        None,
        "",
        "",
        gr.update(value=[], visible=False),
        [],
        None,
        [],
        None,
        "",
        _render_verdict_card(None),
        _render_trace_timeline([]),
        gr.update(value="Check leaf"),
    )


with gr.Blocks(title="Rice leaf disease diagnosis agent", analytics_enabled=False) as demo:
    gr.HTML(
        """
        <div class="app-header">
          <h1 class="app-title">Rice leaf disease diagnosis agent</h1>
          <p class="app-disclaimer">Decision-support tool only, not a replacement for an agricultural expert.</p>
        </div>
        """,
        elem_classes=["no-pad-html"],
    )

    agent_history_state = gr.State([])
    current_image_state = gr.State(None)
    session_trace_state = gr.State([])
    latest_classify_state = gr.State(None)

    with gr.Row(elem_classes=["main-columns"]):
        with gr.Column(scale=5):
            image_input = gr.Image(type="filepath", label="Leaf photo")
            gr.HTML(
                '<p class="upload-hint">Use a close-up, roughly square photo of one leaf in good light.</p>',
                elem_classes=["no-pad-html"],
            )
            city_input = gr.Textbox(
                label="City (optional)",
                placeholder="e.g., Dhaka",
            )
            offline_checkbox = gr.Checkbox(
                label="Offline mode (no Gemini)",
                value=DEFAULT_OFFLINE_MODE,
            )
            new_case_btn = gr.Button("New case", variant="secondary")

        with gr.Column(scale=7):
            offline_banner = gr.HTML(
                OFFLINE_BANNER_HTML if DEFAULT_OFFLINE_MODE else "",
                elem_classes=["no-pad-html"],
            )
            verdict_display = gr.HTML(
                _render_verdict_card(None),
                elem_classes=["no-pad-html"],
            )
            chatbot = gr.Chatbot(label="Conversation", height=360, visible=False)
            with gr.Row():
                msg_input = gr.Textbox(
                    label="Message",
                    placeholder="Optional note, or reply to a follow-up question...",
                    scale=4,
                )
                send_btn = gr.Button("Check leaf", variant="primary", scale=1)

            with gr.Accordion("Agent trace", open=False):
                trace_display = gr.HTML(_render_trace_timeline([]), elem_classes=["no-pad-html"])

    submit_inputs = [
        msg_input,
        image_input,
        city_input,
        offline_checkbox,
        chatbot,
        agent_history_state,
        current_image_state,
        session_trace_state,
        latest_classify_state,
    ]
    submit_outputs = [
        msg_input,
        chatbot,
        agent_history_state,
        current_image_state,
        session_trace_state,
        latest_classify_state,
        offline_banner,
        verdict_display,
        trace_display,
        send_btn,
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
            session_trace_state,
            latest_classify_state,
            offline_banner,
            verdict_display,
            trace_display,
            send_btn,
        ],
    )


if __name__ == "__main__":
    demo.launch(theme=THEME, css=CUSTOM_CSS)
