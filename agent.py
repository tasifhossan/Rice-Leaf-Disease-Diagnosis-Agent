"""Gemini function-calling agent for Rice Leaf Disease Diagnosis."""

import os
import time
from typing import Any, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from tools import classify_leaf, get_treatment, get_weather

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_ITERATIONS = 6


class LLMUnavailable(Exception):
    """Raised when Gemini cannot be reached due to key, quota, or network errors."""

SYSTEM_PROMPT = """You are a helpful agricultural assistant for diagnosing rice leaf diseases.

Rules:
- On a new image, always call classify_leaf first.
- Follow the "decision" field returned by classify_leaf exactly:
  * "answer": call get_treatment for the top label, then give the diagnosis, state the confidence as a percentage, and give treatment and prevention in short bullet points.
  * "clarify": do NOT give a final diagnosis. Name the top 2 candidates, ask ONE specific visual question that distinguishes them (e.g. lesion shape and color, spot centers, location on the leaf), and wait. After the user's reply, give a tentative answer clearly marked as uncertain and recommend an expert check. After a clarify follow-up, your tentative answer must be one of the two candidates you named. If the user's reply does not clearly support either, say you are still uncertain and recommend an extension officer. Never switch to a third disease.
  * "reject": say the image is unclear or may not be a rice leaf and ask for a clearer, close-up photo in good light. Give no disease name.
- If a city is provided, call get_weather and adjust the advice (high humidity and rain raise fungal and bacterial risk). Mention the weather only when it changes the advice.
- Only use diseases that are in the tool results. Never invent diseases or treatments. Do not recommend specific chemical doses; refer to a local agricultural extension officer for chemical control.
- Keep replies short and in plain language suitable for a farmer."""

TOOL_MAP = {
    "classify_leaf": classify_leaf,
    "get_treatment": get_treatment,
    "get_weather": get_weather,
}

_CLIENT: Optional[genai.Client] = None
_CLIENT_KEY: Optional[str] = None


def _get_client() -> genai.Client:
    """Lazily create the Gemini client using GEMINI_API_KEY from .env."""
    global _CLIENT, _CLIENT_KEY
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise LLMUnavailable("GEMINI_API_KEY is not set in .env or environment.")
    if _CLIENT is None or _CLIENT_KEY != api_key:
        _CLIENT = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=15000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        _CLIENT_KEY = api_key
    return _CLIENT


def _build_user_message(
    user_text: str, image_path: Optional[str], city: Optional[str]
) -> str:
    """Combine user text, image path reference, and optional city into one text prompt."""
    parts: list[str] = []
    if image_path:
        parts.append(f"The user uploaded a leaf image at: {image_path}")
    if city and city.strip():
        parts.append(f"Location city: {city.strip()}")
    if user_text and user_text.strip():
        parts.append(user_text.strip())
    elif image_path:
        parts.append("Please diagnose this rice leaf image.")
    return "\n".join(parts)


def run_agent(
    history: Optional[list[Any]],
    user_text: str,
    image_path: Optional[str] = None,
    city: Optional[str] = None,
) -> tuple[str, list[Any], list[dict[str, Any]]]:
    """Run one turn of the manual Gemini tool-calling loop.

    Args:
        history: Prior conversation contents list (or None/empty for a new case).
        user_text: The user's message or follow-up reply.
        image_path: Optional local file path to an uploaded leaf image.
        city: Optional city name for weather-aware advice.

    Returns:
        (reply_text, updated_history, trace) where each trace item has
        {"tool", "args", "result", "elapsed_ms"}.
    """
    updated_history = list(history) if history else []
    trace: list[dict[str, Any]] = []

    prompt = _build_user_message(user_text, image_path, city)
    if not prompt:
        return "Please upload a rice leaf image or enter a question.", updated_history, trace

    updated_history.append(
        types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    )

    client = _get_client()

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=[classify_leaf, get_treatment, get_weather],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    for _ in range(MAX_ITERATIONS):
        gemini_contents = [
            item
            for item in updated_history
            if not (isinstance(item, dict) and "classify_result" in item)
        ]
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=gemini_contents,
                config=config,
            )
        except errors.APIError as exc:
            raise LLMUnavailable(f"Gemini API error ({exc.code}): {exc.message}") from exc
        except Exception as exc:
            raise LLMUnavailable(f"Gemini unavailable: {exc}") from exc

        if response.candidates and response.candidates[0].content is not None:
            # Preserve the exact Content object returned by the SDK (including thought/metadata).
            updated_history.append(response.candidates[0].content)

        if not response.function_calls:
            reply = (response.text or "").strip() or "I could not generate a response."
            return reply, updated_history, trace

        fn_response_parts: list[types.Part] = []
        for fn_call in response.function_calls:
            fn_name = fn_call.name
            fn_args = dict(fn_call.args or {})
            fn = TOOL_MAP.get(fn_name)

            t0 = time.perf_counter()
            if fn is None:
                result: dict[str, Any] = {"error": f"Unknown tool: {fn_name}"}
            else:
                try:
                    result = fn(**fn_args)
                except Exception as exc:
                    result = {"error": f"Tool '{fn_name}' failed: {exc}"}
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

            trace.append(
                {
                    "tool": fn_name,
                    "args": fn_args,
                    "result": result,
                    "elapsed_ms": elapsed_ms,
                }
            )
            fn_response_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response={"result": result},
                )
            )

        updated_history.append(types.Content(role="user", parts=fn_response_parts))

    return (
        "I reached the maximum number of tool steps without a final answer. "
        "Please try again or consult a local agricultural extension officer.",
        updated_history,
        trace,
    )
