"""Offline rule-based fallback agent using local classifier, treatments, and weather."""

import time
from typing import Any, Optional

from tools import classify_leaf, get_treatment, get_weather

# Fixed visual distinguishing questions for all 6 unordered pairs of the 4 classes,
# grounded in the symptoms recorded in data/treatments.json.
PAIR_QUESTIONS: dict[frozenset[str], str] = {
    frozenset({"Bacterial Leaf Blight", "Rice Blast"}): (
        "Are the marks water-soaked yellow-to-white stripes along the leaf margins, "
        "or spindle/diamond-shaped spots with gray-white centers and dark brown borders?"
    ),
    frozenset({"Bacterial Leaf Blight", "Brown Spot"}): (
        "Do you see long water-soaked yellow-to-white stripes along the leaf edges, "
        "or small circular-to-oval dark brown spots with a yellow halo?"
    ),
    frozenset({"Bacterial Leaf Blight", "Tungro Virus Disease"}): (
        "Are there dry grayish-white stripes along the leaf margins, "
        "or yellow-to-orange discoloration starting from the leaf tips with stunted growth?"
    ),
    frozenset({"Rice Blast", "Brown Spot"}): (
        "Are the spots spindle- or diamond-shaped with gray-white centers, "
        "or small circular-to-oval dark brown spots with a yellow halo?"
    ),
    frozenset({"Rice Blast", "Tungro Virus Disease"}): (
        "Do you see diamond-shaped lesions with gray centers on the leaf, "
        "or overall yellow-to-orange tip discoloration and stunted tillers?"
    ),
    frozenset({"Brown Spot", "Tungro Virus Disease"}): (
        "Are there distinct small dark brown oval spots with yellow halos, "
        "or uniform yellow-to-orange discoloration from the leaf tips with stunting?"
    ),
}


def _timed_call(fn, **kwargs) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute a tool function and return (result, trace_entry)."""
    t0 = time.perf_counter()
    try:
        result = fn(**kwargs)
    except Exception as exc:
        result = {"error": f"Tool '{fn.__name__}' failed: {exc}"}
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return result, {
        "tool": fn.__name__,
        "args": kwargs,
        "result": result,
        "elapsed_ms": elapsed_ms,
    }


def _weather_note(city: Optional[str], trace: list[dict[str, Any]]) -> str:
    """Fetch 3-day weather and return a short risk note if humidity or rain is high."""
    if not city or not city.strip():
        return ""
    weather, entry = _timed_call(get_weather, city=city.strip())
    trace.append(entry)
    if "error" in weather:
        return f"\n\nWeather update for {city.strip()}: unavailable ({weather['error']})."

    days = weather.get("forecast_3day") or []
    high_risk = any(
        (d.get("humidity_mean_pct") or 0) >= 75 or (d.get("rain_chance_pct") or 0) >= 50
        for d in days
    )
    if high_risk:
        return (
            f"\n\nWeather note ({weather.get('city', city.strip())}): "
            "High humidity or rain is forecast over the next 3 days, which can favor disease spread."
        )
    return ""


def _extract_last_classify(history: Optional[list[Any]]) -> Optional[dict[str, Any]]:
    """Find the most recent classify_leaf result stored in local or Gemini history."""
    if not history:
        return None
    for item in reversed(history):
        if isinstance(item, dict) and "classify_result" in item:
            return item["classify_result"]
        parts = getattr(item, "parts", None) or []
        for part in parts:
            fn_resp = getattr(part, "function_response", None)
            if fn_resp and getattr(fn_resp, "name", "") == "classify_leaf":
                resp_dict = getattr(fn_resp, "response", None) or {}
                if isinstance(resp_dict.get("result"), dict):
                    return resp_dict["result"]
    return None


def run_local(
    history: Optional[list[Any]],
    user_text: str,
    image_path: Optional[str] = None,
    city: Optional[str] = None,
) -> tuple[str, list[Any], list[dict[str, Any]]]:
    """Run deterministic offline diagnosis without calling Gemini."""
    updated_history = list(history) if history else []
    trace: list[dict[str, Any]] = []

    if image_path:
        cls_res, cls_entry = _timed_call(classify_leaf, image_path=image_path)
        trace.append(cls_entry)
        if "error" in cls_res:
            return f"Could not classify image: {cls_res['error']}", updated_history, trace

        updated_history.append({"classify_result": cls_res})
        decision = cls_res.get("decision", "reject")
        label = cls_res.get("label", "")
        conf_pct = float(cls_res.get("confidence", 0.0)) * 100.0
        top3 = cls_res.get("top3") or []

        if decision == "answer":
            treat, treat_entry = _timed_call(get_treatment, disease=label)
            trace.append(treat_entry)
            if "error" in treat:
                return (
                    f"**{label}** (Confidence: {conf_pct:.1f}%)\n\n{treat['error']}",
                    updated_history,
                    trace,
                )

            reply = (
                f"**{label}** (Confidence: {conf_pct:.1f}%)\n\n"
                f"- **Symptoms:** {treat.get('symptoms', 'N/A')}\n"
                f"- **Treatment:** {treat.get('treatment', 'N/A')}\n"
                f"- **Prevention:** {treat.get('prevention', 'N/A')}"
            )
            reply += _weather_note(city, trace)
            return reply, updated_history, trace

        if decision == "clarify":
            cand_a = str(top3[0]["label"]) if len(top3) > 0 else label
            cand_b = str(top3[1]["label"]) if len(top3) > 1 else "another condition"
            question = PAIR_QUESTIONS.get(
                frozenset({cand_a, cand_b}),
                "Do the leaf lesions look like margin stripes, diamond spots, oval brown spots, or tip yellowing?",
            )
            reply = (
                f"I am not sure yet ({conf_pct:.1f}% confidence). "
                f"The top two possibilities are **{cand_a}** and **{cand_b}**.\n\n"
                f"{question}"
            )
            return reply, updated_history, trace

        reply = (
            "This image is unclear or may not be a rice leaf. "
            "Please upload a clearer, close-up photo of one rice leaf in good light."
        )
        return reply, updated_history, trace

    # Follow-up turn (no new image uploaded).
    last_cls = _extract_last_classify(updated_history)
    if not last_cls:
        return "Please upload a close-up photo of one rice leaf first.", updated_history, trace

    if last_cls.get("decision") == "clarify":
        top3 = last_cls.get("top3") or []
        cand_a = str(top3[0]["label"]) if len(top3) > 0 else str(last_cls.get("label", ""))
        cand_b = str(top3[1]["label"]) if len(top3) > 1 else ""

        treat_a, entry_a = _timed_call(get_treatment, disease=cand_a)
        trace.append(entry_a)
        lines = [
            f"**Side-by-side symptom comparison ({cand_a}"
            + (f" vs. {cand_b}" if cand_b else "")
            + "):**",
            f"- **{cand_a}:** {treat_a.get('symptoms', 'No symptom details available.')}",
        ]
        if cand_b:
            treat_b, entry_b = _timed_call(get_treatment, disease=cand_b)
            trace.append(entry_b)
            lines.append(
                f"- **{cand_b}:** {treat_b.get('symptoms', 'No symptom details available.')}"
            )
        lines.append(
            "\nOffline mode cannot interpret free-text answers. "
            "Please compare your leaf against these symptoms and consult a local agricultural extension officer."
        )
        return "\n".join(lines), updated_history, trace

    return (
        "Offline mode cannot handle follow-up questions for this case. "
        "Upload a new photo or consult a local agricultural extension officer.",
        updated_history,
        trace,
    )
