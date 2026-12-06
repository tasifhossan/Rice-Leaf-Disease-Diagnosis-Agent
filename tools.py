"""Shared preprocessing and agent tools for Rice Leaf Disease Diagnosis."""

import json
from pathlib import Path
from typing import Any, Union

import numpy as np
import requests
import tensorflow as tf
from PIL import Image

IMAGE_SIZE = (224, 224)


def preprocess_image(image: Union[tf.Tensor, np.ndarray]) -> Union[tf.Tensor, np.ndarray]:
    """Scale RGB image pixels from [0, 255] to MobileNetV2's expected [-1, 1] range."""
    return tf.keras.applications.mobilenet_v2.preprocess_input(image)


MODEL_PATH = Path("model/rice_model.keras")
LABELS_PATH = Path("model/labels.json")
TREATMENTS_PATH = Path("data/treatments.json")

ANSWER_THRESHOLD = 0.80
CLARIFY_THRESHOLD = 0.50


def decide(confidence: float) -> str:
    """Map classifier confidence to the agent's action policy."""
    if confidence >= ANSWER_THRESHOLD:
        return "answer"
    if confidence >= CLARIFY_THRESHOLD:
        return "clarify"
    return "reject"

DISPLAY_NAMES: dict[str, str] = {
    "Bacterialblight": "Bacterial Leaf Blight",
    "Blast": "Rice Blast",
    "Brownspot": "Brown Spot",
    "Tungro": "Tungro Virus Disease",
}

# Load classifier and class labels once at module level for fast reuse.
_MODEL = tf.keras.models.load_model(MODEL_PATH) if MODEL_PATH.exists() else None
_LABELS: list[str] = (
    json.loads(LABELS_PATH.read_text(encoding="utf-8")) if LABELS_PATH.exists() else []
)


def _to_display_name(raw_label: str) -> str:
    """Convert a dataset folder label to its human-readable disease name."""
    return DISPLAY_NAMES.get(raw_label, raw_label)


def classify_leaf(image_path: str) -> dict[str, Any]:
    """Classify a rice leaf image using the trained MobileNetV2 model.

    Args:
        image_path: Path to the uploaded rice leaf image file.

    Returns:
        Dictionary with top predicted 'label', 'confidence' (0-1 float),
        and 'top3' list of {'label', 'confidence'} predictions.
    """
    if _MODEL is None or not _LABELS:
        return {"error": "Model or labels not found. Run train.py first."}

    path = Path(image_path)
    if not path.is_file():
        return {"error": f"Image file not found: {image_path}"}

    with Image.open(path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if w != h:
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            rgb = rgb.crop((left, top, left + side, top + side))
        rgb = rgb.resize(IMAGE_SIZE)
        arr = np.asarray(rgb, dtype=np.float32)

    batch = preprocess_image(np.expand_dims(arr, axis=0))
    probs = _MODEL.predict(batch, verbose=0)[0]

    ranked = sorted(enumerate(probs), key=lambda item: float(item[1]), reverse=True)
    top3 = [
        {"label": _to_display_name(_LABELS[idx]), "confidence": round(float(score), 4)}
        for idx, score in ranked[:3]
    ]

    return {
        "label": top3[0]["label"],
        "confidence": top3[0]["confidence"],
        "decision": decide(top3[0]["confidence"]),
        "top3": top3,
    }


def get_treatment(disease: str) -> dict[str, Any]:
    """Look up symptoms, cause, treatment, and prevention for a rice disease.

    Args:
        disease: Disease name (either raw class label or display name).

    Returns:
        Dictionary with treatment details, or an error message if not found.
    """
    if not TREATMENTS_PATH.is_file():
        return {"error": f"Treatments file not found at {TREATMENTS_PATH}."}

    treatments: dict[str, dict[str, Any]] = json.loads(
        TREATMENTS_PATH.read_text(encoding="utf-8")
    )

    query = disease.strip().lower()
    for raw_key, info in treatments.items():
        display = _to_display_name(raw_key).lower()
        if query in (raw_key.lower(), display):
            return {"disease": _to_display_name(raw_key), **info}

    valid = [_to_display_name(k) for k in treatments]
    return {
        "error": f"Treatment not found for '{disease}'. Known diseases: {', '.join(valid)}."
    }


def get_weather(city: str) -> dict[str, Any]:
    """Fetch 3-day temperature, humidity, and rain chance for a city via Open-Meteo.

    Args:
        city: City name to look up (e.g., 'Dhaka' or 'Manila').

    Returns:
        Dictionary with resolved location and a 3-day daily forecast list,
        or an error message if the lookup fails.
    """
    city_name = city.strip()
    if not city_name:
        return {"error": "City name cannot be empty."}

    try:
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city_name, "count": 1, "language": "en", "format": "json"},
            timeout=10,
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()
    except requests.RequestException as exc:
        return {"error": f"Geocoding request failed: {exc}"}

    results = geo_data.get("results")
    if not results:
        return {"error": f"City '{city_name}' not found."}

    loc = results[0]
    try:
        fc_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": loc["latitude"],
                "longitude": loc["longitude"],
                "daily": (
                    "temperature_2m_max,temperature_2m_min,"
                    "precipitation_probability_max,relative_humidity_2m_mean"
                ),
                "forecast_days": 3,
                "timezone": "auto",
            },
            timeout=10,
        )
        fc_resp.raise_for_status()
        fc_data = fc_resp.json()
    except requests.RequestException as exc:
        return {"error": f"Weather forecast request failed: {exc}"}

    daily = fc_data.get("daily", {})
    dates = daily.get("time", [])
    forecast = []
    for i, day in enumerate(dates):
        forecast.append(
            {
                "date": day,
                "temp_min_c": daily.get("temperature_2m_min", [None])[i],
                "temp_max_c": daily.get("temperature_2m_max", [None])[i],
                "humidity_mean_pct": daily.get("relative_humidity_2m_mean", [None])[i],
                "rain_chance_pct": daily.get("precipitation_probability_max", [None])[i],
            }
        )

    return {
        "city": loc.get("name", city_name),
        "country": loc.get("country", ""),
        "forecast_3day": forecast,
    }
