# Rice Leaf Disease Diagnosis Agent

A lightweight, agentic rice leaf disease diagnosis assistant built in Python without external agent frameworks. A MobileNetV2 image classifier acts as a tool inside a manual Gemini function-calling loop (`google-genai`), routing decisions by classifier confidence and optionally adjusting advice using a 3-day Open-Meteo weather forecast.

> **Disclaimer:** Decision-support tool only, not a replacement for an agricultural expert.

## Architecture

```text
User (leaf image + optional city / follow-up text)
  │
  ▼
Gradio UI (app.py)  ── maintains per-session history, image path, and trace
  │
  ▼
Manual Agent Loop (agent.py, max 6 iterations, auto function calling disabled)
  │
  ├──► Gemini (GEMINI_MODEL)
  │       │
  │       ├──► classify_leaf(image_path)  [tools.py: center-crop + MobileNetV2]
  │       │       │
  │       │       └──► decide(confidence):
  │       │              >= 0.80 -> "answer"  (diagnose + call get_treatment)
  │       │              0.50-0.80 -> "clarify" (name top 2, ask 1 visual question)
  │       │              < 0.50  -> "reject"  (ask for clearer rice leaf photo)
  │       │
  │       ├──► get_treatment(disease)     [tools.py: data/treatments.json]
  │       └──► get_weather(city)          [tools.py: Open-Meteo geocoding + forecast]
  │
  ▼
Final Response + Collapsible Agent Trace
```

## Setup

1. **Python**: Python 3.10+ (developed and verified on Python 3.13).
2. **Install dependencies**:
   ```powershell
   py -3.13 -m pip install -r requirements.txt
   ```
3. **Configure environment variables**:
   Copy `.env.example` to `.env` and set your Gemini API key:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

## Dataset Layout

```text
data/
├── rice/
│   ├── train/<class>/   # Training images (4 classes: Bacterialblight, Blast, Brownspot, Tungro)
│   ├── val/<class>/     # Validation images (train.py also supports valid/)
│   └── test/<class>/    # Test images (595 total)
└── treatments.json      # Disease symptoms, cause, treatment, and prevention

eval/
└── hard_set/            # Optional out-of-distribution / hard evaluation set
    ├── <class>/         # 78 rice images
    └── not_rice/        # 19 non-rice images
```

## How to Run

1. **Train the MobileNetV2 classifier** (saves `model/rice_model.keras` and `model/labels.json`):
   ```powershell
   py -3.13 train.py
   ```
2. **Launch the Gradio web app** (opens at `http://127.0.0.1:7860`):
   ```powershell
   py -3.13 app.py
   ```
3. **Run the offline ablation & threshold sweep evaluation** (no Gemini API calls):
   ```powershell
   py -3.13 eval/run_ablation.py
   ```
   Use `--out-dir eval/results_after_crop` to write to a separate folder.

## Limitations

- **Closed-set classifier cannot reject non-rice images reliably:** MobileNetV2 is trained only on 4 rice disease classes and outputs a softmax probability over those 4 classes. On `eval/hard_set/not_rice/` (19 non-rice images), only `8/19` (`42.1%`) were deferred and `11/19` (`57.9%`) were wrongly answered with `confidence >= 0.80` (`eval/results_after_crop/summary.md`).
- **Confidence is unreliable under dataset shift:** While the confidence policy improves `test_set` (595 images) accuracy from `97.31%` baseline to `99.28%` selective accuracy (`93.61%` coverage, `75.00%` error catch rate), performance drops sharply on `hard_set` (78 images): `39.74%` baseline accuracy, `45.10%` selective accuracy, `65.38%` coverage, and `28` confident errors (`eval/results_after_crop/summary.md`).
- **Inference vs. training resize mismatch:** `classify_leaf()` in `tools.py` center-crops non-square images to a square before resizing to `224x224`, whereas `train.py` uses direct `image_dataset_from_directory(..., image_size=(224, 224))` resizing on mostly square (`300x300`) training images.
- **Unverified treatment text:** `data/treatments.json` contains conservative general guidance and has not been reviewed or verified by a certified agronomist.
