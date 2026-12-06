"""Offline ablation and threshold-sweep evaluation for the Rice Leaf Diagnosis Agent."""

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools import ANSWER_THRESHOLD, DISPLAY_NAMES, classify_leaf, decide  # noqa: E402

TEST_DIR = PROJECT_ROOT / "data" / "rice" / "test"
HARD_DIR = PROJECT_ROOT / "eval" / "hard_set"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _to_display(raw_label: str) -> str:
    return DISPLAY_NAMES.get(raw_label, raw_label)


def _collect_rice_images(root_dir: Path, skip_dirs: set[str] | None = None) -> list[tuple[Path, str]]:
    """Collect (image_path, true_display_label) pairs from class subfolders."""
    skip = skip_dirs or set()
    items: list[tuple[Path, str]] = []
    for class_dir in sorted(p for p in root_dir.iterdir() if p.is_dir() and p.name not in skip):
        true_label = _to_display(class_dir.name)
        for img_path in sorted(class_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                items.append((img_path, true_label))
    return items


def _predict_cached(dataset_name: str, items: list[tuple[Path, str | None]]) -> list[dict[str, Any]]:
    """Run classify_leaf once per image and cache predictions."""
    records: list[dict[str, Any]] = []
    for img_path, true_label in items:
        res = classify_leaf(str(img_path))
        if "error" in res:
            print(f"Warning: skipping {img_path}: {res['error']}")
            continue
        pred_label = res["label"]
        conf = float(res["confidence"])
        decision = res["decision"]
        correct = (pred_label == true_label) if true_label is not None else None
        records.append(
            {
                "dataset": dataset_name,
                "path": str(img_path.relative_to(PROJECT_ROOT)),
                "true_label": true_label if true_label is not None else "not_rice",
                "predicted_label": pred_label,
                "confidence": conf,
                "decision": decision,
                "correct": correct,
            }
        )
    return records


def _compute_rice_metrics(dataset_name: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute baseline and selective-prediction metrics for a rice image dataset."""
    total = len(records)
    correct_all = sum(1 for r in records if r["correct"])
    answered_recs = [r for r in records if r["decision"] == "answer"]
    deferred_recs = [r for r in records if r["decision"] in ("clarify", "reject")]

    answered = len(answered_recs)
    deferred = len(deferred_recs)
    correct_answered = sum(1 for r in answered_recs if r["correct"])

    baseline_errors = [r for r in records if not r["correct"]]
    deferred_errors = [r for r in baseline_errors if r["decision"] != "answer"]
    confident_errors = [r for r in baseline_errors if r["decision"] == "answer"]

    return {
        "dataset": dataset_name,
        "total": total,
        "baseline_accuracy": round(correct_all / total, 4) if total else 0.0,
        "answered": answered,
        "deferred": deferred,
        "coverage": round(answered / total, 4) if total else 0.0,
        "selective_accuracy": round(correct_answered / answered, 4) if answered else 0.0,
        "deferral_rate": round(deferred / total, 4) if total else 0.0,
        "baseline_errors": len(baseline_errors),
        "error_catch_rate": (
            round(len(deferred_errors) / len(baseline_errors), 4) if baseline_errors else 1.0
        ),
        "confident_errors": len(confident_errors),
    }


def _save_confusion_matrix(records: list[dict[str, Any]], title: str, out_path: Path) -> str:
    """Save confusion matrix PNG and return sklearn classification_report text."""
    y_true = [r["true_label"] for r in records]
    y_pred = [r["predicted_label"] for r in records]
    labels = sorted(set(y_true) | set(y_pred))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=25, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return classification_report(y_true, y_pred, labels=labels, digits=4, zero_division=0)


def _sweep_thresholds(records: list[dict[str, Any]], thresholds: np.ndarray) -> tuple[list[float], list[float]]:
    """Compute (coverage, selective_accuracy) across answer thresholds using cached confidences."""
    coverages: list[float] = []
    sel_accs: list[float] = []
    total = len(records)
    for t in thresholds:
        answered = [r for r in records if r["confidence"] >= t]
        cov = len(answered) / total if total else 0.0
        acc = (sum(1 for r in answered if r["correct"]) / len(answered)) if answered else np.nan
        coverages.append(cov)
        sel_accs.append(acc)
    return coverages, sel_accs


def _save_sweep_plot(
    test_records: list[dict[str, Any]],
    hard_records: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot coverage vs selective accuracy for thresholds 0.50..0.99."""
    thresholds = np.round(np.arange(0.50, 1.00, 0.01), 2)
    fig, ax = plt.subplots(figsize=(8, 5.5))

    datasets = [("Test Set", test_records, "#1f77b4")]
    if hard_records:
        datasets.append(("Hard Set", hard_records, "#d62728"))

    for label, recs, color in datasets:
        covs, accs = _sweep_thresholds(recs, thresholds)
        ax.plot(covs, accs, label=label, color=color, linewidth=2)

        idx = int(np.argmin(np.abs(thresholds - ANSWER_THRESHOLD)))
        ax.scatter([covs[idx]], [accs[idx]], color=color, s=70, zorder=5, edgecolor="black")
        ax.annotate(
            f"{label} @ {ANSWER_THRESHOLD:.2f}\n({covs[idx]:.1%} cov, {accs[idx]:.1%} acc)",
            xy=(covs[idx], accs[idx]),
            xytext=(-10, -28),
            textcoords="offset points",
            fontsize=8.5,
            color=color,
            arrowprops={"arrowstyle": "->", "color": color, "lw": 0.8},
        )

    ax.set_xlabel("Coverage (Fraction Answered)")
    ax.set_ylabel("Selective Accuracy (Accuracy on Answered)")
    ax.set_title("Threshold Sweep (0.50 to 0.99): Coverage vs. Selective Accuracy")
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(0.5, 1.02)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_confidence_hist(
    test_records: list[dict[str, Any]],
    hard_records: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Save confidence histograms for correct vs incorrect predictions."""
    panels = [("Test Set", test_records)]
    if hard_records:
        panels.append(("Hard Set", hard_records))

    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.5), squeeze=False)
    bins = np.linspace(0.0, 1.0, 21)

    for ax, (title, recs) in zip(axes[0], panels):
        correct_confs = [r["confidence"] for r in recs if r["correct"]]
        wrong_confs = [r["confidence"] for r in recs if not r["correct"]]
        ax.hist(correct_confs, bins=bins, alpha=0.65, label=f"Correct ({len(correct_confs)})", color="#2ca02c")
        ax.hist(wrong_confs, bins=bins, alpha=0.75, label=f"Incorrect ({len(wrong_confs)})", color="#d62728")
        ax.axvline(ANSWER_THRESHOLD, color="black", linestyle="--", linewidth=1.2, label=f"Threshold ({ANSWER_THRESHOLD:.2f})")
        ax.set_title(f"{title}: Confidence Distribution")
        ax.set_xlabel("Top-1 Confidence")
        ax.set_ylabel("Image Count")
        ax.legend(fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table without requiring tabulate."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline ablation evaluation.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Output directory for evaluation CSVs, plots, and summary.md.",
    )
    args = parser.parse_args()
    out_dir = args.out_dir if args.out_dir.is_absolute() else PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Test set
    test_items = _collect_rice_images(TEST_DIR)
    print(f"Running cached inference on test set ({len(test_items)} images)...")
    test_records = _predict_cached("test_set", test_items)
    test_metrics = _compute_rice_metrics("test_set", test_records)
    test_report = _save_confusion_matrix(
        test_records, "Test Set Confusion Matrix", out_dir / "confusion_test.png"
    )

    # 2. Optional hard set
    hard_records: list[dict[str, Any]] = []
    hard_metrics: dict[str, Any] | None = None
    hard_report = ""
    not_rice_records: list[dict[str, Any]] = []

    if HARD_DIR.is_dir():
        hard_items = _collect_rice_images(HARD_DIR, skip_dirs={"not_rice"})
        print(f"Running cached inference on hard set ({len(hard_items)} rice images)...")
        hard_records = _predict_cached("hard_set", hard_items)
        hard_metrics = _compute_rice_metrics("hard_set", hard_records)
        hard_report = _save_confusion_matrix(
            hard_records, "Hard Set Confusion Matrix", out_dir / "confusion_hard.png"
        )

        not_rice_dir = HARD_DIR / "not_rice"
        if not_rice_dir.is_dir():
            nr_items = [
                (p, None)
                for p in sorted(not_rice_dir.iterdir())
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            ]
            print(f"Running cached inference on not_rice set ({len(nr_items)} images)...")
            not_rice_records = _predict_cached("not_rice", nr_items)
    else:
        print(f"Hard set directory not found at {HARD_DIR}; skipping hard_set and not_rice evaluation.")

    # 3. Save CSVs
    metrics_rows = [test_metrics] + ([hard_metrics] if hard_metrics else [])
    results_df = pd.DataFrame(metrics_rows)
    results_df.to_csv(out_dir / "results.csv", index=False)

    all_records = test_records + hard_records + not_rice_records
    per_image_df = pd.DataFrame(all_records)
    per_image_df.to_csv(out_dir / "per_image.csv", index=False)

    confident_errs = [
        {
            "dataset": r["dataset"],
            "path": r["path"],
            "true_label": r["true_label"],
            "predicted_label": r["predicted_label"],
            "confidence": r["confidence"],
        }
        for r in (test_records + hard_records)
        if not r["correct"] and r["decision"] == "answer"
    ]
    pd.DataFrame(
        confident_errs,
        columns=["dataset", "path", "true_label", "predicted_label", "confidence"],
    ).to_csv(out_dir / "confident_errors.csv", index=False)

    # 4. Plots
    _save_sweep_plot(test_records, hard_records, out_dir / "sweep.png")
    _save_confidence_hist(test_records, hard_records, out_dir / "confidence_hist.png")

    # 5. not_rice summary
    nr_total = len(not_rice_records)
    nr_wrong = [r for r in not_rice_records if r["decision"] == "answer"]
    nr_deferred = nr_total - len(nr_wrong)
    nr_def_pct = (nr_deferred / nr_total * 100) if nr_total else 0.0
    nr_wrong_pct = (len(nr_wrong) / nr_total * 100) if nr_total else 0.0

    # 6. Write summary.md
    summary_lines = [
        "# Ablation & Threshold Evaluation Summary",
        "",
        f"Policy threshold: `ANSWER_THRESHOLD = {ANSWER_THRESHOLD:.2f}` (`decide()` from `tools.py`).",
        "",
        "## Rice Classification Metrics",
        "",
        _df_to_markdown(results_df),
        "",
        "## Test Set Per-Class Report",
        "```",
        test_report.strip(),
        "```",
    ]
    if hard_metrics:
        summary_lines.extend(
            [
                "",
                "## Hard Set Per-Class Report",
                "```",
                hard_report.strip(),
                "```",
            ]
        )
    if nr_total:
        summary_lines.extend(
            [
                "",
                "## Non-Rice (`not_rice`) Rejection Check",
                f"- Total images: {nr_total}",
                f"- Deferred (`clarify` or `reject`): {nr_deferred}/{nr_total} ({nr_def_pct:.1f}%)",
                f"- Wrongly answered (`decision == 'answer'`): {len(nr_wrong)}/{nr_total} ({nr_wrong_pct:.1f}%)",
            ]
        )
        if nr_wrong:
            summary_lines.append("")
            summary_lines.append("Wrongly answered `not_rice` files:")
            for r in nr_wrong:
                summary_lines.append(
                    f"- `{r['path']}` -> {r['predicted_label']} ({r['confidence']:.4f})"
                )

    (out_dir / "summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    # 7. Console summary
    print("\n=== ABLATION RESULTS ===")
    print(results_df.to_string(index=False))
    print("\n=== TEST SET CLASSIFICATION REPORT ===")
    print(test_report)
    if hard_metrics:
        print("=== HARD SET CLASSIFICATION REPORT ===")
        print(hard_report)
    if nr_total:
        print(
            f"=== NOT_RICE ({nr_total} images) ===\n"
            f"Deferred: {nr_deferred}/{nr_total} ({nr_def_pct:.1f}%) | "
            f"Wrongly answered: {len(nr_wrong)}/{nr_total} ({nr_wrong_pct:.1f}%)"
        )
        for r in nr_wrong:
            print(f"  - {r['path']} -> {r['predicted_label']} ({r['confidence']:.4f})")
    print(f"\nSaved outputs to {out_dir}")


if __name__ == "__main__":
    main()
