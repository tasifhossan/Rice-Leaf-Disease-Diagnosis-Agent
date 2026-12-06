"""Quick end-to-end test script for agent.py across answer, clarify, and reject paths."""

import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from agent import run_agent
from tools import CLARIFY_THRESHOLD, ANSWER_THRESHOLD, classify_leaf


def find_test_images() -> tuple[Path, list[tuple[Path, dict]], bool]:
    """Scan data/rice/test/ to find one high-confidence and up to 2 mid-confidence images."""
    test_dir = Path("data/rice/test")
    all_images = sorted(
        p for p in test_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    mid_candidates: list[tuple[Path, dict]] = []
    lowest_candidates: list[tuple[Path, dict]] = []
    high_image: Path | None = None

    for img_path in all_images:
        res = classify_leaf(str(img_path))
        conf = res["confidence"]
        if high_image is None and conf >= ANSWER_THRESHOLD:
            high_image = img_path
        if CLARIFY_THRESHOLD <= conf < ANSWER_THRESHOLD:
            mid_candidates.append((img_path, res))
        lowest_candidates.append((img_path, res))

    lowest_candidates.sort(key=lambda item: item[1]["confidence"])

    if mid_candidates:
        return high_image or all_images[0], mid_candidates[:2], True
    return high_image or all_images[0], lowest_candidates[:2], False


def print_result(title: str, reply: str, trace: list[dict]) -> None:
    print(f"\n{'=' * 70}")
    print(title)
    print(f"{'=' * 70}")
    print("REPLY:\n" + reply)
    print("\nTRACE:")
    print(json.dumps(trace, indent=2))


def main() -> None:
    print("Scanning data/rice/test/ for confidence-banded images...")
    high_img, mid_imgs, found_mid = find_test_images()

    if found_mid:
        print(f"Found {len(mid_imgs)} mid-confidence image(s) in [0.50, 0.80):")
    else:
        print("No images found in [0.50, 0.80); using lowest-confidence test images instead:")

    for p, res in mid_imgs:
        print(f"  - {p} -> {res['label']} ({res['confidence']:.4f}, decision={res['decision']})")

    # 1. High-confidence image with city="Dhaka"
    reply1, _, trace1 = run_agent(
        history=None,
        user_text="Please check this rice leaf.",
        image_path=str(high_img),
        city="Dhaka",
    )
    print_result(f"TEST 1: High-confidence image ({high_img}) + city='Dhaka'", reply1, trace1)

    # 2. Mid-confidence image + simulated follow-up reply
    mid_img = mid_imgs[0][0]
    reply2a, hist2, trace2a = run_agent(
        history=None,
        user_text="What is wrong with this leaf?",
        image_path=str(mid_img),
    )
    print_result(f"TEST 2a: Mid-confidence image ({mid_img})", reply2a, trace2a)

    reply2b, _, trace2b = run_agent(
        history=hist2,
        user_text=(
            "The spots are small, circular to oval, dark brown with a slight yellow halo, "
            "scattered across the leaf blade rather than long stripes at the margin."
        ),
    )
    print_result("TEST 2b: Simulated follow-up reply on same case", reply2b, trace2b)

    # 3. Non-leaf image (generated blank/gray image)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        blank_path = Path(tmp.name)
    try:
        blank_arr = np.full((224, 224, 3), 240, dtype=np.uint8)
        Image.fromarray(blank_arr).save(blank_path)
        blank_cls = classify_leaf(str(blank_path))
        print(f"\nBlank image raw classifier output: {blank_cls}")

        reply3, _, trace3 = run_agent(
            history=None,
            user_text="Please diagnose this photo.",
            image_path=str(blank_path),
        )
        print_result(f"TEST 3: Non-leaf / blank image ({blank_path.name})", reply3, trace3)
    finally:
        blank_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
