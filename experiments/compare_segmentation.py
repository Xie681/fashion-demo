import sys
import csv
import numpy as np
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from segmentation import (
    load_segmenter,
    segment,
    render_segmentation,
    DEVICE
)

from optimization.segmentation_refine import refine_mask

OUTPUT_DIR = BASE_DIR / "experiments" / "segmentation_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Device:", DEVICE)
print("Loading DeepLabV3...")

model, weights = load_segmenter()

person_id = weights.meta["categories"].index("person")

strategies = [
    ("A_original", False, False, False),
    ("B_opening", True, False, False),
    ("C_open_close", True, True, False),
    ("D_full_refine", True, True, True)
]

records = []

for image_path in sorted((BASE_DIR / "examples").glob("*.jpg")):

    print("\n" + "=" * 50)
    print("Image:", image_path.name)

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    original = segment(image, model, weights)
    original_person = original == person_id

    panels = []

    for name, opening, closing, components in strategies:

        refined, metrics = refine_mask(
            original,
            person_id=person_id,
            kernel_size=3,
            min_area_ratio=0.0001,
            use_opening=opening,
            use_closing=closing,
            use_components=components
        )

        mask_image, overlay = render_segmentation(
            image, refined, alpha=0.45
        )

        prefix = f"{image_path.stem}_{name}"

        mask_image.save(
            OUTPUT_DIR / f"{prefix}_mask.png"
        )

        overlay.save(
            OUTPUT_DIR / f"{prefix}_overlay.png"
        )

        refined_person = refined == person_id

        intersection = np.count_nonzero(
            original_person & refined_person
        )

        union = np.count_nonzero(
            original_person | refined_person
        )

        agreement = intersection / union if union else 1.0

        before_ratio = (
            metrics["before_pixels"] / original.size * 100
        )

        after_ratio = (
            metrics["after_pixels"] / original.size * 100
        )

        changed_pixels = int(
            np.count_nonzero(original != refined)
        )

        changed_ratio = changed_pixels / original.size * 100

        print(
            f"{name}: "
            f"person={after_ratio:.4f}% "
            f"changed={changed_pixels} "
            f"agreement={agreement:.6f}"
        )

        records.append({
            "image": image_path.name,
            "strategy": name,
            "before_pixels": metrics["before_pixels"],
            "after_pixels": metrics["after_pixels"],
            "before_ratio": round(before_ratio, 4),
            "after_ratio": round(after_ratio, 4),
            "added_pixels": metrics["added_pixels"],
            "removed_pixels": metrics["removed_pixels"],
            "removed_components": metrics["removed_components"],
            "changed_pixels": changed_pixels,
            "changed_ratio": round(changed_ratio, 4),
            "agreement_iou": round(agreement, 6)
        })

        panel = overlay.copy()
        panel.thumbnail((600, 700))
        panels.append((name, panel))

    width = max(panel.width for _, panel in panels)
    height = max(panel.height for _, panel in panels)

    comparison = Image.new(
        "RGB",
        (width * 2, (height + 35) * 2),
        "white"
    )

    draw = ImageDraw.Draw(comparison)

    for i, (name, panel) in enumerate(panels):
        x = (i % 2) * width
        y = (i // 2) * (height + 35)

        draw.text(
            (x + 10, y + 10),
            name,
            fill="black"
        )

        comparison.paste(panel, (x, y + 35))

    comparison.save(
        OUTPUT_DIR / f"{image_path.stem}_comparison.png"
    )

if not records:
    raise RuntimeError("No test images found")

csv_path = OUTPUT_DIR / "comparison.csv"

with csv_path.open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(records[0].keys())
    )

    writer.writeheader()
    writer.writerows(records)

print("\nExperiment completed.")
print("Results:", OUTPUT_DIR)
print("CSV:", csv_path)
