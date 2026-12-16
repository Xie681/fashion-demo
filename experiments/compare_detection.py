
import sys
import csv
from pathlib import Path
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from detection import load_detector, detect, draw_boxes, DEVICE
from optimization.detection_refine import refine_detections

OUTPUT_DIR = BASE_DIR / "experiments" / "detection_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Device:", DEVICE)
print("Loading model...")

model, weights = load_detector()
records = []

for image_path in sorted((BASE_DIR / "examples").glob("*.jpg")):

    print("\n" + "=" * 50)
    print("Image:", image_path.name)

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    # V1.0 baseline
    original = detect(
        image, model, weights, threshold=0.5
    )

    # V2.0 post-processing
    refined, removed = refine_detections(
        original,
        iou_threshold=0.45,
        containment_threshold=0.85
    )

    before = draw_boxes(image, original)
    after = draw_boxes(image, refined)

    before.save(
        OUTPUT_DIR / f"{image_path.stem}_before.png"
    )

    after.save(
        OUTPUT_DIR / f"{image_path.stem}_after.png"
    )

    comparison = Image.new(
        "RGB",
        (image.width * 2, image.height),
        "white"
    )

    comparison.paste(before, (0, 0))
    comparison.paste(after, (image.width, 0))

    comparison.save(
        OUTPUT_DIR / f"{image_path.stem}_comparison.png"
    )

    original_count = len(original)
    refined_count = len(refined)
    removed_count = len(removed)

    reduction = (
        removed_count / original_count * 100
        if original_count else 0
    )

    print("Before:", original_count)
    print("After:", refined_count)
    print("Removed:", removed_count)
    print(f"Reduction: {reduction:.2f}%")

    for item in removed:
        target = item["detection"]

        print(
            f"Removed: {target['class_name']} "
            f"score={target['score']:.4f} "
            f"IoU={item['iou']:.4f} "
            f"containment={item['containment']:.4f} "
            f"reason={item['reason']}"
        )

    records.append({
        "image": image_path.name,
        "before": original_count,
        "after": refined_count,
        "removed": removed_count,
        "reduction_percent": round(reduction, 2)
    })

csv_path = OUTPUT_DIR / "comparison.csv"

with csv_path.open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image",
            "before",
            "after",
            "removed",
            "reduction_percent"
        ]
    )

    writer.writeheader()
    writer.writerows(records)

print("\n" + "=" * 50)
print("Experiment completed.")
print("Results:", OUTPUT_DIR)
print("CSV:", csv_path)
