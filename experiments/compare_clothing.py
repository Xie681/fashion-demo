import sys
import csv
import json
import time
import torch
import numpy as np

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from detection import load_detector, detect
from optimization.detection_refine import refine_detections

from optimization.clothing_parser import (
    load_clothing_parser,
    parse_clothing,
    render_clothing,
    clothing_statistics,
    extract_clothing_item
)

from optimization.roi_parsing import parse_clothing_roi
from optimization.color_analysis import extract_dominant_colors

OUTPUT = BASE_DIR / "experiments" / "clothing_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

REPEATS = 5
MIN_COLOR_PIXELS = 100


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark(function):
    function()
    sync()

    times = []

    for _ in range(REPEATS):
        sync()
        start = time.perf_counter()
        result = function()
        sync()
        times.append(time.perf_counter() - start)

    return result, float(np.mean(times)), float(np.std(times))


def save_csv(filename, rows):
    if not rows:
        return

    with (OUTPUT / filename).open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


print("Loading Faster R-CNN...")
detector, det_weights = load_detector()

print("Loading SegFormer...")
parser, processor = load_clothing_parser()

summary = []
class_records = []
color_records = []

for path in sorted((BASE_DIR / "examples").glob("*.jpg")):

    print("\n" + "=" * 60)
    print("Image:", path.name)

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    folder = OUTPUT / path.stem
    folder.mkdir(parents=True, exist_ok=True)

    def run_detection():
        raw = detect(
            image, detector, det_weights,
            threshold=0.5
        )
        return refine_detections(raw)[0]

    detections, det_time, det_std = benchmark(
        run_detection
    )

    full_mask, full_time, full_std = benchmark(
        lambda: parse_clothing(
            image, parser, processor
        )
    )

    roi_result, roi_time, roi_std = benchmark(
        lambda: parse_clothing_roi(
            image, detections,
            parser, processor,
            padding=0.15
        )
    )

    roi_mask, persons = roi_result

    print("Valid person ROIs:", len(persons))
    print(f"Detection: {det_time:.4f}s")
    print(f"Full parsing: {full_time:.4f}s")
    print(f"ROI parsing: {roi_time:.4f}s")

    panels = []

    for strategy, mask, elapsed, deviation in [
        ("Full", full_mask, full_time, full_std),
        ("ROI", roi_mask, roi_time, roi_std)
    ]:

        color_mask, overlay = render_clothing(
            image, mask, clothing_only=True
        )

        color_mask.save(
            folder / f"{strategy}_mask.png"
        )

        overlay.save(
            folder / f"{strategy}_overlay.png"
        )

        np.save(
            folder / f"{strategy}_class_mask.npy",
            mask
        )

        stats = clothing_statistics(mask)

        total_pixels = sum(
            item["pixels"] for item in stats
        )

        summary.append({
            "image": path.name,
            "strategy": strategy,
            "person_rois": len(persons),
            "clothing_classes": len(stats),
            "clothing_pixels": total_pixels,
            "parsing_mean_seconds": elapsed,
            "parsing_std_seconds": deviation,
            "detection_mean_seconds": det_time,
            "detection_std_seconds": det_std,
            "detection_plus_parsing_seconds": (
                det_time + elapsed
            ),
            "repeats": REPEATS
        })

        print("\nStrategy:", strategy)

        for item in stats:

            class_records.append({
                "image": path.name,
                "strategy": strategy,
                **item
            })

            print(
                item["class_name"],
                "pixels:", item["pixels"],
                "ratio:", f'{item["clothing_ratio"]:.2%}'
            )

        panel = overlay.copy()
        panel.thumbnail((700, 800))
        panels.append(panel)

    # Use ROI results for class-level color analysis.
    # If no valid ROI exists, use full-image parsing.
    selected_mask = roi_mask if persons else full_mask
    selected_mode = "ROI" if persons else "Full_fallback"

    selected_stats = clothing_statistics(selected_mask)
    details = []

    for item in selected_stats:

        class_id = item["class_id"]
        class_name = item["class_name"]

        # Preserve small predictions in statistics,
        # but exclude them from color clustering.
        if item["pixels"] < MIN_COLOR_PIXELS:
            continue

        colors = extract_dominant_colors(
            image,
            selected_mask,
            person_id=class_id,
            k=3,
            max_samples=20000,
            seed=42
        )

        extracted = extract_clothing_item(
            image, selected_mask, class_id
        )

        bbox = extracted.getbbox()

        if bbox:
            extracted.crop(bbox).save(
                folder / f"{class_name}_item.png"
            )

        details.append({
            **item,
            "colors": colors
        })

        for rank, color in enumerate(colors, 1):

            color_records.append({
                "image": path.name,
                "strategy": selected_mode,
                "class_name": class_name,
                "rank": rank,
                "hex": color["hex"],
                "ratio_percent": color["ratio"] * 100,
                "region_pixels": color["region_pixels"],
                "sample_pixels": color["sample_pixels"]
            })

    with (folder / "clothing_details.json").open(
        "w", encoding="utf-8"
    ) as f:

        json.dump({
            "strategy": selected_mode,
            "person_rois": persons,
            "clothing": details
        }, f, ensure_ascii=False, indent=2)

    # Generate full-image versus ROI comparison.
    width = max(p.width for p in panels)
    height = max(p.height for p in panels)

    canvas = Image.new(
        "RGB", (width * 2, height + 35), "white"
    )

    draw = ImageDraw.Draw(canvas)

    draw.text(
        (10, 10), "A: Full image", fill="black"
    )

    draw.text(
        (width + 10, 10),
        "B: Detection-guided ROI", fill="black"
    )

    canvas.paste(panels[0], (0, 35))
    canvas.paste(panels[1], (width, 35))

    canvas.save(folder / "comparison.png")

if not summary:
    raise RuntimeError("No test images found")

save_csv("summary.csv", summary)
save_csv("classes.csv", class_records)
save_csv("clothing_colors.csv", color_records)

print("\nExperiment completed.")
print("Results:", OUTPUT)
