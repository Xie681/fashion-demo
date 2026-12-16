import sys
import csv
import time
import torch
import numpy as np

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from detection import load_detector, detect

from optimization.detection_refine import (
    refine_detections
)

from optimization.clothing_parser import (
    load_clothing_parser,
    parse_clothing,
    render_clothing,
    clothing_statistics
)

from optimization.roi_parsing import (
    parse_clothing_roi
)

OUTPUT = BASE_DIR / "experiments" / "roi_comparison"
OUTPUT.mkdir(parents=True, exist_ok=True)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


print("Loading models...")

detector, det_weights = load_detector()
parser, processor = load_clothing_parser()

with Image.open(BASE_DIR / "examples/test4.jpg") as source:
    image = ImageOps.exif_transpose(source).convert("RGB")

detections = detect(
    image, detector, det_weights, threshold=0.5
)

detections, _ = refine_detections(detections)

# Warm up both parsing modes.
parse_clothing(image, parser, processor)

parse_clothing_roi(
    image, detections, parser, processor
)

sync()

start = time.perf_counter()

full_mask = parse_clothing(
    image, parser, processor
)

sync()

full_time = time.perf_counter() - start

start = time.perf_counter()

roi_mask, persons = parse_clothing_roi(
    image,
    detections,
    parser,
    processor,
    padding=0.15
)

sync()

roi_time = time.perf_counter() - start

assert full_mask.shape == roi_mask.shape

assert roi_mask.shape == (
    image.height, image.width
)

if not persons:
    raise RuntimeError("No valid person ROI found")

rows = []
panels = []

for name, mask, elapsed in [
    ("Full_image", full_mask, full_time),
    ("Person_ROI", roi_mask, roi_time)
]:

    color_mask, overlay = render_clothing(
        image, mask, clothing_only=True
    )

    color_mask.save(
        OUTPUT / f"{name}_mask.png"
    )

    overlay.save(
        OUTPUT / f"{name}_overlay.png"
    )

    np.save(
        OUTPUT / f"{name}_class_mask.npy", mask
    )

    panels.append(overlay)

    print("\nStrategy:", name)
    print(f"Parsing time: {elapsed:.4f}s")

    for item in clothing_statistics(mask):

        print(
            f"{item['class_name']}: "
            f"{item['pixels']} pixels, "
            f"{item['clothing_ratio']:.2%}"
        )

        rows.append({
            "strategy": name,
            "class_name": item["class_name"],
            "pixels": item["pixels"],
            "clothing_ratio": item["clothing_ratio"],
            "parsing_seconds": elapsed
        })

canvas = Image.new(
    "RGB",
    (image.width * 2, image.height + 35),
    "white"
)

draw = ImageDraw.Draw(canvas)

draw.text(
    (10, 10), "A: Full image parsing", fill="black"
)

draw.text(
    (image.width + 10, 10),
    "B: Detection-guided ROI parsing",
    fill="black"
)

canvas.paste(panels[0], (0, 35))
canvas.paste(panels[1], (image.width, 35))

canvas.save(OUTPUT / "test4_comparison.png")

if rows:
    with (OUTPUT / "comparison.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

print("\nPerson ROI records:", persons)
print("Experiment completed.")
print("Results:", OUTPUT)
