import sys
import csv
import time
import torch
import numpy as np

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from detection import load_detector, detect
from optimization.detection_refine import refine_detections

from optimization.clothing_parser import (
    load_clothing_parser,
    parse_clothing,
    render_clothing,
    clothing_statistics
)

from optimization.roi_parsing import parse_clothing_roi
from optimization.adaptive_parsing import parse_clothing_adaptive

OUTPUT = BASE / "experiments" / "adaptive_comparison"
OUTPUT.mkdir(parents=True, exist_ok=True)

REPEATS = 5


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark(fn):
    fn()
    sync()

    times = []

    for _ in range(REPEATS):
        sync()
        start = time.perf_counter()
        result = fn()
        sync()
        times.append(time.perf_counter() - start)

    return result, np.mean(times), np.std(times)


detector, det_weights = load_detector()
model, processor = load_clothing_parser()

rows = []

for path in sorted((BASE / "examples").glob("*.jpg")):

    print("\nImage:", path.name)

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    detections = detect(
        image, detector, det_weights,
        threshold=0.5
    )

    detections, _ = refine_detections(detections)

    strategies = [
        (
            "Full",
            lambda: (
                parse_clothing(image, model, processor),
                []
            )
        ),
        (
            "ROI",
            lambda: parse_clothing_roi(
                image, detections, model, processor
            )
        ),
        (
            "Adaptive",
            lambda: parse_clothing_adaptive(
                image, detections, model, processor,
                max_rois=3
            )
        )
    ]

    panels = []

    for name, fn in strategies:

        result, elapsed, deviation = benchmark(fn)

        mask, info = result

        if name == "Adaptive":
            roi_count = info["selected_count"]
        else:
            roi_count = len(info)

        assert mask.shape == (
            image.height, image.width
        )

        stats = clothing_statistics(mask)

        pixels = sum(
            item["pixels"] for item in stats
        )

        _, overlay = render_clothing(
            image, mask, clothing_only=True
        )

        overlay.save(
            OUTPUT / f"{path.stem}_{name}.png"
        )

        np.save(
            OUTPUT / f"{path.stem}_{name}_mask.npy",
            mask
        )

        panel = overlay.copy()
        panel.thumbnail((500, 700))
        panels.append((name, panel))

        rows.append({
            "image": path.name,
            "strategy": name,
            "roi_count": roi_count,
            "clothing_classes": len(stats),
            "clothing_pixels": pixels,
            "mean_ms": round(float(elapsed) * 1000, 3),
            "std_ms": round(float(deviation) * 1000, 3)
        })

        print(
            name,
            "ROIs:", roi_count,
            "Classes:", len(stats),
            "Pixels:", pixels,
            f"Time: {elapsed * 1000:.2f}ms"
        )

    w = max(p.width for _, p in panels)
    h = max(p.height for _, p in panels)

    canvas = Image.new(
        "RGB", (w * 3, h + 35), "white"
    )

    draw = ImageDraw.Draw(canvas)

    for i, (name, panel) in enumerate(panels):
        draw.text(
            (i * w + 10, 10), name, fill="black"
        )
        canvas.paste(panel, (i * w, 35))

    canvas.save(
        OUTPUT / f"{path.stem}_comparison.png"
    )

if not rows:
    raise RuntimeError("No test images found")

with (OUTPUT / "summary.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

print("\nExperiment completed.")
print("Results:", OUTPUT)
