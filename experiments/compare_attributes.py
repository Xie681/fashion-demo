import sys
import csv
import json
import time
import torch
import numpy as np

from pathlib import Path
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from optimization.attribute_analysis import (
    AttributeAnalyzer,
    prepare_region,
    get_attribute_groups
)

from optimization.clothing_parser import (
    clothing_statistics
)

OUTPUT = BASE / "experiments" / "attribute_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

MASK_DIR = BASE / "experiments" / "adaptive_comparison"

MIN_PIXELS = 100
REPEATS = 20


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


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


print("Loading CLIP attribute analyzer...")

analyzer = AttributeAnalyzer()

records = []
summary = []

for path in sorted((BASE / "examples").glob("*.jpg")):

    print("\n" + "=" * 60)
    print("Image:", path.name)

    mask_path = MASK_DIR / f"{path.stem}_Adaptive_mask.npy"

    if not mask_path.exists():
        raise FileNotFoundError(mask_path)

    mask = np.load(mask_path)

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    assert mask.shape == (image.height, image.width)

    folder = OUTPUT / path.stem
    folder.mkdir(parents=True, exist_ok=True)

    details = []

    accepted_count = 0
    review_count = 0
    analyzed_classes = 0

    for item in clothing_statistics(mask):

        class_id = item["class_id"]
        class_name = item["class_name"]

        if item["pixels"] < MIN_PIXELS:
            continue

        groups = get_attribute_groups(class_id)

        if not groups:
            continue

        region = prepare_region(
            image, mask, class_id
        )

        if region is None:
            continue

        region.save(
            folder / f"{class_name}_input.png"
        )

        sync()
        start = time.perf_counter()

        results = analyzer.predict(
            region,
            groups,
            min_score=0.40,
            min_margin=0.10
        )

        sync()
        elapsed = time.perf_counter() - start

        analyzed_classes += 1

        print("\nClass:", class_name)

        for group, result in results.items():

            scores = [
                row["score"]
                for row in result["candidates"]
            ]

            assert np.isfinite(scores).all()
            assert abs(sum(scores) - 1) < 0.0001

            status = result["status"]

            if status == "accepted":
                accepted_count += 1
            else:
                review_count += 1

            print(
                group,
                "=>", result["top_label"],
                f"score={result['top_score']:.2%}",
                f"margin={result['margin']:.2%}",
                "status=" + status
            )

            records.append({
                "image": path.name,
                "class_name": class_name,
                "region_pixels": item["pixels"],
                "attribute": group,
                "top_label": result["top_label"],
                "top_score": result["top_score"],
                "margin": result["margin"],
                "status": status
            })

        details.append({
            "class_id": class_id,
            "class_name": class_name,
            "pixels": item["pixels"],
            "attributes": results,
            "elapsed_ms": elapsed * 1000
        })

    summary.append({
        "image": path.name,
        "analyzed_classes": analyzed_classes,
        "attributes": accepted_count + review_count,
        "accepted": accepted_count,
        "review": review_count
    })

    with (folder / "attributes.json").open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            details, f,
            ensure_ascii=False,
            indent=2
        )

if not records:
    raise RuntimeError("No attribute results generated")

save_csv("attributes.csv", records)
save_csv("summary.csv", summary)

print("\nMulti-image attribute analysis: PASSED")
print("Cache information:", analyzer.cache_info())


# Formal cache benchmark using the same image and prompts.

print("\n" + "=" * 60)
print("Starting cache benchmark...")

with Image.open(BASE / "examples/test4.jpg") as source:
    image = ImageOps.exif_transpose(source).convert("RGB")

mask = np.load(
    MASK_DIR / "test4_Adaptive_mask.npy"
)

region = prepare_region(image, mask, 7)
groups = get_attribute_groups(7)

assert region is not None

# GPU warm-up.
for _ in range(5):
    analyzer.predict(region, groups)

sync()

benchmark_rows = []
timing_rows = []
reference = None

for mode in ["Without_cache", "With_cache"]:

    analyzer.clear_cache()

    if mode == "With_cache":
        analyzer.predict(region, groups)

    times = []

    for run in range(REPEATS):

        if mode == "Without_cache":
            analyzer.clear_cache()

        sync()
        start = time.perf_counter()

        result = analyzer.predict(
            region, groups
        )

        sync()

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        times.append(elapsed)

        timing_rows.append({
            "mode": mode,
            "run": run + 1,
            "elapsed_ms": elapsed
        })

        if reference is None:
            reference = result

        for group in groups:

            assert (
                result[group]["top_label"]
                == reference[group]["top_label"]
            )

            assert (
                result[group]["status"]
                == reference[group]["status"]
            )

            actual = {
                row["label"]: row["score"]
                for row in result[group]["candidates"]
            }

            expected = {
                row["label"]: row["score"]
                for row in reference[group]["candidates"]
            }

            assert actual.keys() == expected.keys()

            for label in actual:

                assert np.isclose(
                    actual[label],
                    expected[label],
                    atol=0.00001,
                    rtol=0
                )

    row = {
        "mode": mode,
        "repeats": REPEATS,
        "mean_ms": float(np.mean(times)),
        "std_ms": float(np.std(times)),
        "median_ms": float(np.median(times)),
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times))
    }

    benchmark_rows.append(row)

    print(
        mode,
        f"Mean={row['mean_ms']:.3f}ms",
        f"Std={row['std_ms']:.3f}ms",
        f"Median={row['median_ms']:.3f}ms"
    )

before = benchmark_rows[0]["mean_ms"]
after = benchmark_rows[1]["mean_ms"]

print(f"\nSpeedup: {before / after:.2f}x")
print(f"Time reduction: {(1 - after / before):.2%}")

save_csv("cache_benchmark.csv", benchmark_rows)
save_csv("cache_timings.csv", timing_rows)

print("Prediction consistency: PASSED")
print("Cache benchmark: PASSED")
print("Experiment completed.")
print("Results:", OUTPUT)
