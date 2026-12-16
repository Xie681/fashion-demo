"""System-level benchmarks for Fashion Vision V2.0."""

import csv
import gc
import json
import time
import hashlib
import platform
import sys

from pathlib import Path
from datetime import datetime

import numpy as np
import torch

from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from pipeline_v2 import FashionPipeline


OUTPUT = (
    BASE / "experiments" / "system_benchmark"
    / datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUTPUT.mkdir(parents=True, exist_ok=True)

REPEATS = 10
ABLATION_REPEATS = 5
STABILITY_RUNS = 100

MODES = ["full", "roi", "adaptive"]

CUDA = torch.cuda.is_available()

CONFIG = {
    "threshold": 0.50,
    "alpha": 0.45,
    "max_rois": 3,
    "enable_refinement": True,
    "enable_colors": True,
    "enable_attributes": True
}


def sync():

    if CUDA:
        torch.cuda.synchronize()


def memory():

    if not CUDA:
        return {
            "allocated_mb": 0,
            "reserved_mb": 0,
            "peak_mb": 0
        }

    return {
        "allocated_mb":
            torch.cuda.memory_allocated() / 1024**2,

        "reserved_mb":
            torch.cuda.memory_reserved() / 1024**2,

        "peak_mb":
            torch.cuda.max_memory_allocated() / 1024**2
    }


def save_csv(name, rows):

    if not rows:
        return

    fields = list(dict.fromkeys(
        key for row in rows for key in row
    ))

    with (OUTPUT / name).open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def save_json(name, data):

    with (OUTPUT / name).open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            data, f,
            ensure_ascii=False,
            indent=2
        )


def mask_hash(mask):

    return hashlib.sha256(
        np.ascontiguousarray(mask).tobytes()
    ).hexdigest()


def attribute_signature(result):

    records = []

    for item in result["clothing"]:

        for group, prediction in sorted(
            item.get("attributes", {}).items()
        ):

            records.append((
                item["class_id"],
                group,
                prediction["top_label"],
                prediction["status"]
            ))

    return sorted(records)


def attribute_scores(result):

    scores = {}

    for item in result["clothing"]:

        for group, prediction in item.get(
            "attributes", {}
        ).items():

            for candidate in prediction["candidates"]:

                key = (
                    item["class_id"],
                    group,
                    candidate["label"]
                )

                scores[key] = float(candidate["score"])

    return scores


def run_once(pipeline, image, mode, overrides=None):

    options = CONFIG.copy()

    if overrides:
        options.update(overrides)

    sync()

    if CUDA:
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    result = pipeline.analyze(
        image,
        parsing_mode=mode,
        **options
    )

    sync()

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    assert result["clothing_class_mask"].shape == (
        image.height, image.width
    )

    assert result["segmentation_mask"].shape == (
        image.height, image.width
    )

    assert result["clothing_class_mask"].dtype == np.uint8

    assert np.max(result["clothing_class_mask"]) <= 17

    assert sum(
        item["pixels"]
        for item in result["clothing"]
    ) == int(np.isin(
        result["clothing_class_mask"],
        [1, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17]
    ).sum())

    if not options["enable_colors"]:

        assert not any(
            item.get("colors")
            for item in result["clothing"]
        )

    if not options["enable_attributes"]:

        assert not any(
            item.get("attributes")
            for item in result["clothing"]
        )

    if not options["enable_refinement"]:

        assert not result["removed_detections"]

        assert len(result["detections"]) == (
            result["original_detection_count"]
        )

    row = {
        "requested_mode": mode,

        "actual_mode":
            result["parsing_info"]["mode"],

        "roi_count":
            result["parsing_info"].get(
                "selected_count", 0
            ),

        "persons": len(result["persons"]),

        "detections": len(result["detections"]),

        "removed_detections":
            len(result["removed_detections"]),

        "clothing_classes":
            len(result["clothing"]),

        "main_classes": sum(
            item["pixels"] >= 100
            for item in result["clothing"]
        ),

        "clothing_pixels": sum(
            item["pixels"]
            for item in result["clothing"]
        ),

        "color_classes": sum(
            bool(item.get("colors"))
            for item in result["clothing"]
        ),

        "attribute_count": sum(
            len(item.get("attributes", {}))
            for item in result["clothing"]
        ),

        "wall_ms": elapsed,

        **result["timings"],

        **memory()
    }

    return result, row


def summarize(rows, keys):

    groups = {}

    for row in rows:

        key = tuple(row[k] for k in keys)

        groups.setdefault(key, []).append(row)

    output = []

    for key, records in groups.items():

        values = np.array([
            r["wall_ms"] for r in records
        ])

        item = dict(zip(keys, key))

        item.update({
            "repeats": len(records),
            "mean_ms": float(values.mean()),
            "std_ms": float(values.std(ddof=1))
                if len(values) > 1 else 0.0,
            "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)),
            "min_ms": float(values.min()),
            "max_ms": float(values.max()),
            "peak_mb": max(
                r["peak_mb"] for r in records
            )
        })

        for field in [
            "persons",
            "detections",
            "removed_detections",
            "clothing_classes",
            "main_classes",
            "clothing_pixels",
            "attribute_count",
            "color_classes",
            "clothing_parsing_ms",
            "attribute_analysis_ms"
        ]:

            item[field + "_mean"] = float(
                np.mean([r[field] for r in records])
            )

        output.append(item)

    return output


images = {}

for name in [
    "test2.jpg",
    "test3.jpg",
    "test4.jpg",
    "test5.jpg"
]:

    with Image.open(BASE / "examples" / name) as source:

        images[name] = ImageOps.exif_transpose(
            source
        ).convert("RGB")


environment = {
    "python": sys.version,
    "platform": platform.platform(),
    "torch": torch.__version__,
    "cuda": CUDA,
    "torch_cuda_version": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0)
        if CUDA else "CPU",
    "gpu_total_mb":
        torch.cuda.get_device_properties(0).total_memory
        / 1024**2 if CUDA else 0,
    "config": CONFIG,
    "repeats": REPEATS,
    "ablation_repeats": ABLATION_REPEATS,
    "stability_runs": STABILITY_RUNS
}

save_json("environment.json", environment)

print("Results:", OUTPUT)

print("\nLoading pipeline...")

sync()
start = time.perf_counter()

pipeline = FashionPipeline()

sync()

print(
    "Initial model loading:",
    round((time.perf_counter() - start) * 1000, 2),
    "ms"
)


# Warm up all models and populate the text cache.

print("\nGPU warm-up...")

for name, image in images.items():

    for mode in MODES:

        result, _ = run_once(
            pipeline, image, mode
        )

        del result

    print(name, "warm-up: PASSED")


# E01: Full-system performance comparison.
# E04: Repeated prediction consistency.

print("\nE01: System performance benchmark")

performance = []
consistency = []

rng = np.random.default_rng(42)

cases = [
    (name, mode)
    for name in images
    for mode in MODES
]

references = {}

for repeat in range(1, REPEATS + 1):

    for index in rng.permutation(len(cases)):

        name, mode = cases[int(index)]

        result, row = run_once(
            pipeline, images[name], mode
        )

        row.update({
            "image": name,
            "repeat": repeat
        })

        performance.append(row)

        current_mask = result["clothing_class_mask"]

        signature = attribute_signature(result)

        scores = attribute_scores(result)

        key = (name, mode)

        if key not in references:

            references[key] = {
                "mask": current_mask.copy(),
                "seg_hash": mask_hash(
                    result["segmentation_mask"]
                ),
                "attributes": signature,
                "scores": scores
            }

        reference = references[key]

        same_pixels = float(np.mean(
            reference["mask"] == current_mask
        ))

        union = np.count_nonzero(
            (reference["mask"] != 0)
            | (current_mask != 0)
        )

        changed = np.count_nonzero(
            reference["mask"] != current_mask
        )

        score_keys_match = (
            scores.keys()
            == reference["scores"].keys()
        )

        score_delta = None

        if score_keys_match:

            score_delta = max([
                abs(scores[k] - reference["scores"][k])
                for k in scores
            ], default=0.0)

        consistency.append({
            "image": name,
            "mode": mode,
            "repeat": repeat,
            "mask_exact_match": changed == 0,
            "pixel_agreement": same_pixels,
            "foreground_agreement":
                1.0 - changed / union
                if union else 1.0,
            "changed_pixels": int(changed),
            "segmentation_exact_match":
                mask_hash(result["segmentation_mask"])
                == reference["seg_hash"],
            "attribute_label_match":
                signature == reference["attributes"],
            "attribute_score_keys_match":
                score_keys_match,
            "max_attribute_score_delta":
                score_delta
        })

        del result

    save_csv("performance_raw.csv", performance)
    save_csv("consistency.csv", consistency)

    print(
        f"E01 round {repeat}/{REPEATS}: PASSED",
        flush=True
    )


performance_summary = summarize(
    performance,
    ["image", "requested_mode"]
)

save_csv(
    "performance_summary.csv",
    performance_summary
)


# E02: Module ablation benchmark.

print("\nE02: Module ablation benchmark")

ablations = {
    "Complete": {},
    "Without_refinement": {
        "enable_refinement": False
    },
    "Without_colors": {
        "enable_colors": False
    },
    "Without_attributes": {
        "enable_attributes": False
    }
}

ablation_rows = []

for repeat in range(1, ABLATION_REPEATS + 1):

    cases = [
        (name, variant)
        for name in images
        for variant in ablations
    ]

    for index in rng.permutation(len(cases)):

        name, variant = cases[int(index)]

        result, row = run_once(
            pipeline,
            images[name],
            "adaptive",
            ablations[variant]
        )

        row.update({
            "image": name,
            "variant": variant,
            "repeat": repeat
        })

        ablation_rows.append(row)

        del result

    save_csv("ablation_raw.csv", ablation_rows)

    print(
        f"E02 round {repeat}/{ABLATION_REPEATS}: PASSED",
        flush=True
    )


save_csv(
    "ablation_summary.csv",
    summarize(
        ablation_rows,
        ["image", "variant"]
    )
)


# E03: Long-running stability benchmark.

print("\nE03: Continuous inference stability")

stability = []

gc.collect()
sync()

baseline = memory()

names = list(images)

for index in range(STABILITY_RUNS):

    name = names[index % len(names)]

    try:

        result, row = run_once(
            pipeline,
            images[name],
            "adaptive"
        )

        del result

        row.update({
            "run": index + 1,
            "image": name,
            "status": "PASSED",
            "error": ""
        })

    except Exception as exc:

        row = {
            "run": index + 1,
            "image": name,
            "status": "FAILED",
            "error": repr(exc)
        }

    row.update({
        "post_allocated_mb":
            memory()["allocated_mb"],

        "post_reserved_mb":
            memory()["reserved_mb"]
    })

    stability.append(row)

    save_csv("stability_raw.csv", stability)

    if (index + 1) % 10 == 0:

        print(
            f"E03 {index + 1}/{STABILITY_RUNS}",
            row["status"],
            flush=True
        )

    if row["status"] == "FAILED":

        print("Failure:", row["error"])
        print("Stopping stability benchmark.")
        break


gc.collect()
sync()

final_memory = memory()

passed = [
    row for row in stability
    if row["status"] == "PASSED"
]

stability_summary = {
    "planned_runs": STABILITY_RUNS,
    "completed_attempts": len(stability),
    "passed_runs": len(passed),
    "failed_runs": len(stability) - len(passed),
    "success_rate":
        len(passed) / len(stability)
        if stability else 0.0,
    "completion_rate":
        len(stability) / STABILITY_RUNS,
    "baseline_allocated_mb":
        baseline["allocated_mb"],
    "final_allocated_mb":
        final_memory["allocated_mb"],
    "allocated_change_mb":
        final_memory["allocated_mb"]
        - baseline["allocated_mb"],
    "baseline_reserved_mb":
        baseline["reserved_mb"],
    "final_reserved_mb":
        final_memory["reserved_mb"],
    "maximum_peak_mb":
        max([row["peak_mb"] for row in passed],
            default=0.0)
}

if passed:

    values = [
        row["wall_ms"] for row in passed
    ]

    stability_summary.update({
        "mean_ms": float(np.mean(values)),
        "std_ms": float(np.std(values, ddof=1))
            if len(values) > 1 else 0.0,
        "p95_ms": float(np.percentile(values, 95))
    })


save_json(
    "stability_summary.json",
    stability_summary
)

print("\n" + "=" * 60)
print("Performance runs:", len(performance))
print("Ablation runs:", len(ablation_rows))
print("Stability runs:", len(stability))
print("Stability passed:", len(passed))

print(
    "Exact clothing mask matches:",
    sum(r["mask_exact_match"] for r in consistency),
    "/", len(consistency)
)

print(
    "Attribute label matches:",
    sum(r["attribute_label_match"] for r in consistency),
    "/", len(consistency)
)

print(
    json.dumps(stability_summary, indent=2)
)

if len(passed) == STABILITY_RUNS:
    print("System benchmark: PASSED")
else:
    print("System benchmark: INCOMPLETE OR FAILED")

print("Results:", OUTPUT)
