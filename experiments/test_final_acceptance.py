import ast
import io
import csv
import json
import sys
import time
import zipfile
import traceback

from pathlib import Path

import numpy as np
import torch

from PIL import Image, ImageOps, UnidentifiedImageError

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from pipeline_v2 import FashionPipeline

INPUT = BASE / "experiments" / "edge_cases" / "inputs"
OUTPUT = BASE / "experiments" / "edge_cases" / "results"

OUTPUT.mkdir(parents=True, exist_ok=True)

records = []


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def record(name, status, **details):

    row = {
        "test": name,
        "status": status,
        **details
    }

    records.append(row)

    print(name, status, details, flush=True)


def load_image(path):

    with Image.open(path) as source:

        return ImageOps.exif_transpose(
            source
        ).convert("RGB")


def analyze(pipeline, image):

    sync()

    start = time.perf_counter()

    result = pipeline.analyze(
        image,
        threshold=0.50,
        alpha=0.45,
        parsing_mode="adaptive",
        max_rois=3,
        enable_refinement=True,
        enable_colors=True,
        enable_attributes=True
    )

    sync()

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    return result, elapsed


def validate_result(result, image):

    expected = (image.height, image.width)

    mask = result["clothing_class_mask"]

    assert mask.shape == expected
    assert mask.dtype == np.uint8
    assert mask.min() >= 0
    assert mask.max() <= 17

    assert result["segmentation_mask"].shape == expected

    assert sum(
        item["pixels"]
        for item in result["clothing"]
    ) == int(np.isin(
        mask,
        [1, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17]
    ).sum())


required = [
    "white.png",
    "black.png",
    "noise.png",
    "tiny.png",
    "large.jpg",
    "grayscale.png",
    "transparent.png",
    "corrupted.jpg",
    "no_person.png"
]

for name in required:

    assert (INPUT / name).is_file(), (
        f"Missing test image: {name}"
    )


print("Loading pipeline...")

pipeline = FashionPipeline()

reference_image = load_image(
    BASE / "examples" / "test4.jpg"
)

warmup, _ = analyze(
    pipeline, reference_image
)

del warmup

print("Warm-up: PASSED")


# T01-T07 and T09: valid edge-case images.

for name in required:

    if name == "corrupted.jpg":
        continue

    try:

        image = load_image(INPUT / name)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        result, elapsed = analyze(
            pipeline, image
        )

        validate_result(result, image)

        mode = result["parsing_info"]["mode"]

        persons = len(result["persons"])

        fallback_verified = None

        if persons == 0:

            fallback_verified = (
                mode in ("full", "full_fallback")
            )

            assert fallback_verified, (
                f"Unexpected fallback mode: {mode}"
            )

        peak = (
            torch.cuda.max_memory_allocated()
            / 1024**2
            if torch.cuda.is_available()
            else 0
        )

        result["images"]["clothing_overlay"].save(
            OUTPUT / f"{Path(name).stem}_overlay.png"
        )

        record(
            name,
            "PASSED",
            width=image.width,
            height=image.height,
            persons=persons,
            clothing_classes=len(result["clothing"]),
            mode=mode,
            fallback_verified=fallback_verified,
            elapsed_ms=round(elapsed, 3),
            peak_mb=round(peak, 3)
        )

        del result

    except Exception as exc:

        record(
            name,
            "FAILED",
            error=repr(exc)
        )

        traceback.print_exc()


# T08: corrupted image rejection.

try:

    load_image(INPUT / "corrupted.jpg")

except (UnidentifiedImageError, OSError) as exc:

    record(
        "corrupted.jpg",
        "PASSED",
        error_type=type(exc).__name__,
        rejected=True
    )

else:

    record(
        "corrupted.jpg",
        "FAILED",
        error="Invalid image was accepted"
    )


# Verify that normal inference still works.

try:

    result, elapsed = analyze(
        pipeline, reference_image
    )

    validate_result(result, reference_image)

    record(
        "normal_image_recovery",
        "PASSED",
        elapsed_ms=round(elapsed, 3)
    )

except Exception as exc:

    record(
        "normal_image_recovery",
        "FAILED",
        error=repr(exc)
    )

    raise


# Extract actual export functions without starting Streamlit.

source = (
    BASE / "app_v2.py"
).read_text(encoding="utf-8-sig")

tree = ast.parse(source)

names = {
    "image_bytes",
    "report_data",
    "export_zip"
}

functions = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in names
]

assert {
    node.name for node in functions
} == names

module = ast.Module(
    body=functions,
    type_ignores=[]
)

namespace = {
    "io": io,
    "json": json,
    "zipfile": zipfile,
    "np": np,
    "Image": Image,
    "Path": Path
}

exec(
    compile(module, "app_v2_exports", "exec"),
    namespace
)

image_bytes = namespace["image_bytes"]
report_data = namespace["report_data"]
export_zip = namespace["export_zip"]


# T10: PNG export.

try:

    data = image_bytes(
        result["images"]["clothing_overlay"]
    )

    with Image.open(io.BytesIO(data)) as exported:

        assert exported.format == "PNG"
        assert exported.size == reference_image.size

        exported.load()

    (OUTPUT / "clothing_overlay.png").write_bytes(data)

    record(
        "PNG_export",
        "PASSED",
        bytes=len(data)
    )

except Exception as exc:

    record(
        "PNG_export",
        "FAILED",
        error=repr(exc)
    )


# T11: JSON export.

try:

    report = report_data(result)

    data = json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
        allow_nan=False
    )

    decoded = json.loads(data)

    assert isinstance(decoded, dict)
    assert decoded

    (OUTPUT / "fashion_report.json").write_text(
        data, encoding="utf-8"
    )

    record(
        "JSON_export",
        "PASSED",
        fields=list(decoded.keys())
    )

except Exception as exc:

    record(
        "JSON_export",
        "FAILED",
        error=repr(exc)
    )


# T12: ZIP export.

try:

    data = export_zip(result)

    if isinstance(data, io.BytesIO):
        data = data.getvalue()

    png_count = 0
    json_count = 0
    npy_count = 0

    with zipfile.ZipFile(io.BytesIO(data)) as archive:

        assert archive.testzip() is None

        members = archive.namelist()

        assert members

        for name in members:

            content = archive.read(name)

            if name.lower().endswith(".png"):

                with Image.open(
                    io.BytesIO(content)
                ) as exported:

                    exported.load()

                png_count += 1

            elif name.lower().endswith(".json"):

                json.loads(content.decode("utf-8-sig"))

                json_count += 1

            elif name.lower().endswith(".npy"):

                array = np.load(
                    io.BytesIO(content),
                    allow_pickle=False
                )

                assert array.shape == (
                    reference_image.height,
                    reference_image.width
                )

                npy_count += 1

        assert png_count > 0
        assert json_count > 0

    (OUTPUT / "fashion_v2_results.zip").write_bytes(data)

    record(
        "ZIP_export",
        "PASSED",
        files=len(members),
        png_files=png_count,
        json_files=json_count,
        npy_files=npy_count,
        members=members
    )

except Exception as exc:

    record(
        "ZIP_export",
        "FAILED",
        error=repr(exc)
    )


# Save final acceptance records.

fields = list(dict.fromkeys(
    key
    for row in records
    for key in row
))

with (OUTPUT / "acceptance.csv").open(
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=fields
    )

    writer.writeheader()
    writer.writerows(records)


passed = sum(
    row["status"] == "PASSED"
    for row in records
)

summary = {
    "total": len(records),
    "passed": passed,
    "failed": len(records) - passed,
    "records": records
}

(OUTPUT / "acceptance.json").write_text(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n" + "=" * 60)

print("Total:", len(records))
print("Passed:", passed)
print("Failed:", len(records) - passed)

if passed == len(records):
    print("Final acceptance: PASSED")
else:
    print("Final acceptance: FAILED")

print("Results:", OUTPUT)

sys.exit(0 if passed == len(records) else 1)
