import sys
import csv
import json
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from detection import load_detector, detect, draw_boxes
from segmentation import (
    load_segmenter,
    segment,
    render_segmentation
)

from optimization.detection_refine import refine_detections
from optimization.segmentation_refine import refine_mask

from optimization.model_cooperation import (
    analyze_consistency,
    associate_accessories
)

OUTPUT_DIR = BASE_DIR / "experiments" / "cooperation_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading detection model...")
detector, det_weights = load_detector()

print("Loading segmentation model...")
segmenter, seg_weights = load_segmenter()

person_id = seg_weights.meta["categories"].index("person")

summary = []
person_records = []
accessory_records = []

for image_path in sorted((BASE_DIR / "examples").glob("*.jpg")):

    print("\n" + "=" * 60)
    print("Image:", image_path.name)

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    original_detections = detect(
        image, detector, det_weights, threshold=0.5
    )

    detections, removed = refine_detections(
        original_detections,
        iou_threshold=0.45,
        containment_threshold=0.85,
        person_iou_threshold=0.60
    )

    original_mask = segment(
        image, segmenter, seg_weights
    )

    mask, mask_metrics = refine_mask(
        original_mask,
        person_id=person_id,
        kernel_size=3,
        min_area_ratio=0.0001
    )

    persons = analyze_consistency(
        detections,
        mask,
        person_id=person_id,
        coverage_threshold=0.20
    )

    accessories = associate_accessories(
        detections,
        persons,
        overlap_threshold=0.30,
        ambiguity_margin=0.10
    )

    _, overlay = render_segmentation(
        image, mask, alpha=0.45
    )

    fusion = draw_boxes(overlay, detections)

    draw = ImageDraw.Draw(fusion)

    font_size = max(
        16, int(min(image.size) * 0.022)
    )

    font = ImageFont.load_default(size=font_size)

    print("Person analysis:")

    for person in persons:

        pid = person["person_id"]
        coverage = person["coverage"]
        status = person["status"]

        print(
            f"P{pid}: "
            f"score={person['score']:.4f} "
            f"coverage={coverage:.2%} "
            f"status={status}"
        )

        person_records.append({
            "image": image_path.name,
            **person
        })

        if status == "invalid_box":
            continue

        x1, y1, x2, y2 = person["box"]

        color = (
            "#FF8800" if status == "review"
            else "#0055CC"
        )

        text = f"P{pid} | {coverage:.1%}"

        if status == "review":
            text += " REVIEW"

        left, top, right, bottom = draw.textbbox(
            (0, 0), text, font=font
        )

        tw = right - left + 8
        th = bottom - top + 8

        tx = max(
            0, min(x1, image.width - tw)
        )

        ty = max(
            0, min(y1 + 5, image.height - th)
        )

        draw.rectangle(
            (tx, ty, tx + tw, ty + th),
            fill=color
        )

        draw.text(
            (tx + 4 - left, ty + 4 - top),
            text,
            fill="white",
            font=font
        )

    print("Accessory analysis:")

    for item in accessories:

        print(
            f"{item['class_name']}: "
            f"person={item['person_id']} "
            f"overlap={item['overlap']:.2%} "
            f"status={item['status']}"
        )

        accessory_records.append({
            "image": image_path.name,
            **item
        })

    review_count = sum(
        p["status"] == "review"
        for p in persons
    )

    consistent_count = sum(
        p["status"] == "consistent"
        for p in persons
    )

    matched_count = sum(
        a["status"] == "matched"
        for a in accessories
    )

    ambiguous_count = sum(
        a["status"] == "ambiguous"
        for a in accessories
    )

    unmatched_count = sum(
        a["status"] == "unmatched"
        for a in accessories
    )

    summary.append({
        "image": image_path.name,
        "detections_before": len(original_detections),
        "detections_after": len(detections),
        "persons": len(persons),
        "consistent": consistent_count,
        "review": review_count,
        "invalid_boxes": sum(
            p["status"] == "invalid_box"
            for p in persons
        ),
        "accessories": len(accessories),
        "matched": matched_count,
        "ambiguous": ambiguous_count,
        "unmatched": unmatched_count
    })

    fusion.save(
        OUTPUT_DIR / f"{image_path.stem}_cooperation.png"
    )

    details = {
        "image": image_path.name,
        "persons": persons,
        "accessories": accessories,
        "removed_detections": removed,
        "mask_metrics": mask_metrics
    }

    with (
        OUTPUT_DIR / f"{image_path.stem}_details.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(
            details, f,
            ensure_ascii=False,
            indent=2
        )

    print("Persons:", len(persons))
    print("Review required:", review_count)
    print("Matched accessories:", matched_count)
    print("Ambiguous accessories:", ambiguous_count)


def save_csv(filename, records):

    if not records:
        return

    with (OUTPUT_DIR / filename).open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)


if not summary:
    raise RuntimeError("No test images found")

save_csv("summary.csv", summary)
save_csv("persons.csv", person_records)
save_csv("accessories.csv", accessory_records)

print("\nExperiment completed.")
print("Results:", OUTPUT_DIR)
