"""Cross-model consistency analysis for Fashion Demo V2.0."""

import math
import numpy as np


def clip_box(box, width, height):
    x1, y1, x2, y2 = box

    x1 = max(0, min(width, math.floor(x1)))
    y1 = max(0, min(height, math.floor(y1)))
    x2 = max(0, min(width, math.ceil(x2)))
    y2 = max(0, min(height, math.ceil(y2)))

    return x1, y1, x2, y2


def analyze_consistency(
    detections,
    mask,
    person_id=15,
    coverage_threshold=0.20
):
    if mask.ndim != 2:
        raise ValueError("Mask must be two-dimensional")

    if not 0 <= coverage_threshold <= 1:
        raise ValueError("Invalid coverage threshold")

    height, width = mask.shape
    person_mask = mask == person_id

    records = []

    for index, item in enumerate(detections):

        if item["class_name"] != "person":
            continue

        x1, y1, x2, y2 = clip_box(
            item["box"], width, height
        )

        area = max(0, x2 - x1) * max(0, y2 - y1)

        pixels = int(np.count_nonzero(
            person_mask[y1:y2, x1:x2]
        )) if area else 0

        coverage = pixels / area if area else 0.0

        records.append({
            "detection_index": index,
            "person_id": len(records) + 1,
            "score": float(item["score"]),
            "box": [x1, y1, x2, y2],
            "box_area": area,
            "person_pixels": pixels,
            "coverage": coverage,
            "status": (
                "invalid_box" if area == 0
                else "review" if coverage < coverage_threshold
                else "consistent"
            )
        })

    return records


def accessory_overlap(accessory_box, person_box):
    ax1, ay1, ax2, ay2 = accessory_box
    px1, py1, px2, py2 = person_box

    area = max(0, ax2 - ax1) * max(0, ay2 - ay1)

    width = max(
        0, min(ax2, px2) - max(ax1, px1)
    )

    height = max(
        0, min(ay2, py2) - max(ay1, py1)
    )

    return width * height / area if area else 0.0


def associate_accessories(
    detections,
    persons,
    overlap_threshold=0.30,
    ambiguity_margin=0.10
):
    records = []

    accessory_classes = {
        "handbag", "backpack", "tie",
        "umbrella", "suitcase"
    }

    for index, item in enumerate(detections):

        if item["class_name"] not in accessory_classes:
            continue

        candidates = []

        for person in persons:

            if person["status"] == "invalid_box":
                continue

            overlap = accessory_overlap(
                item["box"],
                person["box"]
            )

            candidates.append((
                overlap,
                person["person_id"]
            ))

        candidates.sort(reverse=True)

        best_overlap = (
            candidates[0][0] if candidates else 0.0
        )

        matched_id = None
        status = "unmatched"

        if candidates and best_overlap >= overlap_threshold:

            ambiguous = (
                len(candidates) > 1
                and candidates[1][0] >= overlap_threshold
                and best_overlap - candidates[1][0]
                    < ambiguity_margin
            )

            if ambiguous:
                status = "ambiguous"
            else:
                matched_id = candidates[0][1]
                status = "matched"

        records.append({
            "detection_index": index,
            "class_name": item["class_name"],
            "score": float(item["score"]),
            "person_id": matched_id,
            "overlap": best_overlap,
            "status": status
        })

    return records
