"""Adaptive hybrid clothing parsing."""

import numpy as np

from optimization.clothing_parser import parse_clothing
from optimization.roi_parsing import parse_clothing_roi
from optimization.model_cooperation import clip_box


def parse_clothing_adaptive(
    image,
    detections,
    model,
    processor,
    max_rois=3,
    min_score=0.70,
    min_side=32,
    padding=0.15
):
    if max_rois < 0 or min_side < 1:
        raise ValueError("Invalid ROI parameters")

    if not 0 <= min_score <= 1:
        raise ValueError("Invalid confidence threshold")

    width, height = image.size

    full_mask = parse_clothing(
        image, model, processor
    )

    candidates = []

    for item in detections:

        if item["class_name"] != "person":
            continue

        if item["score"] < min_score:
            continue

        x1, y1, x2, y2 = clip_box(
            item["box"], width, height
        )

        bw = x2 - x1
        bh = y2 - y1

        if min(bw, bh) < min_side:
            continue

        area_ratio = bw * bh / (width * height)

        priority = (
            float(item["score"])
            * np.sqrt(area_ratio)
        )

        candidates.append((
            priority,
            item
        ))

    candidates.sort(
        key=lambda row: row[0],
        reverse=True
    )

    selected = [
        item
        for _, item in candidates[:max_rois]
    ]

    if not selected:
        return full_mask, {
            "mode": "full",
            "candidate_count": len(candidates),
            "selected_count": 0,
            "replaced_pixels": 0,
            "changed_pixels": 0,
            "rois": []
        }

    roi_mask, records = parse_clothing_roi(
        image,
        selected,
        model,
        processor,
        padding=padding,
        min_side=min_side
    )

    combined = full_mask.copy()

    valid = roi_mask != 0

    combined[valid] = roi_mask[valid]

    return combined, {
        "mode": "adaptive",
        "candidate_count": len(candidates),
        "selected_count": len(records),
        "replaced_pixels": int(valid.sum()),
        "changed_pixels": int(
            np.count_nonzero(combined != full_mask)
        ),
        "rois": records
    }
