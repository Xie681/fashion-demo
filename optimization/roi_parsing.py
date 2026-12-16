"""Detection-guided clothing parsing."""

import math
import numpy as np

from optimization.clothing_parser import parse_clothing


def parse_clothing_roi(
    image,
    detections,
    model,
    processor,
    padding=0.15,
    min_side=24
):
    if padding < 0 or min_side < 1:
        raise ValueError("Invalid ROI parameters")

    width, height = image.size

    combined = np.zeros(
        (height, width), dtype=np.uint8
    )

    records = []

    persons = sorted(
        [
            item for item in detections
            if item["class_name"] == "person"
        ],
        key=lambda item: item["score"],
        reverse=True
    )

    for person in persons:

        x1, y1, x2, y2 = person["box"]

        bw = x2 - x1
        bh = y2 - y1

        if bw <= 0 or bh <= 0:
            continue

        px = bw * padding
        py = bh * padding

        left = max(0, math.floor(x1 - px))
        top = max(0, math.floor(y1 - py))

        right = min(width, math.ceil(x2 + px))
        bottom = min(height, math.ceil(y2 + py))

        if right - left < min_side:
            continue

        if bottom - top < min_side:
            continue

        crop = image.crop(
            (left, top, right, bottom)
        )

        local_mask = parse_clothing(
            crop, model, processor
        )

        target = combined[
            top:bottom, left:right
        ]

        # Keep higher-confidence person results
        # when multiple foreground masks overlap.
        valid = (
            (local_mask != 0)
            & (target == 0)
        )

        target[valid] = local_mask[valid]

        records.append({
            "person_id": len(records) + 1,
            "score": float(person["score"]),
            "roi": [left, top, right, bottom],
            "roi_width": right - left,
            "roi_height": bottom - top,
            "foreground_pixels": int(
                np.count_nonzero(local_mask)
            ),
            "merged_pixels": int(
                np.count_nonzero(valid)
            )
        })

    return combined, records
