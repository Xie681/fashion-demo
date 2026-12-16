"""Semantic segmentation post-processing for Fashion Demo V2.0."""

import cv2
import numpy as np


def refine_mask(
    mask,
    person_id=15,
    kernel_size=3,
    min_area_ratio=0.0001,
    use_opening=True,
    use_closing=True,
    use_components=True
):
    if mask.ndim != 2:
        raise ValueError("Mask must be two-dimensional")

    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd number")

    if not 0 <= min_area_ratio <= 1:
        raise ValueError("Invalid minimum area ratio")

    original = (mask == person_id).astype(np.uint8)
    binary = original.copy()

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    if use_opening:
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, kernel
        )

    if use_closing:
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE, kernel
        )

    removed_components = 0

    min_area = max(
        1, int(mask.size * min_area_ratio)
    )

    if use_components:
        count, labels, stats, _ = (
            cv2.connectedComponentsWithStats(
                binary, connectivity=8
            )
        )

        cleaned = np.zeros_like(binary)

        for index in range(1, count):
            area = stats[index, cv2.CC_STAT_AREA]

            if area >= min_area:
                cleaned[labels == index] = 1
            else:
                removed_components += 1

        binary = cleaned

    refined = mask.copy()

    # Remove rejected person pixels.
    refined[
        (original == 1) & (binary == 0)
    ] = 0

    # Expand only into background pixels.
    # Preserve other semantic categories.
    refined[
        (binary == 1) & (mask == 0)
    ] = person_id

    final = refined == person_id

    metrics = {
        "before_pixels": int(original.sum()),
        "after_pixels": int(final.sum()),
        "added_pixels": int(np.count_nonzero(
            final & (original == 0)
        )),
        "removed_pixels": int(np.count_nonzero(
            (original == 1) & ~final
        )),
        "removed_components": removed_components,
        "min_area": min_area
    }

    return refined, metrics
