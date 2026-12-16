"""Dominant color analysis for Fashion Demo V2.0."""

import cv2
import numpy as np


def extract_dominant_colors(
    image,
    mask,
    person_id=15,
    k=5,
    max_samples=20000,
    seed=42
):
    if k < 1 or max_samples < 1:
        raise ValueError("Invalid clustering parameters")

    rgb = np.asarray(
        image.convert("RGB"), dtype=np.uint8
    )

    if mask.shape != rgb.shape[:2]:
        raise ValueError("Image and mask size mismatch")

    pixels = rgb[mask == person_id]

    total_pixels = len(pixels)

    if total_pixels == 0:
        return []

    rng = np.random.default_rng(seed)

    if total_pixels > max_samples:
        indices = rng.choice(
            total_pixels,
            size=max_samples,
            replace=False
        )
        samples = pixels[indices]
    else:
        samples = pixels

    unique_count = len(
        np.unique(samples, axis=0)
    )

    actual_k = min(k, len(samples), unique_count)

    lab = cv2.cvtColor(
        samples.reshape(-1, 1, 3).astype(np.float32) / 255.0,
        cv2.COLOR_RGB2LAB
    ).reshape(-1, 3)

    criteria = (
        cv2.TERM_CRITERIA_EPS
        + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        0.1
    )

    cv2.setRNGSeed(seed)

    _, labels, centers = cv2.kmeans(
        lab,
        actual_k,
        None,
        criteria,
        5,
        cv2.KMEANS_PP_CENTERS
    )

    counts = np.bincount(
        labels.flatten(),
        minlength=actual_k
    )

    rgb_centers = cv2.cvtColor(
        centers.reshape(-1, 1, 3),
        cv2.COLOR_LAB2RGB
    ).reshape(-1, 3)

    rgb_centers = np.clip(
        np.rint(rgb_centers * 255),
        0,
        255
    ).astype(np.uint8)

    results = []

    for index in np.argsort(-counts):

        r, g, b = map(int, rgb_centers[index])

        results.append({
            "rgb": [r, g, b],
            "hex": f"#{r:02X}{g:02X}{b:02X}",
            "count": int(counts[index]),
            "ratio": float(counts[index] / len(samples)),
            "sample_pixels": len(samples),
            "region_pixels": total_pixels
        })

    return results
