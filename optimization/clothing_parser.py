"""Fine-grained clothing parsing using SegFormer-B2."""

from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np

from PIL import Image

from transformers import (
    SegformerImageProcessor,
    SegformerForSemanticSegmentation
)

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    BASE_DIR / "checkpoints" / "segformer_b2_clothes"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

LABELS = {
    0: "Background",
    1: "Hat",
    2: "Hair",
    3: "Sunglasses",
    4: "Upper-clothes",
    5: "Skirt",
    6: "Pants",
    7: "Dress",
    8: "Belt",
    9: "Left-shoe",
    10: "Right-shoe",
    11: "Face",
    12: "Left-leg",
    13: "Right-leg",
    14: "Left-arm",
    15: "Right-arm",
    16: "Bag",
    17: "Scarf"
}

LABELS_CN = {
    0: "Background",
    1: "\u5e3d\u5b50",
    2: "\u5934\u53d1",
    3: "\u592a\u9633\u955c",
    4: "\u4e0a\u8863",
    5: "\u534a\u8eab\u88d9",
    6: "\u88e4\u5b50",
    7: "\u8fde\u8863\u88d9",
    8: "\u8170\u5e26",
    9: "\u5de6\u978b",
    10: "\u53f3\u978b",
    11: "\u9762\u90e8",
    12: "\u5de6\u817f",
    13: "\u53f3\u817f",
    14: "\u5de6\u81c2",
    15: "\u53f3\u81c2",
    16: "\u5305",
    17: "\u56f4\u5dfe"
}

CLOTHING_IDS = {
    1, 3, 4, 5, 6, 7,
    8, 9, 10, 16, 17
}

PALETTE = np.array([
    [0, 0, 0],
    [234, 179, 8],
    [121, 85, 72],
    [100, 116, 139],
    [37, 99, 235],
    [219, 39, 119],
    [22, 163, 74],
    [147, 51, 234],
    [180, 83, 9],
    [8, 145, 178],
    [13, 148, 136],
    [232, 178, 152],
    [251, 146, 60],
    [253, 186, 116],
    [252, 165, 165],
    [248, 113, 113],
    [220, 38, 38],
    [99, 102, 241]
], dtype=np.uint8)


def load_clothing_parser():

    processor = SegformerImageProcessor.from_pretrained(
        MODEL_DIR,
        local_files_only=True
    )

    model = SegformerForSemanticSegmentation.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
        use_safetensors=True
    )

    actual_labels = {
        int(i): name
        for i, name in model.config.id2label.items()
    }

    if actual_labels != LABELS:
        raise ValueError("Unexpected model label mapping")

    model = model.to(DEVICE).eval()

    return model, processor


@torch.inference_mode()
def parse_clothing(image, model, processor):

    image = image.convert("RGB")

    device = next(model.parameters()).device

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    logits = model(**inputs).logits

    logits = F.interpolate(
        logits,
        size=(image.height, image.width),
        mode="bilinear",
        align_corners=False
    )

    mask = logits.argmax(dim=1)[0]

    return mask.cpu().numpy().astype(np.uint8)


def render_clothing(
    image,
    mask,
    alpha=0.45,
    clothing_only=False
):
    image = image.convert("RGB")

    if mask.shape != (image.height, image.width):
        raise ValueError("Image and mask size mismatch")

    if not 0 <= alpha <= 1:
        raise ValueError("Invalid alpha")

    display_mask = mask.copy()

    if clothing_only:
        display_mask[
            ~np.isin(display_mask, list(CLOTHING_IDS))
        ] = 0

    color_mask = Image.fromarray(
        PALETTE[display_mask]
    )

    blended = Image.blend(
        image, color_mask, alpha
    )

    foreground = Image.fromarray(
        (display_mask != 0).astype(np.uint8) * 255
    )

    overlay = Image.composite(
        blended, image, foreground
    )

    return color_mask, overlay


def clothing_statistics(mask):

    if mask.ndim != 2:
        raise ValueError("Mask must be two-dimensional")

    counts = np.bincount(
        mask.flatten(),
        minlength=len(LABELS)
    )

    foreground_pixels = int(
        np.count_nonzero(mask)
    )

    clothing_pixels = int(
        np.isin(mask, list(CLOTHING_IDS)).sum()
    )

    records = []

    for class_id in sorted(CLOTHING_IDS):

        pixels = int(counts[class_id])

        if pixels == 0:
            continue

        records.append({
            "class_id": class_id,
            "class_name": LABELS[class_id],
            "name_cn": LABELS_CN[class_id],
            "pixels": pixels,
            "image_ratio": pixels / mask.size,
            "foreground_ratio": (
                pixels / foreground_pixels
                if foreground_pixels else 0.0
            ),
            "clothing_ratio": (
                pixels / clothing_pixels
                if clothing_pixels else 0.0
            )
        })

    return sorted(
        records,
        key=lambda item: item["pixels"],
        reverse=True
    )


def extract_clothing_item(image, mask, class_id):

    if class_id not in CLOTHING_IDS:
        raise ValueError("Not a clothing class")

    rgb = np.asarray(
        image.convert("RGB"), dtype=np.uint8
    )

    if mask.shape != rgb.shape[:2]:
        raise ValueError("Image and mask size mismatch")

    alpha = (
        (mask == class_id).astype(np.uint8) * 255
    )

    rgba = np.dstack((rgb, alpha))

    return Image.fromarray(rgba)
