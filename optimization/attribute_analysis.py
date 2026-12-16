"""CLIP-based clothing attribute analysis."""

from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np

from PIL import Image

from transformers import CLIPModel, CLIPProcessor


BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    BASE_DIR / "checkpoints" / "clip-vit-base-patch32"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


PATTERNS = [
    "solid color",
    "striped",
    "plaid",
    "floral print",
    "polka dot",
    "graphic print"
]

MATERIALS = [
    "denim",
    "knitted fabric",
    "leather-like material",
    "smooth woven fabric"
]

SLEEVES = [
    "sleeveless",
    "short-sleeved",
    "long-sleeved"
]

STYLES = [
    "casual",
    "business",
    "sporty",
    "streetwear",
    "elegant"
]

CLASS_NAMES = {
    1: "hat",
    3: "sunglasses",
    4: "upper garment",
    5: "skirt",
    6: "pair of trousers",
    7: "dress",
    8: "belt",
    9: "shoe",
    10: "shoe",
    16: "bag",
    17: "scarf"
}


def get_attribute_groups(class_id):

    name = CLASS_NAMES.get(class_id)

    if name is None:
        return {}

    groups = {}

    if class_id in {4, 5, 6, 7, 17}:

        groups["pattern"] = {
            value: f"a photo of a {value} {name}"
            for value in PATTERNS
        }

        groups["material_appearance"] = {
            value: f"a {name} made of {value}"
            for value in MATERIALS
        }

    if class_id in {4, 7}:

        groups["sleeve_length"] = {
            value: f"a {value} {name}"
            for value in SLEEVES
        }

    if class_id == 4:

        groups["garment_type"] = {
            value: f"a photo of a {value}"
            for value in [
                "T-shirt", "shirt", "hoodie",
                "jacket", "blazer", "sweater"
            ]
        }

    if class_id in {5, 7}:

        groups["garment_length"] = {
            value: f"a {name} with {value} length"
            for value in [
                "short", "knee", "midi", "ankle"
            ]
        }

    if class_id == 16:

        groups["bag_type"] = {
            value: f"a photo of a {value}"
            for value in [
                "backpack", "handbag",
                "shoulder bag", "tote bag"
            ]
        }

    return groups


def prepare_region(image, mask, class_id):

    rgb = np.asarray(
        image.convert("RGB"), dtype=np.uint8
    )

    if mask.shape != rgb.shape[:2]:
        raise ValueError("Image and mask size mismatch")

    selected = mask == class_id

    if not selected.any():
        return None

    ys, xs = np.where(selected)

    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1

    crop = rgb[y1:y2, x1:x2].copy()

    local_mask = selected[y1:y2, x1:x2]

    # Replace unrelated pixels with neutral gray.
    crop[~local_mask] = [127, 127, 127]

    item = Image.fromarray(crop)

    # Preserve the original aspect ratio.
    side = max(item.size)

    canvas = Image.new(
        "RGB", (side, side), (127, 127, 127)
    )

    canvas.paste(
        item,
        (
            (side - item.width) // 2,
            (side - item.height) // 2
        )
    )

    return canvas


def rank_attributes(
    labels,
    scores,
    min_score=0.40,
    min_margin=0.10
):
    if len(labels) != len(scores) or not labels:
        raise ValueError("Invalid attribute results")

    if not 0 <= min_score <= 1:
        raise ValueError("Invalid score threshold")

    if not 0 <= min_margin <= 1:
        raise ValueError("Invalid margin threshold")

    ranked = sorted(
        [
            {
                "label": label,
                "score": float(score)
            }
            for label, score in zip(labels, scores)
        ],
        key=lambda item: item["score"],
        reverse=True
    )

    top = ranked[0]

    second = (
        ranked[1]["score"]
        if len(ranked) > 1 else 0.0
    )

    margin = top["score"] - second

    accepted = (
        top["score"] >= min_score
        and margin >= min_margin
    )

    return {
        "top_label": top["label"],
        "top_score": top["score"],
        "margin": margin,
        "status": (
            "accepted" if accepted else "review"
        ),
        "candidates": ranked
    }


class AttributeAnalyzer:

    def __init__(self, device=DEVICE):

        self.device = torch.device(device)

        self.processor = CLIPProcessor.from_pretrained(
            MODEL_DIR,
            local_files_only=True,
            use_fast=False
        )

        self.model = CLIPModel.from_pretrained(
            MODEL_DIR,
            local_files_only=True,
            use_safetensors=False
        ).to(self.device).eval()

        self.text_cache = {}

        self.cache_hits = 0
        self.cache_misses = 0

    @torch.inference_mode()
    def encode_text(self, prompts):

        key = tuple(prompts)

        if key in self.text_cache:

            self.cache_hits += 1

            return self.text_cache[key]

        inputs = self.processor.tokenizer(
            list(prompts),
            padding=True,
            truncation=True,
            return_tensors="pt"
        )

        inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
        }

        features = self.model.get_text_features(
            **inputs
        )

        features = F.normalize(
            features, dim=-1
        )

        self.text_cache[key] = features

        self.cache_misses += 1

        return features

    @torch.inference_mode()
    def encode_image(self, image):

        inputs = self.processor.image_processor(
            images=image.convert("RGB"),
            return_tensors="pt"
        )

        features = self.model.get_image_features(
            pixel_values=inputs["pixel_values"].to(
                self.device
            )
        )

        return F.normalize(
            features, dim=-1
        )

    @torch.inference_mode()
    def predict(
        self,
        image,
        groups,
        min_score=0.40,
        min_margin=0.10
    ):

        if not groups:
            return {}

        image_features = self.encode_image(image)

        results = {}

        for group, candidates in groups.items():

            labels = list(candidates.keys())
            prompts = list(candidates.values())

            text_features = self.encode_text(prompts)

            logits = (
                image_features @ text_features.T
            ) * self.model.logit_scale.exp()

            scores = logits.softmax(
                dim=-1
            )[0].cpu().tolist()

            results[group] = rank_attributes(
                labels,
                scores,
                min_score=min_score,
                min_margin=min_margin
            )

        return results

    def cache_info(self):

        return {
            "entries": len(self.text_cache),
            "hits": self.cache_hits,
            "misses": self.cache_misses
        }

    def clear_cache(self):

        self.text_cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0
