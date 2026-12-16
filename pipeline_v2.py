"""Unified inference pipeline for Fashion Demo V2.0."""

import time
import torch

from detection import (
    load_detector, detect, draw_boxes
)

from segmentation import (
    load_segmenter, segment, render_segmentation
)

from optimization.detection_refine import refine_detections
from optimization.segmentation_refine import refine_mask

from optimization.model_cooperation import (
    analyze_consistency,
    associate_accessories
)

from optimization.clothing_parser import (
    load_clothing_parser,
    parse_clothing,
    render_clothing,
    clothing_statistics
)

from optimization.roi_parsing import parse_clothing_roi
from optimization.adaptive_parsing import parse_clothing_adaptive
from optimization.color_analysis import extract_dominant_colors

from optimization.attribute_analysis import (
    AttributeAnalyzer,
    prepare_region,
    get_attribute_groups
)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(function):
    sync()
    start = time.perf_counter()
    result = function()
    sync()

    return result, (time.perf_counter() - start) * 1000


class FashionPipeline:

    def __init__(self):

        self.detector, self.det_weights = load_detector()

        self.segmenter, self.seg_weights = load_segmenter()

        self.parser, self.processor = load_clothing_parser()

        # Load CLIP only when attribute analysis is requested.
        self.attribute_analyzer = None

        self.person_id = (
            self.seg_weights.meta["categories"].index("person")
        )

    def analyze(
        self,
        image,
        threshold=0.50,
        alpha=0.45,
        parsing_mode="adaptive",
        max_rois=3,
        enable_refinement=True,
        enable_colors=True,
        enable_attributes=True
    ):

        image = image.convert("RGB")

        if parsing_mode not in {"full", "roi", "adaptive"}:
            raise ValueError("Invalid parsing mode")

        timings = {}

        sync()
        total_start = time.perf_counter()

        # 1. Object detection.
        original_detections, timings["detection_ms"] = timed(
            lambda: detect(
                image,
                self.detector,
                self.det_weights,
                threshold=threshold
            )
        )

        # 2. General semantic segmentation.
        original_mask, timings["segmentation_ms"] = timed(
            lambda: segment(
                image,
                self.segmenter,
                self.seg_weights
            )
        )

        # 3. Post-processing.
        def refine():

            if not enable_refinement:
                return (
                    original_detections,
                    [],
                    original_mask,
                    {}
                )

            detections, removed = refine_detections(
                original_detections
            )

            mask, metrics = refine_mask(
                original_mask,
                person_id=self.person_id
            )

            return detections, removed, mask, metrics

        refined, timings["refinement_ms"] = timed(refine)

        detections, removed, mask, mask_metrics = refined

        # 4. Cross-model cooperation.
        def cooperate():

            persons = analyze_consistency(
                detections,
                mask,
                person_id=self.person_id
            )

            accessories = associate_accessories(
                detections, persons
            )

            return persons, accessories

        cooperation, timings["cooperation_ms"] = timed(
            cooperate
        )

        persons, accessories = cooperation

        # 5. Fine-grained clothing parsing.
        def parse():

            if parsing_mode == "full":

                result = parse_clothing(
                    image,
                    self.parser,
                    self.processor
                )

                return result, {
                    "mode": "full",
                    "selected_count": 0
                }

            if parsing_mode == "roi":

                result, records = parse_clothing_roi(
                    image,
                    detections,
                    self.parser,
                    self.processor
                )

                if not records or not result.any():

                    result = parse_clothing(
                        image,
                        self.parser,
                        self.processor
                    )

                    return result, {
                        "mode": "full_fallback",
                        "selected_count": len(records)
                    }

                return result, {
                    "mode": "roi",
                    "selected_count": len(records),
                    "rois": records
                }

            return parse_clothing_adaptive(
                image,
                detections,
                self.parser,
                self.processor,
                max_rois=max_rois
            )

        parsing, timings["clothing_parsing_ms"] = timed(parse)

        clothing_mask, parsing_info = parsing

        clothes = clothing_statistics(clothing_mask)

        # 6. Color analysis.
        def analyze_colors():

            if not enable_colors:
                return

            for item in clothes:

                if item["pixels"] < 100:
                    continue

                item["colors"] = extract_dominant_colors(
                    image,
                    clothing_mask,
                    person_id=item["class_id"],
                    k=3
                )

        _, timings["color_analysis_ms"] = timed(
            analyze_colors
        )

        # 7. Load CLIP lazily.
        timings["clip_loading_ms"] = 0.0

        if (
            enable_attributes
            and self.attribute_analyzer is None
        ):

            analyzer, elapsed = timed(
                AttributeAnalyzer
            )

            self.attribute_analyzer = analyzer
            timings["clip_loading_ms"] = elapsed

        # 8. Attribute analysis.
        def analyze_attributes():

            if not enable_attributes:
                return

            for item in clothes:

                if item["pixels"] < 100:
                    continue

                groups = get_attribute_groups(
                    item["class_id"]
                )

                if not groups:
                    continue

                region = prepare_region(
                    image,
                    clothing_mask,
                    item["class_id"]
                )

                if region is None:
                    continue

                item["attributes"] = (
                    self.attribute_analyzer.predict(
                        region, groups
                    )
                )

        _, timings["attribute_analysis_ms"] = timed(
            analyze_attributes
        )

        # 9. Visualization.
        def render():

            detection_image = draw_boxes(
                image, detections
            )

            _, segmentation_overlay = render_segmentation(
                image, mask, alpha=alpha
            )

            fusion_image = draw_boxes(
                segmentation_overlay,
                detections
            )

            clothing_color_mask, clothing_overlay = (
                render_clothing(
                    image,
                    clothing_mask,
                    alpha=alpha,
                    clothing_only=True
                )
            )

            return {
                "detection": detection_image,
                "segmentation": segmentation_overlay,
                "fusion": fusion_image,
                "clothing_mask": clothing_color_mask,
                "clothing_overlay": clothing_overlay
            }

        images, timings["rendering_ms"] = timed(render)

        sync()

        timings["total_ms"] = (
            time.perf_counter() - total_start
        ) * 1000

        gpu_memory = {}

        if torch.cuda.is_available():

            gpu_memory = {
                "allocated_mb": (
                    torch.cuda.memory_allocated() / 1024**2
                ),
                "reserved_mb": (
                    torch.cuda.memory_reserved() / 1024**2
                )
            }

        return {
            "detections": detections,
            "original_detection_count": len(original_detections),
            "removed_detections": removed,
            "persons": persons,
            "accessories": accessories,
            "mask_metrics": mask_metrics,
            "clothing": clothes,
            "parsing_info": parsing_info,
            "timings": timings,
            "gpu_memory": gpu_memory,
            "images": images,
            "segmentation_mask": mask,
            "clothing_class_mask": clothing_mask
        }
