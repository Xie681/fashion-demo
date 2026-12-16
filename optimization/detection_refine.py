"""Detection post-processing for Fashion Demo V2.0."""


def box_overlap(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    width = max(0, min(ax2, bx2) - max(ax1, bx1))
    height = max(0, min(ay2, by2) - max(ay1, by1))

    intersection = width * height
    union = area_a + area_b - intersection
    smaller = min(area_a, area_b)

    iou = intersection / union if union > 0 else 0.0
    containment = intersection / smaller if smaller > 0 else 0.0

    return iou, containment


def refine_detections(
    detections,
    iou_threshold=0.45,
    containment_threshold=0.85,
    use_containment=True,
    person_iou_threshold=0.60
):
    for threshold in (
        iou_threshold,
        containment_threshold,
        person_iou_threshold
    ):
        if not 0 < threshold <= 1:
            raise ValueError("Invalid threshold")

    ordered = sorted(
        detections,
        key=lambda item: item["score"],
        reverse=True
    )

    kept = []
    removed = []

    for candidate in ordered:
        duplicate = False

        for accepted in kept:

            if candidate["class_name"] != accepted["class_name"]:
                continue

            iou, containment = box_overlap(
                candidate["box"],
                accepted["box"]
            )

            is_person = candidate["class_name"] == "person"

            current_iou_threshold = (
                person_iou_threshold
                if is_person
                else iou_threshold
            )

            overlap_duplicate = iou >= current_iou_threshold

            containment_duplicate = (
                use_containment
                and not is_person
                and containment >= containment_threshold
            )

            if overlap_duplicate or containment_duplicate:
                removed.append({
                    "detection": candidate,
                    "matched_detection": accepted,
                    "iou": iou,
                    "containment": containment,
                    "reason": (
                        "iou" if overlap_duplicate
                        else "containment"
                    )
                })

                duplicate = True
                break

        if not duplicate:
            kept.append(candidate)

    return kept, removed
