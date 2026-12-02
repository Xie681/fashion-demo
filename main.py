
import argparse
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np

from detection import (
    DEVICE,
    load_detector,
    detect,
    draw_boxes
)

from segmentation import (
    load_segmenter,
    segment,
    render_segmentation
)

BASE_DIR = Path(__file__).resolve().parent


# 1. 加载两个预训练模型
def load_models():
    detector, det_weights = load_detector()
    segmenter, seg_weights = load_segmenter()

    return detector, det_weights, segmenter, seg_weights


# 2. 执行检测、分割及结果融合
def analyze_image(image, models, threshold=0.5, alpha=0.45):

    detector, det_weights, segmenter, seg_weights = models

    # 目标检测
    detections = detect(
        image, detector, det_weights, threshold
    )

    detection_image = draw_boxes(image, detections)

    # 语义分割
    mask = segment(image, segmenter, seg_weights)

    mask_image, overlay = render_segmentation(
        image, mask, alpha
    )

    # 在分割叠加图上绘制检测框
    fusion_image = draw_boxes(overlay, detections)

    return {
        "detections": detections,
        "mask": mask,
        "detection_image": detection_image,
        "mask_image": mask_image,
        "segmentation_image": overlay,
        "fusion_image": fusion_image
    }


# 3. 保存实验结果
def save_results(result, image_name):

    results_dir = BASE_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    result["detection_image"].save(
        results_dir / f"{image_name}_detection.jpg",
        quality=95
    )

    result["mask_image"].save(
        results_dir / f"{image_name}_mask.png"
    )

    result["segmentation_image"].save(
        results_dir / f"{image_name}_segmentation.png"
    )

    result["fusion_image"].save(
        results_dir / f"{image_name}_fusion.png"
    )

    return results_dir


# 4. 主程序
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="时尚图像服装检测与解析演示系统"
    )

    parser.add_argument(
        "--image",
        type=Path,
        default=BASE_DIR / "examples" / "test2.jpg"
    )

    args = parser.parse_args()

    if not args.image.is_file():
        raise FileNotFoundError(args.image)

    print("运行设备:", DEVICE)

    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    print("图片尺寸:", image.size)
    print("正在加载预训练模型...")

    models = load_models()

    print("正在进行目标检测与语义分割...")

    result = analyze_image(image, models)

    print("\n========== 目标检测结果 ==========")

    for i, item in enumerate(result["detections"], 1):
        print(
            f"{i}. {item['name_cn']} "
            f"置信度: {item['score']:.4f}"
        )

    print("检测目标总数:", len(result["detections"]))

    print("\n========== 语义分割结果 ==========")

    categories = models[3].meta["categories"]
    mask = result["mask"]

    class_ids, counts = np.unique(
        mask, return_counts=True
    )

    for class_id, count in zip(class_ids, counts):
        ratio = count / mask.size * 100

        print(
            f"{categories[class_id]}: "
            f"{count} 像素, 占比 {ratio:.2f}%"
        )

    results_dir = save_results(
        result, args.image.stem
    )

    print("\n结果保存目录:", results_dir)
    print("检测与分割融合完成！")
