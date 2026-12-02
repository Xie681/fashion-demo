
import torch
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights
)

# 项目路径
BASE_DIR = Path(__file__).resolve().parent

# 选择运行设备
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# 时尚相关目标类别
FASHION_CLASSES = {
    "person": "人物",
    "backpack": "背包",
    "umbrella": "雨伞",
    "handbag": "手提包",
    "tie": "领带",
    "suitcase": "行李箱",
    "bottle": "瓶子"
}

# 不同类别对应的检测框颜色
COLORS = {
    "person": "#00B050",
    "backpack": "#0070FF",
    "umbrella": "#9933FF",
    "handbag": "#FF6600",
    "tie": "#FF3333",
    "suitcase": "#00AAAA",
    "bottle": "#E6B800"
}


# 1. 加载预训练模型
def load_detector():
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT

    model = fasterrcnn_resnet50_fpn(weights=weights)
    model = model.to(DEVICE)
    model.eval()

    return model, weights


# 2. 执行目标检测
@torch.inference_mode()
def detect(image, model, weights, threshold=0.5):

    # 图像预处理
    transform = weights.transforms()
    image_tensor = transform(image).to(DEVICE)

    # 模型推理
    prediction = model([image_tensor])[0]

    boxes = prediction["boxes"].cpu().tolist()
    scores = prediction["scores"].cpu().tolist()
    labels = prediction["labels"].cpu().tolist()

    categories = weights.meta["categories"]

    results = []

    # 筛选时尚相关目标
    for box, score, label in zip(boxes, scores, labels):
        class_name = categories[label]

        if score >= threshold and class_name in FASHION_CLASSES:
            results.append({
                "class_name": class_name,
                "name_cn": FASHION_CLASSES[class_name],
                "score": score,
                "box": box
            })

    return results


# 3. 绘制检测框
def draw_boxes(image, results):
    output = image.copy()
    draw = ImageDraw.Draw(output)

    font_size = max(16, int(min(image.size) * 0.025))
    font = ImageFont.load_default(size=font_size)
    line_width = max(2, font_size // 6)

    for item in results:
        x1, y1, x2, y2 = map(int, item["box"])
        class_name = item["class_name"]
        score = item["score"]

        color = COLORS[class_name]
        text = f"{class_name}: {score:.2f}"

        # 绘制目标边界框
        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=line_width
        )

        # 计算标签背景大小
        left, top, right, bottom = draw.textbbox(
            (0, 0), text, font=font
        )
        text_width = right - left
        text_height = bottom - top

        text_y = max(0, y1 - text_height - 8)
        text_x = min(
            max(0, x1),
            max(0, output.width - text_width - 8)
        )

        # 绘制标签背景
        draw.rectangle(
            (text_x, text_y,
             text_x + text_width + 8,
             text_y + text_height + 8),
            fill=color
        )

        # 绘制类别与置信度
        draw.text(
            (text_x + 4 - left, text_y + 4 - top),
            text,
            fill="white",
            font=font
        )

    return output


# 4. 主程序
if __name__ == "__main__":

    image_path = BASE_DIR / "examples" / "test2.jpg"
    output_path = BASE_DIR / "results" / "test2_detection.jpg"

    print("运行设备:", DEVICE)

    if not image_path.exists():
        raise FileNotFoundError(f"找不到测试图片: {image_path}")

    print("正在加载Faster R-CNN模型...")
    model, weights = load_detector()

    # 读取原始图片
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    print("图片尺寸:", image.size)
    print("正在进行目标检测...")

    # 检测置信度阈值为0.5
    results = detect(image, model, weights, threshold=0.5)

    # 输出检测信息
    print("\n========== 检测结果 ==========")

    for i, item in enumerate(results, start=1):
        print(
            f"{i}. {item['name_cn']} "
            f"({item['class_name']}) "
            f"置信度: {item['score']:.4f}"
        )

    print("检测目标总数:", len(results))

    # 绘制并保存检测结果
    output = draw_boxes(image, results)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.save(output_path, quality=95)

    print("结果保存至:", output_path)
    print("目标检测完成！")
