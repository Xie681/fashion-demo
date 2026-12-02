
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image, ImageOps
from torchvision.models.segmentation import (
    deeplabv3_resnet50,
    DeepLabV3_ResNet50_Weights
)

BASE_DIR = Path(__file__).resolve().parent

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# 1. 加载预训练模型
def load_segmenter():
    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    model = deeplabv3_resnet50(weights=weights)
    model = model.to(DEVICE)
    model.eval()

    return model, weights


# 2. 执行语义分割
@torch.inference_mode()
def segment(image, model, weights):

    # 图像预处理
    transform = weights.transforms()
    image_tensor = transform(image)
    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    # 模型推理
    output = model(image_tensor)["out"]

    # 恢复至原始图像尺寸
    output = F.interpolate(
        output,
        size=(image.height, image.width),
        mode="bilinear",
        align_corners=False
    )

    # 获取每个像素的预测类别
    mask = output.argmax(dim=1)[0]
    mask = mask.cpu().numpy().astype(np.uint8)

    return mask


# 3. 设置各类别的显示颜色
def create_palette():
    palette = np.array([
        [0, 0, 0],
        [128, 0, 0],
        [0, 128, 0],
        [128, 128, 0],
        [0, 0, 128],
        [128, 0, 128],
        [0, 128, 128],
        [128, 128, 128],
        [64, 0, 0],
        [192, 0, 0],
        [64, 128, 0],
        [192, 128, 0],
        [64, 0, 128],
        [192, 0, 128],
        [64, 128, 128],
        [0, 200, 100],
        [0, 64, 0],
        [128, 64, 0],
        [0, 192, 0],
        [128, 192, 0],
        [0, 64, 128]
    ], dtype=np.uint8)

    return palette


# 4. 生成分割掩码和叠加图
def render_segmentation(image, mask, alpha=0.45):

    palette = create_palette()

    # 根据类别索引生成彩色掩码
    color_mask = palette[mask]
    mask_image = Image.fromarray(color_mask)

    # 将彩色掩码与原图融合
    blended = Image.blend(image, mask_image, alpha)

    # 仅在前景区域显示掩码
    foreground = Image.fromarray(
        (mask != 0).astype(np.uint8) * 255
    )

    overlay = Image.composite(
        blended, image, foreground
    )

    return mask_image, overlay


# 5. 主程序
if __name__ == "__main__":

    image_path = BASE_DIR / "examples" / "test2.jpg"
    results_dir = BASE_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("运行设备:", DEVICE)

    print("正在加载DeepLabV3模型...")
    model, weights = load_segmenter()

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    print("图片尺寸:", image.size)
    print("正在进行语义分割...")

    mask = segment(image, model, weights)

    mask_image, overlay = render_segmentation(
        image, mask
    )

    # 统计分割类别及像素数量
    categories = weights.meta["categories"]
    class_ids, counts = np.unique(
        mask, return_counts=True
    )

    print("\n========== 分割结果 ==========")

    for class_id, count in zip(class_ids, counts):
        ratio = count / mask.size * 100
        print(
            f"{categories[class_id]}: "
            f"{count} 像素, 占比 {ratio:.2f}%"
        )

    # 保存结果
    mask_path = results_dir / "test2_mask.png"
    overlay_path = results_dir / "test2_segmentation.png"

    mask_image.save(mask_path)
    overlay.save(overlay_path)

    print("\n掩码保存至:", mask_path)
    print("叠加图保存至:", overlay_path)
    print("语义分割完成！")
