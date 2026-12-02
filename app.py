"""时尚图像服装检测与解析演示系统：Streamlit网页入口。"""
import hashlib
import re
import time
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from detection import DEVICE
from main import load_models, analyze_image, save_results

BASE_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = BASE_DIR / "examples"
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
MAX_PIXELS = 12_000_000


@st.cache_resource
def get_models():
    """缓存预训练模型，避免每次网页操作都重新加载。"""
    return load_models()


def read_image(data):
    with Image.open(BytesIO(data)) as source:
        if source.width * source.height > MAX_PIXELS:
            raise ValueError("图片像素超过1200万，请缩小后重新上传。")
        return ImageOps.exif_transpose(source).convert("RGB")


def safe_stem(filename):
    # 过滤文件名中的特殊字符，防止输出路径异常。
    stem = Path(filename).stem
    return re.sub(r"[^\w-]", "_", stem).strip("_")[:80] or "image"


def encode_image(image, fmt):
    buffer = BytesIO()
    if fmt == "JPEG":
        image.save(buffer, format=fmt, quality=95)
    else:
        image.save(buffer, format=fmt)
    return buffer.getvalue()


def make_zip(result, stem):
    buffer = BytesIO()
    outputs = [
        ("detection_image", "detection.jpg", "JPEG"),
        ("mask_image", "mask.png", "PNG"),
        ("segmentation_image", "segmentation.png", "PNG"),
        ("fusion_image", "fusion.png", "PNG"),
    ]
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for key, suffix, fmt in outputs:
            archive.writestr(f"{stem}_{suffix}", encode_image(result[key], fmt))
    return buffer.getvalue()


def segmentation_rows(mask, categories):
    ids, counts = np.unique(mask, return_counts=True)
    return [
        {"语义类别": "背景" if int(i) == 0 else categories[int(i)],
         "像素数量": int(n), "占比": f"{n / mask.size * 100:.2f}%"}
        for i, n in zip(ids, counts)
    ]


def show_app():
    st.set_page_config(page_title="时尚图像服装检测与解析演示系统", layout="wide")
    st.title("时尚图像服装检测与解析演示系统")
    st.caption("Faster R-CNN · DeepLabV3 · PyTorch")
    st.sidebar.header("运行与参数设置")
    device_name = torch.cuda.get_device_name(DEVICE) if DEVICE.type == "cuda" else "CPU"
    st.sidebar.write(f"运行设备：{DEVICE}")
    st.sidebar.caption(device_name)
    threshold = st.sidebar.slider("检测置信度阈值", 0.10, 0.95, 0.50, 0.05)
    alpha = st.sidebar.slider("掩码不透明度", 0.0, 1.0, 0.45, 0.05)
    st.sidebar.caption("阈值越高，保留的检测目标通常越少；掩码不透明度越高，分割颜色越明显。")
    st.sidebar.info("当前采用通用预训练模型，可检测人物和部分配饰，分割人体等语义区域，不能分别解析上衣、裤子等服装类别。")

    source = st.radio("图片来源", ["本地示例", "上传图片"], horizontal=True)
    try:
        if source == "本地示例":
            samples = sorted(p for p in EXAMPLES_DIR.glob("*") if p.is_file() and p.suffix.lower() in IMAGE_TYPES)
            if not samples:
                st.info("examples目录中暂无图片，请选择上传图片。")
                return
            sample = st.selectbox("选择测试图片", samples, format_func=lambda p: p.name)
            filename, data = sample.name, sample.read_bytes()
        else:
            uploaded = st.file_uploader("请选择JPG、JPEG或PNG图片", type=["jpg", "jpeg", "png"])
            if uploaded is None:
                st.info("上传图片后即可开始检测与解析。")
                return
            filename, data = uploaded.name, uploaded.getvalue()
        image = read_image(data)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        st.error(f"无法读取图片：{exc}")
        return

    st.caption(f"当前图片：{filename} | {image.width} × {image.height} 像素")
    # 仅展示与当前图片及参数一致的结果，防止显示上一次分析的数据。
    key = (filename, hashlib.sha256(data).hexdigest(), threshold, alpha)
    previous = st.session_state.get("analysis")
    if previous is not None and previous["key"] != key:
        st.session_state.pop("analysis", None)

    if st.button("开始检测与解析", type="primary"):
        st.session_state.pop("analysis", None)
        try:
            with st.spinner("正在加载预训练模型并处理图片……"):
                models = get_models()
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize(DEVICE)
                start = time.perf_counter()
                result = analyze_image(image, models, threshold=threshold, alpha=alpha)
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize(DEVICE)
                elapsed = time.perf_counter() - start
                st.session_state["analysis"] = {
                    "key": key, "result": result, "elapsed": elapsed,
                    "categories": models[3].meta["categories"],
                }
        except Exception as exc:
            st.error(f"检测与解析失败：{exc}")
            st.exception(exc)
            return

    current = st.session_state.get("analysis")
    if current is None:
        st.image(image, caption="原始图片", width="content")
        st.info("点击“开始检测与解析”生成结果；修改图片或参数后需要重新分析。")
        return

    result = current["result"]
    mask = result["mask"]
    person_id = current["categories"].index("person")
    person_ratio = np.count_nonzero(mask == person_id) / mask.size * 100
    st.success("检测与解析完成")
    a, b, c = st.columns(3)
    a.metric("检测目标数量", len(result["detections"]))
    b.metric("人物预测像素占比", f"{person_ratio:.2f}%")
    c.metric("处理耗时（不含模型加载）", f"{current['elapsed']:.3f} 秒")

    st.subheader("可视化结果")
    overview, details, statistics = st.tabs(["原图与融合结果", "检测与分割详情", "数据统计"])
    with overview:
        left, right = st.columns(2)
        left.image(image, caption="原始图片", width="stretch")
        right.image(result["fusion_image"], caption="检测框 + 语义分割掩码", width="stretch")
    with details:
        left, right = st.columns(2)
        left.image(result["detection_image"], caption="Faster R-CNN目标检测", width="stretch")
        right.image(result["segmentation_image"], caption="DeepLabV3分割叠加", width="stretch")
        st.image(result["mask_image"], caption="彩色分割掩码（绿色为人物，黑色为背景）", width="content")
    with statistics:
        st.write("**目标检测结果**")
        rows = [{"序号": i, "类别": d["name_cn"], "英文类别": d["class_name"],
                 "置信度": f"{d['score']:.4f}"}
                for i, d in enumerate(result["detections"], 1)]
        if rows:
            st.table(rows)
        else:
            st.info("当前阈值下未检测到筛选范围内的目标。")
        st.write("**语义分割结果**")
        st.table(segmentation_rows(mask, current["categories"]))
        st.caption("预测像素占比不是分割准确率；置信度也不是整个系统的检测准确率。")

    st.subheader("结果保存与下载")
    stem = safe_stem(filename)
    d1, d2, d3 = st.columns(3)
    d1.download_button("下载融合图片", encode_image(result["fusion_image"], "PNG"),
                       file_name=f"{stem}_fusion.png", mime="image/png")
    d2.download_button("下载全部结果（ZIP）", make_zip(result, stem),
                       file_name=f"{stem}_results.zip", mime="application/zip")
    if d3.button("保存至results目录"):
        try:
            # web_前缀避免覆盖原有命令行实验结果。
            folder = save_results(result, f"web_{stem}")
            st.success(f"已保存到：{folder}（web_{stem}_*）")
        except OSError as exc:
            st.error(f"保存失败：{exc}")
    st.caption("同一文件名的网页结果再次保存时会覆盖此前同名网页结果，不覆盖命令行生成的原有文件。")


if __name__ == "__main__":
    show_app()
