"""Fashion Vision V2.0 Streamlit application."""

import io
import json
import zipfile
import threading

from pathlib import Path

import numpy as np
import torch
import streamlit as st

from PIL import Image, ImageOps

from pipeline_v2 import FashionPipeline


BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Fashion Vision V2.0",
    page_icon="FV",
    layout="wide"
)


@st.cache_resource
def load_pipeline():
    return FashionPipeline(), threading.RLock()


def image_bytes(image):

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def report_data(result):

    return {
        key: value
        for key, value in result.items()
        if key not in {
            "images",
            "segmentation_mask",
            "clothing_class_mask"
        }
    }


def export_zip(result):

    buffer = io.BytesIO()

    with zipfile.ZipFile(
        buffer, "w", zipfile.ZIP_DEFLATED
    ) as archive:

        for name, image in result["images"].items():

            archive.writestr(
                f"{name}.png",
                image_bytes(image)
            )

        archive.writestr(
            "report.json",
            json.dumps(
                report_data(result),
                ensure_ascii=False,
                indent=2
            )
        )

        for name in [
            "segmentation_mask",
            "clothing_class_mask"
        ]:

            array_buffer = io.BytesIO()

            np.save(
                array_buffer, result[name]
            )

            archive.writestr(
                f"{name}.npy",
                array_buffer.getvalue()
            )

    return buffer.getvalue()


st.title("Fashion Vision V2.0")
st.subheader("时尚图像服装检测与智能解析系统")

st.caption(
    "Faster R-CNN | DeepLabV3 | "
    "SegFormer-B2 | CLIP | K-Means"
)

with st.sidebar:

    st.header("运行与参数设置")

    if torch.cuda.is_available():

        st.success("GPU acceleration enabled")
        st.caption(torch.cuda.get_device_name(0))

    else:
        st.info("CPU inference")

    mode_labels = {
        "adaptive": "场景感知自适应解析",
        "full": "整图解析",
        "roi": "全部人物ROI解析"
    }

    mode = st.selectbox(
        "服装解析策略",
        ["adaptive", "full", "roi"],
        format_func=lambda x: mode_labels[x]
    )

    threshold = st.slider(
        "检测置信度阈值",
        0.10, 0.95, 0.50, 0.05
    )

    alpha = st.slider(
        "掩码不透明度",
        0.10, 0.90, 0.45, 0.05
    )

    max_rois = st.slider(
        "最大重点人物ROI数量",
        1, 10, 3,
        disabled=(mode != "adaptive")
    )

    refinement = st.checkbox(
        "启用检测与分割后处理",
        value=True
    )

    colors = st.checkbox(
        "启用服装颜色分析",
        value=True
    )

    attributes = st.checkbox(
        "启用CLIP属性预测",
        value=True
    )

    st.caption(
        "属性分数为候选文本相对匹配分数，"
        "不代表真实识别准确率。"
    )


source = st.radio(
    "图片来源",
    ["本地示例", "上传图片"],
    horizontal=True
)

image = None
filename = None

if source == "本地示例":

    examples = sorted(
        (BASE / "examples").glob("*.jpg")
    )

    if examples:

        selected = st.selectbox(
            "选择测试图片",
            examples,
            format_func=lambda p: p.name
        )

        with Image.open(selected) as original:

            image = ImageOps.exif_transpose(
                original
            ).convert("RGB")

        filename = selected.name

    else:
        st.warning("未找到本地示例图片")

else:

    uploaded = st.file_uploader(
        "上传时尚图片",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:

        try:

            with Image.open(uploaded) as original:

                image = ImageOps.exif_transpose(
                    original
                ).convert("RGB")

            filename = uploaded.name

        except Exception as exc:

            st.error(f"图片读取失败：{exc}")


if image is None:
    st.stop()


st.caption(
    f"当前图片：{filename} | "
    f"{image.width} × {image.height}"
)

if image.width * image.height > 16000000:

    st.error("图片像素过多，请缩小后重新上传。")
    st.stop()


import hashlib

signature = (
    hashlib.sha256(
        image_bytes(image)
    ).hexdigest(),
    mode,
    threshold,
    alpha,
    max_rois,
    refinement,
    colors,
    attributes
)

if st.button(
    "开始智能分析",
    type="primary",
    use_container_width=True
):

    st.session_state.pop("v2_result", None)
    st.session_state.pop("v2_signature", None)

    try:

        with st.spinner("正在加载模型并分析图片..."):

            pipeline, lock = load_pipeline()

            with lock:

                result = pipeline.analyze(
                    image,
                    threshold=threshold,
                    alpha=alpha,
                    parsing_mode=mode,
                    max_rois=max_rois,
                    enable_refinement=refinement,
                    enable_colors=colors,
                    enable_attributes=attributes
                )

        st.session_state["v2_result"] = result
        st.session_state["v2_signature"] = signature

    except Exception as exc:

        st.error(f"分析失败：{exc}")
        st.stop()


if (
    "v2_result" not in st.session_state
    or st.session_state.get("v2_signature") != signature
):

    st.image(image, caption="待分析图片", width=500)

    st.info("点击开始智能分析以生成当前参数对应的结果。")

    st.stop()


result = st.session_state["v2_result"]

st.success("智能分析完成")

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "人物预测数",
    len(result["persons"])
)

m2.metric(
    "服饰预测类别数",
    len(result["clothing"])
)

m3.metric(
    "实际解析模式",
    result["parsing_info"]["mode"]
)

m4.metric(
    "分析耗时",
    f'{result["timings"]["total_ms"]:.1f} ms'
)

if result["timings"]["clip_loading_ms"] > 0:

    st.caption("本次分析耗时包含CLIP首次加载。")


tabs = st.tabs([
    "综合结果",
    "检测与分割",
    "服装解析",
    "颜色分析",
    "属性预测",
    "模型协同",
    "性能统计与导出"
])


with tabs[0]:

    left, right = st.columns(2)

    left.image(
        image,
        caption="原始图片",
        use_container_width=True
    )

    right.image(
        result["images"]["clothing_overlay"],
        caption="细粒度服装解析",
        use_container_width=True
    )


with tabs[1]:

    left, right = st.columns(2)

    left.image(
        result["images"]["detection"],
        caption="目标检测结果",
        use_container_width=True
    )

    right.image(
        result["images"]["segmentation"],
        caption="通用语义分割",
        use_container_width=True
    )

    st.image(
        result["images"]["fusion"],
        caption="检测与分割融合结果",
        width=700
    )

    st.dataframe(
        result["detections"],
        use_container_width=True
    )

    st.write(
        "后处理前检测数量：",
        result["original_detection_count"]
    )

    st.write(
        "后处理后检测数量：",
        len(result["detections"])
    )


with tabs[2]:

    left, right = st.columns(2)

    left.image(
        result["images"]["clothing_mask"],
        caption="服饰类别掩码",
        use_container_width=True
    )

    right.image(
        result["images"]["clothing_overlay"],
        caption="服饰解析叠加图",
        use_container_width=True
    )

    rows = []

    for item in result["clothing"]:

        rows.append({
            "类别": item["name_cn"],
            "预测像素": item["pixels"],
            "服饰区域占比": (
                f'{item["clothing_ratio"]:.2%}'
            ),
            "全图占比": (
                f'{item["image_ratio"]:.2%}'
            )
        })

    st.dataframe(
        rows,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "同一类别的多个服装区域合并统计。"
        "掩码颜色仅用于区分类别。"
    )


with tabs[3]:

    found = False

    for item in result["clothing"]:

        palette = item.get("colors", [])

        if not palette:
            continue

        found = True

        st.subheader(item["name_cn"])

        columns = st.columns(len(palette))

        for column, color in zip(columns, palette):

            with column:

                st.image(
                    Image.new(
                        "RGB",
                        (200, 80),
                        tuple(color["rgb"])
                    ),
                    use_container_width=True
                )

                st.write(color["hex"])

                st.caption(
                    f'{color["ratio"]:.2%}'
                )

    if not found:
        st.info("当前没有可展示的颜色分析结果。")


with tabs[4]:

    found = False

    for item in result["clothing"]:

        predictions = item.get("attributes", {})

        if not predictions:
            continue

        found = True

        st.subheader(item["name_cn"])

        for group, prediction in predictions.items():

            with st.expander(
                f'{group}: {prediction["top_label"]}',
                expanded=True
            ):

                if prediction["status"] == "review":

                    st.warning("候选属性存在歧义，建议复核")

                else:

                    st.caption("满足当前匹配分数阈值")

                for candidate in prediction["candidates"]:

                    st.write(
                        candidate["label"],
                        f'{candidate["score"]:.2%}'
                    )

                    st.progress(
                        float(candidate["score"])
                    )

    if not found:
        st.info("当前没有可展示的属性预测结果。")


with tabs[5]:

    st.subheader("人物检测与分割一致性")

    st.dataframe(
        result["persons"],
        use_container_width=True
    )

    st.subheader("人物与配饰关联")

    st.dataframe(
        result["accessories"],
        use_container_width=True
    )

    st.subheader("自适应解析信息")

    st.json(result["parsing_info"])


with tabs[6]:

    st.subheader("分阶段处理耗时")

    timings = result["timings"]

    rows = [
        {
            "阶段": key,
            "耗时(ms)": round(value, 3)
        }
        for key, value in timings.items()
    ]

    st.dataframe(
        rows,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("GPU显存占用")

    st.json(result["gpu_memory"])

    st.download_button(
        "下载服装解析图",
        image_bytes(
            result["images"]["clothing_overlay"]
        ),
        file_name="clothing_overlay.png",
        mime="image/png"
    )

    st.download_button(
        "下载JSON分析报告",
        json.dumps(
            report_data(result),
            ensure_ascii=False,
            indent=2
        ),
        file_name="fashion_report.json",
        mime="application/json"
    )

    st.download_button(
        "下载完整分析结果ZIP",
        export_zip(result),
        file_name="fashion_v2_results.zip",
        mime="application/zip"
    )
