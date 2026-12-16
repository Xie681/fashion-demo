"""Presentation helpers for Fashion Vision V2.0."""

import streamlit as st
import numpy as np
import pandas as pd

from PIL import Image

from optimization.clothing_parser import extract_clothing_item


MODE_CN = {
    "full": "整图解析",
    "roi": "人物局部解析",
    "hybrid": "自适应混合解析",
    "full_fallback": "整图回退解析",
    "adaptive": "自适应解析"
}

ATTRIBUTE_CN = {
    "pattern": "服装图案",
    "material_appearance": "材质外观",
    "sleeve_length": "袖长",
    "garment_type": "服装款式",
    "garment_length": "裙装长度",
    "bag_type": "包类款式",
    "style": "穿搭风格"
}

LABEL_CN = {
    "solid color": "纯色",
    "striped": "条纹",
    "plaid": "格纹",
    "floral print": "花卉印花",
    "polka dot": "波点",
    "graphic print": "图案印花",
    "denim": "牛仔外观",
    "knitted fabric": "针织外观",
    "leather-like material": "皮革外观",
    "smooth woven fabric": "平滑梭织外观",
    "sleeveless": "无袖",
    "short-sleeved": "短袖",
    "long-sleeved": "长袖",
    "T-shirt": "T恤",
    "shirt": "衬衫",
    "hoodie": "连帽卫衣",
    "jacket": "夹克",
    "blazer": "西装外套",
    "sweater": "毛衣",
    "short": "短款",
    "knee": "及膝",
    "midi": "中长款",
    "ankle": "及踝",
    "backpack": "双肩背包",
    "handbag": "手提包",
    "shoulder bag": "单肩包",
    "tote bag": "托特包",
    "casual": "休闲",
    "business": "商务",
    "sporty": "运动",
    "streetwear": "街头",
    "elegant": "优雅"
}

STAGE_CN = {
    "detection_ms": "目标检测",
    "segmentation_ms": "通用语义分割",
    "refinement_ms": "后处理优化",
    "cooperation_ms": "模型协同",
    "clothing_parsing_ms": "服装解析",
    "color_analysis_ms": "颜色分析",
    "clip_loading_ms": "CLIP模型加载",
    "attribute_analysis_ms": "属性预测",
    "rendering_ms": "结果渲染",
    "total_ms": "总处理耗时"
}

CLASS_COLORS = {
    1: "#EAB308",
    3: "#64748B",
    4: "#2563EB",
    5: "#DB2777",
    6: "#16A34A",
    7: "#9333EA",
    8: "#B45309",
    9: "#0891B2",
    10: "#0D9488",
    16: "#DC2626",
    17: "#6366F1"
}


def apply_theme():

    st.markdown("""
    <style>
    .stApp {
        background-color: #F5F7FA;
    }

    [data-testid="stSidebar"] {
        background-color: #EAF0F6;
    }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E0E6EE;
        border-radius: 12px;
        padding: 18px;
    }

    [data-testid="stMetricValue"] {
        font-size: 26px;
        color: #183653;
    }

    .stButton button[kind="primary"] {
        background: #254C80;
        border-color: #254C80;
        color: white;
        border-radius: 8px;
        min-height: 44px;
    }

    .fv-header {
        background: #182D46;
        color: white;
        border-radius: 12px;
        padding: 24px 28px;
        margin-bottom: 22px;
    }

    .fv-title {
        font-size: 30px;
        font-weight: 700;
        letter-spacing: 1px;
    }

    .fv-subtitle {
        font-size: 16px;
        margin-top: 8px;
        color: #D6E1EE;
    }

    .fv-models {
        font-size: 12px;
        color: #A9BED5;
        margin-top: 12px;
    }
    </style>
    """, unsafe_allow_html=True)


def render_header():

    st.markdown("""
    <div class="fv-header">
        <div class="fv-title">FASHION VISION 2.0</div>
        <div class="fv-subtitle">
            时尚图像服装检测与智能解析系统
        </div>
        <div class="fv-models">
            Faster R-CNN · DeepLabV3 · SegFormer-B2
            · CLIP · K-Means
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_legend(clothes):

    parts = []

    for item in clothes:

        color = CLASS_COLORS.get(
            item["class_id"], "#64748B"
        )

        name = item["name_cn"]

        parts.append(
            f'<span style="display:inline-flex;'
            f'align-items:center;margin:6px 18px 6px 0;">'
            f'<span style="width:13px;height:13px;'
            f'background:{color};border-radius:3px;'
            f'margin-right:7px;"></span>{name}</span>'
        )

    if parts:

        st.markdown(
            "".join(parts),
            unsafe_allow_html=True
        )


def render_clothing_items(image, result):

    items = [
        item for item in result["clothing"]
        if item["pixels"] >= 100
    ]

    if not items:

        st.info("没有达到展示门槛的服饰区域。")
        return

    st.subheader("独立服饰区域")

    mask = result["clothing_class_mask"]

    for start in range(0, len(items), 4):

        columns = st.columns(4)

        for column, item in zip(
            columns, items[start:start + 4]
        ):

            extracted = extract_clothing_item(
                image, mask, item["class_id"]
            )

            bbox = extracted.getchannel("A").getbbox()

            if bbox is None:
                continue

            crop = extracted.crop(bbox)

            crop.thumbnail((180, 180))

            canvas = Image.new(
                "RGBA", (200, 200),
                (235, 239, 244, 255)
            )

            canvas.alpha_composite(
                crop,
                (
                    (200 - crop.width) // 2,
                    (200 - crop.height) // 2
                )
            )

            with column:

                st.image(
                    canvas.convert("RGB"),
                    use_container_width=True
                )

                st.markdown(
                    f'**{item["name_cn"]}**'
                )

                st.caption(
                    f'{item["pixels"]:,}像素 | '
                    f'{item["clothing_ratio"]:.2%}'
                )

    st.caption(
        "同类别区域合并展示，不代表独立服装实例。"
    )


def render_color_palette(palette):

    if not palette:
        return

    segments = []

    for color in palette:

        width = color["ratio"] * 100

        segments.append(
            f'<div style="width:{width:.6f}%;'
            f'background:{color["hex"]};"></div>'
        )

    st.markdown(
        '<div style="display:flex;height:36px;'
        'border-radius:7px;overflow:hidden;'
        'margin:8px 0 12px;">'
        + "".join(segments) + "</div>",
        unsafe_allow_html=True
    )

    columns = st.columns(len(palette))

    for column, color in zip(columns, palette):

        with column:

            st.image(
                Image.new(
                    "RGB", (100, 36),
                    tuple(color["rgb"])
                ),
                width=100
            )

            st.markdown(
                f'**{color["hex"]}**'
            )

            st.caption(
                f'{color["ratio"]:.2%}'
            )


def render_attribute(group, prediction):

    group_cn = ATTRIBUTE_CN.get(group, group)

    label = prediction["top_label"]

    label_cn = LABEL_CN.get(label, label)

    score = prediction["top_score"]

    status = (
        "待复核"
        if prediction["status"] == "review"
        else "满足阈值"
    )

    with st.expander(
        f"{group_cn}：{label_cn} | "
        f"{score:.2%} | {status}",
        expanded=False
    ):

        if prediction["status"] == "review":

            st.warning(
                "匹配分数不足或候选结果接近，建议人工复核。"
            )

        else:

            st.caption(
                "满足当前阈值，但不代表预测一定正确。"
            )

        st.caption(
            f'前两名分数差：'
            f'{prediction["margin"] * 100:.2f}个百分点'
        )

        for candidate in prediction["candidates"]:

            name = LABEL_CN.get(
                candidate["label"],
                candidate["label"]
            )

            st.write(
                name,
                f'{candidate["score"]:.2%}'
            )

            st.progress(
                float(candidate["score"])
            )


def render_timing_chart(timings):

    rows = []

    for key, value in timings.items():

        if key == "total_ms":
            continue

        rows.append({
            "阶段": STAGE_CN.get(key, key),
            "耗时(ms)": float(value)
        })

    if rows:

        frame = pd.DataFrame(rows)

        st.bar_chart(
            frame.set_index("阶段")["耗时(ms)"]
        )


def render_cooperation(result):

    persons = result["persons"]

    consistent = sum(
        item["status"] == "consistent"
        for item in persons
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("人物预测数", len(persons))
    c2.metric("一致性检查通过", consistent)
    c3.metric("需要复核", len(persons) - consistent)

    if persons:

        rows = []

        for item in persons:

            rows.append({
                "人物编号": item["person_id"],
                "检测分数": f'{item["score"]:.2%}',
                "人物掩码像素": item.get("person_pixels", 0),
                "框内人物覆盖率": f'{item.get("coverage", 0):.2%}',
                "状态": {
                    "consistent": "满足阈值",
                    "review": "待复核",
                    "invalid_box": "无效检测框"
                }.get(item["status"], item["status"])
            })

        st.dataframe(
            rows,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("未检测到人物。")

    st.subheader("人物与配饰关联")

    accessories = result["accessories"]

    if accessories:

        rows = []

        for item in accessories:

            rows.append({
                "配饰类别": {
                    "handbag": "手提包",
                    "backpack": "背包",
                    "tie": "领带",
                    "umbrella": "雨伞",
                    "suitcase": "行李箱"
                }.get(
                    item["class_name"],
                    item["class_name"]
                ),
                "关联人物": item.get("person_id"),
                "重叠比例": f'{item.get("overlap", 0):.2%}',
                "状态": {
                    "matched": "已关联",
                    "unmatched": "未关联",
                    "ambiguous": "关联歧义"
                }.get(
                    item["status"],
                    item["status"]
                )
            })

        st.dataframe(
            rows,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("未检测到可关联的配饰。")

    info = result["parsing_info"]

    st.subheader("解析策略执行情况")

    st.write(
        "实际模式：",
        MODE_CN.get(info["mode"], info["mode"])
    )

    st.write(
        "局部解析数量：",
        info.get("selected_count", 0)
    )

    with st.expander("查看原始协同分析数据"):

        st.json({
            "persons": persons,
            "accessories": accessories,
            "parsing_info": info,
            "mask_metrics": result["mask_metrics"]
        })
