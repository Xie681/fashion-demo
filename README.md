# Fashion Vision 2.0 — 基于预训练模型的时尚图像服装检测与解析系统

![Version](https://img.shields.io/badge/Version-2.0-blue)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-orange)
![CUDA](https://img.shields.io/badge/CUDA-12.8-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67.0-red)
![Tests](https://img.shields.io/badge/Acceptance-13%2F13-brightgreen)

《时尚智能：理论、技术及应用》课程项目。

本项目面向时尚图像的智能分析任务，集成Faster R-CNN、DeepLabV3、SegFormer和CLIP四种预训练模型，实现人物及配饰检测、语义分割、细粒度服装解析、颜色分析、视觉属性预测和多模型协同分析。

V2.0在V1.0基础上增加算法后处理、场景感知自适应解析策略、文本特征缓存、结构化结果导出、综合性能实验及自动部署工具。

本项目采用预训练模型推理及算法优化方式实现，不涉及重新训练或微调模型。

- V1.0说明：[README_V1.md](README_V1.md)
- 版本更新：[CHANGELOG.md](CHANGELOG.md)
- 图片来源：[IMAGE_SOURCES.md](IMAGE_SOURCES.md)

## 1. V1.0与V2.0功能对比

| 功能 | V1.0 | V2.0 |
|---|---|---|
| 人物及配饰检测 | 支持 | 类别感知去重优化 |
| 人物语义分割 | 支持 | 形态学及连通域优化 |
| 细粒度服装解析 | 不支持 | SegFormer，18类人体解析标签 |
| 人物与配饰关联 | 不支持 | 空间重叠关联 |
| 多模型一致性检查 | 不支持 | 检测框与人物掩码覆盖率 |
| 服装颜色分析 | 不支持 | Lab颜色空间与K-Means |
| 视觉属性预测 | 不支持 | CLIP零样本预测 |
| 解析策略 | 整图处理 | 整图、ROI、自适应 |
| 推理优化 | 基础GPU推理 | 自适应ROI及文本特征缓存 |
| 结果导出 | 图片 | PNG、JSON、NPY、ZIP |
| 性能实验 | 基础测试 | 对比、消融、一致性及稳定性实验 |
| 部署方式 | 手动安装 | 自动部署、模型校验、一键启动 |

## 2. 系统架构

```mermaid
flowchart TD
    A[输入时尚图像] --> B[图像读取与RGB预处理]
    B --> C[Faster R-CNN目标检测]
    B --> D[DeepLabV3语义分割]
    C --> E[类别感知检测后处理]
    D --> F[形态学与连通域优化]
    E --> G[模型一致性检查与配饰关联]
    F --> G
    E --> H[场景感知自适应解析策略]
    B --> H
    H --> I[SegFormer细粒度服装解析]
    I --> J[服装类别及像素统计]
    I --> K[Lab与K-Means颜色分析]
    I --> L[CLIP视觉属性预测]
    G --> M[统一结果汇总]
    J --> M
    K --> M
    L --> M
    M --> N[Streamlit交互界面]
    M --> O[PNG JSON NPY ZIP导出]
```

## 3. 核心模型

| 模型 | 主要作用 |
|---|---|
| Faster R-CNN ResNet-50-FPN | 人物及部分配饰检测 |
| DeepLabV3 ResNet-50 | 人物及场景语义分割 |
| SegFormer-B2 | 细粒度服装与人体部位解析 |
| CLIP ViT-B/32 | 基于候选文本的视觉属性预测 |

SegFormer模型包含18种人体解析标签，其中11种属于服装或配饰类别，包括帽子、墨镜、上衣、裙子、裤子、连衣裙、腰带、左右鞋、包和围巾。

CLIP根据服装类别选择对应的候选属性，并输出候选分数及复核状态。预测结果属于视觉语义推断，不代表真实材质鉴定或经过标定的正确概率。

## 4. 核心算法改进

### 4.1 类别感知检测后处理

根据检测框IoU及包含关系识别疑似重复目标。针对人物和配饰采用不同的筛选策略，减少通用去重规则对拥挤人物场景的影响。

### 4.2 语义分割后处理

采用形态学开运算、闭运算和连通域筛选，对人物掩码中的局部噪声及小面积区域进行处理，同时尽量保留其他语义类别。

### 4.3 多模型协同分析

计算人物检测框内的人物掩码覆盖率，检查检测与分割结果的一致性。

根据配饰检测框与人物检测框的空间重叠程度建立关联，并对关联不明确的结果保留复核状态。

### 4.4 场景感知自适应解析

提供三种服装解析模式：

- Full：直接解析整张图像。
- ROI：利用人物检测框提取局部区域，分别解析后映射回原图。
- Adaptive：根据人物数量选择局部解析或整图与重点区域结合的策略。

无人检测结果时回退至整图解析。复杂多人场景限制重点ROI数量，以控制重复推理开销。

### 4.5 服装颜色分析

利用SegFormer服装掩码提取对应的原始RGB像素，将像素转换到Lab颜色空间后进行K-Means聚类，输出代表颜色、HEX色值及颜色比例。

### 4.6 CLIP属性分析与缓存

针对不同服装类别构建候选属性文本，利用CLIP计算图像区域与候选文本的相似程度。

缓存重复使用的文本特征，减少重复文本编码开销，并结合候选分数及分数差距标记需要复核的结果。

## 5. 运行环境

实际验证环境：

| 项目 | 配置 |
|---|---|
| 操作系统 | Windows |
| Python | 3.12.16 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| GPU显存 | 8GB |
| PyTorch | 2.8.0+cu128 |
| Torchvision | 0.23.0+cu128 |
| CUDA运行时 | 12.8 |
| Transformers | 4.51.3 |
| Hugging Face Hub | 0.36.2 |
| OpenCV | 5.1.0.95 |
| NumPy | 2.5.4 |
| Pillow | 13.0.0 |
| Streamlit | 1.67.0 |
| Altair | 6.3.0 |

主要依赖见requirements-v2.txt。

实际实验环境的完整依赖记录见requirements-lock-v2.txt。该文件包含平台相关的PyTorch构建版本，主要用于记录环境，不建议直接作为跨平台安装命令。

## 6. 安装与部署

### 6.1 获取项目

```powershell
git clone https://github.com/Xie681/fashion-demo.git
cd fashion-demo
```

需要预先安装Python 3.12。首次安装依赖和下载模型需要网络连接及足够的磁盘空间。

### 6.2 NVIDIA GPU环境

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_v2.ps1 -Mode CUDA
```

该模式安装CUDA 12.8对应的PyTorch构建，需要兼容的NVIDIA显卡及驱动。

### 6.3 CPU环境

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_v2.ps1 -Mode CPU
```

程序具有CPU设备回退逻辑，但本次课程实验未独立验证完整CPU推理及全新CPU环境安装。

### 6.4 复用已有Python环境

```powershell
$python = "C:\path\to\python.exe"

powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_v2.ps1 -Mode Existing -Python $python
```

请将Python路径替换为实际解释器路径。

如果依赖和模型文件均已准备完成，可以进行离线部署检查：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_v2.ps1 -Mode Existing -Python $python -Offline
```

Existing离线部署模式已在实际实验环境中通过验证。

全新CUDA及CPU安装分支、缺失模型联网下载流程尚未完成独立端到端测试。

## 7. 模型管理

仓库不包含大型模型权重。

### Torchvision模型

模型缓存目录由torch.hub.get_dir()决定。

Windows默认目录通常为：

%USERPROFILE%\.cache\torch\hub\checkpoints

| 模型 | 权重文件 | SHA256前缀 |
|---|---|---|
| Faster R-CNN | fasterrcnn_resnet50_fpn_coco-258fb6c6.pth | 258fb6c6 |
| DeepLabV3 | deeplabv3_resnet50_coco-cd0a2569.pth | cd0a2569 |

### Hugging Face模型

| 模型 | 模型仓库 |
|---|---|
| SegFormer-B2 | mattmdjaga/segformer_b2_clothes |
| CLIP | openai/clip-vit-base-patch32 |

固定模型版本、文件大小及SHA256记录见model_manifest.json。

Hugging Face模型保存于：

```text
checkpoints/
├── segformer_b2_clothes/
└── clip-vit-base-patch32/
```

下载或校验模型：

```powershell
& $python download_models.py
```

仅校验本地文件：

```powershell
& $python download_models.py --verify-only
```

模型完整性清单基于实际使用的本地文件生成。大型权重此前已进行官方校验，部分配置文件尚待补充官方版本比对。

四个模型的大型权重合计约1GiB，不包含Python依赖和其他缓存文件。

## 8. 系统启动

### V2.0网页

使用自动部署创建的虚拟环境：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_v2.ps1
```

使用已有Python环境：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_v2.ps1 -Python $python
```

浏览器访问：

http://127.0.0.1:8502

选择本地示例或上传图片，设置检测阈值、掩码透明度和解析策略，点击开始智能分析。

### V1.0网页

```powershell
& $python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

### V1.0命令行

```powershell
& $python main.py --image examples/test2.jpg
```

V1.0详细说明见README_V1.md。

## 9. V2.0界面功能

系统包含综合结果、检测与分割、服装解析、颜色分析、属性分析、模型协同、性能与导出等功能区域。

支持：

- JPG、JPEG、PNG图片输入。
- 本地示例与自定义图片上传。
- 检测置信度及掩码透明度调节。
- Full、ROI和Adaptive解析策略切换。
- 服装类别掩码与区域提取。
- 代表颜色及颜色比例展示。
- 视觉属性候选结果及复核提示。
- 人物与配饰关联结果。
- 分阶段推理耗时与显存统计。
- 损坏图片异常提示。

## 10. 实验结果

实验采用四张公开测试图片。原图及授权说明见IMAGE_SOURCES.md。

### 10.1 检测后处理

| 样本 | 原始检测数量 | 优化后数量 |
|---|---:|---:|
| test2 | 7 | 6 |
| test3 | 3 | 2 |
| test4 | 1 | 1 |
| test5 | 23 | 23 |
| 合计 | 34 | 32 |

后处理共移除2个疑似重复检测框。由于缺少人工标注，不能将检测数量减少直接视为准确率提高。

### 10.2 自适应解析性能对比

下表为完整系统推理实验结果，每种图片和解析模式重复运行10次，单位为毫秒。

| 样本 | Full | ROI | Adaptive |
|---|---:|---:|---:|
| test2 | 403.41 | 599.69 | 599.02 |
| test3 | 305.76 | 312.30 | 306.15 |
| test4 | 305.12 | 268.57 | 269.79 |
| test5 | 283.01 | 1194.48 | 458.08 |
| 平均 | 324.32 | 593.76 | 408.26 |

Adaptive相较全ROI策略平均耗时降低31.24%。

在多人复杂场景test5中，Adaptive相较ROI策略耗时降低61.65%。

Adaptive并非在所有场景下都具有最低耗时，其设计目标是控制多人场景的局部解析开销，并保留重点区域的细粒度分析能力。

### 10.3 消融实验

消融实验通过关闭指定模块，观察各模块对系统耗时及输出功能的影响。

| 实验配置 | 平均耗时(ms) |
|---|---:|
| 完整系统 | 381.92 |
| 关闭后处理 | 374.93 |
| 关闭颜色分析 | 343.95 |
| 关闭属性分析 | 352.90 |

关闭模块可以减少部分处理耗时，但会失去相应的分析能力。上述实验未使用人工标注评价模型识别准确率。

### 10.4 CLIP文本特征缓存

在20次重复属性预测实验中：

| 配置 | 平均耗时(ms) |
|---|---:|
| 不使用缓存 | 31.99 |
| 使用缓存 | 6.95 |

缓存后的平均处理耗时降低约78.27%，速度约为未缓存方案的4.60倍。

实验中的预测一致性检查通过。

### 10.5 连续运行稳定性

| 指标 | 实验结果 |
|---|---:|
| 连续推理次数 | 100 |
| 成功次数 | 100 |
| 失败次数 | 0 |
| 平均耗时 | 388.32ms |
| P95耗时 | 592.00ms |
| 峰值已分配显存 | 1475.36MiB |
| 实验开始已分配显存 | 1018.47MiB |
| 实验结束已分配显存 | 1018.47MiB |

在本次有限次数的连续运行实验中，未观察到已分配显存持续增长。

P95表示约95%的实验请求耗时不超过该数值。

### 10.6 综合实验规模

- 解析策略性能对比：120次。
- 模块消融实验：80次。
- 连续运行稳定性实验：100次。

合计300次正式实验推理，不包含预热。

原始实验记录位于：

[experiments/system_benchmark/20261216_204745](experiments/system_benchmark/20261216_204745)

### 10.7 异常输入与导出验收

| 测试内容 | 结果 |
|---|---|
| 纯白图片 | 通过 |
| 纯黑图片 | 通过 |
| 随机噪声图片 | 通过 |
| 32×32极小图片 | 通过 |
| 4096×3072高分辨率图片 | 通过 |
| 灰度图片 | 通过 |
| RGBA透明图片 | 通过 |
| 无人物检测场景 | 通过 |
| 损坏图片拒绝 | 通过 |
| 异常后正常推理恢复 | 通过 |
| PNG导出 | 通过 |
| JSON导出 | 通过 |
| ZIP完整性验证 | 通过 |

13项自动化验收全部通过。

高分辨率图片在本次预热后的测试中处理耗时为2209.20ms，峰值已分配显存为2126.75MiB。

详细记录：

[acceptance.json](experiments/edge_cases/results/acceptance.json)

功能验收通过率不等于模型识别准确率。

## 11. 实验复现

请先完成依赖安装及模型准备。

### 检测后处理实验

```powershell
& $python experiments/compare_detection.py
```

### 分割后处理实验

```powershell
& $python experiments/compare_segmentation.py
```

### 模型协同实验

```powershell
& $python experiments/compare_cooperation.py
```

### 颜色分析实验

```powershell
& $python experiments/compare_colors.py
```

### 服装解析实验

```powershell
& $python experiments/compare_clothing.py
```

### 自适应解析实验

```powershell
& $python experiments/compare_adaptive.py
```

### 属性分析实验

```powershell
& $python experiments/compare_attributes.py
```

### 综合性能实验

```powershell
& $python experiments/benchmark_pipeline.py
```

### 异常输入及导出验收

```powershell
& $python experiments/generate_edge_cases.py
& $python experiments/test_final_acceptance.py
```

实验输出可能覆盖部分同名结果文件，或生成新的时间戳目录。

不同硬件、驱动、依赖版本及系统负载可能导致耗时和显存统计发生变化。

## 12. 导出文件

完整ZIP导出包含：

```text
fashion_v2_results.zip
├── detection.png
├── segmentation.png
├── fusion.png
├── clothing_mask.png
├── clothing_overlay.png
├── report.json
├── segmentation_mask.npy
└── clothing_class_mask.npy
```

PNG用于可视化展示，JSON用于结构化结果记录，NPY用于保存原始像素类别矩阵，便于后续研究和分析。

## 13. 项目结构

```text
fashion-demo/
├── app.py
├── app_v2.py
├── main.py
├── detection.py
├── segmentation.py
├── pipeline_v2.py
├── ui_v2.py
├── download_models.py
├── model_manifest.json
├── setup_v2.ps1
├── run_v2.ps1
├── requirements.txt
├── requirements-v2.txt
├── requirements-lock-v2.txt
├── README.md
├── README_V1.md
├── CHANGELOG.md
├── IMAGE_SOURCES.md
├── optimization/
│   ├── detection_refine.py
│   ├── segmentation_refine.py
│   ├── model_cooperation.py
│   ├── color_analysis.py
│   ├── clothing_parser.py
│   ├── roi_parsing.py
│   ├── adaptive_parsing.py
│   └── attribute_analysis.py
├── experiments/
│   ├── compare_*.py
│   ├── benchmark_pipeline.py
│   ├── generate_edge_cases.py
│   ├── test_final_acceptance.py
│   ├── system_benchmark/
│   └── edge_cases/
├── examples/
└── results/
```

模型权重、训练数据、临时实验图片及部分自动生成结果不纳入Git管理。

## 14. V1.0结果展示

| 休闲街拍 | 户外穿搭 |
|---|---|
| ![test2融合结果](results/web_test2_fusion.png) | ![test3融合结果](results/web_test3_fusion.png) |
| 连衣裙穿搭 | 多人复杂场景 |
| ![test4融合结果](results/web_test4_fusion.png) | ![test5融合结果](results/web_test5_fusion.png) |

上述图片为V1.0保留的实验可视化结果，不作为V2.0新增服装解析功能的展示证据。

## 15. 局限与未来改进

1. 当前实验主要基于四张公开测试图片，样本规模有限，缺少人工标注的检测、分割及属性评价数据。
2. 未计算基于真实标注的mAP、mIoU等准确率指标，不能证明V2.0模型识别准确率全面提升。
3. 语义分割不等于实例分割，同一服装类别的多个区域可能被合并。
4. 复杂遮挡、远距离人物、海报及背景物体仍可能引起误识别。
5. 自适应解析减少部分多人场景的处理开销，但限制ROI数量也可能遗漏部分局部细节。
6. CLIP视觉属性预测可能受候选文本、图像质量和背景影响，不能替代真实材质鉴定。
7. 当前仅完成已有Windows CUDA环境的部署验证，完整CPU推理及全新环境安装仍需进一步测试。
8. 后续可引入服装专用标注数据，开展模型微调、实例分割、真实准确率评价及更大规模的跨场景实验。

## 16. 参考资料与模型来源

- Faster R-CNN：https://arxiv.org/abs/1506.01497
- DeepLabV3：https://arxiv.org/abs/1706.05587
- SegFormer：https://arxiv.org/abs/2105.15203
- CLIP：https://arxiv.org/abs/2103.00020
- SegFormer服装解析模型：https://huggingface.co/mattmdjaga/segformer_b2_clothes
- CLIP模型：https://huggingface.co/openai/clip-vit-base-patch32
- PyTorch：https://pytorch.org/
- Torchvision：https://docs.pytorch.org/vision/
- Streamlit：https://docs.streamlit.io/
- Transformers：https://huggingface.co/docs/transformers/

## 17. 使用声明

本项目用于课程学习、算法研究及技术演示。

图片来源、摄影者、授权及修改说明见IMAGE_SOURCES.md。

项目不包含第三方大型模型权重。使用相关模型时，应遵守其原始模型仓库、数据集及相关权利方的使用条款。

部分第三方模型的完整授权范围尚未确认，不应将本项目视为已获得全部商业使用或模型再分发授权。

