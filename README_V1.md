# 基于预训练模型的时尚图像服装检测与解析演示系统

《时尚智能：理论、技术及应用》课程项目。使用Torchvision提供的Faster R-CNN（ResNet-50-FPN）和DeepLabV3（ResNet-50）预训练权重，实现时尚图片中人物及部分配饰检测、语义分割和结果融合。无需重新训练模型。

## 1. 系统功能

- 支持JPG、JPEG、PNG图片上传和本地示例选择。
- 输出检测框、类别、置信度、彩色分割掩码和融合图。
- 支持检测置信度阈值及掩码不透明度调节。
- 显示检测目标数量、人物预测像素占比及处理耗时，支持结果下载和本地保存。
- 使用Streamlit提供本地网页演示；支持命令行运行。

处理流程：输入图片 → RGB图像预处理 → Faster R-CNN检测和DeepLabV3分割 → 分割结果恢复到原图尺寸 → 掩码叠加 → 绘制检测框 → 展示及保存。

## 2. 项目结构

```text
fashion-demo/
├── app.py              # Streamlit网页入口
├── main.py             # 命令行入口与模型融合
├── detection.py        # 目标检测
├── segmentation.py     # 语义分割
├── requirements.txt    # 主要依赖版本
├── IMAGE_SOURCES.md    # 图片来源及授权
├── README.md
├── .gitignore
├── examples/           # 公开授权测试图片test2～test5
└── results/            # 检测、掩码、分割和融合结果
```

## 3. 运行环境

实际测试环境：Windows、Python 3.12、NVIDIA GeForce RTX 4060 Laptop GPU（8GB）、PyTorch 2.8.0+cu128、Torchvision 0.23.0+cu128、CUDA运行时12.8、Pillow 13.0.0、NumPy 2.5.4、Streamlit 1.67.0。

## 4. 安装依赖

在项目根目录执行以下命令（Windows PowerShell，需已安装Python 3.12）：

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
```

NVIDIA GPU版（兼容CUDA 12.8的驱动）：

```powershell
& $python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r requirements.txt
```

无NVIDIA GPU时，可以将第一条安装命令替换为CPU版，再安装requirements.txt（CPU功能未在本次课程实验中单独测试）：

```powershell
& $python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements.txt
```

验证环境：

```powershell
& $python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); print('CUDA:', torch.cuda.is_available())"
```

PyTorch安装版本参考：https://pytorch.org/get-started/previous-versions/ 。requirements.txt记录主要依赖而非所有传递依赖；具体平台的PyTorch构建通过前面的官方安装命令选择。

## 5. 使用方法

### 网页演示

```powershell
& $python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

浏览器访问 http://127.0.0.1:8501 。选择本地示例或上传图片，设置参数后点击“开始检测与解析”。查看各结果标签页，并按需下载或保存结果。按Ctrl+C关闭服务。

### 命令行

```powershell
& $python main.py --image examples/test2.jpg
```

输出保存在results目录，包括检测图、彩色掩码、分割叠加图和融合图。相同文件名重复保存时会覆盖同名结果；网页保存的结果使用`web_`前缀。

### 模型权重

首次运行会从PyTorch官方地址下载预训练权重并缓存，后续直接复用。无需自行训练。Windows默认缓存目录为`%USERPROFILE%\.cache\torch\hub\checkpoints`（未自定义TORCH_HOME等配置时）。

- Faster R-CNN: https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth （SHA256前缀：258fb6c6）
- DeepLabV3: https://download.pytorch.org/models/deeplabv3_resnet50_coco-cd0a2569.pth （SHA256前缀：cd0a2569）

网络不稳定时可先使用支持断点续传的下载工具下载到临时文件，校验SHA256前缀后再以原文件名放入缓存目录。仓库不包含模型权重。

## 6. 实验结果

下表来自实际网页实验，检测置信度阈值0.50、掩码不透明度0.45，耗时不包含模型加载。公开仓库仅保留已选定的四组开放授权样本；本地课程实验另外包含一组商务穿搭样本，其图片及衍生结果未公开。

| 图片 | 场景 | 分辨率 | 检测目标数量 | 人物预测像素占比 | 单次处理耗时（秒） |
|---|---|---|---:|---:|---:|
| test2.jpg | 黑白休闲街拍 | 960×1440 | 7 | 16.72% | 0.691 |
| test3.jpg | 户外穿搭 | 960×640 | 3 | 4.74% | 0.618 |
| test4.jpg | 连衣裙穿搭 | 960×640 | 1 | 2.86% | 0.566 |
| test5.jpg | 多人复杂场景 | 960×720 | 23 | 47.81% | 0.545 |

四张公开样本均完成处理，单次耗时的算术平均值为0.605秒。上述结果不代表模型在任意图片上的准确率或稳定速度。

### 结果展示

| 休闲街拍 | 户外穿搭 |
|---|---|
| ![test2融合结果](results/web_test2_fusion.png) | ![test3融合结果](results/web_test3_fusion.png) |
| 连衣裙穿搭 | 多人复杂场景 |
| ![test4融合结果](results/web_test4_fusion.png) | ![test5融合结果](results/web_test5_fusion.png) |

原图、摄影者、授权和修改说明见[IMAGE_SOURCES.md](IMAGE_SOURCES.md)。

### 置信度阈值对比

使用test5.jpg，保持掩码不透明度0.45不变，阈值0.50时输出23个检测目标，阈值0.90时输出12个，减少11个（47.83%）。提高阈值会筛除低置信度结果，但也可能造成漏检，不能由此认定检测准确率提高。

## 7. 局限与改进方向

当前预训练检测模型基于COCO类别，分割模型使用对应Pascal VOC类别的COCO子集权重，不能直接识别或分别分割上衣、西裤、裙子等细粒度服装类别。人物区域包含人体及穿着服饰，不是单独服装掩码。实际图片中存在遮挡、配饰误分类、疑似重复检测及标签重叠等现象。后续可使用服装专用标注数据和预训练模型改进，并通过真实标注计算检测与分割评价指标。

## 8. 参考资料

- Faster R-CNN: https://arxiv.org/abs/1506.01497
- DeepLabV3: https://arxiv.org/abs/1706.05587
- Torchvision Faster R-CNN: https://docs.pytorch.org/vision/0.23/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html
- Torchvision DeepLabV3: https://docs.pytorch.org/vision/0.23/models/generated/torchvision.models.segmentation.deeplabv3_resnet50.html
- Streamlit文档：https://docs.streamlit.io/
