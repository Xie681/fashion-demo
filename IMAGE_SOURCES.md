# 测试图片来源与授权

公开样本依据下列Wikimedia Commons作品页面记录来源及授权。公开前请确认本地图片确实来自对应作品，不要将来源不明的替代图片上传。图片用于课程算法演示，不表示摄影者或被摄者对本项目的认可。

| 文件名 | 原作品名称 | 作者 | 原图授权 | 来源 |
|---|---|---|---|---|
| test2.jpg | Young woman walking on the street.jpg | Martin Vorel | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Young_woman_walking_on_the_street.jpg) |
| test3.jpg | Exploring 1 (Unsplash).jpg | IB Wira Dyatmika | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Exploring_1_(Unsplash).jpg) |
| test4.jpg | Woman in a dress by a wall (Unsplash).jpg | Charlie Deets | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Woman_in_a_dress_by_a_wall_(Unsplash).jpg) |
| test5.jpg | Street Crowd.jpg | Yann Kemper | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Street_Crowd.jpg) |

## 修改说明

测试输入采用对应作品的缩小分辨率版本，并统一命名。results目录中的图片由项目程序生成，包含边界框、类别及置信度标签、彩色语义掩码或半透明掩码叠加。

- `results/web_test2_*`：原摄影作品作者Martin Vorel，检测标注及可视化由本课程项目生成，公开分发采用CC BY-SA 4.0，保留上述来源、授权及修改说明。
- `results/web_test3_*`、`results/web_test4_*`、`results/web_test5_*`：对应原图采用CC0 1.0，保留摄影者及来源说明。
- `test1.jpg`及其衍生结果：来源和公开使用许可尚未确认，不纳入公开仓库。

上述授权说明针对图片，不自动适用于项目代码或第三方模型权重。图片涉及的其他权利（例如肖像权）仍须遵守。
