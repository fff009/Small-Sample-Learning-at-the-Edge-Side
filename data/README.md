# 数据集说明

数据集图片不提交到 Git，只提交划分文件和说明文件。

## CUB-200-2011（主数据集）

本机数据位于 `data/CUB_200_2011/CUB_200_2011/`（该目录已被 `.gitignore` 忽略）。
如需更换位置，将 `Cub200Dataset` 的 `root` 指向包含下列文件的目录即可：

```text
CUB_200_2011/
├── images/                     # CUB 原始图片
├── classes.txt                 # 每行：全局类别 ID 物种名称
├── images.txt                  # 每行：图片 ID 相对路径
├── image_class_labels.txt      # 每行：图片 ID 全局类别 ID
└── train_test_split.txt        # CUB 自带的图像级划分，本项目不使用
```

CUB 自带的 `train_test_split.txt` 是图像级划分，无法保证新物种类别未参与训练，
因此本项目不使用它。训练、验证和评测只认下面的类别级划分：

```text
data/splits/cub200/
├── base_classes.txt            # 120 类，用于训练特征提取器
├── val_classes.txt             # 30 类，仅用于模型选择
└── test_classes.txt            # 50 类，仅用于最终 5-way 评测
```

三个文件由 `classes.txt` 生成，按全局类别 ID 升序取前 120、随后 30、最后 50 类，
每行格式为 `类别ID  # 类别名称`，`#` 之后为注释。三个文件的类别并集恰好是全部 200 类。

约定：

- 划分按物种类别进行，三个文件互不重叠；程序启动时会自动检查，发现泄漏立即失败。
- 划分文件每行是一个全局类别 ID 或 `classes.txt` 中的类别名称，`#` 开头为注释。
- 图像统一预处理为 RGB 三通道、`84 × 84`、float32，使用 ImageNet 均值方差归一化。
- 同一测试图像重复加载结果完全一致，测试阶段不做随机增强。
- episode 内标签重新编号为 `0..N-1`，原始全局 ID 通过 `SpeciesCatalog` 还原。

## mini-ImageNet（通用备选）

`MiniImageNetDataset` 支持 `root/<split>/<类别目录>/<图片文件>` 的通用目录格式，
用于在其他数据集上复用同一套采样与评测代码。若因数据获取或算力原因改用其他数据集，
需要在报告中明确说明类别数和图像尺寸的变化。

## 自测与冒烟命令

```bash
mvn test                                        # 数据、采样、统计与导出单元测试
```

单元测试使用 JUnit 临时目录生成合成图像，不依赖真实 CUB 数据即可运行；
`Cub200RealDataTest` 会在检测到 `data/CUB_200_2011/CUB_200_2011/` 时额外校验真实划分
与图像读取，数据未放置时自动跳过。
