# 数据集说明

数据集文件不提交到 Git。

## mini-ImageNet（优先）

将原始数据放在 `data/raw/mini-imagenet/`，处理后的数据放在 `data/processed/mini-imagenet/`。具体目录格式由成员 1 在数据实现中补充。

必须满足：

- base、val、test 的类别互不重叠。
- 图像统一转换为 `3 × 84 × 84`。
- 记录类别到图像路径的映射及数据划分来源。
- episode 内标签重新编号为 `0..N-1`。

## CIFAR-100（备选）

mini-ImageNet 获取或算力条件不满足时，可使用 CIFAR-100 构造小样本任务，但需要在报告中明确说明数据和图像尺寸的变化。

在任何真实训练开始前，先完成少量类别的读取和采样冒烟测试。
