# Java 接口契约

## 1. 项目范围

四组对照：`baseline`、`calibrate`、`calibrate_align`、`adaptive`。默认任务为 5-way 1-shot / 5-shot；200 episodes × 2 seeds 起步。骨架不包含 MAML、跨域、量化或在线训练。

## 2. 数据形状

- 图像：`NDArray [B, 3, 84, 84]`，`float32`。
- support 特征：`[N * K, D]`。
- query 特征：`[N * Q, D]`。
- 特征维度 `D` 由 `Embedder.dim()` 获取，不允许写死。
- 数据集标签：`Dataset.labels()` 和 `Batch.labels` 使用数据集全局标签（CUB 为 1..200 的全局物种 ID），用于定位样本；`numClasses` 是类别数量，不是标签上界。
- Episode 标签：support/query 进入 Pipeline 后使用 episode 内编号 `0..N-1`，由 `Episode.supportLabels(kShot)` 和 `Episode.queryLabels(qQuery)` 生成。禁止把 `Batch.labels` 直接当作 episode 标签。
- base 训练：必须把全局物种 ID 映射为连续的分类器下标 `0..C-1`，不能直接把 1..200 当作 120 类分类器的输出下标。
- support 默认按类别依次排列，由 `EpisodeSampler` 保证。

## 3. 核心接口

```java
public interface Embedder {
    NDArray embed(NDArray images, boolean training);
    int dim();
}

public interface Calibrator {
    NDArray[] calibrate(NDArray zs, NDArray zq);
}

public interface EpisodeEngine {
    EpisodeResult predict(
        NDArray zs, int[] ys, NDArray zq, int[] yq, RunConfig config);
}
```

`Calibrator.calibrate()` 返回长度为 2 的数组：索引 0 为校准后的 support，索引 1 为校准后的 query。support 和 query 必须使用同一组均值、方差统计量。

## 4. 开关语义

- `calibrationEnabled=false`：使用 `IdentityCalibrator`，退化为不校准。
- `lambda=0`：不加入均值方差分布对齐正则。
- `nIter=0`：不执行原型自适应，结果应与 Baseline 一致。
- `K=1`：support 经验方差不可靠，必须使用 base 统计量混合或其他明确兜底，禁止产生 NaN/Inf。
- 原型自适应属于 transductive，输出结果必须标记 `transductive=true`。

## 5. NDArray 资源管理

- 每个公开方法必须在注释中说明返回的 `NDArray` 是否由调用方关闭。
- 默认约定：调用方拥有并关闭返回值；方法内部临时数组由方法自身释放。
- 不允许把未说明生命周期的临时 `NDArray` 放入缓存。
- `FeatureCache`、`ModelService` 和真实 `Pipeline` 的 NDManager 生命周期在实现时单独补充测试。

## 6. 实验与输出

- 所有实验保留 way、shot、episodes、seed、模型配置和代码版本。
- 按物种统计准确率或混淆矩阵时，必须先把 episode 临时标签还原为全局物种 ID（使用 `Episode` 的 support 下标 + `Dataset.labels()`，或 `Evaluator` 接收 `datasetLabels` 的重载），不能跨 episode 直接汇总临时标签。
- 结果文件由程序生成，禁止手工把 mock 数据改为真实结果。
- `mocks/` 只用于前端和接口测试，不得进入真实实验统计。
- 公共接口变更必须全组确认后单独提交。
