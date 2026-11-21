package fdcp.data;

public interface Dataset {
    /** 调用方负责关闭返回 Batch 中的图像数组。Batch.labels 为数据集全局标签。 */
    Batch load(int[] indices);

    /** 每个样本的全局标签（CUB 为全局物种 ID，不保证从 0 开始或连续）。 */
    int[] labels();

    /** 数据集类别数量；用于一致性校验，不代表标签最大值。 */
    int numClasses();
}
