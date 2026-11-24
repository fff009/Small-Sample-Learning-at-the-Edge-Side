package fdcp.proto;

import ai.djl.ndarray.NDArray;

/** 成员 4：交叉熵 + lambda × 均值方差分布对齐正则。 */
public final class EpisodeLoss {
    public LossResult compute(NDArray logits, int[] queryLabels,
                              NDArray zs, NDArray zq, double lambda) {
        // 1. Softmax 计算 (数值稳定版)
        // 使用 max(1, true) 或者不用强转数组的写法
        NDArray maxLogits = logits.max(new int[]{1}, true);
        NDArray expLogits = logits.sub(maxLogits).exp();

        // 求 sum 也改用另一种标准写法
        NDArray sumExp = expLogits.sum(new int[]{1}, true);
        NDArray softmax = expLogits.div(sumExp);

        // 2. 手算交叉熵
        int qCount = queryLabels.length;
        double totalCE = 0.0;

        for (int i = 0; i < qCount; i++) {
            int label = queryLabels[i];
            // 取第 i 个样本，第 label 个类别的概率
            float prob = softmax.get(i).getFloat(label);
            // 防止 log(0) 导致 NaN
            if (prob < 1e-7f) prob = 1e-7f;
            totalCE += -Math.log(prob);
        }
        double ceVal = totalCE / qCount;

        // 3. 对齐损失
        double alignVal = 0.0;
        if (lambda > 0) {
            // mean(0) 在某些老版本中也有坑，这里改用 mean(new int[]{0})
            NDArray meanS = zs.mean(new int[]{0});
            NDArray meanQ = zq.mean(new int[]{0});
            NDArray diff = meanS.sub(meanQ);
            alignVal = diff.pow(2).sum().getFloat();

            meanS.close();
            meanQ.close();
            diff.close();
        }

        // 释放
        maxLogits.close();
        expLogits.close();
        sumExp.close();
        softmax.close();

        double total = ceVal + lambda * alignVal;
        return new LossResult(total, ceVal, alignVal);
    }

    public record LossResult(double total, double crossEntropy, double alignment) {
    }
}