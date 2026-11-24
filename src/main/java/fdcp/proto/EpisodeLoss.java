package fdcp.proto;

import ai.djl.ndarray.NDArray;

/** 成员 4：交叉熵 + lambda × 均值方差分布对齐正则。 */
public final class EpisodeLoss {
    public LossResult compute(NDArray logits, int[] queryLabels,
                              NDArray zs, NDArray zq, double lambda) {
        // 1. Softmax 计算
        NDArray expLogits = logits.exp();
        NDArray softmax = expLogits.div(expLogits.sum(1).expandDims(1));

        // 2. 交叉熵 (CrossEntropy)
        // 为了方便，手动构造 one-hot 并计算 -sum(y * log(p))
        int nWay = (int) logits.getShape().get(1);
        float[][] oneHot = new float[queryLabels.length][nWay];
        for (int i = 0; i < queryLabels.length; i++) {
            oneHot[i][queryLabels[i]] = 1.0f;
        }
        NDArray oneHotND = logits.getManager().create(oneHot);

        NDArray logSoftmax = softmax.log();
        NDArray ceLoss = oneHotND.mul(logSoftmax).sum().neg();
        double ceVal = ceLoss.getFloat();

        // 3. 对齐损失 (对齐均值差的平方，具体公式可以按成员 3 的要求微调)
        double alignVal = 0.0;
        if (lambda > 0) {
            NDArray meanS = zs.mean(0);
            NDArray meanQ = zq.mean(0);
            NDArray diff = meanS.sub(meanQ);
            alignVal = diff.pow(2).sum().getFloat();
        }

        double total = ceVal + lambda * alignVal;
        return new LossResult(total, ceVal, alignVal);
    }

    public record LossResult(double total, double crossEntropy, double alignment) {
    }
}