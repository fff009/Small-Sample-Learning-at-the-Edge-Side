package fdcp.proto;

import ai.djl.ndarray.NDArray;

/** 成员 4：交叉熵 + lambda × 均值方差分布对齐正则。 */
public final class EpisodeLoss {
    public LossResult compute(NDArray logits, int[] queryLabels,
                              NDArray zs, NDArray zq, double lambda) {
        throw new UnsupportedOperationException("TODO: cross-entropy and distribution alignment loss");
    }

    public record LossResult(double total, double crossEntropy, double alignment) {
    }
}
