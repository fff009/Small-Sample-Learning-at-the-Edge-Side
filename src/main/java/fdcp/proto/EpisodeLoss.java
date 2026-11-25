package fdcp.proto;

import ai.djl.ndarray.NDArray;

/** 交叉熵 + lambda × 均值方差分布对齐正则。 */
public final class EpisodeLoss {
    public LossResult compute(NDArray logits, int[] queryLabels,
                              NDArray zs, NDArray zq, double lambda) {
        int qCount = (int) logits.getShape().get(0);
        int nWay = (int) logits.getShape().get(1);
        if (queryLabels.length != qCount || qCount == 0) {
            throw new IllegalArgumentException("query labels must be non-empty and match logits rows");
        }
        float[] values = logits.toFloatArray();
        double crossEntropy = 0.0;
        for (int i = 0; i < qCount; i++) {
            int label = queryLabels[i];
            if (label < 0 || label >= nWay) {
                throw new IllegalArgumentException("query label " + label + " outside 0.." + (nWay - 1));
            }
            double max = Double.NEGATIVE_INFINITY;
            for (int c = 0; c < nWay; c++) {
                max = Math.max(max, values[i * nWay + c]);
            }
            double sum = 0.0;
            for (int c = 0; c < nWay; c++) {
                sum += Math.exp(values[i * nWay + c] - max);
            }
            double logSumExp = max + Math.log(sum);
            crossEntropy += logSumExp - values[i * nWay + label];
        }
        crossEntropy /= qCount;

        double alignment = lambda > 0.0 ? distributionAlignment(zs, zq) : 0.0;
        return new LossResult(crossEntropy + lambda * alignment, crossEntropy, alignment);
    }

    private static double distributionAlignment(NDArray zs, NDArray zq) {
        int ns = (int) zs.getShape().get(0);
        int nq = (int) zq.getShape().get(0);
        int dim = (int) zs.getShape().get(1);
        if (ns == 0 || nq == 0 || zq.getShape().get(1) != dim) {
            throw new IllegalArgumentException("support/query must be non-empty and have the same dimension");
        }
        float[] support = zs.toFloatArray();
        float[] query = zq.toFloatArray();
        double[] meanS = new double[dim];
        double[] meanQ = new double[dim];
        for (int i = 0; i < ns; i++) {
            for (int d = 0; d < dim; d++) {
                meanS[d] += support[i * dim + d];
            }
        }
        for (int i = 0; i < nq; i++) {
            for (int d = 0; d < dim; d++) {
                meanQ[d] += query[i * dim + d];
            }
        }
        double alignment = 0.0;
        for (int d = 0; d < dim; d++) {
            meanS[d] /= ns;
            meanQ[d] /= nq;
            double meanDiff = meanS[d] - meanQ[d];
            alignment += meanDiff * meanDiff;
        }
        for (int d = 0; d < dim; d++) {
            double varS = 0.0;
            double varQ = 0.0;
            for (int i = 0; i < ns; i++) {
                double diff = support[i * dim + d] - meanS[d];
                varS += diff * diff;
            }
            for (int i = 0; i < nq; i++) {
                double diff = query[i * dim + d] - meanQ[d];
                varQ += diff * diff;
            }
            double varDiff = varS / ns - varQ / nq;
            alignment += varDiff * varDiff;
        }
        return alignment;
    }

    public record LossResult(double total, double crossEntropy, double alignment) {
    }
}
