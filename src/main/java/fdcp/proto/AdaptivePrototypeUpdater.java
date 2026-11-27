package fdcp.proto;

import ai.djl.ndarray.NDArray;

/** 高置信 query 的带门控、动量原型更新。 */
public final class  AdaptivePrototypeUpdater {
    private final int nIter;
    private final double alpha;
    private final double tau;

    public AdaptivePrototypeUpdater(int nIter, double alpha, double tau) {
        if (nIter < 0 || alpha < 0.0 || alpha > 1.0 || tau < 0.0 || tau > 1.0) {
            throw new IllegalArgumentException("require nIter>=0, 0<=alpha<=1 and 0<=tau<=1");
        }
        this.nIter = nIter;
        this.alpha = alpha;
        this.tau = tau;
    }

    /** nIter=0 时返回输入原型；否则返回新数组，输入数组仍由调用方关闭。 */
    public NDArray update(NDArray prototypes, NDArray zq) {
        if (nIter == 0) {
            return prototypes;
        }
        int nWay = (int) prototypes.getShape().get(0);
        int dim = (int) prototypes.getShape().get(1);
        int qCount = (int) zq.getShape().get(0);
        if (zq.getShape().get(1) != dim) {
            throw new IllegalArgumentException("query/prototype feature dimensions differ");
        }

        float[] protoFlat = prototypes.toFloatArray();
        float[] query = zq.toFloatArray();
        float[][] current = new float[nWay][dim];
        for (int c = 0; c < nWay; c++) {
            System.arraycopy(protoFlat, c * dim, current[c], 0, dim);
        }

        for (int iteration = 0; iteration < nIter; iteration++) {
            int[] predictions = new int[qCount];
            double[] confidences = new double[qCount];
            for (int i = 0; i < qCount; i++) {
                double[] probabilities = probabilities(query, i * dim, current);
                int best = 0;
                for (int c = 1; c < nWay; c++) {
                    if (probabilities[c] > probabilities[best]) {
                        best = c;
                    }
                }
                predictions[i] = best;
                confidences[i] = probabilities[best];
            }

            float[][] next = new float[nWay][dim];
            for (int c = 0; c < nWay; c++) {
                double[] selectedSum = new double[dim];
                int selected = 0;
                for (int i = 0; i < qCount; i++) {
                    if (predictions[i] == c && confidences[i] > tau) {
                        selected++;
                        for (int d = 0; d < dim; d++) {
                            selectedSum[d] += query[i * dim + d];
                        }
                    }
                }
                for (int d = 0; d < dim; d++) {
                    next[c][d] = current[c][d];
                    if (selected > 0) {
                        double queryMean = selectedSum[d] / selected;
                        next[c][d] = (float) ((1.0 - alpha) * current[c][d] + alpha * queryMean);
                    }
                }
            }
            current = next;
        }
        return prototypes.getManager().create(current);
    }

    private static double[] probabilities(float[] query, int queryOffset, float[][] prototypes) {
        int nWay = prototypes.length;
        int dim = prototypes[0].length;
        double[] logits = new double[nWay];
        double max = Double.NEGATIVE_INFINITY;
        for (int c = 0; c < nWay; c++) {
            double distance = 0.0;
            for (int d = 0; d < dim; d++) {
                double diff = query[queryOffset + d] - prototypes[c][d];
                distance += diff * diff;
            }
            logits[c] = -10.0 * distance;
            max = Math.max(max, logits[c]);
        }
        double sum = 0.0;
        for (int c = 0; c < nWay; c++) {
            logits[c] = Math.exp(logits[c] - max);
            sum += logits[c];
        }
        for (int c = 0; c < nWay; c++) {
            logits[c] /= sum;
        }
        return logits;
    }
}
