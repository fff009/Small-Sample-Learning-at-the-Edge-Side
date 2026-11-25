package fdcp.proto;

import ai.djl.ndarray.NDArray;
import fdcp.common.EpisodeResult;
import fdcp.common.RunConfig;

/** ProtoNet Baseline；启用 adaptive 时在分类前执行高置信 query 原型更新。 */
public final class BaselineRunner implements EpisodeEngine {
    private static final double SCALE = 10.0;

    @Override
    public EpisodeResult predict(NDArray zs, int[] ys, NDArray zq, int[] yq, RunConfig config) {
        if (zq.getShape().get(0) != 1 || yq.length != 1) {
            throw new IllegalArgumentException(
                    "EpisodeEngine.predict expects exactly one query; Pipeline must loop over queries");
        }

        boolean transductive = config.adaptiveEnabled() && config.nIter() > 0;
        NDArray prototypes = Prototypes.build(zs, ys, config.nWay());
        NDArray activePrototypes = prototypes;
        NDArray logits = null;
        try {
            if (transductive) {
                activePrototypes = new AdaptivePrototypeUpdater(
                        config.nIter(), config.alpha(), config.tau()).update(prototypes, zq);
            }
            logits = Prototypes.logits(zq, activePrototypes, SCALE);
            float[] values = logits.toFloatArray();
            int nWay = config.nWay();
            if (values.length != nWay) {
                throw new IllegalStateException("expected [1," + nWay + "] logits but got " + logits.getShape());
            }

            double maxLogit = Double.NEGATIVE_INFINITY;
            for (float value : values) {
                maxLogit = Math.max(maxLogit, value);
            }
            double[] probabilities = new double[nWay];
            double[] distances = new double[nWay];
            double sum = 0.0;
            for (int c = 0; c < nWay; c++) {
                probabilities[c] = Math.exp(values[c] - maxLogit);
                sum += probabilities[c];
                distances[c] = -values[c] / SCALE;
            }
            int predicted = 0;
            for (int c = 0; c < nWay; c++) {
                probabilities[c] /= sum;
                if (probabilities[c] > probabilities[predicted]) {
                    predicted = c;
                }
            }
            return new EpisodeResult(predicted, yq[0], probabilities, distances, 0.0, transductive);
        } finally {
            if (logits != null) {
                logits.close();
            }
            if (activePrototypes != prototypes) {
                activePrototypes.close();
            }
            prototypes.close();
        }
    }
}
